"""Q4Q MXFP4 MixH with paired GPTQ or 32-channel block UnPair."""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from safetensors import safe_open
import torch

from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ
from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from .checkpoint import Checkpoint
from .export import export
from .layers import TextBlocks
from .operands import operand
from .unpair import GroupScales, accumulate_cross, blocks, fuse, gptq_options, rotation, solve_delta, target_activation
from .unpair_q4q import corpus, fit_layer


def online(module, args, *, r):
    return (target_activation(args[0], r, "mxfp4"),)


def fit_group(nodes, forward, hidden, ck, eta, *, unpair, stats):
    first = nodes[0]
    device = first.weight.device
    width = first.weight.shape[1]
    r = rotation("mxfp4", device)
    paired = r.T.expand(width // 32, -1, -1)
    gram = torch.zeros_like(paired)
    cross = torch.zeros_like(paired)
    def multiplier(node):
        k = node.name + ".input_scale"
        return ck.reader(ck.weights[k]).get_tensor(ck.storage_keys[k]).reshape(()).to(device)
    scale = multiplier(first)
    if not torch.isfinite(scale) or scale <= 0 or any(not torch.equal(multiplier(n), scale) for n in nodes):
        raise ValueError(f"Inconsistent source scales in {first.name}")
    ref = GPTQ(first)
    seen = {}

    def observe(node, args):
        x = args[0].reshape(-1, width)
        if not seen:
            seen["x"] = x
            xr = (x.float().reshape(-1, 32) @ r).reshape_as(x)
            if unpair or stats == "a":
                a = operand(xr, "mxfp4").float()
            ref.add_batch(a if stats == "a" else xr, None)
            if unpair:
                ab = blocks(a, 32)
                gram.baddbmm_(ab.mT, ab)
                accumulate_cross(cross, a, qdq_native_nvfp4(x, scale), r)
        elif not torch.equal(x, seen["x"]):
            raise ValueError("Mismatched input in fused group")
        seen[node.name] = len(x)

    with ExitStack() as stack:
        for node in nodes:
            stack.enter_context(node.register_forward_pre_hook(observe))
        for states in hidden:
            forward(states)
            if any(seen.get(n.name) != states.shape[1] for n in nodes):
                raise ValueError("Incomplete calibration coverage")
            seen.clear()
    if ref.nsamples != len(hidden) or not torch.isfinite(ref.H).all() or ref.H.diagonal().sum() <= 0:
        raise ValueError("Invalid GPTQ statistics")
    # H32_mix is not symmetric. With [out, in] weight storage the paired weight is W @ R.
    delta = solve_delta(gram, cross, eta) if unpair else torch.zeros_like(gram)
    matrices = paired + delta
    records, extra = [], {first.name + ".M": matrices.cpu().contiguous()}
    for node in nodes:
        node.weight.data = fuse(node.weight, matrices)
        block = GPTQ(node)
        block.H, block.nsamples = ref.H.clone(), ref.nsamples
        block.quantizer = GroupScales("mxfp4")
        block.fasterquant(blocksize=128, groupsize=32, percdamp=.01)
        q = node.weight.detach().bfloat16()
        scales = torch.cat(block.quantizer.scales, dim=1)
        if (not torch.equal(q.float(), node.weight) or not torch.isfinite(q).all()
                or scales.shape != (len(q), width // 32) or not (scales > 0).all()
                or not torch.isfinite(scales).all() or not torch.equal(scales.log2(), scales.log2().round())):
            raise ValueError(f"Invalid MXFP4 GPTQ result for {node.name}")
        extra[node.name + ".scale_g32"] = scales.cpu()
        node.weight.data = q
        node.weight_only = True
        node.register_forward_pre_hook(partial(online, r=r))
        records.append(dict(name=node.name, shape=list(q.shape), matrix=first.name + ".M",
                            tokens=sum(x.shape[1] for x in hidden), sequences=len(hidden),
                            hessian_trace=ref.H.diagonal().sum().item(), delta_norm=delta.norm().item()))
    return records, extra


def materialize(source, directory, model, recipe):
    export(source, model, "mxfp4", "gptq", None, "cuda", calibration=directory)
    config = read_json(model / "config.json")
    config["quantization_config"].update(quant_method="q4q_h32_mix", weight_method=recipe["variant"],
                                         rotation=recipe["settings"]["rotation"])
    write_json(config, model / "config.json")
    index = read_json(model / "model.safetensors.index.json")["weight_map"]
    with ExitStack() as stack:
        files = {f: stack.enter_context(safe_open(model / f, framework="pt")) for f in set(index.values())}
        for name, shard in recipe["weights"].items():
            key = name + ".weight"
            with safe_open(directory / shard, framework="pt") as original:
                if not torch.equal(files[index[key]].get_tensor(key), original.get_tensor(key)):
                    raise ValueError(f"Changed weight on export: {key}")
    meta = read_json(model / "conversion.json")
    meta.update(complete=True, status="completed_verified", forward_save_reload_exact=True,
                converted_projections=len(recipe["weights"]), shards_sha256={k:sha256(model/k) for k in files},
                code_sha256=recipe["code_sha256"], gptq_input=recipe["gptq_input"])
    write_json(meta, model / "conversion.json")


@torch.inference_mode()
def convert(source, h10, output, method, qualification, *, stats=None):
    if method not in ("pair", "unpair"):
        raise ValueError("Expected pair or unpair")
    unpair = method == "unpair"
    stats, eta = gptq_options(unpair=unpair, stats=stats)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected TP1 calibration")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    side = output / "transforms"
    side.mkdir()
    with Checkpoint(source) as ck, TemporaryDirectory(dir="/dev/shm") as work:
        if not ck.compressed or ck.verify_headers()["nvfp4_projections"] != 200 or ck.fp8:
            raise ValueError("Expected QUASAR with 200 NVFP4 text projections")
        samples, data, settings = corpus(ck, h10, qualification)
        settings = dict(settings, group_size=32, rotation="H32_mix")
        layers = TextBlocks(ck, "cuda:0")
        hidden = layers.embed([s.input_ids for s in samples])
        directory = output / "calibration" if qualification else Path(work)
        directory.mkdir(exist_ok=True)
        count = 4 if qualification else layers.cfg.num_hidden_layers
        weights, records, metrics = {}, [], []
        for i in range(count):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            files, group = fit_layer(layers, i, hidden, directory, side, eta,
                                     fit=partial(fit_group, unpair=unpair, stats=stats))
            weights.update(files)
            records.extend(group)
            metrics.append(dict(layer=i, projections=len(files), gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                                gpu_reserved_bytes=torch.cuda.max_memory_reserved(), seconds=time.monotonic()-start))
            write_json(metrics, output / "layers.json")
            print(f"{method} {i+1}/{count} saved, reloaded, propagated {metrics[-1]}", flush=True)
        if (qualification and len(weights) != 25) or (not qualification and set(weights) != ck.native):
            raise ValueError("Incomplete MXFP4 scope")
        if (records[0]["delta_norm"] > 0) != unpair:
            raise ValueError("Incorrect pairing at first projection")
        code = {k:sha256(Path(__file__).with_name(k)) for k in
                ("q4q_mx.py", "q4q_mx_entry.py", "unpair.py", "unpair_q4q.py", "calibration.py", "operands.py")}
        recipe = dict(source=ck.source_id(), target="mxfp4", method="gptq", settings=settings, group_size=32,
                      variant="h32_mix_unpair_gptq" if unpair else "h32_mix_gptq",
                      scope_complete=set(weights) == ck.native, eta=eta,
                      purpose="qualification" if qualification else "paper",
                      gptq_input="BF16 Q_MXFP4(XR32) promoted to FP32" if stats == "a" else "FP32 XR32 before QDQ",
                      tokens=[len(s.input_ids) for s in samples], sample_ids=[s.sample_id for s in samples],
                      corpus=data, weights=weights, groups=records, h10_recipe=sha256(h10 / "recipe.json"),
                      code_sha256=code)
        write_json(recipe, directory / "recipe.json")
        if not qualification:
            materialize(source, directory, output / "model", recipe)
    print(f"Verified {len(weights)} {method} projections", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--h10", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=("pair","unpair"), required=True)
    parser.add_argument("--stats", choices=("xr", "a"), help="Default: xr for pair, a for block UnPair")
    parser.add_argument("--qualification", action="store_true")
    convert(**vars(parser.parse_args()))
