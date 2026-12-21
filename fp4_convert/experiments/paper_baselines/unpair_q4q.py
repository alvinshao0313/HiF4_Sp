"""Q4Q block UnPair with RegH. Use --stats xr to reproduce the H10 ablation."""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer
from vllm.model_executor.layers.quantization.hif4_transform_triton import hif4_r64_quantize_hifx4_triton

from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ
from ..diag_gradient.r64_transform import apply_r64_g64
from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..e2e_diag_reconstruction.data.calibration import build_s1k_original_sample
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from .checkpoint import Checkpoint
from .export import export
from .layers import Projection, TextBlocks
from .unpair import GroupScales, accumulate_cross, blocks, fuse, gptq_options, rotation, solve_delta

GROUPS = (("q_proj", "k_proj", "v_proj"), ("in_proj_qkv", "in_proj_z"),
          ("o_proj",), ("out_proj",), ("gate_proj", "up_proj"), ("down_proj",))
METHOD = "r64_unpair_gptq"


def corpus(ck, h10, qualification):
    ref = read_json(h10 / "recipe.json")
    if (ref["source"] != ck.source_id() or ref["variant"] != "r64_gptq" or not ref["scope_complete"]
            or ref["purpose"] != "paper" or set(ref["weights"]) != ck.native
            or ref["settings"] != dict(block_size=128, group_size=64, damping_fraction=.01,
                                       activation_order=False, rotation="diag_gradient.r64_transform.R64")):
        raise ValueError("H10 source or GPTQ settings mismatch")
    corpus = ref["corpus"]
    path = Path(corpus["source_parquet"])
    if sha256(path) != corpus["source_sha256"]:
        raise ValueError("S1K source differs from the H10 recipe")
    data = pq.read_table(path, columns=["question", "solution", "text"])
    tokenizer = AutoTokenizer.from_pretrained(ck.root, local_files_only=True)
    rows = []
    for entry in corpus["identities"]:
        i = entry["source_index"]
        s = build_s1k_original_sample(tokenizer, data.slice(i, 1).to_pylist()[0], i)
        if (s.sample_id != entry["sample_id"] or len(s.input_ids) != entry["tokens"]
                or hashlib.sha256(s.input_ids.numpy().tobytes()).hexdigest() != entry["input_ids_sha256"]
                or hashlib.sha256(s.loss_mask.numpy().tobytes()).hexdigest() != entry["loss_mask_sha256"]
                or not s.loss_mask.eq(1).all()):
            raise ValueError(f"H10 input mismatch at {i}")
        rows.append(s)
    if ([s.sample_id for s in rows] != ref["sample_ids"] or len(set(ref["sample_ids"])) != 128
            or sum(len(s.input_ids) for s in rows) != 1297673):
        raise ValueError("Incorrect H10 calibration coverage")
    if qualification:
        indices = sorted(sorted(range(len(rows)), key=lambda i: len(rows[i].input_ids))[-2:])
        rows = [rows[i] for i in indices]
        corpus = {**corpus, "identities": [corpus["identities"][i] for i in indices]}
    return rows, corpus, ref["settings"]


def online(module, args):
    return (hif4_r64_quantize_hifx4_triton(args[0]),)


def fit_group(nodes, forward, hidden, ck, eta, *, stats="a"):
    first = nodes[0]
    device = first.weight.device
    width = first.weight.shape[1]
    r = rotation("hif4", device)
    gram = r.new_zeros(width // 64, 64, 64)
    cross = torch.zeros_like(gram)
    # compressed-tensors stores the multiplier itself. Avoid two reciprocal roundings.
    def multiplier(node):
        key = node.name + ".input_scale"
        return ck.reader(ck.weights[key]).get_tensor(ck.storage_keys[key]).reshape(()).to(device)
    scale = multiplier(first)
    if not torch.isfinite(scale) or scale <= 0 or any(not torch.equal(multiplier(n), scale) for n in nodes):
        raise ValueError(f"Inconsistent source scales in {first.name}")
    h10 = GPTQ(first)
    observed = {}

    def observe(node, args):
        x = args[0].reshape(-1, width)
        if observed:
            if not torch.equal(x, observed["x"]):
                raise ValueError("Fused projections must share the same input")
        else:
            observed["x"] = x
            a = hif4_r64_quantize_hifx4_triton(x).float()
            # An XR ablation changes only GPTQ. The compensation always fits A to S.
            h10.add_batch(a if stats == "a" else apply_r64_g64(x, output_dtype=torch.float32), None)
            ab = blocks(a, 64)
            gram.baddbmm_(ab.mT, ab)
            accumulate_cross(cross, a, qdq_native_nvfp4(x, scale), r)
        observed[node.name] = len(x)

    with ExitStack() as stack:
        for node in nodes:
            stack.enter_context(node.register_forward_pre_hook(observe))
        for states in hidden:
            forward(states)
            if any(observed.get(n.name) != states.shape[1] for n in nodes):
                raise ValueError("Incomplete calibration sequence")
            observed.clear()
    if h10.nsamples != len(hidden) or not torch.isfinite(h10.H).all() or h10.H.diagonal().sum() <= 0:
        raise ValueError("Invalid GPTQ coverage")
    delta = solve_delta(gram, cross, eta)
    matrices = r.T + delta
    trace = h10.H.diagonal().sum().item()
    records, extra = [], {first.name + ".M": matrices.cpu().contiguous()}
    for node in nodes:
        node.weight.data = fuse(node.weight, matrices)
        block = GPTQ(node)
        block.H = h10.H.clone()
        block.nsamples = h10.nsamples
        block.quantizer = GroupScales("hif4")
        block.fasterquant(blocksize=128, groupsize=64, percdamp=.01)
        q = node.weight.detach().bfloat16()
        scales = torch.cat(block.quantizer.scales, 1)
        if (not torch.isfinite(q).all() or not torch.equal(node.weight, q.float())
                or not torch.equal(scales, scales.bfloat16().float()) or not (scales > 0).all()):
            raise ValueError(f"Invalid HiF4 reconstruction for {node.name}")
        extra[node.name + ".scale_g4"] = scales.bfloat16().cpu()
        node.weight.data = q
        node.weight_only = True
        node.register_forward_pre_hook(online)
        records.append(dict(name=node.name, shape=list(q.shape), matrix=first.name + ".M",
                            tokens=sum(x.shape[1] for x in hidden), sequences=len(hidden),
                            hessian_trace=trace, zero_diagonal=int((h10.H.diagonal() == 0).sum()),
                            delta_norm=delta.norm().item()))
    return records, extra


def fit_layer(blocks, index, hidden, directory, sidecars, eta, *, fit=fit_group):
    layer = blocks.load(index)
    nodes = {m.name: m for m in layer.modules() if isinstance(m, Projection)}
    def forward(states):
        x = states.to(blocks.device)
        return layer(x, **blocks.kwargs(index, x))

    records, extra = [], {}
    for parts in GROUPS:
        group = [n for name, n in nodes.items() if name.rsplit(".", 1)[1] in parts]
        if group:
            rows, tensors = fit(group, forward, hidden, blocks.source, eta)
            records.extend(rows)
            extra.update(tensors)
            print(f"layer {index} {parts}: {rows[0]['tokens']} tokens, "
                  f"H trace {rows[0]['hessian_trace']}, correction norm {rows[0]['delta_norm']}", flush=True)
    if {row["name"] for row in records} != set(nodes) or len(records) != len(nodes):
        raise ValueError("Incomplete or duplicate projection coverage")
    name = f"layer-{index:03}.safetensors"
    longest = max(hidden, key=lambda x: x.shape[1])
    before = forward(longest)
    save_file({k + ".weight": n.weight.detach().cpu() for k, n in nodes.items()}, directory / name)
    save_file(extra, sidecars / name)
    restored = load_file(directory / name, device=str(blocks.device))
    auxiliary = load_file(sidecars / name)
    if any(not torch.equal(auxiliary[k], v) for k, v in extra.items()):
        raise ValueError("Correction or scale changed on reload")
    for key, node in nodes.items():
        tensor = restored[key + ".weight"]
        if tensor.dtype != torch.bfloat16 or not torch.equal(node.weight, tensor):
            raise ValueError(f"Changed weight on reload: {key}")
        node.weight.data = tensor
    if not torch.equal(before, forward(longest)):
        raise ValueError(f"Layer {index} output changed on reload")
    for i, states in enumerate(hidden):
        y = forward(states)
        if y.shape != states.shape or not torch.isfinite(y).all():
            raise ValueError(f"Invalid states in layer {index}, sequence {i}")
        hidden[i] = y.cpu()
    return {k: name for k in nodes}, records


def materialize(ck, h10, directory, model, recipe):
    export(ck.root, model, "hif4", "gptq", None, "cuda", calibration=directory)
    cfg = read_json(model / "config.json")
    spec = read_json(h10 / "config.json")["quantization_config"]
    if (spec["method"] != "r64" or spec["quant_method"] != "appendix_q4q_fixed_fp4"
            or spec["weight_method"] != "r64_gptq" or set(spec["nvfp4"]) != ck.native
            or spec["rotation_source_sha256"] != sha256(Path(__file__).resolve().parents[3] /
                                                        spec["fixed_rotation"]["rotation_source"])):
        raise ValueError("Unexpected H10 runtime configuration")
    cfg["quantization_config"] = {**spec, "weight_method": METHOD}
    write_json(cfg, model / "config.json")
    index = read_json(model / "model.safetensors.index.json")["weight_map"]
    with ExitStack() as stack:
        readers = {shard: stack.enter_context(safe_open(model / shard, framework="pt"))
                   for shard in set(index.values())}
        for name, shard in recipe["weights"].items():
            key = name + ".weight"
            with safe_open(directory / shard, framework="pt") as original:
                if not torch.equal(original.get_tensor(key), readers[index[key]].get_tensor(key)):
                    raise ValueError(f"GPTQ weight changed in export: {key}")
    return {k: sha256(model / k) for k in readers}


@torch.inference_mode()
def convert(source, h10, output, eta=None, qualification=False, *, stats=None):
    stats, eta = gptq_options(unpair=True, stats=stats, eta=eta)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one assigned GPU")
    output.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    with Checkpoint(source) as ck:
        if not ck.compressed or ck.verify_headers()["nvfp4_projections"] != 200 or ck.fp8:
            raise ValueError("Expected Q4Q compressed-tensors with 200 NVFP4 projections")
        rows, data, settings = corpus(ck, h10, qualification)
        lengths = [len(s.input_ids) for s in rows]
        print(f"Q4Q {len(rows)} sequences, {sum(lengths)} tokens, max={max(lengths)}", flush=True)
        layers = TextBlocks(ck, "cuda:0")
        count = 4 if qualification else layers.cfg.num_hidden_layers
        hidden = layers.embed([s.input_ids for s in rows])
        sidecars = output / "transforms"
        sidecars.mkdir()
        weights, records, metrics = {}, [], []
        code = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("unpair.py"))}
        with TemporaryDirectory(dir="/dev/shm") as work:
            directory = output / "calibration" if qualification else Path(work)
            directory.mkdir(exist_ok=True)
            for i in range(count):
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                files, group = fit_layer(layers, i, hidden, directory, sidecars, eta,
                                         fit=partial(fit_group, stats=stats))
                weights.update(files)
                records.extend(group)
                metrics.append(dict(layer=i, seconds=time.monotonic() - start,
                                    gpu_peak_bytes=torch.cuda.max_memory_allocated(), projections=len(files)))
                write_json(metrics, output / "layers.json")
                print(f"layer {i+1}/{count} saved, reloaded, propagated {metrics[-1]}", flush=True)
            complete = set(weights) == ck.native
            if not qualification and not complete:
                raise ValueError("Incomplete Q4Q model")
            recipe = dict(source=ck.source_id(), method="gptq", variant=METHOD, target="hif4",
                          group_size=64, settings=settings, eta=eta, compensation="block", source_reference="local",
                          gptq_input="BF16 Q_HiF4(XR64) promoted to FP32" if stats == "a" else "FP32 XR64 before QDQ",
                          unpair_input="BF16 Q_HiF4(XR64), BF16 Q_NVFP4(X)", scope_complete=complete,
                          purpose="qualification" if qualification else "paper",
                          tokens=lengths, sample_ids=[s.sample_id for s in rows], corpus=data,
                          weights=weights, groups=records, code_sha256=code, h10_recipe=sha256(h10 / "recipe.json"))
            write_json(recipe, directory / "recipe.json")
            if not qualification:
                model = output / "model"
                shards = materialize(ck, h10, directory, model, recipe)
                meta = read_json(model / "conversion.json")
                meta.update(method=METHOD, configuration="Q4Q-UnPair", source_id=ck.source_id(),
                            complete=True, status="completed_verified", shards_sha256=shards,
                            sample_count=len(rows), train_token_count=sum(lengths),
                            converted_projections=len(weights), forward_save_reload_exact=True,
                            code_sha256=code, eta=eta, compensation="block", source_reference="local", gptq_input=recipe["gptq_input"])
                write_json(meta, model / "conversion.json")
        print(f"Verified {len(weights)} projections, qualification={qualification}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--h10", type=Path, required=True, help="Archived Q4Q-H10 export metadata")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", choices=("a", "xr"), help="GPTQ input (default: a, H10 ablation: xr)")
    parser.add_argument("--eta", type=float, help="Relative ridge coefficient (default: 0.01)")
    parser.add_argument("--qualification", action="store_true")
    convert(**vars(parser.parse_args()))
