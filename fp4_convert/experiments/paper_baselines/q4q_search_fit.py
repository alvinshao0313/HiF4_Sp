"""Q4Q RegH validation sweep. Only the offline fit varies across candidates."""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch
from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ
from ..diag_gradient.r64_transform import apply_r64_g64
from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from .checkpoint import Checkpoint
from .layers import TextBlocks, Projection
from .unpair import GroupScales, blocks, rotation, fuse, solve_delta, accumulate_cross, gptq_options
from .unpair_q4q import METHOD, corpus, fit_layer, materialize, online
from .unpair_q4q_full import accumulate_full, full_solution


def native_inputs(layers, index, src_hidden):
    """Capture S at the actual native projection, before applying the native weight."""
    from .q4q_drift import native_layer
    layer = native_layer(layers.load(index), layers.source)
    nodes = {n.name: n for n in layer.modules() if isinstance(n, Projection)}

    def inputs(name):
        captured = []
        def save(node, args):
            captured.append(args[0].reshape(-1, args[0].shape[-1]))

        # The native_layer QDQ pre-hook runs before this hook. Propagate the
        # native state only on the last group, never from a fitted target.
        last = name.endswith(".down_proj")
        with nodes[name].register_forward_pre_hook(save):
            for i, states in enumerate(src_hidden):
                x = states.to(layers.device)
                y = layer(x, **layers.kwargs(index, x))
                if len(captured) != 1 or len(captured[0]) != x.shape[1]:
                    raise ValueError(f"Invalid source coverage for {name}")
                if last:
                    if y.shape != x.shape or not torch.isfinite(y).all():
                        raise ValueError(f"Invalid native states for {name}")
                    src_hidden[i] = y.cpu()
                yield captured.pop()
    return inputs


def fit(nodes, forward, hidden, ck, eta, *, mode, stats, source):
    first = nodes[0]
    device, width = first.weight.device, first.weight.shape[1]
    r = rotation("hif4", device)
    h = GPTQ(first)
    paired = mode == "pair"
    shape = (width, width) if mode == "full" else (width // 64, 64, 64)
    gram = r.new_zeros(shape)
    cross = torch.zeros_like(gram)
    def multiplier(node):
        k = node.name + ".input_scale"
        return ck.reader(ck.weights[k]).get_tensor(ck.storage_keys[k]).reshape(()).to(device)
    scale = multiplier(first)
    if not torch.isfinite(scale) or scale <= 0 or any(not torch.equal(multiplier(n), scale) for n in nodes):
        raise ValueError(f"Invalid input scales for {first.name}")
    seen = {}
    source_iter = source(first.name) if source else None

    def observe(node, args):
        x = args[0].reshape(-1, width)
        if "x" in seen:
            if not torch.equal(x, seen["x"]) or node.name in seen:
                raise ValueError(f"Invalid fused group for {node.name}")
        else:
            seen["x"] = x
            a = online(node, (x,))[0].float()
            h.add_batch(a if stats == "a" else apply_r64_g64(x, output_dtype=torch.float32), None)
            if not paired:
                s = next(source_iter) if source else qdq_native_nvfp4(x, scale)
                if s.shape != a.shape or s.dtype != torch.bfloat16:
                    raise ValueError("Mismatched native and target projection inputs")
                if mode == "full":
                    accumulate_full(gram, cross, a, s, r)
                else:
                    ab = blocks(a, 64)
                    gram.baddbmm_(ab.mT, ab)
                    accumulate_cross(cross, a, s, r)
        seen[node.name] = len(x)

    with ExitStack() as stack:
        for node in nodes:
            stack.enter_context(node.register_forward_pre_hook(observe))
        for states in hidden:
            forward(states)
            if any(seen.get(n.name) != states.shape[1] for n in nodes):
                raise ValueError("Incomplete sequence")
            seen.clear()
    if source and next(source_iter, None) is not None:
        raise ValueError("Excess native sequences")
    diag = h.H.diagonal()
    if h.nsamples != len(hidden) or not torch.isfinite(h.H).all() or diag.sum() <= 0:
        raise ValueError("Invalid GPTQ statistics")
    if mode == "full":
        matrix, info = full_solution(gram, cross, r, eta)
    elif mode == "block":
        delta = solve_delta(gram, cross, eta)
        matrix, info = r.T + delta, dict(delta_norm=delta.norm().item())
    else:
        info = dict(delta_norm=0.0)
    del gram, cross
    rows, extra = [], {}
    if not paired:
        extra[first.name + ".M"] = matrix.cpu().contiguous()
    for n in nodes:
        if paired:
            w = apply_r64_g64(n.weight, output_dtype=torch.float32)
        elif mode == "block":
            w = fuse(n.weight, matrix)
        else:
            w = n.weight.float() @ matrix.T
        n.weight.data = w
        q = GPTQ(n)
        q.H, q.nsamples = h.H.clone(), h.nsamples
        q.quantizer = GroupScales("hif4")
        q.fasterquant(blocksize=128, groupsize=64, percdamp=.01)
        w = n.weight.detach().bfloat16()
        scales = torch.cat(q.quantizer.scales, dim=1)
        if (not torch.isfinite(w).all() or not torch.equal(n.weight, w.float())
                or not torch.equal(scales, scales.bfloat16().float())
                or not torch.isfinite(scales).all() or not (scales > 0).all()):
            raise ValueError(f"Invalid HiF4 output for {n.name}")
        extra[n.name + ".scale_g4"] = scales.bfloat16().cpu()
        n.weight.data = w
        n.weight_only = True
        n.register_forward_pre_hook(online)
        rows.append(dict(name=n.name, shape=list(w.shape), sequences=len(hidden),
                         tokens=sum(x.shape[1] for x in hidden), hessian_trace=diag.sum().item(),
                         zero_diagonal=int((diag == 0).sum()), **info))
    return rows, extra


@torch.inference_mode()
def convert(plan, output, mode="block", stats=None, eta=None, reference="local", qualification=False):
    if mode not in ("pair", "block", "full") or reference not in ("local", "native"):
        raise ValueError("Invalid compensation mode or source reference")
    if mode == "pair" and reference != "local":
        raise ValueError("Pair has no compensation reference")
    stats, eta = gptq_options(unpair=mode != "pair", stats=stats, eta=eta)
    if torch.cuda.device_count() != 1:
        raise ValueError("Use TP1")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    paths = read_json(plan)
    h10 = Path(paths["reference"])
    with Checkpoint(Path(paths["models"]["nv"])) as ck, TemporaryDirectory(dir="/dev/shm") as work:
        if not ck.compressed or ck.verify_headers()["nvfp4_projections"] != 200 or ck.fp8:
            raise ValueError("Expected Q4Q with 200 native projections")
        samples, data, settings = corpus(ck, h10, qualification)
        lengths = [len(s.input_ids) for s in samples]
        print(f"{mode} {stats} eta={eta} {reference}, {len(samples)} sequences, {sum(lengths)} tokens", flush=True)
        layers = TextBlocks(ck, "cuda:0")
        hidden = layers.embed([s.input_ids for s in samples])
        src_hidden = list(hidden) if reference == "native" else None
        count = 4 if qualification else layers.cfg.num_hidden_layers
        weights, records, metrics = {}, [], []
        directory = output / "calibration" if qualification else Path(work)
        directory.mkdir(exist_ok=True)
        for i in range(count):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            src = native_inputs(layers, i, src_hidden) if src_hidden else None
            fitting = partial(fit, mode=mode, stats=stats, source=src)
            # Calibration-only M and scales are checked on reload inside fit_layer.
            # Only their fused BF16 QDQ weights are used for selection and export.
            with TemporaryDirectory(dir=work) as side:
                files, rows = fit_layer(layers, i, hidden, directory, Path(side), eta, fit=fitting)
            del src, fitting
            weights.update(files)
            records.extend(rows)
            metrics.append(dict(layer=i, seconds=time.monotonic()-start, projections=len(files),
                                gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                                gpu_reserved_bytes=torch.cuda.max_memory_reserved()))
            write_json(metrics, output / "layers.json")
            print(f"{i+1}/{count} saved, reloaded and propagated {metrics[-1]}", flush=True)
        complete = set(weights) == ck.native
        if (qualification and len(weights) != 25) or (not qualification and not complete):
            raise ValueError("Incomplete Q4Q calibration")
        code = {k:sha256(Path(__file__).with_name(k)) for k in
                ("q4q_search_fit.py", "unpair_q4q.py", "unpair_q4q_full.py", "unpair.py", "layers.py")}
        if src_hidden:
            code["q4q_drift.py"] = sha256(Path(__file__).with_name("q4q_drift.py"))
        variant = "r64_gptq" if mode == "pair" else METHOD
        params = dict(eta=eta, compensation=mode, source_reference=reference, code_sha256=code,
                      gptq_input="BF16 Q_HiF4(XR64) promoted to FP32" if stats == "a" else "FP32 XR64 before QDQ")
        recipe = dict(source=ck.source_id(), method="gptq", target="hif4", variant=variant, settings=settings,
                      purpose="qualification" if qualification else "validation", scope_complete=complete,
                      group_size=64, tokens=lengths, sample_ids=[s.sample_id for s in samples], corpus=data,
                      weights=weights, groups=records, h10_recipe=sha256(h10 / "recipe.json"), **params)
        write_json(recipe, directory / "recipe.json")
        if not qualification:
            model = output / "model"
            shards = materialize(ck, h10, directory, model, recipe)
            if mode == "pair":
                cfg = read_json(model / "config.json")
                cfg["quantization_config"]["weight_method"] = variant
                write_json(cfg, model / "config.json")
            meta = read_json(model / "conversion.json")
            meta.update(method=variant, configuration="Q4Q-RegH-validation", source_id=ck.source_id(),
                        complete=True, status="completed_verified", shards_sha256=shards,
                        sample_count=len(samples), train_token_count=sum(lengths),
                        converted_projections=len(weights), forward_save_reload_exact=True, **params)
            write_json(meta, model / "conversion.json")
    print(f"Verified {len(weights)} projections", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=["pair", "block", "full"], default="block", help="Default: block UnPair")
    parser.add_argument("--stats", choices=["xr", "a"], help="Default: xr for pair, a for UnPair")
    parser.add_argument("--reference", choices=["local", "native"], default="local")
    parser.add_argument("--eta", type=float, help="Relative UnPair ridge coefficient (default: 0.01)")
    parser.add_argument("--qualification", action="store_true")
    convert(**vars(parser.parse_args()))
