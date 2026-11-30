"""Measure local activation QDQ on paired residual inputs from a fixed WikiText cohort."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import ResidualNormMap
from ..paper_baselines.layers import TextBlocks
from ..paper_baselines.operands import operand


RUN = (Path(__file__).resolve().parents[3] / "Native_NVFP4_HiF4_Linear_Puncture"
       / "results/paper_baselines/brq_vs_online_walsh_six_20261127")
SITES = ("input_layernorm", "post_attention_layernorm")
TARGETS = ("HiF4", "MXFP4")
STATES = ("before", "after")


def read_layer(blocks, index, inputs, topology, surfaces):
    layer = blocks.load(index)
    neutral = {}
    captured = {}
    handles = []
    for site in SITES:
        norm = layer.get_submodule(site)
        neutral[site] = copy.deepcopy(norm)
        neutral[site].weight.fill_(1 - topology.offset)

        def record(module, args, result, site=site):
            if site in captured:
                raise ValueError(f"Residual norm invoked twice: {index}.{site}")
            captured[site] = (result, neutral[site](args[0]))

        handles.append(norm.register_forward_hook(record))

    n = {site: 0 for site in SITES}
    sse = torch.zeros((len(SITES), len(TARGETS), len(STATES)),
                      dtype=torch.float64, device=blocks.device)
    for sample, x in enumerate(inputs):
        captured.clear()
        inputs[sample] = layer(x, **blocks.kwargs(index, x))
        for si, site in enumerate(SITES):
            before, after = captured[site]
            if before.shape != x.shape or after.shape != x.shape or before.dtype != after.dtype:
                raise ValueError(f"Invalid paired activations at {index}.{site}")
            n[site] += before.numel()
            for ai, activation in enumerate((before, after)):
                if sample == 0:
                    tile = activation[0, :128].unflatten(0, (32, 4)).unflatten(-1, (-1, 32))
                    surfaces[f"{index}_{site}_{STATES[ai]}"] = tile.abs().amax((1, 3)).float().cpu().numpy()
                for ti, target in enumerate(TARGETS):
                    qdq = operand(activation, target.lower())
                    sse[si, ti, ai] += (qdq.double() - activation.double()).square().sum()
    for handle in handles:
        handle.remove()
    if not torch.isfinite(sse).all().item():
        raise ValueError(f"Nonfinite activation QDQ error at layer {index}")
    errors = sse.tolist()
    return [dict(site=site, layer=index, n=n[site], format=target,
                 before_sse=errors[si][ti][0], after_sse=errors[si][ti][1])
            for si, site in enumerate(SITES) for ti, target in enumerate(TARGETS)]


@torch.inference_mode()
def collect(root, model, device):
    started = time.monotonic()
    root = root.resolve()
    out = root / model
    out.mkdir(parents=True, exist_ok=True)
    corpus = root / "cohort.json"
    samples = json.loads(corpus.read_text())["samples"]
    sequences = [torch.tensor(s["token_ids"][model], dtype=torch.long) for s in samples]
    tokens = sum(map(len, sequences))
    if not sequences or len(sequences[0]) < 128 or len({s["row"] for s in samples}) != len(samples):
        raise ValueError("Expected distinct WikiText rows and at least 128 display tokens")
    reference = json.loads((RUN / "references.json").read_text())["models"][model]
    rows = []
    surfaces = {}
    with Checkpoint(reference["source_snapshot"]) as source:
        if source.root.name != reference["revision"] or len(source.native) != reference["nvfp4_projections"]:
            raise ValueError(f"Unexpected source checkpoint for {model}")
        source_id = source.source_id()
        blocks = TextBlocks(source, device)
        topology = ResidualNormMap(source, "hif4", device)
        count = blocks.cfg.num_hidden_layers
        width = blocks.cfg.hidden_size
        sites = {f"{blocks.root}.layers.{index}.{site}.weight" for index in range(count) for site in SITES}
        covered = {topology.inputs[p] for p in source.native if p in topology.inputs}
        if covered != sites:
            raise ValueError(f"Unaccounted-for norm-fed NVFP4 inputs: {sites ^ covered}")
        inputs = [x.to(device=device) for x in blocks.embed(sequences)]
        for index in range(count):
            rows.extend(read_layer(blocks, index, inputs, topology, surfaces))
            print(f"{model} layer {index + 1}/{count}, {tokens} tokens, "
                  f"{time.monotonic() - started:.1f}s", flush=True)

    if any(row["n"] != width * tokens for row in rows):
        raise ValueError("Observation counts differ across model layers")
    expected_shape = (32, width // 32)
    if len(surfaces) != count * len(SITES) * len(STATES) or any(
            a.shape != expected_shape or not np.isfinite(a).all() for a in surfaces.values()):
        raise ValueError("Incomplete or invalid display surfaces")
    with (out / "sites.csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "surfaces.tmp").open("wb") as stream:
        np.savez_compressed(stream, **surfaces)
    (out / "sites.csv.tmp").replace(out / "sites.csv")
    (out / "surfaces.tmp").replace(out / "surfaces.npz")
    totals = {}
    for target in TARGETS:
        group = [row for row in rows if row["format"] == target]
        totals[target] = {state: math.fsum(row[f"{state}_sse"] for row in group) / sum(row["n"] for row in group)
                          for state in STATES}
    summary = {
        "model": reference["model"], "source_path": reference["source_snapshot"], "source_id": source_id,
        "cohort_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": sys.argv, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": str(torch.__version__), "device": str(blocks.device),
        "device_name": torch.cuda.get_device_name(blocks.device) if blocks.device.type == "cuda" else "cpu",
        "paragraphs": len(samples), "display_row": samples[0]["row"], "total_tokens": tokens,
        "hidden_size": width, "layers": count, "sites": count * len(SITES),
        "observations_per_format_and_state": tokens * width * count * len(SITES),
        "trajectory": "Released checkpoint with NVFP4 W/A QDQ and BF16 block replay, SDPA; independent unpadded paragraphs.",
        "pair": "Actual residual RMSNorm output and the same RMSNorm with unit effective gain on its identical input.",
        "stored_neutral_norm": 1 - topology.offset,
        "scope": "Each residual RMSNorm output that feeds a native NVFP4 input, once per token/site; shared inputs count once.",
        "qdq": "Direct repository operand at BF16, HiF4 G64 c=7 or MXFP4 G32; FP64 squared residuals and summation.",
        "surfaces": "First sample, tokens 0..127, rows = maxima over four tokens, columns = maxima over 32 contiguous channels.",
        "overall_mse": totals, "elapsed_seconds": time.monotonic() - started,
    }
    (out / "summary.json.tmp").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "summary.json.tmp").replace(out / "summary.json")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("Q30", "Q4Q"), required=True)
    parser.add_argument("--root", type=Path, default=RUN / "activation_wikitext2")
    parser.add_argument("--device", default="cuda")
    collect(**vars(parser.parse_args()))
