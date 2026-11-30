"""Select WikiText blocks that illustrate mean concentration in online FP4 rotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from vllm.model_executor.layers.quantization.hif4_transform_triton import hif4_r64_quantize_hifx4_triton
from ..diag_gradient.r64_transform import r64_matrix
from ..norm_fusion.q30_rotation_check import block_matrix, reference_qdq
from ..qwen3_mxfp4_r16x2.kernels import activation_qdq as r32_qdq
from ..qwen3_mxfp4_r16x2.transform import r16x2_matrix
from .operands import operand
from .walsh import online_operand

ROOT = (Path(__file__).resolve().parents[3] / "Native_NVFP4_HiF4_Linear_Puncture"
        / "results/paper_baselines/rotation_wiki_blocks_20261130")
FORMATS = {"HiF4": 64, "MXFP4": 32}


def coordinates_and_qdq(raw, size, signs, normalization):
    """Report ideal coordinates in FP64. Quantize via the online kernels from BF16."""
    raw64 = raw.double()
    target = "hif4" if size == 64 else "mxfp4"
    # Both matrices have entries +/-1/sqrt(g). Apply the common factor
    # after summation so exact peak ties on BF16 inputs survive in FP64.
    values = (raw64, (raw64 @ signs[0]) * normalization, (raw64 @ signs[1]) * normalization)
    r_rebuilt = hif4_r64_quantize_hifx4_triton(raw) if size == 64 else r32_qdq(raw, "r16x2")
    rebuilt = (operand(raw, target), online_operand(raw, target), r_rebuilt)
    return values, rebuilt


def score_format(x, offsets, row_ids, token_ids, fmt):
    size = FORMATS[fmt]
    groups_per_token = x.shape[1] // size
    if x.shape[1] % size:
        raise ValueError(f"Incomplete {fmt} input group")
    raw = x.reshape(-1, size)
    h = block_matrix(size, signed=False).cuda()
    r = r64_matrix(dtype=torch.float64) if size == 64 else r16x2_matrix(dtype=torch.float64)
    r = r.cuda()
    for matrix in (h, r):
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(size, device="cuda", dtype=torch.float64),
                                   atol=2e-14, rtol=0)
        torch.testing.assert_close(matrix.abs(), h[0, 0].expand_as(matrix), atol=0, rtol=2e-15)
    signs = (h.sign(), r.sign())
    normalization = 1.0 / (size ** .5)
    stats = Counter()
    total_losses = torch.zeros(3, device="cuda", dtype=torch.float64)
    best_score = -float("inf")
    best_index = None
    for start in range(0, len(raw), 8192):
        source = raw[start:start + 8192].cuda()
        source_bf16 = source.bfloat16()
        if not torch.equal(source, source_bf16.float()) or not torch.isfinite(source).all():
            raise ValueError("Projection inputs must be finite and exactly representable in BF16")
        values, rebuilt = coordinates_and_qdq(source_bf16, size, signs, normalization)
        energy = values[0].square().sum(dim=-1)
        valid = energy > 0
        losses = torch.stack([(v - q).square().mean(dim=-1) for v, q in zip(values, rebuilt)])
        if not torch.isfinite(losses).all():
            raise ValueError("Nonfinite QDQ loss")
        total_losses += losses[:, valid].sum(dim=-1)
        nonzero = int(valid.sum())
        stats["nonzero"] += nonzero
        stats["zero"] += len(source) - nonzero
        diff = losses[1] - losses[2]
        stats["H_mse_greater"] += int(((diff > 0) & valid).sum())
        stats["R_mse_greater"] += int(((diff < 0) & valid).sum())
        stats["equal_mse"] += int(((diff == 0) & valid).sum())
        h_peak = values[1].abs().amax(dim=-1)
        dc_is_max = values[1][:, 0].abs() == h_peak
        # Orthogonality makes the two denominators mathematically identical.
        # Compare the peaks directly to avoid introducing energy-reduction noise.
        higher_peak = h_peak > values[2].abs().amax(dim=-1)
        eligible = valid & dc_is_max & higher_peak & (diff > 0)
        stats["eligible"] += int(eligible.sum())
        scores = torch.where(eligible, diff / (energy / size), -torch.inf)
        max_value, local = scores.max(dim=0)
        if max_value.item() > best_score:
            best_score = max_value.item()
            best_index = start + local.item()

    if best_index is None:
        raise ValueError(f"No matching {fmt} blocks")
    if sum(stats[k] for k in ("H_mse_greater", "R_mse_greater", "equal_mse")) != stats["nonzero"]:
        raise ValueError("Incomplete error comparison counts")
    token, group = divmod(best_index, groups_per_token)
    sample = int(np.searchsorted(offsets, token, side="right") - 1)
    local_token = token - int(offsets[sample])
    selected = raw[best_index:best_index + 1].cuda().bfloat16()
    values, rebuilt = coordinates_and_qdq(selected, size, signs, normalization)
    states = {}
    for state, v, q in zip(("raw", "H", "R"), values, rebuilt):
        reference = reference_qdq(v.cpu(), fmt.lower())
        if not torch.equal(reference, q.cpu()):
            raise ValueError(f"Selected {fmt}/{state} online QDQ differs from CPU reference")
        states[state] = {
            "values": v[0].tolist(), "qdq": q[0].float().tolist(),
            "peak_energy_share": (v.square().max() / v.square().sum()).item(),
            "mse": (q.double() - v).square().mean().item(),
        }
    rho = (values[0].mean().square() / values[0].square().mean()).item()
    torch.testing.assert_close(values[1][0, 0].square() / values[1].square().sum(),
                               torch.tensor(rho, device="cuda", dtype=torch.float64),
                               atol=2e-14, rtol=0)
    torch.testing.assert_close(torch.tensor(best_score, dtype=torch.float64),
                               ((states["H"]["mse"] - states["R"]["mse"])
                                / values[0].square().mean()).cpu(), atol=2e-14, rtol=0)
    return {
        "row": int(row_ids[sample]), "sample_index": sample, "token_index": local_token,
        "token_id": int(token_ids[token]), "group_index": group, "channel_start": group * size,
        "rho": rho, "states": states, "normalized_gap": best_score, "counts": dict(stats),
        "population_mse": dict(zip(states, (total_losses / stats["nonzero"]).tolist())),
        "H_over_R_mse": states["H"]["mse"] / states["R"]["mse"] if states["R"]["mse"] else None,
        "selected_qdq_verification": "Exact BF16 agreement with independent CPU reference for raw, H and R.",
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def run(root, model):
    path = root / f"{model}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        x = torch.from_numpy(arrays["x"])
        offsets, row_ids, token_ids = [arrays[key] for key in ("offsets", "row_ids", "token_ids")]
        layer, projection = int(arrays["layer"]), str(arrays["projection"].item())
        if (str(arrays["model"].item()) != model or x.ndim != 2 or x.dtype != torch.float32
                or len(row_ids) != 32 or len(offsets) != 33 or offsets[0] != 0
                or offsets[-1] != len(x) or len(x) != len(token_ids)
                or np.any(np.diff(offsets) <= 0) or len(set(row_ids)) != len(row_ids)):
            raise ValueError(f"{model}: malformed input receipt")
    formats = {fmt: score_format(x, offsets, row_ids, token_ids, fmt) for fmt in FORMATS}
    result = {
        "model": model, "layer": layer, "projection": projection,
        "n_tokens": len(x), "width": x.shape[1], "n_rows": len(row_ids), "formats": formats,
        "selection": ("Valid nonzero blocks with |(xH)[0]| maximal, larger peak share under H "
                      "than R, and MSE_H > MSE_R. Maximize (MSE_H - MSE_R)/mean(x^2), "
                      "breaking ties by sample, token, and group order."),
        "metric": "MSE to ideal FP64 right-multiplied values; online FP32 rotation then target QDQ, BF16 reconstruction.",
        "input_sha256": sha256(path), "script_sha256": sha256(Path(__file__)),
    }
    target = root / f"{model}-examples.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    print(model, [(fmt, x["counts"], x["H_over_R_mse"]) for fmt, x in formats.items()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", choices=("Q30", "Q4Q", "N9", "N30"), required=True)
    args = parser.parse_args()
    run(args.root, args.model)
