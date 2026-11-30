"""Select paired WikiText activation examples by the error across the entire displayed window."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..diag_gradient.r64_transform import r64_matrix
from ..norm_fusion.q30_rotation_check import block_matrix, reference_qdq
from ..qwen3_mxfp4_r16x2.transform import r16x2_matrix
from . import rotation_examples
from .rotation_examples import FORMATS, ROOT, coordinates_and_qdq, sha256

SIDE = 128
STATES = ("raw", "H", "R")
MODELS = ("Q30", "Q4Q", "N9", "N30")


def group_losses(inputs, size, signs, population):
    """Keep H/R errors and the original single-block eligibility score at every token/group."""
    flat = inputs.reshape(-1, size)
    losses = np.empty((len(flat), 2), dtype=np.float64)
    star_score = np.empty(len(flat), dtype=np.float64)
    totals = np.zeros(3)
    nonzero = 0
    for start in range(0, len(flat), 8192):
        batch = flat[start:start + 8192].cuda()
        bf = batch.bfloat16()
        if not torch.equal(batch, bf.float()) or not torch.isfinite(batch).all():
            raise ValueError("Invalid archived BF16 projection input")
        values, reconstructed = coordinates_and_qdq(bf, size, signs, 1 / size**.5)
        mse = torch.stack([(v - q).square().mean(dim=1) for v, q in zip(values, reconstructed)], dim=1)
        energy = values[0].square().mean(dim=1)
        nz = energy > 0
        totals += mse[nz].sum(dim=0).cpu().numpy()
        nonzero += int(nz.sum())
        h_peak = values[1].abs().amax(dim=1)
        gap = mse[:, 1] - mse[:, 2]
        mechanism = nz & (values[1][:, 0].abs() == h_peak) & (h_peak > values[2].abs().amax(dim=1)) & (gap > 0)
        end = start + len(batch)
        losses[start:end] = mse[:, 1:].cpu().numpy()
        star_score[start:end] = torch.where(mechanism, gap / energy, -torch.inf).cpu().numpy()
    if not np.isfinite(losses).all() or nonzero != population["counts"]["nonzero"]:
        raise ValueError("Invalid losses or changed population")
    if np.isfinite(star_score).sum() != population["counts"]["eligible"]:
        raise ValueError("Single-block eligibility differs from the source record")
    np.testing.assert_allclose(totals / nonzero, [population["population_mse"][key] for key in STATES],
                               rtol=2e-13, atol=0)
    return losses.reshape(len(inputs), -1, 2), star_score.reshape(len(inputs), -1)


def time_sum(values):
    # Direct sums avoid subtracting large, nearly equal prefixes after an outlier.
    return np.lib.stride_tricks.sliding_window_view(values, SIDE, axis=0).sum(axis=-1)


def reduction(walsh, fixed):
    return 1 - np.divide(fixed, walsh, out=np.full(walsh.shape, np.nan), where=walsh > 0)


def comparison(per_token):
    h, r = per_token.T
    h_mean, r_mean = h.mean(), r.mean()
    return {"H_mse": float(h_mean), "R_mse": float(r_mean), "relative_reduction": float(1 - r_mean / h_mean),
            "R_lower": int((r < h).sum()), "H_lower": int((h < r).sum()), "equal": int((h == r).sum())}


def select_window(losses, star_score, offsets, size):
    groups_per_window = SIDE // size
    all_scores = []
    eligible_count = total = considered_samples = 0
    best_score = -np.inf
    best = None
    for sample, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if end - begin < SIDE:
            continue
        considered_samples += 1
        groups = losses[begin:end].reshape(end - begin, -1, groups_per_window, 2)
        anchors = star_score[begin:end].reshape(groups.shape[:-1])
        window = groups.mean(axis=2)
        window_h, window_r = time_sum(window).transpose(2, 0, 1)
        win_gain = reduction(window_h, window_r)
        all_scores.append(win_gain[np.isfinite(win_gain)])
        total += win_gain.size
        win_wins = time_sum(window[:, :, 1] < window[:, :, 0])
        group_h, group_r = np.moveaxis(time_sum(groups), -1, 0)
        group_gain = reduction(group_h, group_r)
        group_wins = time_sum(groups[..., 1] < groups[..., 0])
        group_valid = ((group_gain > 0) & (group_wins > SIDE // 2)
                       & (time_sum(np.isfinite(anchors)) > 0))
        eligible = (win_gain > 0) & (win_wins > SIDE // 2) & group_valid.any(axis=2)
        eligible_count += int(eligible.sum())
        ranked = np.where(eligible, win_gain, -np.inf)
        t, w = np.unravel_index(ranked.argmax(), ranked.shape)
        if ranked[t, w] <= best_score:
            continue
        k = int(np.where(group_valid[t, w], group_gain[t, w], -np.inf).argmax())
        token = int(t + anchors[t:t + SIDE, w, k].argmax())
        best_score = float(ranked[t, w])
        best = {"sample_index": sample, "token_first": int(t), "token_last": int(t + SIDE - 1),
                "channel_first": int(w * SIDE), "channel_last": int((w + 1) * SIDE - 1),
                "group_index": int(w * groups_per_window + k), "token_index": token,
                "window_comparison": comparison(window[t:t + SIDE, w]),
                "group_comparison": comparison(groups[t:t + SIDE, w, k]),
                "normalized_gap": float(anchors[token, w, k])}
        np.testing.assert_allclose(best["window_comparison"]["relative_reduction"], best_score, rtol=1e-12)
    if best is None:
        raise ValueError("No window and channel group met the paired majority and mechanism tests")
    gains = np.concatenate(all_scores)
    expected = int(np.maximum(np.diff(offsets) - SIDE + 1, 0).sum() * (losses.shape[1] // groups_per_window))
    if total != expected:
        raise ValueError("Window coverage mismatch")
    best["scan"] = {"paragraphs": len(offsets) - 1, "paragraphs_with_full_window": considered_samples,
                    "all_windows": total, "windows_with_positive_H_mse": len(gains),
                    "eligible_windows": eligible_count, "R_lower_fraction": float(np.mean(gains > 0)),
                    "relative_reduction": {label: float(np.percentile(gains, p)) for label, p in
                                           (("min", 0), ("median", 50), ("p95", 95), ("p99", 99), ("max", 100))}}
    return best


def measure_format(inputs, offsets, row_ids, token_ids, fmt, population):
    size = FORMATS[fmt]
    h = block_matrix(size, signed=False)
    r = r64_matrix(dtype=torch.float64) if size == 64 else r16x2_matrix(dtype=torch.float64)
    signs = (h.sign().cuda(), r.sign().cuda())
    losses, star_score = group_losses(inputs, size, signs, population)
    result = select_window(losses, star_score, offsets, size)
    sample = result["sample_index"]
    token = int(offsets[sample]) + result["token_index"]
    start = result["group_index"] * size
    raw = inputs[token:token + 1, start:start + size].contiguous().cuda().bfloat16()
    values, reconstructed = coordinates_and_qdq(raw, size, signs, 1 / size**.5)
    states = {}
    for name, v, q in zip(STATES, values, reconstructed):
        if not torch.equal(reference_qdq(v.cpu(), fmt.lower()), q.cpu()):
            raise ValueError(f"{fmt} {name} star differs from independent CPU QDQ")
        states[name] = {"values": v[0].tolist(), "qdq": q[0].float().tolist(),
                        "peak_energy_share": (v.square().max() / v.square().sum()).item(),
                        "mse": (q.double() - v).square().mean().item()}
    rho = (values[0].mean().square() / values[0].square().mean()).item()
    np.testing.assert_allclose([rho, result["normalized_gap"]], [states["H"]["peak_energy_share"],
                               (states["H"]["mse"] - states["R"]["mse"]) / values[0].square().mean().item()],
                               atol=2e-15, rtol=2e-13)
    return {**result, "row": int(row_ids[sample]), "token_id": int(token_ids[token]),
            "channel_start": start, "states": states, "rho": rho,
            "population_mse": population["population_mse"], "counts": population["counts"]}


@torch.inference_mode()
def run(root, model):
    archive_path = root / f"{model}.npz"
    population_path = root / f"{model}-examples.json"
    prior = json.loads(population_path.read_text())
    input_hash, online_hash = sha256(archive_path), sha256(Path(rotation_examples.__file__))
    if input_hash != prior["input_sha256"] or online_hash != prior["script_sha256"]:
        raise ValueError("Input archive or online QDQ code differs from the population receipt")
    with np.load(archive_path, allow_pickle=False) as archive:
        inputs = torch.from_numpy(archive["x"])
        offsets, row_ids, token_ids = (archive[key] for key in ("offsets", "row_ids", "token_ids"))
        if any(archive[key].item() != prior[key] for key in ("model", "layer", "projection")):
            raise ValueError("Model or projection differs from the population receipt")
        if (inputs.shape != (prior["n_tokens"], prior["width"]) or inputs.shape[1] % SIDE
                or len(row_ids) != 32 or len(offsets) != 33 or offsets[0] != 0 or offsets[-1] != len(inputs)
                or len(token_ids) != len(inputs) or np.any(np.diff(offsets) <= 0)):
            raise ValueError("Invalid projection input archive")
        formats = {fmt: measure_format(inputs, offsets, row_ids, token_ids, fmt, prior["formats"][fmt])
                   for fmt in FORMATS}
    report = {key: prior[key] for key in ("model", "layer", "projection", "n_tokens", "width", "n_rows", "metric")}
    report.update({"selection": "Within each paragraph, slide 128 tokens at stride 1 across 128 aligned channels. "
                   "Require lower R MSE in aggregate and on at least 65/128 tokens in both the full window and a channel group. "
                   "That group must include a nonzero block with maximal |H coordinate 0|, higher H peak share and higher H MSE. "
                   "Rank eligible windows by 1-MSE_R/MSE_H, breaking ties by sample, token start, channel start. "
                   "Inside the selected window rank eligible groups by the same reduction, then mark the eligible token "
                   "with largest (MSE_H-MSE_R)/mean(x^2); ties use increasing location.",
                   "scan_population": "Relative reductions summarize all overlapping full windows with positive H error, "
                   "before any eligibility filters; these windows are not independent.",
                   "input_sha256": input_hash, "script_sha256": sha256(Path(__file__)),
                   "online_metrics_script_sha256": online_hash, "population_sha256": sha256(population_path),
                   "cohort_sha256": sha256(root / "cohort.json"), "formats": formats})
    out = root / "window_selected" / f"{model}-selection.json"
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    for fmt, row in formats.items():
        print(model, fmt, row["window_comparison"], row["group_comparison"], row["scan"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    for name in ((args.model,) if args.model else MODELS):
        run(args.root, name)
