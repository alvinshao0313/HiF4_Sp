"""Recompute the rotation examples over their full 128-token, 128-channel display windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..diag_gradient.r64_transform import r64_matrix
from ..norm_fusion.q30_rotation_check import block_matrix
from ..qwen3_mxfp4_r16x2.transform import r16x2_matrix
from . import rotation_examples
from .rotation_examples import FORMATS, ROOT, coordinates_and_qdq, sha256

SIDE = 128
STATES = ("raw", "H", "R")


def block_statistics(values, qdq):
    """Rows are individual quantization groups. MSE uses every element."""
    square = values.double().square()
    energy = square.sum(dim=1)
    nonzero = energy > 0
    if not nonzero.any():
        raise ValueError("Peak energy share is undefined for an all-zero window")
    peak = (square.amax(dim=1)[nonzero] / energy[nonzero]).mean()
    sse = (values.double() - qdq.double()).square().sum()
    return {
        "peak_energy_share": peak.item(), "mse": (sse / values.numel()).item(), "sse": sse.item(),
        "n_elements": values.numel(), "n_groups": len(values), "n_nonzero_groups": int(nonzero.sum()),
    }


def measure_window(inputs, archive, example, fmt, fields, window_selected=False):
    size = FORMATS[fmt]
    sample, token, start = (example[key] for key in ("sample_index", "token_index", "channel_start"))
    begin, end = map(int, archive["offsets"][sample:sample + 2])
    if (end - begin < SIDE or inputs.shape[1] < SIDE or inputs.shape[1] % size
            or not 0 <= token < end - begin or not 0 <= start <= inputs.shape[1] - size
            or start != example["group_index"] * size or archive["row_ids"][sample] != example["row"]
            or archive["token_ids"][begin + token] != example["token_id"]):
        raise ValueError("Selected location or available display extent differs from the input archive")
    if window_selected:
        token_first, channel_first = example["token_first"], example["channel_first"]
        if (example["token_last"] != token_first + SIDE - 1 or example["channel_last"] != channel_first + SIDE - 1
                or not 0 <= token_first <= end - begin - SIDE or not token_first <= token < token_first + SIDE
                or not 0 <= channel_first <= inputs.shape[1] - SIDE or channel_first % SIDE
                or not channel_first <= start <= channel_first + SIDE - size):
            raise ValueError(f"{fmt}: selected window is misaligned or excludes its highlighted block")
    else:
        token_first = min(max(0, token - SIDE // 2), end - begin - SIDE)
        channel_first = min(start // SIDE * SIDE, inputs.shape[1] - SIDE)
    window = inputs[begin + token_first:begin + token_first + SIDE, channel_first:channel_first + SIDE]
    groups = torch.from_numpy(np.ascontiguousarray(window)).cuda().reshape(-1, size)
    if not torch.equal(groups, groups.bfloat16().float()) or not torch.isfinite(groups).all():
        raise ValueError("Projection inputs must be finite BF16 values")
    h = block_matrix(size, signed=False)
    r = r64_matrix(dtype=torch.float64) if size == 64 else r16x2_matrix(dtype=torch.float64)
    signs = (h.sign().cuda(), r.sign().cuda())
    values, rebuilt = coordinates_and_qdq(groups.bfloat16(), size, signs, 1.0 / (size ** .5))
    groups_per_token = SIDE // size
    group_index_in_window = (start - channel_first) // size
    selected = (token - token_first) * groups_per_token + group_index_in_window
    same_group = slice(group_index_in_window, None, groups_per_token)
    states = {}
    token_mse = {}
    for state, v, q in zip(STATES, values, rebuilt):
        sub = slice(selected, selected + 1)
        old = example["states"][state]
        np.testing.assert_array_equal(v[selected].cpu().numpy(), old["values"])
        np.testing.assert_array_equal(q[selected].float().cpu().numpy(), old["qdq"])
        measured = block_statistics(v[sub], q[sub])
        np.testing.assert_allclose([measured["mse"], measured["peak_energy_share"]],
                                   [old["mse"], old["peak_energy_share"]], rtol=5e-15, atol=0)
        group_values, group_qdq = v[same_group], q[same_group]
        states[state] = {"selected": measured, "group_across_tokens": block_statistics(group_values, group_qdq),
                         "window": block_statistics(v, q)}
        if state in ("H", "R"):
            squared = (v.double() - q.double()).square()
            token_mse[state] = {"group_across_tokens": squared[same_group].mean(dim=1),
                                "window": squared.reshape(SIDE, SIDE).mean(dim=1)}
        key = f"{fmt}_{state}"
        fields[key] = v.reshape(SIDE, SIDE).cpu().numpy()
        fields[key + "_qdq"] = q.reshape(SIDE, SIDE).float().cpu().numpy()
    location = {key: example[key] for key in ("row", "sample_index", "token_id", "token_index",
                                               "group_index", "channel_start", "rho")}
    comparisons = {}
    for scope, receipt in (("group_across_tokens", "group_comparison"), ("window", "window_comparison")):
        h_mse, r_mse = token_mse["H"][scope], token_mse["R"][scope]
        counts = {"H_lower": int((h_mse < r_mse).sum()), "R_lower": int((r_mse < h_mse).sum()),
                  "equal": int((h_mse == r_mse).sum())}
        comparisons[scope + "_mse_counts"] = counts
        if window_selected:
            expected = example[receipt]
            if any(n != expected[k] for k, n in counts.items()):
                raise ValueError(f"{fmt}/{scope}: replayed token counts differ from selection")
            h, r = (states[k][scope]["mse"] for k in ("H", "R"))
            np.testing.assert_allclose([h, r, 1 - r / h],
                                       [expected["H_mse"], expected["R_mse"], expected["relative_reduction"]],
                                       rtol=2e-11, atol=0)
    return {**location, "token_first": token_first, "token_last": token_first + SIDE - 1,
            "channel_first": channel_first, "channel_last": channel_first + SIDE - 1,
            **comparisons, "states": states}


@torch.inference_mode()
def run(root, window_selected=False):
    output = root / "window_selected" if window_selected else root
    report = {
        "window": {"tokens": SIDE, "channels": SIDE, "format_groups": FORMATS},
        "window_mse": "Element mean squared error over all 16384 displayed values, including zero groups.",
        "window_peak_energy_share": "Equal-weight mean of max(v^2)/sum(v^2) over nonzero token-channel groups.",
        "selected": "Both metrics recomputed on the highlighted single token and one target-format channel group.",
        "group_across_tokens": "Same selected channel group for all 128 displayed tokens. MSE uses every element; peak energy share averages nonzero token groups. Counts compare H and R MSE for each of the 128 tokens.",
        "precision": "Signed vectors and squared error in FP64. Actual reconstructed data come from BF16 online QDQ, stored losslessly in FP32.",
        "window_bounds": ("Zero-based inclusive bounds from the winning 128-token, 128-channel window."
                          if window_selected else
                          "Zero-based inclusive. Center on the selected token, clamp to paragraph boundaries; take its aligned 128-channel window."),
        "script_sha256": sha256(Path(__file__)), "online_metrics_script_sha256": sha256(Path(rotation_examples.__file__)),
        "cohort_sha256": sha256(root / "cohort.json"), "models": {},
    }
    if window_selected:
        report["selection_script_sha256"] = sha256(Path(__file__).with_name("rotation_window_selection.py"))
    for model in ("Q30", "Q4Q", "N9", "N30"):
        source_path = root / f"{model}.npz"
        example_path = output / (f"{model}-selection.json" if window_selected else f"{model}-examples.json")
        examples = json.loads(example_path.read_text())
        source_hash = sha256(source_path)
        selector_hash = report["selection_script_sha256"] if window_selected else report["online_metrics_script_sha256"]
        if source_hash != examples["input_sha256"] or examples["script_sha256"] != selector_hash:
            raise ValueError(f"{model}: selection provenance mismatch")
        if window_selected and examples["online_metrics_script_sha256"] != report["online_metrics_script_sha256"]:
            raise ValueError(f"{model}: online metrics source differs from selection")
        fields = {}
        with np.load(source_path, allow_pickle=False) as archive:
            inputs = archive["x"]
            if any(archive[k].item() != examples[k] for k in ("model", "layer", "projection")):
                raise ValueError(f"{model}: selected projection mismatch")
            formats = {fmt: measure_window(inputs, archive, examples["formats"][fmt], fmt, fields, window_selected)
                       for fmt in FORMATS}
        data_path = output / f"{model}-window-values.npz"
        temp = data_path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **fields)
        temp.replace(data_path)
        report["models"][model] = {
            "layer": examples["layer"], "projection": examples["projection"], "formats": formats,
            "input_sha256": source_hash, "examples_filename": example_path.name, "examples_sha256": sha256(example_path),
            "window_values_filename": data_path.name, "window_values_sha256": sha256(data_path),
        }
    path = output / "window_metrics.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--window-selected", action="store_true",
                        help="Replay the selected sliding windows under ROOT/window_selected")
    args = parser.parse_args()
    run(args.root, args.window_selected)
