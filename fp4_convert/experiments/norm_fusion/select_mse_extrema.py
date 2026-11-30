"""Find the largest absolute per-projection MSE change, then export its two surfaces."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FoldedNorm
from ..paper_baselines.operands import operand
from ..table3.plan import digest
from .weight_diagnostics import OUTPUT, STATES, TARGETS, decoded


def select(model, source, fold, temporary):
    detail = OUTPUT / f"{model}-projection-errors.csv"
    with detail.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = {row["projection"] for row in rows}
    if names != source.native or len(names) != len(rows):
        raise ValueError(f"Missing, extra or duplicate projection in {detail}")

    # Compare errors per weight so a larger matrix has no advantage from its size.
    winners = {}
    for row in sorted(rows, key=lambda record: record["projection"]):
        name = row["projection"]
        key = name + ".weight"
        shape = source.reader(source.weights[key]).get_slice(source.storage_keys[key]).get_shape()
        count = int(row["n_weights"])
        if count != 2 * math.prod(shape) or row["gain_parameter"] != fold.inputs.get(name, ""):
            raise ValueError(f"Parameter count or gain disagrees with the checkpoint: {name}")
        for fmt in TARGETS:
            before, after = (float(row[f"sse_{fmt}_{state}"]) / count for state in STATES)
            if not all(math.isfinite(v) and v >= 0 for v in (before, after)):
                raise ValueError(f"Invalid MSE: {fmt}/{name}")
            delta = after - before
            if fmt not in winners or abs(delta) > abs(winners[fmt]["delta_mse"]):
                winners[fmt] = dict(projection=name, mse_before=before, mse_after=after, delta_mse=delta)

    for name in sorted({winner["projection"] for winner in winners.values()}):
        gain_key = fold.inputs[name]
        gain = fold.gains[gain_key]
        before = decoded(source, name, "cpu")
        after = before.float() * gain
        path = temporary / f"{model}-{name}-mse-extreme.npz"
        np.savez(path, before=before.float().numpy(), after=after.numpy(), gain=gain.numpy(),
                 projection=name, norm=gain_key)
        for fmt, winner in winners.items():
            if winner["projection"] != name:
                continue
            for state, weights in zip(STATES, (before, after)):
                quantized = operand(weights, TARGETS[fmt])
                mse = (quantized.double() - weights.double()).square().mean().item()
                if not math.isclose(mse, winner[f"mse_{state}"], rel_tol=1e-10):
                    raise ValueError(f"CPU MSE disagrees with projection record: {fmt}/{name}/{state}")
            winner.update(npz=path.name, npz_sha256=digest(path), gain_parameter=gain_key,
                          shape=list(before.shape), peak_before=before.abs().max().item(),
                          peak_after=after.abs().max().item())
    return dict(candidate_count=len(rows), source_id=source.source_id(), projection_csv=detail.name,
                projection_csv_sha256=digest(detail), winners=winners)


@torch.inference_mode()
def main():
    summary_path = OUTPUT / "summary.json"
    source_models = json.loads(summary_path.read_text())["models"]
    record = dict(selection="For each model and target format, maximize abs(MSE_after - MSE_before) "
                            "over all native NVFP4 text projection matrices. MSE = SSE / matrix element count. "
                            "Exact ties use the lexicographically first projection name.",
                  summary_sha256=digest(summary_path), models={})
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        temporary = Path(tmp)
        for model, meta in source_models.items():
            with Checkpoint(meta["source"]) as source:
                if source.source_id() != meta["source_id"]:
                    raise ValueError(f"Source snapshot disagrees with weight diagnostics: {model}")
                fold = FoldedNorm(source, "hif4", "cpu")
                record["models"][model] = select(model, source, fold, temporary)
        for path in temporary.glob("*.npz"):
            path.replace(OUTPUT / path.name)
        manifest = temporary / "mse_extrema.json"
        manifest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        manifest.replace(OUTPUT / manifest.name)


if __name__ == "__main__":
    main()
