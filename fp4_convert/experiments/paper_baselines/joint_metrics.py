"""Energy-weighted QKV NMSE (%) and paired sequence bootstrap for joint UnPair."""
import numpy as np


BOOTSTRAP_SEED = 20261220


def _layout(rows):
    """Order one method's measurements as a complete layer by seed grid."""
    indexed = {(r["layer"], r["seed"]): r for r in rows}
    layers = sorted({layer for layer, _ in indexed})
    seeds = {seed for _, seed in indexed}
    if not indexed or len(indexed) != len(rows) or len(indexed) != len(layers) * len(seeds):
        raise ValueError("Expected one measurement per layer and seed")
    if None in seeds and len(seeds) != 1:
        raise ValueError("Cannot combine deterministic and random runs")
    seeds = sorted(seeds)
    return layers, seeds, [indexed[layer, seed] for layer in layers for seed in seeds]


def _squares(rows, n_layers, numerator="sse", denominator="energy"):
    # A seed changes only the target. The NVFP4 reference for each source row is fixed.
    sse = np.asarray([r[numerator] for r in rows], dtype=np.float64)
    energy = np.asarray([r[denominator] for r in rows], dtype=np.float64)
    activation = numerator == "activation_sse"
    if (sse.ndim != (2 if activation else 3) or sse.shape != energy.shape
            or not sse.shape[1] or (not activation and sse.shape[2] != 3)
            or not np.isfinite(sse).all() or (sse < 0).any()
            or not np.isfinite(energy).all() or (energy <= 0).any()):
        raise ValueError(f"Invalid per-sequence {numerator} or {denominator}")
    shape = (n_layers, -1, *sse.shape[1:])
    energy = energy.reshape(shape)
    if not (energy == energy[:, :1]).all():
        raise ValueError(f"{denominator} differs across seeds")
    return sse.reshape(shape), energy[:, 0]


def aggregate(rows):
    """Pool SSE before normalizing. Seeds are equally weighted within a layer."""
    layers, seeds, ordered = _layout(rows)
    errors, energy = _squares(ordered, len(layers))
    sse = errors.mean(axis=1)
    per_layer = 100 * sse.sum(axis=(1, 2)) / energy.sum(axis=(1, 2))
    result = dict(nmse=float(100 * sse.sum() / energy.sum()),
                  qkv=(100 * sse.sum(axis=(0, 1)) / energy.sum(axis=(0, 1))).tolist(),
                  layers=dict(zip(map(str, layers), per_layer.tolist())),
                  seeds=seeds, seed_nmse=(100 * errors.sum(axis=(0, 2, 3)) / energy.sum()).tolist(),
                  sequences=energy.shape[1])
    for name, ref in (("activation", "activation_energy"),
                      ("continuous", "fp32_energy"), ("gptq", "fp32_energy")):
        key = name + "_sse"
        if any(key in row for row in ordered):
            stage, source = _squares(ordered, len(layers), key, ref)
            if source.shape[1] != result["sequences"]:
                raise ValueError(f"{name} and GPTQ BF16 sequence counts differ")
            result[name] = float(100 * stage.mean(axis=1).sum() / source.sum())

    # Compare cost per projection group for one seed, excluding evaluation and I/O.
    for phase in ("search", "fit", "gptq", "reload", "measure"):
        key = phase + "_seconds"
        if any(key in row for row in ordered):
            times = np.asarray([row[key] for row in ordered], dtype=np.float64)
            if not np.isfinite(times).all() or (times < 0).any():
                raise ValueError(f"Invalid {key}")
            result[key] = float(times.mean())
    if "search_seconds" in result:
        result["seconds"] = result["search_seconds"] + result["fit_seconds"] + result["gptq_seconds"]
    return result


def paired(rows, baseline, repetitions=10000):
    """Method minus baseline in percentage points, bootstrapping complete sequences."""
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("Expected positive bootstrap repetitions")
    layers, _, ordered = _layout(rows)
    other_layers, _, reference = _layout(baseline)
    errors, energy = _squares(ordered, len(layers))
    base_errors, base_energy = _squares(reference, len(other_layers))
    if layers != other_layers or not np.array_equal(energy, base_energy):
        raise ValueError("Paired methods must share layers and ordered NVFP4 reference energies")
    # Collapse seeds, layers and QKV before drawing indices. Every occurrence of
    # the same text across both arms uses the very same resampling multiplicity.
    diff = errors.mean(axis=1) - base_errors.mean(axis=1)
    per_text = diff.sum(axis=(0, 2))
    ref = energy.sum(axis=(0, 2))
    n = len(ref)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(repetitions, n))
    draws = 100 * per_text[indices].sum(axis=1) / ref[indices].sum(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return dict(delta=float(100 * per_text.sum() / ref.sum()), low=float(low), high=float(high),
                wins=int((diff.sum(axis=(1, 2)) < 0).sum()), layers=len(layers),
                sequences=n, repetitions=repetitions, bootstrap_seed=BOOTSTRAP_SEED)
