"""Calibration-only sign search. The caller supplies complete per-mask scores."""
from itertools import combinations
import math
import random


def _improves(current, candidate):
    return current - candidate > 1e-9 + 1e-10 * max(abs(current), abs(candidate))


def _random_masks(g, budget, seed):
    # Bit zero denotes the first input row. Integer zero is the initial mask.
    rng = random.Random(seed)
    seen = {0}
    masks = []
    while len(masks) < budget:
        bits = rng.getrandbits(g)
        if bits not in seen:
            seen.add(bits)
            masks.append(tuple(-1 if bits & (1 << i) else 1 for i in range(g)))
    return masks


def select_rotation(score, g, strategy, budget, seed=None):
    """Search from all +1, charging each full neighborhood against the budget.

    The initial score is free. Counts include revisited neighbors so a complete
    single sweep always costs g comparisons, even with a shared scoring cache.
    unique_count excludes both repeated masks and the initial mask.
    """
    if type(g) is not int or g <= 0 or type(budget) is not int or budget < 0:
        raise ValueError("Expected a positive number of signs and nonnegative budget")
    if strategy not in ("single", "double", "random"):
        raise ValueError(f"Unknown search strategy {strategy}")
    if strategy == "double" and g < 4:
        raise ValueError("Double flips require four distinct single-flip channels")
    if strategy == "random" and (type(seed) is not int or budget >= 1 << g):
        raise ValueError("Random search needs an integer seed and enough distinct masks")

    visited = set()

    def evaluate(masks):
        scores = [float(x) for x in score(masks)]
        if len(scores) != len(masks):
            raise ValueError(f"Received {len(scores)} scores for {len(masks)} masks")
        for mask, value in zip(masks, scores):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid complete objective {value} for {mask}")
        visited.update(masks)
        return scores

    signs = (1,) * g
    current, = evaluate([signs])
    count = accepted = 0
    checkpoints, rounds = [], []

    def record():
        checkpoints.append(dict(count=count, signs=list(signs), score=current,
                                stop="continue", accepted_steps=accepted))

    record()
    stop = "budget"
    if strategy == "random" and budget:
        masks = _random_masks(g, budget, seed)
        values = evaluate(masks)
        rounds.append(dict(kind="random", masks=list(map(list, masks)), scores=values))
        # Emit every prefix for comparison with searches that stopped early.
        for mask, value in zip(masks, values):
            count += 1
            if _improves(current, value):
                signs, current = mask, value
                accepted += 1
            record()
    else:
        singles = [(i,) for i in range(g)]
        flips = singles
        while count + len(flips) <= budget:
            masks = [tuple(-s if i in move else s for i, s in enumerate(signs))
                     for move in flips]
            values = evaluate(masks)
            count += len(flips)
            ranked = sorted(range(len(flips)), key=lambda i: (values[i], flips[i]))
            best = ranked[0]
            improve = _improves(current, values[best])
            pair = len(flips[0]) == 2
            rounds.append(dict(kind="double" if pair else "single", start=list(signs),
                               flips=list(map(list, flips)), scores=values,
                               accepted=list(flips[best]) if improve else []))
            if improve:
                signs, current = masks[best], values[best]
                accepted += 1
                flips = singles
            elif pair:
                stop = "no_improving_double"
            elif strategy == "double":
                # Only a stalled complete sweep may propose paired moves.
                flips = list(combinations(sorted(ranked[:4]), 2))
            else:
                stop = "no_improving_single"
            record()
            if not improve and (pair or strategy == "single"):
                break
    checkpoints[-1]["stop"] = stop
    return dict(strategy=strategy, g=g, budget=budget, seed=seed, unique_count=len(visited)-1,
                checkpoints=checkpoints, rounds=rounds, **checkpoints[-1])
