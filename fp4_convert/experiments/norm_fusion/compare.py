"""Report six-task accuracy and signed norm/rotation contrasts in percentage points."""
import csv
from fractions import Fraction
import sys

from fp4_convert.experiments.table3.plan import (
    METRICS, QA, REASONING, REPO, RESULTS, SEEDS, digest, read,
)


RUN = RESULTS / "brq_vs_online_walsh_six_20261127"
EVAL = RUN / "eval"
TASK_COUNTS = {**REASONING, **QA}
ARMS = ("norm_fused", "brq_fused", "walsh_online")


def method_score(model, fmt, method, task, seeds, plan_hash, reused):
    count = TASK_COUNTS[task]
    if model == "Q4Q" and method == "brq_fused":
        receipts = reused[fmt.lower()]["tasks"][task]
        if ([r["seed"] for r in receipts] != list(seeds)
                or any(r["count"] != count or r["metric"] != METRICS[task]
                       or digest(r["checked_proof"]) != r["proof_sha256"] for r in receipts)):
            raise ValueError(f"Invalid historical BRQ proofs: {fmt}, {task}")
        hits = [r["correct"] for r in receipts]
    else:
        hits = []
        config = f"{model}-{fmt}-{method}"
        for seed in seeds:
            proof = EVAL / "verified" / f"{config}--{task}--{seed}.json"
            if not proof.exists():
                continue
            row = read(proof)
            if (row["config"], row["task"], row["seed"], row["count"], row["metric"],
                    row["exit_code"], row["plan_sha256"]) != (config, task, seed, count, METRICS[task], 0, plan_hash):
                raise ValueError(f"Unexpected formal proof: {proof}")
            score = row["score"]
            correct = round(score * count)
            if not 0 <= score <= 1 or abs(score - correct / count) > 1e-8:
                raise ValueError(f"Score incompatible with item count: {proof}")
            hits.append(correct)
    if len(hits) == len(seeds):
        return Fraction(sum(hits) * 100, count * len(seeds))
    return None


def difference(new, ref):
    return new - ref if new is not None and ref is not None else None


def main():
    refs = read(RUN / "references.json")
    if digest(REPO / refs["reference_counts"]) != refs["counts_sha256"]:
        raise ValueError("The direct baseline counts differ from the reference inventory.")
    counts = read(REPO / refs["reference_counts"])["task_counts_completed_cells"]
    reused = read(RUN / "quasar_brq_reference.json")["formats"]
    plan_hash = digest(EVAL / "plan.json")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "format", "task", "direct_pct", *(arm + "_pct" for arm in ARMS),
                     "folded_minus_direct_pp", "brq_minus_folded_pp", "online_minus_direct_pp",
                     "brq_minus_online_pp"])
    for model in ("Q30", "Q4Q"):
        for fmt in ("HiF4", "MXFP4"):
            key = refs["models"][model]["direct_baselines"][fmt]["config"]
            for task, count in TASK_COUNTS.items():
                seeds = SEEDS if task in REASONING else (1234,)
                ref = counts[key][task]
                if len(ref["admissible_total_correct"]) != 1 or ref["n_observations"] != count * len(seeds):
                    raise ValueError(f"Invalid direct baseline for {model}/{fmt}/{task}")
                direct = Fraction(ref["admissible_total_correct"][0] * 100, ref["n_observations"])
                fold, brq, online = [method_score(model, fmt, arm, task, seeds, plan_hash, reused) for arm in ARMS]
                values = [direct, fold, brq, online, difference(fold, direct),
                          difference(brq, fold), difference(online, direct), difference(brq, online)]
                writer.writerow([model, fmt, task, *["" if x is None else f"{float(x):.2f}" for x in values]])


if __name__ == "__main__":
    main()
