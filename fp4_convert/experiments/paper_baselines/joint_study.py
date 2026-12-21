"""Two TP1 Q30 projection studies with a shared development-only selection step."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from ..reasoning_trace_calibration.artifacts import now, sha256, write_json
from .joint_eval import SEEDS, run_groups, verify_sources
from .joint_metrics import aggregate, paired
from .joint_report import write_report

TARGETS = ("hif4", "mxfp4")
DEV = (0, 7, 15, 23)
TRANSFER = tuple(i for i in range(24) if i not in DEV)
FIXED = ("walsh", "fixed")
STRATEGIES = ("single1", "single4", "double1", "double4", "random1", "random4")


def _default(arm):
    return arm + "@0.01"


def _close(first, second):
    change = paired(first, second)
    return change["low"] <= 0 <= change["high"]


def choose_search(screen):
    """Maximize worst relative improvement, then prefer cheaper tied methods."""
    stats = {t: {m: aggregate(rows) for m, rows in methods.items()} for t, methods in screen.items()}
    refs = {t: min(table[_default(m)]["nmse"] for m in FIXED) for t, table in stats.items()}
    choices = [_default(s) for s in STRATEGIES]

    def rank(targets):
        ratios = {m: max(stats[t][m]["nmse"] / refs[t] for t in targets) for m in choices}
        best = min(choices, key=ratios.get)
        # Do not promote a losing method via a wide interval.
        tied = [m for m in choices if (ratios[m] < 1) == (ratios[best] < 1)
                and all(_close(screen[t][m], screen[t][best]) for t in targets)]
        return min(tied, key=lambda m: sum(stats[t][m]["seconds"] for t in targets))

    common = rank(TARGETS)
    unified = all(stats[t][common]["nmse"] < refs[t] for t in TARGETS)
    decisions = {}
    for t in TARGETS:
        choice = common if unified else rank([t])
        decisions[t] = dict(chosen=choice, walsh=_default("walsh"), fixed=_default("fixed"),
                            initial=choice, tuned=False, reused_transfer=False,
                            initial_gain=1 - stats[t][choice]["nmse"]/refs[t])
    return decisions


def _arms(d):
    return (*FIXED, d["initial"].split("@")[0])


def extension(methods, d):
    """One boundary extension per direction for any of the three arms."""
    extra = set()
    for arm in _arms(d):
        scores = {e: aggregate(methods[f"{arm}@{e}"])["nmse"] for e in (.001, .01, .03, .1)}
        best = min(scores, key=scores.get)
        if best == .001 and scores[best] < scores[.01]:
            extra.add(.0001)
        if best == .1 and scores[best] < scores[.03]:
            extra.add(.3)
    return sorted(extra)


def choose_eta(screen, decisions, targets):
    # Only development rows enter here. Fixed baselines receive the same grid.
    for t in targets:
        d = decisions[t]
        for key, arm in zip((*FIXED, "chosen"), _arms(d)):
            names = [m for m in screen[t] if m.startswith(arm + "@")]
            d[key] = min(names, key=lambda m: aggregate(screen[t][m])["nmse"])
        d["tuned"] = True

    # Prefer a common eta when both choices are indistinguishable on the paired texts.
    if decisions["hif4"]["chosen"].split("@")[0] != decisions["mxfp4"]["chosen"].split("@")[0]:
        return
    options = []
    for t in TARGETS:
        d = decisions[t]
        best = d["chosen"]
        prefix = best.split("@")[0] + "@"
        ref = min(aggregate(screen[t][d[b]])["nmse"] for b in FIXED)
        err = aggregate(screen[t][best])["nmse"]
        options.append({m: aggregate(screen[t][m])["nmse"]/ref for m in screen[t] if m.startswith(prefix)
                        and (t in targets or m == best)
                        and (err >= ref or aggregate(screen[t][m])["nmse"] < ref)
                        and _close(screen[t][best], screen[t][m])})
    common = options[0].keys() & options[1].keys()
    if common:
        winner = min(common, key=lambda m: (max(o[m] for o in options), m))
        for t in targets:
            decisions[t]["chosen"] = winner


def comparisons(d):
    """Keep default controls, tuned controls, and matched-eta controls."""
    eta = d["chosen"].split("@")[1]
    return sorted({*map(_default, _arms(d)), d["chosen"], d["fixed"], d["walsh"],
                   f"walsh@{eta}", f"fixed@{eta}"})


def transfer_passed(rows, d):
    for base in FIXED:
        diff = paired(rows[d["chosen"]], rows[d[base]])
        if diff["delta"] >= 0 or diff["wins"] < 11:
            return False
    return True


def _run(args, pools):
    root, short = args.output, args.qualification
    dev = DEV[:1] if short else DEV
    transfer = TRANSFER[:1] if short else TRANSFER

    def stage(label, layers, plan):
        print(now(), label, plan, flush=True)
        jobs = {t: pools[t].submit(run_groups, root, args.c2, args.wiki, t, label,
                                   layers, methods, short) for t, methods in plan.items() if methods}
        result = {t: job.result() for t, job in jobs.items()}
        write_json({t: {k: aggregate(v) for k,v in arms.items()} for t, arms in result.items()},
                   root / f"{label}.json")
        return result

    screen = stage("screen", dev, {t: list(map(_default, FIXED + STRATEGIES)) for t in TARGETS})
    decisions = choose_search(screen)
    write_json(decisions, root / "initial.json")

    def tune(targets, suffix):
        if not targets:
            return
        grid = {t: [.03] if short else [.001, .03, .1] for t in targets}
        for step in ("grid", "boundary"):
            if not any(grid.values()):
                break
            plan = {t: [f"{m}@{e}" for e in values for m in _arms(decisions[t])]
                    for t, values in grid.items()}
            for t, methods in stage(f"eta_{suffix}_{step}", dev, plan).items():
                screen[t].update(methods)
            if short or step == "boundary":
                break
            grid = {t: extension(screen[t], decisions[t]) for t in targets}
        choose_eta(screen, decisions, targets)

    tune([t for t in TARGETS if short or decisions[t]["initial_gain"] <= 0], "screen")
    write_json(decisions, root / "before_transfer.json")
    other = stage("transfer", transfer, {t: comparisons(d) for t, d in decisions.items()})
    revisit = [t for t, d in decisions.items() if not d["tuned"] and not transfer_passed(other[t], d)]
    if revisit:
        for t in revisit:
            decisions[t]["reused_transfer"] = True
        tune(revisit, "transfer")
        missing = {t: sorted(set(comparisons(decisions[t])) - other[t].keys()) for t in revisit}
        if any(missing.values()):
            for t, methods in stage("transfer_extra", transfer, missing).items():
                other[t].update(methods)
    all_layers = {t: {m: screen[t][m] + rows for m, rows in group.items()} for t, group in other.items()}

    # No selection, budget or stopping decision may consume S1K measurements.
    write_json(decisions, root / "frozen.json")
    plan = {t: comparisons(d) for t, d in decisions.items()}
    if short:
        # Test the peak full-sequence path without accessing any held-out C2 activation.
        plan = {t: list(map(_default, ("walsh", "fixed", "single1"))) for t in TARGETS}
    s1k = stage("s1k", [0], plan)
    summary = write_report(root, dict(screen=screen, transfer=other, all=all_layers, s1k=s1k),
                           decisions, qualification=short)
    print(now(), "Completed", summary["verdicts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--c2", type=Path, required=True, help="Original C2 verified/report.json")
    parser.add_argument("--wiki", type=Path, required=True, help="Q30 WikiText-2 cache and measured metadata")
    parser.add_argument("--qualification", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3" or torch.cuda.device_count() != 2:
        raise RuntimeError("This study requires CUDA_VISIBLE_DEVICES=2,3")
    prior, meta = verify_sources(args.c2, args.wiki)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).parent
    paths = [*src.glob("joint_*.py"), *(src / f for f in
             ("unpair.py", "unpair_eval.py", "walsh.py", "mixh_fit.py", "regh.py", "calibration.py",
              "checkpoint.py", "../fixed_rotations.py", "../qwen3_mxfp4/fht32.py",
              "../qwen3_mxfp4/kernels.py", "../qwen3_mxfp4_r16x2/kernels.py",
              "../e2e_diag_reconstruction/core/moe_semantic_hif4.py",
              "../../../HiFloat4/hif4gptq/gptq/gptq_utils.py"))]
    write_json(dict(qualification=args.qualification, argv=sys.argv, pid=os.getpid(), started=now(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    code={str(p.resolve()): sha256(p) for p in paths}, source=prior["source"],
                    wiki=meta["wiki_hash"], s1k=prior["data"]["sha256"], torch=str(torch.__version__),
                    python=sys.executable, gpu=[torch.cuda.get_device_name(i) for i in range(2)],
                    seed=meta["seed"], random_seeds=SEEDS[:1] if args.qualification else SEEDS,
                    tp=1, gptq=dict(stats="a", blocksize=128, damping=.01, actorder=False),
                    scoring="FP64 paired residual, full rows, batch=4, chunk=8192",
                    acceptance=dict(atol=1e-9, rtol=1e-10)), root / "launch.json")
    with ExitStack() as stack:
        pools = {t: stack.enter_context(ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")))
                 for t in TARGETS}
        _run(args, pools)
    write_json(dict(finished=now(), elapsed=time.monotonic()-start, report=sha256(root / "summary.json")),
               root / "completed.json")


if __name__ == "__main__":
    main()
