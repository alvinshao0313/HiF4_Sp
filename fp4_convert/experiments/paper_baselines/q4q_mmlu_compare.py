"""Finish the two concurrent Q4Q MMLU runs and apply the agreed paired comparison."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import psutil

from q4q_mmlu import now, read, require, sha, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def await_predecessor(folder, label, owner=None):
    # Wait only for the existing launch shell. Each launch records its child's
    # exit status before the shell exits. The shells are not our child processes.
    receipt = folder / f"{label}.exit"
    if not receipt.exists():
        owner = owner or folder
        pid = int((owner / "tmux.pid").read_text())
        try:
            launcher = psutil.Process(pid)
            if not receipt.exists():
                require(str(owner) in " ".join(launcher.cmdline()), "Unexpected launcher")
                launcher.wait()
        except psutil.NoSuchProcess:
            if not receipt.exists():
                raise
    require(int(receipt.read_text()) == 0, receipt)


def execute(folder, name, argv, env):
    log = folder / (name + ".log")
    job = dict(argv=argv, gpu=int(env["CUDA_VISIBLE_DEVICES"]), started=now(),
               pythonpath=env["PYTHONPATH"], cwd=str(folder))
    print(now(), folder.name, name, "GPU", job["gpu"], flush=True)
    with log.open("xb") as out:
        child = subprocess.Popen(argv, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        write(folder / (name + ".json"), dict(job, pid=child.pid))
        code = child.wait()
    (folder / (name + ".exit")).write_text(f"{code}\n")
    write(folder / (name + ".json"), dict(job, pid=child.pid, finished=now(), exit_code=code))
    require(code == 0, log)


def mx_conversion(root, name, env):
    plan = read(root / "prep/plan.json")
    method = "pair" if name == "mx_pair" else "unpair"
    folder = root / name
    for short in (True, False):
        path = folder / ("short_model" if short else "conversion")
        # The original H10 ablation holds XR fixed in both arms.
        cmd = [sys.executable, "-u", "-m", "fp4_convert.experiments.paper_baselines.q4q_mx",
               plan["models"]["nv"], "--h10", plan["reference"], "--method", method,
               "--stats", "xr", "--output", str(path)]
        if short:
            cmd.append("--qualification")
        execute(folder, "short_convert" if short else "convert", cmd, env)
        metrics = read(path / "layers.json")
        require(len(metrics) == (4 if short else 32)
                and sum(row["projections"] for row in metrics) == (25 if short else 200), path)
        recipe = read(path / ("calibration" if short else "model/paper_metadata") / "recipe.json")
        require(sum(recipe["tokens"]) == (38034 if short else 1297673)
                and recipe["settings"]["group_size"] == 32 and recipe["settings"]["rotation"] == "H32_mix"
                and recipe["gptq_input"] == "FP32 XR32 before QDQ"
                and (recipe["groups"][0]["delta_norm"] > 0) == (method == "unpair"), path)


def evaluate(root, name, gpu):
    folder = root / name
    folder.mkdir(exist_ok=True)
    pair_owner = read(root / "prep/plan.json").get("pair_owner")
    if name == "nv":
        await_predecessor(folder, "run")
    elif name == "pair" and pair_owner:
        # An earlier run can still be finishing H10 after its NV arm failed.
        # Consume only H10's own receipt, never repeat its conversion or evaluation.
        owner = Path(pair_owner)
        require(folder.resolve() == (owner / "pair").resolve(), "Different H10 run")
        await_predecessor(folder, "run", owner)
    else:
        if name == "pair":
            await_predecessor(folder, "convert")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        if name in ("mx_pair", "mx_block"):
            # H10 and HiF4 use the frozen December 17 checkout. MXFP4 needs the
            # H32_mix entry in this checkout, sharing exactly the same vLLM extension.
            env["PYTHONPATH"] = env["PYTHONPATH"].rsplit(":", 1)[0] + ":" + str(REPO)
            mx_conversion(root, name, env)
        execute(folder, "run", [sys.executable, "-u", str(HERE/"q4q_mmlu.py"), str(root), name], env)
    result = read(folder / "summary.json")
    require(result["passed"] and result["count"] == 14042 and not result["qualification"], name)
    print(now(), name, result["correct"], "/", result["count"], flush=True)
    return gpu


def compare(root, pair, candidate):
    a, b = [read(root/name/"summary.json") for name in (pair, candidate)]
    require(a["input_sha256"] == b["input_sha256"] and a["count"] == b["count"] == 14042,
            "Different questions or prompts")
    x, y = [read(root/name/"formal/items.json") for name in (pair, candidate)]
    require(x.keys() == y.keys() and len(x) == 14042 and sum(x.values()) == a["correct"]
            and sum(y.values()) == b["correct"], "Unmatched answers")
    won = sum(y[k] > x[k] for k in x)
    lost = sum(y[k] < x[k] for k in x)
    n = len(x)
    # Resampling the three possible paired outcomes is equivalent to resampling questions.
    draws = np.random.default_rng(1234).multinomial(n, [won/n, lost/n, (n-won-lost)/n], size=10000)
    ci = np.percentile(100 * (draws[:,0] - draws[:,1]) / n, [2.5, 97.5]).tolist()
    return dict(reference=pair, candidate=candidate, n=n, won=won, lost=lost, net=won-lost,
                gain_pp=100 * (won-lost) / n, paired_bootstrap_95_pp=ci)


def needs_mx(delta):
    # Compare exact counts before rounding. 0.5 percentage points = 1/200.
    return 200 * delta["net"] < delta["n"]


def run(root):
    plan = read(root / "prep/plan.json")
    state = dict(status="running", started=now(), pid=os.getpid(), completed=[], comparisons=[],
                 assigned={"nv":1, "pair":0}, trigger="block minus pair < 0.5 percentage points",
                 code={p.name: sha(p) for p in HERE.glob("q4q_m*.py")}, files=plan["models"])
    status = root / "comparison.json"
    write(status, state)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = {pool.submit(evaluate, root, name, gpu):name for name,gpu in state["assigned"].items()}
            pending = ["block", "full"]
            free = []
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for job in done:
                    name = running.pop(job)
                    free.append(job.result())
                    state["completed"].append(name)
                if {"pair", "block"}.issubset(state["completed"]) and "triggered" not in state:
                    delta = compare(root, "pair", "block")
                    state["comparisons"].append(delta)
                    state["triggered"] = needs_mx(delta)
                    if state["triggered"]:
                        pending.extend(["mx_pair", "mx_block"])
                while pending and free:
                    gpu, name = free.pop(0), pending.pop(0)
                    state["assigned"][name] = gpu
                    running[pool.submit(evaluate, root, name, gpu)] = name
                write(status, state)
        require(set(("pair", "nv", "block", "full")).issubset(state["completed"]), "Missing HiF4 run")
        state["comparisons"].extend([compare(root, "nv", "pair"), compare(root, "pair", "full")])
        if state["triggered"]:
            state["comparisons"].extend([compare(root, "nv", "mx_pair"), compare(root, "mx_pair", "mx_block")])
        state["scores"] = {name:read(root / name / "summary.json")["accuracy"] for name in state["completed"]}
        state["status"] = "completed_verified"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        write(status, dict(state, finished=now()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
