"""Recheck the frozen C3 random-g strategy at 128 x 2048, then full S1K if needed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from ..reasoning_trace_calibration.artifacts import now, read_json, sha256, write_json
from .checkpoint import Checkpoint
from .joint_diagnostics import ranks, training_metrics
from .joint_eval import (SEEDS, Group, check_gpu, load_group, qdq_native_nvfp4,
                         verify_sources, wiki_inputs)
from .joint_metrics import aggregate, paired
from .joint_prefix import load_shard, prepare_tokens, replay

TARGETS = ("hif4", "mxfp4")
LAYERS = (7, 15, 23)
ARMS = ("walsh", "fixed", "random1")


def methods(target):
    return [f"{m}@{eta}" for eta in ((.01, .001) if target == "mxfp4" else (.01,)) for m in ARMS]


def passes(diffs):
    return all(diffs[key]["delta"] < 0 and 2*diffs[key]["wins"] > diffs[key]["layers"]
               for key in ("walsh@0.01", "fixed@0.01"))


def summarize(rows, target):
    by = {m: [r for r in rows if r["method"] == m] for m in methods(target)}
    table = {m: aggregate(values) for m, values in by.items()}
    contrasts = {}
    for key in by:
        arm, eta = key.split("@")
        if arm != "random1":
            contrasts[key] = paired(by[f"random1@{eta}"], by[key])
    return dict(methods=table, paired=contrasts, passed=passes(contrasts))


def make_group(root, ck, meta, wiki, spec, shards, layer, target, device):
    folder = root / target / f"layer{layer:02}"
    folder.mkdir(parents=True)
    names, weights, inv, digest = load_group(ck, layer, wiki, meta, device)
    records = [shards[i][layer] for i in range(2)]
    if [rec["rank"] for rec in records] != [0, 1]:
        raise ValueError("Changed shard order")
    x = torch.cat([load_shard(root, rec, device) for rec in records])
    pairs = [(v, qdq_native_nvfp4(v, inv)) for v in x.split(spec["lengths"])]
    split = spec["split"]
    train, validation = pairs[:split], pairs[split:]
    previous = None
    if spec["stage"] == "wiki":
        previous, validation, _ = wiki_inputs(wiki, meta, layer, inv)
    n = sum(len(v) for v, s in train)
    nv = sum(len(v) for v, s in validation)
    if spec["stage"] == "wiki" and (n, nv) != (262144, 1500):
        raise ValueError("Expected 128 x 2048 and the previous eight paragraphs")
    if spec["stage"] == "s1k" and not spec["qualification"] and (n, nv) != (1272746, 326065):
        raise ValueError("Incomplete full S1K input")
    write_json(dict(names=names, weights=digest, inv=inv.item(), source=records, pid=os.getpid(),
                    validation_cache=meta["layers"][str(layer)] if previous else None,
                    train_rows=n, validation_rows=nv), folder / "inputs.json")
    print("evaluating", target, layer, "train", n, "validation", nv, "pid", os.getpid(), flush=True)
    return Group(folder, layer, target, names, weights, train, validation), previous


@torch.inference_mode()
def run_target(root, prior, meta, wiki, reference, layers, rank, spec, shards):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    target = TARGETS[rank]
    seeds = SEEDS[:1] if spec["qualification"] else SEEDS
    rows, old, details, train = [], [], {}, []
    with Checkpoint(prior["path"]) as ck:
        for layer in layers:
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            group, small = make_group(root, ck, meta, wiki, spec, shards, layer, target, device)
            if spec["qualification"]:
                check_gpu(group)
            new = group.run(methods(target), seeds)
            if len(new) != (2+len(seeds))*(2 if target == "mxfp4" else 1):
                raise ValueError("Incomplete method coverage")
            rows.extend(new)
            train.extend(training_metrics(group, new))
            print("frozen models verified", target, layer, "replaying candidate ranks", flush=True)
            info = dict(current=ranks(group, group.train, group.folder, seeds, "current"))
            if small is not None:
                folder = reference / "screen" / target / f"layer{layer:02}"
                info["previous"] = ranks(group, small, folder, seeds, "previous")
                for stage in (["screen", "eta_screen_grid"] if target == "mxfp4" else ["screen"]):
                    path = reference / stage / target / f"layer{layer:02}" / "rows.json"
                    raw = [r for r in read_json(path) if r["method"] in methods(target)
                           and (r["seed"] is None or r["seed"] in seeds)]
                    if any(r["energy"] != new[0]["energy"] or r["activation_energy"] != new[0]["activation_energy"]
                           for r in raw):
                        raise ValueError(f"Changed validation reference vs {path}")
                    old.extend(raw)
            folder = group.folder
            del group, small
            info.update(elapsed=time.monotonic()-start, allocated=torch.cuda.memory_allocated(),
                        peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.memory_reserved())
            details[layer] = info
            write_json(info, folder / "completed.json")
            print("finished", target, layer, info, flush=True)
    result = summarize(rows, target)
    if old:
        result["previous"] = summarize(old, target)
    result["layers"] = details
    result["train"] = {}
    for m in methods(target):
        sel = [r for r in train if r["method"] == m]
        result["train"][m] = 100*sum(r["sse"] for r in sel)/sum(r["energy"] for r in sel)
    return result


def report(root, results, short):
    lines = ["# Q30 联合旋转搜索校准规模复测", "",
             "流程短测，不能用于效果判断。" if short else
             "WikiText-2 从训练集抽取 128 个不重叠的 2048-token 窗口，沿用旧版 8 段留出输入。"
             "旧校准为 24 个段落，规模、训练文本、上下文长度和前缀计算设备均有变化。",
             "固定标准 H 起点、随机 g 个候选和分块 UnPair。表内均为 NMSE (%)，参照为原生 NVFP4。"
             "方法末尾为 η，GPTQ 用 A 统计、阻尼 0.01。负差值表示搜索更好。", ""]
    for stage, targets in results.items():
        for target, data in targets.items():
            lines += [f"## {stage} · {target}", "",
                      "|方法|校准 BF16|留出激活|连续投影|GPTQ FP32|GPTQ BF16|旧校准 BF16 留出|",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for m, a in data["methods"].items():
                old = f"{data['previous']['methods'][m]['nmse']:.7f}" if "previous" in data else "—"
                lines += [f"|{m}|{data['train'][m]:.7f}|{a['activation']:.7f}|{a['continuous']:.7f}|"
                          f"{a['gptq']:.7f}|{a['nmse']:.7f}|{old}|"]
            lines += ["", "|搜索减同 η 对照|差值 (百分点)|按文本配对 95% 区间|改善层数|",
                      "|---|---:|---:|---:|"]
            for m, a in data["paired"].items():
                lines += [f"|{m}|{a['delta']:+.7f}|[{a['low']:+.7f}, {a['high']:+.7f}]|{a['wins']}/{a['layers']}|"]
            lines += ["", "|层|校准 J 与留出激活 ρ|校准 J 与留出连续投影 ρ|原校准两项 ρ|",
                      "|---|---:|---:|---:|"]
            for layer, rec in data["layers"].items():
                cur, old = rec["current"], rec.get("previous")
                desc = f"{old['J_vs_activation']:.4f} / {old['J_vs_output']:.4f}" if old else "—"
                lines += [f"|{layer}|{cur['J_vs_activation']:.4f}|{cur['J_vs_output']:.4f}|{desc}|"]
            lines += ["", "主比较 η=0.01，同时低于标准 H 和固定 RegH 或 MixH，且分别改善过半层。"
                      + ("达到本轮条件。" if data["passed"] else "未达到本轮条件。"), ""]
    lines += ["MXFP4 的 η=0.001 单列，不用于触发条件。相关系数按层计算，候选不含原始 H。"
              "区间仅反映文本重采样波动，不能证明整网任务收益。"]
    write_json(results, root / "summary.json")
    (root / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(args):
    root = args.output.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3" or torch.cuda.device_count() != 2:
        raise ValueError("Expected the two designated GPUs 2 and 3")
    prior, meta = verify_sources(args.c2, args.wiki)
    baseline = read_json(args.reference / "launch.json")
    code = baseline["code"]
    if (baseline["qualification"] or baseline["source"] != prior["source"]
            or not (args.reference / "completed.json").is_file()
            or any(sha256(Path(p)) != h for p, h in code.items())):
        raise ValueError("C3 source or reference has changed")
    src = Path(__file__).parent
    for p in [*src.glob("joint_*.py"), src / "layers.py", src / "operands.py",
              src / "../qwen3_mxfp4/format.py"]:
        code[str(p.resolve())] = sha256(p)
    for target in TARGETS:
        for idx in LAYERS:
            for stage in (["screen", "eta_screen_grid"] if target == "mxfp4" else ["screen"]):
                folder = args.reference / stage / target / f"layer{idx:02}"
                for p in [folder / "rows.json", folder / "scores.json", *folder.glob("trace_random_0.01_*.json")]:
                    code[str(p.resolve())] = sha256(p)
    if shutil.disk_usage(root.parent).free < (6 if args.qualification else 26)*2**30:
        raise OSError("Insufficient space for native prefix caches and frozen models")
    root.mkdir()
    launch = dict(qualification=args.qualification, argv=sys.argv, pid=os.getpid(), started=now(),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  code=code, source=prior["source"], previous=args.reference.as_posix(), torch=str(torch.__version__),
                  python=sys.executable, gpu=[torch.cuda.get_device_name(i) for i in range(2)], tp=1,
                  primary_eta=.01, extra_mxfp4_eta=.001, gptq=baseline["gptq"],
                  random_seeds=SEEDS[:1] if args.qualification else SEEDS,
                  rule="S1K for each format unless random g at 0.01 beats both matched controls in pooled BF16 NMSE and a majority of layers.")
    write_json(launch, root / "launch.json")
    results = {}
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")))
                 for _ in TARGETS]
        for stage in ("wiki", "s1k"):
            active = [i for i, t in enumerate(TARGETS)
                      if stage == "wiki" or args.qualification or not results["wiki"][t]["passed"]]
            if not active:
                break
            layers = LAYERS if not args.qualification else ((7,) if stage == "wiki" else (1, 2))
            path = root / stage
            path.mkdir()
            spec = prepare_tokens(path, prior, args.wiki, stage, args.qualification)
            print(now(), stage, "targets", active, "layers", layers, "tokens", sum(spec["lengths"]),
                  "digest", spec["digest"], flush=True)
            prefix_jobs = [pool.submit(replay, path, prior, meta, layers, i, spec) for i, pool in enumerate(pools)]
            shards = [job.result() for job in prefix_jobs]
            jobs = {TARGETS[i]: pools[i].submit(run_target, path, prior, meta, args.wiki, args.reference,
                                                 layers, i, spec, shards) for i in active}
            results[stage] = {t: job.result() for t, job in jobs.items()}
            report(root, results, args.qualification)
            print(now(), "completed", stage, {t: r["passed"] for t, r in results[stage].items()}, flush=True)
    write_json(dict(finished=now(), summary=sha256(root / "summary.json"),
                    report=sha256(root / "REPORT.md")), root / "completed.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--c2", required=True, type=Path)
    parser.add_argument("--wiki", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--qualification", action="store_true")
    run(parser.parse_args())
