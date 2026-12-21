"""D2 MMLU test evaluation. Model and projection audits are separate from scoring."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from . import q4q_mmlu as q
from .q4q_mmlu import now, read, require, sha, write

PREP = Path("/root/data/HiF4_Sp/results/unpair/q4q_mmlu_20261218/four_gpu_2341/prep")
OLD = Path("/root/data/lzl_program/sec_proj_quant/HiF4")
LENGTHS = Path("/root/data/HiF4_Sp/results/d2_mmlu_20261219/lengths")


def preflight(model, length, short):
    require(version("lm_eval") == "0.4.8", "Unexpected lm_eval version")
    dataset = PREP / "dataset.json"
    require(sha(dataset) == read(PREP / "plan.json")["files"][str(dataset)], dataset)
    data = read(dataset)
    require(len(data) == 57 and sum(v["test_count"] for v in data.values()) == 14042, dataset)
    tokenizer = sha(model / "tokenizer.json")
    config = sha(model / "tokenizer_config.json")
    matches = [v for v in map(read, LENGTHS.glob("*.json"))
               if v.get("tokenizer_sha256") == tokenizer and v.get("tokenizer_config_sha256") == config]
    require(len(matches) == 1 and matches[0]["data_sha256"] == sha(dataset), "Unverified MMLU tokenizer")
    evidence = matches[0]
    require(evidence["formal"]["peak"][0] <= length, "MMLU truncation")
    docs, signature = {}, hashlib.sha256()
    for subject in sorted(q.SHORT if short else data):
        rows = q.inputs(subject, data[subject])
        docs[subject] = rows[:40] if short else rows
        for i, (doc, text) in enumerate(docs[subject]):
            signature.update(json.dumps([subject, i, text, doc["answer"]]).encode())
    ref = PREP.parent / "block" / ("qualification" if short else "formal") / "verified.json"
    require(signature.hexdigest() == read(ref)["input_sha256"], "MMLU inputs changed")
    return docs, signature.hexdigest(), evidence


def execute(opts, folder, devices, args):
    gpu = devices[0]
    cwd = Path(f"/dev/shm/d2_mmlu_{gpu}")
    cwd.mkdir(exist_ok=True)
    env = dict(PYTHONPATH=f"{OLD}/3rdparty/vllm:{OLD}/3rdparty/lighteval/src:{OLD}",
               CUDA_VISIBLE_DEVICES=opts.gpu, HIF4_RUNTIME_TRACE_JSONL=str(folder / "runtime_trace.jsonl"),
               HF_HOME="/root/data/.cache/huggingface", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN",
               VLLM_PORT=str(24030 + 100 * gpu), MASTER_PORT=str(29930 + gpu),
               OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        (cwd / key).mkdir(exist_ok=True)
        env[key] = str(cwd / key)
    entry = [opts.entry] if opts.entry == "lm_eval" else [opts.entry, "lm_eval"]
    tasks = ["--tasks", ",".join("mmlu_" + s for s in q.SHORT), "--limit", "40"] if opts.qualification else [
        "--tasks", "mmlu"]
    argv = [sys.executable, "-u", "-m", *entry, "--model", "vllm", "--model_args", args,
            *tasks, "--num_fewshot", "5", "--batch_size", str(opts.batch), "--seed", "1234",
            "--log_samples", "--output_path", str(folder / "results")]
    job = dict(argv=argv, cwd=str(cwd), environment=env, gpu=opts.gpu, tp=len(devices), started=now(),
               script_sha256=sha(__file__), input_code_sha256=sha(q.__file__))
    with (folder / "output.log").open("xb") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        write(folder / "job.json", dict(job, pid=proc.pid))
        rc = proc.wait()
    write(folder / "job.json", dict(job, pid=proc.pid, finished=now(), exit_code=rc))
    (folder / "exit").write_text(f"{rc}\n")
    if rc:
        raise subprocess.CalledProcessError(rc, argv)


def verify(folder, args, batch, short, docs, signature):
    results = folder / "results"
    summary_path, = results.rglob("results_*.json")
    summary = read(summary_path)
    cfg = summary["config"]
    require(int((folder / "exit").read_text()) == 0 and cfg["model"] == "vllm" and cfg["model_args"] == args
            and int(cfg["batch_size"]) == batch and cfg["limit"] == (40 if short else None)
            and all(cfg[k] == 1234 for k in ("numpy_seed", "random_seed", "torch_seed", "fewshot_seed")), cfg)
    require(set(summary["configs"]) == {"mmlu_" + s for s in docs}, "Unexpected subjects")
    answers, counts, hashes = {}, {}, {}
    for subject, rows in docs.items():
        task = "mmlu_" + subject
        config = summary["configs"][task]
        require(summary["n-shot"][task] == 5 and config["test_split"] == "test"
                and config["fewshot_split"] == "dev" and config["dataset_name"] == subject, task)
        samples, = results.rglob(f"samples_{task}_*.jsonl")
        hashes[task] = sha(samples)
        hits = total = 0
        with samples.open() as f:
            for line in f:
                row = json.loads(line)
                i = int(row["doc_id"])
                key = f"{subject}/{i}"
                require(0 <= i < len(rows) and key not in answers, key)
                doc, text = rows[i]
                choices = {f"gen_args_{j}": {"arg_0": text, "arg_1": " " + c} for j, c in enumerate("ABCD")}
                require(row["doc"] == doc and row["arguments"] == choices, key)
                values = [float(x[0]) for x in row["filtered_resps"]]
                require(len(values) == 4 and all(map(math.isfinite, values)), key)
                answers[key] = int(max(range(4), key=values.__getitem__) == doc["answer"])
                require(answers[key] == float(row["acc"]), key)
                hits += answers[key]
                total += 1
        counts[subject] = [hits, total]
        require(total == len(rows) and abs(hits / total - summary["results"][task]["acc,none"]) < 1e-12, task)
    require(len(answers) == (80 if short else 14042), "MMLU coverage")
    acc = sum(answers.values()) / len(answers)
    if not short:
        require(abs(acc - summary["results"]["mmlu"]["acc,none"]) < 1e-10, "MMLU aggregate")
    trace = folder / "runtime_trace.jsonl"
    write(folder / "items.json", answers)
    write(folder / "verified.json", dict(split="test", qualification=short, passed=True, count=len(answers),
          correct=sum(answers.values()), accuracy=acc, per_subject=counts, input_sha256=signature,
          sample_sha256=hashes, metrics_sha256=sha(summary_path), trace_sha256=sha(trace) if trace.is_file() else None,
          tp=read(folder / "job.json")["tp"], verified=now()))
    print(now(), folder, len(answers), acc, flush=True)


def run(opts):
    devices = [int(i) for i in opts.gpu.split(",")]
    require(len(devices) in (1, 2) and len(set(devices)) == len(devices) and min(devices) >= 0, opts.gpu)
    require(opts.batch > 0 and 0 < opts.memory <= 1, (opts.batch, opts.memory))
    model, folder = opts.model.resolve(), opts.output.resolve()
    docs, signature, evidence = preflight(model, opts.max_model_len, opts.qualification)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "inputs.json", dict(input_sha256=signature, lengths=evidence, config_sha256=sha(model / "config.json")))
    args = (f"pretrained={model},dtype=auto,trust_remote_code=True,tensor_parallel_size={len(devices)},"
            f"max_model_len={opts.max_model_len},kv_cache_dtype=bfloat16,enforce_eager=True,"
            f"gpu_memory_utilization={opts.memory},max_num_seqs=128,max_num_batched_tokens=8192,seed=1234")
    if opts.backend:
        args += f",linear_backend={opts.backend}"
    if opts.moe_backend:
        args += f",moe_backend={opts.moe_backend}"
    execute(opts, folder, devices, args)
    verify(folder, args, opts.batch, opts.qualification, docs, signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, help="lm_eval or a frozen project module supporting the lm_eval subcommand")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="One GPU index or two comma-separated indices")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--memory", type=float, default=.65)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--backend", choices=("emulation",))
    parser.add_argument("--moe-backend", choices=("emulation",))
    parser.add_argument("--qualification", action="store_true")
    run(parser.parse_args())
