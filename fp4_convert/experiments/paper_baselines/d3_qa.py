"""D3 paper QA with the original lm_eval tasks and pinned H10 inputs."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from . import q4q_qa_val as qa
from .q4q_mmlu import now, read, require, sha, write

OLD = Path("/root/data/lzl_program/sec_proj_quant/HiF4")
MANIFEST = OLD / "Native_NVFP4_HiF4_Linear_Puncture/results/appendix_q30_hif4/20261129/data/qa_manifest.json"
MANIFEST_SHA = "acd4e9118dffaca8c9196661511b43c886dfd05d205833157e364e269438336d"
CHECKOUTS = {
    "fp4_convert.experiments.appendix_q4q_fixed_rotations.entry": OLD,
    "fp4_convert.experiments.paper_baselines.entry": Path(__file__).resolve().parents[3],
}


def preflight(short):
    require(version("lm_eval") == "0.4.8", "Unexpected lm_eval version")
    require(sha(MANIFEST) == MANIFEST_SHA, MANIFEST)
    manifest = read(MANIFEST)
    docs, signature = {}, hashlib.sha256()
    for name, spec in manifest.items():
        # ARC and OpenBookQA use test. BoolQ has no public test labels.
        for cached in spec["actual_cache_files"][spec["eval_split"]]:
            require(sha(cached["path"]) == cached["sha256"], cached["path"])
        ref = spec["reference_inputs"]
        require(sha(ref["samples"]) == ref["sha256"], name)
        with Path(ref["samples"]).open("rb") as f:
            lines = list(f)
        require(len(lines) == ref["count"] == spec["count"], name)
        docs[name] = []
        for i, line in enumerate(lines[:qa.SHORT] if short else lines):
            row = json.loads(line)
            require(row["doc_id"] == i, (name, i))
            docs[name].append(row)
            signature.update(line)
    return manifest, docs, signature.hexdigest()


def execute(opts, folder, model_args, devices, docs):
    gpu = devices[0]
    checkout = CHECKOUTS[opts.entry]
    cwd = Path(f"/dev/shm/d3_qa_{gpu}")
    cwd.mkdir(exist_ok=True)
    env = dict(PYTHONPATH=f"{OLD}/3rdparty/vllm:{OLD}/3rdparty/lighteval/src:{checkout}",
               CUDA_VISIBLE_DEVICES=opts.gpu, HIF4_RUNTIME_TRACE_JSONL=str(folder / "runtime_trace.jsonl"),
               HF_HOME="/root/data/.cache/huggingface", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN",
               VLLM_PORT=str(25030 + 100 * gpu), MASTER_PORT=str(29940 + gpu),
               OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        (cwd / key).mkdir(exist_ok=True)
        env[key] = str(cwd / key)
    argv = [sys.executable, "-u", "-m", opts.entry, "lm_eval", "--model", "vllm", "--model_args", model_args,
            "--tasks", ",".join(docs), "--num_fewshot", "0", "--batch_size", "128", "--seed", "1234",
            "--log_samples", "--output_path", str(folder / "results")]
    if opts.qualification:
        argv.extend(["--limit", str(qa.SHORT)])
    job = dict(argv=argv, cwd=str(cwd), environment=env, gpu=opts.gpu, tp=len(devices), started=now(),
               qualification=opts.qualification, kind="qa", seed=1234, counts={t: len(rows) for t, rows in docs.items()},
               manifest=str(MANIFEST), manifest_sha256=MANIFEST_SHA, script_sha256=sha(__file__),
               input_code_sha256=sha(qa.__file__), entry_sha256=sha(checkout.joinpath(*opts.entry.split(".")).with_suffix(".py")))
    with (folder / "output.log").open("xb") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        write(folder / "job.json", dict(job, pid=proc.pid))
        rc = proc.wait()
    write(folder / "job.json", dict(job, pid=proc.pid, finished=now(), exit_code=rc))
    (folder / "exit").write_text(f"{rc}\n")
    if rc:
        raise subprocess.CalledProcessError(rc, argv)


def check_summary(summary, model_args, short, manifest):
    cfg = summary["config"]
    require(cfg["model"] == "vllm" and cfg["model_args"] == model_args and int(cfg["batch_size"]) == 128
            and cfg["limit"] == (qa.SHORT if short else None)
            and all(cfg[k] == 1234 for k in ("numpy_seed", "random_seed", "torch_seed", "fewshot_seed")), cfg)
    require(summary["configs"] == {t: spec["task_config"] for t, spec in manifest.items()}, "QA task settings")
    require(summary["n-shot"] == dict.fromkeys(manifest, 0), "QA shot count")
    for name, spec in manifest.items():
        total = spec["count"]
        require(summary["n-samples"][name] == dict(original=total, effective=qa.SHORT if short else total), name)


def check_task(name, refs, lines, metrics):
    hits = {}
    for line in lines:
        row = json.loads(line)
        i = row["doc_id"]
        require(i not in hits and 0 <= i < len(refs), (name, i))
        ref = refs[i]
        require(all(row[k] == ref[k] for k in ("doc_hash", "prompt_hash", "target_hash")), (name, i, "hash"))
        require(row["filter"] == "none" and row["resps"] == [[r] for r in row["filtered_resps"]],
                (name, i, "responses"))
        hits[i] = qa.check_item(name, ref["doc"], row)
    require(len(hits) == len(refs), (name, "missing items"))
    metric = "acc" if name == "boolq" else "acc_norm"
    require(abs(sum(hits.values()) / len(refs) - metrics[metric + ",none"]) < 1e-12, (name, metric))
    return hits


def verify(folder, model_args, short, manifest, docs, signature):
    require(int((folder / "exit").read_text()) == 0, "lm_eval exit")
    results = folder / "results"
    path, = results.rglob("results_*.json")
    summary = read(path)
    check_summary(summary, model_args, short, manifest)
    scores, counts, answers, hashes = {}, {}, {}, {}
    for name, refs in docs.items():
        samples, = results.rglob(f"samples_{name}_*.jsonl")
        with samples.open("rb") as f:
            hits = check_task(name, refs, f, summary["results"][name])
        hashes[name] = sha(samples)
        answers.update({f"{name}/{i}": hit for i, hit in hits.items()})
        counts[name] = [sum(hits.values()), len(hits)]
        scores[name] = sum(hits.values()) / len(hits)
    trace = folder / "runtime_trace.jsonl"
    write(folder / "items.json", answers)
    write(folder / "verified.json", dict(qualification=short, passed=True, count=len(answers), counts=counts,
          scores=scores, input_sha256=signature, sample_sha256=hashes, metrics_sha256=sha(path),
          trace_sha256=sha(trace) if trace.is_file() else None, tp=read(folder / "job.json")["tp"], verified=now()))
    print(now(), folder, scores, flush=True)


def run(opts):
    devices = [int(i) for i in opts.gpu.split(",")]
    require(len(devices) in (1, 2) and len(set(devices)) == len(devices) and min(devices) >= 0, opts.gpu)
    model, folder = opts.model.resolve(), opts.output.resolve()
    require((model / "config.json").is_file(), model)
    manifest, docs, signature = preflight(opts.qualification)
    folder.mkdir(parents=True, exist_ok=False)
    model_args = (f"pretrained={model},dtype=auto,trust_remote_code=True,tensor_parallel_size={len(devices)},"
                  "max_model_len=4096,kv_cache_dtype=bfloat16,enforce_eager=False,gpu_memory_utilization=0.90,"
                  "max_num_seqs=128,max_num_batched_tokens=8192,seed=1234")
    execute(opts, folder, model_args, devices, docs)
    verify(folder, model_args, opts.qualification, manifest, docs, signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, choices=CHECKOUTS)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="One GPU index or two comma-separated indices")
    parser.add_argument("--qualification", action="store_true")
    run(parser.parse_args())
