"""Select among Q4Q HiF4 models on MMLU validation with the frozen lm_eval runner."""
import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import yaml

from . import q4q_mmlu as q
from .q4q_mmlu import now, read, require, sha, write

PREP = Path("/root/data/HiF4_Sp/results/unpair/q4q_mmlu_20261218/four_gpu_2341/prep")
CHECKOUT = Path("/root/data/lzl_program/sec_proj_quant/HiF4")
GROUP = "q4q_mmlu_validation"
SHORT = 2


def prompt(doc):
    choices = "\n".join(k + ". " + s for k, s in zip("ABCD", doc["choices"]))
    return doc["question"].strip() + "\n" + choices + "\nAnswer:"


def question_key(doc):
    # Cross-split overlap uses only text and ordered choices, never test labels or scores.
    return tuple(" ".join(s.split()).lower() for s in (doc["question"], *doc["choices"]))


def prepare(folder, short):
    require(version("lm_eval") == "0.4.8", "Unexpected lm_eval version")
    require(sha(PREP / "plan.json") == read(PREP / "preflight.json")["plan"], "MMLU plan")
    plan = read(PREP / "plan.json")
    for path, digest in plan["files"].items():
        if not path.endswith(".safetensors"):
            require(sha(path) == digest, path)
    data = read(PREP / "dataset.json")
    docs, other = {}, defaultdict(list)
    fingerprint = hashlib.sha256()
    for subject, spec in sorted(data.items()):
        task = q.TASKS / f"mmlu_{subject}.yaml"
        require(sha(task) == spec["yaml_sha256"], task)
        desc = yaml.safe_load(task.read_text())["description"]
        rows = {}
        for split in ("dev", "test", "validation"):
            path = Path(spec["dir"]) / f"mmlu_no_train-{split}.arrow"
            if split == "validation":
                fingerprint.update(subject.encode())
                fingerprint.update(path.read_bytes())
            else:
                require(sha(path) == spec["sha256"][split], path)
            with pa.memory_map(str(path)) as fp:
                rows[split] = pa.ipc.open_stream(fp).read_all().to_pylist()
            if split != "validation":
                for i, doc in enumerate(rows[split]):
                    other[question_key(doc)].append(f"{split}/{subject}/{i}")
        require(len(rows["dev"]) == 5 and len(rows["test"]) == spec["test_count"], subject)
        for i, doc in enumerate(rows["validation"]):
            # lm_eval first_n excludes the question itself (college_physics/5).
            demos = "".join(prompt(d) + " " + "ABCD"[d["answer"]] + "\n\n"
                            for d in rows["dev"] if d != doc)
            docs[f"{subject}/{i}"] = (doc, desc + demos + prompt(doc))
    require(len(data) == 57 and len(docs) == 1531, "MMLU validation scope")
    require(fingerprint.hexdigest() == "a9f21c4808a791fbe5a23437d5f9c39c0024fd5fd5fded31deddac43e0ad80e0",
            "Validation Arrow files changed")
    overlap = {k: other[question_key(d)] for k, (d, _) in docs.items() if question_key(d) in other}
    require(len(overlap) == 29, "Validation overlap changed")
    write(folder / "overlap.json", overlap)
    # Group-level override of the official task configs, without editing installed YAML.
    group = dict(group=GROUP, task=["mmlu_" + s for s in sorted(data)], test_split="validation",
                 aggregate_metric_list=[dict(metric="acc", weight_by_size=True)])
    (folder / "tasks").mkdir()
    (folder / "tasks" / "validation.yaml").write_text(yaml.safe_dump(group))
    selected = {k: v for k, v in docs.items() if not short or int(k.split("/")[1]) < SHORT}
    return plan, selected, overlap


def check_model(plan, model):
    ref = Path(plan["reference"])
    original = read(ref / "recipe.json")
    recipe = read(model / "paper_metadata/recipe.json")
    receipt = read(ref / "verified.json")
    for file in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "chat_template.jinja"):
        require(sha(model / file) == receipt["artifact_sha256"][file], file)
    cfg = read(model / "config.json")["quantization_config"]
    method = cfg["weight_method"]
    require(method in {"r64_gptq", "r64_unpair_gptq"}
            and cfg == dict(read(ref / "config.json")["quantization_config"], weight_method=method)
            and all(recipe[k] == original[k] for k in ("source", "sample_ids", "tokens", "corpus", "settings"))
            and recipe["scope_complete"] and set(recipe["weights"]) == set(original["weights"]), model)
    meta = read(model / "conversion.json")
    require(meta["status"] == "completed_verified" and meta["complete"] and meta["forward_save_reload_exact"]
            and meta["converted_projections"] == 200, model)
    files = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    identity = {f: sha(model / f) for f in sorted(files)}
    require(identity and identity == meta["shards_sha256"], "Weight identity changed")
    return dict(weights=identity, recipe=sha(model / "paper_metadata/recipe.json"), model=str(model))


def evaluate(folder, gpu, args, short, *, fewshot=5, limit=SHORT):
    work = Path(f"/dev/shm/q4q_val_{gpu}")
    work.mkdir(exist_ok=True)
    env = dict(PYTHONPATH=f"{CHECKOUT}/3rdparty/vllm:{CHECKOUT}/3rdparty/lighteval/src:{CHECKOUT}",
               HF_HOME="/root/data/.cache/huggingface", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
               VLLM_ATTENTION_BACKEND="FLASH_ATTN", VLLM_PORT=str(23030 + 100 * gpu), MASTER_PORT=str(29830 + gpu),
               HIF4_RUNTIME_TRACE_JSONL=str(folder / "runtime_trace.jsonl"))
    for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        (work / key).mkdir(exist_ok=True)
        env[key] = str(work / key)
    argv = [sys.executable, "-u", "-m", "fp4_convert.experiments.appendix_q4q_fixed_rotations.entry", "lm_eval",
            "--model", "vllm", "--model_args", args, "--tasks", str(folder / "tasks"), "--num_fewshot", str(fewshot),
            "--batch_size", "128", "--seed", "1234", "--log_samples", "--output_path", str(folder / "results")]
    if short:
        argv.extend(["--limit", str(limit)])
    job = dict(argv=argv, cwd=str(work), gpu=gpu, tp=1, started=now(), environment=env,
               script_sha256=sha(__file__), base_sha256=sha(q.__file__))
    with (folder / "output.log").open("xb") as log:
        proc = subprocess.Popen(argv, cwd=work, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        write(folder / "job.json", dict(job, pid=proc.pid))
        rc = proc.wait()
    (folder / "exit").write_text(f"{rc}\n")
    write(folder / "job.json", dict(job, pid=proc.pid, finished=now(), exit_code=rc))
    if rc:
        raise subprocess.CalledProcessError(rc, argv)


def verify(folder, plan, args, docs, overlap, short):
    trace = q.verify_trace(plan, "block", folder)
    results = folder / "results"
    path, = results.rglob("results_*.json")
    summary = read(path)
    cfg = summary["config"]
    require(cfg["model"] == "vllm" and cfg["model_args"] == args and int(cfg["batch_size"]) == 128
            and cfg["limit"] == (SHORT if short else None)
            and all(cfg[k] == 1234 for k in ("numpy_seed", "random_seed", "torch_seed", "fewshot_seed")), cfg)
    answers, counts, hashes = {}, {}, {}
    signature = hashlib.sha256()
    for task, config in sorted(summary["configs"].items()):
        subject = config["dataset_name"]
        require(task == "mmlu_" + subject and config["test_split"] == "validation"
                and config["fewshot_split"] == "dev" and summary["n-shot"][task] == 5, task)
        samples, = results.rglob(f"samples_{task}_*.jsonl")
        hashes[task] = sha(samples)
        hits = total = 0
        # U+0085 occurs inside nutrition/4. Only LF separates JSONL records.
        with samples.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                key = f"{subject}/{row['doc_id']}"
                doc, text = docs[key]
                choices = {f"gen_args_{j}": {"arg_0": text, "arg_1": " " + c} for j, c in enumerate("ABCD")}
                require(key not in answers and row["doc"] == doc and row["arguments"] == choices, key)
                logprobs = [float(x[0]) for x in row["filtered_resps"]]
                require(len(logprobs) == 4 and all(map(math.isfinite, logprobs)), key)
                answers[key] = int(max(range(4), key=logprobs.__getitem__) == doc["answer"])
                require(answers[key] == float(row["acc"]), key)
                hits += answers[key]
                total += 1
        counts[subject] = [hits, total]
        require(abs(hits / total - summary["results"][task]["acc,none"]) < 1e-12, task)
    require(answers.keys() == docs.keys() and len(counts) == 57, "Incomplete validation results")
    for key, (doc, text) in docs.items():
        signature.update(json.dumps([key, text, doc["answer"]]).encode())
    acc = sum(answers.values()) / len(answers)
    require(abs(acc - summary["results"][GROUP]["acc,none"]) < 1e-10, GROUP)
    unique = [v for k, v in answers.items() if k not in overlap]
    write(folder / "items.json", answers)
    report = dict(split="validation", qualification=short, passed=True, count=len(answers),
                  correct=sum(answers.values()), accuracy=acc, per_subject=counts,
                  excluding_test_dev_overlap=dict(count=len(unique), correct=sum(unique), accuracy=sum(unique)/len(unique)),
                  input_sha256=signature.hexdigest(), sample_sha256=hashes, metrics_sha256=sha(path),
                  trace_sha256=trace, identity=read(folder / "identity.json"), verified=now())
    write(folder / "verified.json", report)
    print(now(), folder, len(answers), acc, flush=True)


def run(model, gpu, folder, short):
    folder.mkdir(parents=True, exist_ok=False)
    plan, docs, overlap = prepare(folder, short)
    write(folder / "identity.json", check_model(plan, model))
    args = q.model_args({"models": {"candidate": str(model)}}, "candidate")
    evaluate(folder, gpu, args, short)
    verify(folder, plan, args, docs, overlap, short)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", action="store_true")
    options = parser.parse_args()
    run(options.model.resolve(), options.gpu, options.output.resolve(), options.qualification)
