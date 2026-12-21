"""Q4Q, original MMLU. Run one TP1 model at a time on each assigned device."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import yaml

TASKS = Path(sys.prefix) / "lib/python3.11/site-packages/lm_eval/tasks/mmlu/default"
SHORT = ("high_school_european_history", "college_medicine")
NV_ENTRY = Path(__file__).resolve().with_name("q4q_nv_mmlu_entry.py")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(test, detail):
    if not test:
        raise ValueError(str(detail))


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def model_check(plan, name):
    root = Path(plan["models"][name])
    ref = Path(plan["reference"])
    receipt = read(ref / "verified.json")
    for k in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "chat_template.jinja"):
        require(sha(root / k) == receipt["artifact_sha256"][k], k)
    cfg = read(root / "config.json")["quantization_config"]
    if name == "nv":
        require(cfg["quant_method"] == "compressed-tensors" and cfg["format"] == "nvfp4-pack-quantized", cfg)
    else:
        prior = read(ref / "recipe.json")
        recipe = read(root / "paper_metadata/recipe.json")
        conversion = read(root / "conversion.json")
        require(conversion["status"] == "completed_verified" and conversion["complete"]
                and conversion["forward_save_reload_exact"] and conversion["converted_projections"] == 200, name)
        mx = name in ("mx_pair", "mx_block")
        settings = dict(prior["settings"], group_size=32, rotation="H32_mix") if mx else prior["settings"]
        require(recipe["settings"] == settings
                and all(recipe[k] == prior[k] for k in ("source", "sample_ids", "tokens", "corpus"))
                and set(recipe["weights"]) == set(prior["weights"]) and recipe["scope_complete"], name)
        spec = read(ref / "config.json")["quantization_config"]
        if mx:
            want = "h32_mix_gptq" if name == "mx_pair" else "h32_mix_unpair_gptq"
            require(recipe["variant"] == cfg["weight_method"] == want and cfg["target"] == "mxfp4"
                    and cfg["quant_method"] == "q4q_h32_mix" and cfg["rotation"] == "H32_mix"
                    and set(cfg["nvfp4"]) == set(spec["nvfp4"]) and recipe["gptq_input"] == "FP32 XR32 before QDQ"
                    and recipe["eta"] == (None if name == "mx_pair" else .01), name)
        elif name == "pair":
            require(cfg == spec and recipe["variant"] == "r64_gptq", name)
            require(conversion["source_code_sha256"] == read(ref / "conversion.json")["source_code_sha256"],
                    "H10 implementation changed")
        else:
            require(cfg == dict(spec, weight_method="r64_unpair_gptq") and recipe["eta"] == .01
                    and recipe["h10_recipe"] == sha(ref / "recipe.json")
                    and recipe["gptq_input"] == "FP32 XR64 before QDQ"
                    and recipe.get("compensation", "block") == name, name)
    weights = set(read(root / "model.safetensors.index.json")["weight_map"].values())
    result = {}
    for k in sorted(weights):
        digest = sha(root / k)
        if name == "nv":
            require(digest == plan["files"][str(root / k)], k)
        else:
            require(digest == conversion["shards_sha256"][k], k)
        result[k] = digest
    if name == "pair":
        result["identical_to_original_h10"] = all(receipt["artifact_sha256"].get(k) == v for k,v in result.items())
    return result


def model_args(plan, name):
    # Keep space for FP32 prompt logprobs over Qwen's vocabulary. KV capacity
    # at 0.65 still covers more than 128 concurrent 4096-token requests.
    args = ("pretrained=" + plan["models"][name] + ",dtype=auto,trust_remote_code=True,tensor_parallel_size=1,"
            "max_model_len=4096,kv_cache_dtype=bfloat16,enforce_eager=True,gpu_memory_utilization=0.65,"
            "max_num_seqs=128,max_num_batched_tokens=8192,seed=1234")
    return args + (",linear_backend=emulation" if name == "nv" else "")


def execute(plan, name, folder, short):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    folder.mkdir(parents=True, exist_ok=False)
    temp = Path(f"/dev/shm/mq18_{gpu}")
    temp.mkdir(exist_ok=True)
    env = dict(VLLM_PORT=str(22030 + gpu * 100), MASTER_PORT=str(29730 + gpu),
               HIF4_RUNTIME_TRACE_JSONL=str(folder / "runtime_trace.jsonl"))
    for key, suffix in zip(("VLLM_CACHE_ROOT","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","TMPDIR"), "vitp"):
        (temp / suffix).mkdir(exist_ok=True)
        env[key] = str(temp / suffix)
    entry = [str(NV_ENTRY)] if name == "nv" else [
        "-m", "fp4_convert.experiments.appendix_q4q_fixed_rotations.entry", "lm_eval"]
    if name in ("mx_pair", "mx_block"):
        entry = ["-m", "fp4_convert.experiments.paper_baselines.q4q_mx_entry"]
    tasks = ["--tasks", ",".join("mmlu_" + s for s in SHORT), "--limit", "40"] if short else ["--tasks", "mmlu"]
    argv = [sys.executable, "-u", *entry, "--model", "vllm", "--model_args", model_args(plan, name),
            *tasks, "--num_fewshot", "5", "--batch_size", "128", "--seed", "1234", "--log_samples",
            "--output_path", str(folder / "results")]
    job = dict(argv=argv, cwd=str(temp), gpu=gpu, tp=1, started=now(), environment=env,
               script_sha256=sha(__file__), nv_entry_sha256=sha(NV_ENTRY))
    print(now(), name, folder.name, flush=True)
    with (folder / "output.log").open("xb") as log:
        proc = subprocess.Popen(argv, cwd=temp, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(folder / "job.json", dict(job, pid=proc.pid))
        rc = proc.wait()
    (folder / "exit").write_text(f"{rc}\n")
    write(folder / "job.json", dict(job, pid=proc.pid, finished=now(), exit_code=rc))
    if rc:
        raise subprocess.CalledProcessError(rc, argv)


def inputs(subject, spec):
    path = TASKS / f"mmlu_{subject}.yaml"
    require(sha(path) == spec["yaml_sha256"], path)
    desc = yaml.safe_load(path.read_text())["description"]
    def split(part):
        fn = Path(spec["dir"]) / f"mmlu_no_train-{part}.arrow"
        require(sha(fn) == spec["sha256"][part], fn)
        with pa.memory_map(str(fn)) as f:
            return pa.ipc.open_stream(f).read_all().to_pylist()

    def prompt(doc):
        choices = "\n".join(k + ". " + s for k,s in zip("ABCD", doc["choices"]))
        return doc["question"].strip() + "\n" + choices + "\nAnswer:"

    dev = split("dev")
    test = split("test")
    require(len(dev) == 5 and len(test) == spec["test_count"], subject)
    prefix = desc + "".join(prompt(d) + " " + "ABCD"[d["answer"]] + "\n\n" for d in dev)
    return [(row, prefix + prompt(row)) for row in test]


def verify_trace(plan, name, folder):
    trace = folder / "runtime_trace.jsonl"
    observed = set()
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        key = row["prefix"]
        if name == "nv":
            for k, v in plan["native"][key].items():
                require(row[k] == [v] * len(row["widths"]), (key, k))
        else:
            method, target = ("H32_mix", "mxfp4") if name in ("mx_pair","mx_block") else ("r64", "hif4")
            require(row["event"] == "paper_dense_apply" and row["method"] == method and row["target"] == target, key)
        observed.add(key)
    require(observed == set(plan["native"]) and len(observed) == 128, "Missing fused projections")
    if name == "nv":
        require("Using EmulationNvFp4LinearKernel" in (folder / "output.log").read_text(), "NVFP4 kernel")
    return sha(trace)

def verify(plan, data, name, folder, short):
    require(int((folder / "exit").read_text()) == 0, folder)
    trace = verify_trace(plan, name, folder)
    results = folder / "results"
    summary_path, = results.rglob("results_*.json")
    summary = read(summary_path)
    cfg = summary["config"]
    require(cfg["model"] == "vllm" and cfg["model_args"] == model_args(plan, name)
            and int(cfg["batch_size"]) == 128 and cfg["limit"] == (40 if short else None)
            and all(cfg[k] == 1234 for k in ("numpy_seed", "random_seed", "torch_seed", "fewshot_seed")),
            cfg)
    answers, counts, hashes = {}, {}, {}
    signature = hashlib.sha256()
    for subject in sorted(SHORT if short else data):
        task = "mmlu_" + subject
        rows = inputs(subject, data[subject])
        if short:
            rows = rows[:40]
        require(summary["n-shot"][task] == 5 and summary["configs"][task]["test_split"] == "test", task)
        path, = results.rglob(f"samples_{task}_*.jsonl")
        hashes[task] = sha(path)
        correct = {}
        with path.open() as f:
            for line in f:
                sample = json.loads(line)
                i = int(sample["doc_id"])
                require(i not in correct and 0 <= i < len(rows), (task, i))
                doc, question = rows[i]
                require(sample["doc"] == doc, (task, i, "dataset"))
                args = sample["arguments"]
                require(len(args) == 4 and all(args[f"gen_args_{j}"] == {"arg_0": question, "arg_1": " " + ch}
                                               for j, ch in enumerate("ABCD")), (task, i, "prompt or choices"))
                values = [float(x[0]) for x in sample["filtered_resps"]]
                require(len(values) == 4 and all(math.isfinite(v) for v in values), (task, i, "nonfinite"))
                prediction = max(range(4), key=values.__getitem__)
                correct[i] = int(prediction == doc["answer"])
                require(correct[i] == float(sample["acc"]), (task, i, "score"))
        require(len(correct) == len(rows), task)
        hits = sum(correct.values())
        require(abs(hits / len(rows) - summary["results"][task]["acc,none"]) < 1e-12, task)
        for i, (doc, question) in enumerate(rows):
            signature.update(json.dumps([subject, i, question, doc["answer"]]).encode())
            answers[f"{subject}/{i}"] = correct[i]
        counts[subject] = [hits, len(rows)]
    total = len(answers)
    require(total == (80 if short else 14042), total)
    acc = sum(answers.values()) / total
    if not short:
        require(abs(acc - summary["results"]["mmlu"]["acc,none"]) < 1e-10, "MMLU aggregate")
    write(folder / "items.json", answers)
    record = dict(name=name, qualification=short, passed=True, count=total, correct=sum(answers.values()),
                  accuracy=acc, per_subject=counts, input_sha256=signature.hexdigest(), sample_sha256=hashes,
                  metrics_sha256=sha(summary_path), trace_sha256=trace, verified=now())
    write(folder / "verified.json", record)
    print(now(), name, folder.name, "verified", total, "questions", flush=True)
    return record


def run(root, name):
    plan = read(root / "prep/plan.json")
    data = read(root / "prep/dataset.json")
    for fn, digest in plan["files"].items():
        if not fn.endswith(".safetensors"):
            require(sha(fn) == digest, fn)
    require(len(data) == 57 and sum(v["test_count"] for v in data.values()) == 14042, "MMLU scope")
    dest = root / name
    dest.mkdir(exist_ok=True)
    identity = model_check(plan, name)
    write(dest / "identity.json", identity)
    for short in [True, False]:
        phase = ("qualification_ct" if name == "nv" else "qualification") if short else "formal"
        folder = dest / phase
        if name != "nv" or not short:
            execute(plan, name, folder, short)
        verified = verify(plan, data, name, folder, short)
        if short and name != "nv":
            require(verified["input_sha256"] == read(root / "nv/qualification_ct/verified.json")["input_sha256"],
                    "Different MMLU qualification prompts")
        if not short:
            write(dest / "summary.json", dict(verified, weight_identity=identity))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=("nv", "pair", "block", "full", "mx_pair", "mx_block"))
    args = parser.parse_args()
    run(args.root.resolve(), args.name)
