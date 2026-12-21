"""Original lm_eval QA tasks on the four official validation splits for Q4Q selection."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import pyarrow as pa
import yaml

from .q4q_mmlu import TASKS, now, read, require, sha, verify_trace, write
from .q4q_mmlu_val import PREP, check_model, evaluate

CACHE = Path("/root/data/.cache/huggingface/datasets")
SHORT = 40
QA = {
    "arc_challenge": ("arc/arc_challenge.yaml", "allenai___ai2_arc/ARC-Challenge", 299),
    "arc_easy": ("arc/arc_easy.yaml", "allenai___ai2_arc/ARC-Easy", 570),
    "openbookqa": ("openbookqa/openbookqa.yaml", "openbookqa/main", 500),
    "boolq": ("super_glue/boolq/default.yaml", "super_glue/boolq", 3270),
}


def prepare(folder, short):
    require(version("lm_eval") == "0.4.8", "Unexpected lm_eval version")
    require(sha(PREP / "plan.json") == read(PREP / "preflight.json")["plan"], "Q4Q plan")
    docs = {}
    fingerprint = hashlib.sha256()
    for name, (config, source, count) in QA.items():
        path, = (CACHE / source).rglob("*-validation.arrow")
        fingerprint.update((TASKS.parents[1] / config).read_bytes())
        fingerprint.update(path.read_bytes())
        with pa.memory_map(str(path)) as stream:
            rows = pa.ipc.open_stream(stream).read_all().to_pylist()
        require(len(rows) == count, name)
        docs[name] = rows[:SHORT] if short else rows
    require(fingerprint.hexdigest() == "0a7b3045addecf03c702e98ef5a993cebe481ac9865cdf8efb09ef31268667de",
            "QA validation data or task YAML changed")
    # Override only the evaluated split. BoolQ already uses validation for paper scores.
    group = dict(group="q4q_qa_validation", task=list(QA), test_split="validation")
    (folder / "tasks").mkdir()
    (folder / "tasks/validation.yaml").write_text(yaml.safe_dump(group))
    return read(PREP / "plan.json"), docs


def inputs(name, doc):
    if name == "boolq":
        text = f"{doc['passage']}\nQuestion: {doc['question']}?\nAnswer:"
        return text, ["no", "yes"], doc["label"]
    text = doc["question_stem"] if name == "openbookqa" else f"Question: {doc['question']}\nAnswer:"
    return text, doc["choices"]["text"], doc["choices"]["label"].index(doc["answerKey"].lstrip())


def check_item(name, doc, row):
    text, choices, gold = inputs(name, doc)
    args = {f"gen_args_{j}": {"arg_0": text, "arg_1": " " + s} for j, s in enumerate(choices)}
    require(row["doc"] == doc and row["arguments"] == args and int(row["target"]) == gold,
            (name, row["doc_id"], "input"))
    values = [float(r[0]) for r in row["filtered_resps"]]
    require(len(values) == len(choices) and all(map(math.isfinite, values)), (name, row["doc_id"], "logprob"))
    # lm_eval 0.4.8 normalizes by the choice's character count, excluding the delimiter.
    if name != "boolq":
        values = [v / len(c) for v, c in zip(values, choices)]
    hit = int(max(range(len(values)), key=values.__getitem__) == gold)
    metric = "acc" if name == "boolq" else "acc_norm"
    require(hit == float(row[metric]), (name, row["doc_id"], metric))
    return hit


def verify(folder, plan, args, docs, short):
    trace = verify_trace(plan, "block", folder)
    results = folder / "results"
    path, = results.rglob("results_*.json")
    summary = read(path)
    cfg = summary["config"]
    require(cfg["model"] == "vllm" and cfg["model_args"] == args and int(cfg["batch_size"]) == 128
            and cfg["limit"] == (SHORT if short else None) and set(summary["configs"]) == set(QA)
            and all(cfg[k] == 1234 for k in ("numpy_seed", "random_seed", "torch_seed", "fewshot_seed")), cfg)
    scores, counts, answers, hashes = {}, {}, {}, {}
    signature = hashlib.sha256()
    for name, rows in docs.items():
        require(summary["n-shot"][name] == 0 and summary["configs"][name]["test_split"] == "validation", name)
        samples, = results.rglob(f"samples_{name}_*.jsonl")
        hashes[name] = sha(samples)
        correct = {}
        with samples.open() as stream:
            for line in stream:
                row = json.loads(line)
                i = row["doc_id"]
                require(i not in correct and 0 <= i < len(rows), (name, i))
                correct[i] = check_item(name, rows[i], row)
        require(len(correct) == len(rows), name)
        for i, doc in enumerate(rows):
            answers[f"{name}/{i}"] = correct[i]
            signature.update(json.dumps([name, i, doc, inputs(name, doc)], sort_keys=True).encode())
        counts[name] = [sum(correct.values()), len(rows)]
        scores[name] = sum(correct.values()) / len(rows)
        metric = "acc" if name == "boolq" else "acc_norm"
        require(abs(scores[name] - summary["results"][name][metric + ",none"]) < 1e-12, name)
    write(folder / "items.json", answers)
    write(folder / "verified.json", dict(qualification=short, split="validation", passed=True, count=len(answers),
          counts=counts, scores=scores, input_sha256=signature.hexdigest(), sample_sha256=hashes,
          metrics_sha256=sha(path), trace_sha256=trace, script_sha256=sha(__file__),
          identity=read(folder / "identity.json"), verified=now()))
    print(now(), folder, scores, flush=True)


def run(model, gpu, folder, short):
    folder.mkdir(parents=True, exist_ok=False)
    plan, docs = prepare(folder, short)
    write(folder / "identity.json", check_model(plan, model))
    args = (f"pretrained={model},dtype=auto,trust_remote_code=True,tensor_parallel_size=1,"
            "max_model_len=4096,kv_cache_dtype=bfloat16,enforce_eager=False,gpu_memory_utilization=0.90,"
            "max_num_seqs=128,max_num_batched_tokens=8192,seed=1234")
    evaluate(folder, gpu, args, short, fewshot=0, limit=SHORT)
    verify(folder, plan, args, docs, short)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", action="store_true")
    options = parser.parse_args()
    run(options.model.resolve(), options.gpu, options.output.resolve(), options.qualification)
