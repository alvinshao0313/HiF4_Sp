"""TP1 Q4Q UnPair evaluation using the frozen 2026-12-17 H10 task protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory


CONFIG = "Q4Q-UnPair"
METHOD = "r64_unpair_gptq"
SHORT = {"qa": 40, "gsm8k": 8, "lcb": 2, "math500": 2, "gpqa": 2}
COUNTS = {"math500": 500, "gsm8k": 1319, "gpqa": 198, "lcb": 175}
FORMAL = [("qa", 1234)] + [(task, seed) for task in COUNTS for seed in (1234, 1235, 1236)]
RECEIPT = "9c0033c9f9c7f0dbe17215839eaa3a0a433b2c0ec91576801813290b6b010f0e"


def reference_modules(reference):
    # The reference checkout belongs to a separate experiment. Do not generate
    # bytecode there, and check the pinned helpers before importing them.
    sys.dont_write_bytecode = True
    batch = reference / "Native_NVFP4_HiF4_Linear_Puncture/results/appendix_20261217"
    receipt = (batch / "evaluation/Q4Q-H10/export/verified.json").read_bytes()
    if not __debug__ or hashlib.sha256(receipt).hexdigest() != RECEIPT:
        raise ValueError("Require the recorded H10 receipt and Python assertions enabled")
    for filename, expected in json.loads(receipt)["code"].items():
        path = Path(filename)
        if not path.is_relative_to(reference) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"H10 dependency changed: {path}")
    sys.path.insert(0, str(batch))
    import protocol
    import evidence
    if protocol.REPO != reference or evidence.HERE != batch or Path(sys.executable) != Path(protocol.PYTHON):
        raise ValueError("Expected the reference protocol in the hif4 environment")
    return protocol, evidence


def preflight(p, ev, model):
    base = ev.spec_for("Q4Q-H10")
    scope = ev.scope(base)
    export = p.ROOT / "Q4Q-H10/export"
    receipt = p.read(export / "verified.json")
    for filename in ("config.json", "paper_metadata/recipe.json"):
        ev.check(p.digest(export / Path(filename).name) == receipt["artifact_sha256"][filename], filename)
    # Under python -m the current package may already be imported. Its result
    # validator must still be byte-for-byte identical to the reference version.
    validator = Path(p.prev.validate_reasoning.__code__.co_filename)
    ev.check(p.digest(validator) == receipt["code"][str(p.REPO / "fp4_convert/experiments/paper_baselines/results.py")],
             "Different scoring code")
    frozen = p.read(p.PLAN)
    summary = p.read(p.HERE / "prompt_audit/q4q/summary.json")
    data = p.ROOT / "data"
    for route in p.read(data / "manifest.json").values():
        for split in route["splits"].values():
            ev.check(p.digest(split["path"]) == split["sha256"], split["path"])
    qa = p.read(data / "qa_manifest.json")
    refs = p.read(data / "qa_reference_inputs.json")
    for task, count in p.QA.items():
        ref = refs[task]
        ev.check(qa[task]["reference_inputs"] == ref and ref["count"] == count
                 and p.digest(ref["samples"]) == ref["sha256"], task)
        for rows in qa[task]["actual_cache_files"].values():
            for row in rows:
                ev.check(p.digest(row["path"]) == row["sha256"], row["path"])
    for name, digest in summary["tokenizer_sha256"].items():
        ev.check(p.digest(Path(summary["tokenizer"]) / name) == digest, name)
    settings = {task: frozen["reasoning"]["q4q"][task] for task in COUNTS}
    for task, count in COUNTS.items():
        _, _, entry, rows = p.prev.load_reference(p.ROOT, task, "q4q")
        ev.check(entry["task_name"] == settings[task]["task_name"]
                 and len(rows) == count == settings[task]["count"]
                 and max(r["prompt_tokens"] for r in rows) + 32768 <= 40960, task)
    ev.check(scope["source_id"]["snapshot"] == Path(summary["tokenizer"]).name
             and len(scope["native"]) == 200 and len(scope["dense_prefixes"]) == 128, "Q4Q scope")
    spec = dict(base, id=CONFIG, checkpoint=str(model) if model else None, weight_method=METHOD,
                host=socket.gethostname(), formal_rounds=16)
    p.SHORT.update(SHORT)
    plan = dict(configs=[spec], reasoning={"q4q": settings}, qa=p.QA, short=SHORT, formal=FORMAL,
                reference=str(p.PLAN), reference_sha256=p.digest(p.PLAN), receipt_sha256=RECEIPT,
                launcher_sha256=p.digest(__file__))
    # Resolve optional engine packages without importing vLLM, Torch or CUDA.
    env = p.job(spec, "qa", 1234, True, 0, p.ROOT / CONFIG / "qualification/qa")["environment"]
    subprocess.run([sys.executable, "-B", "-c", """
from importlib.util import find_spec
from pathlib import Path
for name in ('psutil', 'safetensors', 'datasets', 'lm_eval', 'transformers', 'torch', 'triton',
             'lighteval', 'vllm', 'fp4_convert.experiments.appendix_q4q_fixed_rotations.reasoning'):
    spec = find_spec(name)
    if spec is None:
        raise ImportError(name)
    if name == 'vllm' and not (Path(spec.origin).parent / '_C.abi3.so').is_file():
        raise ImportError('vllm._C')
"""], env={**os.environ, "PYTHONPATH": env["PYTHONPATH"], "CUDA_VISIBLE_DEVICES": ""}, cwd="/", check=True)
    return plan


def verify_model(p, ev, model):
    from safetensors import safe_open

    old = p.ROOT / "Q4Q-H10/export"
    quant = p.read(model / "config.json")["quantization_config"]
    expected = p.read(old / "config.json")["quantization_config"]
    ev.check(quant == dict(expected, weight_method=METHOD), "Expected Q4Q H10 runtime with UnPair weights")
    meta = p.read(model / "conversion.json")
    wanted = dict(method=METHOD, configuration=CONFIG, complete=True, status="completed_verified",
                  source_id=p.read(old / "verified.json")["source_id"], sample_count=128,
                  train_token_count=1297673, converted_projections=200, forward_save_reload_exact=True,
                  target="hif4")
    ev.check(all(meta.get(k) == v for k, v in wanted.items()), "Incomplete or incompatible UnPair export")
    recipe_file = model / "paper_metadata/recipe.json"
    recipe = p.read(recipe_file)
    prior = p.read(old / "recipe.json")
    ev.check(p.digest(recipe_file) == meta["calibration_recipe_sha256"]
             and recipe["variant"] == METHOD and recipe["scope_complete"] and recipe["purpose"] == "paper"
             and recipe["h10_recipe"] == p.digest(old / "recipe.json")
             and all(recipe[k] == prior[k] for k in ("source", "settings", "tokens", "sample_ids", "corpus"))
             and set(recipe["weights"]) == set(quant["nvfp4"]), "UnPair calibration differs from H10")
    for name, digest in p.read(p.HERE / "prompt_audit/q4q/summary.json")["tokenizer_sha256"].items():
        ev.check(p.digest(model / name) == digest, name)
    index = p.read(model / "model.safetensors.index.json")["weight_map"]
    ev.check(set(index.values()) == set(meta["shards_sha256"]), "UnPair shard list")
    for name, digest in meta["shards_sha256"].items():
        path = model / name
        ev.check(p.digest(path) == digest, name)
        with safe_open(path, framework="pt", device="cpu") as f:
            ev.check(set(f.keys()) == {k for k, v in index.items() if v == name}, name)
            for prefix, shape in quant["source_projection_shapes"].items():
                key = prefix + ".weight"
                if index[key] == name:
                    tensor = f.get_slice(key)
                    ev.check(tensor.get_dtype() == "BF16" and tensor.get_shape() == shape, key)
    return {name: p.prev.identity(model / name) for name in
            [*meta["shards_sha256"], "config.json", "conversion.json", "model.safetensors.index.json",
             "paper_metadata/recipe.json"]}


def execute(p, ev, spec, plan, task, seed, short, gpu, root, scratch):
    phase = "qualification" if short else "formal"
    folder = root / phase / ("qa" if task == "qa" else f"{task}-{seed}")
    folder.mkdir(parents=True, exist_ok=False)
    item = p.job(spec, task, seed, short, gpu, folder)
    # Move the model view, generation cache, compilation and sockets into a
    # fresh short path. Only verified compressed answers go on the root disk.
    output = scratch / "results"
    paths = {item["plan"]: str(plan), item["output"]: str(output)}
    item.update(argv=[paths.get(arg, arg) for arg in item["argv"]], plan=str(plan),
                output=str(output), cwd=str(scratch))
    env = item["environment"]
    for key in ("TMPDIR", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        directory = scratch / Path(env[key]).name
        directory.mkdir()
        env[key] = str(directory)
    path = folder / "job.json"
    p.write(path, item)
    state = dict(status="running", started_at=p.prev.now(), job_sha256=p.digest(path), actual_gpu=gpu)
    p.write(folder / "status.json", state)
    print(state["started_at"], CONFIG, phase, folder.name, flush=True)
    try:
        # The original helper records PID, exit code and session cleanup. Its
        # cwd is module-global, so isolate it for the duration of this one job.
        previous = p.prev.REPO
        try:
            p.prev.REPO = scratch
            p.prev.run_process(item["argv"], env, folder)
        finally:
            p.prev.REPO = previous
        if task == "qa":
            evidence = p.prev.verify_qa(item)
            actual = p.prev.qa_parameters(item, evidence)
        else:
            settings = p.read(plan)["reasoning"]["q4q"][task]
            evidence = p.prev.validate_reasoning(output, settings, seed, item["count"])
            p.prev.verify_inputs(path)
            actual = p.read(output / "runtime_config.json")
            wanted = dict(tensor_parallel_size=1, max_model_length=40960, kv_cache_dtype="bfloat16",
                          max_num_seqs=128, max_num_batched_tokens=8192, seed=seed, enforce_eager=False,
                          add_special_tokens=True, override_chat_template=True, gpu_memory_utilization=.9)
            ev.check(all(actual.get(k) == v for k, v in wanted.items()), "Runtime mismatch")
        state.update(actual_parameters=actual, runtime_trace=ev.runtime(spec, Path(env["HIF4_RUNTIME_TRACE_JSONL"])))
        evidence = ev.publish(item, evidence, folder)
        p.write(folder / "verified.json", dict(passed=True, config=CONFIG, qualification=short, exit_code=0,
                evidence=evidence, archive_sha256=p.digest(folder / "archive.json"),
                hashes_apply_to_uncompressed_answers=True))
        state["status"] = "completed_verified"
        return evidence
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        if (output / "first_nonfinite_generation.json").is_file():
            shutil.copyfile(output / "first_nonfinite_generation.json", folder / "first_nonfinite_generation.json")
        raise
    finally:
        if (folder / "clean_exit.json").exists():
            state["exit_code"] = p.read(folder / "clean_exit.json")["exit_code"]
        p.write(folder / "status.json", dict(state, finished_at=p.prev.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Read-only checks without the exported model or GPU")
    args = parser.parse_args()
    reference = args.reference.resolve(strict=True)
    p, ev = reference_modules(reference)
    model = args.model.resolve() if args.model else None
    plan = preflight(p, ev, model)
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.isdecimal() or model is None or args.output is None:
        parser.error("Require one CUDA_VISIBLE_DEVICES index, --model and --output")
    root = args.output.resolve()
    if root.is_relative_to(reference) or root.is_relative_to(model):
        parser.error("Use an output directory outside the reference project and model")
    root.mkdir(parents=True, exist_ok=False)
    state = dict(status="running", pid=os.getpid(), gpu=device, started_at=p.prev.now(), config=CONFIG)
    p.write(root / "status.json", state)
    try:
        identity = verify_model(p, ev, model)
        plan["model_stat"] = identity
        path = root / "input/plan.json"
        p.write(path, plan)
        for src, dest in [(p.ROOT / "data/manifest.json", path.parent / "data/manifest.json"),
                          (p.HERE / "prompt_audit/q4q/summary.json", root / "prompt_audit/q4q/summary.json")]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        spec = plan["configs"][0]
        scores = {}
        for short, jobs in [(True, [(task, 1234) for task in SHORT]), (False, FORMAL)]:
            for task, seed in jobs:
                ev.check(all(p.prev.identity(model / name) == value for name, value in identity.items()),
                         "Model changed during evaluation")
                ev.check(shutil.disk_usage("/dev/shm").free > 8 * 2**30, "Insufficient temporary storage")
                with TemporaryDirectory(prefix="uq-", dir="/dev/shm") as scratch:
                    record = execute(p, ev, spec, path, task, seed, short, int(device), root, Path(scratch))
                if not short:
                    if task == "qa":
                        scores.update({key: [v["acc" if key == "boolq" else "acc_norm"]]
                                       for key, v in record["scores"].items()})
                    else:
                        scores.setdefault(task, []).append(record["score"])
            if short:
                p.write(root / "qualification_verified.json", dict(passed=True, counts=SHORT, seed=1234))
        p.write(root / "summary.json", dict(rounds=scores, means={k: sum(v) / len(v) for k, v in scores.items()}))
        state.update(status="completed_verified", exit_code=0)
    except BaseException as error:
        state.update(status="failed", error=repr(error), exit_code=1)
        raise
    finally:
        p.write(root / "status.json", dict(state, finished_at=p.prev.now()))


if __name__ == "__main__":
    main()
