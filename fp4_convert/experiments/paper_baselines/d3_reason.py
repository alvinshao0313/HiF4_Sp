"""Run one D3 seed with the pinned lighteval pipeline and actual input checks."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from .q4q_mmlu import now, read, require, sha, write
from .unpair_q4q_eval import COUNTS, reference_modules


REPO = Path(__file__).resolve().parents[3]
OLD = Path("/root/data/lzl_program/sec_proj_quant/HiF4")
REFERENCE = OLD / "Native_NVFP4_HiF4_Linear_Puncture/results/brq_gptq_1218/evaluation"
PLAN_SHA = "4556881a5f36ad14c10e68cc6222edb18e03e9fb8c95294e390647735304e205"
Q4Q = "fp4_convert.experiments.appendix_q4q_fixed_rotations.entry"
LOCAL = "fp4_convert.experiments.paper_baselines.entry"


def prepare(protocol, opts, folder):
    model = opts.model.resolve(strict=True)
    require(sha(REFERENCE / "plan.json") == PLAN_SHA, "Reference generation plan changed")
    settings = read(REFERENCE / "plan.json")["reasoning"]
    audits = REFERENCE.parent / "prompt_audit"
    tokenizer = sha(model / "tokenizer_config.json")
    summaries = {key: read(audits / key / "summary.json") for key in settings}
    name, = [k for k, v in summaries.items() if v["tokenizer_sha256"]["tokenizer_config.json"] == tokenizer]
    for filename, expected in summaries[name]["tokenizer_sha256"].items():
        require(sha(model / filename) == expected, filename)
    quant = read(model / "config.json")["quantization_config"]
    if opts.entry == Q4Q:
        require(name == "q4q" and quant["quant_method"] == "appendix_q4q_fixed_fp4"
                and quant["weight_method"] == "r64_unpair_gptq", "Expected the Q4Q RegH export")
    else:
        require((quant["quant_method"], quant["method"]) in {
            ("paper_regh", "regh_unpair_gptq"), ("paper_mixh", "mixh_unpair_gptq")}, "Expected D3 export")
    task = opts.task
    spec = settings[name][task]
    _, _, entry, rows = protocol.prev.load_reference(REFERENCE, task, name)
    require(entry["task_name"] == spec["task_name"] and len(rows) == COUNTS[task] == spec["count"]
            and max(row["prompt_tokens"] for row in rows) + 32768 <= 40960, "Unexpected generation inputs")
    # The frozen evaluator and verifier locate the manifest and prompt audits relative to plan.json.
    config = f"{name.upper()}-{quant['target']}-UnPair"
    candidate = dict(id=config, model=name, checkpoint=str(model))
    plan = folder / "protocol/plan.json"
    plan.parent.mkdir()
    (plan.parent / "data").symlink_to((REFERENCE / "data").resolve(strict=True))
    (folder / "prompt_audit").symlink_to(audits.resolve(strict=True))
    write(plan, dict(configs=[candidate], reasoning={name: {task: spec}}))
    return plan, candidate, spec


def job(protocol, opts, folder, scratch, plan, candidate):
    devices = [int(i) for i in opts.gpu.split(",")]
    tp = len(devices)
    require(tp in (1, 2) and len(set(devices)) == tp and min(devices) >= 0, opts.gpu)
    gpu = devices[0]
    # Both entries use the same guarded pipeline, CustomEvaluationTracker from main.py
    # and the same compiled vLLM. Only registration and the model view differ.
    if opts.entry == Q4Q:
        root = OLD
        launcher = ["-m", opts.entry.removesuffix(".entry") + ".reasoning"]
    else:
        root = REPO
        launcher = [str(protocol.GUARD)]
    require(sha(root / "main.py") == sha(OLD / "main.py"), "Different main.py tracker")
    env = dict(PYTHONPATH=f"{OLD}/3rdparty/vllm:{OLD}/3rdparty/lighteval/src:{root}",
               CUDA_VISIBLE_DEVICES=opts.gpu, HIF4_RUNTIME_TRACE_JSONL=str(folder / "runtime_trace.jsonl"),
               HF_HOME="/root/data/.cache/huggingface", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN",
               VLLM_PORT=str(26030 + 100 * gpu), MASTER_PORT=str(29960 + gpu), VLLM_COMPUTE_NANS_IN_LOGITS="0",
               OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MKL_NUM_THREADS="8")
    for key, short in (("VLLM_CACHE_ROOT", "v"), ("TORCHINDUCTOR_CACHE_DIR", "i"),
                       ("TRITON_CACHE_DIR", "t"), ("TMPDIR", "p")):
        (scratch / short).mkdir()
        env[key] = str(scratch / short)
    output = scratch / "results"
    argv = [sys.executable, "-u", *launcher, str(plan), candidate["id"], opts.task, str(opts.seed),
            str(output), "--tp", str(tp)]
    if opts.qualification:
        argv.append("--qualification")
    return dict(kind="reasoning", config=candidate["id"], model=candidate["model"], task=opts.task, seed=opts.seed,
                count=128 if opts.qualification else COUNTS[opts.task], qualification=opts.qualification, tp=tp,
                argv=argv, entry=opts.entry, environment=env, cwd=str(scratch), output=str(output), plan=str(plan),
                plan_sha256=sha(plan), reference_plan_sha256=PLAN_SHA, script_sha256=sha(__file__), started=now())


def run(opts):
    protocol, evidence = reference_modules(OLD)
    folder = opts.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    plan, candidate, spec = prepare(protocol, opts, folder)
    # Isolate the absolute-path generation cache for every seed, including short checks.
    with TemporaryDirectory(prefix="d3r_", dir="/dev/shm") as directory:
        scratch = Path(directory)
        item = job(protocol, opts, folder, scratch, plan, candidate)
        path = folder / "job.json"
        write(path, item)
        output = Path(item["output"])
        cwd = protocol.prev.REPO
        try:
            protocol.prev.REPO = scratch
            protocol.prev.run_process(item["argv"], item["environment"], folder)
        finally:
            protocol.prev.REPO = cwd
            if (folder / "clean_exit.json").exists():
                rc = read(folder / "clean_exit.json")["exit_code"]
                (folder / "exit").write_text(f"{rc}\n")
                write(path, dict(item, exit_code=rc, finished=now(), pid=read(folder / "process.json")["pid"]))
            if (output / "first_nonfinite_generation.json").exists():
                shutil.copyfile(output / "first_nonfinite_generation.json", folder / "first_nonfinite_generation.json")
        actual = read(output / "runtime_config.json")
        wanted = dict(tensor_parallel_size=item["tp"], max_model_length=40960, kv_cache_dtype="bfloat16",
                      max_num_seqs=128, max_num_batched_tokens=8192, seed=opts.seed, enforce_eager=False,
                      add_special_tokens=True, override_chat_template=True, gpu_memory_utilization=.9)
        require(all(actual.get(k) == v for k, v in wanted.items()), "Different generation runtime")
        inputs = protocol.prev.verify_inputs(path)
        result = protocol.prev.validate_reasoning(output, spec, opts.seed, item["count"],
                                                  max_tokens=8 if opts.qualification else 32768)
        result = evidence.publish(item, result, folder)
        trace = folder / "runtime_trace.jsonl"
        require(trace.stat().st_size, "Missing runtime events")
        write(folder / "verified.json", dict(passed=True, qualification=opts.qualification, task=opts.task,
              tp=item["tp"], score=result["score"], metric=result["metric"], seed=opts.seed, count=item["count"],
              exit_code=0, evidence=result, input_sha256=inputs["prompt_audit_sha256"], trace_sha256=sha(trace),
              archive_sha256=sha(folder / "archive.json"), hashes_apply_to_uncompressed_answers=True, verified=now()))
        print(now(), folder, item["count"], result["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, choices=(LOCAL, Q4Q))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="One GPU index or two comma-separated indices")
    parser.add_argument("--task", required=True, choices=COUNTS)
    parser.add_argument("--seed", required=True, type=int, choices=(1234, 1235, 1236))
    parser.add_argument("--qualification", action="store_true", help="128 prompts, eight decoding steps, no paper scores")
    run(parser.parse_args())
