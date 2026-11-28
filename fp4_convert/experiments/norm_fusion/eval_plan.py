"""Prepare the three rotation/folding arms using the paper's six-task protocol."""
import hashlib
import json
import random
from pathlib import Path

from fp4_convert.experiments.table3.evaluation import check_inputs
from fp4_convert.experiments.table3.jobs import lock, write
from fp4_convert.experiments.table3.plan import QA, REASONING, RESULTS, ROOT as TABLE3, SEEDS, digest, read


RUN = RESULTS / "brq_vs_online_walsh_six_20261127"
FOLDED = RESULTS / "norm_fusion_six_20261127"
EVAL = RUN / "eval"
CARDS = {"q4q": (5,), "q30": (6, 7)}
METHODS = {"q4q": ("norm_fused", "walsh_online"), "q30": ("norm_fused", "brq_fused", "walsh_online")}


def pin(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing immutable experiment input differs: {path}")
    else:
        write(path, data)


def q30_prompts(source, settings, manifest):
    import numpy as np
    from lighteval.tasks.lighteval_task import LightevalTask
    from lighteval.tasks.prompt_manager import PromptManager
    from lighteval.tasks.registry import Registry
    from vllm.tokenizers import get_tokenizer

    from fp4_convert.experiments.paper_baselines.reasoning import install_data

    install_data(manifest)
    tokenizer = get_tokenizer(str(source), tokenizer_mode="auto", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    manager = PromptManager(True, tokenizer, enable_thinking=None)
    refs = {}
    for name, spec in settings.items():
        random.seed(1234)
        np.random.seed(1234)
        tasks = Registry(tasks=spec["task_name"] + "|0").load_tasks()
        LightevalTask.load_datasets(tasks)
        task, = tasks.values()
        rows = []
        for doc in task.get_docs():
            prompt = manager.prepare_prompt(doc)
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if (doc.num_samples != 1 or not prompt.endswith("<|im_start|>assistant\n")
                    or len(tokens) + spec["max_new_tokens"] > spec["max_model_len"]):
                raise ValueError(f"Unexpected Qwen3 source template or budget for {name}/{doc.id}")
            rows.append({"id": str(doc.id), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                         "prompt_tokens": len(tokens), "gold": doc.get_golds()})
        if len(rows) != spec["count"] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Wrong source prompt coverage for {name}")
        path = EVAL / "data" / f"q30-{name}-native-prompts.json"
        pin(path, rows)
        refs[name] = {"file": str(path), "sha256": digest(path)}
    return refs


def prepare():
    previous = read(TABLE3 / "plan.json")
    routes = read(TABLE3 / "data/manifest.json")
    manifest = EVAL / "data/manifest.json"
    with lock(EVAL / "locks/prepare"):
        pin(manifest, routes)
        reference_file = RUN / "references.json"
        reference = read(reference_file)
        source = {model: reference["models"][model.upper()]["source_snapshot"] for model in CARDS}
        settings = {"q4q": previous["reasoning"]["q4q"]}
        settings["q30"] = {task: {**cfg, "sampling": {**cfg["sampling"], "temperature": 0.6,
                                                       "presence_penalty": 0}}
                           for task, cfg in settings["q4q"].items()}
        # Choice task inputs use plain text for all models. Verify the two independent
        # prior local references before adopting their complete questions and option order.
        refs = {"q4q": previous["reference_inputs"]["q4q"], "q30": {}}
        for task, count in QA.items():
            choice = refs["q4q"][task]
            check_inputs(choice["samples"], previous["reference_inputs"]["n9"][task], task, count)
            refs["q30"][task] = choice
        refs["q30"].update(q30_prompts(source["q30"], settings["q30"], manifest))
        for model in refs.values():
            for ref in model.values():
                if digest(ref.get("file") or ref["samples"]) != ref["sha256"]:
                    raise ValueError("Source input reference changed")
        configs = []
        for model, cards in CARDS.items():
            for fmt in ("HiF4", "MXFP4"):
                for method in METHODS[model]:
                    folder = FOLDED / model if method == "norm_fused" else RUN / model / method
                    configs.append({"id": f"{model.upper()}-{fmt}-{method}", "model": model,
                                    "target": fmt.lower(), "source": source[model], "method": method,
                                    "rotation_seed": 17 if method == "brq_fused" else None,
                                    "tp": len(cards), "checkpoint": str(folder / fmt.lower())})
        plan = {"configs": configs, "reasoning": settings,
                "qa": {k:v for k,v in previous["qa"].items() if k != "tp"},
                "seeds": list(SEEDS), "cards": {k:list(v) for k,v in CARDS.items()},
                "data_manifest_sha256": digest(manifest), "reference_inputs": refs,
                "reference_file": str(reference_file), "reference_sha256": digest(reference_file),
                "reused_configs": ["Q4Q-HiF4-brq_fused", "Q4Q-MXFP4-brq_fused"],
                "note": "The two QUASAR BRQ rows reuse complete prior six-task results. Direct and native serve as background. Each fresh configuration uses its recorded TP for QA and reasoning. Input references are local."}
        pin(EVAL / "plan.json", plan)
    print(f"Prepared {len(configs)} configurations and {len(configs)*(len(QA)+len(SEEDS)*len(REASONING))} rounds.")


if __name__ == "__main__":
    prepare()
