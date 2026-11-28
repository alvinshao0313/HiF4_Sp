"""Evaluate ready norm/rotation arms on the assigned GPUs, qualifying each before its formal runs."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys

from fp4_convert.experiments.table3.evaluation import accepted, evaluate
from fp4_convert.experiments.table3.jobs import free_gpu, lock, now, unique, write
from fp4_convert.experiments.table3.plan import QA, digest, read
from fp4_convert.experiments.paper_baselines.checkpoint import Checkpoint

from .eval_plan import CARDS, EVAL, RUN, pin


def verified_checkpoint(config):
    model, target, method = config["model"], config["target"], config["method"]
    folder = Path(config["checkpoint"]).parent
    if model == "q4q":
        path = folder / f"{target}_receipt.json"
    elif method == "norm_fused":
        path = folder / f"reload_{target}.json"
        if (folder / f"reload_exit_{target}.txt").read_text().strip() != "0":
            raise ValueError(f"Failed conversion or reload for {config['id']}")
    else:
        path = RUN / model / "receipts" / f"{method}_{target}.json"
    receipt = read(path)
    checkpoint = Path(config["checkpoint"])
    conversion = read(checkpoint / "conversion.json")
    tag = read(checkpoint / "config.json")["quantization_config"]
    source = Checkpoint(config["source"])
    if (any(conversion[k] != config[k] for k in ("target", "method", "source"))
            or tag["quant_method"] != "paper_fp4" or tag["target"] != target or tag["method"] != method
            or conversion["seed"] != config["rotation_seed"] or tag["seed"] != config["rotation_seed"]
            or set(tag["nvfp4"]) != source.native):
        raise ValueError(f"Target checkpoint's operator, coverage or source differs: {checkpoint}")
    index = read(checkpoint / "model.safetensors.index.json")["weight_map"]
    if not all(name + ".weight" in index for name in source.native):
        raise ValueError(f"Missing NVFP4 projection in {checkpoint}")
    shards = {}
    for name in sorted(set(index.values())):
        stat = (checkpoint / name).stat()
        shards[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    identity = {"config": config["id"], "source_id": source.source_id(), "checkpoint": str(checkpoint),
                "projections": len(source.native), "shards": shards,
                "index_sha256": digest(checkpoint / "model.safetensors.index.json"),
                "config_sha256": digest(checkpoint / "config.json"),
                "conversion_sha256": digest(checkpoint / "conversion.json")}
    manifest_hash = receipt["manifest_sha256"] if model == "q30" and method == "norm_fused" else receipt["conversion_sha256"]
    if (receipt["target"] != target or receipt["source_id"] != identity["source_id"]
            or manifest_hash != identity["conversion_sha256"] or receipt.get("exit_code",0) != 0
            or receipt.get("method", method) != method):
        raise ValueError(f"Numerical qualification differs from checkpoint for {config['id']}")
    identity.update(numerical_qualification=str(path), numerical_qualification_sha256=digest(path))
    own = EVAL / "exports" / f"{config['id']}.json"
    pin(own, identity)
    return digest(own)


def lane(model, phase, configs):
    if os.environ.get("CONDA_DEFAULT_ENV") != "hif4":
        raise ValueError("Activate the project hif4 environment")
    plan = read(EVAL / "plan.json")
    cards = CARDS[model]
    gpu = ",".join(map(str, cards)) if len(cards) > 1 else cards[0]
    available = {row["id"]:row for row in plan["configs"] if row["model"] == model}
    ids = configs or list(available)
    if len(ids) != len(set(ids)) or set(ids) - available.keys():
        raise ValueError(f"Unexpected configuration assignments: {ids}")
    selected = [available[key] for key in ids]
    record = EVAL / "lanes" / f"{model}-{phase}-{unique()}.json"
    status = dict(model=model, gpus=list(cards), phase=phase, configs=[r["id"] for r in selected],
                  started=now(), pid=os.getpid(), argv=sys.argv, status="running",
                  plan_sha256=digest(EVAL / "plan.json"), lane_sha256=digest(__file__))
    with ExitStack() as stack:
        locks = [stack.enter_context(lock(EVAL / "locks" / f"gpu-{card}")) for card in cards]
        for card in cards:
            free_gpu(card)
        write(record, status)
        try:
            for config in selected:
                checkpoint = verified_checkpoint(config)
                if phase == "formal" and not all(
                        accepted(EVAL, config, task, 1234, qualification=True)
                        for task in (*QA, "gsm8k")):
                    raise ValueError(f"Missing qualified QA or reasoning for {config['id']}")
                evaluate(EVAL, plan, config, checkpoint, gpu, locks, "qualify" if phase == "qualify" else "all")
        except BaseException as err:
            status.update(status="failed", exit_code=1, error=repr(err))
            raise
        else:
            status.update(status="completed", exit_code=0)
        finally:
            status["finished"] = now()
            write(record, status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CARDS)
    parser.add_argument("phase", choices=("qualify", "formal", "all"))
    parser.add_argument("--configs", nargs="+", help="Optional ordered subset of the model's configurations")
    args = parser.parse_args()
    lane(args.model, args.phase, args.configs)
