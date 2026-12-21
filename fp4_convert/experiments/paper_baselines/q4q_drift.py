"""Q4Q held-out S1K replay of the NVFP4, RegH, block and full GPTQ exports."""
import argparse
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
import time

import pyarrow.parquet as pq
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..e2e_diag_reconstruction.data.calibration import build_s1k_original_sample
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from .checkpoint import Checkpoint
from .layers import Projection, TextBlocks
from .q4q_mmlu import model_check
from .unpair_q4q import online


def native_layer(layer, ck):
    """Bind the same native S(X) used by UnPair. Subsequent pre-hooks see S."""
    if not ck.compressed:
        raise ValueError("Expected Q4Q compressed-tensors global multipliers")
    for node in layer.modules():
        if isinstance(node, Projection):
            if node.name not in ck.native or node.weight_only or node.target is not None:
                raise ValueError(f"Expected an untouched NVFP4 projection, got {node.name}")
            # Read the raw multiplier, avoiding reciprocal round trips through input_scale.
            key = node.name + ".input_scale"
            raw = ck.reader(ck.weights[key]).get_tensor(ck.storage_keys[key])
            if not torch.isfinite(raw).all() or not raw.item() > 0:
                raise ValueError(f"Invalid NVFP4 scale in {key}")
            scale = raw.reshape(()).to(node.weight.device)
            node.weight_only = True
            node.register_forward_pre_hook(
                lambda module, args, s=scale: (qdq_native_nvfp4(args[0], s),))
    return layer


def heldout(ck, h10, qualification):
    recipe = read_json(h10 / "recipe.json")
    data = recipe["corpus"]
    source = Path(data["source_parquet"])
    root = Path(data["calibration"])
    manifest = root / "calibration/s1k_clean/manifest.json"
    audit = root / "isolation/audit.json"
    info, checks = read_json(manifest), read_json(audit)
    train, val = (info["selected_indices"][k] for k in ("train", "val"))
    if (recipe["source"] != ck.source_id() or data["tokenizer"] != str(ck.root)
            or info["source"]["sha256"] != data["source_sha256"] or sha256(source) != data["source_sha256"]
            or checks["status"] != "passed" or checks["s1k_cross_split_overlap"] or checks["s1k_test_overlap"]
            or train != [x["source_index"] for x in data["identities"]]
            or checks["s1k"]["train"]["ids"] != recipe["sample_ids"]
            or len(train) != 128 or len(val) != 32 or len(set(train + val)) != 160):
        raise ValueError("S1K isolation, source or calibration mismatch")
    # These IDs come from the original split. Its cached token tensors are for Q30.
    table = pq.read_table(source, columns=["question", "solution", "text"])
    tokenizer = AutoTokenizer.from_pretrained(ck.root, local_files_only=True)
    rows = [build_s1k_original_sample(tokenizer, table.slice(i, 1).to_pylist()[0], i) for i in val]
    if ([x.sample_id for x in rows] != checks["s1k"]["val"]["ids"]
            or any(not len(x.input_ids) or not x.loss_mask.eq(1).all() for x in rows)):
        raise ValueError("Invalid complete validation sequence")
    ids = [dict(source_index=x.source_index, sample_id=x.sample_id, tokens=len(x.input_ids),
                input_ids_sha256=hashlib.sha256(x.input_ids.numpy().tobytes()).hexdigest()) for x in rows]
    if len({x["input_ids_sha256"] for x in ids + data["identities"]}) != 160:
        raise ValueError("Duplicate S1K inputs")
    if qualification:
        selected = sorted(sorted(range(len(rows)), key=lambda i: ids[i]["tokens"])[-2:])
        rows, ids = [rows[i] for i in selected], [ids[i] for i in selected]
    return [x.input_ids for x in rows], dict(
        source_parquet=str(source), source_sha256=data["source_sha256"], seed=info["seed"],
        audit_sha256=sha256(audit), split_sha256=sha256(manifest), h10_recipe_sha256=sha256(h10 / "recipe.json"),
        tokenizer=str(ck.root), identities=ids, tokens=sum(x["tokens"] for x in ids))


def open_export(stack, ck, root):
    index = read_json(root / "model.safetensors.index.json")["weight_map"]
    shards = {k: stack.enter_context(safe_open(root / k, framework="pt")) for k in set(index.values())}

    def tensor(key):
        return shards[index[key]].get_tensor(key)

    # Replay shared text parameters once. Verify no residual transform or norm fusion.
    for key in ck.weights:
        if key.startswith("model.language_model.") and key.rsplit(".", 1)[0] not in ck.native:
            expected, actual = ck.tensor(key), tensor(key)
            if expected.dtype != actual.dtype or not torch.equal(expected, actual):
                raise ValueError(f"Non-projection parameter changed in {root}: {key}")
    return tensor


def replay(blocks, index, hidden, exports):
    layer = native_layer(blocks.load(index), blocks.source)
    nodes = {node.name for node in layer.modules() if isinstance(node, Projection)}

    def propagate(states):
        for i, state in enumerate(states):
            x = state.to(blocks.device)
            y = layer(x, **blocks.kwargs(index, x))
            if y.shape != x.shape or y.dtype != x.dtype:
                raise ValueError(f"Unexpected output for layer {index}, sequence {i}")
            states[i] = y.cpu()

    propagate(hidden["nv"])
    layer = blocks.load(index)
    targets = {n.name: n for n in layer.modules() if isinstance(n, Projection)}
    if targets.keys() != nodes:
        raise ValueError(f"Scope mismatch in layer {index}")
    for node in targets.values():
        node.weight_only = True
        node.register_forward_pre_hook(online)
    for name, tensor in exports.items():
        for key, node in targets.items():
            value = tensor(key + ".weight")
            if value.dtype != torch.bfloat16 or value.shape != node.weight.shape:
                raise ValueError(f"Invalid {name} export of {key}")
            node.weight.copy_(value)
        propagate(hidden[name])
    # Store the raw sums so that pooling across tokens and per-sequence results are reproducible.
    energy, errors = [], {name: [] for name in exports}
    for i, source in enumerate(hidden["nv"]):
        ref = source.to(device=blocks.device, dtype=torch.float32)
        energy.append(ref.square().sum())
        for name in exports:
            diff = hidden[name][i].to(blocks.device).float() - ref
            errors[name].append(diff.square().sum())
    energy = torch.stack(energy).tolist()
    errors = {k: torch.stack(v).tolist() for k, v in errors.items()}
    if not all(math.isfinite(x) and x > 0 for x in energy):
        raise ValueError(f"Invalid source norms in layer {index}")
    if not all(math.isfinite(x) for row in errors.values() for x in row):
        raise ValueError(f"Nonfinite output error in layer {index}")
    return nodes, dict(layer=index, source_energy=energy, squared_error=errors,
                       nmse={k: sum(v) / sum(energy) for k, v in errors.items()})


def head_kl(blocks, hidden):
    """Token mean of KL(NVFP4 || candidate) over the full vocabulary, in nats."""
    if not blocks.cfg.tie_word_embeddings:
        raise ValueError("Expected a tied Q4Q output head")
    head = blocks.source.tensor(f"{blocks.root}.embed_tokens.weight").to(blocks.device)
    norm = Qwen3_5RMSNorm(blocks.cfg.hidden_size, blocks.cfg.rms_norm_eps)
    norm.weight = torch.nn.Parameter(blocks.source.tensor(f"{blocks.root}.norm.weight").to(blocks.device),
                                     requires_grad=False)

    def distribution(states):
        logits = F.linear(norm(states.to(blocks.device)), head)
        return F.log_softmax(logits, dim=-1, dtype=torch.float32)

    sums = {k: [] for k in hidden if k != "nv"}
    lengths = [x.shape[1] for x in hidden["nv"]]
    for i, length in enumerate(lengths):
        totals = {k: torch.zeros((), device=blocks.device, dtype=torch.float64) for k in sums}
        for start in range(0, length, 256):
            sl = slice(start, start + 256)
            ref = distribution(hidden["nv"][i][0, sl])
            prob = ref.exp()
            for name, total in totals.items():
                logq = distribution(hidden[name][i][0, sl])
                total.add_(((ref - logq) * prob).sum(dim=-1).sum(dtype=torch.float64))
        for name, total in totals.items():
            value = total.item()
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite KL for {name}, sequence {i}")
            sums[name].append(value)
    return dict(kl_sum_by_sequence=sums, nats_per_token={k: sum(v) / sum(lengths) for k, v in sums.items()})


@torch.inference_mode()
def run(plan, output, qualification):
    if torch.cuda.device_count() != 1:
        raise ValueError("Assign exactly one GPU to this diagnostic")
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    output.mkdir(exist_ok=False, parents=True)
    config = read_json(plan)
    names = ("pair", "block", "full")
    weights = {name: model_check(config, name) for name in ("nv", *names)}
    with Checkpoint(config["models"]["nv"]) as ck, ExitStack() as stack:
        if ck.verify_headers()["nvfp4_projections"] != 200 or ck.fp8 or not ck.compressed:
            raise ValueError("Expected the Q4Q compressed-tensors checkpoint")
        sequences, data = heldout(ck, Path(config["reference"]), qualification)
        exports = {k: open_export(stack, ck, Path(config["models"][k])) for k in names}
        blocks = TextBlocks(ck, "cuda:0")
        count = 4 if qualification else blocks.cfg.num_hidden_layers
        states = blocks.embed(sequences)
        hidden = {k: list(states) for k in ("nv", *names)}
        del states
        report = dict(qualification=qualification, plan=str(plan), plan_sha256=sha256(plan),
                      code_sha256=sha256(__file__), source=ck.source_id(), weights=weights, data=data,
                      tp=1, layers=[], status="running")
        write_json(report, output / "report.json")
        print(f"Replaying {len(sequences)} sequences, {data['tokens']} tokens", flush=True)
        seen = set()
        for index in range(count):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            nodes, row = replay(blocks, index, hidden, exports)
            if seen & nodes:
                raise ValueError(f"Repeated projections at layer {index}")
            seen.update(nodes)
            row.update(projections=len(nodes), seconds=time.monotonic() - start,
                       gpu_peak_bytes=torch.cuda.max_memory_allocated())
            report["layers"].append(row)
            write_json(report, output / "report.json")
            print(f"Layer {index + 1}/{count} NMSE {row['nmse']}, peak {row['gpu_peak_bytes']}", flush=True)
        expected = {k for k in ck.native if int(k.split(".")[3]) < count}
        if seen != expected or (not qualification and seen != ck.native):
            raise ValueError("Incomplete projection coverage")
        torch.cuda.reset_peak_memory_stats()
        # The short run exercises the real tied head at partial depth, outside formal metrics.
        result = head_kl(blocks, hidden)
        report["partial_depth_head_probe" if qualification else "kl_nv_to_candidate"] = result
        report.update(status="completed_verified", projections=len(seen),
                      head_peak_bytes=torch.cuda.max_memory_allocated())
        write_json(report, output / "report.json")
        print(f"Verified {len(seen)} projections, qualification={qualification}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Q4Q MMLU model and source checksums")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", action="store_true")
    run(**vars(parser.parse_args()))
