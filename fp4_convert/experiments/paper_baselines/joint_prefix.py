"""Q30 native calibration windows for the 128 x 2048 joint rotation study."""
import random
import time
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import _rms_norm, qdq_native_nvfp4
from ..reasoning_trace_calibration.artifacts import read_json, sha256, tensor_digest, write_json
from .checkpoint import Checkpoint
from .layers import Projection, TextBlocks
from .mixh_fit import native_multipliers
from .unpair_eval import inputs

SEQUENCES, LENGTH, BATCH = 128, 2048, 8


def windows(prior, wiki):
    from datasets import Dataset
    from transformers import AutoTokenizer

    data = read_json(wiki / "wiki.json")
    val = Path(data["arrow"])
    if val.name != "wikitext-validation.arrow" or sha256(val) != data["sha256"]:
        raise ValueError("Unexpected WikiText-2 validation source")
    source = val.with_name("wikitext-train.arrow")
    tok = AutoTokenizer.from_pretrained(prior["path"], local_files_only=True)
    validation = Dataset.from_file(str(val))
    for sample in data["samples"]:
        text = validation[sample["row"]]["text"].strip()
        if tok.encode(text, add_special_tokens=False) != sample["token_ids"]["Q30"]:
            raise ValueError("Previous tokenizer or validation text changed")
    dataset = Dataset.from_file(str(source))
    stream = tok.encode("\n\n".join(dataset["text"]), add_special_tokens=False)
    # Disjoint windows, no padding and no attention across windows.
    starts = random.Random(data["seed"]).sample(range(0, len(stream) - LENGTH + 1, LENGTH), SEQUENCES)
    ids = torch.tensor([stream[i:i + LENGTH] for i in starts], dtype=torch.long)
    if (ids.shape != (SEQUENCES, LENGTH) or len(torch.unique(ids, dim=0)) != SEQUENCES
            or min(b-a for a, b in zip(sorted(starts), sorted(starts)[1:])) < LENGTH):
        raise ValueError("Invalid WikiText-2 calibration windows")
    # Check for copies of any complete held-out paragraph, including inside a window.
    packed = [row.numpy().astype("<i8").tobytes() for row in ids]
    for s in data["samples"][24:]:
        pattern = torch.tensor(s["token_ids"]["Q30"]).numpy().astype("<i8").tobytes()
        if any(pattern in seq for seq in packed):
            raise ValueError(f"Calibration contains validation paragraph {s['row']}")
    return ids, dict(source=str(source), sha256=sha256(source), seed=data["seed"], starts=starts,
                     input_ids=tensor_digest(ids), tokens=ids.numel(), stream_length=len(stream),
                     validation_sha256=data["sha256"], validation_rows=[s["row"] for s in data["samples"][24:]])


def _source_forward(weight, multiplier, x):
    # Match the original prefix: BF16 operands and FP32 products before BF16 writeback.
    a = qdq_native_nvfp4(x, multiplier)
    return F.linear(a.float(), weight.float()).bfloat16()


def _route(weight, x):
    # Tied BF16 router logits must use the same top-k implementation as the
    # original CPU validation cache. Only the small router scores move to CPU.
    logits = F.linear(x.reshape(-1, weight.shape[1]), weight)
    probs = logits.cpu().softmax(-1, dtype=torch.float32)
    values, ids = torch.topk(probs, 8, dim=-1)
    values /= values.sum(-1, keepdim=True)
    return logits, values.to(device=x.device, dtype=logits.dtype), ids.to(x.device)


def native_layer(blocks, idx, meta):
    block = blocks.load(idx)
    multipliers = native_multipliers(block, blocks.source)
    if len(multipliers) != 388 or not block.self_attn.is_causal:
        raise ValueError(f"Expected Q30 causal QKV/O and all 128 x 3 experts, layer {idx}")
    gate = block.mlp.gate
    if gate.top_k != 8 or not gate.norm_topk_prob:
        raise ValueError("Expected normalized Q30 top-8 routing")
    gate.forward = partial(_route, gate.weight)
    record = meta["layers"][str(idx)]
    for node in block.modules():
        if not isinstance(node, Projection):
            continue
        if node.fp8 or node.bias is not None:
            raise ValueError(f"Unexpected Q30 layer {node.name}")
        multiplier = multipliers[node.name]
        if ".experts." in node.name:
            key = "a2_inv" if node.name.endswith(".down_proj") else "a13_inv"
            if multiplier.item() != record[key]:
                raise ValueError(f"Changed fused expert input scale at {node.name}")
        node.forward = partial(_source_forward, node.weight, multiplier)
    return block


def prepare_tokens(root, prior, wiki, stage, qualification):
    if stage == "wiki":
        ids, info = windows(prior, wiki)
        seqs, split = list(ids), SEQUENCES
    else:
        train, val, info = inputs(Path(prior["data"]["root"]))
        if any(info[k] != prior["data"][k] for k in ("ids", "tokens", "sha256", "seed")):
            raise ValueError("S1K sequence order or source changed")
        if qualification:
            by_length = sorted(train, key=lambda s: -len(s.input_ids))
            train, val = by_length[2:8], by_length[:2]
            info = dict(train=[s.source_index for s in train], test_from_train=[s.source_index for s in val])
        elif len(train) != 128 or len(val) != 32 or info["tokens"] != [1272746, 326065]:
            raise ValueError("Expected full S1K split")
        seqs, split = [s.input_ids for s in train + val], len(train)
    tokens = torch.cat(seqs).contiguous()
    lengths = list(map(len, seqs))
    if tokens.ndim != 1 or len(lengths) % 2 or min(lengths) < 1:
        raise ValueError("Expected complete unpadded sequences")
    spec = dict(stage=stage, qualification=qualification, lengths=lengths, split=split,
                digest=tensor_digest(tokens), info=info)
    save_file({"input_ids": tokens}, root / "tokens.safetensors")
    write_json(spec, root / "cohort.json")
    return spec


def load_shard(root, rec, device):
    path = root / rec["file"]
    if sha256(path) != rec["sha256"]:
        raise ValueError(f"Calibration shard changed: {path}")
    x = load_file(path, device=str(device))["x"]
    if (x.shape != (rec["rows"], 2048) or x.dtype != torch.bfloat16
            or tensor_digest(x) != rec["x"] or not torch.isfinite(x).all()):
        raise ValueError(f"Invalid native prefix: {path}")
    return x


def _isolation(block, u, args):
    # Isolate attention before routed GEMMs whose batch shapes change with routing.
    def attend(v):
        return block.self_attn(block.input_layernorm(v), **args)[0]
    original = attend(u)
    changed = u.clone()
    changed[-1] = u[-1].flip(0)
    alternate = attend(changed)
    if not torch.equal(original[:-1], alternate[:-1]) or torch.equal(original[-1], alternate[-1]):
        raise ValueError("Cross-window attention or ineffective isolation check")


@torch.inference_mode()
def replay(root, prior, meta, layers, rank, spec):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    tokens = load_file(root / "tokens.safetensors")["input_ids"]
    if tensor_digest(tokens) != spec["digest"]:
        raise ValueError("Changed token windows")
    # Shard whole sequences, then concatenate the two contiguous shards in order.
    mid = len(spec["lengths"]) // 2
    seqs = tokens.split(spec["lengths"])[rank*mid:(rank+1)*mid]
    wiki = spec["stage"] == "wiki"
    batches = torch.stack(seqs).split(BATCH) if wiki else [v.unsqueeze(0) for v in seqs]
    records = {}
    start = time.monotonic()
    with Checkpoint(prior["path"]) as ck:
        if ck.source_id() != meta["snapshot"]:
            raise ValueError("Unexpected native Q30 source")
        blocks = TextBlocks(ck, device)
        table = ck.tensor("model.embed_tokens.weight").to(device)
        hidden = [F.embedding(ids.to(device), table).bfloat16() for ids in batches]
        del table
        print("prefix", spec["stage"], rank, "batches", len(hidden), "lengths",
              min(len(s) for s in seqs), max(len(s) for s in seqs), flush=True)
        for idx in range(max(layers)+1):
            torch.cuda.reset_peak_memory_stats(device)
            if idx in layers:
                weight = ck.tensor(f"model.layers.{idx}.input_layernorm.weight").to(device)
                inp = torch.cat([_rms_norm(u, weight, blocks.cfg.rms_norm_eps).flatten(0,1) for u in hidden])
                path = root / f"layer{idx:02}_shard{rank}.safetensors"
                save_file({"x": inp.contiguous()}, path)
                rec = dict(file=path.name, sha256=sha256(path), x=tensor_digest(inp), rank=rank, rows=len(inp))
                if len(inp) != sum(map(len, seqs)) or not torch.equal(inp, load_shard(root, rec, device)):
                    raise ValueError(f"Input reload changed for {path}")
                records[idx] = rec
                del inp
            if idx == max(layers):
                break
            block = native_layer(blocks, idx, meta)
            for n, u in enumerate(hidden):
                args = blocks.kwargs(idx, u)
                if args["attention_mask"] is not None or not torch.equal(
                        args["position_ids"][0], torch.arange(u.shape[1], device=device)):
                    raise ValueError("Expected unpadded, independently positioned causal sequences")
                if spec["qualification"] and wiki and n == 0:
                    _isolation(block, u, args)
                y = block(u, **args)
                if y.shape != u.shape or y.dtype != u.dtype or not torch.isfinite(y).all():
                    raise ValueError(f"Invalid prefix at layer {idx}, shard {rank}, batch {n}")
                hidden[n] = y
                if n in (0, 1) and idx == 0:
                    print("prefix", rank, idx, "batch", n+1, "shape", tuple(y.shape), flush=True)
            del block, args, u, y
            print("prefix", rank, "completed layer", idx, "tokens", sum(map(len, seqs)),
                  "allocated/peak MiB", torch.cuda.memory_allocated()//2**20,
                  torch.cuda.max_memory_allocated()//2**20, "seconds", round(time.monotonic()-start, 2), flush=True)
    write_json(records, root / f"shard{rank}.json")
    return records
