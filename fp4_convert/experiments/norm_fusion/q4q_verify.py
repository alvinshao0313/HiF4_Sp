"""Check the Qwen3.5 fold against its residual consumers and the saved checkpoint."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FoldedNorm
from ..paper_baselines.layers import Projection, TextBlocks
from ..paper_baselines.operands import nvfp4_to_bf16, operand


ROOT = "model.language_model"
EMBED = ROOT + ".embed_tokens.weight"
FINAL_NORM = ROOT + ".norm.weight"


def consumers(config):
    inputs = {"lm_head": FINAL_NORM}
    for i, kind in enumerate(config["text_config"]["layer_types"]):
        root = f"{ROOT}.layers.{i}"
        if kind == "full_attention":
            projections = ["self_attn." + suffix for suffix in ("q_proj", "k_proj", "v_proj")]
        elif kind == "linear_attention":
            projections = ["linear_attn.in_proj_" + suffix for suffix in ("qkv", "z", "a", "b")]
        else:
            raise ValueError(f"Unknown Qwen3.5 attention at layer {i}: {kind}")
        for name in projections:
            inputs[root + "." + name] = root + ".input_layernorm.weight"
        for name in ("gate_proj", "up_proj"):
            inputs[root + ".mlp." + name] = root + ".post_attention_layernorm.weight"
    return inputs


def block_equivalence(source, fold):
    blocks = TextBlocks(source, "cuda")
    tok = AutoTokenizer.from_pretrained(source.root, local_files_only=True)
    ids = tok.encode("First add three to six. Then explain how to verify the sum.", return_tensors="pt")[0]
    x = blocks.embed([ids])[0].cuda()
    results = {}
    # Replay the first linear-attention and first full-attention block with the same actual input.
    last = blocks.cfg.layer_types.index("full_attention")
    for i in range(last + 1):
        layer = blocks.load(i)
        for proj in layer.modules():
            if isinstance(proj, Projection):
                proj.weight_only = True
        kwargs = blocks.kwargs(i, x)
        original = layer(x, **kwargs)
        if i in (0, last):
            prefix = f"{ROOT}.layers.{i}."
            for name, param in layer.named_parameters():
                key = prefix + name
                if key in fold.norms or key.removesuffix(".weight") in fold.inputs:
                    param.copy_(fold.tensor(key, quantize=False))
            folded = layer(x, **kwargs)
            relative = ((folded.float() - original.float()).norm() / original.float().norm()).item()
            # The BF16 folded matrix and norm output each round once, changing GEMM operands.
            if not relative < 2 * torch.finfo(torch.bfloat16).eps:
                raise ValueError(f"Unexpected BF16 block discrepancy for layer {i}: {relative}")
            results[blocks.cfg.layer_types[i]] = {"layer": i, "relative_l2": relative}
        x = original
    return {"sequence_tokens": len(ids), "blocks": results}


def verify(source, model):
    config = json.loads((model / "config.json").read_text())
    manifest = json.loads((model / "conversion.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    expected = consumers(source.config)
    norms = set(expected.values())
    target = manifest["target"]
    meta = manifest["fusion"]
    tag = config["quantization_config"]
    if not (source.config["tie_word_embeddings"] and source.config["text_config"]["tie_word_embeddings"]
            and "lm_head.weight" not in source.weights and not config["tie_word_embeddings"]
            and not config["text_config"]["tie_word_embeddings"] and tag["method"] == "norm_fused"
            and tag["target"] == target and set(tag["nvfp4"]) == source.native
            and meta["input_consumers"] == expected and set(meta["folded_norms"]) == norms
            and meta["rotation"] == meta["activation_rotation"] == "none"
            and manifest["source_id"] == source.source_id()):
        raise ValueError("Folded view or declared consumers differ from the Qwen3.5 source")
    expected_keys = {k for k in source.weights if not (k.rpartition(".")[0] in source.native and
                     k.rpartition(".")[2] in ("input_scale", "weight_scale", "weight_scale_2"))}
    if set(index) != expected_keys | {"lm_head.weight"}:
        raise ValueError("Unexpected exported keys")
    native_checked = 0
    high_precision = 0
    unchanged = 0
    with ExitStack() as stack:
        readers = {s: stack.enter_context(safe_open(model / s, framework="pt")) for s in set(index.values())}
        for shard, reader in readers.items():
            if set(reader.keys()) != {key for key, filename in index.items() if filename == shard}:
                raise ValueError(f"Export index differs from {shard}")
        for key, shard in index.items():
            dest = readers[shard].get_tensor(key)
            name = key.removesuffix(".weight")
            if key in norms:
                if dest.count_nonzero().item():
                    raise ValueError(f"Residual norm is not neutral: {key}")
            elif name in source.native:
                packed = source.tensor(key)
                rows = [0, packed.shape[0] // 2, packed.shape[0] - 1]
                scales = source.tensor(name + ".weight_scale")[rows].cuda()
                global_scale = source.tensor(name + ".weight_scale_2").cuda()
                matrix = nvfp4_to_bf16(packed[rows].cuda(), scales, global_scale)
                if name in expected:
                    matrix = matrix.float() * (source.tensor(expected[name]).cuda().float() + 1)
                if dest.dtype != torch.bfloat16 or dest.shape != (packed.shape[0], packed.shape[1] * 2):
                    raise ValueError(f"Invalid shape/dtype of exported matrix {key}")
                if not torch.equal(dest[rows], operand(matrix, target).cpu()):
                    raise ValueError(f"QDQ differs from explicit fold/no-fold and direct RTN for {key}")
                native_checked += 1
            elif name in expected:
                original = source.tensor(EMBED if name == "lm_head" else key)
                gain = source.tensor(expected[name]).cuda().float() + 1
                for start in range(0, len(original), 2048):
                    sl = slice(start, start + 2048)
                    reference = (original[sl].cuda().float() * gain).to(original.dtype).cpu()
                    if not torch.equal(dest[sl], reference):
                        raise ValueError(f"High-precision gain consumer differs at {key}/{start}")
                high_precision += 1
            else:
                if not torch.equal(dest, source.tensor(key)):
                    raise ValueError(f"Unrelated tensor changed: {key}")
                unchanged += 1
    return {"model": str(model.resolve()), "source": str(source.root), "source_id": source.source_id(),
            "target": target, "method": "norm_fused", "native_weights_checked": native_checked,
            "rows_checked_per_native_weight": 3, "neutral_norms": len(norms),
            "high_precision_gain_consumers_checked": high_precision, "unchanged_tensors_checked": unchanged,
            "config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
            "conversion_sha256": hashlib.sha256((model / "conversion.json").read_bytes()).hexdigest(),
            "index_sha256": hashlib.sha256((model / "model.safetensors.index.json").read_bytes()).hexdigest()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    with Checkpoint(args.source) as source:
        data = verify(source, args.model)
        data["before_target_quantization"] = block_equivalence(source, FoldedNorm(source, data["target"], "cuda"))
    with args.receipt.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
