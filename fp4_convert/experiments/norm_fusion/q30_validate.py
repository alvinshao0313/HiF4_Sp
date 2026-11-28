"""Check Qwen3-30B residual norm folding against its released tensors, before and after export."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FoldedNorm
from ..qwen3_mxfp4.format import nvfp4_to_bf16, quantize, dequantize


def expected_inputs(cfg):
    expected = {"lm_head": "model.norm.weight"}
    for i in range(cfg["num_hidden_layers"]):
        layer = f"model.layers.{i}"
        for projection in ("q_proj", "k_proj", "v_proj"):
            expected[f"{layer}.self_attn.{projection}"] = f"{layer}.input_layernorm.weight"
        consumers = ["gate"] + [f"experts.{expert}.{leaf}" for expert in range(cfg["num_experts"])
                                for leaf in ("up_proj", "gate_proj")]
        for name in consumers:
            expected[f"{layer}.mlp.{name}"] = f"{layer}.post_attention_layernorm.weight"
    return expected


def check(source, target, output, checkpoint=None):
    device = "cuda"
    with Checkpoint(source) as src, ExitStack() as stack:
        scope = src.verify_headers()
        fold = FoldedNorm(src, target, device)
        if fold.inputs != expected_inputs(src.config) or fold.tied_head:
            raise ValueError("Qwen3-30B residual norm consumer map differs from its topology")
        if scope["nvfp4_projections"] != 18624 or len(fold.norms) != 97:
            raise ValueError("Unexpected Qwen3-30B target or norm scope")
        result = {"source_id": src.source_id(), "target": target, **scope, "norms": len(fold.norms),
                  "consumers": len(fold.inputs), "reference_projections": {}}
        readers = {}
        if checkpoint:
            cfg = json.loads((checkpoint / "config.json").read_text())
            manifest = json.loads((checkpoint / "conversion.json").read_text())
            spec = cfg["quantization_config"]
            if (spec["method"] != "norm_fused" or spec["target"] != target or set(spec["nvfp4"]) != src.native
                    or spec["seed"] is not None or manifest["fusion"] != fold.metadata()
                    or manifest["source_id"] != src.source_id()):
                raise ValueError("Reloaded numerical method or norm scope mismatch")
            index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
            expected = {key for key in src.weights if key.rpartition(".")[0] not in src.native
                        or key.rpartition(".")[2] not in ("input_scale","weight_scale","weight_scale_2")}
            if set(index) != expected:
                raise ValueError("Unexpected exported tensor coverage")
            by_shard = defaultdict(set)
            for key, shard in index.items():
                by_shard[shard].add(key)
            for shard, keys in by_shard.items():
                reader = stack.enter_context(safe_open(checkpoint / shard, framework="pt"))
                if set(reader.keys()) != keys:
                    raise ValueError(f"Reload index mismatch in {shard}")
                for key in keys:
                    original = src.reader(src.weights[key]).get_slice(key)
                    dest = reader.get_slice(key)
                    shape = original.get_shape()
                    dtype = original.get_dtype()
                    if key.removesuffix(".weight") in src.native:
                        shape[-1] *= 2
                        dtype = "BF16"
                    if dest.get_shape() != shape or dest.get_dtype() != dtype:
                        raise ValueError(f"Invalid reloaded tensor shape or dtype: {key}")
                readers[shard] = reader
            result["checkpoint"] = str(checkpoint.resolve())
            result["manifest_sha256"] = hashlib.sha256((checkpoint/"conversion.json").read_bytes()).hexdigest()
            for norm in fold.norms:
                actual = readers[index[norm]].get_tensor(norm)
                if not torch.equal(actual, torch.ones_like(actual)):
                    raise ValueError(f"Reloaded norm not neutral: {norm}")
            for key in ("model.embed_tokens.weight", "model.layers.47.self_attn.q_norm.weight",
                        "model.layers.0.self_attn.k_norm.weight"):
                if not torch.equal(src.tensor(key), readers[index[key]].get_tensor(key)):
                    raise ValueError(f"Unexpected change to {key}")
        embed = src.tensor(fold.embedding)[[121, 2025, 2049, 18301, 994]].to(device).double()
        normalized = embed * torch.rsqrt(embed.square().mean(-1, keepdim=True) + src.config["rms_norm_eps"])
        names = ["lm_head"]
        for i in (0, 15, 31, 47):
            names.extend(f"model.layers.{i}.{s}" for s in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate", "mlp.experts.0.up_proj", "mlp.experts.37.gate_proj", "mlp.experts.127.down_proj"))
        for name in names:
            key = name + ".weight"
            source_rows = src.tensor(key)[:8].to(device)
            native = name in src.native
            w = (nvfp4_to_bf16(source_rows, src.tensor(name + ".weight_scale")[:8].to(device),
                                src.tensor(name + ".weight_scale_2").to(device))
                 if native else source_rows)
            g = src.tensor(fold.inputs[name]).to(device).double() if name in fold.inputs else None
            if g is not None:
                ref = (normalized * g) @ w.double().T
                full_precision = w.double() * g
                rel_err = ((normalized @ full_precision.T - ref).norm()/ref.norm()).item()
                if not rel_err < 1e-12:
                    raise ValueError(f"Unquantized folded equivalence mismatch: {name}, {rel_err}")
            else:
                full_precision = w.double()
                rel_err = None
            if native and target == "mxfp4":
                reference = dequantize(*quantize(full_precision.float().cpu())).bfloat16()
            elif native:
                from vllm.model_executor.layers.quantization.hif4_fake import _hif4_fake_quantize_hifx4_torch
                reference = _hif4_fake_quantize_hifx4_torch(full_precision.float().cpu()).bfloat16()
            else:
                reference = full_precision.cpu().to(w.dtype)
            if checkpoint:
                actual = readers[index[key]].get_slice(key)[:8]
            else:
                actual = fold.tensor(key)[:8]
            if not torch.equal(reference, actual):
                raise ValueError(f"Fold/quantization disagrees with independent reference: {name}")
            result["reference_projections"][name] = {"reference_exact": True, "tested_rows": len(w),
                                                     "unquantized_relative_error": rel_err}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validated {len(names)} representative real projections, {result['norms']} norms, "
          f"{result['consumers']} consumers and {scope['nvfp4_projections']} W4A4 tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", choices=["hif4", "mxfp4"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    with torch.inference_mode():
        check(**vars(parser.parse_args()))
