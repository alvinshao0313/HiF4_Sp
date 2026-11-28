"""Audit Qwen3-30B complete-residual BRQ and projection-local Walsh exports."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FusedRotation
from ..paper_baselines.operands import converted_weight, nvfp4_to_bf16, operand
from ..paper_baselines.runtime import PaperConfig
from ..qwen3_mxfp4.format import quantize, dequantize
from .q30_validate import expected_inputs


def block_matrix(size, signed):
    indices = range(size)
    h = torch.tensor([[(-1) ** ((i & j).bit_count()) for j in indices] for i in indices],
                     dtype=torch.float64) / (size ** .5)
    if signed:
        signs = torch.randint(0, 2, (size,), generator=torch.Generator().manual_seed(17)) * 2 - 1
        h = signs[:, None] * h
    return h


def rotate(w, matrix):
    return (w.double().reshape(-1, matrix.shape[0]) @ matrix).reshape(w.shape)


def reference_qdq(w, target):
    if target == "mxfp4":
        return dequantize(*quantize(w.float())).bfloat16()
    from vllm.model_executor.layers.quantization.hif4_fake import _hif4_fake_quantize_hifx4_torch
    return _hif4_fake_quantize_hifx4_torch(w.float()).bfloat16()


def check(source, method, target, receipt, checkpoint=None):
    gpu = torch.device("cuda")
    size = 64 if target == "hif4" else 32
    fused = method == "brq_fused"
    h = block_matrix(size, fused)
    with Checkpoint(source) as src, ExitStack() as stack:
        scope = src.verify_headers()
        if len(src.native) != 18624 or src.config["model_type"] != "qwen3_moe":
            raise ValueError("Expected Qwen3-30B full NVFP4 scope")
        consumers = expected_inputs(src.config)
        norms = set(consumers.values())
        rotation = FusedRotation(src, target, 17, gpu) if fused else None
        if fused and (rotation.inputs != consumers or rotation.tied_head
                      or not torch.equal(rotation.rotation.cpu(), h.float())):
            raise ValueError("BRQ consumer graph or seeded rotation differs")
        spec = {"quant_method": "paper_fp4", "target": target, "method": method,
                "seed": 17 if fused else None, "storage": "bf16_dequantized_operands",
                "nvfp4": sorted(src.native), "fp8": [], "kv_cache_quant_algo": src.quant.get("kv_cache_quant_algo")}
        records = {"method": method, "target": target, "source_id": src.source_id(), **scope,
                   "signed_rotation": fused, "reference_projections": {}}
        if checkpoint:
            manifest = json.loads((checkpoint / "conversion.json").read_text())
            config = json.loads((checkpoint / "config.json").read_text())
            saved = config["quantization_config"]
            if (any(saved[k] != v for k, v in spec.items()) or manifest["method"] != method or
                    manifest["target"] != target or manifest["source_id"] != src.source_id()):
                raise ValueError("Export does not match expected configuration")
            index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
            expected = {k for k in src.weights if k.rpartition(".")[0] not in src.native or
                        k.rpartition(".")[2] not in ("input_scale", "weight_scale", "weight_scale_2")}
            if set(index) != expected:
                raise ValueError("Incomplete or unexpected exported tensor scope")
            groups = defaultdict(set)
            for key, shard in index.items():
                groups[shard].add(key)
            readers = {}
            for shard, keys in groups.items():
                reader = stack.enter_context(safe_open(checkpoint/shard, framework="pt"))
                readers[shard] = reader
                if set(reader.keys()) != keys:
                    raise ValueError(f"Reload index mismatch in {shard}")
                for key in keys:
                    before = src.reader(src.weights[key]).get_slice(key)
                    after = reader.get_slice(key)
                    shape, dtype = before.get_shape(), before.get_dtype()
                    if key.removesuffix(".weight") in src.native:
                        shape[-1] *= 2
                        dtype = "BF16"
                    if after.get_shape() != shape or after.get_dtype() != dtype:
                        raise ValueError(f"Unexpected tensor shape or dtype for {key}")
                    if key in norms:
                        val = reader.get_tensor(key)
                        ref = torch.ones_like(val) if fused else src.tensor(key)
                        if not torch.equal(val, ref):
                            raise ValueError(f"Incorrect norm {key}")
                    elif not fused and key.removesuffix(".weight") not in src.native:
                        if not torch.equal(src.tensor(key), reader.get_tensor(key)):
                            raise ValueError(f"Unexpected online change to {key}")
            records.update(checkpoint=str(checkpoint.resolve()), conversion_sha256=hashlib.sha256(
                (checkpoint / "conversion.json").read_bytes()).hexdigest())
        cfg = PaperConfig(spec)
        a = torch.cat([torch.eye(size), torch.ones(1, size), src.tensor("model.embed_tokens.weight")[:8,:size].float()])
        ref = reference_qdq(a if fused else rotate(a,h),target)
        if not torch.equal(cfg.activation(a.bfloat16().to(gpu)).cpu(), ref):
            raise ValueError("Runtime hidden or intermediate input transform mismatch")
        if not torch.equal(cfg.activation(a.bfloat16().cpu()),ref):
            raise ValueError("CPU and GPU target activation transforms disagree")
        names = ["lm_head", "model.embed_tokens"]
        for layer in (0,15,31,47):
            names.extend(f"model.layers.{layer}.{part}" for part in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate", "mlp.experts.0.gate_proj", "mlp.experts.42.up_proj", "mlp.experts.127.down_proj"))
        for name in names:
            key = name + ".weight"
            native = name in src.native
            count = size if fused and name in rotation.outputs else 8
            w = src.tensor(key)[:count]
            if native:
                w = nvfp4_to_bf16(w, src.tensor(name + ".weight_scale")[:count], src.tensor(name + ".weight_scale_2"))
            if not fused and native:
                w = rotate(w,h)
            elif fused:
                if name in consumers:
                    w = rotate(w.double() * src.tensor(consumers[name]).double(),h)
                elif name == "model.embed_tokens":
                    w = rotate(w,h)
                elif name in rotation.outputs:
                    w = rotate(w.T,h).T.contiguous()
            ref = reference_qdq(w,target) if native else w.bfloat16()
            if checkpoint:
                actual = readers[index[key]].get_slice(key)[:count]
            elif fused:
                actual = rotation.tensor(key)[:count]
            elif native:
                actual = converted_weight(src, name, target, method, None, gpu)[:count]
            else:
                actual = src.tensor(key)[:count]
            differences = int((ref != actual).sum())
            if fused and differences:
                # The released BRQ baseline multiplies its stored FP32 H32/H64 before QDQ.
                # Near a BF16 or FP4 midpoint, its accumulator can pick the other adjacent code.
                # Match the baseline's 256-row GEMM shape: the CUDA reduction selected
                # for eight sampled rows can straddle a different BF16 midpoint.
                tile = src.tensor(key)[:256].to(gpu)
                if native:
                    tile = nvfp4_to_bf16(tile, src.tensor(name + ".weight_scale")[:256].to(gpu),
                                         src.tensor(name + ".weight_scale_2").to(gpu))
                dense = tile.float()
                matrix = h.to(gpu, torch.float32)
                if name in consumers:
                    dense = dense * src.tensor(consumers[name]).to(gpu).float()
                if name in consumers or name == "model.embed_tokens":
                    dense = (dense.unflatten(-1,(-1,size)) @ matrix).reshape_as(dense)
                elif name in rotation.outputs:
                    dense = (dense.T.unflatten(-1,(-1,size)) @ matrix).reshape_as(dense.T).T.contiguous()
                dense = dense[:count].cpu()
                tol = size * torch.finfo(torch.float32).eps * w.abs().max()
                torch.testing.assert_close(dense.double(), w.double(), rtol=0, atol=float(tol))
                ref = reference_qdq(dense, target) if native else dense.bfloat16()
            if not torch.equal(ref, actual):
                raise ValueError(f"Independent dense Walsh + QDQ reference mismatch at {key}: "
                                 f"{(ref != actual).sum()} / {ref.numel()}")
            records["reference_projections"][name] = {"rows":count,"fp64_vs_formal_differences":differences}
        records["exit_code"] = 0
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(records,indent=2)+"\n")
    print(f"Verified {method}/{target}, {len(names)} independent projection references, activation QDQ and scope")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("method",choices=("brq_fused","walsh_online"))
    p.add_argument("target",choices=("hif4","mxfp4"))
    p.add_argument("receipt",type=Path)
    p.add_argument("--checkpoint",type=Path)
    with torch.inference_mode():
        check(**vars(p.parse_args()))
