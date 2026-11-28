"""Compare all four unquantized Qwen3-30B first-block outputs on real text embeddings."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FusedRotation
from ..paper_baselines.layers import Projection, TextBlocks
from .q30_rotation_check import block_matrix


def apply_matrix(x, h):
    return (x.unflatten(-1, (-1, h.shape[0])) @ h).reshape_as(x)


def check(source, target, output):
    device = torch.device("cuda")
    size = 64 if target == "hif4" else 32
    texts = ["Turning model weights into another format can change numerical precision.",
             "A train travels ten miles in fifteen minutes. Its speed is"]
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    ids = [tok.encode(s) for s in texts]
    records = {}
    with Checkpoint(source) as src:
        reader = TextBlocks(src, device)
        xs = [z.to(device).float() for z in reader.embed([torch.tensor(seq) for seq in ids])]
        fusion = FusedRotation(src, target, 17, device)
        h = block_matrix(size, False).to(device,torch.float32)
        for method in ("direct", "norm_fused", "brq_fused", "walsh_online"):
            layer = reader.load(0).float()
            router_slots = []
            hooks = [layer.mlp.gate.register_forward_hook(lambda _m,_x,y: router_slots.append(y[-1].clone()))]
            for path, mod in layer.named_modules():
                name = mod.name if isinstance(mod,Projection) else f"model.layers.0.{path}"
                if isinstance(mod,Projection):
                    mod.weight_only = True
                    if method == "walsh_online":
                        mod.weight.copy_(apply_matrix(mod.weight,h))
                        hooks.append(mod.register_forward_pre_hook(lambda _m, args: (apply_matrix(args[0],h),)))
                if method in ("norm_fused","brq_fused") and name in fusion.inputs:
                    gain = src.tensor(fusion.inputs[name]).to(device).float()
                    mod.weight.mul_(gain)
                    if method == "brq_fused":
                        mod.weight.copy_(apply_matrix(mod.weight,fusion.rotation))
                if method == "brq_fused" and name in fusion.outputs:
                    mod.weight.copy_(apply_matrix(mod.weight.T,fusion.rotation).T.contiguous())
            if method in ("norm_fused","brq_fused"):
                layer.input_layernorm.weight.fill_(1)
                layer.post_attention_layernorm.weight.fill_(1)
            samples = [apply_matrix(x,fusion.rotation) for x in xs] if method == "brq_fused" else xs
            outputs = [layer(x,**reader.kwargs(0,x)) for x in samples]
            if method == "brq_fused":
                outputs = [apply_matrix(y,fusion.rotation.T) for y in outputs]
            for hook in hooks:
                hook.remove()
            if method == "direct":
                ref_outputs, ref_slots = outputs, router_slots
            relative = [float((y-ref).norm()/ref.norm()) for y,ref in zip(outputs,ref_outputs)]
            missed = [int((idx!=ref).sum()) for idx,ref in zip(router_slots,ref_slots)]
            records[method] = {"relative_l2":relative,"different_top8_slots":missed}
            if max(relative)>1e-5 or any(missed):
                raise ValueError(f"{method} high-precision block parity: {records[method]}")
            del layer
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"source":str(source),"layer":0,"inputs":texts,"token_ids":ids,
                                  "precision":"FP32 decoder; decoded NVFP4; no W/A requantization",
                                  "target_group_size":size,"records":records},indent=2)+"\n")
    print(records,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",choices=("hif4","mxfp4"))
    parser.add_argument("output",type=Path)
    with torch.inference_mode():
        check(**vars(parser.parse_args()))
