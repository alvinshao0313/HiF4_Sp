"""NVFP4 -> MXFP4 with AWQ, MR-GPTQ or GPTAQ, with or without UnPair."""
import argparse
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..qwen3_mxfp4.format import SCALE_RULE
from .mixh import _scope_digest


QUANT_METHOD = "paper_unpair_ptq"
METHODS = ("awq", "mrgptq", "gptaq")
TRANSFORMS = ("none", "paired", "unpair")
DIVISORS = "paper_metadata/input_divisors.safetensors"


def settings(method, transform, eta):
    if method not in METHODS or transform not in TRANSFORMS:
        raise ValueError("Unknown weight method or transform")
    if method == "mrgptq" and transform == "none":
        raise ValueError("MR-GPTQ already includes H32, choose paired or unpair")
    if transform == "unpair":
        if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta <= 0:
            raise ValueError("UnPair requires a positive finite eta")
    elif eta is not None:
        raise ValueError("Only UnPair takes --eta")
    return dict(quant_method=QUANT_METHOD, method=method, target="mxfp4", seed=None,
                transform=transform, eta=eta, group_size=32, norms_retained=True,
                rotation="none" if transform == "none" else "H32", rotation_dtype="float32",
                storage="bf16_dequantized_operands", activation_scale_rule=SCALE_RULE,
                input_divisors=DIVISORS if method == "awq" else None,
                weight_grid="FP-Quant MSE E8M0 x 4/3" if method == "mrgptq" else SCALE_RULE)


def validate_config(config):
    expected = settings(config["method"], config["transform"], config["eta"])
    if (any(k not in config or config[k] != v for k, v in expected.items())
            or "input_sign_flips" in config):
        raise ValueError("Inconsistent UnPair PTQ activation or weight format")
    names = config["nvfp4"]
    if (not names or names != sorted(set(names)) or config["fp8"]
            or _scope_digest(names) != config["scope_sha256"]):
        raise ValueError("Invalid PTQ projection scope")
    if config["method"] == "awq" and not config.get("divisors_sha256"):
        raise ValueError("Missing AWQ channel scale digest")


def activation(x, transform, divisor=None):
    from .operands import operand
    if divisor is not None:
        x = x.float() / divisor
    return operand(x, "mxfp4", "direct" if transform == "none" else "walsh_online")


@torch.inference_mode()
def convert(source, output, method, *, transform="unpair", eta=None, device="cpu",
            calibration=None, smoke_text=None, smoke_layers=None):
    from ..reasoning_trace_calibration.artifacts import sha256, write_json
    from .checkpoint import Checkpoint
    from .layers import Projection, TextBlocks
    from .mixh_convert import calibration_inputs, copy_remaining, implementation, save_checked
    from .unpair_ptq_fit import fit_layer, recipe

    if transform == "unpair" and eta is None:
        eta = .01
    config = settings(method, transform, eta)
    if (calibration is None) == (smoke_text is None):
        raise ValueError("Provide exactly one of --calibration and --smoke-text")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with Checkpoint(source) as ck, TemporaryDirectory(dir=output.parent) as tmp:
        scope = ck.verify_headers()
        if ck.fp8 or "lm_head" in ck.native:
            raise ValueError("Expected NVFP4 decoder projections and an unquantized output head")
        blocks = TextBlocks(ck, device)
        count = blocks.cfg.num_hidden_layers
        if smoke_layers is not None and not 1 <= smoke_layers <= count:
            raise ValueError("Invalid qualification prefix")
        names = sorted(ck.native)
        config.update(nvfp4=names, fp8=[], scope_sha256=_scope_digest(names),
                      kv_cache_quant_algo=ck.quant.get("kv_cache_quant_algo"))
        original = ck.config.get("quantization_config", {})
        if "kv_cache_scheme" in original:
            config["kv_cache_scheme"] = original["kv_cache_scheme"]
        code = implementation()
        here = Path(__file__).parent
        for filename in ("unpair_ptq.py", "unpair_ptq_fit.py", "unpair_quant.py", "unpair_ptq_entry.py"):
            code[str((here / filename).relative_to(here.parents[2]))] = sha256(here / filename)
        sequences, corpus = calibration_inputs(ck, calibration, smoke_text)
        corpus.update(tokens=[len(s) for s in sequences],
                      token_sha256=[hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in sequences])
        hidden = blocks.embed(sequences)
        native = list(hidden) if method == "gptaq" else None
        folder = Path(tmp) / "model"
        folder.mkdir()
        index, hashes, divisors, groups = {}, {}, {}, []
        size = 0
        for i in range(smoke_layers or count):
            layer = blocks.load(i)
            groups.extend(fit_layer(layer, blocks, i, hidden, native, method, transform, eta))
            tensors = {}
            for node in layer.modules():
                if not isinstance(node, Projection):
                    continue
                key = node.name + ".weight"
                rows, packed = ck.tensor(key).shape
                w = node.weight.detach().cpu().contiguous()
                if (w.shape != (rows, 2 * packed) or w.dtype != torch.bfloat16
                        or not torch.isfinite(w).all() or not (node.weight_only or node.target == "mxfp4")):
                    raise ValueError(f"Invalid frozen weight at {key}")
                tensors[key] = w
                if method == "awq":
                    scale = node.channel_scale
                    if (scale.shape != (w.shape[1],) or scale.dtype != torch.float32
                            or not torch.isfinite(scale).all() or (scale <= 0).any()):
                        raise ValueError(f"Invalid AWQ divisor at {key}")
                    divisors[node.name] = scale.cpu().clone()
            size += save_checked(folder, f"model-layer-{i:03}.safetensors", tensors, index, hashes)
            del layer, tensors
            print(f"layer {i+1}/{smoke_layers or count}, {len(index)} projections reloaded", flush=True)
        expected = {name for name in names if int(name.split(".layers.")[1].split(".")[0]) < (smoke_layers or count)}
        if (not expected or index.keys() != {name + ".weight" for name in expected}
                or (smoke_layers is None and expected != ck.native)):
            raise ValueError("Missing or unexpected converted projections")
        if method == "awq":
            (folder / DIVISORS).parent.mkdir()
            sidecar = {}
            save_checked(folder, DIVISORS, divisors, {}, sidecar)
            config["divisors_sha256"] = sidecar[DIVISORS]
        validate_config(config)
        complete = smoke_layers is None
        if complete:
            size += copy_remaining(ck, folder, config, index, hashes)
        write_json(dict(weight_map=index, metadata={"total_size": size}), folder / "model.safetensors.index.json")
        info = dict(source=str(ck.root), source_id=ck.source_id(), **scope, **config,
                    converted_projections=len(expected), complete=complete, groups=groups, corpus=corpus,
                    qualification=not complete or smoke_text is not None, device=device, code_sha256=code,
                    shards_sha256=hashes, recipe=recipe(method))
        write_json(info, folder / "conversion.json")
        if output.exists():
            raise FileExistsError(output)
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--transform", choices=TRANSFORMS, default="unpair")
    parser.add_argument("--eta", type=float, help="UnPair relative damping (default 0.01)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--calibration", type=Path, help="Isolated S1K calibration root")
    data.add_argument("--smoke-text", help="Qualification input only")
    parser.add_argument("--smoke-layers", type=int, help="Export a decoder prefix without an inference config")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    convert(**vars(args))
