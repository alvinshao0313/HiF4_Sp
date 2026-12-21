"""Export fixed rotations and block UnPair with BF16 QDQ operands."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..fixed_rotations import mixh_operand
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from . import mixh, regh, standard_h
from .checkpoint import Checkpoint

METHODS = (*mixh.METHODS, regh.METHOD, *standard_h.METHODS)


def calibration_inputs(ck, calibration, smoke_text):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ck.root, local_files_only=True)
    if smoke_text is not None:
        if not smoke_text.strip():
            raise ValueError("Empty qualification text")
        ids = tokenizer(smoke_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        return [ids], {"qualification_text": smoke_text}

    import pyarrow.parquet as pq
    from ..e2e_diag_reconstruction.data.calibration import build_s1k_original_sample

    manifest = calibration / "calibration/s1k_clean/manifest.json"
    audit = calibration / "isolation/audit.json"
    split, checks = read_json(manifest), read_json(audit)
    train, val = (split["selected_indices"][k] for k in ("train", "val"))
    data = split["source"]
    path = Path(data["parquet"])
    if (not split["complete"] or split["seed"] != 42 or checks["status"] != "passed"
            or checks["s1k_cross_split_overlap"] or checks["s1k_test_overlap"]
            or len(train) != 128 or len(val) != 32 or len(set(train + val)) != 160
            or data["repo"] != "simplescaling/s1K-1.1_tokenized" or sha256(path) != data["sha256"]):
        raise ValueError("S1K calibration source, scope or isolation mismatch")
    table = pq.read_table(path, columns=["question", "solution", "text"])
    samples = [build_s1k_original_sample(tokenizer, table.slice(i, 1).to_pylist()[0], i) for i in train]
    ids = [s.sample_id for s in samples]
    if ids != checks["s1k"]["train"]["ids"] or any(not s.loss_mask.eq(1).all() for s in samples):
        raise ValueError("Expected the 128 original complete S1K training sequences")
    return [s.input_ids for s in samples], dict(
        calibration=str(calibration), sample_ids=ids, seed=42, source_sha256=data["sha256"],
        source_parquet=str(path), revision=data["revision"], manifest_sha256=sha256(manifest),
        audit_sha256=sha256(audit))


def save_checked(folder, filename, tensors, index, hashes):
    if not tensors:
        return 0
    if tensors.keys() & index.keys():
        raise ValueError(f"Repeated tensor in {filename}")
    path = folder / filename
    save_file(tensors, path, metadata={"format": "pt"})
    with safe_open(path, framework="pt") as reader:
        if set(reader.keys()) != tensors.keys():
            raise ValueError(f"Incorrect tensor list in {filename}")
        for key, original in tensors.items():
            value = reader.get_tensor(key)
            if original.dtype != value.dtype or not torch.equal(value, original):
                raise ValueError(f"Changed tensor on reload: {key}")
            index[key] = filename
    hashes[filename] = sha256(path)
    return sum(v.nbytes for v in tensors.values())


def copy_remaining(ck, folder, config, index, hashes):
    # Preserve biases, the unrotated residual path, routers, vision and KV metadata.
    keep = defaultdict(list)
    for key, shard in ck.weights.items():
        name, _, suffix = key.rpartition(".")
        if name in ck.native and suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
            continue
        keep[shard].append(key)
    size = 0
    for i, names in enumerate(keep.values()):
        values = {name: ck.tensor(name) for name in names}
        size += save_checked(folder, f"model-retained-{i:03}.safetensors", values, index, hashes)
    model = dict(ck.config, quantization_config=config)
    if model["model_type"] == "nemotron_h":
        model.pop("auto_map", None)
    write_json(model, folder / "config.json")
    for file in ck.root.iterdir():
        if (file.is_file() and file.name not in (*ck.metadata_files, "hf_quant_config.json")
                and not file.name.startswith("model-") and file.suffix not in (".safetensors", ".md")):
            copyfile(file, folder / file.name)
    return size


def implementation():
    here = Path(__file__).parent
    files = [Path(__file__), here / "mixh.py", here / "mixh_fit.py", here / "mixh_runtime.py",
             here / "fit.py", here / "layers.py", here / "runtime.py", here / "checkpoint.py",
             here / "unpair.py", here / "calibration.py", here / "entry.py", here / "mamba.py",
             here / "operands.py", here.parent / "fixed_rotations.py",
             here / "regh.py", here / "regh_runtime.py", here.parent / "diag_gradient/r64_transform.py",
             here / "standard_h.py", here / "standard_h_runtime.py", here / "walsh.py",
             here / "joint_rotation.py", here.parent / "qwen3_mxfp4/fht32.py",
             here.parent / "e2e_diag_reconstruction/data/calibration.py",
             here.parent / "e2e_diag_reconstruction/core/moe_semantic_hif4.py",
             here.parent / "qwen3_mxfp4/format.py", here.parent / "qwen3_mxfp4/kernels.py",
             here.parent / "qwen3_mxfp4_r16x2/transform.py", here.parent / "qwen3_mxfp4_r16x2/kernels.py",
             here.parents[2] / "HiFloat4/hif4gptq/gptq/gptq_utils.py"]
    return {str(p.relative_to(here.parents[2])): sha256(p) for p in files}


@torch.inference_mode()
def convert(source, output, method, *, stats=None, eta=None, device="cpu", calibration=None,
            smoke_text=None, smoke_layers=None, expert_parallel=False):
    direct = method == "mixh"
    standard = method in standard_h.METHODS
    if expert_parallel and (not standard or device != "cuda" or torch.cuda.device_count() != 2):
        raise ValueError("--expert-parallel requires standard H UnPair and exactly two visible CUDA devices")
    rotation = standard_h if standard else (regh if method == regh.METHOD else mixh)
    if not direct:
        from .unpair import gptq_options
        stats, eta = gptq_options(unpair=standard or method in ("mixh_unpair_gptq", regh.METHOD),
                                  stats=stats, eta=eta)
    rotation.check_options(method, stats, eta)
    if direct and (calibration is not None or smoke_text is not None):
        raise ValueError("Direct MixH rounding takes no calibration data")
    if not direct and (calibration is None) == (smoke_text is None):
        raise ValueError("For GPTQ provide exactly one of --calibration or --smoke-text")
    if smoke_layers is not None and smoke_layers < 1:
        raise ValueError("Expected a positive --smoke-layers")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    from .layers import Projection, TextBlocks

    with Checkpoint(source) as ck, TemporaryDirectory(dir=output.parent) as tmp:
        scope = ck.verify_headers()
        if expert_parallel and not any(".experts." in n for n in ck.native):
            raise ValueError("--expert-parallel requires a routed model")
        config = rotation.make_config(ck, method, stats, eta)
        if "lm_head" in ck.native:
            raise ValueError("The four sources have an unquantized output head")
        text_config = ck.config.get("text_config", ck.config)
        count = text_config["num_hidden_layers"]
        if smoke_layers is not None and smoke_layers > count:
            raise ValueError(f"Source has only {count} decoder layers")
        grouped = defaultdict(list)
        for name in sorted(ck.native):
            layer = int(name.split(".layers.")[1].split(".")[0])
            if not 0 <= layer < count:
                raise ValueError(f"Invalid layer for {name}")
            grouped[layer].append(name)
        folder = Path(tmp) / "model"
        folder.mkdir()
        code = implementation()
        corpus = None
        if not direct:
            from .mixh_fit import fit_layer
            sequences, corpus = calibration_inputs(ck, calibration, smoke_text)
            corpus.update(tokens=[len(s) for s in sequences],
                          token_sha256=[hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in sequences])
            blocks = TextBlocks(ck, device)
            hidden = blocks.embed(sequences)
        index, hashes, groups = {}, {}, []
        size = 0
        for i in range(smoke_layers or count):
            if direct:
                tensors = {name + ".weight": mixh_operand(Projection(ck, name, device).weight).cpu()
                           for name in grouped[i]}
            else:
                layer = blocks.load(i)
                groups.extend(fit_layer(layer, blocks, i, hidden, method, stats, eta,
                                        expert_parallel=expert_parallel))
                tensors = {n.name + ".weight": n.weight.detach().cpu().contiguous()
                           for n in layer.modules() if isinstance(n, Projection) and n.weight_only}
                del layer
            if tensors.keys() != {name + ".weight" for name in grouped[i]}:
                raise ValueError(f"Missing or extra {method} projection at layer {i}")
            for key, value in tensors.items():
                rows, packed = ck.tensor(key).shape
                if (value.dtype != torch.bfloat16 or value.shape != (rows, 2 * packed)
                        or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid {method} weight: {key}")
            size += save_checked(folder, f"model-layer-{i:03}.safetensors", tensors, index, hashes)
            del tensors
            print(f"layer {i+1}/{smoke_layers or count}, {len(index)} projections reloaded", flush=True)
            if standard and device == "cuda":
                for rank in range(2 if expert_parallel else 1):
                    print(f"GPU {rank} bytes allocated={torch.cuda.memory_allocated(rank)} "
                          f"peak={torch.cuda.max_memory_allocated(rank)}", flush=True)
        projected = len(index)
        complete = smoke_layers is None
        if complete:
            if index.keys() != {name + ".weight" for name in ck.native}:
                raise ValueError(f"{method} conversion did not cover all NVFP4 projections")
            size += copy_remaining(ck, folder, config, index, hashes)
        write_json(dict(weight_map=index, metadata={"total_size": size}), folder / "model.safetensors.index.json")
        spec = standard_h.rotation(method) if standard else rotation.ROTATION
        info = dict(source=str(ck.root), source_id=ck.source_id(), target=config["target"], method=method,
                    stats=stats, eta=eta, operand_storage="BF16 QDQ", converted_projections=projected,
                    complete=complete, qualification=not complete or smoke_text is not None,
                    shards_sha256=hashes, code_sha256=code, device=device, **scope, **spec)
        if not direct:
            if standard:
                info["expert_parallel"] = expert_parallel
            a = "Q_HiF4(XR)" if config["target"] == "hif4" else "Q_MXFP4(XR)"
            info.update(block_size=128, damping_fraction=.01, activation_order=False,
                        gptq_input=a if stats == "a" else "XR", corpus=corpus, groups=groups)
        write_json(info, folder / "conversion.json")
        if output.exists():
            raise FileExistsError(output)
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--stats", choices=["a", "xr"], help="Default: xr for paired GPTQ, a for block UnPair")
    parser.add_argument("--eta", type=float, help="Relative ridge coefficient for block UnPair (default: 0.01)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--expert-parallel", action="store_true",
                        help="Fit standard H UnPair experts on two GPUs, keeping all calibration tokens")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--calibration", type=Path, help="Clean S1K run containing calibration/ and isolation/")
    data.add_argument("--smoke-text", help="One sequence for qualification only")
    parser.add_argument("--smoke-layers", type=int, help="Export only this prefix, without an inference config")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    convert(**vars(args))
