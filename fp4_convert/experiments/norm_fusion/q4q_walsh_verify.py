"""Audit Qwen3.5 online Walsh against an explicit unsigned Sylvester matrix."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.operands import nvfp4_to_bf16, operand
from ..paper_baselines.runtime import PaperConfig


def dense_sylvester(size):
    signs = [[(-1) ** ((i & j).bit_count()) for j in range(size)] for i in range(size)]
    return torch.tensor(signs, device="cuda", dtype=torch.float64) / size**0.5


def rotate(value, matrix):
    return (value.double().unflatten(-1, (-1, len(matrix))) @ matrix).reshape_as(value)


@torch.inference_mode()
def verify(source, model):
    config = json.loads((model / "config.json").read_text())
    manifest = json.loads((model / "conversion.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    tag = config["quantization_config"]
    size = {"hif4": 64, "mxfp4": 32}[manifest["target"]]
    basis = dense_sylvester(size)
    # Exercise the actual source embedding and a basis impulse that exposes permutations and signs.
    toks = AutoTokenizer.from_pretrained(source.root, local_files_only=True)
    ids = toks.encode("Which shape has exactly three sides?", return_tensors="pt")[0]
    hidden = source.tensor("model.language_model.embed_tokens.weight")[ids].cuda()
    probes = torch.cat((hidden, torch.ones_like(hidden[:1]), torch.eye(size, device="cuda",
                       dtype=torch.bfloat16).repeat(1, hidden.shape[1] // size)))
    target = manifest["target"]
    runtime = PaperConfig(tag)
    if not torch.equal(runtime.activation(probes), operand(rotate(probes, basis).float(), target)):
        raise ValueError("Online activation differs from unsigned natural-order Sylvester plus direct QDQ")
    if not (source.config["tie_word_embeddings"] and config["tie_word_embeddings"]
            and config["text_config"]["tie_word_embeddings"] and "lm_head.weight" not in index
            and tag["target"] == target and set(tag["nvfp4"]) == source.native
            and tag["method"] == manifest["method"] == "walsh_online" and tag["seed"] is None
            and manifest["source_id"] == source.source_id()):
        raise ValueError("Walsh-only scope or source identity differs")
    expected_keys = {k for k in source.weights if not (k.rpartition(".")[0] in source.native and
                     k.rpartition(".")[2] in ("input_scale", "weight_scale", "weight_scale_2"))}
    if set(index) != expected_keys:
        raise ValueError("Unexpected exported state or an extra/lost tensor")
    rotated = unchanged = unchanged_norms = 0
    parity = {}
    with ExitStack() as stack:
        readers = {s: stack.enter_context(safe_open(model / s, framework="pt")) for s in set(index.values())}
        for shard, reader in readers.items():
            if set(reader.keys()) != {key for key, filename in index.items() if filename == shard}:
                raise ValueError(f"Index and shard header disagree: {shard}")
        for key, shard in index.items():
            dest = readers[shard].get_tensor(key)
            name = key.removesuffix(".weight")
            if name not in source.native:
                if not torch.equal(dest, source.tensor(key)):
                    raise ValueError(f"Non-target tensor or norm changed: {key}")
                unchanged += 1
                unchanged_norms += "norm" in key and key.startswith("model.language_model.")
                continue
            packed = source.tensor(key)
            if dest.dtype != torch.bfloat16 or dest.shape != (packed.shape[0], packed.shape[1] * 2):
                raise ValueError(f"Invalid exported shape/dtype: {key}")
            rows = [0, packed.shape[0] // 2, packed.shape[0] - 1]
            weight = nvfp4_to_bf16(packed[rows].cuda(), source.tensor(name + ".weight_scale")[rows].cuda(),
                                  source.tensor(name + ".weight_scale_2").cuda())
            transformed = rotate(weight, basis)
            if not torch.equal(operand(transformed.float(), target).cpu(), dest[rows]):
                raise ValueError(f"Saved weights differ from explicit H{size} reference: {key}")
            suffix = name.rsplit(".", 1)[1]
            if suffix not in parity:
                # Repeating real token features extends the same equivalence test to MLP down-proj K.
                repeats = (weight.shape[1] + hidden.shape[1] - 1) // hidden.shape[1]
                x = hidden.repeat(1, repeats)[:, :weight.shape[1]].double()
                y = x @ weight.double().T
                after = rotate(x, basis) @ transformed.T
                err = ((after - y).norm() / y.norm()).item()
                if not err < 1e-10:
                    raise ValueError(f"Offline/online rotations fail to cancel for {key}: relative L2 {err}")
                parity[suffix] = err
            rotated += 1
    return dict(checkpoint=str(model.resolve()), source=str(source.root), source_id=source.source_id(),
                target=target, method="walsh_online", rotation_group_size=size, random_signs=False,
                native_weights_checked=rotated, rows_checked_per_native_weight=3,
                unchanged_tensors_checked=unchanged, unchanged_text_norm_tensors=unchanged_norms,
                prequant_relative_l2_by_projection=parity, activation_probe_rows=len(probes),
                activation_reference="Natural Sylvester entry (-1)**popcount(i & j)/sqrt(G), float64",
                **{k + "_sha256": hashlib.sha256((model / f).read_bytes()).hexdigest()
                   for k, f in (("config", "config.json"), ("conversion", "conversion.json"),
                                ("index", "model.safetensors.index.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    with Checkpoint(args.source) as original:
        receipt = verify(original, args.model)
    with args.receipt.open("x") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    print(json.dumps(receipt, indent=2))
