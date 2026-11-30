"""Capture unrotated projection inputs for the paired WikiText rotation diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import transformers
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from ..norm_fusion.activation_cohort import ARROW, RUN
from .checkpoint import Checkpoint
from .layers import Projection, TextBlocks


OUTPUT = RUN.parent / "rotation_wiki_blocks_20261130"
SOURCE_COHORT = RUN / "activation_wikitext2/cohort.json"
NEMOTRON = {
    "N9": ("nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4", "8556c9164ddb43fe1f4f4ad730593b3c5e3f7328"),
    "N30": ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4", "6efb4a2a1c1fa277ce7b3df7a1416255011b1c99"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def models():
    qwen = json.loads((RUN / "references.json").read_text())["models"]
    refs = {k: (qwen[k]["model"], qwen[k]["revision"]) for k in ("Q30", "Q4Q")}
    refs.update(NEMOTRON)
    return {k: {"model": name, "revision": rev,
                "path": snapshot_download(name, revision=rev, local_files_only=True)}
            for k, (name, rev) in refs.items()}


def read_cohort(refs):
    source = json.loads(SOURCE_COHORT.read_text())
    if digest(ARROW) != source["arrow_sha256"]:
        raise ValueError("WikiText-2 validation file differs from the prior cohort")
    data = Dataset.from_file(str(ARROW))
    tokenizers = {k: AutoTokenizer.from_pretrained(v["path"], local_files_only=True)
                  for k, v in refs.items()}
    samples = []
    for entry in source["samples"]:
        text = data[entry["row"]]["text"].strip()
        if hashlib.sha256(text.encode()).hexdigest() != entry["text_sha256"]:
            raise ValueError(f"WikiText paragraph hash mismatch at {entry['row']}")
        ids = {k: t.encode(text, add_special_tokens=False) for k, t in tokenizers.items()}
        if any(ids[k] != seq for k, seq in entry["token_ids"].items()):
            raise ValueError(f"Qwen tokenizer mismatch at {entry['row']}")
        samples.append({"row": entry["row"], "text": text, "text_sha256": entry["text_sha256"], "token_ids": ids})
    if len(samples) != 32 or len({e["row"] for e in samples}) != len(samples):
        raise ValueError("The source cohort must contain 32 distinct rows")
    return {k: source[k] for k in ("dataset", "config", "split", "revision", "seed", "arrow_sha256")} | {
        "selection": "Reuse all rows of the norm-fusion WikiText-2 validation cohort in its original order.",
        "encoding": source["encoding"], "source_cohort": str(SOURCE_COHORT),
        "source_cohort_sha256": digest(SOURCE_COHORT), "samples": samples}


@torch.inference_mode()
def capture(model, ref, samples, output):
    ids = [torch.tensor(s["token_ids"][model], dtype=torch.long) for s in samples]
    rows = np.array([s["row"] for s in samples])
    offsets = np.cumsum([0] + [len(s) for s in ids])
    captured = []
    with Checkpoint(ref["path"]) as source:
        if source.root.name != ref["revision"]:
            raise ValueError(f"Wrong source snapshot for {model}")
        blocks = TextBlocks(source, "cuda")
        path = "mixer.in_proj" if blocks.kind == "nemotron_h" else "self_attn.q_proj"
        width, depth = blocks.cfg.hidden_size, blocks.cfg.num_hidden_layers
        candidates = [i for i in range(depth) if f"{blocks.root}.layers.{i}.{path}" in source.native]
        selected = min(candidates, key=lambda i: (abs(2*i - depth + 1), i))
        full_path = f"{blocks.root}.layers.{selected}.{path}"
        print(f"{model} layer {selected}/{depth}, {full_path}, {offsets[-1]} tokens", flush=True)
        inputs = [x.cuda() for x in blocks.embed(ids)]
        for index in range(selected + 1):
            layer = blocks.load(index)
            if index == selected:
                proj = layer.get_submodule(path)
                if not isinstance(proj, Projection) or proj.fp8 or proj.target or proj.weight_only:
                    raise ValueError(f"Unexpected projection mode at {full_path}")

                def record(module, args):
                    value = args[0]
                    if value.dtype != torch.bfloat16 or value.shape != (1, len(ids[len(captured)]), width):
                        raise ValueError(f"Unexpected activation at {full_path}: {value.shape}, {value.dtype}")
                    captured.append(value[0].float().cpu().numpy())

                handle = proj.register_forward_pre_hook(record)
            for j, x in enumerate(inputs):
                inputs[j] = layer(x, **blocks.kwargs(index, x))
            if index == selected:
                handle.remove()
            del layer
        source_id = source.source_id()
    x = np.concatenate(captured)
    if len(captured) != len(ids) or x.shape != (offsets[-1], width) or not np.isfinite(x).all():
        raise ValueError(f"Invalid or incomplete captured activation for {model}")
    out = output / f"{model}.npz"
    tmp = out.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez(f, x=x, token_ids=torch.cat(ids).numpy(), offsets=offsets, row_ids=rows,
                 layer=np.array(selected), projection=np.array(full_path), model=np.array(model))
    tmp.replace(out)
    return {**ref, "source_id": source_id, "decoder_layers": depth,
            "eligible_layers": candidates, "layer": selected, "projection": full_path,
            "tokens": int(offsets[-1]), "paragraphs": len(samples), "hidden_size": width,
            "dtype": "Exact BF16 input stored as float32.", "npz_sha256": digest(out)}


def main(output):
    refs = models()
    cohort = read_cohort(refs)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cohort.json", cohort)
    report = {
        "cohort_sha256": digest(output / "cohort.json"), "models": {},
        "environment": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                        "device": torch.cuda.get_device_name(), "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES")},
        "command": sys.argv, "script_sha256": digest(Path(__file__)),
        "method": "Unrotated retained-gain native NVFP4 W4A4 source trajectory in TextBlocks. "
                  "Forward pre-hook on the selected original NVFP4 projection, before activation QDQ. "
                  "Each paragraph is independently embedded and replayed without padding, prompts, or added tokens.",
        "layer_rule": "Layer closest to (decoder_layers-1)/2 with a native NVFP4 attention q_proj (Qwen) "
                      "or native NVFP4 Mamba mixer.in_proj (Nemotron). Ties go to the lower index."}
    for model, ref in refs.items():
        report["models"][model] = capture(model, ref, cohort["samples"], output)
        write_json(output / "inputs.json", report)
        print(f"{model} wrote {output / (model + '.npz')}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(**vars(parser.parse_args()))
