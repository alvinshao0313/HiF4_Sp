"""Select complete WikiText-2 validation paragraphs for paired activation measurements."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import Dataset, config
from transformers import AutoTokenizer

from .compare import RUN

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
ARROW = (Path(config.HF_DATASETS_CACHE) / "Salesforce___wikitext" / "wikitext-2-raw-v1"
         / "0.0.0" / REVISION / "wikitext-validation.arrow")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow", type=Path, default=ARROW)
    parser.add_argument("--output", type=Path, default=RUN / "activation_wikitext2/cohort.json")
    args = parser.parse_args()
    models = json.loads((RUN / "references.json").read_text())["models"]
    tokenizers = {k: AutoTokenizer.from_pretrained(v["source_snapshot"], local_files_only=True)
                  for k, v in models.items()}
    data = Dataset.from_file(str(args.arrow))
    indices = list(range(len(data)))
    random.Random(42).shuffle(indices)
    samples = []
    for row in indices:
        text = data[row]["text"].strip()
        if not text or text.startswith("="):
            continue
        ids = {key: tok.encode(text, add_special_tokens=False) for key, tok in tokenizers.items()}
        if all(128 <= len(seq) <= 256 for seq in ids.values()):
            samples.append({"row": row, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "token_ids": ids})
            if len(samples) == 32:
                break
    if len(samples) != 32:
        raise ValueError("Fewer than 32 eligible paragraphs")
    with args.arrow.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    cohort = {
        "dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
        "split": "validation", "revision": REVISION, "arrow_sha256": dataset_hash,
        "source_rows": len(data), "seed": 42,
        "sampling": "Shuffle zero-based rows with Python Random(42). Strip outer whitespace, "
                    "skip empty or heading rows, take the first 32 complete paragraphs with "
                    "128 to 256 tokens inclusive under both native tokenizers.",
        "encoding": "Separate sequences, no added special tokens, chat template, or padding.",
        "tokenizers": {key: {"model": ref["model"], "revision": ref["revision"]}
                       for key, ref in models.items()},
        "display_row": samples[0]["row"], "display_tokens": 128,
        "tokens": {key: sum(len(s["token_ids"][key]) for s in samples) for key in tokenizers},
        "samples": samples,
    }
    content = json.dumps(cohort, ensure_ascii=False, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != content:
        raise ValueError(f"A different cohort already exists at {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content)
    print(f"{args.output}: {len(samples)} paragraphs, {cohort['tokens']}, display row {cohort['display_row']}")


if __name__ == "__main__":
    main()
