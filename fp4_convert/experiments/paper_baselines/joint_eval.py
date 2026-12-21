"""Run selected budgets for one Q30 input group. Each worker owns one GPU."""
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import _rms_norm, qdq_native_nvfp4
from ..qwen3_mxfp4.format import nvfp4_to_bf16
from ..reasoning_trace_calibration.artifacts import read_json, sha256, tensor_digest, write_json
from .checkpoint import Checkpoint
from .joint_fit import fit_selected
from .joint_rotation import WIDTH, activation, score_rotations
from .joint_search import select_rotation
from .unpair_eval import inputs, PROJECTIONS

SEEDS = (20261220, 20261221, 20261222)
WIKI_HASH = "6e8bf5839b444b5543baa10ac9e3ea896a9ee0f8fc87f0d38b8e10e33b04454c"
C2_HASH = "c4d03d3ee7673301d29c838d0580bcc7fe325a26400361a15c5214a1ef8a0211"


def verify_sources(c2, wiki):
    if sha256(c2) != C2_HASH or sha256(wiki / "prefix/records.json") != WIKI_HASH:
        raise ValueError("Unexpected C2 or WikiText-2 batch")
    prior, meta = read_json(c2), read_json(wiki / "prefix/records.json")
    if prior["source"] != meta["snapshot"] or meta["wiki_hash"] != sha256(wiki / "wiki.json"):
        raise ValueError("Mismatched Q30 source or WikiText cohort")
    samples = read_json(wiki / "wiki.json")["samples"]
    lengths = [len(s["token_ids"]["Q30"]) for s in samples]
    if (len(samples) != 32 or len({s["sha256"] for s in samples}) != 32
            or lengths != meta["lengths"] or sum(lengths[:24]) != 4592 or sum(lengths[24:]) != 1500):
        raise ValueError("Expected original ordered, distinct 24/8 complete paragraphs")
    return prior, meta


def load_group(ck, layer, wiki, meta, device):
    names = [f"model.layers.{layer}.self_attn.{p}" for p in PROJECTIONS]
    if ck.source_id() != meta["snapshot"] or not set(names) <= ck.native:
        raise ValueError(f"Unexpected QKV scope at {layer}")

    def shared(suffix):
        values = torch.stack([ck.tensor(n + suffix).reshape(()) for n in names])
        if not torch.equal(values, values[0].expand_as(values)) or not torch.isfinite(values[0]) or values[0] <= 0:
            raise ValueError(f"Inconsistent QKV {suffix} at {layer}")
        return values[0].to(device)

    inv, scale = shared(".input_scale").reciprocal(), shared(".weight_scale_2")
    weights = [nvfp4_to_bf16(ck.tensor(n + ".weight").to(device),
                             ck.tensor(n + ".weight_scale").to(device), scale) for n in names]
    recorded = read_json(wiki / "measured" / f"wiki_Q30_{layer:02}.json")
    if (recorded["source"] != ck.source_id() or recorded["sizes"] != list(map(len, weights))
            or recorded["inv"] != inv.item() or tensor_digest(torch.cat(weights)) != recorded["w"]):
        raise ValueError(f"Source weights or multiplier changed at {layer}")
    return names, weights, inv, recorded["w"]


def wiki_inputs(wiki, meta, layer, inv):
    path = wiki / "prefix" / f"layer{layer:02}.safetensors"
    record = meta["layers"][str(layer)]
    if sha256(path) != record["file_sha256"]:
        raise ValueError(f"Changed cache {path}")
    x = load_file(path)["x"]
    if x.dtype != torch.bfloat16 or x.shape != (6092, 2048) or tensor_digest(x) != record["x_sha256"]:
        raise ValueError(f"Unexpected QKV input at {layer}")
    x = x.to(inv.device)
    s = qdq_native_nvfp4(x, inv)
    pairs = list(zip(x.split(meta["lengths"]), s.split(meta["lengths"])))
    return pairs[:24], pairs[24:], dict(wiki=meta["wiki_hash"], layer=record, lengths=meta["lengths"], split=24)


def s1k_inputs(ck, prior, inv, qualification):
    train, val, data = inputs(Path(prior["data"]["root"]))
    if any(data[key] != prior["data"][key] for key in ("ids", "tokens", "sha256", "seed")):
        raise ValueError("Changed S1K data")
    if qualification:
        # Never evaluate the C2 holdout during implementation or selection.
        ordered = sorted(train, key=lambda s: -len(s.input_ids))
        val, train = ordered[:2], ordered[2:]
        data = dict(qualification=True, train=[s.source_index for s in train],
                    validation_from_train=[s.source_index for s in val], sha256=data["sha256"]["train"])
    emb = ck.tensor("model.embed_tokens.weight").to(inv.device)
    gain = ck.tensor("model.layers.0.input_layernorm.weight").to(inv.device)

    def collect(samples):
        pairs = []
        for sample in samples:
            x = F.embedding(sample.input_ids.to(inv.device), emb)
            x = _rms_norm(x, gain, ck.config["rms_norm_eps"])
            pairs.append((x, qdq_native_nvfp4(x, inv)))
        return pairs

    return collect(train), collect(val), data


def _bits(signs):
    return format(sum((s < 0) << i for i, s in enumerate(signs)), "x")


class Group:
    """One immutable input group. Share identical scans and fitted masks locally."""

    def __init__(self, folder, layer, target, names, weights, train, validation):
        self.folder, self.layer, self.target = folder, layer, target
        self.names, self.weights, self.train, self.validation = names, weights, train, validation
        self.g, self.device = WIDTH[target], weights[0].device
        xs, sources = zip(*train)
        self.scoring = [(torch.cat(xs), torch.cat(sources))]
        for x, s in self.scoring + validation:
            if not torch.isfinite(x).all() or not torch.isfinite(s).all():
                raise ValueError(f"Nonfinite input {names}")
        self.models = {}
        self.rounds = {}
        self.scores = {}

    def evaluate(self, masks, basis, eta):
        key = (basis, eta, tuple(masks))
        if key not in self.rounds:
            start = time.monotonic()
            signs = torch.tensor(masks, dtype=torch.int8, device=self.device)
            try:
                result = score_rotations(self.scoring, self.target, basis, signs, eta)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                raise RuntimeError(f"{self.names} {basis} eta={eta} masks={list(map(_bits, masks))}") from exc
            duration = time.monotonic() - start
            self.rounds[key] = ([r["score"] for r in result], duration)
            for mask, values in zip(masks, result):
                name = f"{basis}_{eta}_{_bits(mask)}"
                if name in self.scores and not math.isclose(values["score"], self.scores[name]["score"],
                                                            rel_tol=1e-10, abs_tol=1e-9):
                    raise ArithmeticError(f"Non-repeatable score for {name}")
                self.scores[name] = values
        return self.rounds[key]

    def search(self, strategy, eta, budget, seed, cuts):
        elapsed = {}

        def run(masks):
            if strategy == "random" and len(masks) > 1:
                # Time the actual prefixes instead of attributing the whole sweep to each.
                values = []
                for end in sorted(cuts):
                    part, seconds = self.evaluate(masks[len(values):end], "walsh", eta)
                    elapsed[end] = elapsed[len(values)] + seconds
                    values.extend(part)
                return values
            scores, seconds = self.evaluate(masks, "walsh", eta)
            if not elapsed:
                elapsed[0] = seconds
            else:
                count = max(elapsed)
                elapsed[count + len(masks)] = elapsed[count] + seconds
            return scores

        trace = select_rotation(run, self.g, strategy, budget, seed)
        trace["seconds"] = elapsed
        write_json(trace, self.folder / f"trace_{strategy}_{eta}_{seed}.json")
        return trace, elapsed

    def measure(self, method, seed, point, seconds):
        strategy, eta = method.split("@")
        eta = float(eta)
        basis = "fixed" if strategy == "fixed" else "walsh"
        signs = point["signs"]
        key = f"{basis}_{eta}_{_bits(signs)}"
        path = self.folder / (key + ".safetensors")
        if key not in self.models:
            mask = torch.tensor(signs, device=self.device, dtype=torch.int8)
            result = fit_selected(self.train, self.validation, self.weights, self.target, basis,
                                  mask, eta, path, self.names)
            result.update(artifact=str(path), peak_bytes=torch.cuda.max_memory_allocated(self.device))
            self.models[key] = result
        ref = self.scores[key]
        row = dict(**self.models[key], method=method, layer=self.layer, seed=seed, eta=eta, basis=basis,
                   count=point["count"], stop=point["stop"], accepted_steps=point["accepted_steps"],
                   flips=signs.count(-1), signs=signs, search_seconds=seconds, score=ref["score"],
                   paired_loss=ref["paired"], penalty=ref["penalty"], reconstruction=ref["reconstruction"])
        print(self.target, self.layer, method, seed, "N", row["count"], "BF16 NMSE %",
              row["nmse_percent"]["gptq_bf16"], "peak GiB", round(row["peak_bytes"]/2**30, 2), flush=True)
        return row

    def run(self, methods, seeds):
        rows = []
        for eta in sorted({float(name.split("@")[1]) for name in methods}):
            arms = {name.split("@")[0] for name in methods if float(name.split("@")[1]) == eta}
            cuts = {}
            for basis in ("walsh", "fixed"):
                if basis in arms:
                    self.evaluate([(1,)*self.g], basis, eta)
                    point = dict(signs=[1]*self.g, count=0, accepted_steps=0, stop="fixed")
                    rows.append(self.measure(f"{basis}@{eta}", None, point, 0.))
            for strategy in ("single", "double", "random"):
                factors = sorted(int(arm[-1]) for arm in arms if arm.startswith(strategy))
                if not factors:
                    continue
                budgets = {strategy + str(n): self.g*n for n in factors}
                if strategy == "random":
                    budgets.update(cuts)
                for seed in (seeds if strategy == "random" else [None]):
                    trace, elapsed = self.search(strategy, eta, max(budgets.values()), seed, set(budgets.values()))
                    for arm, budget in budgets.items():
                        point = next(p for p in reversed(trace["checkpoints"]) if p["count"] <= budget)
                        if point["stop"] == "continue":
                            point = dict(point, stop="budget")
                        if strategy != "random" and "random4" in arms and arm.endswith("4"):
                            cuts["matched_" + arm] = point["count"]
                        rows.append(self.measure(f"{arm}@{eta}", seed, point, elapsed[point["count"]]))
        write_json(self.scores, self.folder / "scores.json")
        write_json(rows, self.folder / "rows.json")
        return rows


@torch.inference_mode()
def run_groups(root, c2, wiki, target, stage, layers, methods, qualification):
    torch.cuda.set_device({"hif4": 0, "mxfp4": 1}[target])
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    prior, meta = verify_sources(c2, wiki)
    results = {}
    print(stage, target, os.getpid(), device, methods, flush=True)
    with Checkpoint(prior["path"]) as ck:
        for layer in layers:
            folder = root / stage / target / f"layer{layer:02}"
            folder.mkdir(parents=True, exist_ok=False)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.monotonic()
            names, weights, inv, digest = load_group(ck, layer, wiki, meta, device)
            if stage == "s1k":
                train, val, source = s1k_inputs(ck, prior, inv, qualification)
            else:
                train, val, source = wiki_inputs(wiki, meta, layer, inv)
            group = Group(folder, layer, target, names, weights, train, val)
            torch.cuda.synchronize(device)
            acquisition = time.monotonic() - start
            data = dict(names=names, weights=digest, source=source, input_inverse=inv.item(),
                        snapshot=ck.source_id(), acquisition_seconds=acquisition,
                        train_rows=sum(len(x) for x,s in train), validation_rows=sum(len(x) for x,s in val),
                        device=torch.cuda.get_device_name(), pid=os.getpid(), visible=os.environ["CUDA_VISIBLE_DEVICES"])
            write_json(data, folder / "inputs.json")
            if qualification:
                check_gpu(group)
            for row in group.run(methods, SEEDS[:1] if qualification else SEEDS):
                results.setdefault(row["method"], []).append(row)
            del group, weights, train, val
            write_json(dict(elapsed=time.monotonic()-start, peak=torch.cuda.max_memory_allocated(device),
                            allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device)),
                       folder / "completed.json")
    return results


def check_gpu(group):
    """Independently reconstruct the regularized objective from actual QDQ rows."""
    g = group.g
    signs = torch.ones(4, g, dtype=torch.int8, device=group.device)
    signs[1, 3] = -1
    signs[2, [2, 5]] = -1
    signs[3, 1] = -1
    target = group.target
    # Full candidate and row batches even on the long-sequence qualification path.
    x, s = group.scoring[0]
    check = [(x[:16385], s[:16385])]
    result = score_rotations(check, target, "walsh", signs, .01)
    other = score_rotations(check, target, "walsh", signs, .01, batch_size=3, rows=3001)
    from .joint_rotation import rotation_matrix
    from .unpair import blocks, solve_delta
    errors = []
    for mask, reference, split in zip(signs, result, other):
        a = blocks(activation(check[0][0], target, "walsh", mask).double(), g)
        source = blocks(check[0][1].double(), g)
        r = rotation_matrix(target, "walsh", mask).double()
        gram = a.mT @ a
        delta = solve_delta(gram, a.mT @ (source - a @ r.T), .01)
        lam = .01 * gram.diagonal(dim1=-2, dim2=-1).mean(1)
        value = ((a @ (r.T + delta) - source).square().sum() + (lam * delta.square().sum((1,2))).sum()).item()
        for v in (reference["score"], split["score"]):
            if not math.isclose(v, value, abs_tol=1e-9, rel_tol=1e-10):
                raise ArithmeticError(f"Inconsistent GPU rotation or score {v} vs {value}")
            errors.append(abs(v-value))
    if min(range(4), key=lambda i: result[i]["score"]) != min(range(4), key=lambda i: other[i]["score"]):
        raise ArithmeticError("Candidate batching changed selection")
    write_json(dict(errors=errors, rows=len(check[0][0])), group.folder / "score_check.json")
