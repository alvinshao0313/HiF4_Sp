"""Audit frozen C3 selections. No validation error enters search or the block solve."""
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import linear

from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from .joint_eval import _bits
from .joint_rotation import _base, _finish, activation, online_operand


def training_metrics(group, rows):
    """Replay the selected BF16 projections on the same complete calibration sequences."""
    w = torch.cat(group.weights)
    reference = [linear(s, w) for x, s in group.train]
    energy = sum(y.float().square().sum(dtype=torch.float64) for y in reference)
    result = []
    for row in rows:
        path = Path(row["artifact"])
        if sha256(path) != row["artifact_sha256"]:
            raise ValueError(f"Changed frozen model {path}")
        saved = load_file(path, device=str(group.device))
        q = torch.cat([saved[name+".weight"] for name in group.names])
        if saved["signs"].tolist() != row["signs"]:
            raise ValueError(f"Changed signs {path}")
        sse = energy.new_zeros(())
        for (x, _), y in zip(group.train, reference, strict=True):
            a = activation(x, group.target, row["basis"], saved["signs"])
            sse += (linear(a, q).float() - y.float()).square().sum(dtype=torch.float64)
        if not torch.isfinite(sse) or not energy > 0:
            raise ArithmeticError("Invalid calibration replay")
        result.append(dict(method=row["method"], seed=row["seed"], layer=group.layer,
                           sse=sse.item(), energy=energy.item(), nmse=(100*sse/energy).item()))
    write_json(result, group.folder / "train.json")
    return result


def _residuals(pairs, masks, target, r):
    k, g = masks.shape
    for x, s in pairs:
        for xx, ss in zip(x.split(8192), s.split(8192), strict=True):
            z = xx.reshape(1, -1, g) * masks[:, None, :]
            a = online_operand(z.reshape(-1, x.shape[1]), target)
            a = a.reshape(k, len(xx), -1, g).transpose(1, 2).double()
            source = ss.reshape(len(xx), -1, g).transpose(0, 1).double()
            yield a, source - a @ r.mT


def ranks(group, train, folder, seeds, label):
    """Post-selection replay of the original random prefix, excluding H itself."""
    g, device, target = group.g, group.device, group.target
    masks = []
    for seed in seeds:
        trace = read_json(folder / f"trace_random_0.01_{seed}.json")
        other = read_json(group.folder / f"trace_random_0.01_{seed}.json")
        batch = trace["rounds"][0]["masks"][:g]
        if batch != other["rounds"][0]["masks"] or len(batch) != g:
            raise ValueError("Expected identical random 1g candidates")
        masks.extend(batch)
    scores = read_json(folder / "scores.json")
    x, s = zip(*train)
    batches = group.scoring if train is group.train else [(torch.cat(x), torch.cat(s))]
    r0 = _base(target, "walsh", device)
    w = torch.cat(group.weights).double()
    values = []
    for signs in torch.tensor(masks, device=device, dtype=torch.int8).split(4):
        k = len(signs)
        r = (r0 * signs[:, :, None]).double()[:, None]
        gram = w.new_zeros(k, w.shape[1]//g, g, g)
        cross = torch.zeros_like(gram)
        paired = w.new_zeros(k, w.shape[1]//g)
        for a, e in _residuals(batches, signs, target, r):
            gram.add_(a.mT @ a)
            cross.add_(a.mT @ e)
            paired.add_(e.square().sum((-1,-2)))
        j, _, _, d = _finish(gram, cross, paired, .01)
        act = w.new_zeros(k)
        out = torch.zeros_like(act)
        for a, e in _residuals(group.validation, signs, target, r):
            residual = (a @ d - e).transpose(1, 2).reshape(k, -1, w.shape[1])
            act += residual.square().sum((1,2))
            out += (residual @ w.T).square().sum((1,2))
        values.extend(torch.stack((j.sum(1), act, out), 1).tolist())
    vals = np.asarray(values)
    ref = [scores[f"walsh_0.01_{_bits(m)}"]["score"] for m in masks]
    np.testing.assert_allclose(vals[:, 0], ref, rtol=1e-10, atol=1e-9)
    if not np.isfinite(vals).all() or any(len(np.unique(v)) != len(v) for v in vals.T):
        raise ValueError("Invalid or tied diagnostic scores")
    order = vals.argsort(axis=0).argsort(axis=0)
    corr = np.corrcoef(order.T)
    result = dict(n=len(vals), J_vs_activation=corr[0,1].item(), J_vs_output=corr[0,2].item())
    write_json(dict(**result, masks=list(map(_bits, masks)), columns=["J", "act_sse", "continuous_sse"],
                    values=values), group.folder / f"ranks_{label}.json")
    return result
