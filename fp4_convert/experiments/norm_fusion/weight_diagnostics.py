"""Measure weight-only QDQ reconstruction for direct and norm-folded FP4 conversion."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from ..paper_baselines.checkpoint import Checkpoint
from ..paper_baselines.fusion import FoldedNorm
from ..paper_baselines.operands import converted_weight, nvfp4_to_bf16, operand

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'Native_NVFP4_HiF4_Linear_Puncture/results/paper_baselines'
RUN = BASE / 'brq_vs_online_walsh_six_20261127'
OUTPUT = RUN / 'weight_diagnostics'
TARGETS = {'HiF4': 'hif4', 'MXFP4': 'mxfp4'}
STATES = ('before', 'after')


def decoded(source, name, device):
    return nvfp4_to_bf16(*(source.tensor(f'{name}.{suffix}').to(device)
                           for suffix in ('weight', 'weight_scale', 'weight_scale_2')))


def selected_name(fold):
    return f'{fold.root}.layers.3.self_attn.q_proj'


def save_maps(models, device):
    for model, ref in models.items():
        with Checkpoint(ref['source_snapshot']) as source:
            fold = FoldedNorm(source, 'hif4', device)
            name = selected_name(fold)
            before = decoded(source, name, device).float()
            gain = fold.gains[fold.inputs[name]]
            after = before * gain
            path = OUTPUT / f'{model}-layer3-q_proj.npz'
            np.savez(path, before=before.cpu().numpy(), after=after.cpu().numpy(),
                     gain=gain.cpu().numpy(), projection=name, norm=fold.inputs[name])
            print(f'{model} {name} {tuple(before.shape)} -> {path}', flush=True)


def projection_energy(weight, check, source, name, folded, model):
    """Run exactly the export QDQ, then measure errors in FP64."""
    target = weight.double()
    energy = target.square().sum().item()
    errors = {}
    for label, fmt in TARGETS.items():
        quantized = operand(weight, fmt)
        if check:
            key = f'{name}.weight'
            if folded:
                folder = BASE / 'norm_fusion_six_20261127' / model.lower() / fmt
                index = json.loads((folder / 'model.safetensors.index.json').read_text())['weight_map']
                manifest = json.loads((folder / 'conversion.json').read_text())
                if manifest['source_id'] != source.source_id() or manifest['method'] != 'norm_fused':
                    raise ValueError(f'Incompatible folded checkpoint: {folder}')
                with safe_open(folder / index[key], framework='pt') as handle:
                    expected = handle.get_tensor(key)
            else:
                expected = converted_weight(source, name, fmt, 'direct', None, 'cuda')
            if not torch.equal(expected, quantized.cpu()):
                raise ValueError(f'Formal export mismatch for {model} {fmt} {name} folded={folded}')
        errors[label] = (quantized.double() - target).square().sum().item()
    return energy, errors


def collect(model, ref, device):
    import math
    import time
    started = time.monotonic()
    totals = {}
    detail = OUTPUT / f'{model}-projection-errors.csv'
    temporary = detail.with_suffix('.tmp')
    header = ['projection', 'gain_parameter', 'n_weights', 'signal_before', 'signal_after',
              'sse_HiF4_before', 'sse_HiF4_after', 'sse_MXFP4_before', 'sse_MXFP4_after']
    with Checkpoint(ref['source_snapshot']) as source, temporary.open('w', newline='') as handle:
        scope = source.verify_headers()
        if scope['nvfp4_projections'] != ref['nvfp4_projections'] or source.root.name != ref['revision']:
            raise ValueError(f'Source inventory differs for {model}')
        fold = FoldedNorm(source, 'hif4', device)
        selected = selected_name(fold)
        unchanged = fold.root + '.layers.3.self_attn.o_proj'
        checks = {selected, unchanged}
        if not checks <= source.native or selected not in fold.inputs or unchanged in fold.inputs:
            raise ValueError(f'Unexpected attention projection selection for {model}')
        writer = csv.writer(handle)
        writer.writerow(header)
        names = sorted(source.native, key=lambda n: (source.weights[n + '.weight'], n))
        for index, name in enumerate(names, 1):
            gain_key = fold.inputs.get(name)
            raw = decoded(source, name, device)
            before = projection_energy(raw, name in checks, source, name, False, model)
            if gain_key or name in checks:
                reference = raw.float() * fold.gains[gain_key] if gain_key else raw
                after = projection_energy(reference, name in checks, source, name, True, model)
            else:
                after = before
            measurements = dict(zip(STATES, (before, after)))
            n = raw.numel()
            scopes = ['all_native']
            if gain_key:
                scopes.append('gain_consumers')
            if name == selected:
                scopes.append('selected_q_proj')
            writer.writerow([name, gain_key or '', n, before[0], after[0],
                             *(measurements[s][1][fmt] for fmt in TARGETS for s in STATES)])
            for group in scopes:
                for state, (signal, errors) in measurements.items():
                    for fmt, sse in errors.items():
                        slot = totals.setdefault((group, fmt, state), [0, 0, 0., 0.])
                        slot[0] += 1
                        slot[1] += n
                        slot[2] += sse
                        slot[3] += signal
            if index % 500 == 0:
                print(f'{model} {index}/{len(names)} projections, {time.monotonic()-started:.1f} s', flush=True)
        rows = []
        for (group, fmt, state), (count, n, sse, signal) in totals.items():
            if group == 'all_native' and (count, n) != (scope['nvfp4_projections'], scope['nvfp4_weight_values']):
                raise ValueError(f'Incomplete coverage for {model} {fmt} {state}')
            if not math.isfinite(sse) or not math.isfinite(signal) or not signal > 0 or sse < 0:
                raise ValueError(f'Invalid energies for {model} {fmt} {state}')
            rows.append(dict(model=model, scope=group, format=fmt, state=state, n_projections=count,
                             n_weights=n, squared_error=sse, signal_energy=signal, mse=sse/n, nmse=sse/signal))
        metadata = dict(model=ref['model'], source=str(source.root), source_id=source.source_id(), **scope,
                        selected_projection=selected, selected_gain=fold.inputs[selected],
                        selected_shape=list(source.tensor(selected + '.weight').shape),
                        gain_offset=fold.offset, checked_direct_and_saved_folded_projections=sorted(checks),
                        seconds=time.monotonic()-started)
        metadata['selected_shape'][-1] *= 2
    temporary.replace(detail)
    print(f"{model} complete in {metadata['seconds']:.1f} s", flush=True)
    return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps-only', action='store_true', help='Only export the two surface-plot matrices.')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((RUN / 'references.json').read_text())['models']
    save_maps(refs, 'cuda')
    if args.maps_only:
        return
    rows = []
    model_meta = {}
    for model in ('Q4Q', 'Q30'):
        measurements, model_meta[model] = collect(model, refs[model], 'cuda')
        rows.extend(measurements)
    with (OUTPUT / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record = {
        'command': 'python -m fp4_convert.experiments.norm_fusion.weight_diagnostics',
        'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'models': model_meta,
        'method': ('Decode native NVFP4 to the released BF16 operand. Before uses that operand as the '
                   'reference. After multiplies its FP32 values by the published effective gain in FP32 '
                   'only for residual RMSNorm consumers. Both paths use the standard target export operand '
                   'and BF16 dequantized storage. Numerator and energy use FP64 accumulation.'),
        'coverage': 'All native NVFP4 text projections including unchanged output/down projections, once per logical matrix. Unquantized modules are excluded.',
        'sampling': '3D data uses index 3, the first full-attention index shared by both models, self_attn.q_proj; rows=output, columns=input.',
        'metrics': 'MSE = sum((Q(W)-W)^2) / n; NMSE = sum((Q(W)-W)^2) / sum(W^2). Sum over weights and projections before division.',
        'summary': rows,
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
