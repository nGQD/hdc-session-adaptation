"""Measure session adaptation time after a separately timed start-up pass, with cyclic session order, and per-bin decoding latency.

Prefix caches, memory sampling and identity checks are imported from measure_resources, whose file hash is part of the records in results/resources.
"""
import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import measure_resources as mr

OUT = Path(__file__).resolve().parent / 'results' / 'session_timing'
METHODS = ['hdc', 'closed_linear', 'readout_tag', 'finetune_full', 'hdc_primal']
PATHS = ['pretrained', 'hdc']
STARTUP = ['startup_first_forward_s', 'startup_gradient_s', 'startup_solver_s']
LARGE = ['checkpoint_sha256', 'prefix_cache_sha256', 'software_versions']
PROTOCOL = ('fresh process; pretrained model; normalized prefixes prepared before timing; start-up pass on random arrays '
            'before the first timed session: two AdamW training steps on a model copy with a 256-bin batch '
            '(startup_gradient_s, of which startup_first_forward_s is the first forward pass), then FHRR encode, float64 '
            'Gram product, Cholesky factorization and solve of order 2048 (startup_solver_s); session order starts at '
            'repetition mod sessions and wraps; isolated session update; empty feature cache; prefix only; method '
            'initialization, forward pass and update timed; no evaluation suffix; data loading and normalization '
            'excluded equally for all methods')
LATENCY_PROTOCOL = ('one 20 ms bin per call at batch size 1 on the scored suffix of the first held-out session; decoder state '
                    'carried from the session start by decoding the prefix and gap without timing; each timed call covers '
                    'running normalization, smoothing, the backbone step, the readout and the copy of the output to host '
                    'memory; the HDC head is fitted in closed form on the prefix of that session; statistics exclude the '
                    'first warm_bins timed calls')


def rotation(repeat, sessions):
    return [(repeat + k) % sessions for k in range(sessions)]


def repetitions(sessions, repeats=None):
    return repeats or 2 * sessions


def checkpoint(task):
    return mr.ROOT / 'mjcs/results/checkpoints' / task / 'outer' / 'full_s101.pt'


def identity(task, method, selection_root, resource_root=None, live=True):
    source = mr.current_identity if live else mr.included_identity
    return dict(source(task, method, selection_root, resource_root), timing_source_sha256=mr.fingerprint(__file__))


def latency_identity(task, path, selection_root):
    import numpy as np
    import torch
    _, config, selection = mr.selected_configuration(task, 'hdc', selection_root)
    return dict(configuration=config if path == 'hdc' else None, timing_source_sha256=mr.fingerprint(__file__),
                benchmark_source_sha256=mr.fingerprint(mr.__file__),
                solver_source_sha256=mr.fingerprint(Path(mr.__file__).with_name('efficient_closed_form.py')),
                selection_file_sha256=mr.fingerprint(selection),
                implementation_sha256={name: mr.fingerprint(mr.ROOT / 'mjcs/code' / name)
                                       for name in ['engine.py', 'run.py', 'model.py', 'data.py']},
                checkpoint_sha256=mr.fingerprint(checkpoint(task)),
                data_manifest_sha256=mr.fingerprint(mr.ROOT / 'mjcs/results/provenance' / f'manifest_{task}.json'),
                software_versions=dict(python=platform.python_version(), numpy=np.__version__,
                                       torch=torch.__version__, cuda_runtime=torch.version.cuda))


def number(value, positive=False):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def check_context(rec, path):
    environment = rec.get('measurement_environment', {})
    affinity = environment.get('cpu_affinity', [])
    if (set(environment) != {'cpu_model', 'cpu_affinity'} or not isinstance(environment['cpu_model'], str)
            or not environment['cpu_model'] or not isinstance(affinity, list) or not affinity
            or any(type(cpu) is not int or cpu < 0 for cpu in affinity) or affinity != sorted(set(affinity))):
        raise ValueError(f'Invalid CPU model or affinity: {path}')
    for key in ['system_load_start', 'system_load_end']:
        load = rec.get(key, [])
        if not isinstance(load, list) or len(load) != 3 or any(not number(x) for x in load):
            raise ValueError(f'Invalid system load: {path}')


def verify_record(path, task, method, threads, device, repeat, expected, resource_root=None):
    path, root = Path(path), mr.OUT if resource_root is None else Path(resource_root)
    rec = json.loads(path.read_text())
    if device not in {'cpu', 'cuda'} or type(repeat) is not int or repeat < 0 or threads < 1:
        raise ValueError(f'Invalid timing run settings: {path}')
    expected = dict(expected, task=task, method=method, threads=threads, device=device, repetition=repeat, seed=101)
    mismatches = [key for key, value in expected.items() if rec.get(key) != value]
    if mismatches:
        raise ValueError(f'Stale or mismatched timing record {path}: {mismatches}')
    if path.name != f'{device}_{task}_{method}_r{repeat}.json':
        raise ValueError(f'Mismatched timing filename: {path}')
    check_context(rec, path)
    manifest = json.loads((root / f'{task}_prefix_manifest.json').read_text())
    if not manifest or len({m['name'] for m in manifest}) != len(manifest):
        raise ValueError('Empty or duplicated prefix manifest')
    order, rows = rotation(repeat, len(manifest)), rec.get('rows', [])
    if rec.get('order') != order or len(rows) != len(order):
        raise ValueError(f'Mismatched session order: {path}')
    fields = ['seconds', 'process_rss_base_bytes', 'process_rss_peak_bytes', 'process_rss_increment_bytes']
    if device == 'cuda':
        fields += ['cuda_baseline_allocated_bytes', 'cuda_peak_allocated_bytes', 'cuda_increment_allocated_bytes']
    for position, (index, row) in enumerate(zip(order, rows)):
        if (row.get('position') != position or row.get('session_index') != index
                or any(row.get(k) != manifest[index][k] for k in ['name', 'prefix_bins', 'labeled_bins'])):
            raise ValueError(f'Mismatched session or position: {path}')
        if any(not number(row.get(key)) for key in fields) or row['seconds'] <= 0:
            raise ValueError(f'Invalid timing measurement: {path}')
        if row['process_rss_increment_bytes'] != row['process_rss_peak_bytes'] - row['process_rss_base_bytes']:
            raise ValueError(f'Inconsistent resident-memory increment: {path}')
        if device == 'cuda' and row['cuda_increment_allocated_bytes'] != row['cuda_peak_allocated_bytes'] - row['cuda_baseline_allocated_bytes']:
            raise ValueError(f'Inconsistent CUDA-memory increment: {path}')
    if any(not number(rec.get(key), True) for key in STARTUP) or rec[STARTUP[0]] > rec[STARTUP[1]]:
        raise ValueError(f'Invalid start-up time: {path}')
    return rec


def verify_existing(path, task, method, selection_root, threads, device, repeat, resource_root=None, match_host=True):
    rec = verify_record(path, task, method, threads, device, repeat,
                        identity(task, method, selection_root, resource_root), resource_root)
    if match_host and rec['measurement_environment'] != mr.host_environment():
        raise ValueError(f'Resume CPU model or inherited affinity changed: {path}')
    return rec


def start_up(model, c, device):
    """Run and time the one-time start-up of a process on random arrays, without any prefix data."""
    import torch
    import engine
    from model import FHRR
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    sync()
    marks = [time.perf_counter()]
    x = torch.randn(1, 256, c.channels, device=device)
    y = torch.randn(1, 256, c.outputs, device=device)
    mask = torch.ones(1, 256, dtype=torch.bool, device=device)
    clone = copy.deepcopy(model).train()
    loss = engine.step_loss(clone, x, y, mask)
    sync()
    marks.append(time.perf_counter())
    opt = torch.optim.AdamW(clone.parameters(), lr=1e-4, weight_decay=1e-4)
    for step in range(2):
        if step:
            opt.zero_grad(set_to_none=True)
            loss = engine.step_loss(clone, x, y, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clone.parameters(), 5)
        opt.step()
    sync()
    marks.append(time.perf_counter())
    X = FHRR(model.features, 1024, 1.0, 101).to(device)(torch.randn(2048, model.features, device=device)).double()
    gram = X @ X.T
    gram.diagonal().add_(1.0)
    torch.cholesky_solve(X[:, :c.outputs].contiguous(), torch.linalg.cholesky(gram))
    sync()
    marks.append(time.perf_counter())
    forward, steps, solver = (b - a for a, b in zip(marks, marks[1:]))
    return dict(startup_first_forward_s=forward, startup_gradient_s=forward + steps, startup_solver_s=solver)


def worker(task, method_name, device, repeat, threads, selection_root, out):
    import numpy as np
    import torch
    import engine
    from efficient_closed_form import EfficientPriorMethod
    from model import Backbone, Config
    environment, load = mr.host_environment(), list(os.getloadavg())
    engine.DEVICE = device
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    expected = identity(task, method_name, selection_root)
    rec = torch.load(checkpoint(task), map_location=device, weights_only=False)
    c = Config(**rec['config'])
    model = Backbone(c).to(device)
    model.load_state_dict(rec['state'])
    del rec
    model.eval()
    sel = mr.selected_configuration(task, method_name, selection_root)[0]
    make = dict(hdc=lambda: EfficientPriorMethod('hdc', **sel['hdc']),
                hdc_primal=lambda: engine.PriorMethod('hdc', **sel['hdc']),
                closed_linear=lambda: EfficientPriorMethod('linear', **sel['linear']),
                readout_tag=lambda: engine.ReadoutMethod('readout', tag=True, **sel['gradient']['readout_tag']),
                finetune_full=lambda: engine.GradientMethod('full', **sel['gradient']['finetune_full']))[method_name]
    cache = np.load(mr.OUT / f'{task}_prefix_cache.npz')
    manifest = json.loads((mr.OUT / f'{task}_prefix_manifest.json').read_text())
    engine.seed_all(101)
    startup = start_up(model, c, device)
    order, rows = rotation(repeat, len(manifest)), []
    for position, i in enumerate(order):
        meta = manifest[i]
        s = SimpleNamespace(name=meta['name'], x=cache[f'x{i}'], yz=cache[f'y{i}'],
                            fit=cache[f'mask{i}'], fit_end=meta['prefix_bins'])
        gc.collect()
        if device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        else:
            try:
                import ctypes
                ctypes.CDLL('libc.so.6').malloc_trim(0)
            except OSError:
                pass
        engine.seed_all(101)
        with mr.ResidentMonitor() as monitor:
            t0 = time.perf_counter()
            method = make()
            method.start(model, [], c, 101)
            method.adapt(s)
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
        row = dict(**meta, session_index=i, position=position, seconds=seconds,
                   process_rss_base_bytes=monitor.base, process_rss_peak_bytes=monitor.peak,
                   process_rss_increment_bytes=monitor.peak - monitor.base)
        if device == 'cuda':
            peak = int(torch.cuda.max_memory_allocated())
            row.update(cuda_baseline_allocated_bytes=base, cuda_peak_allocated_bytes=peak,
                       cuda_increment_allocated_bytes=peak - base,
                       cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))
        rows.append(row)
        del method, s
    if identity(task, method_name, selection_root) != expected:
        raise RuntimeError('Timing source or inputs changed while the worker was running')
    if mr.host_environment() != environment:
        raise RuntimeError('CPU model or affinity changed while the worker was running')
    result = dict(task=task, method=method_name, device=device, repetition=repeat, **expected, seed=101,
                  threads=threads, order=order, **startup, rows=rows, platform=platform.platform(),
                  measurement_environment=environment, system_load_start=load, system_load_end=list(os.getloadavg()),
                  gpu=torch.cuda.get_device_name() if device == 'cuda' else None, protocol=PROTOCOL)
    path = Path(out) / 'raw' / f'{device}_{task}_{method_name}_r{repeat}.json'
    mr.write(path, result)
    print(json.dumps(dict(file=str(path), **startup, seconds=[r['seconds'] for r in rows])), flush=True)


def summarize(grouped, raw_hashes, identities, repeats, threads):
    import numpy as np
    environments = {json.dumps(r['measurement_environment'], sort_keys=True) for records in grouped.values() for r in records}
    if len(environments) != 1:
        raise ValueError('CPU model or inherited affinity differs across timing runs')
    summary = []
    for (device, task, method), records in grouped.items():
        records = sorted(records, key=lambda r: r['repetition'])
        count = len(records[0]['rows'])
        expected = repetitions(count, repeats)
        if [r['repetition'] for r in records] != list(range(expected)):
            raise ValueError((device, task, method, 'incomplete repetitions'))
        peak, step = (('cuda_peak_allocated_bytes', 'cuda_increment_allocated_bytes') if device == 'cuda'
                      else ('process_rss_peak_bytes', 'process_rss_increment_bytes'))
        sessions = []
        for i in range(count):
            rows = [row for r in records for row in r['rows'] if row['session_index'] == i]
            first = [row['seconds'] for row in rows if row['position'] == 0]
            later = [row['seconds'] for row in rows if row['position'] >= 1]
            sessions.append(dict(session=rows[0]['name'], first_runs=len(first), recurring_runs=len(later),
                                 first_s=float(np.mean(first)) if first else None,
                                 recurring_s=float(np.median(later)) if later else None,
                                 max_peak_bytes=max(row[peak] for row in rows),
                                 max_increment_bytes=max(row[step] for row in rows)))
        mean = lambda values: float(np.mean(values)) if values else None
        names = [f'{device}_{task}_{method}_r{r["repetition"]}.json' for r in records]
        summary.append(dict(device=device, task=task, method=method, repetitions=expected,
                            complete_rotation=expected % count == 0, sessions=sessions, threads=threads,
                            **identities[(device, task, method)],
                            measurement_environment=records[0]['measurement_environment'],
                            system_load_by_repetition=[dict(repetition=r['repetition'], start=r['system_load_start'],
                                                            end=r['system_load_end']) for r in records],
                            raw_records_sha256={name: raw_hashes[name] for name in names},
                            first_s=mean([s['first_s'] for s in sessions if s['first_s'] is not None]),
                            recurring_s=mean([s['recurring_s'] for s in sessions if s['recurring_s'] is not None]),
                            **{key: float(np.median([r[key] for r in records])) for key in STARTUP},
                            max_peak_bytes=max(s['max_peak_bytes'] for s in sessions),
                            max_increment_bytes=max(s['max_increment_bytes'] for s in sessions)))
    return summary


def collect(repeats=None, selection_root=None, threads=4, root=None, resource_root=None):
    """Check every raw record against the current inputs before deriving the summary."""
    root = OUT if root is None else Path(root)
    selection_root = mr.CONFIRMED_SELECTION if selection_root is None else Path(selection_root)
    grouped, hashes = {}, {}
    for p in sorted((root / 'raw').glob('*.json')):
        d = json.loads(p.read_text())
        d = verify_existing(p, d.get('task'), d.get('method'), selection_root, threads, d.get('device'),
                            d.get('repetition'), resource_root, match_host=False)
        grouped.setdefault((d['device'], d['task'], d['method']), []).append(d)
        hashes[p.name] = mr.fingerprint(p)
    if not grouped:
        raise ValueError('No timing records to aggregate')
    identities = {key: identity(key[1], key[2], selection_root, resource_root) for key in grouped}
    return summarize(grouped, hashes, identities, repeats, threads)


def aggregate(repeats=None, selection_root=None, threads=4, root=None, resource_root=None):
    root = OUT if root is None else Path(root)
    selection_root = mr.CONFIRMED_SELECTION if selection_root is None else Path(selection_root)
    summary = collect(repeats, selection_root, threads, root, resource_root)
    mr.write(root / 'summary.json', summary)
    keys = sorted(identity(summary[0]['task'], summary[0]['method'], selection_root, resource_root))
    mr.write(root / 'validation_manifest.json',
             dict(schema_version=1, all_live_input_checks_passed=True, repeats=repeats, threads=threads,
                  summary_sha256=mr.fingerprint(root / 'summary.json'),
                  raw_records_sha256={k: v for g in summary for k, v in g['raw_records_sha256'].items()},
                  groups=[dict(device=g['device'], task=g['task'], method=g['method'],
                               identity={k: g[k] for k in keys}) for g in summary]))
    print(json.dumps([{k: g[k] for k in ['device', 'task', 'method', 'repetitions', 'first_s', 'recurring_s',
                                         *STARTUP, 'max_peak_bytes', 'max_increment_bytes']} for g in summary], indent=2))
    return summary


def validate_recorded(repeats=None, selection_root=None, threads=4, root=None, resource_root=None):
    """Validate relocated records against the manifest of a live aggregation, without checkpoints or prefix caches."""
    root = OUT if root is None else Path(root)
    selection_root = mr.CONFIRMED_SELECTION if selection_root is None else Path(selection_root)
    validation = json.loads((root / 'validation_manifest.json').read_text())
    if (validation.get('schema_version') != 1 or validation.get('all_live_input_checks_passed') is not True
            or validation.get('repeats') != repeats or validation.get('threads') != threads
            or validation.get('summary_sha256') != mr.fingerprint(root / 'summary.json')):
        raise ValueError('Missing or incompatible live validation evidence')
    paths = sorted((root / 'raw').glob('*.json'))
    hashes = {p.name: mr.fingerprint(p) for p in paths}
    if not paths or hashes != validation.get('raw_records_sha256'):
        raise ValueError('Raw timing records differ from live-validated evidence')
    identities = {}
    for group in validation.get('groups', []):
        key = group['device'], group['task'], group['method']
        included = identity(key[1], key[2], selection_root, resource_root, live=False)
        if (key in identities or set(group['identity']) != set(included) | set(LARGE)
                or any(group['identity'][k] != v for k, v in included.items())):
            raise ValueError(f'Included timing inputs differ from live-validated evidence: {key}')
        identities[key] = group['identity']
    grouped = {}
    for path in paths:
        rec = json.loads(path.read_text())
        key = rec.get('device'), rec.get('task'), rec.get('method')
        if key not in identities:
            raise ValueError('Raw timing group absent from the validation manifest')
        grouped.setdefault(key, []).append(verify_record(path, key[1], key[2], threads, key[0], rec.get('repetition'),
                                                         identities[key], resource_root))
    if set(grouped) != set(identities):
        raise ValueError('Validation manifest has groups without raw records')
    summary = summarize(grouped, hashes, identities, repeats, threads)
    if summary != json.loads((root / 'summary.json').read_text()):
        raise ValueError('Timing summary differs from the manifested raw measurements')
    return summary


def bin_decoder(model, prior, ystats, device, enc=None, source='state', W=None):
    """Return a causal one-bin predictor with the running normalization, smoothing and state of the submission decoder."""
    import numpy as np
    import torch
    c = model.config
    mean0, std0 = (np.asarray(prior[k], np.float64) for k in ['mean', 'std'])
    ymean, ystd = (np.asarray(ystats[k], np.float32) for k in ['mean', 'std'])
    one = torch.ones(1, 1, device=device)
    n, total, squares, smooth, hidden = 0, 0.0, 0.0, None, None

    @torch.no_grad()
    def predict(x):
        nonlocal n, total, squares, smooth, hidden
        x = np.asarray(x, np.float64)
        n, total, squares = n + 1, total + x, squares + x * x
        mean, std = mean0, std0
        if c.online_norm:
            om = total / n
            ov = np.maximum(squares / n - om * om, 0)
            blend = min(0.7, n / 2000) if n >= 30 else 0.0
            mean = (1 - blend) * mean + blend * om
            std = (1 - blend) * std + blend * np.maximum(np.sqrt(ov), 0.01)
        z = (x - mean) / std
        if c.smoothing:
            smooth = z if n == 1 else c.smoothing * smooth + (1 - c.smoothing) * z
            z = smooth
        f, hidden = model.encode(torch.as_tensor(z.astype(np.float32), device=device)[None, None], hidden)
        f = f[0]
        if W is None:
            out = model.readout(f)
        else:
            g = model.readout[:-1](f)
            e = enc(g if source == 'penultimate' else f) * enc.dimension ** 0.5
            out = (torch.cat([g, one, e], 1).double() @ W).float()
        return out[0].cpu().numpy() * ystd + ymean
    return predict


def latency(tasks, device, bins, warm, threads, selection_root, out):
    import numpy as np
    import torch
    import data
    import engine
    import run
    from efficient_closed_form import EfficientPriorMethod
    from model import Backbone, Config
    engine.DEVICE = device
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    for task in tasks:
        environment = mr.host_environment()
        expected = {path: latency_identity(task, path, selection_root) for path in PATHS}
        rec = torch.load(checkpoint(task), map_location=device, weights_only=False)
        c = Config(**rec['config'])
        model = Backbone(c).to(device)
        model.load_state_dict(rec['state'])
        del rec
        model.eval()
        _, held_out, ys = run.prepare(task, c)
        s = held_out[0]
        raw = data.held_out_split(data.by_session(data.load(task, 'held-out-calib'))[0][1])['x']
        first = s.fit_end + data.GAP
        count = min(bins, len(raw) - first)
        if count <= warm:
            raise ValueError(f'Too few suffix bins for latency: {task}')
        engine.seed_all(101)
        method = EfficientPriorMethod('hdc', **expected['hdc']['configuration'])
        method.start(model, [], c, 101)
        method.adapt(s)
        W = method.base(len(method.heads[s.name])) + method.heads[s.name]
        offline = dict(pretrained=engine.run_backbone(model, s.x, head=True).cpu().numpy(), hdc=method.predict(s))
        records = []
        for path in PATHS:
            predict = bin_decoder(model, s.prior, ys, device, *((method.enc, method.source, W) if path == 'hdc' else ()))
            for x in raw[:first]:
                predict(x)
            load, ms, outputs = list(os.getloadavg()), [], []
            for x in raw[first:first + count]:
                t0 = time.perf_counter()
                y = predict(x)
                ms.append(round((time.perf_counter() - t0) * 1e3, 6))
                outputs.append(y)
            reference = offline[path][first:first + count] * ys['std'] + ys['mean']
            error = float(np.abs((np.stack(outputs) - reference) / ys['std']).max())
            if not error < 1e-3:
                raise RuntimeError(f'Per-bin outputs differ from the offline predictions: {task} {path} {error}')
            records.append(dict(task=task, method=path, device=device, seed=101, threads=threads, **expected[path],
                                session=s.name, primed_bins=first, suffix_bins=len(raw) - first, bins_requested=bins,
                                bins=count, warm_bins=warm,
                                timed_bins=count - warm, median_ms=float(np.median(ms[warm:])),
                                p95_ms=float(np.percentile(ms[warm:], 95)), max_abs_offline_difference=error, bin_ms=ms,
                                platform=platform.platform(), measurement_environment=environment,
                                system_load_start=load, system_load_end=list(os.getloadavg()),
                                gpu=torch.cuda.get_device_name() if device == 'cuda' else None, protocol=LATENCY_PROTOCOL))
        if any(latency_identity(task, path, selection_root) != expected[path] for path in PATHS):
            raise RuntimeError('Timing source or inputs changed while latency was measured')
        if mr.host_environment() != environment:
            raise RuntimeError('CPU model or affinity changed while latency was measured')
        for record in records:
            path = Path(out) / 'latency' / f'{device}_{task}_{record["method"]}.json'
            mr.write(path, record)
            print(json.dumps(dict(file=str(path), **{k: record[k] for k in ['bins', 'timed_bins', 'median_ms', 'p95_ms',
                                                                           'max_abs_offline_difference']})), flush=True)
        del model, method, W, offline
        gc.collect()


def verify_latency(path, selection_root=None):
    import numpy as np
    path = Path(path)
    selection_root = mr.CONFIRMED_SELECTION if selection_root is None else Path(selection_root)
    rec = json.loads(path.read_text())
    if rec.get('task') is None or rec.get('method') not in PATHS or rec.get('device') not in {'cpu', 'cuda'}:
        raise ValueError(f'Invalid latency record: {path}')
    expected = dict(latency_identity(rec['task'], rec['method'], selection_root), seed=101)
    mismatches = [key for key, value in expected.items() if rec.get(key) != value]
    if mismatches:
        raise ValueError(f'Stale or mismatched latency record {path}: {mismatches}')
    if path.name != f'{rec["device"]}_{rec["task"]}_{rec["method"]}.json':
        raise ValueError(f'Mismatched latency filename: {path}')
    check_context(rec, path)
    ms, warm = rec.get('bin_ms', []), rec.get('warm_bins')
    if (type(warm) is not int or warm < 0 or not isinstance(ms, list) or len(ms) <= warm or rec.get('bins') != len(ms)
            or rec.get('timed_bins') != len(ms) - warm or any(not number(v, True) for v in ms)):
        raise ValueError(f'Invalid latency measurement: {path}')
    if rec.get('median_ms') != float(np.median(ms[warm:])) or rec.get('p95_ms') != float(np.percentile(ms[warm:], 95)):
        raise ValueError(f'Latency statistics differ from the per-bin times: {path}')
    return rec


def collect_latency(selection_root=None, root=None):
    root = OUT if root is None else Path(root)
    keys = ['device', 'task', 'method', 'session', 'threads', 'bins', 'warm_bins', 'timed_bins', 'median_ms', 'p95_ms',
            'max_abs_offline_difference', 'measurement_environment', 'system_load_start', 'system_load_end']
    rows = []
    for p in sorted((root / 'latency').glob('*.json')):
        rec = verify_latency(p, selection_root)
        rows.append(dict({k: rec[k] for k in keys}, record_sha256=mr.fingerprint(p)))
    if not rows:
        raise ValueError('No latency records to aggregate')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['worker', 'run', 'aggregate', 'latency'])
    ap.add_argument('--tasks', nargs='+', default=['h1', 'm1', 'm2'])
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--repeats', type=int, help='repetitions per task and method; default twice the session count')
    ap.add_argument('--repeat', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--bins', type=int, default=2000)
    ap.add_argument('--warm', type=int, default=200)
    ap.add_argument('--selection-root', default=str(mr.CONFIRMED_SELECTION))
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    if args.stage == 'worker':
        worker(args.tasks[0], args.methods[0], args.device, args.repeat, args.threads, args.selection_root, args.out)
    elif args.stage == 'aggregate':
        aggregate(args.repeats, args.selection_root, args.threads, args.out)
    elif args.stage == 'latency':
        latency(args.tasks, args.device, args.bins, args.warm, args.threads, args.selection_root, args.out)
        summary = collect_latency(args.selection_root, args.out)
        mr.write(Path(args.out) / 'latency_summary.json', summary)
        print(json.dumps([{k: r[k] for k in ['device', 'task', 'method', 'timed_bins', 'median_ms', 'p95_ms']}
                          for r in summary], indent=2))
    else:
        sizes = {task: len(json.loads((mr.OUT / f'{task}_prefix_manifest.json').read_text())) for task in args.tasks}
        for rep in range(max(repetitions(n, args.repeats) for n in sizes.values())):
            order = args.methods[rep % len(args.methods):] + args.methods[:rep % len(args.methods)]
            for task in args.tasks:
                if rep >= repetitions(sizes[task], args.repeats):
                    continue
                for method in order:
                    target = Path(args.out) / 'raw' / f'{args.device}_{task}_{method}_r{rep}.json'
                    if target.exists():
                        verify_existing(target, task, method, args.selection_root, args.threads, args.device, rep)
                        continue
                    subprocess.run([sys.executable, __file__, 'worker', '--tasks', task, '--methods', method,
                                    '--device', args.device, '--repeat', str(rep), '--threads', str(args.threads),
                                    '--selection-root', args.selection_root, '--out', args.out], check=True)
        aggregate(args.repeats, args.selection_root, args.threads, args.out)
