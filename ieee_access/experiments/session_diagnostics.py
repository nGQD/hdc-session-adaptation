"""Session-level diagnostics of the selected methods on the held-out sessions of each task.

Stages fit, reuse and reset write one record per task and seed, and summary reduces them to means and standard deviations over seeds.
"""
import argparse
from datetime import date
import gc
import json
from pathlib import Path
import platform
import re
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'mjcs' / 'code'))
import numpy as np
import scipy
import torch
import data
import engine
import run as original
import baseline_robustness as br
import efficient_closed_form as ecf

OUT = HERE / 'results' / 'session_diagnostics'
SELECT = HERE / 'results' / 'baseline_robustness' / 'selection_for_analysis'
STREAM = HERE / 'results' / 'revised_study' / 'stream'
TASKS = ['h1', 'm1', 'm2']
SEEDS = original.FINAL_SEEDS
CLOSED = ['hdc', 'closed_linear']
STAGES = dict(fit=['frozen', 'hdc', 'closed_linear', 'readout_tag', 'full_tag'],
              reuse=['frozen', 'hdc', 'closed_linear'],
              reset=['frozen', 'hdc', 'closed_linear', 'readout_tag', 'full_tag', 'finetune_full', 'replay'])
BLOCK = 250
POINTS = 200
WINDOWS = [50, 100, 250, 500, 1000]
KEYS = [str(k) for k in WINDOWS] + [f'elapsed_{k}' for k in WINDOWS] + ['suffix']
FIXED = ['held_in', 'held_out', 'configuration', 'date_source', 'sessions', 'pooled_sessions', 'selection_sha256',
         'data_manifest_sha256', 'runner_sha256', 'implementation_sha256', 'software_versions']


def thirds(index):
    return np.array_split(index, 3)


def blocks(index, size=BLOCK):
    return [index[i:i + size] for i in range(0, len(index), size)]


def pick(index, n):
    mask = np.zeros(n, bool)
    mask[index] = True
    return mask


def cover(index, n):
    mask = np.zeros(n, bool)
    if len(index):
        mask[index[0]:index[-1] + 1] = True
    return mask


def leading(index, n, start=None):
    """Masks of the first k scored bins and, given start, of the scored bins among the first k bins from start."""
    masks = {str(k): pick(index[:k], n) for k in WINDOWS if len(index) >= k}
    if start is not None:
        masks.update({f'elapsed_{k}': pick(index[index < start + k], n) for k in WINDOWS if (index < start + k).any()})
    masks['suffix'] = pick(index, n)
    return masks


def stops(n, points=POINTS):
    return np.unique(np.ceil(np.linspace(0, n, min(n, points) + 1)[1:]).astype(int))


def sums(y, p, mask):
    y, p = y[mask].astype(np.float64), p[mask].astype(np.float64)
    return ((y - p) ** 2).sum(0), ((y - y.mean(0)) ** 2).sum(0)


def score(y, p, mask):
    with np.errstate(divide='ignore', invalid='ignore'):
        return engine.r2(y, p, mask) if mask.any() else float('nan')


def by_output(y, p, mask):
    resid, total = sums(y, p, mask)
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1 - resid / total


def pool(rows):
    resid, total = np.sum(rows, 0) if rows else (np.nan, np.nan)
    return float(1 - resid / total)


def curve(y, p, base, mask, points=POINTS):
    """Running sum of squared error minus that of base, over the total sum of squares of the masked bins."""
    t = y[mask].astype(np.float64)
    gap = ((t - p[mask]) ** 2).sum(1) - ((t - base[mask]) ** 2).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        path = np.cumsum(gap) / ((t - t.mean(0)) ** 2).sum()
    return path[stops(len(path), points) - 1]


def shift(x, ref, parts):
    x = x.astype(np.float64)
    mean, sd = x[ref].mean(0), x[ref].std(0)
    live = sd > 0
    return [float((np.abs(x[m].mean(0) - mean)[live] / sd[live]).mean()) for m in parts], int(live.sum())


def day_of(tag):
    m = re.match(r'(\d{4})-?(\d{2})-?(\d{2})', tag)
    try:
        return date(*map(int, m.groups())) if m else None
    except ValueError:
        return None


def dates(task):
    out = {}
    for row in data.manifest(task):
        day = day_of(row['file'].split('ses-')[-1])
        out[row['session']] = day if out.get(row['session'], day) == day else None
    return out


def restarted(x, prior, c, start):
    return engine.normalize(x[start:], prior, c.online_norm, c.smoothing)


def decode(method, s, x):
    """Predict from input x with the parameters fitted for session s."""
    twin = SimpleNamespace(name=s.name + ':restart', x=x)
    tables = [t for t in (getattr(method, k, None) for k in ('heads', 'store')) if t and s.name in t]
    for t in tables:
        t[twin.name] = t[s.name]
    try:
        return method.predict(twin)
    finally:
        for t in tables + [getattr(method, 'cache', {})]:
            t.pop(twin.name, None)


def paths(method, s, raw, c, start):
    return method.predict(s)[start:], decode(method, s, restarted(raw, s.prior, c, start))


def borrowed(method, s, source):
    own = method.heads[s.name]
    method.heads[s.name] = method.heads[source]
    try:
        return method.predict(s)
    finally:
        method.heads[s.name] = own


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v


def selection(task):
    path = SELECT / f'{task}.json'
    sel = json.loads(path.read_text())
    if not sel.get('confirmation', {}).get('complete'):
        raise ValueError(f'Incomplete selection: {task}')
    return sel, br.digest(path)


def configuration(sel, name):
    if name == 'frozen':
        return {}
    return ecf.method_config(sel, name) if name in CLOSED else sel['gradient'][name]


def build(sel, name):
    if name == 'frozen':
        return engine.FrozenMethod()
    if name in CLOSED:
        return ecf.EfficientPriorMethod(**ecf.method_config(sel, name))
    return br.make_method(name, sel['gradient'][name], native=True)


def identity(task, seed):
    code = ROOT / 'mjcs' / 'code'
    files = [code / 'engine.py', code / 'run.py', code / 'model.py', code / 'data.py',
             HERE / 'baseline_robustness.py', HERE / 'efficient_closed_form.py']
    return dict(task=task, seed=seed, rng_seed=seed, variant='full', selection_sha256=selection(task)[1],
                checkpoint_sha256=br.digest(original.OUT / 'checkpoints' / task / 'outer' / f'full_s{seed}.pt'),
                data_manifest_sha256=br.digest(original.OUT / 'provenance' / f'manifest_{task}.json'),
                runner_sha256=br.digest(__file__), implementation_sha256={p.name: br.digest(p) for p in files},
                software_versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                       torch=torch.__version__, cuda_runtime=torch.version.cuda, device=engine.DEVICE,
                                       gpu=torch.cuda.get_device_name(0) if engine.DEVICE == 'cuda' else None))


def load(task, seed):
    c, model, rec, hi, ho, ys, path = br.load_checkpoint(task, seed, False)
    return SimpleNamespace(task=task, seed=seed, sel=selection(task)[0], c=c, model=model, hi=hi, ho=ho, ys=ys, fits={})


def units(ctx, z):
    return z * ctx.ys['std'] + ctx.ys['mean']


def check(ctx, name, pred):
    path = STREAM / ctx.task / 'full' / f'{name}_s{ctx.seed}.json'
    ref = json.loads(path.read_text())
    if (ref['seed'] != ctx.seed or ref['names'] != [s.name for s in ctx.hi + ctx.ho]
            or ('config' in ref and ref['config'] != configuration(ctx.sel, name))):
        raise ValueError(f'Stream record does not describe this run: {path}')
    got = [engine.r2(s.y, pred[s.name], s.score) for s in ctx.ho]
    gap = float(np.max(np.abs(np.array(got) - np.array(ref['R'][-1][ref['held_in']:]))))
    tolerance, limit = (1e-4, 1e-3) if name in ctx.sel['gradient'] else (1e-6, 1e-6)
    if not gap <= limit:
        raise RuntimeError(f'{ctx.task} {name} seed {ctx.seed}: final held-out scores are {gap:.3g} from the stream record')
    return dict(max_abs_deviation=gap, tolerance=tolerance, within_tolerance=gap <= tolerance,
                stream_record_sha256=br.digest(path))


def state(ctx, name):
    if name not in ctx.fits:
        engine.seed_all(ctx.seed)
        method = build(ctx.sel, name)
        method.start(ctx.model, ctx.hi, ctx.c, ctx.seed)
        for s in ctx.ho:
            method.adapt(s)
        pred = {s.name: units(ctx, method.predict(s)) for s in ctx.ho}
        ctx.fits[name] = SimpleNamespace(method=method, pred=pred, check=check(ctx, name, pred))
        gc.collect(); torch.cuda.empty_cache()
    return ctx.fits[name]


def fit(ctx):
    names = STAGES['fit']
    days = dates(ctx.task)
    last = [days.get(s.name) for s in ctx.hi]
    last = max(last) if all(last) else None
    base = state(ctx, 'frozen').pred
    sessions, methods = {}, {name: dict(sessions={}) for name in names}
    for s in ctx.ho:
        n, index, day = len(s.score), np.flatnonzero(s.score), days.get(s.name)
        third = [pick(i, n) for i in thirds(index)]
        block = [pick(i, n) for i in blocks(index)]
        variance = lambda m: s.y[m].astype(np.float64).var(0)
        moved, live = shift(s.x, s.fit, third)
        moved_all, live_all = shift(s.x, np.arange(n) < s.fit_end, [cover(i, n) for i in thirds(index)])
        sessions[s.name] = dict(
            bins=n, prefix_bins=s.fit_end, labeled_prefix_bins=int(s.fit.sum()), suffix_start=s.fit_end + data.GAP,
            first_scored_bin=int(index[0]), scored_bins=len(index), third_bins=[int(m.sum()) for m in third],
            block_bins=[int(m.sum()) for m in block], curve_bins=stops(len(index)),
            date=day.isoformat() if day else None, days_since_held_in=(day - last).days if day and last else None,
            target_variance=dict(prefix=variance(s.fit), suffix=variance(s.score), thirds=[variance(m) for m in third]),
            input_shift=moved, input_shift_channels=live,
            input_shift_all_bins=moved_all, input_shift_all_bins_channels=live_all)
        for name in names:
            p = state(ctx, name).pred[s.name]
            row = dict(r2=dict(prefix=score(s.y, p, s.fit), suffix=score(s.y, p, s.score),
                               thirds=[score(s.y, p, m) for m in third], blocks=[score(s.y, p, m) for m in block]),
                       r2_outputs=dict(prefix=by_output(s.y, p, s.fit), suffix=by_output(s.y, p, s.score),
                                       thirds=[by_output(s.y, p, m) for m in third]))
            if name != 'frozen':
                row['curve'] = curve(s.y, p, base[s.name], s.score)
            methods[name]['sessions'][s.name] = row
    return dict(date_source='recording file tag', sessions=sessions, methods=methods)


def reuse(ctx):
    base = state(ctx, 'frozen').pred
    sessions, methods = {}, {name: dict(sessions={}) for name in CLOSED}
    for source, s in zip(ctx.ho, ctx.ho[1:]):
        sessions[s.name] = dict(source=source.name, scored_bins=int(s.score.sum()))
        for name in CLOSED:
            fitted = state(ctx, name)
            row = dict(frozen=score(s.y, base[s.name], s.score), own=score(s.y, fitted.pred[s.name], s.score),
                       previous=score(s.y, units(ctx, borrowed(fitted.method, s, source.name)), s.score))
            row.update(previous_minus_own=row['previous'] - row['own'], previous_minus_frozen=row['previous'] - row['frozen'])
            methods[name]['sessions'][s.name] = row
    return dict(sessions=sessions, methods=methods)


def raw_inputs(ctx):
    parts = dict((k, data.held_out_split(rs)) for k, rs in data.by_session(data.load(ctx.task, 'held-out-calib')))
    out = {}
    for s in ctx.ho:
        out[s.name] = parts[s.name]['x']
        if not np.array_equal(restarted(out[s.name], s.prior, ctx.c, 0), s.x):
            raise RuntimeError(f'Raw input of {s.name} does not give the session input')
    return out


def reset(ctx):
    names, kinds = STAGES['reset'], ['carried', 'restarted']
    raw = raw_inputs(ctx)
    sessions, methods, tally = {}, {name: dict(sessions={}) for name in names}, {}
    for s in ctx.ho:
        start, index = s.fit_end + data.GAP, np.flatnonzero(s.score)
        y, masks = s.y[start:], {k: m[start:] for k, m in leading(index, len(s.score), start).items()}
        sessions[s.name] = dict(suffix_start=start, suffix_bins=len(y), first_scored_bin=int(index[0]), scored_bins=len(index),
                                window_bins={k: int(m.sum()) for k, m in masks.items()})
        for name in names:
            method = state(ctx, name).method
            if not np.array_equal(decode(method, s, s.x), method.predict(s)):
                raise RuntimeError(f'{name} does not decode {s.name} with its own parameters')
            row = {kind: dict.fromkeys(KEYS, float('nan')) for kind in kinds}
            for kind, z in zip(kinds, paths(method, s, raw[s.name], ctx.c, start)):
                p = units(ctx, z)
                for key, mask in masks.items():
                    row[kind][key] = score(y, p, mask)
                    tally.setdefault((name, kind, key), []).append([v.sum() for v in sums(y, p, mask)])
            row['restarted_minus_carried'] = {k: row['restarted'][k] - row['carried'][k] for k in KEYS}
            methods[name]['sessions'][s.name] = row
    for name in names:
        row = {kind: {k: pool(tally.get((name, kind, k))) for k in KEYS} for kind in kinds}
        row['restarted_minus_carried'] = {k: row['restarted'][k] - row['carried'][k] for k in KEYS}
        methods[name]['pooled'] = row
    counts = {k: len(tally.get((names[0], kinds[0], k), [])) for k in KEYS}
    return dict(sessions=sessions, pooled_sessions=counts, methods=methods)


RUN = dict(fit=fit, reuse=reuse, reset=reset)


def process(task, seed, stages, out):
    ident, ctx = identity(task, seed), None
    for stage in stages:
        path = out / stage / f'{task}_s{seed}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            stale = [k for k, v in ident.items() if saved.get(k) != v]
            if stale:
                raise ValueError(f'Record from a different computation {path}: {stale}')
            continue
        if ctx is None:
            ctx = load(task, seed)
            if engine.DEVICE == 'cuda':
                torch.cuda.reset_peak_memory_stats()
        began, names = time.perf_counter(), STAGES[stage]
        body = RUN[stage](ctx)
        checks = {name: ctx.fits[name].check for name in names}
        data.write_json(path, clean(dict(**ident, stage=stage, held_in=[s.name for s in ctx.hi],
                                         held_out=[s.name for s in ctx.ho],
                                         configuration={name: configuration(ctx.sel, name) for name in names},
                                         stream_check=checks, **body)))
        print(json.dumps(dict(stage=stage, task=task, seed=seed,
                              max_abs_deviation=max(v['max_abs_deviation'] for v in checks.values()),
                              seconds=round(time.perf_counter() - began, 2),
                              gpu_peak_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20) if engine.DEVICE == 'cuda' else None)),
              flush=True)
    del ctx
    gc.collect(); torch.cuda.empty_cache()


def spread(rows):
    if isinstance(rows[0], dict):
        return {k: spread([r[k] for r in rows]) for k in rows[0]}
    a = np.array(rows, dtype=float)
    n = (~np.isnan(a)).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        mean = np.nansum(a, 0) / n
        sd = np.sqrt(np.nansum((a - mean) ** 2, 0) / (n - 1))
    return dict(mean=mean, sd=np.where(n > 1, sd, np.nan))


def summary(out):
    report = dict(outer_seeds=SEEDS, tasks={}, records={})
    for task in TASKS:
        for stage in STAGES:
            files = sorted((out / stage).glob(f'{task}_s*.json'), key=lambda p: int(p.stem.split('_s')[1]))
            if not files:
                continue
            rows = [json.loads(p.read_text()) for p in files]
            fixed = {k: rows[0][k] for k in FIXED if k in rows[0]}
            if any(r.get(k) != v for r in rows for k, v in fixed.items()):
                raise ValueError(f'Seed-independent fields differ between seeds: {task} {stage}')
            checks = {name: dict(max_abs_deviation=max(r['stream_check'][name]['max_abs_deviation'] for r in rows),
                                 within_tolerance=all(r['stream_check'][name]['within_tolerance'] for r in rows))
                      for name in rows[0]['stream_check']}
            report['tasks'].setdefault(task, {})[stage] = dict(seeds=[r['seed'] for r in rows], **fixed, stream_check=checks,
                                                               methods=spread([r['methods'] for r in rows]))
            report['records'].update({f'{stage}/{p.name}': br.digest(p) for p in files})
    report['complete'] = all(report['tasks'].get(t, {}).get(s, {}).get('seeds') == SEEDS for t in TASKS for s in STAGES)
    data.write_json(out / 'summary.json', clean(report))
    print(json.dumps(dict(stage='summary', records=len(report['records']), complete=report['complete'])), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', nargs='+', choices=TASKS, default=TASKS)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--stage', nargs='+', choices=[*STAGES, 'summary'], default=list(STAGES))
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(4)
    stages = [s for s in args.stage if s in STAGES]
    for task in args.task if stages else []:
        for seed in args.seeds:
            process(task, seed, stages, args.out)
    if 'summary' in args.stage:
        summary(args.out)
