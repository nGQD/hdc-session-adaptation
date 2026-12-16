#!/usr/bin/env python3
"""Repeat the inner hyperparameter search with the pseudo sessions cut to the held-out calibration length.

The matched selection and its outer evaluation are written beside the primary study, which is only read.
"""
import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
# Lets the allocator return the free parts of large blocks, so the reserved memory follows the live tensors.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'mjcs' / 'code'))
import numpy as np
import scipy
import torch
import data
import engine
import run as study
import falcon_baselines as reference
import assemble_revision as overlay
import baseline_robustness as br
import efficient_closed_form as ecf
import feature_controls as fc

OUT = HERE / 'results' / 'matched_selection'
PRIMARY = overlay.OUT
TASKS = ('h1', 'm1', 'm2')
WINDOWS = (0, 1, 2)
FLOOR, STEP = 100, 256
GRADIENT = br.METHODS
READOUT = ('finetune_readout', 'readout_tag', 'last_tag')
SOLVER = dict(closed_linear=dict(kind='linear'), closed_zero=dict(kind='linear', center=False), hdc=dict(kind='hdc'),
              hdc_zero=dict(kind='hdc', center=False), hdc_shared=dict(kind='hdc', shared=True), hdc_bound=dict(kind='bound'))
CONTROLS = tuple(fc.KINDS)
WF = tuple('wf_' + mode for mode in reference.WF_MODES)
MAIN = ('frozen', *GRADIENT, *SOLVER)
FALCON = (*WF, 'rnn_zeroshot', 'rnn_oracle', 'rnn_finetune')
# A follower grid is evaluated at the stage-1 winner of its parent, from which it takes the listed keys.
FOLLOWS = dict(hdc_zero=('hdc', ('source', 'dimension', 'scale')), hdc_shared=('hdc', ('source', 'dimension', 'scale')),
               ewc=('finetune_full', ('epochs',)), relu_matched=('hdc', ('dimension',)))
KEYS = ('source', 'dimension', 'scale', 'lr', 'epochs', 'ewc', 'lam')
METRICS = ('acc', 'plasticity', 'acc_held_out', 'bwt')
STORE = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(br.canonical(value).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def duplicate(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'{dst.name}.{os.getpid()}.tmp')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def matched_length(task):
    """Median bin count of the held-out sessions; an even count takes the mean of the two middle values, rounded half up."""
    bins = sorted(sum(len(r['x']) for r in rs) for _, rs in data.by_session(data.load(task, 'held-out-calib')))
    return int(math.floor((bins[(len(bins) - 1) // 2] + bins[len(bins) // 2]) / 2 + 0.5)), bins


def pseudo_parts(task):
    """Pretraining portions of the last two held-in sessions, the pseudo sessions of the inner stream."""
    return [(k, data.pretrain_portion(rs)[0]) for k, rs in data.by_session(data.load(task, 'held-in-calib'))[-2:]]


def nominal(bins, length):
    return [0, (bins - length) // 2, bins - length]


def cut(part, start, length):
    """Contiguous slice, split like an outer held-out session."""
    return data.held_out_split([{k: part[k][start:start + length] for k in ('x', 'y', 'mask')}])


def place(part, start, length):
    """Move the slice forward in steps until its prefix and its suffix both hold enough evaluation bins."""
    for shift in range(0, len(part['mask']) - start - length + 1, STEP):
        s = cut(part, start + shift, length)
        if s['adapt'].sum() >= FLOOR and s['score'].sum() >= FLOOR:
            return s, shift
    raise ValueError('no slice with enough evaluation bins in its prefix and suffix')


def layout(task):
    length, bins = matched_length(task)
    rows = []
    for name, part in pseudo_parts(task):
        for w, start in enumerate(nominal(len(part['x']), length)):
            s, shift = place(part, start, length)
            rows.append(dict(session=name, window=w, bins=len(part['x']), start=start + shift, shift=shift,
                             prefix=s['fit_end'], suffix_start=s['fit_end'] + data.GAP,
                             prefix_labels=int(s['adapt'].sum()), suffix_labels=int(s['score'].sum())))
    return dict(length=length, held_out_bins=bins, slices=rows)


def grids():
    """Stage-1 grids of run.select, of the feature controls and of the Wiener filter references."""
    pair = [dict(lr=l, epochs=e) for l in study.LRS for e in study.EPOCHS]
    out = dict(hdc=study.HDC_GRID, closed_linear=study.LINEAR_GRID, closed_zero=study.ZERO_GRID,
               hdc_zero=[dict(lam=l) for l in [0.1, 1.0, 10.0, 100.0, 1000.0]],
               hdc_shared=[dict(lam=l) for l in study.CODE_LAMS])
    out.update({m: pair for m in study.GRADIENT})
    out['ewc'] = [dict(lr=l, ewc=w) for l in study.LRS for w in study.EWC_WEIGHTS]
    out.update({k: [dict(lam=l) for l in fc.LAMBDAS] for k in CONTROLS})
    out.update({m: [dict(lam=l) for l in reference.LAMBDAS] for m in WF})
    return out


def effective(method, row, parent=None):
    """Complete configuration of one grid row."""
    cfg = dict(row)
    if method in FOLLOWS:
        cfg.update({k: parent[k] for k in FOLLOWS[method][1]})
    return {k: cfg[k] for k in KEYS if k in cfg}


def primary(task):
    """Primary selection of a task in the layout of its selection files."""
    sel = json.loads((br.OUT / 'selection_for_analysis' / f'{task}.json').read_text())
    assert sel['confirmation']['complete']
    out = {k: sel[k] for k in ('hdc', 'linear', 'closed_zero', 'hdc_zero', 'hdc_shared', 'gradient')}
    out['controls'] = {k: dict(lam=json.loads((fc.OUT / 'selection' / f'{task}_{k}.json').read_text())['selected_lambda'])
                       for k in CONTROLS}
    out['wf'] = json.loads((study.OUT / 'selection' / f'wf_{task}.json').read_text())['selected']
    return out


def configuration(sel, method):
    """Complete configuration of a method under a selection in the primary layout."""
    if method in GRADIENT:
        return sel['gradient'][method]
    if method in ('hdc', 'hdc_bound'):
        return sel['hdc']
    if method in ('hdc_zero', 'hdc_shared'):
        return {**sel['hdc'], **sel[method]}
    if method in ('closed_linear', 'closed_zero'):
        return sel['linear' if method == 'closed_linear' else method]
    if method == 'relu_matched':
        return dict(dimension=sel['hdc']['dimension'], **sel['controls'][method])
    if method in CONTROLS:
        return sel['controls'][method]
    if method in WF:
        return dict(lam=sel['wf'][method[3:]])
    return {}


def plan_payload():
    tasks = {}
    for task in TASKS:
        folder = study.OUT / 'checkpoints' / task
        tasks[task] = dict(layout(task), manifest_sha256=digest(study.OUT / 'provenance' / f'manifest_{task}.json'),
                           checkpoints=dict(inner={str(s): digest(folder / 'inner_pretrain' / f'full_s{s}.pt') for s in study.DEV_SEEDS},
                                            outer={str(s): digest(folder / 'outer' / f'full_s{s}.pt') for s in study.FINAL_SEEDS}),
                           primary=primary(task))
    return dict(
        version=1,
        design='Inner search with each pseudo session replaced by a slice of the median held-out session length, split like a held-out session.',
        objective='Mean final stream ACC over the development seeds and the windows.',
        rule='Stage 1 takes the first maximum in grid order; a follower grid is evaluated at the stage-1 winner of its parent. '
             'Stage 2 runs baseline_robustness.candidates around the stage-1 winner and takes the first maximum in candidate order. '
             'Configurations with a nonfinite score are ineligible.',
        rng='Python, NumPy and torch generators are reset to the seed immediately before every stream, after the checkpoint is loaded.',
        dev_seeds=study.DEV_SEEDS, outer_seeds=study.FINAL_SEEDS, windows=list(WINDOWS), prefix=data.PREFIX, gap=data.GAP,
        floor=FLOOR, step=STEP, grids=grids(), follows={m: dict(parent=p, keys=list(k)) for m, (p, k) in FOLLOWS.items()},
        stage2=list(GRADIENT),
        code={n: digest(ROOT / 'mjcs' / 'code' / n) for n in ('engine.py', 'run.py', 'model.py', 'data.py', 'falcon_baselines.py')},
        tasks=tasks)


def write_plan():
    payload = plan_payload()
    value = json.loads(json.dumps(dict(payload, sha256=fingerprint(payload))))
    path = OUT / 'plan.json'
    if not path.exists():
        write(path, value)
    elif json.loads(path.read_text()) != value:
        raise SystemExit(f'{path} differs from the current design; its records must not be mixed with another plan')
    return value


def load_plan():
    """Stored plan; refuses to continue when the design, data, checkpoints or engine no longer hash to it."""
    path = OUT / 'plan.json'
    if not path.exists():
        raise SystemExit('plan.json is missing; run the plan subcommand first')
    stored = json.loads(path.read_text())
    if not stored['sha256'] == fingerprint({k: v for k, v in stored.items() if k != 'sha256'}) == fingerprint(plan_payload()):
        raise SystemExit('plan hash changed; refusing to run')
    return stored


def environment(plan):
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                device=engine.DEVICE, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                runner_sha256=digest(__file__), plan_sha256=plan['sha256'],
                helper_sha256={m.__name__: digest(m.__file__) for m in (overlay, br, ecf, fc)},
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cpu_threads=torch.get_num_threads())


def features(model, c, seed, sessions):
    """Frozen-backbone outputs [g, f] of each session, computed by the engine and kept on the CPU."""
    probe = engine.PriorMethod('linear')
    probe.start(model, [], c, seed)
    width = model.readout[-1].in_features
    out = {}
    for s in sessions:
        gf = probe.run(s)
        if not torch.equal(gf[:, width:], engine.run_backbone(model, s.x)):
            raise RuntimeError(f'{s.name}: stored readout features differ from the backbone output')
        out[s.name] = gf.cpu().pin_memory() if gf.is_cuda else gf
        probe.cache.clear()
    return out


class Closed(ecf.EfficientPriorMethod):
    """Efficient solver on stored features; returned costs and memory keep the native accounting of stream records."""
    def start(self, model, held_in, c, seed):
        super().start(model, held_in, c, seed)
        self.retained = []

    def run(self, s):
        return STORE[s.name].to(engine.DEVICE)

    def adapt(self, s):
        super().adapt(s)
        self.retained.append(int(ecf.EfficientPriorMethod.memory(self)))
        return self.solver_records[-1]['legacy_primal_symmetric_macs']

    def memory(self):
        return engine.PriorMethod.memory(self)


class Readout(engine.ReadoutMethod):
    """Readout baseline on stored features."""
    def feats(self, s):
        return STORE[s.name][:, self.base[-1].in_features:].to(engine.DEVICE)


def build(method, config):
    if method in SOLVER:
        return Closed(**SOLVER[method], **config)
    if method in READOUT:
        return Readout('last' if method == 'last_tag' else 'readout', tag=method != 'finetune_readout', **config)
    if method in WF:
        return reference.WienerMethod(method[3:], config['lam'])
    return br.make_method(method, config)


def control_folder(folder, model, backbone, hi, ho, ys, sha):
    """Feature folder of one stream in the layout written by feature_controls.extract."""
    folder.mkdir(parents=True)
    rows = []
    for i, s in enumerate(hi + ho):
        gf = STORE[s.name].numpy()
        fit = s.fit if i >= len(hi) else np.zeros_like(s.fit)
        np.savez(folder / f'{i:02d}.npz', fit_gf=gf[fit], fit_y=s.yz[fit], score_gf=gf[s.score], score_y=s.y[s.score])
        rows.append(dict(file=f'{i:02d}.npz', name=s.name, fit_bins=int(fit.sum()), prefix_bins=s.fit_end,
                         score_bins=int(s.score.sum())))
    last = model.readout[-1]
    np.save(folder / 'prior.npy', torch.cat([last.weight.T, last.bias[None]], 0).detach().cpu().double().numpy())
    write(folder / 'metadata.json', dict(
        held_in=len(hi), sessions=rows, target_mean=ys['mean'].tolist(), target_std=ys['std'].tolist(),
        model_parameters=model.parameter_count(), backbone_macs=backbone, checkpoint_sha256=sha,
        projection_width=model.features, prior_width=last.in_features + 1))


def control_grid(task, seed, kind, lambdas, split, dimension=None, folder=None):
    """Records of feature_controls.evaluate_grid, optionally at another expansion size or on a prepared feature folder."""
    stored = fc.config_for
    with contextlib.ExitStack() as stack:
        if dimension is not None:
            stack.enter_context(patch.object(fc, 'config_for', lambda t, k, lam: dict(
                stored(t, k, lam), dimension=dimension, relu_width=2 * dimension)))
        if folder is not None:
            stack.enter_context(patch.object(fc, 'path_for', lambda *a: folder))
            stack.enter_context(patch.object(fc, 'REPO', folder.parent))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return fc.evaluate_grid(task, split, seed, kind, lambdas)


def cell_path(task, window, seed):
    return OUT / 'inner' / task / (f'w{window}_wf.json' if seed is None else f'w{window}_s{seed}.json')


def open_cell(path, head):
    """Stored record of one task, window and seed, checked against the current identity, or an empty one."""
    if not path.exists():
        return dict(head, environments=[], runs={})
    rec = json.loads(path.read_text())
    stale = [k for k, v in head.items() if rec.get(k) != v]
    if stale:
        raise RuntimeError(f'{path}: stored {stale} differ from the current run')
    return rec


def add(rec, env, method, config, stage, result, seconds):
    if env not in rec['environments']:
        rec['environments'].append(env)
    scores = [float(x) for x in result['final_scores']]
    finite = all(math.isfinite(x) for x in scores)
    rec['runs'].setdefault(method, {})[br.candidate_id(config)] = dict(
        config=config, stage=stage, acc=float(result['acc']) if finite else None,
        scores=[x if math.isfinite(x) else None for x in scores], seconds=seconds,
        environment=rec['environments'].index(env))


def table(task, plan):
    """Finished runs of a task by (seed, window)."""
    out = {}
    for path in sorted((OUT / 'inner' / task).glob('w*.json')):
        rec = json.loads(path.read_text())
        if rec['plan_sha256'] != plan['sha256']:
            raise RuntimeError(f'{path} belongs to another plan')
        out[rec['seed'], rec['window']] = rec['runs']
    return out


def cells(method):
    return [(seed, w) for seed in ([None] if method in WF else study.DEV_SEEDS) for w in WINDOWS]


def rank(tbl, method, configs):
    """Mean and standard error of each configuration over its cells, or None while a run is missing."""
    rows = []
    for config in configs:
        runs = [tbl.get(cell, {}).get(method, {}).get(br.candidate_id(config)) for cell in cells(method)]
        if any(r is None for r in runs):
            return None
        acc = [r['acc'] for r in runs]
        valid = all(a is not None for a in acc)
        rows.append(dict(id=br.candidate_id(config), config=config, valid=valid, cells=acc,
                         mean=float(np.mean(acc)) if valid else None,
                         se=float(np.std(acc, ddof=1) / np.sqrt(len(acc))) if valid else None))
    return rows


def best(rows):
    """First maximum of the mean in candidate order among the eligible rows."""
    valid = [i for i, r in enumerate(rows) if r['valid']]
    if not valid:
        raise RuntimeError('no configuration with finite scores')
    return rows[max(valid, key=lambda i: (rows[i]['mean'], -i))]


def stage1(tbl, plan, method):
    """Stage-1 rows of a method and their winner, or None while runs are missing."""
    configs = candidates(tbl, plan, method, 1)
    rows = None if configs is None else rank(tbl, method, configs)
    return None if rows is None else (rows, best(rows))


def candidates(tbl, plan, method, stage):
    """Complete configurations of a stage, or None while the records they depend on are missing."""
    if stage == 2:
        first = stage1(tbl, plan, method)
        return None if first is None else [r['config'] for r in br.candidates(method, first[1]['config'])]
    parent = None
    if method in FOLLOWS:
        first = stage1(tbl, plan, FOLLOWS[method][0])
        if first is None:
            return None
        parent = first[1]['config']
    return [effective(method, row, parent) for row in plan['grids'][method]]


def eta(clock, count, total):
    return time.strftime('%H:%M:%S', time.gmtime((time.perf_counter() - clock) / max(count, 1) * (total - count)))


def peak():
    if engine.DEVICE != 'cuda':
        return 'none'
    return f'{torch.cuda.max_memory_allocated() // 2 ** 20} MiB in tensors, {torch.cuda.max_memory_reserved() // 2 ** 20} MiB reserved'


def run_cells(task, plan, env, stage, jobs):
    design = plan['tasks'][task]
    parts = pseudo_parts(task) if jobs else []
    clock, count = time.perf_counter(), 0
    for seed in dict.fromkeys(j[0] for j in jobs):
        if seed is None:
            c = study.base_config(task)
            hi, _, ys = study.prepare(task, c, inner=True)
            model, backbone, sha, shared = None, None, None, {}
        else:
            c, model, saved, hi, _, ys, ckpt = br.load_checkpoint(task, seed, True)
            backbone, sha, shared = saved['macs'], digest(ckpt), features(model, c, seed, hi)
        for w in dict.fromkeys(j[1] for j in jobs if j[0] == seed):
            rows = [r for r in design['slices'] if r['window'] == w]
            assert [r['session'] for r in rows] == [name for name, _ in parts]
            ho = [engine.Session(name, cut(part, r['start'], design['length']), 'adapt', c, ys)
                  for (name, part), r in zip(parts, rows)]
            STORE.clear()
            STORE.update(shared)
            if model is not None:
                STORE.update(features(model, c, seed, ho))
            path = cell_path(task, w, seed)
            rec = open_cell(path, dict(task=task, seed=seed, rng_seed=seed or 0, window=w, checkpoint_sha256=sha,
                                       plan_sha256=plan['sha256'], length=design['length'], held_in=len(hi),
                                       names=[s.name for s in hi + ho], slices=rows))
            with tempfile.TemporaryDirectory() as tmp:
                for _, _, method, config in [j for j in jobs if j[:2] == (seed, w)]:
                    count += 1
                    key = br.candidate_id(config)
                    if key in rec['runs'].get(method, {}):
                        continue
                    engine.seed_all(seed or 0)
                    start = time.perf_counter()
                    if method in CONTROLS:
                        if not (Path(tmp) / 'features').exists():
                            control_folder(Path(tmp) / 'features', model, backbone, hi, ho, ys, sha)
                        lams = [row['lam'] for row in plan['grids'][method]]
                        grid = control_grid(task, seed, method, lams, 'inner', config.get('dimension'), Path(tmp) / 'features')
                        results = [({**config, 'lam': lam}, dict(acc=r['summary']['acc'], final_scores=r['R'][-1]))
                                   for lam, r in zip(lams, grid)]
                    else:
                        results = [(config, br.final_score(build(method, config), model, hi, ho, c, seed or 0, ys))]
                    if engine.DEVICE == 'cuda':
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    seconds = (time.perf_counter() - start) / len(results)
                    for cfg, result in results:
                        add(rec, env, method, cfg, stage, result, seconds)
                    write(path, rec)
                    print(f"{task} s{seed} w{w} stage {stage} {method} {json.dumps(config)} acc {rec['runs'][method][key]['acc']} "
                          f'{seconds:.2f}s [{count}/{len(jobs)} eta {eta(clock, count, len(jobs))}]', flush=True)
            gc.collect()
    STORE.clear()


def inner(task, stage, shard, pick, wait):
    plan = load_plan()
    env = environment(plan)
    names = list(plan['grids']) if stage == 1 else list(GRADIENT)
    seeds = study.DEV_SEEDS[shard[0]::shard[1]] + ([None] if shard[0] == 0 else [])
    tag, deadline = f'{task} stage {stage} shard {shard[0]}/{shard[1]}', None
    while names:
        tbl = table(task, plan)
        grid = {m: candidates(tbl, plan, m, stage) for m in names}
        ready = [m for m in names if grid[m] is not None]
        if stage == 2:
            path = OUT / 'selection' / f'{task}.json'
            if len(ready) < len(names) or not path.exists():
                raise SystemExit(f'{task}: finish stage 1 and run select before stage 2')
            listed = json.loads(path.read_text())['methods']
            if any([r['id'] for r in listed[m]['stage2']] != [br.candidate_id(c) for c in grid[m]] for m in names):
                raise SystemExit(f'{task}: the selection file lists other stage-2 configurations; run select again')
        if not ready:
            # A follower grid needs the parent runs of every seed, which other shards may still be writing.
            if deadline is None:
                deadline = time.time() + wait
                print(f'{tag}: the grids of {names} wait for the stage-1 runs of the other seeds', flush=True)
            if time.time() >= deadline:
                print(f'{tag}: still waiting; run the same command once more when every shard has finished', flush=True)
                break
            time.sleep(min(20, wait))
            continue
        jobs = pick([(seed, w, m, config) for seed in seeds for w in WINDOWS for m in ready
                     if (m in WF) == (seed is None) for config in grid[m]
                     if br.candidate_id(config) not in tbl.get((seed, w), {}).get(m, {})])
        print(f'{tag}: {len(jobs)} runs', flush=True)
        run_cells(task, plan, env, stage, jobs)
        names = [m for m in names if m not in ready]
    print(f'{tag}: finished, peak GPU allocator {peak()}', flush=True)


def select(task):
    plan = load_plan()
    tbl, base = table(task, plan), plan['tasks'][task]['primary']
    methods, pending = {}, []
    for method in plan['grids']:
        first = stage1(tbl, plan, method)
        if first is None:
            raise SystemExit(f'{task}: stage-1 runs of {method} are incomplete; run inner --stage 1 again')
        rows, winner = first
        entry = dict(stage1=rows, stage1_winner=winner['id'])
        if method in GRADIENT:
            configs = candidates(tbl, plan, method, 2)
            second = rank(tbl, method, configs)
            entry['stage2'] = second or [dict(id=br.candidate_id(c), config=c) for c in configs]
            winner = best(second) if second else None
        if winner is None:
            pending.append(method)
        methods[method] = dict(entry, selected=winner, primary=configuration(base, method))
    names = (*MAIN, *FALCON, *CONTROLS)
    sel, changed = {}, {}
    if not pending:
        chosen = {m: methods[m]['selected']['config'] for m in methods}
        sel = dict(hdc=chosen['hdc'], linear=chosen['closed_linear'], closed_zero=chosen['closed_zero'],
                   hdc_zero=dict(lam=chosen['hdc_zero']['lam']), hdc_shared=dict(lam=chosen['hdc_shared']['lam']),
                   gradient={m: chosen[m] for m in GRADIENT},
                   controls={k: dict(lam=chosen[k]['lam']) for k in CONTROLS}, wf={m[3:]: chosen[m]['lam'] for m in WF})
        changed = {m: configuration(sel, m) != configuration(base, m) for m in names}
    out = dict(task=task, plan_sha256=plan['sha256'], length=plan['tasks'][task]['length'], objective=plan['objective'],
               cells=dict(seeded=cells('hdc'), wf=cells(WF[0])),
               standard_error='Standard deviation over the seed-by-window cells divided by the root of their number.',
               inner_sha256={p.name: digest(p) for p in sorted((OUT / 'inner' / task).glob('w*.json'))},
               complete=not pending, pending=pending, **sel, changed=changed, primary=base,
               confirmation=dict(complete=not pending, methods={m: dict(selected=methods[m]['selected']) for m in GRADIENT}),
               methods=methods)
    write(OUT / 'selection' / f'{task}.json', out)
    for method, entry in methods.items():
        row = entry['selected'] or next(r for r in entry['stage1'] if r['id'] == entry['stage1_winner'])
        print(f"{task} {method}: {'selected' if entry['selected'] else 'stage-1 winner'} {json.dumps(row['config'])} "
              f"mean {row['mean']:.5f} se {row['se']:.5f}; primary {json.dumps(entry['primary'])}", flush=True)
    print(f'{task}: ' + (f'stage 2 pending for {pending}' if pending else
                         f'complete; outer runs needed for {[m for m in names if changed[m]]}'), flush=True)
    return out


def selection(task, plan):
    """Complete selection of a task, refused when it is missing or does not match the plan and the inner records."""
    path = OUT / 'selection' / f'{task}.json'
    sel = json.loads(path.read_text()) if path.exists() else {}
    if not sel.get('complete') or sel['plan_sha256'] != plan['sha256'] or sel['inner_sha256'] != {
            p.name: digest(p) for p in sorted((OUT / 'inner' / task).glob('w*.json'))}:
        raise SystemExit(f'{task}: a complete selection of the stored plan and inner records is required; run select')
    return sel


def places(task, method, seed):
    """Primary record, matched record and raw stream record of one outer run."""
    name = f'{method}_s{seed}.json'
    if method in CONTROLS:
        return fc.OUT / 'outer' / task / name, OUT / 'feature_controls' / 'outer' / task / name, None
    variant = 'full' if method in MAIN else 'falcon'
    return PRIMARY / 'stream' / task / variant / name, OUT / 'stream' / task / variant / name, OUT / 'outer' / task / name


def study_record(raw, task, method, sel):
    """Study record derived from a raw stream record by the conversion of the primary study."""
    rec = json.loads(raw.read_text())
    if method in MAIN:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp) / 'results' / 'selection' / f'{task}.json', dict(hdc=sel['hdc']))
            with patch.object(overlay, 'OLD', Path(tmp) / 'results'), patch.object(ecf, 'STUDY', Path(tmp)):
                if method in SOLVER:
                    dense, retained = [r['analytic_macs'] for r in rec['solver_records']], rec.pop('retained_memory')
                    rec = overlay.revise_analytic(rec, task, method)
                rec = overlay.revise_memory(rec, task, method, 'full')
        if method in SOLVER and (rec['adapt_macs'] != dense or rec['memory'] != retained):
            raise RuntimeError(f'{task} {method}: converted accounting differs from the solver')
    overlay.clean_time(rec)
    rec.update(source_result=os.path.relpath(raw, ROOT), source_sha256=digest(raw))
    return rec


def outer(task, shard, pick):
    plan = load_plan()
    sel = selection(task, plan)
    env = environment(plan)
    jobs = []
    for seed in study.FINAL_SEEDS[shard[0]::shard[1]]:
        for method in (*MAIN, *FALCON, *CONTROLS):
            src, dst, _ = places(task, method, seed)
            if dst.exists():
                continue
            if sel['changed'][method]:
                jobs.append((seed, None, method))
            else:
                duplicate(src, dst)
    jobs = pick(jobs)
    print(f'{task} outer shard {shard[0]}/{shard[1]}: {len(jobs)} runs', flush=True)
    clock, count = time.perf_counter(), 0
    for seed in dict.fromkeys(j[0] for j in jobs):
        c, model, saved, hi, ho, ys, ckpt = br.load_checkpoint(task, seed, False)
        sha, mine = digest(ckpt), [j[2] for j in jobs if j[0] == seed]
        STORE.clear()
        if any(m in SOLVER or m in READOUT for m in mine):
            STORE.update(features(model, c, seed, hi + ho))
        for method in mine:
            config = configuration(sel, method)
            _, dst, raw = places(task, method, seed)
            engine.seed_all(seed)
            start = time.perf_counter()
            if method in CONTROLS:
                rec = control_grid(task, seed, method, [config['lam']], 'outer', config.get('dimension'))[0]
                if rec['checkpoint_sha256'] != sha:
                    raise RuntimeError(f'{task} s{seed}: stored control features belong to another checkpoint')
                rec.update(rng_seed=seed, environment=env)
            else:
                solver = build(method, config)
                result = engine.stream(solver, None if method in WF else model, hi, ho, c, seed, ys)
                if engine.DEVICE == 'cuda':
                    torch.cuda.synchronize()
                rec = dict(task=task, method=method, seed=seed, rng_seed=seed, variant='falcon' if method in WF else 'full',
                           backbone=reference.info_of(solver, c) if method in WF else dict(macs=saved['macs'], info=saved['info']),
                           timing_scope='Computation-reuse experiment timing; not an end-to-end deployment benchmark.',
                           config=config, candidate_id=br.candidate_id(config), checkpoint_sha256=None if method in WF else sha,
                           environment=env, wall_seconds=time.perf_counter() - start, summary=engine.summarize(result), **result)
                if method in SOLVER:
                    rec.update(solver_records=solver.solver_records, retained_memory=solver.retained)
                write(raw, rec)
                rec = study_record(raw, task, method, sel)
                del solver
            write(dst, rec)
            count += 1
            print(f"{task} s{seed} outer {method} {json.dumps(config)} acc {rec['summary']['acc']:.5f} "
                  f'{time.perf_counter() - start:.1f}s [{count}/{len(jobs)} eta {eta(clock, count, len(jobs))}]', flush=True)
            gc.collect()
            if engine.DEVICE == 'cuda':
                torch.cuda.empty_cache()
    STORE.clear()
    print(f'{task} outer shard {shard[0]}/{shard[1]}: finished, peak GPU allocator {peak()}, '
          f"manifest {'complete' if manifest() else 'incomplete'}", flush=True)


def manifest():
    """Source and hash of every study file, in the layout checked by analyze_revision.verify_overlay."""
    records, controls, inputs, complete = [], [], {}, True

    def note(rows, dst, src, origin):
        inputs[os.path.relpath(src, ROOT)] = digest(src)
        rows.append(dict(output=str(dst.relative_to(OUT)), source=os.path.relpath(src, ROOT), sha256=digest(src),
                         output_sha256=digest(dst), origin=origin))

    for task in TASKS:
        path = OUT / 'selection' / f'{task}.json'
        sel = json.loads(path.read_text()) if path.exists() else {}
        if not sel.get('complete'):
            complete = False
            continue
        note(records, path, OUT / 'plan.json', 'selected')
        for method in (*MAIN, *FALCON, *CONTROLS):
            for seed in study.FINAL_SEEDS:
                src, dst, raw = places(task, method, seed)
                if not dst.exists():
                    complete = False
                    continue
                rerun = sel['changed'][method]
                if rerun:
                    stored, src = json.loads(dst.read_text()), raw or path
                    held = stored.get('config' if raw else 'configuration') or {}
                    assert all(held.get(k) == v for k, v in configuration(sel, method).items()), \
                        f'{dst} was not run at the selected configuration'
                    assert raw is None or stored['source_sha256'] == digest(raw), f'{dst} is not derived from {raw}'
                else:
                    assert digest(dst) == digest(src), f'{dst} differs from the primary record it copies'
                note(controls if method in CONTROLS else records, dst, src, 'rerun' if rerun else 'copied')
    write(OUT / 'provenance.json', dict(
        schema_version=2, complete=complete, description='Matched-length selection: selections, rerun streams and copied primary streams.',
        records=records, controls=controls, inputs=inputs,
        sources={os.path.relpath(m.__file__, ROOT): digest(m.__file__) for m in (sys.modules[__name__], overlay, br, ecf, fc)}))
    return complete


def summary(tasks):
    plan = load_plan()
    report = {}
    for task in tasks:
        sel = selection(task, plan)
        report[task] = {}
        for method in (*MAIN, *WF, *CONTROLS):
            pairs = [places(task, method, seed)[:2] for seed in study.FINAL_SEEDS]
            if not all(dst.exists() for _, dst in pairs):
                raise SystemExit(f'{task} {method}: outer records are incomplete; run outer --task {task}')
            row = dict(changed=sel['changed'][method])
            for side, source, k in (('primary', sel['primary'], 0), ('matched', sel, 1)):
                recs = [json.loads(pair[k].read_text()) for pair in pairs]
                row[side] = dict(config=configuration(source, method),
                                 **{key: float(np.mean([r['summary'][key] for r in recs])) for key in METRICS})
            report[task][method] = row
            print(f"{task} {method:16s} {'changed  ' if row['changed'] else 'unchanged'} " + ' | '.join(
                f"{side} {json.dumps(row[side]['config'])} " + ' '.join(f'{key} {row[side][key]:.4f}' for key in METRICS)
                for side in ('primary', 'matched')), flush=True)
    write(OUT / 'summary.json', dict(plan_sha256=plan['sha256'], seeds=study.FINAL_SEEDS, metrics=dict(
        acc='stream ACC', plasticity='held-out R2 right after adaptation', acc_held_out='final held-out R2', bwt='BWT'),
        complete=manifest(), tasks=report))
    return report


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['plan', 'inner', 'select', 'outer', 'summary'])
    ap.add_argument('--task', choices=TASKS)
    ap.add_argument('--stage', type=int, choices=[1, 2], default=1)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--gpu-gb', type=float, default=2.5, help='cap of the torch allocator; the CUDA context adds about 0.3 GB')
    ap.add_argument('--wait', type=float, default=3600, help='seconds a shard waits for the stage-1 runs of the other shards')
    ap.add_argument('--out', type=Path, help='output folder in place of results/matched_selection')
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--windows', nargs='+', type=int)
    ap.add_argument('--methods', nargs='+')
    ap.add_argument('--limit', type=int, help='run only the first pending configurations of each method and cell')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.out:
        OUT = a.out.resolve()
    if engine.DEVICE == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    shard = tuple(int(x) for x in a.shard.split('/'))
    assert 0 <= shard[0] < shard[1]
    if a.command in ('inner', 'outer') and not a.task:
        ap.error('--task is required')

    def pick(jobs):
        """Jobs (seed, window, method, ...) kept by the optional filters."""
        kept, seen = [], {}
        for job in jobs:
            if (a.seeds and job[0] not in a.seeds) or (a.windows and job[1] not in a.windows) or (a.methods and job[2] not in a.methods):
                continue
            seen[job[:3]] = seen.get(job[:3], 0) + 1
            if not a.limit or seen[job[:3]] <= a.limit:
                kept.append(job)
        return kept

    if a.command == 'plan':
        value = write_plan()
        print(json.dumps(dict(plan=str(OUT / 'plan.json'), sha256=value['sha256'],
                              length={t: value['tasks'][t]['length'] for t in TASKS},
                              shifted=[r for t in TASKS for r in value['tasks'][t]['slices'] if r['shift']],
                              stage1_grid_sizes={m: len(g) for m, g in value['grids'].items()}), indent=1))
    elif a.command == 'inner':
        inner(a.task, a.stage, shard, pick, a.wait if shard[1] > 1 else 0)
    elif a.command == 'select':
        for task in [a.task] if a.task else TASKS:
            select(task)
    elif a.command == 'outer':
        outer(a.task, shard, pick)
    else:
        summary([a.task] if a.task else TASKS)


if __name__ == '__main__':
    main()
