"""Label-dose streams in two designs: a shortened calibration prefix, or the half-session prefix with fewer labeled bins.

Stored duration records are referenced and checked by recomputation; summary gives seed means with 95% t intervals.
"""
import argparse
import gc
import json
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'mjcs' / 'code'))
import numpy as np
import torch
from scipy import stats
import data
import engine
import run
import confirm_sensitivity as cs
from efficient_closed_form import EfficientPriorMethod, method_config

OUT = HERE / 'results' / 'label_dose'
STUDY = HERE / 'results' / 'revised_study'
TASKS = ('h1', 'm1', 'm2')
DESIGNS = ('duration', 'labels')
METHODS = ('hdc', 'closed_linear', 'readout_tag', 'full_tag', 'finetune_full', 'replay')
STORED = ('hdc', 'closed_linear', 'finetune_full', 'replay')
PRIOR = ('closed_linear', 'closed_zero', 'hdc', 'hdc_zero', 'hdc_shared', 'hdc_bound')
GRADIENT = (*run.GRADIENT, 'ewc')
SOURCES = [ROOT / 'mjcs' / 'code' / name for name in ['engine.py', 'run.py', 'model.py', 'data.py']] + [HERE / 'efficient_closed_form.py']


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def tolerance(name):
    return 1e-4 if name in GRADIENT else 1e-6


def config(name, sel):
    if name == 'hdc_shared':
        return dict(kind='hdc', shared=True, **{**sel['hdc'], **sel['hdc_shared']})
    if name in PRIOR:
        return method_config(sel, name)
    return dict(sel['gradient'].get(name, {}))


def make(name, sel):
    if name in PRIOR:
        return EfficientPriorMethod(**config(name, sel))
    return run.methods(sel)[name]()


def identity(task, name, seed, sel, sha, runner=__file__):
    return dict(task=task, method=name, variant='full', seed=seed, rng_seed=seed, config=config(name, sel),
                selection_sha256=sha, checkpoint_sha256=cs.file_sha(cs.checkpoint_path(task, 'full', seed)),
                runner_sha256=cs.file_sha(runner),
                implementation_sha256={path.name: cs.file_sha(path) for path in SOURCES},
                software_versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                       cuda_runtime=torch.version.cuda, device=engine.DEVICE),
                data_manifest_sha256=cs.file_sha(ROOT / 'mjcs' / 'results' / 'provenance' / f'manifest_{task}.json'))


def fixed_suffix(s):
    """Score only the test suffix of the half-session split, whatever the prefix length."""
    keep = np.zeros(len(s.score), bool)
    keep[int(round(len(s.score) * data.PREFIX)) + data.GAP:] = True
    s.score = s.score & keep
    return s


def restrict(s, fraction):
    """Keep labels only in the first fraction of the session; prior and inputs stay as built."""
    end = int(round(len(s.fit) * fraction))
    assert end <= s.fit_end, 'Labeled bins must lie inside the calibration prefix'
    s.fit = s.fit & (np.arange(len(s.fit)) < end)
    s.fit_end = end
    return s


def sessions(task, c, design, fraction):
    if design == 'duration':
        hi, ho, ys = run.prepare(task, c, prefix=fraction)
        return hi, [fixed_suffix(s) for s in ho], ys
    hi, ho, ys = run.prepare(task, c)
    return hi, [restrict(s, fraction) for s in ho], ys


def main_stream(task, name, seed, result, sel):
    """Largest accuracy-matrix deviation from the main stream record of the same method and seed."""
    source = STUDY / 'stream' / task / 'full' / f'{name}_s{seed}.json'
    main = json.loads(source.read_text())
    assert main['names'] == result['names'] and main['held_in'] == result['held_in'], source
    assert main.get('config', config(name, sel)) == config(name, sel), source
    gap = float(np.abs(np.asarray(result['R']) - np.asarray(main['R'])).max())
    return dict(source=relative(source), sha256=cs.file_sha(source), max_abs_difference=gap, tolerance=tolerance(name))


def main_summary(task, name, seed, record):
    """Deviation of the half-session dose entries from the main stream summary of the same method and seed."""
    source = STUDY / 'stream' / task / 'full' / f'{name}_s{seed}.json'
    main, i = json.loads(source.read_text())['summary'], record['dose'].index(data.PREFIX)
    gap = max(abs(record[key][i] - main[key]) for key in ['acc_held_out', 'acc'])
    return dict(source=relative(source), sha256=cs.file_sha(source), max_abs_difference=gap, tolerance=tolerance(name))


def stream_record(design, fraction, ident, sel, c, model, built, inputs, out):
    hi, ho, ys = built
    task, name, seed = ident['task'], ident['method'], ident['seed']
    path = out / 'stream' / design / task / f'{name}_p{fraction}_s{seed}.json'
    expected = dict(**ident, design=design, fraction=fraction, input_identity=inputs,
                    labeled=[dict(name=s.name, end=s.fit_end, bins=int(s.fit[:s.fit_end].sum())) for s in ho])
    if path.exists():
        return cs.verify_saved(path, expected, stream=True), path
    start = time.perf_counter()
    engine.seed_all(seed)
    result = engine.stream(make(name, sel), model, hi, ho, c, seed, ys)
    record = dict(**result, summary=engine.summarize(result), **expected,
                  timing_scope='Stream computation; not a deployment timing.')
    if fraction == data.PREFIX:
        record['main_stream'] = check = main_stream(task, name, seed, result, sel)
        assert check['max_abs_difference'] <= check['tolerance'], (design, task, name, seed, check)
    data.write_json(path, record)
    print(json.dumps(dict(stage='dose', design=design, task=task, seed=seed, method=name, fraction=fraction,
                          acc_held_out=record['summary']['acc_held_out'], seconds=time.perf_counter() - start)), flush=True)
    return record, path


def aggregate(design, fractions, ident, rows, out):
    task, name, seed = ident['task'], ident['method'], ident['seed']
    computed = dict(dose=fractions,
                    **{key: [record['summary'][key] for record, _ in rows] for key in ['acc_held_out', 'acc', 'adapt_macs']},
                    stream_records_sha256={str(path.relative_to(out)): cs.file_sha(path) for _, path in rows},
                    **{key: record[key] for record, _ in rows for key in ['main_stream'] if key in record})
    if design == 'duration' and name in STORED:
        source = STUDY / 'dose' / task / f'{name}_s{seed}.json'
        record = dict(json.loads(source.read_text()), design=design,
                      source_result=relative(source), source_sha256=cs.file_sha(source))
        assert record['dose'] == list(run.DOSES), source
        for key in ['variant', 'config', 'checkpoint_sha256']:
            assert record.setdefault(key, ident[key]) == ident[key], (source, key)
        record['main_summary'] = check = main_summary(task, name, seed, record)
        assert check['max_abs_difference'] <= check['tolerance'], (design, task, name, seed, check)
        if rows:
            at = [record['dose'].index(fraction) for fraction in fractions]
            gap = max(abs(value - record[key][i]) for key in ['acc_held_out', 'acc'] for value, i in zip(computed[key], at))
            assert gap <= tolerance(name), (design, task, name, seed, gap)
            record['reproduction'] = dict(**computed, max_abs_difference=gap, tolerance=tolerance(name),
                                          runner_sha256=ident['runner_sha256'], software_versions=ident['software_versions'])
    else:
        record = dict(**ident, design=design, **computed)
    data.write_json(out / design / task / f'{name}_s{seed}.json', record)
    return record


def dose(task, seed, designs, methods, fractions, check_seeds, out):
    sel, sha = cs.selection(task)
    c = run.base_config(task)
    model = cs.checked_checkpoint(task, 'full', c, seed)[0]
    idents = {name: identity(task, name, seed, sel, sha) for name in methods}
    for design in designs:
        todo = [name for name in methods if design == 'labels' or name not in STORED or seed in check_seeds]
        rows = {name: [] for name in methods}
        for fraction in fractions if todo else []:
            built = sessions(task, c, design, fraction)
            inputs = cs.input_identity(*built)
            for name in todo:
                rows[name].append(stream_record(design, fraction, idents[name], sel, c, model, built, inputs, out))
                gc.collect(); torch.cuda.empty_cache()
        for name in methods:
            aggregate(design, fractions, idents[name], rows[name], out)


def interval(values):
    x = np.asarray(values, float)
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    return float(x.mean()), half


def summary(out):
    report = dict(metric='acc_held_out', statistic='Mean over seeds with a two-sided 95% t interval.',
                  seeds=run.ABLATION_SEEDS, designs={})
    complete = True
    for design in DESIGNS:
        cells = {}
        for path in sorted((out / design).glob('*/*_s*.json')):
            record = json.loads(path.read_text())
            for fraction, value in zip(record['dose'], record['acc_held_out']):
                cells.setdefault((record['task'], record['method'], fraction), {})[record['seed']] = value
        table = {}
        for task in TASKS:
            for name in METHODS:
                for fraction in run.DOSES:
                    by_seed = cells.get((task, name, fraction), {})
                    complete &= sorted(by_seed) == sorted(run.ABLATION_SEEDS)
                    if not by_seed:
                        continue
                    mean, half = interval([by_seed[seed] for seed in sorted(by_seed)])
                    table.setdefault(task, {}).setdefault(name, []).append(dict(
                        fraction=fraction, n=len(by_seed), seeds=sorted(by_seed), mean=mean, half_width=half,
                        ci95=None if half is None else [mean - half, mean + half]))
        report['designs'][design] = table
    report['complete'] = bool(complete)
    data.write_json(out / 'summary.json', report)
    print(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['run', 'summary'])
    ap.add_argument('--designs', nargs='+', choices=DESIGNS, default=list(DESIGNS))
    ap.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    ap.add_argument('--seeds', nargs='+', type=int, default=run.ABLATION_SEEDS)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    ap.add_argument('--fractions', nargs='+', type=float, choices=run.DOSES, default=run.DOSES)
    ap.add_argument('--check-seeds', nargs='+', type=int, default=run.ABLATION_SEEDS[:1])
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.stage == 'summary':
        summary(args.out)
    else:
        for task in args.tasks:
            for seed in args.seeds:
                dose(task, seed, args.designs, args.methods, sorted(args.fractions), args.check_seeds, args.out)
