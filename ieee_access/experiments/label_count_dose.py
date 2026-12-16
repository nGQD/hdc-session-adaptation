"""Label-dose streams on the half-session calibration prefix with labels kept by count: the first share of the labeled prefix bins.

Prior, inputs and prefix end stay those of the labels design at the half-session fraction; the full share must reproduce its stored record.
Summary gives seed means with 95% t intervals beside the frozen streams of the same seeds.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import label_dose as ld
from label_dose import cs, data, engine, run

OUT = Path(__file__).resolve().parent / 'results' / 'label_count_dose'
LABELS = ld.OUT / 'stream' / 'labels'
FROZEN = ld.STUDY / 'stream'
TASKS = ('m1',)
SHARES = (0.25, 0.5, 1.0)
DESIGN = 'label_count'
SAME = ('task', 'method', 'variant', 'seed', 'rng_seed', 'config', 'selection_sha256', 'checkpoint_sha256',
        'software_versions', 'data_manifest_sha256', 'input_identity')


def keep(s, share):
    """Keep the labels of the first share of the labeled prefix bins; prior, inputs and prefix end stay as built."""
    index = np.flatnonzero(s.fit[:s.fit_end])
    assert len(index) == s.fit.sum(), 'Labeled bins must lie inside the calibration prefix'
    fit = np.zeros_like(s.fit)
    fit[index[:int(round(share * len(index)))]] = True
    s.fit = fit
    return s


def sessions(task, c, share):
    """Sessions of the labels design at the half-session fraction, restricted by count; also the labeled bins of each held-out session."""
    hi, ho, ys = ld.sessions(task, c, 'labels', data.PREFIX)
    totals = [int(s.fit.sum()) for s in ho]
    ho = [keep(s, share) for s in ho]
    return (hi, ho, ys), [dict(name=s.name, end=s.fit_end, bins=int(s.fit.sum()), labeled_prefix_bins=total)
                          for s, total in zip(ho, totals)]


def identity(task, name, seed, sel, sha):
    """Identity of the labels design with this file as the runner and label_dose among the implementation files."""
    ident = ld.identity(task, name, seed, sel, sha, __file__)
    ident['implementation_sha256'][Path(ld.__file__).name] = cs.file_sha(ld.__file__)
    return ident


def reference(result, expected):
    """Largest accuracy-matrix deviation of a full-share stream from the stored labels-design record of the same method and seed."""
    name, code = expected['method'], expected['implementation_sha256']
    source = LABELS / expected['task'] / f"{name}_p{data.PREFIX}_s{expected['seed']}.json"
    stored = json.loads(source.read_text())
    differ = [key for key in SAME if stored[key] != expected[key]]
    assert not differ and (stored['design'], stored['fraction']) == ('labels', data.PREFIX), (source, differ)
    assert stored['runner_sha256'] == code[Path(ld.__file__).name] and stored['implementation_sha256'].items() <= code.items(), source
    assert stored['names'] == result['names'] and stored['held_in'] == result['held_in'], source
    gap = float(np.abs(np.asarray(result['R']) - np.asarray(stored['R'])).max())
    return dict(source=ld.relative(source), sha256=cs.file_sha(source), max_abs_difference=gap, tolerance=ld.tolerance(name))


def stream_record(share, ident, labeled, sel, c, model, built, inputs, out):
    hi, ho, ys = built
    task, name, seed = ident['task'], ident['method'], ident['seed']
    path = out / 'stream' / task / f'{name}_c{share}_s{seed}.json'
    expected = dict(**ident, design=DESIGN, share=share, input_identity=inputs, labeled=labeled)
    if path.exists():
        return cs.verify_saved(path, expected, stream=True), path
    start = time.perf_counter()
    engine.seed_all(seed)
    result = engine.stream(ld.make(name, sel), model, hi, ho, c, seed, ys)
    record = dict(**result, summary=engine.summarize(result), **expected,
                  timing_scope='Stream computation; not a deployment timing.')
    if share == 1.0:
        record['labels_design'] = check = reference(result, expected)
        assert check['max_abs_difference'] <= check['tolerance'], (task, name, seed, check)
    data.write_json(path, record)
    print(json.dumps(dict(stage='count', task=task, seed=seed, method=name, share=share,
                          acc_held_out=record['summary']['acc_held_out'], seconds=time.perf_counter() - start)), flush=True)
    return record, path


def dose(task, seed, methods, shares, out):
    sel, sha = cs.selection(task)
    c = run.base_config(task)
    model = cs.checked_checkpoint(task, 'full', c, seed)[0]
    idents = {name: identity(task, name, seed, sel, sha) for name in methods}
    for share in shares:
        built, labeled = sessions(task, c, share)
        inputs = cs.input_identity(*built)
        for name in methods:
            stream_record(share, idents[name], labeled, sel, c, model, built, inputs, out)
            gc.collect(); torch.cuda.empty_cache()


def cell(rows):
    """Seed mean of the final held-out score with its interval, and the seed mean of each held-out session."""
    mean, half = ld.interval([row['summary']['acc_held_out'] for row in rows])
    return dict(n=len(rows), seeds=[row['seed'] for row in rows], mean=mean, half_width=half,
                ci95=None if half is None else [mean - half, mean + half],
                sessions=np.mean([row['R'][-1][row['held_in']:] for row in rows], 0).tolist())


def frozen(task, seeds, names, held_in):
    """Frozen streams of the study for the same seeds and sessions."""
    rows, sources = [], {}
    for seed in seeds:
        source = FROZEN / task / 'full' / f'frozen_s{seed}.json'
        rows.append(json.loads(source.read_text()))
        assert [rows[-1][key] for key in ['seed', 'names', 'held_in']] == [seed, names, held_in], source
        sources[ld.relative(source)] = cs.file_sha(source)
    return dict(cell(rows), sources_sha256=sources)


def summary(out, tasks=TASKS):
    seeds = run.ABLATION_SEEDS
    report = dict(metric='acc_held_out', statistic='Mean over seeds with a two-sided 95% t interval.', seeds=seeds,
                  shares=list(SHARES), tasks={}, records_sha256={})
    complete = True
    for task in tasks:
        cells = {}
        for path in sorted((out / 'stream' / task).glob('*_c*_s*.json')):
            record = json.loads(path.read_text())
            cells.setdefault((record['method'], record['share']), {})[record['seed']] = record
            report['records_sha256'][str(path.relative_to(out))] = cs.file_sha(path)
        table, checks, shared = {}, {}, {}
        for name in ld.METHODS:
            for share in SHARES:
                by_seed = cells.get((name, share), {})
                complete &= sorted(by_seed) == sorted(seeds)
                rows = [by_seed[seed] for seed in sorted(by_seed)]
                for row in rows:
                    fields = dict(names=row['names'], held_in=row['held_in'],
                                  labeled_prefix_bins=[r['labeled_prefix_bins'] for r in row['labeled']])
                    assert shared.setdefault('stream', fields) == fields and shared.setdefault(share, row['labeled']) == row['labeled'], \
                        (task, name, share, row['seed'])
                if rows:
                    table.setdefault(name, []).append(dict(share=share, **cell(rows), labeled=[r['bins'] for r in rows[0]['labeled']]))
                if rows and share == 1.0:
                    found = [reference(row, row) for row in rows]
                    gap = max(check['max_abs_difference'] for check in found)
                    assert all(row.get('labels_design') == check for row, check in zip(rows, found)) and gap <= ld.tolerance(name), \
                        (task, name, gap)
                    checks[name] = dict(seeds=[row['seed'] for row in rows], max_abs_difference=gap, tolerance=ld.tolerance(name))
        if not table:
            continue
        stream = shared['stream']
        passed = all(checks.get(name, {}).get('seeds') == seeds for name in ld.METHODS)
        complete &= passed
        report['tasks'][task] = dict(
            sessions=stream['names'][stream['held_in']:], labeled_prefix_bins=stream['labeled_prefix_bins'], methods=table,
            frozen=frozen(task, seeds, stream['names'], stream['held_in']),
            validation=dict(share=1.0, reference='Stored labels-design record at the half-session fraction.',
                            statistic='Largest accuracy-matrix deviation over seeds.', passed=passed, methods=checks))
    report['complete'] = bool(complete and set(report['tasks']) == set(tasks))
    data.write_json(out / 'summary.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'records_sha256'}, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['run', 'summary'])
    ap.add_argument('--tasks', nargs='+', choices=ld.TASKS, default=list(TASKS))
    ap.add_argument('--seeds', nargs='+', type=int, default=run.ABLATION_SEEDS)
    ap.add_argument('--methods', nargs='+', choices=ld.METHODS, default=list(ld.METHODS))
    ap.add_argument('--shares', nargs='+', type=float, choices=SHARES, default=list(SHARES))
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.stage == 'summary':
        summary(args.out, args.tasks)
    else:
        for task in args.tasks:
            for seed in args.seeds:
                dose(task, seed, args.methods, sorted(args.shares), args.out)


if __name__ == '__main__':
    main()
