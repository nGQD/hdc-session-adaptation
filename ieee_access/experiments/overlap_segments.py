"""Count h1 minival bins duplicated in each segment of the held-in split, and rerun the outer streams without the duplicated test bins.

Every rerun must reproduce the stored accuracy matrix outside the affected session column.
"""
import argparse
import copy
import gc
import json
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'mjcs' / 'code'))
import h5py
import numpy as np
import pynwb
import torch
import data
import engine
import run
import minival_overlap
import confirm_sensitivity as cs
from label_dose import STUDY, config, identity, make, relative, tolerance

OUT = HERE / 'results' / 'overlap_segments'
TASK = 'h1'
SEGMENTS = ('pretraining', 'gap', 'test')
SIDES = ('with_duplicates', 'without_duplicates')
METHODS = ('frozen', 'finetune_full', 'finetune_readout', 'ewc', 'replay', 'full_tag', 'readout_tag', 'last_tag',
           'closed_linear', 'closed_zero', 'hdc', 'hdc_zero', 'hdc_shared', 'hdc_bound')


def match(t1, x1, t2, x2):
    """Calibration index of every minival bin with the same timestamp and kinematics."""
    i = np.minimum(np.searchsorted(t2, t1), len(t2) - 1)
    return i[(t2[i] == t1) & np.all(np.isclose(x1, x2[i]), 1)]


def segment(part, index):
    """Segment of each session bin under the held-in split: pretraining portion, gap or test."""
    cut = part['fit_end']
    return np.select([index < cut, index < cut + data.GAP], SEGMENTS[:2], SEGMENTS[2])


def tally(part, index):
    where = segment(part, index)
    scored, total = int(part['score'][index].sum()), int(part['score'].sum())
    return dict(bins=len(part['x']), cut=int(part['fit_end']), duplicated=len(index),
                **{key: int((where == key).sum()) for key in SEGMENTS},
                scored_test=scored, scored_bins=total, share=scored / max(total, 1))


def overlap():
    """Split, duplicated bin indices and per-file matches of every held-in session."""
    paths = {path.name: path for path in data.nwb_files(TASK, 'held-in-calib')}
    out = []
    for name, rs in data.by_session(data.load(TASK, 'held-in-calib')):
        part = data.held_in_split(rs)
        index, files = [], []
        for r, start in zip(rs, part['starts']):
            calib = paths[r['file']]
            minival = calib.parents[1] / calib.parent.name.replace('calib', 'minival') / calib.name.replace('calib', 'minival')
            assert cs.file_sha(calib) == r['sha256'], calib
            x1, t1 = minival_overlap.series(str(minival))
            x2, t2 = minival_overlap.series(str(calib))
            assert len(t2) == len(r['x']), calib
            found = match(t1, x1, t2, x2)
            index.append(int(start) + found)
            files.append(dict(file=minival.name, sha256=cs.file_sha(minival), calibration_file=calib.name,
                              calibration_sha256=r['sha256'], bins=len(t1), duplicated=len(found)))
        index = np.sort(np.concatenate(index))
        assert len(np.unique(index)) == len(index), name
        out.append((name, part, index, files))
    return out


def count(out):
    rows = [dict(session=name, files=files, **tally(part, index), scored_test_index=index[part['score'][index]].tolist())
            for name, part, index, files in overlap()]
    total = {key: sum(row[key] for row in rows) for key in ['duplicated', *SEGMENTS, 'scored_test', 'scored_bins']}
    total['share'] = total['scored_test'] / total['scored_bins']
    stored = ROOT / 'mjcs' / 'results' / 'provenance' / 'minival_overlap.json'
    listed = {f['file']: f['duplicated'] for f in json.loads(stored.read_text())['files']}
    assert listed == {f['file']: f['duplicated'] for row in rows for f in row['files']}, stored
    report = dict(task=TASK, split='held-in-calib', test_fraction=data.HELD_IN_TEST, gap_bins=data.GAP,
                  sessions=rows, total=total, stored_overlap=dict(source=relative(stored), sha256=cs.file_sha(stored)),
                  runner_sha256=cs.file_sha(__file__),
                  implementation_sha256={name: cs.file_sha(ROOT / 'mjcs' / 'code' / name) for name in ['data.py', 'minival_overlap.py']},
                  data_manifest_sha256=cs.file_sha(ROOT / 'mjcs' / 'results' / 'provenance' / f'manifest_{TASK}.json'),
                  software_versions=dict(python=platform.python_version(), numpy=np.__version__,
                                         pynwb=pynwb.__version__, h5py=h5py.__version__))
    data.write_json(out / 'h1_count.json', report)
    for row in rows:
        print(json.dumps({key: value for key, value in row.items() if key not in ('files', 'scored_test_index')}), flush=True)
    print(json.dumps(dict(total=total)), flush=True)
    return report


class Scored:
    """Method proxy that also scores one session under a second mask at every evaluation."""
    def __init__(self, method, session, mask, ystats):
        self.method, self.session, self.mask, self.ystats, self.column = method, session, mask, ystats, []

    def __getattr__(self, key):
        return getattr(self.method, key)

    def predict(self, s):
        p = self.method.predict(s)
        if s is self.session:
            self.column.append(engine.r2(s.y, p * self.ystats['std'] + self.ystats['mean'], self.mask))
        return p


def compare(result, column, j, name, seed, sel):
    """Scores of the affected column under both masks, and deviations from the stored stream record."""
    source = STUDY / 'stream' / TASK / 'full' / f'{name}_s{seed}.json'
    stored = json.loads(source.read_text())
    assert stored['names'] == result['names'] and stored['held_in'] == result['held_in'], source
    assert stored.get('config', config(name, sel)) == config(name, sel), source
    R, S, k = np.asarray(result['R']), np.asarray(stored['R']), result['held_in']
    assert R.shape == S.shape and len(column) == len(R), (name, seed)
    W = R.copy()
    W[:, j] = column
    others = np.arange(R.shape[1]) != j
    sides = lambda value: dict(zip((*SIDES, 'stored'), [value(W), value(R), value(S)]))
    out = dict(column=sides(lambda M: M[:, j].tolist()), acc_held_in=sides(lambda M: float(M[-1, :k].mean())),
               acc=sides(lambda M: float(M[-1].mean())),
               max_abs_deviation=float(np.abs(R - S)[:, others].max()),
               max_abs_deviation_column=float(np.abs(W - S)[:, j].max()), tolerance=tolerance(name),
               stored_stream=dict(source=relative(source), sha256=cs.file_sha(source)))
    assert max(out['max_abs_deviation'], out['max_abs_deviation_column']) <= out['tolerance'], (name, seed, out)
    return out


def exclude(methods, seeds, shard, out):
    hits = [(name, index[part['score'][index]]) for name, part, index, _ in overlap() if part['score'][index].any()]
    assert len(hits) == 1, [name for name, _ in hits]
    target, drop = hits[0]
    sel, sha = cs.selection(TASK)
    c = run.base_config(TASK)
    jobs = [(seed, name) for seed in seeds for name in methods][shard[0]::shard[1]]
    for seed in dict.fromkeys(seed for seed, _ in jobs):
        model, _, hi, ho, ys = cs.checked_checkpoint(TASK, 'full', c, seed)
        j = [s.name for s in hi].index(target)
        full = hi[j].score
        assert full[drop].all()
        reduced = copy.copy(hi[j])
        reduced.score = full.copy()
        reduced.score[drop] = False
        hi = [*hi[:j], reduced, *hi[j + 1:]]
        for name in [name for s, name in jobs if s == seed]:
            path = out / 'exclude' / f'{name}_s{seed}.json'
            ident = identity(TASK, name, seed, sel, sha, __file__)
            ident['implementation_sha256']['label_dose.py'] = cs.file_sha(HERE / 'label_dose.py')
            expected = dict(**ident, session=target, excluded_bins=len(drop), excluded_index=drop.tolist(),
                            scored_bins=dict(zip(SIDES, [int(full.sum()), int(reduced.score.sum())])))
            if path.exists():
                cs.verify_saved(path, expected)
                continue
            start = time.perf_counter()
            engine.seed_all(seed)
            method = Scored(make(name, sel), reduced, full, ys)
            result = engine.stream(method, model, hi, ho, c, seed, ys)
            record = dict(**result, summary=engine.summarize(result), **expected,
                          **compare(result, method.column, j, name, seed, sel),
                          timing_scope='Stream computation; not a deployment timing.')
            data.write_json(path, record)
            print(json.dumps(dict(stage='exclude', seed=seed, method=name, acc=record['acc'],
                                  max_abs_deviation=record['max_abs_deviation'],
                                  seconds=time.perf_counter() - start)), flush=True)
            gc.collect(); torch.cuda.empty_cache()


def spread(rows, value):
    x = np.asarray([[value(row, side) for side in SIDES] for row in rows])
    shift = x[:, 1] - x[:, 0]
    return dict(zip(SIDES, x.mean(0).tolist()), mean_difference=float(shift.mean()),
                max_abs_difference=float(np.abs(shift).max()))


def summary(out, methods=METHODS, seeds=tuple(run.FINAL_SEEDS)):
    table, hashes, shared = {}, {}, {}
    for name in methods:
        paths = [path for path in (out / 'exclude' / f'{name}_s{seed}.json' for seed in seeds) if path.exists()]
        rows = [json.loads(path.read_text()) for path in paths]
        hashes.update({str(path.relative_to(out)): cs.file_sha(path) for path in paths})
        for row in rows:
            fields = {key: row[key] for key in ['session', 'excluded_bins', 'excluded_index', 'scored_bins']}
            assert shared.setdefault('fields', fields) == fields, (name, row['seed'])
        if rows:
            table[name] = dict(
                seeds=[row['seed'] for row in rows], tolerance=rows[0]['tolerance'],
                max_abs_deviation=max(row['max_abs_deviation'] for row in rows),
                max_abs_deviation_column=max(row['max_abs_deviation_column'] for row in rows),
                column={side: np.mean([row['column'][side] for row in rows], 0).tolist() for side in SIDES},
                column_final=spread(rows, lambda row, side: row['column'][side][-1]),
                acc_held_in=spread(rows, lambda row, side: row['acc_held_in'][side]),
                acc=spread(rows, lambda row, side: row['acc'][side]))
    report = dict(task=TASK, **shared.get('fields', {}), seeds=list(seeds),
                  complete=all(table.get(name, {}).get('seeds') == list(seeds) for name in methods),
                  **{key: max((row[key] for row in table.values()), default=None)
                     for key in ['max_abs_deviation', 'max_abs_deviation_column']},
                  methods=table, records_sha256=hashes)
    data.write_json(out / 'h1_exclude.json', report)
    print(json.dumps({key: value for key, value in report.items() if key not in ('excluded_index', 'records_sha256')}, indent=1))
    return report


def parse_shard(text):
    i, n = (int(value) for value in text.split('/'))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError('shard i/n needs 0 <= i < n')
    return i, n


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['count', 'exclude', 'summary'])
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    ap.add_argument('--seeds', nargs='+', type=int, default=run.FINAL_SEEDS)
    ap.add_argument('--shard', type=parse_shard, default=(0, 1), help='i/n with 0 <= i < n')
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.stage == 'count':
        count(args.out)
    elif args.stage == 'summary':
        summary(args.out)
    else:
        exclude(args.methods, args.seeds, args.shard, args.out)
        if args.shard[1] == 1:
            summary(args.out)
