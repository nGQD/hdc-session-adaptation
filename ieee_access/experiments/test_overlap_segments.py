"""CPU fixtures for duplicate matching, split segments, the second-mask proxy and the exclusion records."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import label_dose as ld
import overlap_segments as seg
from overlap_segments import cs, data, engine


def rejects(call, error=AssertionError):
    try:
        call()
    except error:
        return
    raise AssertionError('Mismatched fixture was accepted')


def match_checks():
    rng = np.random.default_rng(3)
    t2 = 100.0 + 0.02 * np.arange(500)
    x2 = rng.normal(size=(500, 7))
    keep = np.arange(40, 140)
    t1, x1 = t2[keep].copy(), x2[keep].copy()
    assert np.array_equal(seg.match(t1, x1, t2, x2), keep)
    x1[5, 2] += 1.0
    t1[9] += 0.001
    assert np.array_equal(seg.match(t1, x1, t2, x2), np.delete(keep, [5, 9]))
    late = t2[-3:] + 1.0
    assert len(seg.match(late, x2[-3:], t2, x2)) == 0
    assert len(seg.match(t2[:0], x2[:0], t2, x2)) == 0
    return dict(matched=len(keep) - 2, rejected=5)


def segment_checks():
    rng = np.random.default_rng(5)
    rs = [dict(x=np.zeros((n, 3), np.float32), y=np.zeros((n, 2), np.float32), mask=rng.random(n) < 0.9) for n in (900, 1100)]
    part = data.held_in_split(rs)
    n, cut, gap = 2000, 1600, data.GAP
    assert part['fit_end'] == cut and part['starts'].tolist() == [0, 900]
    edges = np.array([0, 899, 900, cut - 1, cut, cut + gap - 1, cut + gap, n - 1])
    assert seg.segment(part, edges).tolist() == ['pretraining'] * 4 + ['gap'] * 2 + ['test'] * 2
    where = seg.segment(part, np.arange(n))
    assert [int((where == key).sum()) for key in seg.SEGMENTS] == [cut, gap, n - cut - gap]
    assert np.array_equal(part['train'], (where == 'pretraining') & part['mask'])
    assert np.array_equal(part['score'], (where == 'test') & part['mask'])
    index = np.concatenate([start + np.arange(m) for start, m in zip(part['starts'], (300, 1000))])
    counts = seg.tally(part, index)
    scored = int(part['mask'][cut + gap:1900].sum())
    assert counts == dict(bins=n, cut=cut, duplicated=1300, pretraining=1000, gap=gap, test=1000 - 700 - gap,
                          scored_test=scored, scored_bins=int(part['score'].sum()), share=scored / int(part['score'].sum()))
    assert 0 < scored < counts['test'] < counts['scored_bins']
    assert seg.tally(part, index[:300]) == dict(counts, duplicated=300, pretraining=300, gap=0, test=0, scored_test=0, share=0.0)
    return counts


class Shared:
    """Stand-in whose predictions for every session change at each update."""
    def start(self, model, held_in, c, seed):
        self.pre_macs, self.steps = 0, 0

    def adapt(self, s):
        self.steps += 1
        return 7

    def predict(self, s):
        return (s.y * (1 - 0.1 * self.steps) + s.offset).astype(np.float32)

    def memory(self):
        return 3


def proxy_checks():
    rng = np.random.default_rng(11)
    build = lambda name, n: SimpleNamespace(name=name, y=rng.normal(size=(n, 2)).astype(np.float32), score=rng.random(n) < 0.7,
                                            offset=(0.3 * rng.normal(size=(n, 2))).astype(np.float32))
    hi, ho = [build('a', 400), build('b', 500)], [build('c', 300), build('d', 300)]
    ys = dict(mean=np.zeros(2, np.float32), std=np.ones(2, np.float32))
    full = hi[1].score
    drop = np.flatnonzero(full)[:25]
    reduced = copy.copy(hi[1])
    reduced.score = full.copy()
    reduced.score[drop] = False
    with patch.object(engine, 'DEVICE', 'cpu'):
        base = engine.stream(Shared(), None, hi, ho, None, 0, ys)
        method = seg.Scored(Shared(), reduced, full, ys)
        out = engine.stream(method, None, [hi[0], reduced], ho, None, 0, ys)
    R, B = np.asarray(out['R']), np.asarray(base['R'])
    assert R.shape == (3, 4) and np.array_equal(R[:, [0, 2, 3]], B[:, [0, 2, 3]])
    assert np.array_equal(method.column, B[:, 1]) and (R[:, 1] != B[:, 1]).all()
    assert out['adapt_macs'] == [7, 7] and out['memory'] == [3, 3] and out['start_macs'] == 0 and method.steps == 2
    assert hi[1].score is full and full[drop].all() and int(reduced.score.sum()) == int(full.sum()) - 25
    return dict(rows=R.shape[0], column_shift=float(np.abs(R[:, 1] - B[:, 1]).max()))


def record_checks(root):
    names, k, j = ['S0', 'S1', 'S2'], 2, 1
    S = np.array([[.6, .5, .3], [.6, .5, .4]])
    R = S + np.array([[5e-7, -.01, 0], [0, -.02, -5e-7]])
    column = (S[:, j] + 4e-7).tolist()
    result = dict(R=R.tolist(), names=names, held_in=k)
    sel = dict(hdc=dict(lam=1.0), gradient=dict(replay=dict(lr=.1, epochs=1)))
    source = root / 'study' / 'stream' / 'h1' / 'full' / 'hdc_s101.json'
    data.write_json(source, dict(R=S.tolist(), names=names, held_in=k))
    with patch.object(seg, 'STUDY', root / 'study'), patch.object(ld, 'ROOT', root):
        out = seg.compare(result, column, j, 'hdc', 101, sel)
        assert out['column'] == dict(with_duplicates=column, without_duplicates=R[:, j].tolist(), stored=S[:, j].tolist())
        assert abs(out['max_abs_deviation'] - 5e-7) < 1e-12 and abs(out['max_abs_deviation_column'] - 4e-7) < 1e-12
        assert out['tolerance'] == 1e-6 and out['stored_stream']['sha256'] == cs.file_sha(source)
        for side, value in [('with_duplicates', .55 + 2e-7), ('without_duplicates', .54), ('stored', .55)]:
            assert abs(out['acc_held_in'][side] - value) < 1e-12
        for side, value in [('with_duplicates', (1.5 - 1e-7) / 3), ('without_duplicates', (1.48 - 5e-7) / 3), ('stored', .5)]:
            assert abs(out['acc'][side] - value) < 1e-12
        shifted = dict(result, R=(R + np.array([[0, 0, 2e-6], [0, 0, 0]])).tolist())
        rejects(lambda: seg.compare(shifted, column, j, 'hdc', 101, sel))
        rejects(lambda: seg.compare(result, (S[:, j] + 2e-6).tolist(), j, 'hdc', 101, sel))
        rejects(lambda: seg.compare(dict(result, names=['S0', 'S1', 'S9']), column, j, 'hdc', 101, sel))
        rejects(lambda: seg.compare(result, column[:1], j, 'hdc', 101, sel))
        data.write_json(root / 'study' / 'stream' / 'h1' / 'full' / 'replay_s101.json',
                        dict(R=S.tolist(), names=names, held_in=k, config=dict(lr=.1, epochs=1)))
        assert seg.compare(shifted, column, j, 'replay', 101, sel)['tolerance'] == 1e-4
        rejects(lambda: seg.compare(shifted, column, j, 'replay', 101, dict(sel, gradient=dict(replay=dict(lr=.2, epochs=1)))))
    return dict(accepted=2, mismatches_rejected=5)


def summary_checks(root):
    fields = dict(session='S1', excluded_bins=105, excluded_index=list(range(300, 405)),
                  scored_bins=dict(with_duplicates=4700, without_duplicates=4595))
    for seed, shift in [(101, -.002), (113, .004)]:
        sides = lambda value: dict(with_duplicates=value, without_duplicates=value + shift)
        data.write_json(root / 'exclude' / f'hdc_s{seed}.json',
                        dict(seed=seed, tolerance=1e-6, max_abs_deviation=seed * 1e-9, max_abs_deviation_column=0.0, **fields,
                             column=dict(with_duplicates=[.5, .6], without_duplicates=[.5 + shift, .6 + shift]),
                             acc_held_in=sides(.66), acc=sides(.48)))
    data.write_json(root / 'exclude' / 'hdc_shared_s101.json', dict(seed=101, session='other'))
    with contextlib.redirect_stdout(io.StringIO()):
        report = seg.summary(root, methods=('hdc', 'frozen'), seeds=(101, 113))
        assert not seg.summary(root, methods=('hdc',), seeds=(101, 113, 127))['complete']
        assert seg.summary(root, methods=('hdc',), seeds=(101, 113))['complete']
    row = report['methods']['hdc']
    assert not report['complete'] and list(report['methods']) == ['hdc'] and row['seeds'] == [101, 113]
    assert report['session'] == 'S1' and report['excluded_bins'] == 105 and report['max_abs_deviation'] == 113 * 1e-9
    assert report['max_abs_deviation_column'] == 0.0 and all(report[key] == value for key, value in fields.items())
    assert np.allclose(row['column']['with_duplicates'], [.5, .6], rtol=0, atol=1e-12)
    assert np.allclose(row['column']['without_duplicates'], [.501, .601], rtol=0, atol=1e-12)
    assert list(report['records_sha256']) == ['exclude/hdc_s101.json', 'exclude/hdc_s113.json']
    for key, value in [('column_final', .6), ('acc_held_in', .66), ('acc', .48)]:
        assert abs(row[key]['with_duplicates'] - value) < 1e-12 and abs(row[key]['without_duplicates'] - value - .001) < 1e-12
        assert abs(row[key]['mean_difference'] - .001) < 1e-12 and abs(row[key]['max_abs_difference'] - .004) < 1e-12
    first = json.loads((root / 'exclude' / 'hdc_s101.json').read_text())
    for change in [dict(session='S2'), dict(excluded_index=list(range(301, 406)))]:
        data.write_json(root / 'exclude' / 'hdc_s127.json', dict(first, seed=127, **change))
        with contextlib.redirect_stdout(io.StringIO()):
            rejects(lambda: seg.summary(root, methods=('hdc',), seeds=(101, 113, 127)))
    return dict(methods=1, seeds=2)


def shard_checks():
    assert seg.parse_shard('0/1') == (0, 1) and seg.parse_shard('2/3') == (2, 3)
    for text in ['3/3', '-1/2', '1/0']:
        rejects(lambda: seg.parse_shard(text), argparse.ArgumentTypeError)
    for text in ['1', 'a/b', '1/2/3']:
        rejects(lambda: seg.parse_shard(text), ValueError)
    jobs = [(seed, name) for seed in (101, 113, 127) for name in seg.METHODS]
    for n in (1, 2, 3, 5):
        parts = [jobs[i::n] for i in range(n)]
        assert sorted(sum(parts, [])) == sorted(jobs) and sum(len(part) for part in parts) == len(jobs)
    assert len(seg.METHODS) == len(set(seg.METHODS)) == 14 and set(ld.METHODS) <= set(seg.METHODS)
    return dict(jobs=len(jobs))


if __name__ == '__main__':
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix='overlap_segments_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        report = dict(match=match_checks(), segments=segment_checks(), proxy=proxy_checks(),
                      records=record_checks(root / 'records'), summary=summary_checks(root / 'summary'),
                      shards=shard_checks())
    print(json.dumps(report, indent=2))
