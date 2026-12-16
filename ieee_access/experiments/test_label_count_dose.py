"""CPU fixtures for the count restriction of labels, the engine rows it selects, the full-share guard and the summary."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import stats
import label_count_dose as lc
import label_dose as ld
from label_dose import cs, data, engine, run
from model import Backbone, Config

SEL = dict(hdc=dict(source='state', dimension=8, scale=1.0, lam=1000.0), linear=dict(lam=30.0),
           gradient={name: dict(lr=1e-3, epochs=1) for name in ld.GRADIENT})
SMALL = dict(channels=5, outputs=2, hidden=4, rank=2, refine_width=8, dropout=0.0, window=32, stride=8, batch=4)
NAMES, HELD_IN = ['a', 'b', 'c', 'd', 'e'], 2
BINS = {0.25: [13, 14, 12], 0.5: [26, 28, 24], 1.0: [52, 55, 49]}
VALUES = {101: .31, 113: .35, 127: .33, 131: .36, 137: .30}
DROP = dict(zip(lc.SHARES, (.1, .05, 0.0)))


def rejects(call, error=AssertionError):
    try:
        call()
    except error:
        return
    raise AssertionError('Mismatched fixture was accepted')


def files(lengths=(700, 1300), seed=7, channels=5, outputs=2):
    """Recordings whose evaluation mask comes in separated runs, as on m1."""
    rng = np.random.default_rng(seed)
    out = []
    for n in lengths:
        mask = np.zeros(n, bool)
        for start in range(40, n - 45, 150):
            mask[start:start + 45] = True
        out.append(dict(x=rng.poisson(2.0, (n, channels)).astype(np.float32),
                        y=rng.normal(size=(n, outputs)).astype(np.float32), mask=mask))
    return out


def session(rs, c):
    ys = dict(mean=np.zeros(2, np.float32), std=np.ones(2, np.float32))
    return engine.Session('fixture', data.held_out_split(rs), 'adapt', c, ys)


def prepared(task, c, inner=False, prefix=data.PREFIX):
    """One held-in and two held-out sessions in the layout of run.prepare."""
    part = data.held_in_split(files())
    ys = engine.target_stats([part])
    held_out = [('b', files((900, 1100), 8)), ('c', files((600, 1000), 9))]
    return ([engine.Session('a', part, 'train', c, ys)],
            [engine.Session(name, data.held_out_split(rs, prefix=prefix), 'adapt', c, ys) for name, rs in held_out], ys)


def identity(name, seed=101):
    return dict(task='m1', method=name, variant='full', seed=seed, rng_seed=seed, config=ld.config(name, SEL),
                selection_sha256='selection', checkpoint_sha256=f'checkpoint {seed}', runner_sha256='count',
                implementation_sha256={'engine.py': 'engine', 'label_dose.py': 'dose'},
                software_versions=dict(python='fixture'), data_manifest_sha256='manifest')


def labels_record(ident, result, inputs, **fields):
    """Record of the labels design at the half-session fraction with the identity of a count record."""
    return dict(result, **dict(ident, runner_sha256='dose', implementation_sha256={'engine.py': 'engine'}),
                design='labels', fraction=data.PREFIX, input_identity=inputs, **fields)


def test_count_keeps_the_first_labeled_bins():
    rs, c = files(), Config(channels=5, outputs=2)
    raw = np.concatenate([r['x'] for r in rs])
    main = session(rs, c)
    index = np.flatnonzero(main.fit)
    assert main.fit_end == 1000 and len(index) == 315 and index[-1] < main.fit_end and (np.diff(index) > 1).sum() == 6
    for share, n in zip(lc.SHARES, (79, 158, 315)):
        s = session(rs, c)
        held = dict(vars(s))
        assert lc.keep(s, share) is s and int(s.fit.sum()) == n == int(round(share * len(index)))
        assert np.array_equal(np.flatnonzero(s.fit), index[:n]) and s.fit.dtype == main.fit.dtype
        assert s.fit_end == main.fit_end and np.array_equal(held['fit'], main.fit)
        assert all(getattr(s, key) is held[key] for key in ['x', 'y', 'yz', 'score', 'prior', 'name'])
        assert all(np.array_equal(getattr(s, key), getattr(main, key)) for key in ['x', 'y', 'yz', 'score'])
        assert all(np.array_equal(s.prior[key], engine.prior_of(raw[:main.fit_end])[key]) for key in ['mean', 'std'])
        assert np.array_equal(s.fit, main.fit) == (share == 1.0) and not s.score[:main.fit_end + data.GAP].any()


def test_count_is_the_rounded_share_of_the_labeled_bins():
    rng = np.random.default_rng(3)
    for total, counts in [(520, (130, 260, 520)), (523, (131, 262, 523)), (517, (129, 258, 517)), (1, (0, 0, 1)), (0, (0, 0, 0))]:
        fit = np.zeros(4000, bool)
        fit[rng.choice(1700, total, replace=False)] = True
        for share, n in zip(lc.SHARES, counts):
            s = lc.keep(SimpleNamespace(fit=fit.copy(), fit_end=1700), share)
            assert int(s.fit.sum()) == n == int(round(share * total)) and s.fit_end == 1700
            assert np.array_equal(np.flatnonzero(s.fit), np.flatnonzero(fit)[:n])
    rejects(lambda: lc.keep(SimpleNamespace(fit=np.ones(10, bool), fit_end=5), 0.5))


def test_engine_rows_keep_the_prefix_and_follow_the_count():
    rs, c = files(), Config(**SMALL)
    with patch.object(engine, 'DEVICE', 'cpu'):
        torch.manual_seed(17)
        model = Backbone(c).eval()
        macs = engine.backbone_macs(model)
        main = session(rs, c)
        grid = engine.windows([main], c, limit=main.fit_end)
        kept = []
        for share in lc.SHARES:
            s = lc.keep(session(rs, c), share)
            labeled = int(s.fit.sum())
            w = engine.windows([s], c, limit=s.fit_end)
            assert len(w['x']) == main.fit_end and int(w['m'].sum()) == labeled
            assert torch.equal(w['x'], grid['x']) and torch.equal(w['y'], grid['y'])
            assert set(w['starts'].tolist()) <= set(grid['starts'].tolist())
            assert torch.equal(w['starts'], grid['starts']) == (share == 1.0)
            closed = ld.EfficientPriorMethod('hdc', dimension=8, lam=1000.0)
            closed.start(model, [], c, 101)
            closed.adapt(s)
            solved = closed.solver_records[-1]
            assert solved['N'] == labeled and solved['prefix_bins'] == main.fit_end
            assert solved['lambda_effective'] == 1000.0 * labeled / 1000
            readout = engine.ReadoutMethod('readout', epochs=1, lr=1e-3, tag=True)
            readout.start(model, [], c, 101)
            assert readout.adapt(s) == main.fit_end * macs['encode'] + labeled * 3 * macs['head']
            kept.append(len(w['starts']))
    assert 0 < kept[0] < kept[1] < kept[2]


def test_sessions_are_those_of_the_labels_design():
    c = Config(channels=5, outputs=2)
    with patch.object(run, 'prepare', prepared):
        base = ld.sessions('m1', c, 'labels', data.PREFIX)
        totals, stored = [int(s.fit.sum()) for s in base[1]], cs.input_identity(*base)
        for share in lc.SHARES:
            (hi, ho, ys), labeled = lc.sessions('m1', c, share)
            found = cs.input_identity(hi, ho, ys)
            assert labeled == [dict(name=s.name, end=s.fit_end, bins=int(round(share * total)), labeled_prefix_bins=total)
                               for s, total in zip(base[1], totals)]
            assert [int(s.fit.sum()) for s in ho] == [row['bins'] for row in labeled] and min(totals) > 100
            assert (found == stored) == (share == 1.0) and found['sessions'][:1] == stored['sessions'][:1]
            for row, ref in zip(found['sessions'][1:], stored['sessions'][1:]):
                assert all(row[key] == ref[key] for key in ['name', 'fit_end'])
                assert all(row['arrays_sha256'][key] == ref['arrays_sha256'][key] for key in ['x', 'y', 'yz', 'score'])
            assert found['held_in'] == 1 and found['target_statistics_sha256'] == stored['target_statistics_sha256']


def test_identity_is_that_of_the_labels_design_with_both_files():
    with tempfile.TemporaryDirectory(prefix='label_count_dose_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        data.write_json(root / 'mjcs' / 'results' / 'provenance' / 'manifest_m1.json', [])
        (root / 'full_s101.pt').write_bytes(b'TEST ONLY checkpoint bytes')
        stored = lambda task, variant, seed: root / f'{variant}_s{seed}.pt'
        with patch.object(ld, 'ROOT', root), patch.object(cs, 'checkpoint_path', stored):
            base, ident = ld.identity('m1', 'hdc', 101, SEL, 'selection'), lc.identity('m1', 'hdc', 101, SEL, 'selection')
    assert list(ident) == list(base) and ident['runner_sha256'] == cs.file_sha(lc.__file__) != base['runner_sha256']
    assert base['runner_sha256'] == cs.file_sha(ld.__file__) and 'label_dose.py' not in base['implementation_sha256']
    assert ident['implementation_sha256'] == {**base['implementation_sha256'], 'label_dose.py': cs.file_sha(ld.__file__)}
    assert all(ident[key] == base[key] for key in base if key not in ('runner_sha256', 'implementation_sha256'))


def test_full_share_must_reproduce_the_labels_record():
    c = Config(**SMALL)
    with tempfile.TemporaryDirectory(prefix='label_count_dose_TEST_ONLY_') as temp, contextlib.ExitStack() as stack:
        root = Path(temp).resolve()
        swaps = [(engine, 'DEVICE', 'cpu'), (run, 'prepare', prepared), (ld, 'ROOT', root), (lc, 'LABELS', root / 'labels')]
        for target, key, value in swaps:
            stack.enter_context(patch.object(target, key, value))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        torch.manual_seed(17)
        model = Backbone(c).eval()
        for name in ('hdc', 'full_tag'):
            ident, source = identity(name), root / 'labels' / 'm1' / f'{name}_p0.5_s101.json'
            hi, ho, ys = ld.sessions('m1', c, 'labels', data.PREFIX)
            engine.seed_all(101)
            result = engine.stream(ld.make(name, SEL), model, hi, ho, c, 101, ys)
            stored = labels_record(ident, result, cs.input_identity(hi, ho, ys))
            data.write_json(source, stored)
            full, labeled = lc.sessions('m1', c, 1.0)
            run_full = lambda out: lc.stream_record(1.0, ident, labeled, SEL, c, model, full, cs.input_identity(*full), root / out)
            record, path = run_full('out')
            assert path == root / 'out' / 'stream' / 'm1' / f'{name}_c1.0_s101.json' and record == json.loads(path.read_text())
            assert record['labels_design'] == dict(source=f'labels/m1/{name}_p0.5_s101.json', sha256=cs.file_sha(source),
                                                   max_abs_difference=0.0, tolerance=ld.tolerance(name))
            assert record['R'] == result['R'] and record['summary'] == engine.summarize(record)
            assert all(record[key] == value for key, value in ident.items())
            assert (record['design'], record['share'], record['labeled']) == (lc.DESIGN, 1.0, labeled)
            assert run_full('out') == (record, path)
            half, fewer = lc.sessions('m1', c, 0.5)
            run_half = lambda rows: lc.stream_record(0.5, ident, rows, SEL, c, model, half, cs.input_identity(*half), root / 'out')
            part, other = run_half(fewer)
            assert other == path.with_name(f'{name}_c0.5_s101.json') and 'labels_design' not in part
            assert part['R'][0] == record['R'][0] and part['R'][-1][0] == record['R'][-1][0]
            assert all(a != b for a, b in zip(part['R'][-1][1:], record['R'][-1][1:]))
            assert [row['bins'] for row in part['labeled']] == [int(s.fit.sum()) for s in half[1]]
            rejects(lambda: run_half(labeled), ValueError)
            assert lc.reference(record, record) == record['labels_design']
            for change in [dict(checkpoint_sha256='other'), dict(input_identity=cs.input_identity(*half)), dict(fraction=0.25),
                           dict(design='duration'), dict(runner_sha256='edited'), dict(implementation_sha256={'engine.py': 'other'}),
                           dict(names=['a', 'b', 'x']), dict(held_in=2), dict(config={})]:
                data.write_json(source, dict(stored, **change))
                rejects(lambda: lc.reference(record, record))
            data.write_json(source, dict(stored, R=(np.asarray(result['R']) + 2 * ld.tolerance(name)).tolist()))
            assert lc.reference(record, record)['max_abs_difference'] > ld.tolerance(name)
            rejects(lambda: run_full('refused'))
            assert not (root / 'refused').exists()
            data.write_json(source, dict(stored, R=(np.asarray(result['R']) + 0.5 * ld.tolerance(name)).tolist()))
            assert 0 < run_full('close')[0]['labels_design']['max_abs_difference'] <= ld.tolerance(name)


def fixture(root, skip=()):
    """Count records of every method, share and seed with their labels-design and frozen references."""
    labeled = lambda share: [dict(name=name, end=100, bins=n, labeled_prefix_bins=total)
                             for name, n, total in zip(NAMES[HELD_IN:], BINS[share], BINS[1.0])]
    matrix = lambda final: [[.5] * len(NAMES)] * (len(NAMES) - HELD_IN) + [final]
    with patch.object(ld, 'ROOT', root), patch.object(lc, 'LABELS', root / 'labels'):
        for seed, value in VALUES.items():
            data.write_json(root / 'study' / 'm1' / 'full' / f'frozen_s{seed}.json', dict(
                seed=seed, names=NAMES, held_in=HELD_IN, R=matrix([.8, .7, value + .2, value, value - .2]),
                summary=dict(acc_held_out=value)))
            for i, name in enumerate(ld.METHODS):
                for share in lc.SHARES:
                    mean = value - DROP[share] + .01 * i
                    record = dict(identity(name, seed), design=lc.DESIGN, share=share, input_identity=dict(held_in=HELD_IN),
                                  names=NAMES, held_in=HELD_IN, R=matrix([.8, .7, mean + .1, mean, mean - .1]),
                                  summary=dict(acc_held_out=mean), labeled=labeled(share))
                    if share == 1.0:
                        stored = labels_record(identity(name, seed), dict(names=NAMES, held_in=HELD_IN), record['input_identity'],
                                               R=(np.asarray(record['R']) + seed * 1e-9).tolist())
                        data.write_json(root / 'labels' / 'm1' / f'{name}_p0.5_s{seed}.json', stored)
                        record['labels_design'] = lc.reference(record, record)
                    if (name, share, seed) not in skip:
                        data.write_json(root / 'out' / 'stream' / 'm1' / f'{name}_c{share}_s{seed}.json', record)


def summarize(root):
    with patch.object(ld, 'ROOT', root), patch.object(lc, 'LABELS', root / 'labels'), patch.object(lc, 'FROZEN', root / 'study'), \
            contextlib.redirect_stdout(io.StringIO()):
        return lc.summary(root / 'out')


def test_summary_means_and_references():
    x = np.asarray(list(VALUES.values()))
    half = stats.t.ppf(0.975, 4) * x.std(ddof=1) / np.sqrt(5)
    with tempfile.TemporaryDirectory(prefix='label_count_dose_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        fixture(root)
        report = summarize(root)
        assert report == json.loads((root / 'out' / 'summary.json').read_text()) and report['complete']
        assert report['seeds'] == run.ABLATION_SEEDS == list(VALUES) and report['shares'] == list(lc.SHARES)
        assert report['metric'] == 'acc_held_out' and list(report['tasks']) == ['m1']
        task = report['tasks']['m1']
        assert task['sessions'] == NAMES[HELD_IN:] and task['labeled_prefix_bins'] == BINS[1.0]
        assert list(task['methods']) == list(ld.METHODS)
        for i, name in enumerate(ld.METHODS):
            rows = task['methods'][name]
            assert [row['share'] for row in rows] == list(lc.SHARES) and all(row['n'] == 5 and row['seeds'] == list(VALUES) for row in rows)
            for row in rows:
                mean = x.mean() - DROP[row['share']] + .01 * i
                assert abs(row['mean'] - mean) < 1e-12 and abs(row['half_width'] - half) < 1e-12
                assert np.allclose(row['ci95'], [mean - half, mean + half], rtol=0, atol=1e-12)
                assert np.allclose(row['sessions'], [mean + .1, mean, mean - .1], rtol=0, atol=1e-12)
                assert abs(np.mean(row['sessions']) - row['mean']) < 1e-12 and row['labeled'] == BINS[row['share']]
            check = task['validation']['methods'][name]
            assert check['seeds'] == list(VALUES) and check['tolerance'] == ld.tolerance(name)
            assert abs(check['max_abs_difference'] - 137e-9) < 1e-12
        assert task['validation']['passed'] and task['validation']['share'] == 1.0
        frozen = task['frozen']
        assert frozen['n'] == 5 and abs(frozen['mean'] - x.mean()) < 1e-12 and abs(frozen['half_width'] - half) < 1e-12
        assert np.allclose(frozen['sessions'], [x.mean() + .2, x.mean(), x.mean() - .2], rtol=0, atol=1e-12)
        assert list(frozen['sources_sha256']) == [f'study/m1/full/frozen_s{seed}.json' for seed in VALUES]
        assert len(report['records_sha256']) == 90 and 'stream/m1/hdc_c0.25_s101.json' in report['records_sha256']
        assert all(cs.file_sha(root / 'out' / key) == value for key, value in report['records_sha256'].items())


def test_summary_refuses_incomplete_or_deviating_records():
    with tempfile.TemporaryDirectory(prefix='label_count_dose_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        fixture(root, skip=[('replay', 0.5, 137), ('hdc', 1.0, 101)])
        report = summarize(root)
        task = report['tasks']['m1']
        assert not report['complete'] and not task['validation']['passed'] and len(report['records_sha256']) == 88
        assert task['methods']['replay'][1]['seeds'] == list(VALUES)[:4] and task['methods']['replay'][0]['n'] == 5
        assert task['validation']['methods']['hdc']['seeds'] == list(VALUES)[1:]
        path, source = root / 'out' / 'stream' / 'm1' / 'hdc_c1.0_s113.json', root / 'labels' / 'm1' / 'hdc_p0.5_s113.json'
        record, stored = json.loads(path.read_text()), json.loads(source.read_text())
        changes = [(source, dict(stored, R=(np.asarray(stored['R']) + 2e-6).tolist())), (source, dict(stored, R=stored['R'][::-1])),
                   (path, {key: value for key, value in record.items() if key != 'labels_design'}),
                   (path, dict(record, labeled=record['labeled'][::-1])), (path, dict(record, names=NAMES[::-1])),
                   (root / 'study' / 'm1' / 'full' / 'frozen_s113.json', dict(seed=113, names=NAMES[::-1], held_in=HELD_IN))]
        for target, value in changes:
            kept = target.read_text()
            data.write_json(target, value)
            rejects(lambda: summarize(root))
            target.write_text(kept)
        assert summarize(root) == report


if __name__ == '__main__':
    torch.set_num_threads(4)
    for name, check in sorted(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)
