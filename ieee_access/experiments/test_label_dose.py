"""CPU fixtures for the label-dose masks, the engine rows they select, and the record guards."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from scipy import stats
import label_dose as ld
from label_dose import cs, data, engine, run
from model import Backbone, Config


def rejects(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('Mismatched fixture was accepted')


def files(lengths=(700, 1300), channels=5, outputs=2):
    rng = np.random.default_rng(7)
    return [dict(x=rng.poisson(2.0, (n, channels)).astype(np.float32),
                 y=rng.normal(size=(n, outputs)).astype(np.float32), mask=rng.random(n) < 0.8) for n in lengths]


def session(rs, c, prefix=data.PREFIX):
    ys = dict(mean=np.zeros(2, np.float32), std=np.ones(2, np.float32))
    return engine.Session('fixture', data.held_out_split(rs, prefix=prefix), 'adapt', c, ys)


def mask_checks():
    rs, c = files(), Config(channels=5, outputs=2)
    x = np.concatenate([r['x'] for r in rs])
    main = session(rs, c)
    assert main.fit_end == len(x) // 2 and main.fit.sum() < main.fit_end
    for fraction in run.DOSES:
        end = int(round(len(x) * fraction))
        s = ld.restrict(session(rs, c), fraction)
        assert s.fit_end == end and not s.fit[end:].any()
        assert np.array_equal(s.fit[:end], main.fit[:end]) and s.fit.sum() == main.fit[:end].sum()
        assert all(np.array_equal(s.prior[key], main.prior[key]) for key in ['mean', 'std'])
        assert np.array_equal(s.x, main.x) and np.array_equal(s.score, main.score)
        d = ld.fixed_suffix(session(rs, c, prefix=fraction))
        shortened = engine.prior_of(x[:end])
        assert d.fit_end == end and np.array_equal(d.fit, s.fit) and np.array_equal(d.score, main.score)
        assert all(np.array_equal(d.prior[key], shortened[key]) for key in ['mean', 'std'])
        assert np.array_equal(d.x, main.x) == (fraction == data.PREFIX)
    half = ld.restrict(session(rs, c), data.PREFIX)
    assert half.fit_end == main.fit_end and np.array_equal(half.fit, main.fit)
    rejects(lambda: ld.restrict(session(rs, c), 0.75))
    assert not main.score[:main.fit_end + data.GAP].any()
    return dict(fractions=run.DOSES, session_bins=len(x), labeled_bins=[int(main.fit[:int(round(len(x) * f))].sum()) for f in run.DOSES])


def engine_checks():
    rs = files()
    c = Config(channels=5, outputs=2, hidden=4, rank=2, refine_width=8, dropout=0.0, window=32, stride=8, batch=4)
    rows = []
    with patch.object(engine, 'DEVICE', 'cpu'):
        torch.manual_seed(17)
        model = Backbone(c).eval()
        macs = engine.backbone_macs(model)
        for fraction in run.DOSES:
            s = ld.restrict(session(rs, c), fraction)
            end, labeled = s.fit_end, int(s.fit.sum())
            w = engine.windows([s], c, limit=s.fit_end)
            assert len(w['x']) == end and int(w['m'].sum()) == labeled
            assert int(w['starts'].max()) + c.window == end
            closed = ld.EfficientPriorMethod('hdc', dimension=8, lam=1000.0)
            closed.start(model, [], c, 101)
            closed.adapt(s)
            solved = closed.solver_records[-1]
            assert solved['N'] == labeled and solved['prefix_bins'] == end
            assert solved['lambda_effective'] == 1000.0 * labeled / 1000
            readout = engine.ReadoutMethod('readout', epochs=1, lr=1e-3, tag=True)
            readout.start(model, [], c, 101)
            assert readout.adapt(s) == end * macs['encode'] + labeled * 3 * macs['head']
            rows.append(dict(fraction=fraction, end=end, labeled=labeled, windows=len(w['starts'])))
    assert rows[0]['labeled'] < rows[1]['labeled'] < rows[2]['labeled']
    return rows


def method_checks():
    sel = dict(hdc=dict(source='state', dimension=8, scale=1.0, lam=1000.0), linear=dict(lam=30.0),
               closed_zero=dict(lam=1.0), hdc_zero=dict(lam=10.0), hdc_shared=dict(lam=3000.0),
               gradient={name: dict(lr=1e-3, epochs=1) for name in ld.GRADIENT})
    sel['gradient']['ewc']['ewc'] = 100.0
    for name in ld.PRIOR:
        made = ld.make(name, sel)
        assert isinstance(made, ld.EfficientPriorMethod) and ld.tolerance(name) == 1e-6
        assert made.kind == ('linear' if name.startswith('closed') else 'bound' if name == 'hdc_bound' else 'hdc')
    assert ld.make('hdc_shared', sel).shared and ld.make('hdc_shared', sel).lam == 3000.0
    assert ld.make('hdc', sel).lam == 1000.0 and not ld.make('hdc', sel).shared
    assert not ld.make('closed_zero', sel).center and ld.make('closed_linear', sel).center
    assert isinstance(ld.make('readout_tag', sel), engine.ReadoutMethod) and ld.make('readout_tag', sel).tag
    assert isinstance(ld.make('full_tag', sel), engine.GradientMethod) and ld.make('full_tag', sel).tag
    assert ld.make('replay', sel).replay == 1 and ld.make('ewc', sel).ewc == 100.0
    assert isinstance(ld.make('frozen', sel), engine.FrozenMethod) and ld.config('frozen', sel) == {}
    assert all(ld.tolerance(name) == 1e-4 for name in ld.GRADIENT) and ld.tolerance('frozen') == 1e-6
    assert set(ld.METHODS) <= set(ld.PRIOR) | set(ld.GRADIENT)
    return dict(closed_form=len(ld.PRIOR), gradient=len(ld.GRADIENT))


def record_checks(root):
    ident = dict(task='m2', method='hdc', seed=101, variant='full', config=dict(lam=1.0), checkpoint_sha256='digest',
                 runner_sha256='runner', software_versions=dict(python='fixture'))
    stored = dict(task='m2', method='hdc', seed=101, dose=run.DOSES, acc_held_out=[.2, .3, .4], acc=[.4, .5, .6])
    source = root / 'study' / 'dose' / 'm2' / 'hdc_s101.json'
    data.write_json(source, stored)
    main = root / 'study' / 'stream' / 'm2' / 'full' / 'hdc_s101.json'
    data.write_json(main, dict(summary=dict(acc_held_out=.4 + 2e-7, acc=.6)))
    out = root / 'out'

    def rows(value, design='duration', **extra):
        path = out / 'stream' / design / 'm2' / 'hdc_p0.25_s101.json'
        data.write_json(path, dict(summary=dict(acc_held_out=value, acc=.5, adapt_macs=1.0), **extra))
        return [(json.loads(path.read_text()), path)]

    with patch.object(ld, 'STUDY', root / 'study'), patch.object(ld, 'ROOT', root):
        checked = ld.aggregate('duration', [0.25], ident, rows(.3 + 5e-7), out)
        assert checked == json.loads((out / 'duration' / 'm2' / 'hdc_s101.json').read_text())
        assert checked['acc_held_out'] == stored['acc_held_out'] and checked['dose'] == run.DOSES
        assert checked['source_result'] == 'study/dose/m2/hdc_s101.json' and checked['source_sha256'] == cs.file_sha(source)
        assert checked['config'] == ident['config'] and checked['checkpoint_sha256'] == 'digest'
        assert checked['reproduction']['dose'] == [0.25] and 0 < checked['reproduction']['max_abs_difference'] <= 1e-6
        assert 1e-7 < checked['main_summary']['max_abs_difference'] < 3e-7 and checked['main_summary']['sha256'] == cs.file_sha(main)
        rejects(lambda: ld.aggregate('duration', [0.25], ident, rows(.3 + 5e-6), out))
        assert 'reproduction' not in ld.aggregate('duration', [0.25], ident, [], out)
        data.write_json(source, dict(stored, config=dict(lam=2.0)))
        rejects(lambda: ld.aggregate('duration', [0.25], ident, [], out))
        data.write_json(source, dict(stored, checkpoint_sha256='other'))
        rejects(lambda: ld.aggregate('duration', [0.25], ident, [], out))
        data.write_json(source, dict(stored, acc_held_out=[.2, .3, .4 + 5e-6]))
        rejects(lambda: ld.aggregate('duration', [0.25], ident, [], out))
        computed = ld.aggregate('labels', [0.25], ident, rows(.3, 'labels'), out)
        assert computed == json.loads((out / 'labels' / 'm2' / 'hdc_s101.json').read_text())
        assert computed['dose'] == [0.25] and computed['acc_held_out'] == [.3] and 'source_result' not in computed
        assert computed['design'] == 'labels' and computed['config'] == ident['config'] and 'main_stream' not in computed
        assert list(computed['stream_records_sha256']) == ['stream/labels/m2/hdc_p0.25_s101.json']
        half = ld.aggregate('labels', [0.25], ident, rows(.3, 'labels', main_stream=dict(max_abs_difference=0.0)), out)
        assert half['main_stream'] == dict(max_abs_difference=0.0)
        result = dict(R=[[.5, .25], [.5, .5]], names=['a', 'b'], held_in=1)
        data.write_json(main, dict(result, R=[[.5, .25], [.5, .5 + 2e-7]]))
        sel = dict(hdc=dict(lam=1.0))
        check = ld.main_stream('m2', 'hdc', 101, result, sel)
        assert 1e-7 < check['max_abs_difference'] < 3e-7 and check['tolerance'] == 1e-6
        data.write_json(main, dict(result, names=['a', 'c']))
        rejects(lambda: ld.main_stream('m2', 'hdc', 101, result, sel))
        data.write_json(main, dict(result, config=dict(kind='hdc', lam=2.0)))
        rejects(lambda: ld.main_stream('m2', 'hdc', 101, result, sel))
    return dict(referenced=1, mismatches_rejected=6)


def summary_checks(root):
    values = {101: .31, 113: .35, 127: .33, 131: .36, 137: .30}
    for design in ld.DESIGNS:
        for seed, value in values.items():
            data.write_json(root / design / 'm2' / f'hdc_s{seed}.json',
                            dict(task='m2', method='hdc', seed=seed, dose=run.DOSES, acc_held_out=[value - .1, value - .05, value]))
    data.write_json(root / 'labels' / 'm2' / 'replay_s101.json',
                    dict(task='m2', method='replay', seed=101, dose=[0.25], acc_held_out=[.4]))
    with contextlib.redirect_stdout(io.StringIO()):
        report = ld.summary(root)
    assert report == json.loads((root / 'summary.json').read_text()) and not report['complete']
    x = np.asarray(list(values.values()))
    half = stats.t.ppf(0.975, 4) * x.std(ddof=1) / np.sqrt(5)
    for design in ld.DESIGNS:
        rows = report['designs'][design]['m2']['hdc']
        assert [row['fraction'] for row in rows] == run.DOSES and all(row['n'] == 5 for row in rows)
        assert abs(rows[-1]['mean'] - x.mean()) < 1e-12 and abs(rows[0]['mean'] - (x.mean() - .1)) < 1e-12
        assert np.allclose(rows[-1]['ci95'], [x.mean() - half, x.mean() + half], rtol=0, atol=1e-12)
        assert abs(rows[-1]['half_width'] - half) < 1e-12
    single = report['designs']['labels']['m2']['replay']
    assert single == [dict(fraction=0.25, n=1, seeds=[101], mean=.4, half_width=None, ci95=None)]
    assert 'replay' not in report['designs']['duration']['m2']
    return dict(cells=len(ld.DESIGNS) * len(run.DOSES) + 1, half_width=float(half))


if __name__ == '__main__':
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix='label_dose_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        report = dict(masks=mask_checks(), engine=engine_checks(), methods=method_checks(),
                      records=record_checks(root / 'records'), summary=summary_checks(root / 'summary'))
    print(json.dumps(report, indent=2))
