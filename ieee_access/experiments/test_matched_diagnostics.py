"""CPU checks that the matched diagnostics read the matched selection and stream records and leave session_diagnostics as imported."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import matched_diagnostics as md
import session_diagnostics as sd

engine, data, br = sd.engine, sd.data, sd.br
SWAPPED = ('SELECT', 'STREAM', 'TASKS', 'STAGES', 'FIXED', 'identity', 'check')
SEL = dict(hdc=dict(source='state', dimension=8, scale=1.0, lam=1000.0), linear=dict(lam=30.0),
           gradient=dict(readout_tag=dict(lr=1e-3, epochs=2), full_tag=dict(lr=1e-4, epochs=1)), confirmation=dict(complete=True))
STORED = dict(frozen=None, hdc=SEL['hdc'], closed_linear=SEL['linear'], readout_tag=SEL['gradient']['readout_tag'],
              full_tag=SEL['gradient']['full_tag'])
SEEDS = [101, 113]


def rejects(call, error=ValueError):
    try:
        call()
    except error:
        return
    raise AssertionError('Mismatched fixture was accepted')


def untouched():
    """session_diagnostics executed again from its file, as an import outside the wrapper."""
    spec = importlib.util.spec_from_file_location('session_diagnostics_untouched', sd.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(seed):
    """Sessions with targets and score masks, and predictions for the held-out ones."""
    rng = np.random.default_rng(seed)
    make = lambda name, n: SimpleNamespace(name=name, y=rng.normal(size=(n, 2)).astype(np.float32), score=rng.random(n) < 0.6)
    hi, ho = [make('a', 300)], [make('b', 400), make('c', 500)]
    pred = {s.name: s.y + 0.5 * rng.normal(size=s.y.shape).astype(np.float32) for s in ho}
    return SimpleNamespace(task='m2', seed=seed, hi=hi, ho=ho, sel=SEL, fits={}), pred


def stream(root, name, seed, shift=0.0, fields=()):
    """Stream record of the matched layout whose final held-out scores are those of the fixture predictions plus shift."""
    ctx, pred = context(seed)
    final = [0.5] + [engine.r2(s.y, pred[s.name], s.score) + shift for s in ctx.ho]
    record = dict(seed=seed, names=['a', 'b', 'c'], held_in=1, R=[[0.5, 0.1, 0.1], [0.5, final[1], 0.1], final])
    if STORED[name] is not None:
        record['config'] = STORED[name]
    path = root / 'stream' / 'm2' / 'full' / f'{name}_s{seed}.json'
    data.write_json(path, dict(record, **dict(fields)))
    return path


def fixture(root):
    data.write_json(root / 'selection' / 'm2.json', SEL)
    data.write_json(root / 'primary' / 'm2.json', dict(SEL, linear=dict(lam=3.0)))
    data.write_json(root / 'study' / 'provenance' / 'manifest_m2.json', [])
    for seed in SEEDS:
        (root / 'study' / 'checkpoints' / 'm2' / 'outer').mkdir(parents=True, exist_ok=True)
        (root / 'study' / 'checkpoints' / 'm2' / 'outer' / f'full_s{seed}.pt').write_bytes(b'TEST ONLY checkpoint %d' % seed)
        for name in STORED:
            stream(root, name, seed)


@contextlib.contextmanager
def roots(root):
    """Temporary selection, stream and study roots on the CPU."""
    with contextlib.ExitStack() as stack:
        for target, key, value in [(engine, 'DEVICE', 'cpu'), (sd.original, 'OUT', root / 'study'), (sd, 'SELECT', root / 'primary'),
                                   (md, 'SELECT', root / 'selection'), (md, 'STREAM', root / 'stream')]:
            stack.enter_context(patch.object(target, key, value))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        yield


def test_roots_follow_the_wrapper_only_inside_a_run():
    plain, held = untouched(), {key: getattr(sd, key) for key in SWAPPED + ('OUT', 'configuration')}
    results = md.HERE / 'results'
    assert md.HERE == sd.HERE and md.OUT == results / 'matched_diagnostics' != sd.OUT == plain.OUT
    assert md.SELECT == results / 'matched_selection' / 'selection' != sd.SELECT == plain.SELECT
    assert md.STREAM == results / 'matched_selection' / 'stream' != sd.STREAM == plain.STREAM
    assert (sd.TASKS, sd.STAGES, sd.FIXED, sd.SEEDS) == (plain.TASKS, plain.STAGES, plain.FIXED, plain.SEEDS)
    assert (md.IDENTITY, md.CHECK, md.CONFIGURATION) == (sd.identity, sd.check, sd.configuration)
    assert all(getattr(sd, key).__code__ == getattr(plain, key).__code__ for key in ['identity', 'check', 'configuration'])
    for tasks in (None, ['m2']):
        with md.matched(tasks) as module:
            assert module is sd and sd.SELECT == md.SELECT and sd.STREAM == md.STREAM and sd.OUT == plain.OUT
            assert sd.TASKS == (tasks or plain.TASKS) and sd.STAGES == dict(fit=plain.STAGES['fit'])
            assert sd.FIXED == [*plain.FIXED, 'selection_file', 'stream_root']
            assert sd.identity is md.identity and sd.check is md.check and sd.configuration is held['configuration']
            assert (plain.SELECT, plain.STREAM, plain.TASKS) == (held['SELECT'], held['STREAM'], held['TASKS'])
        assert all(getattr(sd, key) is value for key, value in held.items())

    def failing():
        with md.matched():
            raise ValueError('inside')
    rejects(failing)
    assert all(getattr(sd, key) is value for key, value in held.items())


def test_identity_names_the_matched_selection_and_both_files():
    with tempfile.TemporaryDirectory(prefix='matched_diagnostics_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        fixture(root)
        with roots(root):
            base = sd.identity('m2', 101)
            with md.matched():
                assert sd.selection('m2') == (SEL, br.digest(root / 'selection' / 'm2.json'))
                ident = sd.identity('m2', 101)
                data.write_json(root / 'selection' / 'm1.json', dict(SEL, confirmation=dict(complete=False)))
                rejects(lambda: sd.selection('m1'))
                rejects(lambda: sd.selection('h1'), FileNotFoundError)
            assert sd.identity('m2', 101) == base and sd.selection('m2')[0]['linear'] == dict(lam=3.0)
            outside = md.identity('m2', 101)
            assert outside['selection_sha256'] == base['selection_sha256']
            assert outside['selection_file'] == os.path.relpath(root / 'primary' / 'm2.json', sd.ROOT)
            assert outside['stream_root'] == os.path.relpath(sd.STREAM, sd.ROOT) != ident['stream_root']
        assert base['selection_sha256'] == br.digest(root / 'primary' / 'm2.json') != ident['selection_sha256']
        assert ident['selection_sha256'] == br.digest(root / 'selection' / 'm2.json')
        assert ident['selection_file'] == os.path.relpath(root / 'selection' / 'm2.json', sd.ROOT)
        assert ident['stream_root'] == os.path.relpath(root / 'stream', sd.ROOT)
        assert ident['checkpoint_sha256'] == br.digest(root / 'study' / 'checkpoints' / 'm2' / 'outer' / 'full_s101.pt')
    assert base['runner_sha256'] == br.digest(sd.__file__) and ident['runner_sha256'] == br.digest(md.__file__) != base['runner_sha256']
    assert 'session_diagnostics.py' not in base['implementation_sha256']
    assert ident['implementation_sha256'] == {**base['implementation_sha256'], 'session_diagnostics.py': br.digest(sd.__file__)}
    assert list(ident) == [*base, 'selection_file', 'stream_root'] and ident['software_versions']['device'] == 'cpu'
    assert all(ident[key] == base[key] for key in base if key not in ('selection_sha256', 'runner_sha256', 'implementation_sha256'))


def test_check_stays_active_on_matched_stream_records():
    with tempfile.TemporaryDirectory(prefix='matched_diagnostics_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        fixture(root)
        ctx, pred = context(101)
        with roots(root), md.matched():
            for name in STORED:
                found = sd.check(ctx, name, pred)
                gradient = name in SEL['gradient']
                assert found == dict(max_abs_deviation=0.0, tolerance=1e-4 if gradient else 1e-6, within_tolerance=True,
                                     stream_record_sha256=br.digest(root / 'stream' / 'm2' / 'full' / f'{name}_s101.json'))
                assert sd.configuration is md.CONFIGURATION and ('kind' in sd.configuration(SEL, name)) == (name in sd.CLOSED)
                stream(root, name, 101, shift=5e-7 if not gradient else 5e-4)
                close = sd.check(ctx, name, pred)
                assert 0 < close['max_abs_deviation'] <= 1e-3 and close['within_tolerance'] == (not gradient)
                stream(root, name, 101, shift=2e-6 if not gradient else 2e-3)
                rejects(lambda: sd.check(ctx, name, pred), RuntimeError)
                for change in [dict(seed=113), dict(names=['a', 'b', 'x'])] + ([] if name == 'frozen' else [dict(config=dict(lam=1.0))]):
                    stream(root, name, 101, fields=change)
                    rejects(lambda: sd.check(ctx, name, pred))
                assert sd.configuration is md.CONFIGURATION
                stream(root, name, 101)
            stream(root, 'hdc', 101, fields=dict(config=dict(SEL['hdc'], kind='hdc')))
            rejects(lambda: sd.check(ctx, 'hdc', pred))
        with roots(root), patch.object(sd, 'STREAM', root / 'stream'):
            assert sd.check(ctx, 'hdc', pred)['max_abs_deviation'] == 0.0
            for name in sd.CLOSED:
                stream(root, name, 101)
                rejects(lambda: sd.check(ctx, name, pred))
            assert all(sd.check(ctx, name, pred)['within_tolerance'] for name in ['frozen', 'readout_tag', 'full_tag'])


def test_run_writes_records_and_summary_in_the_layout_of_the_diagnostics():
    loads = []

    def load(task, seed):
        loads.append(seed)
        return context(seed)[0]

    def fit(ctx):
        for name in sd.STAGES['fit']:
            ctx.fits[name] = SimpleNamespace(check=sd.check(ctx, name, context(ctx.seed)[1]))
        rows = {s.name: dict(r2=dict(prefix=ctx.seed / 1000, suffix=0.25, thirds=[0.1, 0.2, ctx.seed / 100])) for s in ctx.ho}
        return dict(date_source='fixture', sessions={s.name: dict(bins=len(s.y)) for s in ctx.ho},
                    methods={name: dict(sessions=rows) for name in sd.STAGES['fit']})

    with tempfile.TemporaryDirectory(prefix='matched_diagnostics_TEST_ONLY_') as temp:
        root = Path(temp).resolve()
        fixture(root)
        out = root / 'out'
        with roots(root), patch.object(sd, 'load', load), patch.object(sd, 'RUN', dict(fit=fit)), patch.object(sd, 'SEEDS', SEEDS):
            held = {key: getattr(sd, key) for key in SWAPPED}
            assert md.missing('m2', SEEDS) == [] and len(md.missing('m2', [127])) == len(STORED) == len(md.missing('m1', [101]))
            rejects(lambda: md.run(['m2'], [101, 127], out), SystemExit)
            assert not out.exists() and loads == []
            md.run(['m2'], SEEDS, out)
            assert md.summary(out) == ['m2'] and loads == SEEDS
            written = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())
            assert written == ['fit/m2_s101.json', 'fit/m2_s113.json', 'summary.json']
            records = [json.loads((out / 'fit' / f'm2_s{seed}.json').read_text()) for seed in SEEDS]
            report = json.loads((out / 'summary.json').read_text())
            md.run(['m2'], SEEDS, out)
            assert loads == SEEDS and all(getattr(sd, key) is value for key, value in held.items())
            selection = br.digest(root / 'selection' / 'm2.json')
            data.write_json(root / 'selection' / 'm2.json', dict(SEL, linear=dict(lam=3.0)))
            rejects(lambda: md.run(['m2'], SEEDS, out))
            data.write_json(root / 'selection' / 'm2.json', SEL)
            assert md.summary(out, ['m1']) == ['m1', 'm2'] and not json.loads((out / 'summary.json').read_text())['complete']
            assert md.summary(root / 'empty') == [] and not json.loads((root / 'empty' / 'summary.json').read_text())['complete']
        for seed, record in zip(SEEDS, records):
            assert (record['task'], record['seed'], record['stage']) == ('m2', seed, 'fit')
            assert record['runner_sha256'] == br.digest(md.__file__) and record['selection_sha256'] == selection
            assert record['implementation_sha256']['session_diagnostics.py'] == br.digest(sd.__file__)
            assert record['selection_file'] == os.path.relpath(root / 'selection' / 'm2.json', sd.ROOT)
            assert record['stream_root'] == os.path.relpath(root / 'stream', sd.ROOT)
            assert (record['held_in'], record['held_out'], list(record['methods'])) == (['a'], ['b', 'c'], list(STORED))
            assert record['configuration'] == dict(
                frozen={}, hdc=dict(kind='hdc', **SEL['hdc']), closed_linear=dict(kind='linear', lam=30.0),
                readout_tag=SEL['gradient']['readout_tag'], full_tag=SEL['gradient']['full_tag'])
            assert all(record['stream_check'][name] == dict(
                max_abs_deviation=0.0, tolerance=1e-4 if name in SEL['gradient'] else 1e-6, within_tolerance=True,
                stream_record_sha256=br.digest(root / 'stream' / 'm2' / 'full' / f'{name}_s{seed}.json')) for name in STORED)
        assert report['complete'] and report['outer_seeds'] == SEEDS
        assert list(report['tasks']) == ['m2'] and list(report['tasks']['m2']) == ['fit']
        assert list(report['records']) == ['fit/m2_s101.json', 'fit/m2_s113.json']
        fitted = report['tasks']['m2']['fit']
        assert fitted['seeds'] == SEEDS
        assert all(fitted[key] == records[0][key] for key in ['selection_sha256', 'runner_sha256', 'selection_file', 'stream_root'])
        assert fitted['stream_check']['hdc'] == dict(max_abs_deviation=0.0, within_tolerance=True)
        row = fitted['methods']['hdc']['sessions']['b']['r2']
        assert abs(row['prefix']['mean'] - 0.107) < 1e-12 and abs(row['thirds']['mean'][2] - 1.07) < 1e-12
        assert row['suffix'] == dict(mean=0.25, sd=0.0) and abs(row['prefix']['sd'] - np.std([0.101, 0.113], ddof=1)) < 1e-12


if __name__ == '__main__':
    for name, test in sorted(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
