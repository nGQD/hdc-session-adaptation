"""CPU checks of the matched-length slicing on the cached recordings, and of the plan hash, the selection rules and the records."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import matched_selection as ms
import numpy as np
import torch
import analyze_revision as ar
from model import Backbone, Config

br, engine = ms.br, ms.engine


def toy(n, mask=None, seed=0):
    rng = np.random.default_rng(seed)
    return dict(x=rng.normal(size=(n, 3)).astype(np.float32), y=rng.normal(size=(n, 2)).astype(np.float32),
                mask=np.ones(n, bool) if mask is None else mask)


def rejects(call, error=ValueError):
    try:
        call()
    except error:
        return
    raise AssertionError('invalid input was accepted')


def slice_checks():
    part, c = toy(20000), Config(channels=3, outputs=2)
    ys = dict(mean=np.zeros(2, np.float32), std=np.ones(2, np.float32))
    for length in (4902, 3442, 3805, 1001):
        prefix = int(round(0.5 * length))
        for start in ms.nominal(len(part['x']), length):
            s = ms.cut(part, start, length)
            assert s['fit_end'] == prefix and len(s['x']) == len(s['score']) == length
            assert np.array_equal(s['x'], part['x'][start:start + length])
            assert s['adapt'][:prefix].all() and not s['adapt'][prefix:].any()
            assert not s['score'][:prefix + 256].any() and s['score'][prefix + 256:].all()
            assert int(np.flatnonzero(s['score'])[0]) == prefix + ms.data.GAP
    assert [ms.cut(part, 0, n)['fit_end'] for n in (3805, 4902, 3442)] == [1902, 2451, 1721]
    # A session built from a slice starts at its first bin and takes its prior from the slice prefix only.
    start, length = 7000, 3805
    s = engine.Session('toy', ms.cut(part, start, length), 'adapt', c, ys)
    inside = part['x'][start:start + 1902].astype(np.float64)
    assert np.allclose(s.prior['mean'], inside.mean(0)) and np.allclose(s.prior['std'], np.maximum(inside.std(0), 0.01))
    assert np.allclose(s.x[0], (part['x'][start] - s.prior['mean']) / s.prior['std'], atol=1e-6)
    outside = dict(part, x=part['x'].copy())
    outside['x'][:start] += 5
    outside['x'][start + length:] -= 5
    assert np.array_equal(engine.Session('toy', ms.cut(outside, start, length), 'adapt', c, ys).x, s.x)
    return dict(lengths=4, prefix=[1902, 2451, 1721], gap=ms.data.GAP)


def window_checks():
    assert ms.nominal(19178, 4902) == [0, 7138, 14276] and ms.nominal(14226, 3805) == [0, 5210, 10421]
    assert ms.nominal(100, 100) == [0, 0, 0]
    expected, starts = dict(h1=4902, m1=3442, m2=3805), {}
    for task in ms.TASKS:
        design = ms.layout(task)
        length = design['length']
        assert length == expected[task] == ms.matched_length(task)[0]
        assert len(design['slices']) == 6 and [r['window'] for r in design['slices']] == [0, 1, 2, 0, 1, 2]
        for row in design['slices']:
            assert row['start'] - row['shift'] == [0, (row['bins'] - length) // 2, row['bins'] - length][row['window']]
            assert row['shift'] == 0 and row['start'] + length <= row['bins']
            assert row['prefix'] == int(round(0.5 * length)) and row['suffix_start'] == row['prefix'] + 256
            assert min(row['prefix_labels'], row['suffix_labels']) >= ms.FLOOR
        starts[task] = [r['start'] for r in design['slices']]
    assert starts['m2'] == [0, 8880, 17761, 0, 5210, 10421]
    # The median of an even number of sessions is the mean of the two middle values, rounded half up.
    medians = {}
    for bins in ([2517, 3045, 4564, 5277], [5277, 2517, 4564, 3045], [1, 2], [3, 9, 4], [10, 20, 30, 41], [7]):
        rows = [dict(session=f'{i}', x=np.zeros((n, 1))) for i, n in enumerate(bins)]
        with patch.object(ms.data, 'load', lambda task, split, rows=rows: rows):
            medians[str(bins)] = ms.matched_length('toy')[0]
    assert list(medians.values()) == [3805, 3805, 2, 4, 25, 7]
    return dict(lengths=expected, starts=starts, medians=medians)


def shift_checks():
    length = 1000
    assert ms.place(toy(4000), 123, length)[1] == 0
    # Labels begin at bin 700: the prefixes at shifts 0 and 256 hold 0 and 56 of them, the one at 512 holds 312.
    mask = np.zeros(4000, bool)
    mask[700:] = True
    part = toy(4000, mask)
    s, shift = ms.place(part, 0, length)
    assert shift == 512 and s['fit_end'] == 500 and int(s['adapt'].sum()) == 312 and int(s['score'].sum()) == 244
    assert np.array_equal(s['x'], part['x'][512:1512])
    # A gap in the labels empties the suffix at shifts 0 and 256.
    mask = np.ones(4000, bool)
    mask[756:1300] = False
    s, shift = ms.place(toy(4000, mask), 0, length)
    assert shift == 512 and int(s['adapt'].sum()) == 244 and int(s['score'].sum()) == 212
    # 99 labels in the prefix are not enough, 100 are.
    mask = np.zeros(4000, bool)
    mask[401:500] = mask[756:] = True
    assert ms.place(toy(4000, mask), 0, length)[1] == 512
    mask[400] = True
    assert ms.place(toy(4000, mask), 0, length)[1] == 0
    # No admissible slice, and a last window that cannot move forward.
    rejects(lambda: ms.place(toy(4000, np.zeros(4000, bool)), 0, length))
    mask = np.ones(4000, bool)
    mask[3000:3450] = False
    rejects(lambda: ms.place(toy(4000, mask), 3000, length))
    mask = np.zeros(4000, bool)
    mask[700:] = True
    with patch.object(ms, 'pseudo_parts', lambda task: [('a', toy(4000, mask)), ('b', toy(4000))]), \
            patch.object(ms, 'matched_length', lambda task: (length, [length])):
        rows = ms.layout('toy')['slices']
    assert [(r['start'], r['shift']) for r in rows] == [(512, 512), (1500, 0), (3000, 0), (0, 0), (1500, 0), (3000, 0)]
    assert rows[0]['prefix_labels'] == 312 and rows[0]['suffix_labels'] == 244
    return dict(recorded_shift=rows[0]['shift'], step=ms.STEP, floor=ms.FLOOR)


def plan_checks():
    first, second = ms.plan_payload(), ms.plan_payload()
    assert ms.fingerprint(first) == ms.fingerprint(second) == ms.fingerprint(json.loads(json.dumps(first)))
    sizes = {m: len(g) for m, g in first['grids'].items()}
    assert sizes == dict(hdc=96, closed_linear=6, closed_zero=5, hdc_zero=5, hdc_shared=6, finetune_full=30,
                         finetune_readout=30, replay=30, full_tag=30, readout_tag=30, last_tag=30, ewc=25,
                         linear_gf=11, relu_matched=11, wf_zeroshot=8, wf_oracle=8, wf_continual=8)
    # The grids are those logged by the primary search, in its order.
    for task in ms.TASKS:
        logged = json.loads((ms.study.OUT / 'selection' / f'{task}.json').read_text())
        for kind in (*ms.SOLVER, *ms.GRADIENT):
            rows = [{k: v for k, v in r.items() if k not in ('kind', 'acc')} for r in logged['log'] if r['kind'] == kind]
            parent = logged['gradient']['finetune_full'] if kind == 'ewc' else None
            if kind != 'hdc_bound':
                assert rows == [ms.effective(kind, r, parent) if parent else r for r in first['grids'][kind]], (task, kind)
        for kind in ms.CONTROLS:
            stored = json.loads((ms.fc.OUT / 'selection' / f'{task}_{kind}.json').read_text())
            assert stored['lambda_grid'] == [r['lam'] for r in first['grids'][kind]]
        stored = json.loads((ms.study.OUT / 'selection' / f'wf_{task}.json').read_text())
        assert all(stored['grid'] == [r['lam'] for r in first['grids'][m]] for m in ms.WF)
    with tempfile.TemporaryDirectory(prefix='matched_selection_TEST_ONLY_') as temp, patch.object(ms, 'OUT', Path(temp)):
        rejects(ms.load_plan, SystemExit)
        stored = ms.write_plan()
        assert stored == ms.write_plan() == ms.load_plan() and stored['sha256'] == ms.fingerprint(first)
        changed = json.loads(json.dumps(stored))
        changed['tasks']['m2']['length'] += 1
        (Path(temp) / 'plan.json').write_text(json.dumps(changed))
        rejects(ms.load_plan, SystemExit)
        rejects(ms.write_plan, SystemExit)
        (Path(temp) / 'plan.json').write_text(json.dumps(stored))
        with patch.object(ms, 'FLOOR', 101):
            rejects(ms.load_plan, SystemExit)
        assert ms.load_plan() == stored and not list(Path(temp).rglob('*.tmp'))
    return dict(sha256=ms.fingerprint(first), grid_sizes=sizes)


def fill(tbl, method, configs, score, stage=1):
    for cell in ms.cells(method):
        for i, config in enumerate(configs):
            tbl.setdefault(cell, {}).setdefault(method, {})[br.candidate_id(config)] = dict(
                config=config, stage=stage, acc=score(i, config, cell))


def selection_checks():
    plan, tbl = dict(grids=ms.grids()), {}
    assert ms.candidates(tbl, plan, 'hdc_zero', 1) is None and ms.stage1(tbl, plan, 'hdc') is None
    # Rows 5 and 40 tie for the maximum: the first one wins.
    hdc = plan['grids']['hdc']
    fill(tbl, 'hdc', hdc, lambda i, config, cell: 0.5 + 0.01 * cell[1] if i in (5, 40) else 0.1 + 0.001 * i)
    rows, winner = ms.stage1(tbl, plan, 'hdc')
    assert winner['config'] == hdc[5] and winner['id'] == br.candidate_id(hdc[5]) and len(rows) == 96
    assert np.isclose(winner['mean'], 0.51) and np.isclose(winner['se'], np.std([0.5, 0.51, 0.52] * 3, ddof=1) / 3)
    assert ms.candidates(tbl, plan, 'hdc_zero', 1) == [{**hdc[5], **g} for g in plan['grids']['hdc_zero']]
    assert ms.candidates(tbl, plan, 'hdc_shared', 1) == [{**hdc[5], **g} for g in plan['grids']['hdc_shared']]
    assert ms.candidates(tbl, plan, 'relu_matched', 1) == [dict(dimension=hdc[5]['dimension'], **g) for g in plan['grids']['relu_matched']]
    assert ms.candidates(tbl, plan, 'linear_gf', 1) == plan['grids']['linear_gf']
    # One missing run keeps a method open; one nonfinite run removes its configuration.
    full = plan['grids']['finetune_full']
    top = full.index(dict(lr=1e-5, epochs=40))
    fill(tbl, 'finetune_full', full, lambda i, config, cell: 0.9 if i == 3 else 0.6 if i == top else 0.2)
    held = tbl[11, 0]['finetune_full'].pop(br.candidate_id(full[7]))
    assert ms.stage1(tbl, plan, 'finetune_full') is None and ms.candidates(tbl, plan, 'ewc', 1) is None
    tbl[11, 0]['finetune_full'][br.candidate_id(full[7])] = held
    tbl[23, 2]['finetune_full'][br.candidate_id(full[3])]['acc'] = None
    rows, winner = ms.stage1(tbl, plan, 'finetune_full')
    assert winner['config'] == full[top] and not rows[3]['valid'] and rows[3]['mean'] is None
    # EWC takes its epochs from the stage-1 winner of full fine-tuning, as run.select does.
    assert ms.candidates(tbl, plan, 'ewc', 1) == [dict(lr=l, epochs=40, ewc=w) for l in ms.study.LRS for w in ms.study.EWC_WEIGHTS]
    # Stage 2 is the boundary rule around the stage-1 winner; a tie keeps that winner.
    second = ms.candidates(tbl, plan, 'finetune_full', 2)
    assert second == [r['config'] for r in br.candidates('finetune_full', full[top])] and second[0] == full[top]
    assert second[1:] == [dict(lr=1e-5, epochs=80), dict(lr=1e-6, epochs=40), dict(lr=1e-6, epochs=80),
                          dict(lr=3e-6, epochs=40), dict(lr=3e-6, epochs=80)]
    assert ms.rank(tbl, 'finetune_full', second) is None
    fill(tbl, 'finetune_full', second[1:], lambda i, config, cell: 0.6 if i == 2 else 0.3, stage=2)
    assert ms.best(ms.rank(tbl, 'finetune_full', second))['config'] == full[top]
    fill(tbl, 'finetune_full', second[4:5], lambda i, config, cell: 0.61, stage=2)
    assert ms.best(ms.rank(tbl, 'finetune_full', second))['config'] == dict(lr=3e-6, epochs=40)
    interior = dict(lr=1e-4, epochs=5)
    assert [r['config'] for r in br.candidates('replay', interior)] == [interior]
    rejects(lambda: ms.best([dict(valid=False, mean=None)]), RuntimeError)
    # Wiener filter penalties are ranked over the three windows only.
    fill(tbl, 'wf_oracle', plan['grids']['wf_oracle'], lambda i, config, cell: -abs(i - 4))
    assert ms.cells('wf_oracle') == [(None, 0), (None, 1), (None, 2)] and len(ms.cells('hdc')) == 9
    assert ms.stage1(tbl, plan, 'wf_oracle')[1]['config'] == plan['grids']['wf_oracle'][4]
    return dict(stage2_candidates=len(second), cells=len(ms.cells('hdc')))


def shard_checks():
    """Shards of a task hand the follower grids over through the stored records; fixed scores stand in for the runs."""
    plan, done, naps = dict(ms.plan_payload(), sha256='p'), [], []

    def fake(task, plan, env, stage, jobs):
        for seed, w in dict.fromkeys(j[:2] for j in jobs):
            path = ms.cell_path(task, w, seed)
            rec = ms.open_cell(path, dict(task=task, seed=seed, window=w, plan_sha256=plan['sha256']))
            for _, _, method, config in [j for j in jobs if j[:2] == (seed, w)]:
                key = br.candidate_id(config)
                done.append((seed, w, method, key))
                ms.add(rec, env, method, config, stage, dict(acc=int(key, 16) % 997 / 997, final_scores=[0.0]), 0.0)
            ms.write(path, rec)

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 1:
            ms.inner('m2', 1, (1, 3), list, 0)
            ms.inner('m2', 1, (2, 3), list, 0)

    own, follower = 96 + 6 + 5 + 6 * 30 + 11, 5 + 6 + 25 + 11
    with tempfile.TemporaryDirectory(prefix='matched_selection_TEST_ONLY_') as temp, patch.object(ms, 'OUT', Path(temp)), \
            patch.object(ms, 'load_plan', lambda: plan), patch.object(ms, 'environment', lambda plan: dict(python='3')), \
            patch.object(ms, 'run_cells', fake), patch.object(ms.time, 'sleep', nap), contextlib.redirect_stdout(io.StringIO()):
        # A shard alone runs the grids of its seeds; the follower grids need the parent runs of every seed.
        ms.inner('m2', 1, (0, 3), list, 0)
        assert len(done) == 3 * own + 72 and not naps and ms.candidates(ms.table('m2', plan), plan, 'ewc', 1) is None
        rejects(lambda: ms.select('m2'), SystemExit)
        # While it waits the other shards finish their grids; it then goes on with its follower grids.
        ms.inner('m2', 1, (0, 3), list, 600)
        assert naps == [20] and len(done) == 9 * own + 72 + 6 * follower
        rejects(lambda: ms.select('m2'), SystemExit)
        ms.inner('m2', 1, (1, 3), list, 600)
        assert naps == [20] and len(done) == len(set(done)) == 9 * (own + follower) + 72
        assert all(ms.stage1(ms.table('m2', plan), plan, m) is not None for m in plan['grids'])
        # Stage 2 needs the selection file that lists its configurations.
        rejects(lambda: ms.inner('m2', 2, (0, 3), list, 0), SystemExit)
        first = ms.select('m2')
        for shard in range(3):
            ms.inner('m2', 2, (shard, 3), list, 0)
        sel = ms.select('m2')
        assert sel['complete'] and not sel['pending'] and len(done) == len(set(done))
        assert ms.selection('m2', plan) == json.loads(json.dumps(sel))
        assert all(r['mean'] is not None for m in ms.GRADIENT for r in sel['methods'][m]['stage2'])
        assert {m: sel['methods'][m]['stage1_winner'] for m in sel['methods']} == {m: first['methods'][m]['stage1_winner'] for m in first['methods']}
        assert all(sel['methods'][m]['selected']['config'].items() >= {
            k: sel['methods'][p]['selected']['config'][k] for k in keys}.items() for m, (p, keys) in ms.FOLLOWS.items() if m != 'ewc')
        cell = ms.cell_path('m2', 0, 11)
        cell.write_text(cell.read_text() + ' ')
        rejects(lambda: ms.selection('m2', plan), SystemExit)
    return dict(runs=len(done), naps=naps, stage2_pending=first['pending'], changed=sorted(m for m, c in sel['changed'].items() if c))


def configuration_checks():
    for task in ms.TASKS:
        sel = ms.primary(task)
        for method in ('closed_linear', 'closed_zero', 'hdc', 'hdc_zero', 'hdc_bound'):
            assert dict(**ms.SOLVER[method], **ms.configuration(sel, method)) == ms.ecf.method_config(sel, method)
        assert dict(**ms.SOLVER['hdc_shared'], **ms.configuration(sel, 'hdc_shared')) == dict(
            kind='hdc', shared=True, **{**sel['hdc'], **sel['hdc_shared']})
        assert ms.configuration(sel, 'relu_matched') == dict(dimension=sel['hdc']['dimension'], **sel['controls']['relu_matched'])
        assert ms.configuration(sel, 'wf_oracle') == dict(lam=sel['wf']['oracle']) and ms.configuration(sel, 'frozen') == {}
        assert all(ms.configuration(sel, m) == sel['gradient'][m] for m in ms.GRADIENT)
    built = {m: ms.build(m, dict(lr=1e-3, epochs=2)) for m in ms.GRADIENT if m != 'ewc'}
    assert [type(built[m]) for m in ms.READOUT] == [ms.Readout] * 3
    assert [(built[m].scope, built[m].tag) for m in ms.READOUT] == [('readout', False), ('readout', True), ('last', True)]
    assert [(built[m].mode, built[m].replay, built[m].tag) for m in ('finetune_full', 'replay', 'full_tag')] == [
        ('full', 0, False), ('full', 1, False), ('full', 0, True)]
    assert type(ms.build('ewc', dict(lr=1e-3, epochs=2, ewc=100.0))) is br.CachedInitialFisher
    shared = ms.build('hdc_shared', dict(source='state', dimension=8, scale=1.0, lam=3.0))
    assert type(shared) is ms.Closed and shared.shared and shared.center and shared.kind == 'hdc' and shared.source == 'state'
    assert not ms.build('closed_zero', dict(lam=1.0)).center and ms.build('hdc_bound', dict(dimension=8)).kind == 'bound'
    assert ms.build('wf_continual', dict(lam=0.1)).mode == 'continual'
    return dict(tasks=len(ms.TASKS), methods=len(ms.MAIN) + len(ms.FALCON) + len(ms.CONTROLS))


def record_checks():
    config, short = dict(source='state', dimension=1024, scale=1.0, lam=300.0), dict(lr=1e-5, epochs=1)
    with tempfile.TemporaryDirectory(prefix='matched_selection_TEST_ONLY_') as temp, patch.object(ms, 'OUT', Path(temp)):
        head = dict(task='m2', seed=11, rng_seed=11, window=0, checkpoint_sha256='c', plan_sha256='p', length=3805,
                    held_in=2, names=['a', 'b', 'c', 'd'], slices=[dict(session='c', window=0, start=0, shift=0)])
        path = ms.cell_path('m2', 0, 11)
        assert path == Path(temp) / 'inner' / 'm2' / 'w0_s11.json' and ms.cell_path('m2', 1, None).name == 'w1_wf.json'
        rec = ms.open_cell(path, head)
        env = dict(python='3', runner_sha256='r')
        ms.add(rec, env, 'hdc', config, 1, dict(acc=np.float64(0.5), final_scores=[np.float32(0.25), 0.75]), 0.1)
        ms.add(rec, env, 'finetune_full', short, 1, dict(acc=float('nan'), final_scores=[float('nan'), 0.1]), 0.2)
        ms.add(rec, dict(env, runner_sha256='s'), 'finetune_full', dict(short, epochs=2), 2, dict(acc=0.3, final_scores=[0.2, 0.4]), 0.3)
        ms.write(path, rec)
        again = ms.open_cell(path, head)
        assert again == rec == json.loads(path.read_text()) and list(again)[:len(head)] == list(head)
        assert again['runs']['hdc'][br.candidate_id(config)] == dict(
            config=config, stage=1, acc=0.5, scores=[0.25, 0.75], seconds=0.1, environment=0)
        assert again['runs']['finetune_full'][br.candidate_id(short)] == dict(
            config=short, stage=1, acc=None, scores=[None, 0.1], seconds=0.2, environment=0)
        assert again['runs']['finetune_full'][br.candidate_id(dict(short, epochs=2))]['environment'] == 1
        assert len(again['environments']) == 2 and ms.table('m2', dict(sha256='p')) == {(11, 0): again['runs']}
        rejects(lambda: ms.open_cell(path, dict(head, checkpoint_sha256='other')), RuntimeError)
        rejects(lambda: ms.open_cell(path, dict(head, slices=[])), RuntimeError)
        rejects(lambda: ms.table('m2', dict(sha256='q')), RuntimeError)
        assert not list(Path(temp).rglob('*.tmp'))
    return dict(runs=3, environments=2)


def stream_checks():
    """Stored-feature methods against the engine on a toy model, on the CPU."""
    device, engine.DEVICE = engine.DEVICE, 'cpu'
    try:
        torch.manual_seed(5)
        c = Config(channels=3, outputs=2, hidden=4, rank=2, refine_width=8, dropout=0.0)
        model = Backbone(c).eval()
        held = ms.data.held_in_split([toy(3000, seed=1)])
        ys = engine.target_stats([held])
        hi = [engine.Session('a', held, 'train', c, ys)]
        ho = [engine.Session(n, ms.cut(toy(4000, seed=s), start, 1000), 'adapt', c, ys) for n, s, start in (('b', 2, 0), ('c', 3, 1500))]
        # 500 fitting rows: the expanded head (641 columns) takes the dual solve, the linear head (129) the primal one.
        hdc = dict(source='state', dimension=256, scale=1.0, lam=1000.0)
        ms.STORE.update(ms.features(model, c, 11, hi + ho))
        assert set(ms.STORE) == {'a', 'b', 'c'} and ms.STORE['b'].shape == (1000, 128 + model.features)
        native = dict(hdc=engine.PriorMethod('hdc', **hdc), closed_linear=engine.PriorMethod('linear', lam=100.0),
                      closed_zero=engine.PriorMethod('linear', center=False, lam=1.0),
                      hdc_zero=engine.PriorMethod('hdc', center=False, **hdc),
                      hdc_shared=engine.PriorMethod('hdc', shared=True, **hdc), hdc_bound=engine.PriorMethod('bound', **hdc))
        gaps = {}
        for name, method in native.items():
            config = dict(lam=method.lam) if method.kind == 'linear' else hdc
            a = engine.stream(method, model, hi, ho, c, 11, ys)
            solver = ms.build(name, config)
            b = engine.stream(solver, model, hi, ho, c, 11, ys)
            gaps[name] = float(np.abs(np.array(a['R']) - np.array(b['R'])).max())
            assert gaps[name] < 1e-6 and a['adapt_macs'] == b['adapt_macs'] and a['memory'] == b['memory'], name
            assert len(solver.retained) == 2 and all(r > m for r, m in zip(solver.retained, b['memory']))
            assert {r['solver'] for r in solver.solver_records} == {
                'native_primal_shared' if name == 'hdc_shared' else 'primal' if method.kind == 'linear' else 'dual'}
            assert np.allclose(br.final_score(ms.build(name, config), model, hi, ho, c, 11, ys)['final_scores'], b['R'][-1], atol=1e-12)
        for name in ms.READOUT:
            config = dict(lr=1e-3, epochs=2)
            engine.seed_all(11)
            a = br.final_score(ms.study.GRADIENT[name](config), model, hi, ho, c, 11, ys)
            engine.seed_all(11)
            b = br.final_score(ms.build(name, config), model, hi, ho, c, 11, ys)
            assert a['final_scores'] == b['final_scores'] and a['adapt_macs'] == b['adapt_macs'], name
        # The feature folder of the controls reproduces the closed-form scores through feature_controls.
        with tempfile.TemporaryDirectory(prefix='matched_selection_TEST_ONLY_') as temp:
            folder = Path(temp) / 'features'
            ms.control_folder(folder, model, engine.backbone_macs(model), hi, ho, ys, 'toy')
            for kind, config, size in (('closed_linear', dict(lam=100.0), None), ('hdc', hdc, 256)):
                grid = ms.control_grid('m2', 11, kind, [0.1, config['lam']], 'inner', size, folder)
                score = br.final_score(ms.build(kind, config), model, hi, ho, c, 11, ys)
                gaps['folder_' + kind] = float(np.abs(np.array(grid[1]['R'][-1]) - score['final_scores']).max())
                assert gaps['folder_' + kind] < 2e-5 and grid[1]['configuration']['lam'] == config['lam']
                assert grid[1]['configuration']['dimension'] == (size or ms.primary('m2')['hdc']['dimension'])
            ridge = ms.control_grid('m2', 11, 'relu_matched', [10.0, 1000.0], 'inner', 8, folder)
            assert [r['head_width'] for r in ridge] == [129 + 16] * 2 and ridge[0]['configuration']['relu_width'] == 16
            assert ridge[0]['names'] == ['a', 'b', 'c'] and ridge[0]['held_in'] == 1
    finally:
        engine.DEVICE = device
        ms.STORE.clear()
    return gaps


def manifest_checks():
    """Copied primary records and a manifest form a study root accepted by the stored overlay check."""
    with tempfile.TemporaryDirectory(prefix='matched_selection_TEST_ONLY_') as temp, patch.object(ms, 'OUT', Path(temp)):
        ms.write(Path(temp) / 'plan.json', dict(sha256='p'))
        names = (*ms.MAIN, *ms.FALCON, *ms.CONTROLS)
        for task in ms.TASKS:
            ms.write(Path(temp) / 'selection' / f'{task}.json', dict(complete=task != 'm2', changed={m: False for m in names}))
            for method in names:
                for seed in ms.study.FINAL_SEEDS:
                    src, dst, raw = ms.places(task, method, seed)
                    assert src.is_file() and (raw is None) == (method in ms.CONTROLS)
                    if task != 'm2':
                        ms.duplicate(src, dst)
        assert not ms.manifest()
        rejects(lambda: ar.verify_overlay(Path(temp)), AssertionError)
        ms.write(Path(temp) / 'selection' / 'm2.json', dict(complete=True, changed={m: False for m in names}))
        for method in names:
            for seed in ms.study.FINAL_SEEDS:
                ms.duplicate(*ms.places('m2', method, seed)[:2])
        assert ms.manifest()
        stored = ar.verify_overlay(Path(temp))
        assert len(stored['records']) == 3 * (1 + 20 * 10) and len(stored['controls']) == 3 * 2 * 10
        assert {r['origin'] for r in stored['records']} == {'selected', 'copied'}
        # Records of a changed method must stem from their raw stream record and carry the selected configuration.
        lam = json.loads(ms.places('m2', 'linear_gf', 101)[0].read_text())['configuration']['lam']
        config = json.loads(ms.places('m2', 'finetune_readout', 101)[0].read_text())['config']
        for seed in ms.study.FINAL_SEEDS:
            src, dst, raw = ms.places('m2', 'finetune_readout', seed)
            ms.duplicate(src, raw)
            ms.write(dst, dict(json.loads(src.read_text()), source_sha256=ms.digest(raw)))
        marked = dict(complete=True, changed={m: m in ('linear_gf', 'finetune_readout') for m in names})
        for penalty, epochs, accepted in ((10 * lam, config['epochs'], False), (lam, config['epochs'] + 1, False), (lam, config['epochs'], True)):
            ms.write(Path(temp) / 'selection' / 'm2.json', dict(
                marked, controls=dict(linear_gf=dict(lam=penalty)), gradient=dict(finetune_readout=dict(config, epochs=epochs))))
            if not accepted:
                rejects(ms.manifest, AssertionError)
        assert ms.manifest() and {r['origin'] for r in ar.verify_overlay(Path(temp))['records']} == {'selected', 'copied', 'rerun'}
        raw = ms.places('m2', 'finetune_readout', 101)[2]
        raw.write_text(raw.read_text() + ' ')
        rejects(ms.manifest, AssertionError)
        ms.duplicate(ms.places('m2', 'finetune_readout', 101)[0], raw)
        assert ms.manifest()
        target = ms.places('h1', 'hdc', 101)[1]
        target.write_text(target.read_text() + ' ')
        rejects(ms.manifest, AssertionError)
        rejects(lambda: ar.verify_overlay(Path(temp)), AssertionError)
        assert not list(Path(temp).rglob('*.tmp'))
    return dict(records=len(stored['records']), controls=len(stored['controls']))


if __name__ == '__main__':
    torch.set_num_threads(4)
    report = dict(slices=slice_checks(), windows=window_checks(), shift=shift_checks(), plan=plan_checks(),
                  selection=selection_checks(), shards=shard_checks(), configuration=configuration_checks(), record=record_checks(),
                  stream=stream_checks(), manifest=manifest_checks())
    print(json.dumps(report, indent=2))
