"""Plain-assert checks of the session diagnostics helpers on small synthetic CPU fixtures."""
from datetime import date
import json

import numpy as np
import torch
import session_diagnostics as sd
from model import Backbone, Config

engine, data, ecf = sd.engine, sd.data, sd.ecf
engine.DEVICE = 'cpu'
GAP = 16


def partition_checks():
    rng = np.random.default_rng(0)
    sizes = [0, 1, 2, 3, 249, 250, 251, 500, 1003, 2383]
    for n in sizes:
        index = np.sort(rng.choice(6000, n, replace=False))
        parts, rows = sd.thirds(index), sd.blocks(index)
        assert len(parts) == 3 and np.array_equal(np.concatenate(parts), index)
        lengths = [len(p) for p in parts]
        assert max(lengths) - min(lengths) <= 1 and lengths == sorted(lengths, reverse=True)
        assert np.array_equal(np.concatenate(rows + [index[:0]]), index)
        assert len(rows) == -(-n // sd.BLOCK) and all(len(r) == sd.BLOCK for r in rows[:-1])
        assert all(0 < len(r) <= sd.BLOCK for r in rows)
        for group in (parts, rows):
            masks = [sd.pick(g, 6000) for g in group]
            assert sum(int(m.sum()) for m in masks) == n
            assert np.array_equal(np.flatnonzero(np.sum(masks, 0)) if masks else index, index)
    assert [len(p) for p in sd.thirds(np.arange(1003))] == [335, 334, 334]
    assert [len(b) for b in sd.blocks(np.arange(1003))] == [250, 250, 250, 250, 3]
    assert sd.thirds(np.arange(9))[1].tolist() == [3, 4, 5] and sd.blocks(np.arange(501))[2].tolist() == [500]
    assert sd.cover(np.array([4, 9, 11]), 20).nonzero()[0].tolist() == list(range(4, 12))
    assert not sd.cover(np.array([], int), 20).any()
    return dict(index_sets=len(sizes))


def window_checks():
    rng = np.random.default_rng(1)
    index = np.sort(rng.choice(900, 300, replace=False))
    masks = sd.leading(index, 900)
    assert list(masks) == ['50', '100', '250', 'suffix']
    assert all(np.array_equal(np.flatnonzero(masks[str(k)]), index[:k]) for k in (50, 100, 250))
    assert np.array_equal(np.flatnonzero(masks['suffix']), index)
    assert list(sd.leading(np.arange(1000), 1200, 0)) == sd.KEYS
    sparse = sd.leading(np.array([10, 60, 400]), 900, 5)
    assert 'elapsed_50' in sparse and '50' not in sparse
    assert [int(sparse[f'elapsed_{k}'].sum()) for k in (50, 100, 250, 500, 1000)] == [1, 2, 2, 3, 3]
    assert 'elapsed_50' not in sd.leading(np.array([70, 80]), 900, 5)
    sessions = []
    for n in (300, 500):
        y = rng.standard_normal((n, 2)).astype(np.float32) + 5 * len(sessions)
        p = y + rng.standard_normal((n, 2)).astype(np.float32)
        sessions.append((y, p, rng.random(n) > 0.3))
    rows = [[v.sum() for v in sd.sums(*s)] for s in sessions]
    resid = sum(((y[m] - p[m]).astype(np.float64) ** 2).sum() for y, p, m in sessions)
    total = sum(((y[m] - y[m].mean(0)).astype(np.float64) ** 2).sum() for y, p, m in sessions)
    assert abs(sd.pool(rows) - (1 - resid / total)) < 1e-6
    assert abs(sd.pool(rows[:1]) - sd.score(*sessions[0])) < 1e-6
    assert np.isnan(sd.pool(None)) and np.isnan(sd.score(*sessions[0][:2], np.zeros(300, bool)))
    y, p, m = sessions[1]
    each = sd.by_output(y, p, m)
    assert all(abs(each[k] - engine.r2(y[:, k:k + 1], p[:, k:k + 1], m)) < 1e-6 for k in range(2))
    return dict(pooled_sessions=len(sessions))


def curve_checks():
    rng = np.random.default_rng(2)
    cases = [(3000, 1003), (400, 150), (5000, 2383), (300, 200), (300, 201)]
    for n, scored in cases:
        y = rng.standard_normal((n, 3)).astype(np.float32).cumsum(0)
        p = y + rng.standard_normal((n, 3)).astype(np.float32)
        base = y + 2 * rng.standard_normal((n, 3)).astype(np.float32)
        mask = sd.pick(rng.choice(n, scored, replace=False), n)
        at, path = sd.stops(scored), sd.curve(y, p, base, mask)
        assert len(at) == len(path) == min(scored, sd.POINTS)
        assert at[0] >= 1 and at[-1] == scored and np.all(np.diff(at) > 0)
        (resid, total), (other, _) = sd.sums(y, p, mask), sd.sums(y, base, mask)
        assert abs(path[-1] - (resid.sum() - other.sum()) / total.sum()) < 1e-12
        assert abs(path[-1] - (sd.score(y, base, mask) - sd.score(y, p, mask))) < 1e-5
        t = y[mask].astype(np.float64)
        gap = ((t - p[mask]) ** 2).sum(1) - ((t - base[mask]) ** 2).sum(1)
        assert all(abs(v - gap[:k].sum() / total.sum()) < 1e-10 for k, v in zip(at, path))
        assert np.all(sd.curve(y, base, base, mask) == 0)
    assert np.array_equal(sd.stops(150), np.arange(1, 151)) and len(sd.stops(0)) == 0
    return dict(curves=len(cases))


def session(name, seed, n=600, channels=6, outputs=2):
    rng = np.random.default_rng(seed)
    part = data.held_out_split([dict(x=rng.poisson(2.0, (n, channels)).astype(np.float32),
                                     y=rng.standard_normal((n, outputs)).astype(np.float32),
                                     mask=rng.random(n) > 0.2)], gap=GAP)
    ys = dict(mean=part['y'].mean(0), std=part['y'].std(0))
    c = Config(channels=channels, outputs=outputs, hidden=8, rank=2, refine_width=16, dropout=0.0,
               window=32, stride=8, batch=4)
    return c, part, engine.Session(name, part, 'adapt', c, ys)


def streamed(x, prior, c):
    """Bin-by-bin normalization of a decoder whose counters, smoothing and state start at the first row."""
    count, total, square, smooth, out = 0, 0.0, 0.0, None, []
    for row in x.astype(np.float64):
        count += 1
        total, square = total + row, square + row * row
        mean, std = prior['mean'], prior['std']
        if c.online_norm:
            om = total / count
            blend = min(0.7, count / 2000) if count >= 30 else 0.0
            mean = (1 - blend) * mean + blend * om
            std = (1 - blend) * std + blend * np.maximum(np.sqrt(np.maximum(square / count - om * om, 0)), 0.01)
        v = (row - mean) / std
        if c.smoothing:
            smooth = v if count == 1 else c.smoothing * smooth + (1 - c.smoothing) * v
            v = smooth
        out.append(v)
    return np.array(out, np.float32)


def fitted(model, c, first, second):
    makers = dict(frozen=lambda: engine.FrozenMethod(),
                  hdc=lambda: ecf.EfficientPriorMethod('hdc', dimension=8, lam=1000.0, source='state'),
                  closed_linear=lambda: ecf.EfficientPriorMethod('linear', lam=30.0),
                  readout_tag=lambda: engine.ReadoutMethod('readout', epochs=2, lr=1e-2, tag=True),
                  full_tag=lambda: engine.GradientMethod('full', epochs=2, lr=1e-2, tag=True),
                  finetune_full=lambda: engine.GradientMethod('full', epochs=2, lr=1e-2),
                  replay=lambda: engine.GradientMethod('full', replay=1, epochs=2, lr=1e-2))
    assert set(makers) == set(sd.STAGES['reset'])
    out = {}
    for name, make in makers.items():
        engine.seed_all(5)
        out[name] = make()
        out[name].start(model, [first], c, 5)
        for s in (first, second):
            out[name].adapt(s)
    return out


def fixture():
    c, _, first = session('first', 3)
    _, part, second = session('second', 4)
    torch.manual_seed(7)
    model = Backbone(c).eval()
    return c, model, part['x'], second, fitted(model, c, first, second)


@torch.no_grad()
def direct(name, method, model, x):
    """Decode x with the parameters of the second session, without the predict call of the method."""
    if name in ('full_tag', 'finetune_full', 'replay'):
        model = method.store['second'] if name == 'full_tag' else method.model
    if name not in sd.CLOSED + ['readout_tag']:
        return engine.run_backbone(model, x, head=True).numpy()
    f = engine.run_backbone(model, x)
    if name == 'readout_tag':
        return method.heads['second'](f).numpy()
    features = method.phi(torch.cat([model.readout[:-1](f), f], 1)).double()
    return (features @ (method.base(features.shape[1]) + method.heads['second'])).float().numpy()


def restart_checks(c, model, raw, second, methods):
    start = second.fit_end + GAP
    assert np.array_equal(sd.restarted(raw, second.prior, c, 0), second.x)
    later = sd.restarted(raw, second.prior, c, start)
    assert later.shape == second.x[start:].shape and not np.allclose(later, second.x[start:], atol=1e-3)
    assert np.allclose(later, streamed(raw[start:], second.prior, c), atol=1e-5)
    assert np.allclose(second.x, streamed(raw, second.prior, c), atol=1e-5)
    base = methods['frozen'].predict(second)
    for name, method in methods.items():
        whole = method.predict(second)
        carried, again = sd.paths(method, second, raw, c, 0)
        assert np.array_equal(carried, whole) and np.array_equal(again, whole), name
        assert np.array_equal(sd.decode(method, second, second.x), whole), name
        assert name == 'frozen' or not np.allclose(whole, base, atol=1e-4), name
        carried, again = sd.paths(method, second, raw, c, start)
        assert np.array_equal(carried, whole[start:]) and again.shape == carried.shape, name
        assert not np.allclose(again, carried, atol=1e-4), name
        assert np.array_equal(again, sd.decode(method, second, later)), name
        assert np.allclose(again, direct(name, method, model, later), atol=1e-6), name
        assert np.allclose(whole, direct(name, method, model, second.x), atol=1e-6), name
        for table in ('heads', 'store', 'cache'):
            assert not any(':' in key for key in getattr(method, table, {})), (name, table)
        assert np.array_equal(method.predict(second), whole), name
    return dict(methods=len(methods), suffix_start=start)


def reuse_checks(second, methods):
    for name in sd.CLOSED:
        method = methods[name]
        own, heads = method.predict(second), dict(method.heads)
        assert np.array_equal(sd.borrowed(method, second, 'second'), own)
        moved = sd.borrowed(method, second, 'first')
        features = method.phi(method.run(second)).double()
        direct = (features @ (method.base(features.shape[1]) + method.heads['first'])).float().numpy()
        assert np.array_equal(moved, direct) and not np.allclose(moved, own, atol=1e-4), name
        assert all(method.heads[k] is v for k, v in heads.items()) and np.array_equal(method.predict(second), own)
    return dict(methods=len(sd.CLOSED))


def summary_checks():
    rows = [dict(a=1.0, b=[1.0, None, None], c=dict(d=[[1.0, 2.0], [3.0, None]])),
            dict(a=3.0, b=[2.0, None, 4.0], c=dict(d=[[3.0, 2.0], [5.0, None]])),
            dict(a=5.0, b=[6.0, None, None], c=dict(d=[[5.0, 2.0], [7.0, None]]))]
    out = sd.clean(sd.spread(rows))
    assert out['a'] == dict(mean=3.0, sd=2.0)
    assert out['b']['mean'] == [3.0, None, 4.0] and out['b']['sd'][1:] == [None, None]
    assert abs(out['b']['sd'][0] - np.std([1, 2, 6], ddof=1)) < 1e-12
    assert out['c']['d'] == dict(mean=[[3.0, 2.0], [5.0, None]], sd=[[2.0, 0.0], [2.0, None]])
    assert sd.clean(sd.spread(rows[:1]))['a'] == dict(mean=1.0, sd=None)
    mixed = dict(a=np.float32(1.5), b=np.arange(3), c=[np.nan, np.inf, np.bool_(True)], d=np.int64(4), e=None, f='x')
    assert sd.clean(mixed) == dict(a=1.5, b=[0, 1, 2], c=[None, None, True], d=4, e=None, f='x')
    json.dumps(sd.clean(mixed), allow_nan=False)
    assert sd.day_of('20201118') == sd.day_of('2020-11-18-Run1_behavior') == date(2020, 11, 18)
    assert sd.day_of('19250126T113454') == date(1925, 1, 26) and sd.day_of('S6') is None and sd.day_of('20201340') is None
    x = np.concatenate([np.zeros((50, 3)), np.ones((50, 3))]).astype(np.float32)
    x[:, 0], x[:, 2] = np.tile([0.0, 2.0], 50), 0.0
    moved, live = sd.shift(x, np.arange(100) < 50, [np.arange(100) >= 50, np.arange(100) < 50])
    assert live == 1 and moved == [0.0, 0.0]
    x[:50, 1] = np.tile([-1.0, 1.0], 25)
    moved, live = sd.shift(x, np.arange(100) < 50, [np.arange(100) >= 50])
    assert live == 2 and abs(moved[0] - 0.5) < 1e-12
    return dict(seeds=len(rows))


if __name__ == '__main__':
    torch.set_num_threads(4)
    c, model, raw, second, methods = fixture()
    report = dict(partition=partition_checks(), windows=window_checks(), curve=curve_checks(),
                  restart=restart_checks(c, model, raw, second, methods), reuse=reuse_checks(second, methods),
                  summary=summary_checks())
    print(json.dumps(report, indent=2))
