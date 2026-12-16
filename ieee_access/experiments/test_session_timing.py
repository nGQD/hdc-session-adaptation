"""Lightweight CPU fixtures for the session-timing rotation, summary and record guards."""
import contextlib
import copy
from dataclasses import asdict
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import measure_resources as mr
import session_timing as st

T = 3
CONTEXT = dict(measurement_environment=dict(cpu_model='TEST ONLY CPU', cpu_affinity=[0, 2, 4, 6]),
               system_load_start=[1., 2., 3.], system_load_end=[2., 3., 4.])


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Malformed or stale fixture was accepted')


def seconds(session, position, repeat):
    """Slow first position; one outlying repetition separates the median from the mean."""
    return 100 * (session + 1) + repeat if position == 0 else session + 1 + repeat / 10 + 50 * (repeat == 5)


def rotation_checks():
    for sessions in [3, 4, 7]:
        orders = [st.rotation(repeat, sessions) for repeat in range(st.repetitions(sessions))]
        assert len(orders) == 2 * sessions
        assert all(sorted(order) == list(range(sessions)) for order in orders)
        assert all(order[k] == (repeat + k) % sessions for repeat, order in enumerate(orders) for k in range(sessions))
        assert [sum(order[0] == i for order in orders) for i in range(sessions)] == [2] * sessions
    assert [st.repetitions(n) for n in [7, 3, 4]] == [14, 6, 8] and st.repetitions(7, 1) == 1
    return dict(session_counts=[3, 4, 7], first_position_runs_per_session=2)


def timing_checks(root):
    resources, selections, out = root / 'resources', root / 'selection', root / 'timing'
    write(selections / 'h1.json', dict(confirmation=dict(complete=True), hdc=dict(dimension=8, lam=1)))
    manifest = [dict(name=f'session{i}', prefix_bins=4 + i, labeled_bins=3 + i) for i in range(T)]
    write(resources / 'h1_prefix_manifest.json', manifest)
    (resources / 'h1_prefix_cache.npz').write_bytes(b'TEST ONLY prefix bytes')
    checkpoint = root / 'mjcs/results/checkpoints/h1/outer/full_s101.pt'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'TEST ONLY checkpoint bytes')
    for name in ['engine.py', 'run.py', 'model.py', 'data.py']:
        write(root / 'mjcs/code' / name, 'TEST ONLY implementation')
    write(root / 'mjcs/results/provenance/manifest_h1.json', [{'file': 'TEST ONLY'}])
    with patch.object(mr, 'ROOT', root):
        paths, good = [], []
        for repeat in range(2 * T):
            order = [(repeat + k) % T for k in range(T)]
            rows = [dict(**manifest[i], session_index=i, position=p, seconds=seconds(i, p, repeat),
                         process_rss_base_bytes=100, process_rss_peak_bytes=110 + i + repeat,
                         process_rss_increment_bytes=10 + i + repeat) for p, i in enumerate(order)]
            record = dict(**st.identity('h1', 'hdc', selections, resources), task='h1', method='hdc', device='cpu',
                          threads=4, seed=101, repetition=repeat, order=order, startup_first_forward_s=.25,
                          startup_gradient_s=1. + repeat, startup_solver_s=.5, rows=rows, **CONTEXT)
            path = out / 'raw' / f'cpu_h1_hdc_r{repeat}.json'
            write(path, record); paths.append(path); good.append(record)
        collect = lambda: st.collect(selection_root=selections, root=out, resource_root=resources)
        group = collect()[0]
        # Session i is in position (i - repeat) mod T, hence first when repeat mod T == i.
        first = [[seconds(i, 0, r) for r in range(2 * T) if r % T == i] for i in range(T)]
        later = [[seconds(i, (i - r) % T, r) for r in range(2 * T) if r % T != i] for i in range(T)]
        assert all(len(v) == 2 for v in first) and all(len(v) == 2 * T - 2 for v in later)
        expected_first = statistics.mean(statistics.mean(v) for v in first)
        expected_recurring = statistics.mean(statistics.median(v) for v in later)
        assert abs(expected_first - 202.5) < 1e-9 and abs(expected_recurring - 2.25) < 1e-9
        assert abs(statistics.mean(statistics.mean(v) for v in later) - expected_recurring) > 1
        assert abs(group['first_s'] - expected_first) < 1e-9 and abs(group['recurring_s'] - expected_recurring) < 1e-9
        for i, session in enumerate(group['sessions']):
            assert session['session'] == f'session{i}'
            assert (session['first_runs'], session['recurring_runs']) == (2, 2 * T - 2)
            assert abs(session['first_s'] - statistics.mean(first[i])) < 1e-9
            assert abs(session['recurring_s'] - statistics.median(later[i])) < 1e-9
            assert session['max_peak_bytes'] == 110 + i + 2 * T - 1 and session['max_increment_bytes'] == 10 + i + 2 * T - 1
        assert [group[key] for key in st.STARTUP] == [.25, 3.5, .5]
        assert group['max_peak_bytes'] == 110 + 3 * T - 2 and group['max_increment_bytes'] == 10 + 3 * T - 2
        assert group['repetitions'] == 2 * T and group['complete_rotation'] is True
        assert group['raw_records_sha256'] == {p.name: mr.fingerprint(p) for p in paths}
        assert group['checkpoint_sha256'] == mr.fingerprint(checkpoint)
        failures = 0
        changes = [(1, lambda r: r['rows'][1].pop('position')), (1, lambda r: r['rows'][0].update(position=1)),
                   (1, lambda r: r['rows'][2].update(session_index=1)), (2, lambda r: r.update(order=[0, 1, 2])),
                   (2, lambda r: r.pop('order')), (2, lambda r: r['rows'].pop()),
                   (0, lambda r: r.update(checkpoint_sha256='0' * 64)), (0, lambda r: r.pop('startup_solver_s')),
                   (0, lambda r: r.update(startup_first_forward_s=9.)),
                   (0, lambda r: r['rows'][0].update(seconds=float('nan'))),
                   (0, lambda r: r['rows'][0].update(process_rss_increment_bytes=9)),
                   (0, lambda r: r['measurement_environment'].update(cpu_affinity=[1, 3, 5, 7])),
                   (0, lambda r: r.update(system_load_end=[1., 2.]))]
        for index, change in changes:
            changed = copy.deepcopy(good[index]); change(changed); write(paths[index], changed)
            rejects(collect); failures += 1; write(paths[index], good[index])
        # Every repetition carries the same stale value: consistency is insufficient.
        for field in ['configuration', 'checkpoint_sha256', 'prefix_cache_sha256', 'prefix_manifest_sha256',
                      'benchmark_source_sha256', 'timing_source_sha256', 'implementation_sha256', 'software_versions']:
            for path, record in zip(paths, good): write(path, dict(record, **{field: 'KNOWN_STALE'}))
            rejects(collect); failures += 1
            for path, record in zip(paths, good): write(path, record)
        for path in [checkpoint, root / 'mjcs/code/engine.py', resources / 'h1_prefix_cache.npz']:
            previous = path.read_bytes(); path.write_bytes(previous + b' changed')
            rejects(collect); failures += 1; path.write_bytes(previous)
        paths[-1].unlink(); rejects(collect); failures += 1; write(paths[-1], good[-1])
        assert collect() == [group]
        with contextlib.redirect_stdout(io.StringIO()):
            assert st.aggregate(selection_root=selections, root=out, resource_root=resources) == [group]
        validate = lambda: st.validate_recorded(selection_root=selections, root=out, resource_root=resources)
        assert validate() == [group]
        changed = copy.deepcopy(good[0]); changed['rows'][0]['seconds'] += 1
        write(paths[0], changed); rejects(validate); failures += 1; write(paths[0], good[0])
        previous = (out / 'summary.json').read_bytes(); (out / 'summary.json').write_bytes(previous + b'\n')
        rejects(validate); failures += 1; (out / 'summary.json').write_bytes(previous)
        assert validate() == [group]
        write(root / 'partial/raw' / paths[0].name, good[0])
        one = st.collect(repeats=1, selection_root=selections, root=root / 'partial', resource_root=resources)[0]
        assert one['complete_rotation'] is False and one['first_s'] == seconds(0, 0, 0)
        assert abs(one['recurring_s'] - statistics.mean([seconds(1, 1, 0), seconds(2, 2, 0)])) < 1e-9
        assert [s['first_s'] is None for s in one['sessions']] == [False, True, True]
        latency = latency_checks(out, selections)
        # Recorded validation needs neither large input; live aggregation needs both.
        checkpoint.unlink(); (resources / 'h1_prefix_cache.npz').unlink()
        assert validate() == [group]
        try:
            collect()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('Live aggregation accepted missing checkpoint and prefix cache')
    return dict(valid_groups=1, first_s=group['first_s'], recurring_s=group['recurring_s'],
                stale_or_malformed_records_rejected=failures, recorded_validation_without_large_inputs=True,
                latency=latency)


def latency_checks(out, selections):
    ms = [float(v) for v in range(1, 41)]
    record = dict(**st.latency_identity('h1', 'hdc', selections), task='h1', method='hdc', device='cpu', seed=101,
                  threads=4, session='session0', bins=40, warm_bins=10, timed_bins=30, median_ms=25.5,
                  p95_ms=float(np.percentile(ms[10:], 95)), max_abs_offline_difference=0., bin_ms=ms, **CONTEXT)
    path = out / 'latency/cpu_h1_hdc.json'
    write(path, record)
    collect = lambda: st.collect_latency(selections, out)
    row = collect()[0]
    assert row['median_ms'] == 25.5 and abs(row['p95_ms'] - 38.55) < 1e-9 and row['record_sha256'] == mr.fingerprint(path)
    changes = [lambda r: r.update(median_ms=25.), lambda r: r.update(p95_ms=39.), lambda r: r.update(warm_bins=0),
               lambda r: r['bin_ms'].pop(), lambda r: r.update(checkpoint_sha256='0' * 64),
               lambda r: r.update(configuration=None), lambda r: r.pop('system_load_start')]
    for change in changes:
        changed = copy.deepcopy(record); change(changed); write(path, changed); rejects(collect)
    write(path, record)
    assert collect() == [row]
    return dict(valid_records=1, stale_or_malformed_records_rejected=len(changes))


def decoder_checks(root):
    """Per-bin outputs agree with the submission decoder on a small random model."""
    import torch
    from model import Backbone, Config, FHRR
    sys.path.insert(0, str(mr.ROOT / 'mjcs/submission'))
    sys.dont_write_bytecode = True  # leave no cache folder beside the submission decoder
    try:
        import decoder as submission
        from falcon_challenge.config import FalconConfig, FalconTask
    except ImportError:
        return dict(submission_decoder_compared=False)
    task = FalconConfig(task=FalconTask.m1)
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    c = Config(channels=task.n_channels, outputs=task.out_dim, hidden=8, rank=2, refine_width=16)
    model = Backbone(c).eval()
    last = model.readout[-1]
    pretrained = torch.cat([last.weight.T, last.bias[None]], 0).detach().double()
    corrected = torch.randn(len(pretrained) + 16, c.outputs, dtype=torch.float64)
    prior = dict(mean=rng.uniform(1, 3, c.channels), std=rng.uniform(.5, 2, c.channels))
    ystats = dict(mean=rng.normal(size=c.outputs).astype(np.float32),
                  std=rng.uniform(.5, 2, c.outputs).astype(np.float32))
    torch.save(dict(config=asdict(c), state=model.state_dict()), root / 'backbone.pt')
    x = rng.poisson(2., size=(80, c.channels)).astype(np.float32)
    differences = {}
    for name, source, head in [('pretrained', None, pretrained), ('hdc_state', 'state', corrected),
                               ('hdc_penultimate', 'penultimate', corrected)]:
        enc = FHRR(model.features if source == 'state' else last.in_features, 8, 1., 101) if source else None
        code = dict(w=enc.w.numpy(), b=enc.b.numpy(), dimension=8, source=source) if source else None
        torch.save(dict(kind='hdc' if source else 'linear', ystats=ystats, sessions={},
                        default=dict(prior, W=head.numpy()), enc=code), root / 'corrections.pt')
        reference = submission.MJCSDecoder(task, 1, str(root / 'backbone.pt'), str(root / 'corrections.pt'))
        predict = st.bin_decoder(model, prior, ystats, 'cpu', *((enc, source, corrected) if source else ()))
        differences[name] = max(float(np.abs(reference.predict(row[None])[0] - predict(row)).max()) for row in x)
        assert differences[name] < 1e-5, differences
    return dict(submission_decoder_compared=True, bins=len(x), max_abs_difference=differences)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='session_timing_TEST_ONLY_') as temp:
        root = Path(temp)
        report = dict(rotation=rotation_checks(), timing=timing_checks(root), decoder=decoder_checks(root))
    print(json.dumps(report, indent=2))
