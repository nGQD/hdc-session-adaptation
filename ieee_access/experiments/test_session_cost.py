"""CPU checks of the session cost counts and the tolerance yardsticks on toy inputs."""
import json
import statistics
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import session_cost as sc
import tolerance_yardsticks as ty
import torch


def overhead_checks():
    torch.manual_seed(0)
    c = sc.Config(channels=3, outputs=2, hidden=4, rank=2, refine_width=8, dropout=0.0)
    model = sc.Backbone(c).eval()
    assert model.features == 7 and model.readout[-1].in_features == 128
    session = SimpleNamespace(name="toy", x=torch.randn(24, 3).numpy())
    cases = [("frozen", sc.engine.FrozenMethod(), 0, 0),
             ("linear", sc.engine.PriorMethod("linear"), 0, 0),
             ("state", sc.engine.PriorMethod("hdc", dimension=8, source="state"), 7, 7 * 8 + 2 * 8 * 2),
             ("penultimate", sc.engine.PriorMethod("hdc", dimension=8), 128, 128 * 8 + 2 * 8 * 2),
             ("shared", sc.engine.PriorMethod("hdc", dimension=8, source="state", shared=True), 7, 88),
             ("bound", sc.engine.PriorMethod("bound", dimension=8, source="state"), 7, 88)]
    profiled = 0
    for name, method, inputs, expected in cases:
        method.start(model, [], c, 101)
        got = sc.code_macs(method)
        assert (got["inputs"], got["total"]) == (inputs, expected), (name, got)
        assert got["total"] == got["encode"] + got["readout"] == got["inputs"] * got["dimension"] + 2 * got["dimension"] * got["outputs"]
        if not expected:
            continue
        # The profiled modules must compute what the engine predicts.
        with torch.no_grad():
            mirrored = sc.Decoder(method)(torch.as_tensor(session.x)[None]).numpy()
        assert np.array_equal(mirrored, method.predict(session)), name
        counts = sc.profile(method)
        if counts is not None:
            assert counts["overhead"] == expected + c.outputs and counts["last_layer"] == 128 * c.outputs, (name, counts)
            profiled += 1
        with patch.object(sc, "FlopCountAnalysis", None):
            assert sc.profile(method) is None
    try:
        sc.code_macs(sc.engine.PriorMethod("hdc", dimension=8))
    except AttributeError:
        pass
    else:
        raise AssertionError("A method that was never started was counted")
    return dict(cases=len(cases), profiled=profiled, toy_overhead=88)


def break_even_checks():
    assert sc.break_even(1100, 100, 2, rate=50) == 10
    assert sc.break_even(100, 100, 2) is None and sc.break_even(90, 100, 2) is None
    forward, overhead, hdc, reference = 800000, 900000, 4.6e9, 7.0e9
    seconds = sc.break_even(reference, hdc, overhead)
    assert np.isclose(hdc + sc.RATE * seconds * (forward + overhead), reference + sc.RATE * seconds * forward, rtol=1e-12)
    assert np.isclose(seconds, 2.4e9 / 45e6)
    assert sc.totals(100.0, 3, minutes=[10, 60], rate=50) == {"10": 100 + 30000 * 3, "60": 100 + 180000 * 3}
    # Before the break-even time hdc has the smaller total, afterwards the larger.
    minutes = [seconds / 120, seconds / 30]
    ours = sc.totals(hdc, forward + overhead, minutes=minutes)
    theirs = sc.totals(reference, forward, minutes=minutes)
    below, above = [str(m) for m in minutes]
    assert ours[below] < theirs[below] and ours[above] > theirs[above]
    return dict(seconds=seconds)


def memory_checks():
    assert sc.memory_split([10, 13, 16]) == dict(fixed=7, per_session=[3, 3, 3], final=16)
    assert sc.memory_split([5, 5, 5]) == dict(fixed=5, per_session=[0, 0, 0], final=5)
    assert sc.memory_split([100, 130, 150], first=40) == dict(fixed=60, per_session=[40, 30, 20], final=150)
    for memory in [[100, 130, 150], [7]]:
        try:
            sc.memory_split(memory)
        except AssertionError:
            continue
        raise AssertionError("Unequal or absent steps were split without the first increment")
    split = sc.memory_split([1850037, 1879612, 1909187])
    assert split["per_session"][0] == (129 + 2 * 2048) * 7 and split["fixed"] + 3 * 29575 == split["final"]
    return dict(cases=6)


def yardstick_checks():
    final = [[0.50, 0.70, 0.10, 0.20, 0.30],
             [0.60, 0.80, 0.20, 0.35, 0.50],
             [0.40, 0.60, 0.30, 0.25, 0.65],
             [0.70, 0.50, 0.40, 0.60, 0.20]]
    got = ty.spread(final, 2)
    held_out = [row[2:] for row in final]
    assert np.isclose(got["acc_seed_sd"], statistics.stdev(statistics.mean(row) for row in final))
    assert np.isclose(got["held_out_seed_sd"], statistics.stdev(statistics.mean(row) for row in held_out))
    assert np.isclose(got["held_out_session_sd"], statistics.stdev(statistics.mean(col) for col in zip(*held_out)))
    assert np.isclose(got["acc_mean"], statistics.mean(v for row in final for v in row))
    assert np.isclose(got["held_out_mean"], statistics.mean(v for row in held_out for v in row))
    assert np.isclose(ty.sd([1.0, 2.0, 3.0, 4.0]), (5 / 3) ** 0.5)
    # A session pattern plus a seed shift: each spread sees only its own term.
    additive = np.array([[0.9, 0.1, 0.2, 0.3]]) + np.array([[0.0], [0.2], [0.4]])
    split = ty.spread(additive, 1)
    assert np.isclose(split["held_out_seed_sd"], 0.2) and np.isclose(split["held_out_session_sd"], 0.1)
    assert np.isclose(split["acc_seed_sd"], 0.2) and np.isclose(split["held_out_mean"], 0.4)
    diff = [0.01, -0.02, 0.00, 0.03, -0.01, 0.02, 0.01, -0.03, 0.02, 0.00]
    low = ty.lower_bound(diff)
    assert np.isclose(low, statistics.mean(diff) - 3.3642034324399916 * statistics.stdev(diff) / 10 ** 0.5)
    assert ty.lower_bound(diff, family=1) > low
    return dict(held_out_seed_sd=got["held_out_seed_sd"], held_out_session_sd=got["held_out_session_sd"], lower_bound=low)


if __name__ == "__main__":
    report = dict(overhead=overhead_checks(), break_even=break_even_checks(),
                  memory=memory_checks(), yardsticks=yardstick_checks())
    print(json.dumps(report, indent=2))
