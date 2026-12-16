#!/usr/bin/env python3
"""Reference scales for the 0.03 tolerance of the non-inferiority tests, computed from the saved stream records.

Seed and session spreads, ablation changes, gains over the frozen decoder and bounds for simpler decoders are given per task.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY = HERE / "results" / "revised_study"
OUT = HERE / "results" / "tolerance_yardsticks"
TASKS = ["h1", "m1", "m2"]
SEEDS = [101, 113, 127, 131, 137, 149, 157, 163, 173, 181]
METHODS = ["hdc", "full_tag", "readout_tag", "finetune_full", "replay", "frozen"]
ABLATIONS = ["linear", "mlp", "standard_gru", "no_gru", "no_online_norm", "no_smoothing", "no_refinement"]
OTHER = dict(epochs25="training budget", epochs100="training budget", falcon="reference decoders")
TOLERANCE = 0.03
REFERENCES = ["full_tag", "readout_tag"]
CANDIDATES = ["frozen", "closed_linear", "hdc"]
FAMILY = 12


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path, inputs):
    raw = path.read_bytes()
    inputs[str(path.relative_to(REPO))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def sd(x):
    return float(np.std(x, ddof=1))


def spread(final, k):
    """Means and sample standard deviations of a seeds x sessions array of final R2 with k held-in columns."""
    final = np.asarray(final, float)
    out = final[:, k:]
    return dict(acc_mean=float(final.mean()), held_out_mean=float(out.mean()),
                acc_seed_sd=sd(final.mean(1)), held_out_seed_sd=sd(out.mean(1)),
                held_out_session_sd=sd(out.mean(0)))


def lower_bound(diff, family=FAMILY, alpha=0.05):
    """One-sided lower confidence bound of the mean of paired seed differences, Bonferroni-adjusted over the family."""
    diff = np.asarray(diff, float)
    se = sd(diff) / np.sqrt(len(diff))
    return float(diff.mean() - stats.t.ppf(1 - alpha / family, len(diff) - 1) * se)


def final_rows(task, variant, method, seeds, inputs):
    """Last row of the accuracy matrix of every seed, with the held-in count and session names."""
    rows, layout = [], None
    for seed in seeds:
        r = read(STUDY / "stream" / task / variant / f"{method}_s{seed}.json", inputs)
        assert (r["task"], r["variant"], r["method"], r["seed"]) == (task, variant, method, seed)
        R, k = np.asarray(r["R"], float), r["held_in"]
        assert R.shape == (len(r["names"]) - k + 1, len(r["names"])) and np.isfinite(R).all()
        assert np.isclose(R[-1].mean(), r["summary"]["acc"], rtol=0, atol=1e-12)
        assert np.isclose(R[-1, k:].mean(), r["summary"]["acc_held_out"], rtol=0, atol=1e-12)
        layout = layout or (k, r["names"])
        assert layout == (k, r["names"])
        rows.append(R[-1])
    return np.array(rows), layout


def yardsticks(task, inputs):
    cells, layout = {}, None
    for method in METHODS:
        cells[method], seen = final_rows(task, "full", method, SEEDS, inputs)
        layout = layout or seen
        assert layout == seen
    k, names = layout
    aggregate = read(STUDY / "stats" / f"{task}_aggregate.json", inputs)
    frozen = float(cells["frozen"][:, k:].mean())
    methods = {}
    for method in METHODS:
        row = spread(cells[method], k)
        for key, name in [("acc", "acc"), ("held_out", "acc_held_out")]:
            assert np.isclose(row[f"{key}_mean"], aggregate[method][name]["mean"], rtol=0, atol=1e-12)
            assert np.isclose(row[f"{key}_seed_sd"], aggregate[method][name]["sd"], rtol=0, atol=1e-12)
        sessions = aggregate[method]["per_session_final_r2"]
        assert sessions["sessions"] == names and np.isclose(row["held_out_session_sd"], sd(sessions["mean"][k:]), rtol=0, atol=1e-12)
        row.update(tolerance_percent_of_acc=100 * TOLERANCE / row["acc_mean"],
                   tolerance_percent_of_held_out=100 * TOLERANCE / row["held_out_mean"],
                   held_out_gain_over_frozen=row["held_out_mean"] - frozen)
        methods[method] = row
    found = {p.name for p in (STUDY / "stream" / task).iterdir()} - {"full"}
    assert found == set(ABLATIONS) | set(OTHER), found
    seeds = SEEDS[:5]
    base = cells["hdc"][:len(seeds), k:].mean()
    stats = read(STUDY / "stats" / f"{task}_ablation.json", inputs)
    changes = {}
    for variant in ABLATIONS:
        have = sorted(int(p.stem[5:]) for p in (STUDY / "stream" / task / variant).glob("hdc_s[0-9]*.json"))
        assert have == seeds, (task, variant, have)
        rows, seen = final_rows(task, variant, "hdc", seeds, inputs)
        assert seen == layout
        changes[variant] = float(rows[:, k:].mean() - base)
        assert np.isclose(changes[variant], stats[variant]["hdc"]["acc_held_out"]["delta"], rtol=0, atol=1e-12)
    largest = max(changes, key=lambda v: abs(changes[v]))
    cells["closed_linear"], seen = final_rows(task, "full", "closed_linear", SEEDS, inputs)
    assert seen == layout
    bounds = {}
    for name in CANDIDATES:
        for ref in REFERENCES:
            diff = cells[name][:, k:].mean(1) - cells[ref][:, k:].mean(1)
            low = lower_bound(diff)
            bounds[f"{name}_minus_{ref}"] = dict(difference=float(diff.mean()), lower_bound=low, within_tolerance=bool(low > -TOLERANCE))
    return dict(held_in=k, held_out=len(names) - k, methods=methods, held_out_bounds=bounds,
                ablation=dict(seeds=seeds, held_out_change=changes,
                              largest=dict(variant=largest, change=changes[largest], absolute=abs(changes[largest]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "summary.json")
    args = ap.parse_args()
    inputs = {}
    tasks = {task: yardsticks(task, inputs) for task in TASKS}
    source = Path(__file__).resolve()
    out = dict(
        analysis="reference scales for the tolerance of the non-inferiority tests",
        tolerance=TOLERANCE, seeds=SEEDS,
        definitions=dict(
            acc="mean final R2 over all sessions; held_out is the mean over held-out sessions only",
            seed_sd="sample standard deviation over seeds of the per-seed mean",
            held_out_session_sd="sample standard deviation over held-out sessions of the seed-mean final R2",
            tolerance_percent="100 times the tolerance divided by the stated mean",
            held_out_gain_over_frozen="held-out mean minus the held-out mean of frozen",
            ablation="hdc held-out mean in the variant minus the full backbone at the same seeds",
            held_out_bounds="held-out mean of the first method minus the second over the seeds, with the one-sided 95% lower "
                            "confidence bound of the paired seed differences, Bonferroni-adjusted over 12 comparisons"),
        variants_not_compared=OTHER, tasks=tasks,
        sources=[dict(path=str(source.relative_to(REPO)), sha256=hashlib.sha256(source.read_bytes()).hexdigest())],
        inputs=[dict(path=p, sha256=s) for p, s in sorted(inputs.items())])
    write(args.out, out)
    for task, row in tasks.items():
        hdc = row["methods"]["hdc"]
        print(json.dumps(dict(task=task, hdc_seed_sd_acc=round(hdc["acc_seed_sd"], 4),
                              hdc_seed_sd_held_out=round(hdc["held_out_seed_sd"], 4),
                              hdc_session_sd=round(hdc["held_out_session_sd"], 4),
                              hdc_gain_over_frozen=round(hdc["held_out_gain_over_frozen"], 4),
                              largest_ablation=row["ablation"]["largest"])), flush=True)
    print(args.out)


if __name__ == "__main__":
    main()
