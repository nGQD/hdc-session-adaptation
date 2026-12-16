"""Validate the published analyses without recordings, checkpoints, or a GPU."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "ieee_access/experiments"
RESULTS = EXPERIMENTS / "results"
SELECTION = RESULTS / "baseline_robustness/selection_for_analysis"
PROVENANCE = ROOT / "mjcs/results/provenance"
CHECKPOINTS = "mjcs/results/checkpoints/"
TASKS = ["h1", "m1", "m2"]
SESSIONS = dict(h1=7, m1=3, m2=4)
# Runners whose records a folder may hold. A record of a later runner is imported and names its source file.
RUNNERS = dict(session_diagnostics=["session_diagnostics.py"],
               label_dose=["label_dose.py", "confirm_sensitivity.py"],
               overlap_segments=["overlap_segments.py"], label_count_dose=["label_count_dose.py"],
               matched_diagnostics=["matched_diagnostics.py"])
sys.path.insert(0, str(EXPERIMENTS))

from analyze_revision import verify_analysis, verify_overlay
from baseline_robustness_audit import audit
from measure_resources import included_identity, validate_recorded_resources


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def same(base, hashes, owner=None):
    """Require every listed file with its listed hash."""
    for relative, expected in hashes.items():
        path = base / relative
        require(path.is_file() and digest(path) == expected,
                f"Missing or changed file: {path.relative_to(ROOT)}" + (f", named by {owner}" if owner else ""))


def present(name, *files):
    """Folder of a record set, refused while one of its closing files is absent."""
    missing = [f for f in files if not (RESULTS / name / f).is_file()]
    require(not missing, f"Record set absent or unfinished: results/{name} lacks {', '.join(missing)}")
    return RESULTS / name


def script(name):
    local = EXPERIMENTS / name
    return local if local.is_file() else ROOT / "mjcs/code" / name


def links(value):
    """Files that a record names together with their hashes."""
    if isinstance(value, dict):
        for name, key in [("source", "sha256"), ("source_result", "source_sha256")]:
            if isinstance(value.get(name), str) and key in value:
                yield value[name], value[key]
        for item in value.values():
            yield from links(item)
    elif isinstance(value, list):
        for item in value:
            yield from links(item)


def study():
    analysis = verify_analysis(RESULTS / "revised_study",
                               RESULTS / "revised_endpoint/endpoint_analysis.json")
    baseline = audit(RESULTS / "baseline_robustness", require_complete=True)
    if baseline != read(RESULTS / "baseline_robustness/audit.json") or not baseline["passed"]:
        raise RuntimeError("Baseline records differ from their completed audit")
    resources = validate_recorded_resources()
    if len(resources) != 24 or sum(len(r["raw_records_sha256"]) for r in resources) != 72:
        raise RuntimeError("Resource measurement coverage is incomplete")
    for folder, manifest_name, hashes_key in [
        ("feature_controls", "provenance.json", "result_sha256"),
        ("confirmed_sensitivity", "audit.json", "artifact_sha256"),
    ]:
        same(RESULTS / folder, read(RESULTS / folder / manifest_name)[hashes_key])
    return {
        "stream_records": len(analysis["inputs"]),
        "statistics_outputs": len(analysis["statistics"]),
        "baseline_counts": baseline["counts"],
        "resource_groups": len(resources),
        "resource_repetitions": 72,
        "feature_and_sensitivity_record_hashes": "verified",
    }


def listed(name):
    """Sources and inputs that a summary lists with their hashes. Checkpoints are not part of the repository."""
    summary = read(present(name, "summary.json") / "summary.json")
    files = {f["path"]: f["sha256"] for f in summary["sources"] + summary["inputs"]
             if not f["path"].startswith(CHECKPOINTS)}
    same(ROOT, files, f"results/{name}/summary.json")
    return dict(files=len(files))


def runs(name, *closing):
    """Tie every record of a set to its runner and to the scripts, selection, data manifest, and records that it names."""
    folder = present(name, *closing)
    first, *imported = [digest(EXPERIMENTS / runner) for runner in RUNNERS[name]]
    count = 0
    for path in sorted(folder.rglob("*.json")):
        record = read(path)
        if "runner_sha256" not in record and "source_result" not in record:
            continue
        where = path.relative_to(ROOT)
        runner = record.get("runner_sha256")
        if "source_result" in record:
            require(runner is None or runner in imported, f"Imported record differs from its runner: {where}")
            runner = record.get("reproduction", {}).get("runner_sha256", first)
        require(runner == first, f"Record differs from its runner: {where}")
        named = {script(n): h for n, h in record.get("implementation_sha256", {}).items()}
        selection = ROOT / record["selection_file"] if "selection_file" in record else SELECTION / f"{record.get('task')}.json"
        for key, source in [("selection_sha256", selection),
                            ("data_manifest_sha256", PROVENANCE / f"manifest_{record.get('task')}.json")]:
            if key in record:
                named[source] = record[key]
        same(ROOT, {**named, **dict(links(record))}, where)
        count += 1
    return folder, count


def diagnostics():
    folder, count = runs("session_diagnostics", "summary.json")
    summary = read(folder / "summary.json")
    require(summary["complete"] is True and len(summary["records"]) == count == 90, "Session diagnostics incomplete")
    same(folder, summary["records"])
    return dict(records=count)


def dose():
    folder, count = runs("label_dose", "summary.json")
    require(read(folder / "summary.json")["complete"] is True, "Label dose incomplete")
    return dict(records=count)


def count_dose():
    folder, count = runs("label_count_dose", "summary.json")
    summary = read(folder / "summary.json")
    require(summary["complete"] is True and len(summary["records_sha256"]) == count == 90, "Count dose incomplete")
    same(folder, summary["records_sha256"])
    return dict(records=count)


def matched_diagnostics():
    folder, count = runs("matched_diagnostics", "summary.json")
    summary = read(folder / "summary.json")
    require(summary["complete"] is True and len(summary["records"]) == count == 10, "Matched diagnostics incomplete")
    same(folder, summary["records"])
    return dict(records=count)


def overlap():
    folder, count = runs("overlap_segments", "h1_count.json", "h1_exclude.json")
    report = read(folder / "h1_exclude.json")
    require(report["complete"] is True and report["max_abs_deviation"] == 0 and len(report["methods"]) == 14
            and len(report["records_sha256"]) == count - 1 == 140,
            "Duplicate-bin exclusion incomplete or not reproducing the stored records")
    same(folder, report["records_sha256"])
    return dict(records=count)


def timing():
    folder = present("session_timing", "summary.json", "validation_manifest.json", "latency_summary.json")
    require((EXPERIMENTS / "session_timing.py").is_file(), "Record set unfinished: session_timing.py is absent")
    import session_timing as st
    summary = st.validate_recorded(None, SELECTION, 4, folder)
    devices = [("cuda", st.METHODS), ("cpu", ["hdc", "closed_linear", "readout_tag"])]
    keys = [(r["device"], r["task"], r["method"]) for r in summary]
    require(len(keys) == 24 and set(keys) == {(d, t, m) for d, methods in devices for t in TASKS for m in methods},
            "Timing groups incomplete or duplicated")
    require(all(r["repetitions"] == 2 * SESSIONS[r["task"]] and r["complete_rotation"] for r in summary),
            "Session rotation incomplete")
    raw = len(list((folder / "raw").glob("*.json")))
    require(raw == 8 * 2 * sum(SESSIONS.values()), f"Expected 224 timing processes, found {raw}")
    rows = read(folder / "latency_summary.json")
    paths = sorted((folder / "latency").glob("*.json"))
    require([digest(p) for p in paths] == [row["record_sha256"] for row in rows], "Latency summary differs from its records")
    for path, row in zip(paths, rows):
        rec = read(path)
        task, method, ms, warm = rec["task"], rec["method"], rec["bin_ms"], rec["warm_bins"]
        # The checkpoint hash and the software versions of a record stay as measured.
        shipped = dict(included_identity(task, "hdc", SELECTION), seed=101, timing_source_sha256=digest(EXPERIMENTS / "session_timing.py"),
                       data_manifest_sha256=digest(PROVENANCE / f"manifest_{task}.json"))
        del shipped["prefix_manifest_sha256"]
        if method != "hdc":
            shipped["configuration"] = None
        st.check_context(rec, path)
        require(path.name == f"{rec['device']}_{task}_{method}.json"
                and all(rec.get(k) == v for k, v in {**shipped, **row}.items() if k != "record_sha256")
                and type(warm) is int and 0 <= warm < len(ms) == rec["bins"] == rec["timed_bins"] + warm
                and all(st.number(v, True) for v in ms)
                and rec["median_ms"] == float(np.median(ms[warm:])) and rec["p95_ms"] == float(np.percentile(ms[warm:], 95)),
                f"Latency record differs from its sources, its summary row, or its per-bin times: {path.relative_to(ROOT)}")
    require(len(rows) == 12 and {(r["device"], r["task"], r["method"]) for r in rows}
            == {(d, t, p) for d in ["cuda", "cpu"] for t in TASKS for p in st.PATHS}, "Latency records incomplete or duplicated")
    return dict(groups=len(keys), processes=raw, latency_records=len(rows))


def matched():
    folder = present("matched_selection", "plan.json", "provenance.json", "summary.json")
    plan, summary = read(folder / "plan.json"), read(folder / "summary.json")
    payload = json.dumps({k: v for k, v in plan.items() if k != "sha256"}, sort_keys=True, separators=(",", ":"))
    require(plan["sha256"] == hashlib.sha256(payload.encode()).hexdigest(), "Matched-selection plan differs from its hash")
    same(ROOT / "mjcs/code", plan["code"], "results/matched_selection/plan.json")
    provenance = verify_overlay(folder)
    controls = {r["output"]: r["output_sha256"] for r in provenance["controls"]}
    same(folder, controls)
    require(set(controls) == {str(p.relative_to(folder)) for p in (folder / "feature_controls").rglob("*.json")}
            and all(provenance["inputs"][r["source"]] == r["sha256"] for r in provenance["controls"]),
            "Matched-selection control records differ from their provenance")
    # Every stream and control record of the primary study has a counterpart under the matched selection.
    primary = RESULTS / "revised_study"
    expected = {str(p.relative_to(primary)) for variant in ["full", "falcon"] for p in (primary / "stream").glob(f"*/{variant}/*.json")}
    expected |= {str(p.relative_to(RESULTS)) for p in (RESULTS / "feature_controls/outer").rglob("*.json")}
    rows = [r for r in provenance["records"] + provenance["controls"] if r["origin"] != "selected"]
    require({r["output"] for r in rows} == expected, "Matched-selection records do not cover the primary study")
    require(summary["complete"] is True and summary["plan_sha256"] == plan["sha256"] and set(summary["tasks"]) == set(TASKS),
            "Matched selection incomplete or from another plan")
    changed = {}
    for task in TASKS:
        same(PROVENANCE, {f"manifest_{task}.json": plan["tasks"][task]["manifest_sha256"]})
        selection = read(folder / "selection" / f"{task}.json")
        inner = {p.name: digest(p) for p in sorted((folder / "inner" / task).glob("w*.json"))}
        changed[task] = selection["changed"]
        require(selection["complete"] is True and selection["plan_sha256"] == plan["sha256"] and selection["inner_sha256"] == inner
                and all(read(folder / "inner" / task / name)["plan_sha256"] == plan["sha256"] for name in inner)
                and all(row["changed"] == changed[task][method] for method, row in summary["tasks"][task].items()),
                f"Matched selection of {task} differs from the plan, its inner records, or the summary")
    # A method keeps its primary records unless its selected configuration changed; a rerun stream record names its raw record.
    for r in rows:
        path = Path(r["output"])
        rerun = changed[next(t for t in TASKS if t in path.parts)][path.name.rsplit("_s", 1)[0]]
        raw = read(folder / path).get("source_sha256") if rerun and r["output"] not in controls else r["sha256"]
        require(r["origin"] == ("rerun" if rerun else "copied") and raw == r["sha256"] and (rerun or r["sha256"] == r["output_sha256"]),
                f"Matched record differs from its selection or its source: results/matched_selection/{r['output']}")
    return dict(records=len(provenance["records"]), controls=len(controls))


def matched_endpoint():
    folder = present("matched_endpoint", "endpoint_analysis.json")
    report = read(folder / "endpoint_analysis.json")
    same(RESULTS / "matched_selection/stream", {s["path"]: s["sha256"] for s in report["sources"]},
         "results/matched_endpoint/endpoint_analysis.json")
    import endpoint_analysis as ea
    loaded, _ = ea.load_runs(RESULTS / "matched_selection/stream")
    rows, counts = ea.analyse(loaded, report["protocol"]["bootstrap_resamples"], report["protocol"]["bootstrap_seed"])
    require(len(report["sources"]) == 150 and json.loads(json.dumps(rows)) == report["comparisons"]
            and json.loads(json.dumps(counts)) == report["counts"],
            "Matched endpoint analysis differs from a rerun on the matched stream records")
    return dict(records=len(report["sources"]), comparisons=len(rows))


def closed_form():
    report = read(present("efficient_closed_form", "summary.json") / "summary.json")
    rows = [row for task in report["tasks"].values() for row in task.values()]
    require(report["complete"] is True and report["runs"] == 150 == sum(len(row["seeds"]) for row in rows)
            and report["source_sha256"] == digest(script("efficient_closed_form.py"))
            and max(row["max_abs_R_difference"] for row in rows) <= report["tolerance"],
            "Smaller-system solver check incomplete or not reproducing the stored records")
    return dict(runs=report["runs"], max_abs_R_difference=max(row["max_abs_R_difference"] for row in rows))


CHECKS = dict(study=study, efficient_closed_form=closed_form, session_cost=lambda: listed("session_cost"), tolerance_yardsticks=lambda: listed("tolerance_yardsticks"),
              session_diagnostics=diagnostics, label_dose=dose, overlap_segments=overlap, session_timing=timing,
              matched_selection=matched, matched_endpoint=matched_endpoint, label_count_dose=count_dose,
              matched_diagnostics=matched_diagnostics)


def main():
    verified, failures = {}, {}
    for name, check in CHECKS.items():
        try:
            verified[name] = check()
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
    print(json.dumps(dict(passed=not failures, verified=verified, failures=failures), indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
