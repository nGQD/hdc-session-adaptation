import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "fixtures"))

import pytest

import figures
import make_fixture

NAMES = ["f1_per_session", "f2_heatmaps", "f3_pareto", "f3_pareto_3d", "f4_ablation", "f5_cost", "f6_bound", "f7_dose", "f8_epochs"]


def digest(out):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}


def test_render_all_and_deterministic():
    data = HERE / "fixtures" / "data"
    shutil.rmtree(data, ignore_errors=True)
    make_fixture.build(data)
    runs = []
    for i in range(2):
        out = HERE / "fixtures" / f"out{i}"
        shutil.rmtree(out, ignore_errors=True)
        figures.main(data, out)
        runs.append(digest(out))
    for n in NAMES:
        for ext in ("png", "pdf"):
            assert f"{n}.{ext}" in runs[0]
    assert runs[0] == runs[1]


def test_dose_counts_replace_task(tmp_path):
    for method in ("hdc", "closed_linear"):
        for seed in (1, 2):
            for task, values in (("h1", [0.1, 0.2, 0.3]), ("m1", [0.4, 0.5, 0.6])):
                path = tmp_path / "labels" / task / f"{method}_s{seed}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(task=task, method=method, seed=seed, dose=[0.125, 0.25, 0.5], acc_held_out=values)))
            for share, value in ((1.0, 0.6), (0.25, 0.2), (0.5, 0.3)):
                path = tmp_path / "counts" / "m1" / f"{method}_c{share}_s{seed}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(task="m1", method=method, seed=seed, share=share, summary=dict(acc_held_out=value + seed))))
    groups = figures.dose_groups(tmp_path / "labels", tmp_path / "counts")
    assert sorted(groups) == [("h1", "closed_linear"), ("h1", "hdc"), ("m1", "closed_linear"), ("m1", "hdc")]
    assert [y.tolist() for _, y in groups[("h1", "hdc")]] == [[0.1, 0.2, 0.3]] * 2
    assert [x.tolist() for x, _ in groups[("m1", "hdc")]] == [[0.125, 0.25, 0.5]] * 2
    assert [y.tolist() for _, y in groups[("m1", "hdc")]] == [[1.2, 1.3, 1.6], [2.2, 2.3, 2.6]]
    (tmp_path / "counts" / "m1" / "closed_linear_c0.5_s2.json").unlink()
    with pytest.raises(ValueError):
        figures.dose_groups(tmp_path / "labels", tmp_path / "counts")
    for path in (tmp_path / "counts" / "m1").glob("closed_linear_*"):
        path.unlink()
    with pytest.raises(ValueError):
        figures.dose_groups(tmp_path / "labels", tmp_path / "counts")
    figures.style()
    figures.f7_dose(tmp_path, tmp_path / "out", root=tmp_path / "labels")


if __name__ == "__main__":
    test_render_all_and_deterministic()
    print("ok")
