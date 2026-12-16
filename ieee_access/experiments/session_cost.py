#!/usr/bin/env python3
"""Adaptation, decoding and session-total MAC counts of the 14 shared-backbone methods.

Inputs are the saved stream records, the selections and one checkpoint per task; nothing is fitted.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "mjcs" / "code"))
import numpy as np
import torch
import engine
import run as original
from model import Backbone, Config

try:
    import fvcore
    from fvcore.nn import FlopCountAnalysis
    from verify_macs import BINS, gru_handle
except ImportError:
    FlopCountAnalysis = None

torch.set_num_threads(4)
RESULTS = HERE / "results"
STREAM = RESULTS / "revised_study" / "stream"
SELECT = RESULTS / "baseline_robustness" / "selection_for_analysis"
PREFIX = RESULTS / "resources"
CHECKPOINTS = REPO / "mjcs" / "results" / "checkpoints"
OUT = RESULTS / "session_cost"
TASKS = ["h1", "m1", "m2"]
SEEDS = original.FINAL_SEEDS
GRADIENT = [*original.GRADIENT, "ewc"]
RATE = 50
MINUTES = [10, 60]
OVERHEAD = dict(h1=651264, m1=917504, m2=466944)
# GMACs per held-out session as printed in the paper, in task order.
REPORTED = dict(hdc=[32.3, 4.8, 21.5], readout_tag=[19.8, 7.1, 7.2],
                full_tag=[459, 236, 235], closed_linear=[4.1, 2.0, 2.2])


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path, inputs):
    raw = path.read_bytes()
    inputs[str(path.relative_to(REPO))] = hashlib.sha256(raw).hexdigest()
    return raw


def code_macs(method):
    """Per-bin multiplications of the two matrix products that the code adds to the decoder."""
    if not isinstance(method, engine.PriorMethod) or method.enc is None:
        return dict(inputs=0, dimension=0, outputs=0, encode=0, readout=0, total=0)
    k = method.W0.shape[0]
    W = method.base(method.phi(torch.zeros(1, k - 1 + method.model.features)).shape[1])
    # One bin multiplies a row vector by each matrix, once per matrix entry.
    project, block = method.enc.w, W[k:]
    return dict(inputs=project.shape[0], dimension=project.shape[1], outputs=block.shape[1],
                encode=project.numel(), readout=block.numel(), total=project.numel() + block.numel())


def totals(adapt, decode, minutes=MINUTES, rate=RATE):
    return {str(m): adapt + rate * 60 * m * decode for m in minutes}


def break_even(reference, hdc, overhead, rate=RATE):
    """Seconds of decoding after which the per-bin code cost has used up the adaptation saving."""
    return (reference - hdc) / (rate * overhead) if reference > hdc else None


def memory_split(memory, first=None):
    """Fixed scalars and the scalars added by each held-out session; pass first when the steps differ."""
    steps = [b - a for a, b in zip(memory, memory[1:])]
    if first is None:
        assert len(set(steps)) == 1, steps
        first = steps[0]
    return dict(fixed=memory[0] - first, per_session=[first, *steps], final=memory[-1])


# Head and Decoder repeat PriorMethod.predict and PriorMethod.run on one chunk for the profiler.
class Head(torch.nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.W = method.base(method.W0.shape[0] + 2 * method.dimension)

    def forward(self, gf):
        return (self.method.phi(gf).double() @ self.W).float()


class Decoder(torch.nn.Module):
    def __init__(self, method):
        super().__init__()
        self.model, self.head = method.model, Head(method)

    def forward(self, x):
        f, _ = self.model.encode(x)
        return self.head(torch.cat([self.model.readout[:-1](f)[0], f[0]], 1))


def profile(method):
    """Per-bin profiler counts of the head and of the whole decoding pass, as in verify_macs.py."""
    if FlopCountAnalysis is None:
        return None
    model, k = method.model, method.W0.shape[0] - 1

    def count(module, x):
        counter = FlopCountAnalysis(module, x).set_op_handle("aten::gru", gru_handle)
        counter.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        return counter.total() / BINS

    with torch.no_grad():
        head = count(Head(method), torch.zeros(BINS, k + model.features))
        last = count(model.readout[-1], torch.zeros(BINS, k))
        decode = count(Decoder(method), torch.zeros(1, BINS, model.config.channels))
    return dict(bins=BINS, head=head, last_layer=last, overhead=head - last, decode=decode)


def task_cost(task, inputs):
    selection = json.loads(read(SELECT / f"{task}.json", inputs))
    makers = original.methods(selection)
    names = {re.fullmatch(r"(.+)_s\d+", p.stem).group(1) for p in (STREAM / task / "full").glob("*.json")}
    assert len(names) == 14 and names == set(makers), names
    raw = read(CHECKPOINTS / task / "outer" / f"full_s{SEEDS[0]}.pt", inputs)
    digest = hashlib.sha256(raw).hexdigest()
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    c = Config(**saved["config"])
    model = Backbone(c)
    model.load_state_dict(saved["state"])
    model.eval()
    macs = engine.backbone_macs(model)
    forward = macs["encode"] + macs["head"]
    prefix = json.loads(read(PREFIX / f"{task}_prefix_manifest.json", inputs))
    D, width = selection["hdc"]["dimension"], model.readout[-1].in_features
    methods, code, counts = {}, None, None
    for name in sorted(names, key=list(makers).index):
        runs = [json.loads(read(STREAM / task / "full" / f"{name}_s{seed}.json", inputs)) for seed in SEEDS]
        for r, seed in zip(runs, SEEDS):
            assert (r["task"], r["variant"], r["method"], r["seed"]) == (task, "full", name, seed)
            assert r["backbone"]["macs"] == macs and r["memory"] == runs[0]["memory"]
            assert r["names"][r["held_in"]:] == [p["name"] for p in prefix]
            # summary.adapt_macs is the mean over held-out sessions, not a stream total.
            assert len(r["adapt_macs"]) == len(prefix)
            assert r["summary"]["adapt_macs"] == float(np.mean(r["adapt_macs"]))
            assert name not in selection["gradient"] or r["config"] == selection["gradient"][name]
        assert runs[0].get("checkpoint_sha256", digest) == digest
        method = makers[name]()
        if isinstance(method, engine.PriorMethod):
            method.start(model, [], c, SEEDS[0])
            d = width + 1 + (2 * D if method.enc is not None else 0)
            assert all(s["d"] == d for r in runs for s in r["solver_records"])
        extra = code_macs(method)
        if extra["total"]:
            n = model.features if selection["hdc"]["source"] == "state" else width
            assert extra["total"] == n * D + 2 * D * c.outputs == OVERHEAD[task]
            code = code or extra
            assert extra == code
            counts = counts or profile(method)
        steps, first = np.diff(runs[0]["memory"]).tolist(), None
        if len(set(steps)) > 1:
            # Replay keeps the inputs, targets and fit mask of every prefix bin.
            kept = [p["prefix_bins"] * (c.channels + c.outputs + 1) for p in prefix]
            assert kept[1:] == steps
            first = kept[0]
        adapt = float(np.mean([r["summary"]["adapt_macs"] for r in runs]))
        decode = forward + extra["total"]
        methods[name] = dict(adapt_macs=adapt, decode_macs=decode, total_macs=totals(adapt, decode),
                             memory=memory_split(runs[0]["memory"], first))
    for name, values in REPORTED.items():
        value = values[TASKS.index(task)]
        assert abs(methods[name]["adapt_macs"] / 1e9 - value) < (0.5 if isinstance(value, int) else 0.05), (task, name)
    if counts is not None:
        assert counts["overhead"] == code["total"] + c.outputs
        counts.update(bias_products=c.outputs, overhead_ratio=counts["overhead"] / code["total"],
                      decode_analytic=forward + code["total"],
                      decode_ratio=counts["decode"] / (forward + code["total"]))
        assert abs(counts["decode_ratio"] - 1) < 0.004
    even = {}
    for name in GRADIENT:
        seconds = break_even(methods[name]["adapt_macs"], methods["hdc"]["adapt_macs"], code["total"])
        even[name] = None if seconds is None else dict(seconds=seconds, hours=seconds / 3600)
    return dict(channels=c.channels, outputs=c.outputs, held_out_sessions=len(prefix), backbone_macs=macs,
                code=dict(source=selection["hdc"]["source"], **code), profile=counts,
                methods=methods, break_even=even)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "summary.json")
    args = ap.parse_args()
    inputs = {}
    tasks = {task: task_cost(task, inputs) for task in TASKS}
    profiled = FlopCountAnalysis is not None
    files = [Path(__file__).resolve(), *[REPO / "mjcs" / "code" / f"{n}.py" for n in ["engine", "model", "run", "data"]]]
    if profiled:
        files.append(REPO / "mjcs" / "code" / "verify_macs.py")
    out = dict(
        analysis="adaptation, decoding and session-total MACs per held-out session",
        bins_per_second=RATE, minutes=MINUTES, seeds=SEEDS,
        definitions=dict(
            adapt_macs="mean over seeds of summary.adapt_macs, itself the mean over held-out sessions",
            decode_macs="per bin: backbone encode plus readout, plus code.total for the code methods",
            total_macs="adapt_macs plus decode_macs times the bins decoded in the stated minutes",
            break_even="decoding time at which adaptation plus decoding MACs of hdc equal those of the "
                       "gradient method, hdc having the smaller total before it; null when that method "
                       "adapts with no more MACs than hdc",
            memory="scalars: fixed is the first entry of the memory list minus one session increment, "
                   "per_session the scalars added by each held-out session, final the last entry",
            profile="per bin: head is phi times the head matrix, last_layer the pretrained last readout "
                    "layer it replaces, overhead their difference, which exceeds code.total by the "
                    "bias_products of the constant column; decode is the whole pass"),
        check=(f"fvcore {fvcore.__version__} FlopCountAnalysis on the head and the whole decoding pass"
               if profiled else "multiplications counted from the shapes of the two matrices"),
        tasks=tasks,
        sources=[dict(path=str(p.relative_to(REPO)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
        inputs=[dict(path=p, sha256=s) for p, s in sorted(inputs.items())])
    write(args.out, out)
    for task, row in tasks.items():
        even = {k: v and round(v["seconds"], 1) for k, v in row["break_even"].items()}
        print(json.dumps(dict(task=task, overhead=row["code"]["total"], hdc_decode=row["methods"]["hdc"]["decode_macs"],
                              break_even_seconds=even)), flush=True)
    print(args.out)


if __name__ == "__main__":
    main()
