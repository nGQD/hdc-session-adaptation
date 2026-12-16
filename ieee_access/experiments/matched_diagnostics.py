"""Session diagnostics of the fit stage at the duration-matched selection, checked against the matched stream records.

The selection and stream roots of session_diagnostics are replaced for the run only; records and summary keep its layout.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import torch
import session_diagnostics as sd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'matched_diagnostics'
SELECT = HERE / 'results' / 'matched_selection' / 'selection'
STREAM = HERE / 'results' / 'matched_selection' / 'stream'
STAGE = 'fit'
TASKS = ['m2']
IDENTITY, CHECK, CONFIGURATION = sd.identity, sd.check, sd.configuration


def identity(task, seed):
    """Identity of session_diagnostics with this file as the runner; adds the diagnostics module and the selection and stream roots read."""
    ident = IDENTITY(task, seed)
    ident['implementation_sha256'][Path(sd.__file__).name] = ident['runner_sha256']
    return dict(ident, runner_sha256=sd.br.digest(__file__), selection_file=os.path.relpath(sd.SELECT / f'{task}.json', sd.ROOT),
                stream_root=os.path.relpath(sd.STREAM, sd.ROOT))


def check(ctx, name, pred):
    """Stream check of session_diagnostics; matched records of the closed-form methods store their configuration without the kind key."""
    stored = lambda sel, method: {k: v for k, v in CONFIGURATION(sel, method).items() if k != 'kind'}
    with patch.object(sd, 'configuration', stored):
        return CHECK(ctx, name, pred)


@contextmanager
def matched(tasks=None):
    """session_diagnostics reading the matched selection and stream records, limited to the fit stage and the given tasks."""
    with patch.multiple(sd, SELECT=SELECT, STREAM=STREAM, TASKS=list(tasks or sd.TASKS), STAGES={STAGE: sd.STAGES[STAGE]},
                        FIXED=[*sd.FIXED, 'selection_file', 'stream_root'], identity=identity, check=check):
        yield sd


def missing(task, seeds):
    """Matched stream records that the check of a task needs and that do not exist."""
    paths = [STREAM / task / 'full' / f'{name}_s{seed}.json' for seed in seeds for name in sd.STAGES[STAGE]]
    return [path for path in paths if not path.exists()]


def run(tasks, seeds, out):
    for task in tasks:
        absent = missing(task, seeds)
        if absent:
            raise SystemExit(f'{task}: {len(absent)} matched stream records are missing, the first is {absent[0]}')
    with matched():
        for task in tasks:
            for seed in seeds:
                sd.process(task, seed, [STAGE], out)


def summary(out, tasks=()):
    """Summary of session_diagnostics over the given tasks and those that have fit records under out."""
    tasks = [task for task in sd.TASKS if task in tasks or any((out / STAGE).glob(f'{task}_s*.json'))]
    with matched(tasks):
        sd.summary(out)
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', nargs='+', choices=sd.TASKS, default=TASKS)
    ap.add_argument('--seeds', nargs='+', type=int, default=sd.SEEDS)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    torch.set_num_threads(4)
    run(args.task, args.seeds, args.out)
    summary(args.out, args.task)


if __name__ == '__main__':
    main()
