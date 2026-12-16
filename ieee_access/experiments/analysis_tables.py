#!/usr/bin/env python3
"""Render the cost, timing and matched-selection tables from their analysis records.

Each table is written only when its record exists, and every input and output is listed with its hash.
"""
import argparse
import json
import os
from pathlib import Path

from paper_tables import GROUPS, LABEL, MAIN, STRUT, TASKS, bold, float_table, gmacs, line, rules, sha, span, tabular, tex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
TIMED = ['hdc', 'closed_linear', 'readout_tag', 'finetune_full', 'hdc_primal']
TIMED_LABEL = dict(LABEL, hdc_primal='HDC (feature-space solve)')
MATCHED = ['frozen', 'finetune_full', 'replay', 'full_tag', 'readout_tag', 'closed_linear', 'hdc']


def read(path, inputs):
    inputs[os.path.relpath(path.resolve(), ROOT)] = sha(path)
    return json.loads(path.read_text())


def aligned(cells):
    """Give integers the width of one decimal so that units line up in a right-aligned column."""
    if not any('.' in c for c in cells):
        return list(cells)
    return [c if '.' in c else c + r'\phantom{.0}' for c in cells]


def columns(rows):
    return [aligned(col) for col in zip(*rows)]


def heads(names):
    top = line('', *[[span(len(TASKS), 'c', bold(n))] for n in names])
    return [r'\hline', top, rules(2, [len(TASKS)] * len(names)),
            line(STRUT + bold('Method'), *[[span(1, 'c', bold(t.upper())) for t in TASKS] for _ in names]), r'\hline']


def cost(inputs):
    rec = read(RESULTS / 'session_cost' / 'summary.json', inputs)['tasks']
    groups = [(title, names) for title, names in GROUPS if set(names) <= set(MAIN)]
    order = [name for _, names in groups for name in names]
    assert sorted(order) == sorted(MAIN) and all(set(rec[t]['methods']) == set(MAIN) for t in TASKS)
    cells = []
    for pick in [lambda m: gmacs(m['adapt_macs'] / 1e9), lambda m: f"{m['decode_macs'] / 1e6:.2f}",
                 lambda m: gmacs(m['total_macs']['10'] / 1e9), lambda m: gmacs(m['total_macs']['60'] / 1e9)]:
        cells.append(list(zip(*columns([[pick(rec[t]['methods'][name]) for t in TASKS] for name in order]))))
    names = ['Adaptation', 'Decoding per bin', 'Total, 10~min', 'Total, 60~min']
    width = 1 + len(names) * (len(TASKS) + 1) - 1
    lines = heads(names)
    for title, members in groups:
        if title:
            lines.append(line(span(width, 'l', rf'\textit{{{title}}}')))
        lines += [line(LABEL[name], *[c[order.index(name)] for c in cells]) for name in members]
    lines.append(r'\hline')
    for task in TASKS:
        code, methods = rec[task]['code'], rec[task]['methods']
        assert code['total'] == code['inputs'] * code['dimension'] + 2 * code['dimension'] * code['outputs']
        for name in order:
            extra = code['total'] if name.startswith('hdc') else 0
            assert methods[name]['decode_macs'] == methods['frozen']['decode_macs'] + extra, (task, name)
    caption = ('Analytic cost at the primary selection: adaptation per held-out session, decoding per 20~ms bin '
               'from (\\ref{eq:cdec}), and the total for a session with 10 and 60~min of decoding at 50 bins per '
               'second. Adaptation costs and totals are in GMACs, and decoding per bin is in millions of MACs. Closed-form '
               'adaptation counts include dense Gram products and the smaller primal or dual factorization; shared-head '
               'accumulation remains primal. Values below 100~GMACs have one decimal; cost ratios use unrounded counts. '
               'Frozen gives the cost of decoding with the pretrained model alone. Pareto frequencies are reported in the '
               'supplementary material.')
    spec = 'l' + 'c'.join(['r' * len(TASKS)] * len(names))
    return float_table(caption, 'macs', [tabular(spec, lines)]), len(order)


def resources(inputs):
    path = RESULTS / 'session_timing' / 'summary.json'
    rows = {(r['device'], r['task'], r['method']): r for r in read(path, inputs)}
    for task in TASKS:
        for name in TIMED:
            assert rows['cuda', task, name]['complete_rotation'], (task, name)
    groups = []
    for pick in [lambda r: f"{r['first_s']:.3f}", lambda r: f"{r['recurring_s']:.3f}",
                 lambda r: f"{r['max_peak_bytes'] / 2 ** 20:,.1f}"]:
        groups.append([[pick(rows['cuda', t, name]) for t in TASKS] for name in TIMED])
    lines = heads(['First update (s)', 'Recurring update (s)', 'Peak memory (MiB)'])
    lines += [line(TIMED_LABEL[name], *[g[i] for g in groups]) for i, name in enumerate(TIMED)] + [r'\hline']
    caption = ('Measured adaptation time and peak allocated graphics processing unit (GPU) tensor memory. Each process first '
               'runs a start-up pass with two optimizer steps and one double-precision solve, and the session adapted first '
               'rotates over fresh processes. First update is the time of a session in the first position and recurring '
               'update the median time in later positions, both averaged over sessions; memory is the largest peak across '
               'sessions and processes. Each update starts from the pretrained model and includes method initialization, the '
               'complete normalized prefix pass, and adaptation; data loading and normalization are outside the timer. HDC '
               '(feature-space solve) factorizes the code-dimension system for every prefix.')
    spec = 'l' + 'c'.join(['r' * len(TASKS)] * 3)
    return float_table(caption, 'resources', [tabular(spec, lines)]), len(TIMED)


def matched(inputs):
    rec = read(RESULTS / 'matched_selection' / 'summary.json', inputs)['tasks']
    groups = []
    for selection in ['primary', 'matched']:
        for key in ['acc', 'acc_held_out']:
            groups.append([[tex(rec[t][name][selection][key]) for t in TASKS] for name in MATCHED])
    lines = [r'\hline', line('', [span(2 * len(TASKS) + 1, 'c', bold('Primary selection'))],
                             [span(2 * len(TASKS) + 1, 'c', bold('Duration-matched selection'))]),
             rules(2, [2 * len(TASKS) + 1] * 2),
             line('', *[[span(len(TASKS), 'c', bold(n))] for n in ['ACC', 'Held-out $R^2$'] * 2]),
             rules(2, [len(TASKS)] * 4),
             line(STRUT + bold('Method'), *[[span(1, 'c', bold(t.upper())) for t in TASKS] for _ in range(4)]), r'\hline']
    width = 1 + 4 * (len(TASKS) + 1) - 1
    for title, names in GROUPS:
        members = [name for name in MATCHED if name in names]
        if members and title:
            lines.append(line(span(width, 'l', rf'\textit{{{title}}}')))
        lines += [line(LABEL[name], *[g[MATCHED.index(name)] for g in groups]) for name in members]
    lines.append(r'\hline')
    caption = ('Outer results under the primary selection and under the duration-matched selection, in which the inner '
               'pseudo-new sessions are cut to the median length of the held-out sessions. Means over 10 seeds; Frozen has '
               'no selected hyperparameters.')
    spec = 'l' + 'c'.join(['r' * len(TASKS)] * 4)
    return float_table(caption, 'matched', [tabular(spec, lines)]), len(MATCHED)


EMIT = dict(cost=cost, resources=resources, matched=matched)
SOURCE = dict(cost='session_cost', resources='session_timing', matched='matched_selection')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--only', nargs='+', choices=list(EMIT), default=list(EMIT))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs, outputs, counts = {}, {}, {}
    for name in args.only:
        if not (RESULTS / SOURCE[name] / 'summary.json').exists():
            continue
        text, counts[name] = EMIT[name](inputs)
        (args.output_dir / f'{name}.md').write_text(text)
        outputs[f'{name}.md'] = sha(args.output_dir / f'{name}.md')
    report = dict(source_sha256=sha(Path(__file__).resolve()), row_counts=counts, inputs=inputs, outputs=outputs)
    path = args.output_dir / 'analysis_tables_provenance.json'
    if path.exists():
        old = json.loads(path.read_text())
        keep = [n for n in old['row_counts'] if n not in counts and (args.output_dir / f'{n}.md').exists()]
        for n in keep:
            report['row_counts'][n] = old['row_counts'][n]
            report['outputs'][f'{n}.md'] = old['outputs'][f'{n}.md']
        used = {os.path.relpath((RESULTS / SOURCE[n] / 'summary.json').resolve(), ROOT) for n in keep}
        report['inputs'].update({k: v for k, v in old['inputs'].items() if k in used})
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output_dir), rows=report['row_counts'])))


if __name__ == '__main__':
    main()
