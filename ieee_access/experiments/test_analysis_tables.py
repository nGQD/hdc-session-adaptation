"""CPU checks of the cost, timing and matched-selection tables against their records."""
import json
import re

import analysis_tables as at
import paper_tables as pt
from test_paper_tables import bare, number, rows

RESULTS = at.RESULTS


def emit(name):
    inputs = {}
    text, count = at.EMIT[name](inputs)
    assert text.startswith('\\begin{table*}[!t]\n\\caption{') and text.endswith('\\end{table*}\n')
    assert text.isascii() and text.count('$') % 2 == 0 and text.count('{') == text.count('}')
    assert not re.search(r'\{\{|\[@|<<|---|\n\n', text) and len(inputs) == 1
    return text, count


def body(text, count):
    """Method rows of a float: those whose first cell is a method name."""
    names = set(at.TIMED_LABEL.values())
    found = [r for r in rows(text) if r[0] in names]
    assert len(found) == count
    return found


def test_cost_table_follows_record():
    text, count = emit('cost')
    assert count == len(pt.MAIN) == 14 and text.count('\\label{') == 1 and '\\label{tab:macs}' in text
    record = json.loads((RESULTS / 'session_cost/summary.json').read_text())['tasks']
    order = [name for _, names in pt.GROUPS for name in names if name in pt.MAIN]
    printed = body(text, count)
    assert [r[0] for r in printed] == [pt.LABEL[name] for name in order]
    assert [bare(r[0])[len('\\textit{'):-1] for r in rows(text) if 'textit' in r[0]] == [t for t, _ in pt.GROUPS[1:3]]
    for name, cells in zip(order, printed):
        values = [c for c in cells[1:] if c]
        assert len(values) == 4 * len(pt.TASKS)
        for k, task in enumerate(pt.TASKS):
            method = record[task]['methods'][name]
            adapt, decode, short, hour = (values[group * len(pt.TASKS) + k] for group in range(4))
            assert bare(adapt) == pt.gmacs(method['adapt_macs'] / 1e9)
            assert abs(number(decode) - method['decode_macs'] / 1e6) <= 0.005 and re.fullmatch(r'\d\.\d\d', decode)
            for cell, minutes in [(short, '10'), (hour, '60')]:
                total = method['adapt_macs'] + method['decode_macs'] * record_bins(minutes)
                assert abs(total - method['total_macs'][minutes]) <= 1e-9 * total
                assert bare(cell) == pt.gmacs(total / 1e9)
            for cell in (adapt, short, hour):
                assert re.fullmatch(r'0|\d{1,2}\.\d|\d{3}|\d{1,3},\d{3}', bare(cell))
    # Padding appears only in columns that mix integers and decimals.
    for column in zip(*[[c for c in r[1:] if c] for r in printed]):
        mixed = any('.' in bare(c) for c in column) and any('.' not in bare(c) for c in column)
        assert all(c.endswith(r'\phantom{.0}') == (mixed and '.' not in bare(c)) for c in column)


def record_bins(minutes):
    return 50 * 60 * int(minutes)


def test_resources_table_follows_record():
    text, count = emit('resources')
    assert count == len(at.TIMED) == 5 and text.count('\\label{') == 1 and '\\label{tab:resources}' in text
    record = {(r['device'], r['task'], r['method']): r for r in json.loads((RESULTS / 'session_timing/summary.json').read_text())}
    printed = body(text, count)
    assert [r[0] for r in printed] == [at.TIMED_LABEL[name] for name in at.TIMED]
    for name, cells in zip(at.TIMED, printed):
        values = [bare(c) for c in cells[1:] if c]
        assert len(values) == 3 * len(pt.TASKS)
        for k, task in enumerate(pt.TASKS):
            group = record['cuda', task, name]
            assert group['complete_rotation'] and group['repetitions'] == 2 * len(group['sessions'])
            first, recurring, peak = (values[column * len(pt.TASKS) + k] for column in range(3))
            assert first == f"{group['first_s']:.3f}" and recurring == f"{group['recurring_s']:.3f}"
            assert number(peak) == round(group['max_peak_bytes'] / 2 ** 20, 1) and re.fullmatch(r'\d{1,3}(,\d{3})*\.\d', peak)


def test_cost_table_matches_adaptation_costs_of_the_study():
    record = json.loads((RESULTS / 'session_cost/summary.json').read_text())['tasks']
    for task in pt.TASKS:
        aggregate = pt.read(RESULTS / 'revised_study/stats' / f'{task}_aggregate.json')
        for name in pt.MAIN:
            mean = aggregate[name]['adapt_macs']['mean']
            assert abs(record[task]['methods'][name]['adapt_macs'] - mean) <= 1e-9 * max(mean, 1)


if __name__ == '__main__':
    for name, check in sorted(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)


def test_matched_table_follows_record():
    text, count = emit('matched')
    assert count == len(at.MATCHED) == 7 and text.count('\\label{') == 1 and '\\label{tab:matched}' in text
    record = json.loads((RESULTS / 'matched_selection/summary.json').read_text())['tasks']
    order = [name for _, names in pt.GROUPS for name in names if name in at.MATCHED]
    printed = body(text, count)
    assert [r[0] for r in printed] == [pt.LABEL[name] for name in order]
    assert [bare(r[0])[len('\\textit{'):-1] for r in rows(text) if 'textit' in r[0]] == [t for t, _ in pt.GROUPS[1:3]]
    for name, cells in zip(order, printed):
        values = [c for c in cells[1:] if c]
        assert len(values) == 4 * len(pt.TASKS)
        for group, (selection, key) in enumerate([(s, k) for s in ['primary', 'matched'] for k in ['acc', 'acc_held_out']]):
            for k, task in enumerate(pt.TASKS):
                assert abs(number(values[group * len(pt.TASKS) + k]) - record[task][name][selection][key]) <= 5e-4
