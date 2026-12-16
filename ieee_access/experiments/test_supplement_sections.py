#!/usr/bin/env python3
"""Checks of the supplement against the saved records and against schema fixtures."""
import datetime
import functools
import importlib.util
import json
import math
from pathlib import Path
import re
import tempfile

import build_supplement as bs
import numpy as np
import paper_tables as pt
from scipy import stats
import session_timing
import supplement_sections as ss
from build_supplement import num
from matplotlib.colors import same_color

try:
    from falcon_challenge.config import H1_NEW_TO_OLD
except ImportError:
    # The records-only environment does not install the benchmark loader; the session names are then checked against the data manifest alone.
    H1_NEW_TO_OLD = None

SECTIONS =['bounds', 'timing', 'update', 'cost', 'fixed', 'diagnostics', 'reuse', 'restart', 'dose', 'minival', 'matched']
E_NOTATION = re.compile(r'(?<![\w.])\d+(?:\.\d+)?[eE][+-]?\d+')
HYPHEN = re.compile(r'(?<![\w.])-(?=\d)')
UPRIGHT = re.compile(r'(?<![\w\\{}\[(])[pPt](?![\w}{\](])')
TAGGED = ['full_tag', 'readout_tag']
METHOD = {label: method for method, label in pt.LABEL.items()}
SIDES = ['with_duplicates', 'without_duplicates']
STORED = ['hdc', 'closed_linear', 'finetune_full', 'replay']
KEPT = ['frozen', 'full_tag', 'readout_tag', 'last_tag', 'closed_linear', 'closed_zero', 'hdc', 'hdc_zero', 'hdc_bound']
FRACTIONS = [0.125, 0.25, 0.5]
SHARES = [0.25, 0.5, 1.0]
# Sessions of the stream fixtures, of which the first 2 are held-in.
FIXTURE = dict(h1=['S0', 'S1', 'S2', 'S3', 'S4'], m1=['20120924', '20120926', '20121004', '20121017', '20121024'],
               m2=['20201019', '20201020', '20201030', '20201118', '20201119'])
# Labeled bins of the held-out sessions of the stream fixtures by fraction. The second M1 session has none at the first fraction.
LABELED = dict(h1=[[300, 310, 320], [600, 620, 640], [1200, 1240, 1280]], m1=[[131, 0, 333], [391, 130, 517], [520, 523, 517]],
               m2=[[150, 160, 170], [300, 320, 340], [600, 640, 680]])
MAINLINE = ['primary', 'matched']
SELECTION = dict(primary='Primary', matched='Duration-matched')
MARK = r'\rlap{$^{\ast}$}'
TIMED = {'HDC (feature-space solve)': 'hdc_primal', **METHOD}
DEVICE = dict(GPU='cuda', CPU='cpu')
# Held-out sessions of the timing records, in stream order.
HELD_OUT = dict(h1=[f'S{i}' for i in range(6, 13)], m1=['20121004', '20121017', '20121024'], m2=['20201030', '20201118', '20201119', '20201124'])
# The schema fixtures of the generator read the engine statistics under mjcs/results/stats, which the archive does not include.
FIXTURES = [True, False] if (pt.ROOT / 'mjcs/results/stats').is_dir() else [False]


@functools.lru_cache(None)
def made():
    """Lines and records of every section of supplement_sections.py, through the wiring of the generator."""
    return bs.sections(ss.STUDY, ss.ENDPOINT)


def built(name):
    return made()[name]


@functools.lru_cache(None)
def document(fixture=False):
    """LaTeX source of the supplement, from the saved records or from the schema fixtures of the generator."""
    if fixture:
        data = bs.load_all(bs.ROOT / 'mjcs/results', bs.RESULTS / 'endpoint_analysis/endpoint_analysis.json', True)
        return bs.render(data, True)
    data = bs.load_all(ss.STUDY, ss.ENDPOINT)
    data['sections'] = {name: lines for name, (lines, _) in made().items()}
    return bs.render(data)


@functools.lru_cache(None)
def outer(side, task, method):
    """Stream records of a method under the primary or the duration-matched selection, by seed."""
    folder = (ss.STUDY if side == 'primary' else ss.MATCHED) / 'stream' / task / 'full'
    return tuple(load(folder / f'{method}_s{seed}.json') for seed in pt.SEEDS)


def averaged(side, task, method, key):
    return float(np.mean([r['summary'][key] for r in outer(side, task, method)]))


def holm(p):
    """Holm adjustment of a family of p values."""
    adjusted, top = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        top = max(top, (len(p) - rank) * p[i])
        adjusted[i] = min(top, 1.0)
    return adjusted


def joined(name):
    return '\n'.join(built(name)[0])


def parsed(text):
    """Caption and body rows of every table in LaTeX source. A minus sign is read as a hyphen, and a group line is a row of 1 cell."""
    found = re.findall(r'\\caption\{(.*?)\}\\\\\n.*?\\bottomrule\\endfoot\n(.*?)\n\\end\{longtable\}', text, flags=re.S)
    return [(caption, [re.sub(r' \\\\\*?$', '', row).replace('$-$', '-').split(' & ') for row in body.splitlines()]) for caption, body in found]


def heads(lines):
    """Header cells of every table among the lines."""
    return [row[:-3].split(' & ') for row in re.findall(r'\\toprule\n(.*)\n\\midrule\\endfirsthead', '\n'.join(lines))]


def after(record):
    """Scores of the held-out sessions of a stream record immediately after the update on each of them."""
    k = record['held_in']
    return [record['R'][j + 1][k + j] for j in range(len(record['names']) - k)]


def stream(task, final, own=None, **fields):
    """Stream record from the final scores of the held-out sessions and their scores after each update. TEST ONLY numbers."""
    names, k = FIXTURE[task], len(FIXTURE[task]) - len(final)
    R = np.zeros((len(final) + 1, len(names)))
    for j, score in enumerate(final if own is None else own):
        R[j + 1, k + j] = score
    R[-1, k:] = final
    summary = dict(acc_held_out=float(R[-1, k:].mean()), plasticity=float(np.mean([R[j + 1, k + j] for j in range(len(final))])))
    return dict(task=task, names=names, held_in=k, R=R.tolist(), summary=summary, **fields)


def worded(text):
    """Body of a document with every formula replaced: a minus sign by MINUS, any other formula by a space."""
    body = text.split(r'\begin{document}', 1)[1]
    return re.sub(r'(?<!\\)\$(?:[^$\\]|\\.)*\$', lambda m: 'MINUS' if m.group(0) == '$-$' else ' ', body)


def bodies(lines):
    """Body rows of every table among the lines, as lists of cells."""
    return [rows for _, rows in parsed('\n'.join(lines))]


def scientific(value):
    """A positive number as a power of ten, computed without the helper of the generator."""
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa, ten = round(value / 10 ** exponent, 6), '10' if exponent == 1 else f'10^{{{exponent}}}'
    if exponent == 0:
        return f'${mantissa:g}$'
    return '$' + (ten if mantissa == 1 else f'{mantissa:g}\\times{ten}') + '$'


def tables(name):
    return bodies(built(name)[0])


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def refused(section, **paths):
    try:
        section(**paths)
    except AssertionError:
        return True
    return False


def rejected(section, **paths):
    """Whether a section refuses its records, by its own checks or by the validation of session_timing.py."""
    try:
        section(**paths)
    except (AssertionError, ValueError):
        return True
    return False


def band(x):
    """Mean with the two-sided 95% t half-width, formatted as in the tables."""
    half = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / math.sqrt(len(x))
    return f'{num(np.mean(x), 3)} ({num(half, 3)})'


def stated(cells):
    return [f"{num(c['mean'], 3)} ({num(c['half_width'], 3)})" for c in cells]


def shifts(m):
    """Cells of one method in the table of scores with and without the duplicated bins."""
    return [cell for key in ['acc', 'column_final'] for cell in [*[num(m[key][side], 4) for side in SIDES], num(m[key]['mean_difference'], 4)]]


def clean(name, lines):
    text = '\n'.join(lines)
    assert 'nan' not in text.lower() and 'None' not in text and 'n/a' not in text, name
    assert not re.search(r'(?<!session-)(?<!Session-)(?<![Uu]n)tagged', text), name
    assert not E_NOTATION.search(text) and 'R-squared' not in text, name
    assert not re.search(r'\d (?:ms|s|min|h)\b', text) and not re.search(r'\d+ (?:seconds|minutes|hours)\b', text), name


def test_bounds_equal_records_and_manuscript():
    endpoint, yard = load(ss.ENDPOINT), load(ss.YARDSTICKS)
    alpha, margins = endpoint['protocol']['alpha'], endpoint['protocol']['margins']
    printed = [re.sub(r'\\rlap\{\\textsuperscript\{\w\}\}', '', line).split(' & ') for line in ss.TOST.read_text().splitlines()]
    shown = tables('bounds')
    pairs = [(task, ref) for task in pt.TASKS for ref in pt.REFERENCES]
    for table, (name, key, column) in zip(shown, [('stream_acc', 'acc', 3), ('held_out_r2', 'acc_held_out', 6)]):
        assert len(table) == len(pairs) == 12
        for row, (task, ref) in zip(table, pairs):
            hdc, other = [[load(ss.STUDY / 'stream' / task / 'full' / f'{m}_s{seed}.json')['summary'][key] for seed in pt.SEEDS]
                          for m in ['hdc', ref]]
            low = pt.lower_bound(np.subtract(hdc, other), alpha, len(pairs))
            met = [m for m in margins if low > -m]
            assert row[:2] == [task.upper(), pt.LABEL[ref]] and row[4] == num(low) and row[5] == (num(met[0], 2) if met else 'none')
            cells = [c for c in printed if c[:2] == row[:2]]
            assert len(cells) == 1 and cells[0][column] == pt.tex(low), (task, ref, name)
            if name == 'held_out_r2' and ref in TAGGED:
                assert math.isclose(low, yard['tasks'][task]['held_out_bounds'][f'hdc_minus_{ref}']['lower_bound'], abs_tol=1e-12)
    for row, (task, ref) in zip(shown[2], [(task, ref) for task in pt.TASKS for ref in TAGGED]):
        y = yard['tasks'][task]
        assert row == [task.upper(), pt.LABEL[ref], *[num(y['methods'][m]['held_out_seed_sd']) for m in ['hdc', ref]],
                       *[num(y['held_out_bounds'][f'{m}_minus_{ref}'][k]) for m in ['frozen', 'closed_linear']
                         for k in ['difference', 'lower_bound']]]


def test_row_counts():
    cost, summary = load(ss.COST), load(ss.DIAGNOSTICS / 'summary.json')
    held_out = {task: summary['tasks'][task]['fit']['held_out'] for task in pt.TASKS}
    assert list(made()) == SECTIONS and [len(t) for t in tables('bounds')] == [12, 12, 6]
    scored = tables('update')
    assert [len(t) for t in scored] == [14 + 2] * 3 and [len(t[0]) for t in scored] == [1 + len(held_out[task]) + 1 for task in pt.TASKS]
    methods, even = tables('cost')
    assert len(pt.MAIN) == 14 and len(methods) == 3 * 14 and len(even) == 7
    for i, task in enumerate(pt.TASKS):
        assert [row[:2] for row in methods[14 * i:14 * i + 14]] == [[task.upper(), pt.LABEL[m]] for m in pt.MAIN]
    missing = sum(time is None for task in pt.TASKS for time in cost['tasks'][task]['break_even'].values())
    assert sum(cell == 'none' for row in even for cell in row) == missing
    sessions, *thirds = tables('diagnostics')
    assert [len(v) for v in held_out.values()] == [7, 3, 4] and len(sessions) == 14 and [len(t) for t in thirds] == [4 * 7, 4 * 3, 4 * 4]
    assert len(sessions[0]) == 13 and [len(t[0]) for t in thirds] == [8, 8, 10]
    # Rows of one session stay on one page: every row of a session but its last forbids a page end.
    kept = {name: joined(name).count(' \\\\*\n') for name in SECTIONS}
    assert kept == dict(dict.fromkeys(SECTIONS, 0), timing=2 * 14, diagnostics=3 * 14, dose=6 * (4 + 3),
                        matched=3 * 6 + 3 * 5 + 3 * 12 + 3 * 1 + 4 * 1 + 4 * 7)
    assert [row[:2] for row in sessions] == [[task.upper(), name] for task in pt.TASKS for name in held_out[task]]
    means, reused = tables('reuse')
    assert len(means) == 3 * 2 and len(reused) == 2 * sum(len(v) - 1 for v in held_out.values()) == 22
    assert [int(row[2]) for row in means] == [len(held_out[task]) - 1 for task in pt.TASKS for _ in range(2)]
    windows, = tables('restart')
    assert len(windows) == 3 * (1 + 2 * 7) and all(len(row) == 9 for row in windows)
    assert [row[3:] for row in windows if row[1] == 'Sessions pooled'] == [['7'] * 6, ['2'] * 5 + ['3'], ['4'] * 6]
    assert [len(t) for t in tables('dose')] == [3 * 7, 3 * 7, 3 * 6, 4 * 7, 3 * 7, 14, 3 + 6 * 3 + 1]
    located, rerun = tables('minival')
    assert len(located) == 6 + 1 and [row[0] for row in rerun] == [pt.LABEL[m] for m in pt.MAIN]
    gradient, closed, controls, *rest = tables('matched')
    assert [len(gradient), len(closed), len(controls)] == [3 * 7, 3 * 6, 2 + 3 * 2 + 3 * 3]
    assert [len(t) for t in rest] == [14 + 2] * 3 + [12, 12, 6, 3 * 13, 3 * 2, 3 * 2, 4 * 2, 4 * 4 * 2]
    assert [len(t) for t in tables('timing')] == [8 + 2, 3 * 5 + 3 * 3, 2 * 2 * 14, 3 * 2]


def test_values_equal_summary():
    summary = load(ss.DIAGNOSTICS / 'summary.json')['tasks']
    for row in tables('diagnostics')[0]:
        r2 = {m: summary[row[0].lower()]['fit']['methods'][m]['sessions'][row[1]]['r2'] for m in ['frozen', 'hdc']}
        assert row[8:] == [*[num(r2[m][part]['mean'], 3) for m in ['frozen', 'hdc'] for part in ['prefix', 'suffix']],
                           num(r2['hdc']['suffix']['mean'] - r2['frozen']['suffix']['mean'], 3)]
    apart = []
    for task, table in zip(pt.TASKS, tables('diagnostics')[1:]):
        fit = summary[task]['fit']
        assert [row[:2] for row in table] == [[name, part] for name in fit['held_out'] for part in ['Prefix', 'Third 1', 'Third 2', 'Third 3']]
        for name, part, bins, *cells in table:
            session, r2 = fit['sessions'][name], {m: fit['methods'][m]['sessions'][name]['r2'] for m in ss.FITTED}
            variance, traced = session['target_variance'], task == ss.TRACED
            if part == 'Prefix':
                assert bins == f"{session['labeled_prefix_bins']:,}" and cells[:5] == [num(r2[m]['prefix']['mean'], 3) for m in ss.FITTED]
                assert cells[5:] == [''] * (len(variance['prefix']) if traced else 0)
                continue
            i = int(part[-1]) - 1
            assert bins == f"{session['third_bins'][i]:,}" and cells[:5] == [num(r2[m]['thirds']['mean'][i], 3) for m in ss.FITTED]
            assert cells[5:] == ([num(a / b, 2) for a, b in zip(variance['thirds'][i], variance['prefix'])] if traced else [])
        frozen = [fit['methods']['frozen']['sessions'][name]['r2'] for name in fit['held_out']]
        apart.append(f"{num(np.mean([abs(r['prefix']['mean'] - r['suffix']['mean']) for r in frozen]), 3)} on {task.upper()}")
    assert f'differ in absolute value by {apart[0]}, {apart[1]}, and {apart[2]}.' in built('diagnostics')[0][1]
    for row in tables('reuse')[1]:
        cells = summary[row[0].lower()]['reuse']['methods'][METHOD[row[1]]]['sessions'][row[2]]
        assert row[4:] == [num(cells[k]['mean'], 3) for k in ['frozen', 'own', 'previous']]
    keys = [f'elapsed_{k}' for k in [50, 100, 250, 500, 1000]] + ['suffix']
    for row in tables('restart')[0]:
        if row[2]:
            kind = dict(carried='carried', change='restarted_minus_carried')[row[2]]
            cells = summary[row[0].lower()]['reset']['methods'][METHOD[row[1]]]['pooled'][kind]
            assert row[3:] == [num(cells[k]['mean'], 3) for k in keys]


def test_input_shift_equals_records():
    sessions, shift = tables('diagnostics')[0], {}
    for task in pt.TASKS:
        records = [load(ss.DIAGNOSTICS / 'fit' / f'{task}_s{seed}.json') for seed in pt.SEEDS]
        for name in records[0]['sessions']:
            # One value per third of the scored suffix, averaged over thirds and seeds.
            values = np.array([r['sessions'][name]['input_shift'] for r in records])
            assert values.shape == (len(pt.SEEDS), 3)
            shift[task.upper(), name] = num(values.mean(), 3)
    assert len(shift) == 14 and [row[7] for row in sessions] == [shift[row[0], row[1]] for row in sessions]
    means = [np.mean([float(row[7]) for row in sessions if row[0] == task.upper()]) for task in pt.TASKS]
    assert [round(value, 2) for value in means] == [0.23, 0.21, 0.17]
    assert 'Input shift is the absolute difference between the channel means of the input on the scored bins of a suffix third' in joined(
        'diagnostics') and 'over the 3 thirds.' in joined('diagnostics')


def test_label_dose_equals_records():
    summary = load(ss.DOSE / 'summary.json')
    seeds = summary['seeds']
    assert summary['complete'] and seeds == pt.SEEDS[:5]
    labels, duration, shift, *dated, labeled, _ = tables('dose')
    for design, table in [('labels', labels), ('duration', duration)]:
        for row in table:
            task, method = row[0].lower(), METHOD[row[1]]
            if method == 'frozen':
                cell = band([load(ss.STUDY / 'stream' / task / 'full' / f'frozen_s{seed}.json')['summary']['acc_held_out'] for seed in seeds])
                assert row[2:] == ([cell] * 3 if design == 'labels' else ['', '', cell]) + ['']
            else:
                runs = np.array([load(ss.DOSE / design / task / f'{method}_s{seed}.json')['acc_held_out'] for seed in seeds])
                assert row[2:] == stated(summary['designs'][design][task][method]) + [band(runs[:, 2] - runs[:, 0])]
    bins = {}
    for task, sessions in zip(['m2', 'm1'], dated):
        still = [load(ss.STUDY / 'stream' / task / 'full' / f'frozen_s{seed}.json') for seed in seeds]
        k = still[0]['held_in']
        names = still[0]['names'][k:]
        assert len(names) == dict(m1=3, m2=4)[task]
        assert [row[:2] for row in sessions] == [[name, pt.LABEL[m]] for name in names for m in [*ss.DOSED, 'frozen']]
        for row in sessions:
            j, method = names.index(row[0]), METHOD[row[1]]
            groups = [still] * 3 if method == 'frozen' else [
                [load(ss.DOSE / 'stream' / 'labels' / task / f'{method}_p{f:g}_s{seed}.json') for seed in seeds] for f in FRACTIONS]
            # The scores at the end of the stream.
            assert row[2:] == [band([r['R'][-1][k + j] for r in group]) for group in groups], row
        for method in ss.DOSED:
            # The session mean of a method is its held-out score in the labels table.
            mean = np.mean([[float(cell.split()[0]) for cell in row[2:]] for row in sessions if row[1] == pt.LABEL[method]], 0)
            assert np.abs(mean - [c['mean'] for c in summary['designs']['labels'][task][method]]).max() < 0.001, (task, method)
    for task in pt.TASKS:
        for f in FRACTIONS:
            for part in load(ss.DOSE / 'stream' / 'labels' / task / f'hdc_p{f:g}_s{seeds[0]}.json')['labeled']:
                bins.setdefault((task.upper(), part['name']), []).append(f"{part['bins']:,}")
    assert labeled == [[*key, *value] for key, value in bins.items()] and len(labeled) == 14
    assert [row[2:] for row in labeled if row[0] == 'M1'] == [['131', '391', '520'], ['0', '130', '523'], ['333', '517', '517']]
    assert ('A session without labeled bins is decoded with the pretrained readout by the 4 session-tagged methods, which is the case for '
            'the M1 session 20121017 at the fraction 0.125.') in built('dose')[0][1]
    assert [row[:2] for row in shift] == [[task.upper(), pt.LABEL[m]] for task in pt.TASKS for m in ss.DOSED]
    largest = {}
    for row in shift:
        runs = {design: np.array([load(ss.DOSE / design / row[0].lower() / f'{METHOD[row[1]]}_s{seed}.json')['acc_held_out'] for seed in seeds])
                for design in ['labels', 'duration']}
        assert row[2:] == [band(runs['labels'][:, i] - runs['duration'][:, i]) for i in range(2)]
        assert np.abs(runs['labels'][:, 2] - runs['duration'][:, 2]).max() <= 2 * (1e-4 if METHOD[row[1]] in pt.GRADIENT else 1e-6)
        largest.update({(*row[:2], fraction): float(cell.split()[0]) for fraction, cell in zip(['0.125', '0.25'], row[2:])})
    assert max(largest, key=lambda key: abs(largest[key])) == ('M2', 'Closed form', '0.125') and max(map(abs, largest.values())) == 0.03


def test_count_design_equals_records():
    summary, table = load(ss.COUNT / 'summary.json'), tables('dose')[-1]
    seeds, names = summary['seeds'], HELD_OUT['m1']
    assert summary['complete'] and seeds == pt.SEEDS[:5] and summary['shares'] == SHARES and list(summary['tasks']) == ['m1']
    assert heads(built('dose')[0])[-1] == ['Method', 'Fraction', 'Held-out $R^2$', *names]
    expected = [['Labeled bins', f'{share * FRACTIONS[-1]:g}', ''] for share in SHARES]
    for i, share in enumerate(SHARES):
        expected[i] += [f'{part["bins"]:,}' for part in load(ss.COUNT / 'stream' / 'm1' / f'hdc_c{share}_s{seeds[0]}.json')['labeled']]
    assert [row[3:] for row in expected] == [['130', '131', '129'], ['260', '262', '258'], ['520', '523', '517']]
    means = {}
    for method in ss.DOSED:
        for share in SHARES:
            group = [load(ss.COUNT / 'stream' / 'm1' / f'{method}_c{share}_s{seed}.json') for seed in seeds]
            assert all((r['design'], r['share'], r['method'], r['seed']) == ('label_count', share, method, seed) for r, seed in zip(group, seeds))
            final = np.array([r['R'][-1][r['held_in']:] for r in group])
            expected.append([pt.LABEL[method], f'{share * FRACTIONS[-1]:g}', band(final.mean(1)), *[num(v, 3) for v in final.mean(0)]])
            means.setdefault(pt.LABEL[method], []).append(num(final.mean(), 3))
            if share == 1:
                # All labeled prefix bins reproduce the labels design at the half-session fraction.
                labels = [load(ss.DOSE / 'stream' / 'labels' / 'm1' / f'{method}_p0.5_s{seed}.json') for seed in seeds]
                assert max(np.abs(np.subtract(r['R'], q['R'])).max() for r, q in zip(group, labels)) == 0
    still = [load(ss.STUDY / 'stream' / 'm1' / 'full' / f'frozen_s{seed}.json') for seed in seeds]
    base = np.array([r['R'][-1][r['held_in']:] for r in still])
    expected.append(['Frozen', '', band(base.mean(1)), *[num(v, 3) for v in base.mean(0)]])
    assert table == expected
    assert means == {'HDC': ['0.572', '0.600', '0.673'], 'FT-readout-tag': ['0.551', '0.581', '0.679'], 'FT-full-tag': ['0.485', '0.560', '0.689'],
                     'Closed form': ['0.463', '0.507', '0.620'], 'FT-full': ['0.616', '0.623', '0.629'], 'Replay': ['0.616', '0.627', '0.663']}
    assert table[-1][2].split()[0] == '0.601' and table[-1][3:] == ['0.750', '0.610', '0.444']
    text = built('dose')[0]
    paragraph, = [line for line in text if 'count design' in line and not line.startswith('\\begingroup')]
    assert paragraph.endswith('On M1, Fig.~4(b) of the article shows a count design. It keeps the normalization prior and the prefix of the labels '
                              'design at the fraction 0.5 and restricts the labels to the first quarter, the first half, or all of the labeled '
                              'prefix bins of each held-out session, which are 130, 260, and 520 bins per session on average. The article places '
                              'these settings at the fractions 0.125, 0.25, and 0.5. With all labeled prefix bins, the count design reproduces the '
                              'labels design at the fraction 0.5, with a largest absolute difference of 0 between their score matrices. The last '
                              'table gives the count design, and the labels-design tables above give the dose on M1 by time.')
    assert 'The labels design is the data-dose analysis of the article on H1 and M2.' in text[1]
    figure, caption = ss.article_figure('fig:dose', 'm1')
    assert figure == 'Fig.~4(b)' and '(a) H1, (b) M1, and (c) M2' in caption and 'the first quarter, the first half, and all' in caption
    assert [ss.article_figure('fig:dose', task)[0] for task in ['h1', 'm2']] == ['Fig.~4(a)', 'Fig.~4(c)']
    figures = load(ss.ARTICLE_FIGURES)
    assert [(name, entry['number']) for name, entry in figures.items()] == [('fig:architecture', 1), ('fig:protocol', 2), ('fig:pareto', 3), ('fig:dose', 4)]
    if ss.ARTICLE.is_dir():
        sections = [(ss.ARTICLE / f'{name}.md').read_text() for name in ['introduction', 'literature', 'methods', 'theory', 'results', 'discussion']]
        assert [re.findall(r'\{#(fig:\w+)', part) for part in sections] == [['fig:architecture'], [], ['fig:protocol'], [], ['fig:pareto', 'fig:dose'], []]
        assert ss.article_figures() == figures


def test_matched_selections_equal_records():
    summary = load(ss.MATCHED / 'summary.json')
    selection = {task: load(ss.MATCHED / 'selection' / f'{task}.json') for task in pt.TASKS}
    forms = dict(lr=scientific, ewc=scientific, epochs=str, dimension=str, scale=lambda v: f'{v:g}', lam=lambda v: f'{v:g}',
                 source=dict(penultimate='$g_t$', state='$f_t$').get)
    labels = {**METHOD, **{str(label): kind for kind, label in bs.CONTROLS.items()}}
    ends, marked = set(), set()
    for task in pt.TASKS:
        for method, entry in selection[task]['methods'].items():
            tried = entry['stage1'] + entry.get('stage2', [])
            for key, value in entry['selected']['config'].items():
                values = [] if isinstance(value, str) else sorted({r['config'][key] for r in tried})
                if len(values) > 1 and value in (values[0], values[-1]):
                    ends.add((task, method, key, 'smallest' if value == values[0] else 'largest'))
    gradient, closed, controls = tables('matched')[:3]
    assert [row[:2] for row in gradient] == [[task.upper(), pt.LABEL[m]] for task in pt.TASKS for m in pt.GRADIENT]
    assert [row[:2] for row in closed] == [[task.upper(), pt.LABEL[m]] for task in pt.TASKS for m in pt.CLOSED]
    assert [row[0] for row in controls if len(row) == 1] == ['\\multicolumn{7}{l}{\\textit{%s}}' % name for name in ['Feature controls',
                                                                                                                  'Wiener filter references']]
    for table, keys in [(gradient, ['lr', 'epochs', 'ewc']), (closed, ['source', 'dimension', 'scale', 'lam']), (controls, ['lam'])]:
        for row in [row for row in table if len(row) > 1]:
            task, method = row[0].lower(), labels[row[1]]
            node, entry = summary['tasks'][task][method], selection[task]['methods'].get(method)
            for side, start in [('primary', 2), ('matched', 2 + len(keys))]:
                for key, cell in zip(keys, row[start:start + len(keys)]):
                    value, form = node[side]['config'].get(key), scientific if method in pt.FALCON else forms[key]
                    assert cell.replace(MARK, '') == ('' if value is None else form(value)), (task, method, key, cell)
                    if MARK in cell:
                        assert side == 'matched'
                        marked.add((task, method, key))
            if entry is None:
                # HDC-bound takes the configuration of HDC without a search of its own.
                assert method == 'hdc_bound' and row[-3:] == ['', '', '']
                assert all(node[side]['config'] == summary['tasks'][task]['hdc'][side]['config'] for side in MAINLINE)
                continue
            pick, tried = entry['selected'], entry['stage1'] + entry.get('stage2', [])
            assert pick['config'] == node['matched']['config'] and row[-3] == num(np.mean(pick['cells']), 3)
            base = [r['cells'] for r in tried if r['config'] == node['primary']['config']]
            gap = np.subtract(pick['cells'], base[0]) if base else None
            assert row[-2:] == ([num(gap.mean()), num(gap.std(ddof=1) / math.sqrt(len(gap)))] if base else ['', '']), (task, method)
            assert not base or gap.mean() >= 0
    assert marked == {end[:3] for end in ends}
    audit = {*[('h1', 'hdc', key, 'largest') for key in ['dimension', 'scale', 'lam']], ('m2', 'hdc', 'dimension', 'largest'),
             *[(task, method, 'lam', 'largest') for task in pt.TASKS for method in ['hdc', 'hdc_zero', 'hdc_shared', 'relu_matched']],
             ('m1', 'hdc', 'scale', 'smallest'), ('m2', 'hdc', 'scale', 'smallest'), ('h1', 'finetune_full', 'epochs', 'largest'),
             ('h1', 'ewc', 'ewc', 'largest'), ('m1', 'replay', 'epochs', 'largest'), ('m1', 'ewc', 'lr', 'smallest'), ('m2', 'ewc', 'ewc', 'smallest')}
    assert ends == audit
    text = joined('matched')
    stay = [f'{pt.LABEL[m]} on {task.upper()}' for task in pt.TASKS for m in pt.MAIN[1:] if not selection[task]['changed'][m]]
    assert stay == ['FT-readout on H1', 'Closed form (zero prior) on H1', 'FT-full-tag on M1']
    assert ('Of the 36 selections of the 12 searched methods on the 3 tasks, 33 change, and the 3 that stay are FT-readout on H1, Closed form '
            '(zero prior) on H1, and FT-full-tag on M1. HDC-bound takes the configuration of HDC.') in text
    moved = [f'{pt.LABEL[m]} on {task.upper()}' for task in pt.TASKS for m in pt.FALCON[:3] if selection[task]['changed'][m]]
    assert 0 < len(moved) < 9 and f'Among the WF references, {len(moved)} of the 9 selections change, which are {bs.listed(moved)}.' in text
    assert all(selection[task]['changed'][kind] for task in pt.TASKS for kind in bs.CONTROLS)
    assert 'Among the feature controls, 6 of the 6 selections change.' in text
    assert (r'For HDC, $\lambda=10000$ is the largest value of its grid on H1, M1, and M2, $D=4096$ is the largest value of its grid on H1 '
            r'and M2, $\sigma=8$ is the largest value of its grid on H1, and $\sigma=1$ is the smallest value of its grid on M1 and M2.') in text


def test_matched_outer_equal_records():
    summary, keys = load(ss.MATCHED / 'summary.json'), ['acc', 'plasticity', 'acc_held_out', 'bwt']
    for task, table in zip(pt.TASKS, tables('matched')[3:6]):
        rows = [row for row in table if len(row) > 1]
        assert [row[0] for row in rows] == [pt.LABEL[m] for _, methods in pt.GROUPS[:3] for m in methods]
        for row in rows:
            method = METHOD[row[0]]
            assert row[1:] == [cell for side in MAINLINE for cell in [*[num(averaged(side, task, method, key), 3) for key in keys],
                                                                      pt.gmacs(averaged(side, task, method, 'adapt_macs') / 1e9)]], (task, row)
            # A method with an unchanged selection keeps its primary records.
            assert summary['tasks'][task][method]['changed'] or row[1:6] == row[6:]
    shown = {(m, key): [num(averaged('matched', task, m, key), 3) for task in pt.TASKS] for m in pt.MAIN for key in keys}
    assert shown['hdc', 'acc'] == ['0.497', '0.737', '0.434'] and shown['hdc', 'acc_held_out'] == ['0.355', '0.664', '0.368']
    assert [pt.gmacs(averaged('matched', task, 'hdc', 'adapt_macs') / 1e9) for task in pt.TASKS] == ['55.6', '3.4', '38.9']
    assert {m: shown[m, 'acc_held_out'] for m in ['full_tag', 'readout_tag', 'closed_linear', 'frozen']} == dict(
        full_tag=['0.388', '0.684', '0.365'], readout_tag=['0.379', '0.652', '0.356'], closed_linear=['0.353', '0.633', '0.353'],
        frozen=['0.342', '0.597', '0.360'])


def test_matched_bounds_equal_records():
    endpoint = load(ss.ENDPOINT)
    alpha, margins, family = endpoint['protocol']['alpha'], endpoint['protocol']['margins'], len(pt.TASKS) * len(pt.REFERENCES)
    critical = stats.t.ppf(1 - alpha / family, len(pt.SEEDS) - 1)

    def cells(task, first, ref, key):
        x = np.array([a['summary'][key] - b['summary'][key] for a, b in zip(outer('matched', task, first), outer('matched', task, ref))])
        se = x.std(ddof=1) / math.sqrt(len(x))
        met = [m for m in margins if x.mean() - critical * se > -m]
        return [num(x.mean()), num(se), num(x.mean() - critical * se), num(met[0], 2) if met else 'none']

    acc, held, frozen = tables('matched')[6:9]
    for table, key in [(acc, 'acc'), (held, 'acc_held_out')]:
        assert table == [[task.upper(), pt.LABEL[ref], *cells(task, 'hdc', ref, key)] for task in pt.TASKS for ref in pt.REFERENCES]
    assert frozen == [[task.upper(), pt.LABEL[ref], *cells(task, 'frozen', ref, 'acc_held_out')] for task in pt.TASKS for ref in TAGGED]
    low = {(row[1], row[0]): row[4] for row in held}
    assert [low['FT-full-tag', task] for task in ['H1', 'M1', 'M2']] == ['-0.0452', '-0.0290', '-0.0091']
    assert [low['FT-readout-tag', task] for task in ['H1', 'M1', 'M2']] == ['-0.0315', '0.0096', '0.0007']
    low = {(row[1], row[0]): row[4] for row in frozen}
    assert [low['FT-full-tag', task] for task in ['H1', 'M1', 'M2']] == ['-0.0618', '-0.1038', '-0.0152']
    # The M2 bound is -0.009949 before rounding.
    assert [low['FT-readout-tag', task] for task in ['H1', 'M1', 'M2']] == ['-0.0455', '-0.0656', '-0.0099']
    assert 'Bonferroni adjustment over the 12 comparisons of the table.' in joined('matched')


def test_matched_paired_tests_equal_records():
    table, others = tables('matched')[9], [m for m in pt.MAIN if m != 'hdc']
    assert [row[:2] for row in table] == [[task.upper(), pt.LABEL[m]] for task in pt.TASKS for m in others]
    gains = {}
    for i, task in enumerate(pt.TASKS):
        hdc = outer('matched', task, 'hdc')
        assert not any(r['summary']['bwt'] for r in hdc)
        acc = {m: np.array([a['summary']['acc'] - b['summary']['acc'] for a, b in zip(hdc, outer('matched', task, m))]) for m in others}
        bwt = {m: -np.array([r['summary']['bwt'] for r in outer('matched', task, m)]) for m in others}
        # A difference of 0 in every seed has p=1.
        p = {name: dict(zip(others, holm([float(stats.wilcoxon(d[m], zero_method='wilcox').pvalue) if d[m].any() else 1.0 for m in others])))
             for name, d in [('acc', acc), ('bwt', bwt)]}
        for row, m in zip(table[13 * i:13 * i + 13], others):
            assert row[2:] == [num(acc[m].mean(), 3), str(int((acc[m] > 0).sum())), bs.prob(p['acc'][m]), num(-bwt[m].mean(), 3),
                               bs.prob(p['bwt'][m])], (task, m)
            gains[task, m] = row[2:5]
    m1 = [gains['m1', m] for m in ['finetune_full', 'finetune_readout', 'ewc', 'replay', 'hdc_shared']]
    assert [cell[0] for cell in m1] == ['0.026', '0.025', '0.025', '0.013', '0.019'] and all(cell[1] == '10' for cell in m1)
    assert all(round(float(cell[2]), 3) == 0.025 for cell in m1)


def test_matched_feature_controls_equal_records():
    aggregate, summary = load(bs.RESULTS / 'feature_controls/aggregate.json'), load(ss.MATCHED / 'summary.json')
    for task in pt.TASKS:
        # The interval of the generator reproduces the paired two-way bootstrap of the primary feature controls.
        hdc = [load(pt.ROOT / 'mjcs/results/stream' / task / 'full' / f'hdc_s{seed}.json') for seed in pt.SEEDS]
        for kind in bs.CONTROLS:
            group = [load(bs.RESULTS / 'feature_controls/outer' / task / f'{kind}_s{seed}.json') for seed in pt.SEEDS]
            stored = aggregate[task][kind]['hdc_minus_control_acc']['paired_two_way_bootstrap_ci95']
            assert np.allclose(ss.two_way(hdc, group, task), stored, rtol=0, atol=1e-12), (task, kind)
    rows, shown = tables('matched')[10], {}
    assert [row[:2] for row in rows] == [[task.upper(), str(label)] for task in pt.TASKS for label in bs.CONTROLS.values()]
    for row, (task, kind) in zip(rows, [(task, kind) for task in pt.TASKS for kind in bs.CONTROLS]):
        group = [load(ss.MATCHED / 'feature_controls/outer' / task / f'{kind}_s{seed}.json') for seed in pt.SEEDS]
        acc, held = [float(np.mean([r['summary'][key] for r in group])) for key in ['acc', 'acc_held_out']]
        low, high = ss.two_way(list(outer('matched', task, 'hdc')), group, task)
        gap = averaged('matched', task, 'hdc', 'acc') - acc
        # A negative value that rounds to zero keeps its sign.
        signed = [('-' if value < 0 and float(num(value, 3)) == 0 else '') + num(value, 3) for value in [gap, low, high]]
        assert row[2:] == [f"{summary['tasks'][task][kind]['matched']['config']['lam']:g}", num(acc, 3), num(held, 3), signed[0],
                           f'({signed[1]}, {signed[2]})']
        shown[task, kind] = row[-2:]
    assert shown == {('h1', 'linear_gf'): ['-0.005', '(-0.020, 0.008)'], ('h1', 'relu_matched'): ['-0.007', '(-0.018, 0.004)'],
                     ('m1', 'linear_gf'): ['0.006', '(0.002, 0.011)'], ('m1', 'relu_matched'): ['0.004', '(0.001, 0.007)'],
                     ('m2', 'linear_gf'): ['-0.004', '(-0.011, 0.001)'], ('m2', 'relu_matched'): ['-0.003', '(-0.006, -0.000)']}
    # The upper end on M2 for Random ReLU is -0.00049 before rounding, which the caption explains.
    assert 'An end printed as $-$0.000 is negative before rounding.' in joined('matched')


def test_code_gain_equals_records():
    rows = tables('matched')[11]
    assert [row[:2] for row in rows] == [[task.upper(), SELECTION[side]] for task in pt.TASKS for side in MAINLINE]
    shown = {}
    for row, (task, side) in zip(rows, [(task, side) for task in pt.TASKS for side in MAINLINE]):
        hdc, linear = list(outer(side, task, 'hdc')), list(outer(side, task, 'closed_linear'))
        gap = np.array([a['summary']['acc'] - b['summary']['acc'] for a, b in zip(hdc, linear)])
        low, high = ss.two_way(hdc, linear, task)
        signed = [('-' if value < 0 and float(num(value, 3)) == 0 else '') + num(value, 3) for value in [gap.mean(), low, high]]
        assert row[2:] == [signed[0], str(int((gap > 0).sum())), f'({signed[1]}, {signed[2]})']
        shown[task, side] = row[2:]
    assert shown[('m1', 'primary')] == ['0.022', '10', '(0.015, 0.030)'] and shown[('m1', 'matched')] == ['0.013', '10', '(0.005, 0.022)']
    assert shown[('m2', 'primary')] == ['0.013', '10', '(-0.001, 0.026)'] and shown[('m2', 'matched')] == ['0.007', '9', '(-0.008, 0.019)']


def test_matched_sessions_equal_records():
    names, table = HELD_OUT['m2'], tables('matched')[12]
    final = {(side, m): np.mean([r['R'][-1][r['held_in']:] for r in outer(side, 'm2', m)], 0) for side in MAINLINE for m in ss.FITTED}
    assert table == [[name, SELECTION[side], *[num(final[side, m][j], 3) for m in ss.FITTED], num(final[side, 'hdc'][j] - final[side, 'frozen'][j], 3)]
                     for j, name in enumerate(names) for side in MAINLINE]
    assert [row[-1] for row in table if row[1] == 'Duration-matched'] == ['0.021', '-0.050', '0.029', '0.030']
    assert [row[-1] for row in table if row[1] == 'Primary'] == ['-0.007', '-0.102', '-0.007', '0.011']
    parts, fits = ['Prefix', 'Third 1', 'Third 2', 'Third 3'], {}
    for side, folder in zip(MAINLINE, [ss.DIAGNOSTICS, ss.REFITTED]):
        fits[side] = load(folder / 'summary.json')['tasks']['m2']['fit']
    expected = []
    for name in names:
        for i, part in enumerate(parts):
            for side in MAINLINE:
                r2 = {m: fits[side]['methods'][m]['sessions'][name]['r2'] for m in ss.FITTED}
                expected.append([name, part, SELECTION[side], *[num(r2[m]['prefix']['mean'] if i == 0 else r2[m]['thirds']['mean'][i - 1], 3)
                                                                for m in ss.FITTED]])
    assert tables('matched')[13] == expected
    cell = {tuple(row[:3]): dict(zip(ss.FITTED, row[3:])) for row in expected}
    assert [cell['20201118', part, 'Primary']['hdc'] for part in parts] == ['0.936', '0.408', '0.491', '0.239']
    assert [cell['20201118', part, 'Duration-matched']['hdc'] for part in parts] == ['0.771', '0.444', '0.538', '0.303']
    assert all([cell['20201118', part, side]['frozen'] for part in parts[1:]] == ['0.426', '0.509', '0.428'] for side in SELECTION.values())
    third = {side: [cell['20201118', 'Third 3', side][m] for m in ['closed_linear', 'readout_tag', 'full_tag']] for side in SELECTION.values()}
    assert third == {'Duration-matched': ['0.384', '0.245', '0.200'], 'Primary': ['0.256', '0.105', '-0.014']}
    bins = {name: fits['primary']['sessions'][name]['prefix_bins'] for name in names}
    assert min(bins, key=bins.get) == '20201118' and bins['20201118'] == 1258 and fits['matched']['sessions'] == fits['primary']['sessions']
    assert ('The last table gives the $R^2$ of every M2 held-out session on its labeled prefix bins and on consecutive thirds of its scored '
            'suffix under both selections, and on 20201118, the session with the shortest prefix, HDC minus Frozen is lowest in the final third '
            'under both selections.') in joined('matched')
    assert 'The next table gives the 4 held-out sessions of M2 under both selections.' in joined('matched')


def test_matched_overhead_equals_records():
    cost, summary, found = load(ss.COST), load(ss.MATCHED / 'summary.json'), {}
    for side in MAINLINE:
        for task in pt.TASKS:
            code, config = cost['tasks'][task]['code'], summary['tasks'][task]['hdc'][side]['config']
            # The code reads the penultimate activation or the feature, which adds the input channels to it.
            width = dict(state=code['inputs'], penultimate=code['inputs'] - cost['tasks'][task]['channels'])[config['source']]
            found.setdefault(side, []).append((width, width * config['dimension'] + 2 * config['dimension'] * code['outputs']))
    assert [macs for _, macs in found['primary']] == [cost['tasks'][task]['code']['total'] for task in pt.TASKS]
    assert {side: [macs for _, macs in found[side]] for side in MAINLINE} == dict(primary=[651264, 917504, 466944], matched=[581632, 458752, 933888])
    assert ('Under the duration-matched selection this is 581,632, 458,752, and 933,888 MACs per bin on H1, M1, and M2, with $n_v$ of '
            f"{bs.listed([width for width, _ in found['matched']])}, and under the primary selection it is 651,264, 917,504, and 466,944.") in joined(
        'matched')


def test_matched_refuses_records_without_provenance():
    with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
        root = Path(temp) / 'matched_selection'
        for path in ss.MATCHED.rglob('*.json'):
            (root / path.relative_to(ss.MATCHED)).parent.mkdir(parents=True, exist_ok=True)
            (root / path.relative_to(ss.MATCHED)).symlink_to(path)
        assert not refused(ss.matched, root=root)
        target = root / 'stream' / 'm2' / 'full' / 'hdc_s127.json'
        record = load(target)
        target.unlink()
        write(target, {**record, 'summary': {**record['summary'], 'acc': record['summary']['acc'] + 1e-3}})
        assert refused(ss.matched, root=root)


def test_duplicates_equal_records():
    counts, rerun = load(ss.OVERLAP / 'h1_count.json'), load(ss.OVERLAP / 'h1_exclude.json')
    located, rows = tables('minival')
    keys = ['duplicated', 'pretraining', 'gap', 'test', 'scored_test', 'scored_bins']
    assert located[:-1] == [[s['session'], *[f'{s[k]:,}' for k in keys]] for s in counts['sessions']]
    assert located[-1] == ['Total', '20,920', '20,559', '256', '105', '105', '24,938']
    assert all(row[1:] == shifts(rerun['methods'][METHOD[row[0]]]) for row in rows)
    text = built('minival')[0][1]
    assert all(part in text for part in ['13 held-in files', '20,920 bins', 'the 6 held-in sessions', '20,559 of the duplicated', '256 in a gap',
                                         '105 in a test segment', 'the second held-in session (file name S1)', '2.2\\%', '4,700 scored bins',
                                         '0.42\\%', '24,938 scored bins', 'the 14 methods'])
    runs = {m: [load(ss.OVERLAP / 'exclude' / f'{m}_s{seed}.json') for seed in pt.SEEDS] for m in pt.MAIN}
    acc = {side: {m: np.mean([r['acc'][side] for r in runs[m]]) for m in pt.MAIN} for side in [*SIDES, 'stored']}
    assert all(sorted(pt.MAIN, key=acc[side].get) == sorted(pt.MAIN, key=acc['stored'].get) for side in SIDES)
    assert all(row[1:3] == [num(acc[side][METHOD[row[0]]], 4) for side in SIDES] for row in rows)
    assert all(len(cell.split('.')[1]) == 4 for row in rows for cell in row[1:])
    worst = max(max(abs(r['acc'][SIDES[0]] - r['acc']['stored']), np.abs(np.subtract(r['column'][SIDES[0]], r['column']['stored'])).max())
                for group in runs.values() for r in group)
    reported = max(rerun['max_abs_deviation'], rerun['max_abs_deviation_column'])
    assert worst <= reported and f"score matrices is {bs.power(reported, 2) if reported else '0'}." in text
    moved = max(abs(np.mean([r['acc'][SIDES[1]] - r['acc'][SIDES[0]] for r in group])) for group in runs.values())
    quoted, = re.findall(r'changes by at most (0\.\d{3}), and the order of the 14 methods by ACC is the same\.', text) or [None]
    assert quoted and float(quoted) - 0.001 < moved <= float(quoted) and max(abs(float(row[3])) for row in rows) == float(num(moved, 4))


def test_section_text():
    for name in SECTIONS:
        lines, sources = built(name)
        clean(name, lines)
        assert sources and len(set(sources)) == len(sources), name
        assert all(path.is_file() and path.resolve().is_relative_to(ss.RESULTS) for path in sources), name


def half(x):
    return float(stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / math.sqrt(len(x)))


def dose_fixture(root, study, counting):
    """Label-dose records, the streams of the labels design, Frozen streams and the count design on M1, as written by label_dose.py and
    label_count_dose.py. TEST ONLY numbers.

    Later updates leave the scores of a session-tagged method in place and move those of the other methods. A session-tagged method scores a
    session without labeled bins as Frozen does.
    """
    rng = np.random.default_rng(7)
    seeds, fractions, designs, kept = pt.SEEDS[:5], FRACTIONS, dict(duration={}, labels={}), {}
    for task in pt.TASKS:
        still = {seed: stream(task, rng.uniform(0.2, 0.6, 3), method='frozen', seed=seed) for seed in seeds}
        for seed in seeds:
            write(study / 'stream' / task / 'full' / f'frozen_s{seed}.json', still[seed])
        for method in ss.DOSED:
            main, tagged = rng.uniform(0.3, 0.7, len(seeds)), method in pt.GROUPS[2][1]
            for design in designs:
                values = np.column_stack([main - rng.uniform(0.02, 0.1, len(seeds)), main - rng.uniform(0, 0.05, len(seeds)), main])
                check = 'main_summary' if design == 'duration' and method in STORED else 'main_stream'
                for row, seed in zip(values, seeds):
                    record = {'task': task, 'method': method, 'seed': seed, 'design': design, 'dose': fractions,
                              check: dict(max_abs_difference=0.0, tolerance=1e-6)}
                    if design == 'labels':
                        record['stream_records_sha256'] = {}
                        for i, f in enumerate(fractions):
                            final, rel = row[i] + rng.uniform(-0.1, 0.1, 3), f'stream/labels/{task}/{method}_p{f:g}_s{seed}.json'
                            bare = [j for j, bins in enumerate(LABELED[task][i]) if not bins]
                            if tagged:
                                final[bare] = np.array(still[seed]['R'][-1][2:])[bare]
                            own = final + (0 if tagged else rng.uniform(0.01, 0.05, 3))
                            run = stream(task, final, own, method=method, seed=seed, design=design, fraction=f,
                                         labeled=[dict(name=name, bins=bins) for name, bins in zip(FIXTURE[task][2:], LABELED[task][i])])
                            write(root / rel, run)
                            row[i], record['stream_records_sha256'][rel] = run['summary']['acc_held_out'], pt.sha(root / rel)
                            kept[task, method, f, seed] = run, pt.sha(root / rel)
                    write(root / design / task / f'{method}_s{seed}.json', {**record, 'acc_held_out': row.tolist()})
                widths = stats.t.ppf(0.975, len(seeds) - 1) * values.std(0, ddof=1) / math.sqrt(len(seeds))
                designs[design].setdefault(task, {})[method] = [
                    dict(fraction=f, n=len(seeds), seeds=seeds, mean=float(m), half_width=float(h), ci95=[float(m - h), float(m + h)])
                    for f, m, h in zip(fractions, values.mean(0), widths)]
    write(root / 'summary.json', dict(metric='acc_held_out', seeds=seeds, designs=designs, complete=True))
    count_fixture(counting, study, kept, seeds)
    return designs


def count_fixture(root, study, kept, seeds):
    """Count-design records on M1 with their summary, as written by label_count_dose.py. TEST ONLY numbers.

    kept holds the labels-design streams with their hashes by task, method, fraction and seed. The full share repeats the stream at the last
    fraction.
    """
    rng = np.random.default_rng(19)
    names, total, last, methods, hashes = FIXTURE['m1'][2:], LABELED['m1'][-1], FRACTIONS[-1], {}, {}
    for method in ss.DOSED:
        for share in SHARES:
            finals = []
            for seed in seeds:
                (labels, digest), rel = kept['m1', method, last, seed], f'stream/m1/{method}_c{share}_s{seed}.json'
                labeled = [dict(name=name, end=1000 + j, bins=round(share * n), labeled_prefix_bins=n) for j, (name, n) in enumerate(zip(names, total))]
                if share == 1:
                    source = f'ieee_access/experiments/results/label_dose/stream/labels/m1/{method}_p{last:g}_s{seed}.json'
                    run = {**{key: value for key, value in labels.items() if key != 'fraction'}, 'design': 'label_count', 'share': share,
                           'labeled': labeled, 'labels_design': dict(source=source, sha256=digest, max_abs_difference=0.0, tolerance=1e-6)}
                else:
                    run = stream('m1', np.array(labels['R'][-1][2:]) - rng.uniform(0, 0.1, 3), method=method, seed=seed, design='label_count',
                                 share=share, labeled=labeled)
                write(root / rel, run)
                hashes[rel] = pt.sha(root / rel)
                finals.append(run['R'][-1][2:])
            x = np.array(finals)
            methods.setdefault(method, []).append(dict(share=share, n=len(seeds), seeds=seeds, mean=float(x.mean()), half_width=half(x.mean(1)),
                                                       sessions=x.mean(0).tolist(), labeled=[round(share * n) for n in total]))
    rels = [f'stream/m1/full/frozen_s{seed}.json' for seed in seeds]
    base = np.array([load(study / rel)['R'][-1][2:] for rel in rels])
    frozen = dict(n=len(seeds), seeds=seeds, mean=float(base.mean()), half_width=half(base.mean(1)), sessions=base.mean(0).tolist(),
                  sources_sha256={f'ieee_access/experiments/results/revised_study/{rel}': pt.sha(study / rel) for rel in rels})
    validation = dict(share=1.0, passed=True, methods={m: dict(seeds=seeds, max_abs_difference=0.0, tolerance=1e-6) for m in ss.DOSED})
    write(root / 'summary.json', dict(metric='acc_held_out', seeds=seeds, shares=SHARES, records_sha256=hashes, complete=True,
                                      tasks=dict(m1=dict(sessions=names, labeled_prefix_bins=total, methods=methods, frozen=frozen,
                                                         validation=validation))))


def test_label_dose_fixture():
    with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
        paths = dict(root=Path(temp) / 'label_dose', study=Path(temp) / 'study', counting=Path(temp) / 'label_count_dose')
        designs = dose_fixture(**paths)
        lines, sources = ss.label_dose(**paths)
        labels, duration, shift, sessions, m1, labeled, counted = bodies(lines)
        clean('dose fixture', lines)
        assert len(labels) == len(duration) == len(sessions) == len(m1) == 3 * 7 and len(shift) == 3 * 6 and len(labeled) == 3 * 3
        # The last source holds the number and caption of the dose figure of the article.
        assert len(sources) == len(set(sources)) == 3 + 3 * 5 + 2 * 3 * 6 * 5 + 3 * 6 * 3 * 5 + 6 * 3 * 5 and sources[-1] == ss.ARTICLE_FIGURES
        seeds = pt.SEEDS[:5]
        runs = {(design, task, method): np.array([load(paths['root'] / design / task / f'{method}_s{seed}.json')['acc_held_out'] for seed in seeds])
                for design in designs for task in pt.TASKS for method in ss.DOSED}
        for design, table in [('labels', labels), ('duration', duration)]:
            for row in table[:6]:
                x = runs[design, 'h1', METHOD[row[1]]]
                assert row[2:] == [*stated(designs[design]['h1'][METHOD[row[1]]]), band(x[:, 2] - x[:, 0])]
        frozen = band([load(paths['study'] / 'stream' / 'h1' / 'full' / f'frozen_s{seed}.json')['summary']['acc_held_out'] for seed in seeds])
        assert labels[6] == ['H1', 'Frozen', frozen, frozen, frozen, ''] and duration[6] == ['H1', 'Frozen', '', '', frozen, '']
        x, y = runs['labels', 'm2', 'closed_linear'], runs['duration', 'm2', 'closed_linear']
        assert shift[13] == ['M2', 'Closed form', *[band(x[:, i] - y[:, i]) for i in range(2)]]
        names, folder = FIXTURE[ss.TRACED][2:], paths['root'] / 'stream' / 'labels' / ss.TRACED
        assert [row[:2] for row in sessions] == [[name, pt.LABEL[m]] for name in names for m in [*ss.DOSED, 'frozen']]
        replay = [[load(folder / f'replay_p{f:g}_s{seed}.json') for seed in seeds] for f in FRACTIONS]
        still = [load(paths['study'] / 'stream' / ss.TRACED / 'full' / f'frozen_s{seed}.json') for seed in seeds]
        # The tables give the scores at the end of the stream, and those of an untagged method differ from its scores after the update.
        assert sessions[7 + 5][2:] == [band([r['R'][-1][3] for r in group]) for group in replay]
        assert sessions[5][2:] != [band([after(r)[0] for r in group]) for group in replay]
        assert sessions[2 * 7 + 6][2:] == [band([r['R'][-1][4] for r in still])] * 3
        # A session-tagged method scores the second M1 session, which has no labeled bins at the first fraction, as Frozen does.
        bare = band([load(paths['study'] / 'stream' / 'm1' / 'full' / f'frozen_s{seed}.json')['R'][-1][3] for seed in seeds])
        assert [row[2] for row in m1[7:14] if METHOD[row[1]] in [*pt.GROUPS[2][1], 'frozen']] == [bare] * 5 and m1[7 + 4][2] != bare
        assert labeled == [[task.upper(), name, *[f'{LABELED[task][i][j]:,}' for i in range(3)]] for task in pt.TASKS
                           for j, name in enumerate(FIXTURE[task][2:])]
        expected = [['Labeled bins', f'{share * FRACTIONS[-1]:g}', '', *[f'{round(share * n):,}' for n in LABELED['m1'][-1]]] for share in SHARES]
        for method in ss.DOSED:
            for share in SHARES:
                final = np.array([load(paths['counting'] / 'stream' / 'm1' / f'{method}_c{share}_s{seed}.json')['R'][-1][2:] for seed in seeds])
                expected.append([pt.LABEL[method], f'{share * FRACTIONS[-1]:g}', band(final.mean(1)), *[num(v, 3) for v in final.mean(0)]])
        base = np.array([load(paths['study'] / 'stream' / 'm1' / 'full' / f'frozen_s{seed}.json')['R'][-1][2:] for seed in seeds])
        assert counted == expected + [['Frozen', '', band(base.mean(1)), *[num(v, 3) for v in base.mean(0)]]]
        assert expected[:3] == [['Labeled bins', '0.125', '', '130', '131', '129'], ['Labeled bins', '0.25', '', '260', '262', '258'],
                                ['Labeled bins', '0.5', '', '520', '523', '517']]
        text = '\n'.join(lines)
        assert 'The tables that follow give the labels design for each held-out session of M2 and M1 at the end of the stream' in lines[1]
        assert 'Labels design on the 3 held-out sessions of M2' in text and 'Labels design on the 3 held-out sessions of M1' in text
        assert 'For the 4 session-tagged methods these are also the scores immediately after the update on the session.' in text
        assert 'which is the case for the M1 session 20121017 at the fraction 0.125.' in lines[1]
        assert 'which are 130, 260, and 520 bins per session on average.' in text and 'largest absolute difference of 0 between' in text
        counting = paths['counting']
        summary = load(counting / 'summary.json')

        def rewrite(rel, record):
            """Count record with its hash in the summary."""
            write(counting / rel, record)
            write(counting / 'summary.json', {**summary, 'records_sha256': {**summary['records_sha256'], rel: pt.sha(counting / rel)}})

        for rel, change in [('stream/m1/hdc_c0.5_s127.json', lambda r: {**r, 'share': 0.25}),
                            ('stream/m1/hdc_c0.5_s127.json', lambda r: {**r, 'labeled': [{**p, 'bins': p['bins'] + 1} for p in r['labeled']]}),
                            ('stream/m1/replay_c1.0_s131.json', lambda r: {**r, 'R': (np.array(r['R']) + 0.01).tolist()}),
                            ('stream/m1/replay_c1.0_s131.json', lambda r: {**r, 'labels_design': {**r['labels_design'], 'sha256': '0' * 64}}),
                            ('stream/m1/closed_linear_c0.25_s101.json', lambda r: {**r, 'summary': {**r['summary'], 'acc_held_out': 0.9}})]:
            record = load(counting / rel)
            rewrite(rel, change(record))
            assert refused(ss.label_dose, **paths), rel
            write(counting / rel, change(record))
            write(counting / 'summary.json', summary)
            assert refused(ss.label_dose, **paths), rel
            write(counting / rel, record)
        node = summary['tasks']['m1']
        for change in [dict(complete=False), dict(seeds=seeds[:4]), dict(tasks=dict(m1={**node, 'validation': {**node['validation'], 'passed': False}})),
                       dict(tasks=dict(m1={**node, 'frozen': {**node['frozen'], 'mean': node['frozen']['mean'] + 1e-6}})),
                       dict(tasks=dict(m1={**node, 'labeled_prefix_bins': [520, 523, 518]})),
                       dict(tasks=dict(m1={**node, 'methods': {**node['methods'], 'hdc': [{**node['methods']['hdc'][0], 'half_width': 0.1},
                                                                                        *node['methods']['hdc'][1:]]}}))]:
            write(counting / 'summary.json', {**summary, **change})
            assert refused(ss.label_dose, **paths), change
        write(counting / 'summary.json', summary)
        assert not refused(ss.label_dose, **paths)
        target, dose = folder / 'hdc_p0.25_s113.json', paths['root'] / 'labels' / ss.TRACED / 'hdc_s113.json'
        run, record, moved = load(target), load(dose), np.array(load(target)['R'])
        # A stream record that its dose record does not describe is refused, whatever the change.
        write(target, {**run, 'labeled': []})
        assert refused(ss.label_dose, **paths)
        moved[1, 2] += 0.01
        for change in [dict(fraction=0.5), dict(seed=101), dict(names=run['names'][::-1]), dict(held_in=3), dict(R=moved.tolist()),
                       dict(summary={**run['summary'], 'acc_held_out': run['summary']['acc_held_out'] + 1e-6})]:
            write(target, {**run, **change})
            hashes = {**record['stream_records_sha256'], f'stream/labels/{ss.TRACED}/{target.name}': pt.sha(target)}
            write(dose, {**record, 'stream_records_sha256': hashes})
            assert refused(ss.label_dose, **paths), change
        write(target, run)
        write(dose, record)
        assert not refused(ss.label_dose, **paths)
        target = paths['root'] / 'labels' / 'm1' / 'replay_s113.json'
        record = load(target)
        for change in [dict(acc_held_out=[v + 1e-6 for v in record['acc_held_out']]), dict(seed=101), dict(dose=[0.125, 0.25, 0.75]),
                       dict(main_stream=dict(max_abs_difference=2e-6, tolerance=1e-6))]:
            write(target, {**record, **change})
            assert refused(ss.label_dose, **paths), change
        write(target, record)
        write(target.with_name('replay_s149.json'), record)
        assert refused(ss.label_dose, **paths)
        target.with_name('replay_s149.json').unlink()
        summary = load(paths['root'] / 'summary.json')
        write(paths['root'] / 'summary.json', {**summary, 'complete': False})
        assert refused(ss.label_dose, **paths)
        write(paths['root'] / 'summary.json', summary)
        assert not refused(ss.label_dose, **paths)


def overlap_fixture(root, study, flip=False, apart=False):
    """Duplicate counts, runs without the scored duplicates and streams, as written by overlap_segments.py. TEST ONLY numbers.

    With flip, 2 methods change places in ACC between the sides. With apart, HDC has its own score on the affected session.
    """
    rng = np.random.default_rng(11)
    keys = ['duplicated', 'pretraining', 'gap', 'test', 'scored_test', 'scored_bins']
    sessions = [dict(session='S0', files=[dict(bins=300, duplicated=300)], duplicated=300, pretraining=300, gap=0, test=0, scored_test=0,
                     scored_bins=1500, share=0.0),
                dict(session='S1', files=[dict(bins=200, duplicated=200), dict(bins=150, duplicated=150)], duplicated=350, pretraining=250,
                     gap=60, test=40, scored_test=40, scored_bins=1600, share=0.025),
                dict(session='S2', files=[dict(bins=1250, duplicated=1250)], duplicated=1250, pretraining=1250, gap=0, test=0, scored_test=0,
                     scored_bins=1700, share=0.0)]
    total = dict({key: sum(s[key] for s in sessions) for key in keys}, share=40 / 4800)
    write(root / 'h1_count.json', dict(task='h1', sessions=sessions, total=total))
    pretrained = {seed: (lambda score: [score, score + rng.uniform(-0.02, 0.02)])(rng.uniform(0.5, 0.52)) for seed in pt.SEEDS}
    methods, hashes = {}, {}
    for i, method in enumerate(pt.MAIN):
        rows = []
        for seed in pt.SEEDS:
            rest = 0.1 + 0.04 * (1 if flip and i == 2 else i) + rng.uniform(0, 0.004, 3)
            pair = [rng.uniform(0.5, 0.52), rng.uniform(0.5, 0.52)]
            if method in KEPT and not (apart and method == 'hdc'):
                pair = pretrained[seed]
            if flip and i in (1, 2):
                pair = [0.5, 0.6] if i == 1 else [0.52, 0.5]
            row = dict(seed=seed, method=method, session='S1', column=dict(zip(SIDES, [[0.5, pair[0]], [0.5, pair[1]]])),
                       acc=dict(zip(SIDES, [float((rest.sum() + score) / 4) for score in pair])))
            write(root / 'exclude' / f'{method}_s{seed}.json', row)
            write(study / 'stream' / 'h1' / 'full' / f'{method}_s{seed}.json',
                  dict(names=['S0', 'S1', 'S2', 'S3'], held_in=3, summary=dict(acc=row['acc'][SIDES[0]])))
            hashes[f'exclude/{method}_s{seed}.json'] = pt.sha(root / 'exclude' / f'{method}_s{seed}.json')
            rows.append(row)
        table = dict(seeds=pt.SEEDS, tolerance=1e-6, max_abs_deviation=2.5e-7 if method == 'ewc' else 0.0, max_abs_deviation_column=0.0)
        for key, value in [('acc', lambda r, side: r['acc'][side]), ('column_final', lambda r, side: r['column'][side][-1])]:
            x = np.array([[value(r, side) for side in SIDES] for r in rows])
            table[key] = dict(zip(SIDES, x.mean(0).tolist()), mean_difference=float((x[:, 1] - x[:, 0]).mean()))
        methods[method] = table
    write(root / 'h1_exclude.json', dict(task='h1', session='S1', excluded_bins=40, excluded_index=list(range(40)), seeds=pt.SEEDS,
                                         scored_bins=dict(zip(SIDES, [1600, 1560])), complete=True, max_abs_deviation=2.5e-7,
                                         max_abs_deviation_column=0.0, methods=methods, records_sha256=hashes))
    return methods


def test_duplicates_fixture():
    with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
        paths = dict(root=Path(temp) / 'overlap_segments', study=Path(temp) / 'study')
        methods = overlap_fixture(**paths)
        lines, sources = ss.duplicates(**paths)
        located, rows = bodies(lines)
        clean('minival fixture', lines)
        assert located == [['S0', '300', '300', '0', '0', '0', '1,500'], ['S1', '350', '250', '60', '40', '40', '1,600'],
                           ['S2', '1,250', '1,250', '0', '0', '0', '1,700'], ['Total', '1,900', '1,800', '60', '40', '40', '4,800']]
        assert len(rows) == 14 and len(sources) == 2 + 2 * 14 * 10
        assert rows == [[pt.LABEL[method], *shifts(methods[method])] for method in pt.MAIN]
        assert len({tuple(row[4:]) for row in rows if METHOD[row[0]] in KEPT}) == 1 and len({tuple(row[4:]) for row in rows}) == 6
        largest = max(abs(m['acc']['mean_difference']) for m in methods.values())
        bound = [k / 1000 for k in range(100) if k / 1000 >= largest][0]
        assert bound - 0.001 < largest <= bound
        assert f'changes by at most {num(bound, 3)}, and the order of the 14 methods by ACC is the same.' in lines[1]
        assert all(part in lines[1] for part in ['4 held-in files', '1,900 bins', 'the 3 held-in sessions', '1,800 of the duplicated',
                                                 '60 in a gap', '40 in a test segment', 'the second held-in session (file name S1)',
                                                 '2.5\\%', '1,600 scored bins', '0.83\\%', '4,800 scored bins', '$2.5\\times10^{-7}$',
                                                 'FALCON file names, which count from S0.'])
        target = paths['root'] / 'exclude' / 'hdc_s127.json'
        record = load(target)
        write(target, {**record, 'acc': dict(zip(SIDES, [0.1, 0.2]))})
        assert refused(ss.duplicates, **paths)
        write(target, record)
        summary, counts = load(paths['root'] / 'h1_exclude.json'), load(paths['root'] / 'h1_count.json')
        replay = summary['methods']['replay']
        moved = {**summary['methods'], 'replay': {**replay, 'acc': {**replay['acc'], 'mean_difference': 0.0}}}
        for change in [dict(complete=False), dict(session='S2'), dict(excluded_bins=41), dict(seeds=pt.SEEDS[:5]), dict(methods=moved),
                       dict(max_abs_deviation=0.0)]:
            write(paths['root'] / 'h1_exclude.json', {**summary, **change})
            assert refused(ss.duplicates, **paths), change
        write(paths['root'] / 'h1_exclude.json', summary)
        write(paths['root'] / 'h1_count.json', {**counts, 'total': {**counts['total'], 'gap': 61}})
        assert refused(ss.duplicates, **paths)
        write(paths['root'] / 'h1_count.json', counts)
        assert not refused(ss.duplicates, **paths)
    for change in [dict(flip=True), dict(apart=True)]:
        with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
            paths = dict(root=Path(temp) / 'overlap_segments', study=Path(temp) / 'study')
            overlap_fixture(**paths, **change)
            assert refused(ss.duplicates, **paths), change


def test_number_forms():
    x = [0.31, 0.35, 0.29, 0.40, 0.33]
    assert math.isclose(ss.half_width(x), stats.t.ppf(0.975, 4) * np.std(x, ddof=1) / math.sqrt(5), abs_tol=1e-12)
    assert ss.banded(x) == band(x)
    forms = {1e-06: '$10^{-6}$', 3e-06: r'$3\times10^{-6}$', 0.0003: r'$3\times10^{-4}$', 10.0: '$10$', 100.0: '$10^{2}$', 1e7: '$10^{7}$',
             1.19e-07: r'$1.19\times10^{-7}$', 1.18e-14: r'$1.18\times10^{-14}$', 5.2e-09: r'$5.2\times10^{-9}$', 1.0: '$1$', 3.0: '$3$'}
    assert all(bs.power(value) == form == bs.esc(bs.power(value)) for value, form in forms.items())
    assert all(scientific(value) == form for value, form in forms.items())
    assert bs.power(3.14e-5, 2) == r'$3.1\times10^{-5}$' and bs.esc('a_b $') == r'a\_b \$'
    assert [bs.listed(v) for v in [[1], [1, 2], [1, 2, 3]]] == ['1', '1 and 2', '1, 2, and 3']
    table = bs.tex_table('c', ['a', 'b', 'c'], [['x', 1, -2], 'Group of R-squared', ['y', 3, 4]]).splitlines()
    assert table[-4:-1] == [r'x & 1 & $-$2 \\', r'\multicolumn{3}{l}{\textit{Group of $R^2$}} \\', r'y & 3 & 4 \\']
    wide = bs.tex_table('c', ['a', 'b'], [['x', 1], ['y', 2], ['z', 3], ['w', 4]], width=0.5, block=2).splitlines()
    assert wide[0].endswith(r'{4pt}\setlength{\LTleft}{0.25\textwidth}\setlength{\LTright}{\LTleft}')
    assert wide[1] == r'\begin{longtable}{@{\hspace{\tabcolsep}\extracolsep{\fill}}lr}'
    assert wide[-5:-1] == [r'x & 1 \\*', r'y & 2 \\', r'z & 3 \\*', r'w & 4 \\']
    assert r'\multicolumn{2}{l}{\makebox[0pt][l]{\textit{Group}}} \\' in bs.tex_table('c', ['a', 'b'], ['Group', ['x', 1]], width=0.5)
    assert refused(bs.tex_table, caption='c', headers=['a'], rows=[['x']] * 3, block=2)
    assert refused(bs.tex_table, caption='c', headers=['a'], rows=[['x'], 'Group'], block=2)
    assert [bs.prob(value) for value in [0, 1, 0.0117, 0.000123, 5.2e-09]] == ['0', '1', '0.0117', '0.000123', forms[5.2e-09]]


def test_no_e_notation():
    for fixture in FIXTURES:
        body = document(fixture).split(r'\begin{document}', 1)[1]
        assert not [line for line in body.splitlines() if E_NOTATION.search(line)], fixture
    assert E_NOTATION.search('lr=3e-06, epochs=1') and E_NOTATION.search('tolerance is 1e-06.') and E_NOTATION.search('& 1.19e-07 &')
    assert not E_NOTATION.search(r'figures/s3_time_resolved.pdf, 2.5.1+cu124, i9-14900HX, $3\times10^{-6}$, 20121004')


def test_configurations_in_columns():
    rows = dict(parsed(document()))['All candidates in the finite confirmation. Nonfinite predictions are ineligible for selection.']
    expected = []
    for task in pt.TASKS:
        detail = load(bs.RESULTS / 'baseline_robustness/selection' / f'{task}.json')['methods']
        for method in pt.GRADIENT:
            for c in detail[method]['candidates']:
                weight = c['config'].get('ewc')
                expected.append([task.upper(), pt.LABEL[method], scientific(c['config']['lr']), str(c['config']['epochs']),
                                 scientific(weight) if weight else '', f"{c['inner_mean_acc']:.5f}"])
    assert len(rows) == 158 and [row[:6] for row in rows] == expected
    assert all((row[4] != '') == (row[1] == 'EWC') for row in rows)


def test_labels_of_keys_and_terms():
    text = document()
    body = text.split(r'\begin{document}', 1)[1]
    counts = parsed(text)[0][1]
    assert [row[0] for row in counts] == ['Stream ACC'] * 4 + ['Final held-out $R^2$'] * 4
    assert '\\_' not in body and 'R-squared' not in body.replace(r'\texorpdfstring{$R^2$}{R-squared}', '')
    assert "Cliff's delta" in body and 'development seeds 11, 23, and 37' in body
    assert 'LaTeX source of this supplement' in body
    assert 'Hyperdimensional computing (HDC) names the proposed decoder with the Fourier holographic reduced representation (FHRR) code.' in body
    assert load(ss.YARDSTICKS)['tolerance'] == bs.FIXED == 0.03 and load(ss.ENDPOINT)['protocol']['margins'] == [0.01, 0.02, 0.03, 0.05]
    assert ('The tolerance of 0.03 was fixed first, for stream ACC. The held-out endpoint and the tolerances of 0.01, 0.02, and 0.05 are '
            'post hoc analyses of the saved predictions, with no outer-score model selection.') in body


def test_control_labels_equal_manuscript():
    printed = ss.TOST.with_name('feature_controls.md').read_text()
    label = bs.CONTROLS['linear_gf']
    assert label == 'Linear $[g,1,f]$' and printed.count(f'| {label} |') == 3 and r'| Control | $\lambda$ |' in printed
    text = document()
    # The section on feature controls, before the controls under the duration-matched selection.
    accuracy, resources, grid = [(caption, rows) for caption, rows in parsed(text.split(r'\section{Duration-matched selection}')[0])
                                 if 'ontrol' in caption]
    assert [row[1] for row in accuracy[1]] == [row[1] for row in resources[1]] == [label, 'Random ReLU'] * 3
    assert r'The column $\lambda$ gives the selected ridge penalty.' in accuracy[0] and r'control penalty $\lambda$.' in grid[0]
    assert text.count(r'Task & Control & $\lambda$ & ACC (SD)') == 2 and text.count(r'$\lambda$ & H1 linear') == 2
    assert [row[2] for row in accuracy[1]] == ['3000', '30000', '300', '3000', '1000', '3000']


def test_minus_signs_and_p():
    for fixture in FIXTURES:
        text = worded(document(fixture))
        assert not HYPHEN.search(text) and not re.search(r'MINUS(?!\d)', text) and not UPRIGHT.search(text), fixture
    body = document()
    assert worded(body).count('MINUS') == body.count('$-$') > 500
    counts = {'Adjusted $p$ & NI': 16, 'The $p$ values are Bonferroni-adjusted within endpoint and tolerance.': 8, 'BWT & ACC Holm $p$': 2,
              'Wilcoxon $p$ values': 1, 'Raw $p$ & Holm $p$ & BWT diff & BWT Holm $p$': 6, r'95\% $t$ half-width': 6, r'95\% $t$ intervals': 1,
              'Positive seeds & Holm $p$ & BWT & BWT Holm $p$': 2}
    assert {part: body.count(part) for part in counts} == counts
    forms = {'-0.0035': '$-$0.0035', '(-0.0069, -0.0001)': '($-$0.0069, $-$0.0001)', '-0.004 (0.005)': '$-$0.004 (0.005)', '$10^{-6}$': '$10^{-6}$',
             'i9-14900HX': 'i9-14900HX', 'FT-full-tag': 'FT-full-tag', 'seed-101': 'seed-101', '1-0.05/12': '1-0.05/12', '0.0000': '0.0000',
             r'$-3\times10^{-6}$': r'$-3\times10^{-6}$', 'a $x$ b -2 $y^{-1}$ -3': 'a $x$ b $-$2 $y^{-1}$ $-$3'}
    assert all(bs.minus(text) == form and form.replace('$-$', '-') == text for text, form in forms.items())
    assert HYPHEN.search('& -0.0035 &') and all(UPRIGHT.search(part) for part in ['Holm p &', 'P adjusted', r'95\% t half-width'])
    assert not UPRIGHT.search(r'H1 P(nd) \begin{figure}[!ht] top test')


def test_minus_keeps_values():
    keep, bs.minus = bs.minus, lambda text: text
    try:
        data = bs.load_all(ss.STUDY, ss.ENDPOINT)
        data['sections'] = {name: lines for name, (lines, _) in made.__wrapped__().items()}
        hyphened = bs.render(data)
    finally:
        bs.minus = keep
    signed = document()
    assert '$-$' not in hyphened and len(HYPHEN.findall(worded(hyphened))) == signed.count('$-$') and signed.replace('$-$', '-') == hyphened


def test_h1_sessions_are_file_names():
    manifest = load(pt.ROOT / 'mjcs/results/provenance/manifest_h1.json')
    names = load(ss.STUDY / 'stream' / 'h1' / 'full' / 'hdc_s101.json')['names']
    assert names == [f'S{i}' for i in range(13)] and set(names) == {row['session'] for row in manifest}
    if H1_NEW_TO_OLD is not None:
        falcon = {tag: old.split('_set_')[0] for tag, old in H1_NEW_TO_OLD.items()}
        assert set(names) == set(falcon.values())
        assert all(falcon[re.search(r'_ses-(\w+)\.nwb', row['file']).group(1)] == row['session'] for row in manifest)
    sessions, h1, m1, m2 = tables('diagnostics')
    reuse, located, dose, matched = tables('reuse')[1], tables('minival')[0], tables('dose'), tables('matched')
    timed, decoded = tables('timing')[2:]
    scored = [head[1:-1] for head in heads(built('update')[0])]
    labels = [row[1] for row in sessions if row[0] == 'H1'] + [row[0] for row in h1] + [row[0] for row in located[:-1]] + scored[0]
    labels += [cell for row in reuse if row[0] == 'H1' for cell in row[2:4]] + [row[1] for row in dose[5] if row[0] == 'H1']
    labels += [row[2] for row in timed if row[1] == 'H1'] + [row[1] for row in decoded if row[0] == 'H1']
    assert len(labels) == 7 + 4 * 7 + 6 + 7 + 2 * 2 * 6 + 7 + 2 * 2 * 7 + 2 and set(labels) <= set(names)
    dated = [row[1] for row in sessions if row[0] != 'H1'] + [row[0] for row in m1 + m2] + scored[1] + scored[2]
    dated += [cell for row in reuse if row[0] != 'H1' for cell in row[2:4]] + [row[0] for row in dose[3] + dose[4]]
    dated += [row[1] for row in dose[5] if row[0] != 'H1'] + heads(built('dose')[0])[-1][3:] + [row[0] for row in matched[12] + matched[13]]
    dated += [row[2] for row in timed if row[1] != 'H1'] + [row[1] for row in decoded if row[0] != 'H1']
    assert len(dated) == 7 + 4 * 7 + 7 + 2 * 2 * 5 + 4 * 7 + 3 * 7 + 7 + 3 + 4 * 2 + 4 * 4 * 2 + 2 * 2 * 7 + 4
    assert all(re.fullmatch(r'20(12|20)[01]\d[0-3]\d', label) for label in dated)
    for name in SECTIONS:
        text, listing = joined(name), ['update', 'diagnostics', 'reuse', 'dose', 'minival']
        assert set(re.findall(r'(?<![\w/])S\d+\b', text)) <= set(names), name
        assert text.count('H1 sessions are listed by their FALCON file names, which count from S0') == (name in listing), name
        assert text.count('M1 and M2 sessions by their recording dates') == (name in listing[:4]), name
        assert text.count('Sessions are named by their recording dates.') == dict(dose=3, matched=2).get(name, 0), name
    assert joined('timing').count('Sessions are named as in the section on session diagnostics.') == 1
    assert '\n'.join(built('minival')[0]).count('the second held-in session (file name S1)') == 2
    assert refused(ss.naming, names=['S0', 'S2']) and refused(ss.naming, names=['S0', '20121004'])
    assert ss.naming(['S3', 'S4'], False) == 'H1 sessions are listed by their FALCON file names, which count from S3.'


def test_scores_after_update_equal_records():
    lines, sources = built('update')
    printed, complete = ss.TOST.with_name('compact.md').read_text(), dict(parsed(document()))
    costs, = [rows for caption, rows in complete.items() if caption.startswith('Complete analytic costs, plasticity')]
    assert len(sources) == len(set(sources)) == 3 * 14 * 10 and not any('section{' in line for line in lines)
    moved = set()
    for i, (task, head, table) in enumerate(zip(pt.TASKS, heads(lines), tables('update'))):
        runs = {m: [load(ss.STUDY / 'stream' / task / 'full' / f'{m}_s{seed}.json') for seed in pt.SEEDS] for m in pt.MAIN}
        first = runs['frozen'][0]
        assert head == ['Method', *first['names'][first['held_in']:], 'Mean']
        group = r'\multicolumn{%d}{l}{\makebox[0pt][l]{\textit{%s}}}' % (len(head), '%s')
        assert [row[0] for row in table if len(row) == 1] == [group % label for label, _ in pt.GROUPS[1:3]]
        assert all((r'\multicolumn{16}{l}{\textit{%s}} \\' % label) in printed for label, _ in pt.GROUPS[1:3])
        rows = [row for row in table if len(row) > 1]
        assert [row[0] for row in rows] == [pt.LABEL[m] for _, methods in pt.GROUPS[:3] for m in methods] and len(rows) == 14
        for row in rows:
            group = runs[METHOD[row[0]]]
            scores = np.array([after(r) for r in group])
            assert row[1:-1] == [num(v, 3) for v in scores.mean(0)], (task, row)
            assert row[-1] == num(np.mean([r['summary']['plasticity'] for r in group]), 3) == dict((c[0], c[4 + i]) for c in costs)[row[0]]
            if any(not np.allclose(after(r), r['R'][-1][r['held_in']:], rtol=0, atol=1e-12) for r in group):
                moved.add(METHOD[row[0]])
    kept = [pt.LABEL[m] for m in pt.GROUPS[2][1] if m in moved]
    assert kept and 'frozen' not in moved and f'For the session-tagged methods other than {bs.listed(kept)}, later updates leave' in lines[0]


def update_fixture(study, moved=()):
    """Streams of the 14 methods in which later updates change the scores of the untagged methods and of the methods in moved. TEST ONLY numbers."""
    rng = np.random.default_rng(13)
    for task in pt.TASKS:
        for method in pt.MAIN:
            for seed in pt.SEEDS:
                final = rng.uniform(0.2, 0.6, 3)
                own = final + (rng.uniform(0.01, 0.05, 3) if method in [*pt.GROUPS[1][1], *moved] else 0)
                write(study / 'stream' / task / 'full' / f'{method}_s{seed}.json', stream(task, final, own, method=method, seed=seed))


def test_scores_after_update_fixture():
    start = 'Frozen has no update, so its row gives the pretrained readout. For the session-tagged methods'
    for moved, clause in [((), ''), (('hdc_bound',), ' other than HDC-bound'), (('last_tag', 'hdc_bound'), ' other than FT-last-tag and HDC-bound')]:
        with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
            study = Path(temp) / 'study'
            update_fixture(study, moved)
            lines, sources = ss.after_update(study)
            clean('update fixture', lines)
            assert f'{start}{clause}, later updates leave these scores unchanged, so they are also the final scores.' in lines[0]
            assert len(sources) == 3 * 14 * 10 and [len(t) for t in bodies(lines)] == [14 + 2] * 3
            assert heads(lines) == [['Method', *FIXTURE[task][2:], 'Mean'] for task in pt.TASKS]
            runs = [load(study / 'stream' / 'm1' / 'full' / f'replay_s{seed}.json') for seed in pt.SEEDS]
            scores = np.array([after(r) for r in runs])
            assert bodies(lines)[1][5] == ['Replay', *[num(v, 3) for v in scores.mean(0)], num(scores.mean(), 3)]
            assert bodies(lines)[1][5][1:3] != [num(v, 3) for v in np.mean([r['R'][-1][2:4] for r in runs], 0)]
            if moved:
                continue
            target = study / 'stream' / 'm2' / 'full' / 'hdc_s127.json'
            record = load(target)
            for change in [dict(summary={**record['summary'], 'plasticity': record['summary']['plasticity'] + 1e-6}), dict(held_in=3),
                           dict(names=record['names'][::-1]), dict(R=record['R'][1:])]:
                write(target, {**record, **change})
                assert refused(ss.after_update, study=study), change
            write(target, record)
            still = study / 'stream' / 'h1' / 'full' / 'frozen_s101.json'
            record, apart = load(still), np.array(load(still)['R'])
            apart[1, 2] += 0.01
            write(still, {**record, 'R': apart.tolist(), 'summary': {**record['summary'], 'plasticity': record['summary']['plasticity'] + 0.01 / 3}})
            assert refused(ss.after_update, study=study)
            write(still, record)
            assert not refused(ss.after_update, study=study)
    with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
        update_fixture(Path(temp) / 'study', pt.GROUPS[2][1])
        assert refused(ss.after_update, study=Path(temp) / 'study')


def drawn():
    """Session-level figures as the build draws them, kept in memory."""
    spec = importlib.util.spec_from_file_location('supplement_figures', bs.ROOT / 'mjcs/code/figures.py')
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    plots.style()
    kept = {}
    plots.save = lambda fig, out, name: kept.update({name: fig})
    streams = plots.load(ss.STUDY)
    plots.f1_sessions(streams, None)
    plots.f2_heatmaps(streams, None)
    return plots, kept


def test_figure_captions_match_figures():
    plots, figures = drawn()
    caption = {name: re.search(r'figures/%s\.pdf\}\n\n\\caption\{(.*?)\}\\end\{figure\}' % name, document(), flags=re.S).group(1)
               for name in ['f1_per_session', 'f2_heatmaps']}
    first = {task: load(ss.STUDY / 'stream' / task / 'full' / f'frozen_s{pt.SEEDS[0]}.json') for task in pt.TASKS}
    names = {task: r['names'] for task, r in first.items()}
    axes = dict(zip(pt.TASKS, figures['f1_per_session'].axes))
    ticks = {task: [t.get_text() for t in ax.get_xticklabels()] for task, ax in axes.items()}
    assert set(ticks['h1']) <= set(names['h1']) and (ticks['h1'][0], ticks['h1'][-1]) == (names['h1'][0], names['h1'][-1]) == ('S0', 'S12')
    assert 'the FALCON file identifiers S0 to S12 on H1 and the recording date as month/day on M1 and M2' in caption['f1_per_session']
    days = {task: [datetime.datetime.strptime(name, '%Y%m%d') for name in names[task]] for task in ['m1', 'm2']}
    assert all(ticks[task] == [f'{day:%m/%d}' for day in days[task]] for task in days)
    held_out = days['m2'][first['m2']['held_in']:]
    assert sum(f'so {day:%m/%d} is the M2 session of {day:%B} {day.day}.' in caption['f1_per_session'] for day in held_out) == 1
    assert len(plots.SHOWN) == 9 and set(plots.SHOWN) <= set(pt.MAIN) and len(pt.MAIN) == 14
    assert caption['f1_per_session'].startswith('Final $R^2$ of every session for 9 of the 14 shared-backbone methods. The y-axis ranges differ')
    assert plots.UNTAGGED == set(pt.GROUPS[1][1]) and 'dashed' not in caption['f1_per_session']
    for task, ax in axes.items():
        means = {m: line for line in ax.lines for m in plots.SHOWN
                 if line.get_linestyle() == 'None' and line.get_markersize() > 3 and line.get_marker() == plots.MARKER[m]
                 and same_color(line.get_color(), plots.COLOR[m])}
        assert set(means) == set(plots.SHOWN), task
        assert all(len(line.get_xdata()) == len(names[task]) for line in means.values())
        assert all(same_color(means[m].get_markerfacecolor(), plots.COLOR[m]) for m in plots.SHOWN if m in pt.GROUPS[2][1]), task
        assert all(same_color(means[m].get_markerfacecolor(), 'white') for m in plots.SHOWN if m in pt.GROUPS[1][1]), task
        edge = first[task]['held_in'] - 0.5
        assert sum(list(line.get_xdata()) == [edge, edge] for line in ax.lines) == 1, task
    assert 'Filled markers are session-tagged methods and open markers are untagged methods.' in caption['f1_per_session']
    assert 'The vertical line separates held-in and held-out sessions.' in caption['f1_per_session']
    # The columns of the bottom row carry every session, labeled as in the preceding figure, and the other rows carry no session labels.
    labels = [([t.get_text() for t in ax.get_xticklabels()], ax.get_xlabel()) for ax in figures['f2_heatmaps'].axes]
    assert [found for found, title in labels if title == 'Session'] == [names['h1'], *[[f'{day:%m/%d}' for day in days[task]] for task in ['m1', 'm2']]]
    assert not [found for found, title in labels if title != 'Session' and set(found) & {*names['h1'], *ticks['m1'], *ticks['m2']}]
    assert ('labeled as in the preceding figure by the FALCON file identifiers S0 to S12 on H1 and by the recording date as month/day on M1 and '
            'M2.') in caption['f2_heatmaps']
    plots.plt.close('all')


def test_units_and_method_groups():
    spaced = re.compile(r'\d (?:ms|s|min|h)\b|\d+ (?:milliseconds|seconds|minutes|hours)\b')
    for fixture in FIXTURES:
        body = document(fixture).split(r'\begin{document}', 1)[1]
        assert not spaced.search(body), fixture
        assert not re.search(r'(?<!session-)(?<!Session-)(?<![Uu]n)tagged', body), fixture
    assert spaced.search('sampled at 1 ms.') and spaced.search('first 20 s after') and spaced.search('60 minutes of decoding')
    assert not spaced.search(r'at 1~ms, 0.5 minus 0.125, 10 seeds, the 4 held-out sessions, the 14 shared-backbone methods')
    body = document()
    assert body.count('y-axis ranges differ per task') == 2 and 'the resident memory of the process, sampled at 1~ms, on the CPU.' in body
    assert r'\section{Computation of a session}' in body and 'Total computation of one session for the 14 shared-backbone methods.' in body
    assert ('The Python, NumPy, and PyTorch random generators are reset to the run seed immediately before every stream, after the checkpoint '
            'is loaded, so the two evaluations of a method differ in configuration alone.') in body
    assert 'Validation of the exact solver against the stream records: largest absolute differences in the score matrices' in body


def test_environment_and_hidden_scores():
    tables = dict(parsed(document()))
    raw = load(ss.TIMING / 'raw/cuda_h1_hdc_r0.json')['measurement_environment']
    assert raw['cpu_affinity'] == [0, 2, 4, 6] and raw['cpu_model'] in bs.PERFORMANCE
    environment, = [rows for caption, rows in tables.items() if caption.startswith('Measurement environment of the timing records.')]
    assert dict(environment)['CPU affinity'] == 'performance cores 0, 2, 4, and 6'
    assert bs.pinned(raw) == 'performance cores ' + bs.listed(raw['cpu_affinity'])
    assert bs.pinned({**raw, 'cpu_affinity': [0, 16]}) == 'cores 0 and 16' and bs.pinned({**raw, 'cpu_model': 'TEST ONLY'}) == 'cores 0, 2, 4, and 6'
    model = re.search(r'model name\s*:\s*(.*)', Path('/proc/cpuinfo').read_text()).group(1)
    listing = Path('/sys/devices/cpu_core/cpus')
    if model in bs.PERFORMANCE and listing.exists():
        low, high = map(int, listing.read_text().split('-'))
        assert list(bs.PERFORMANCE[model]) == list(range(low, high + 1))
    hidden = load(bs.RESULTS / 'hidden_m1_selected/selected_hidden_test_verification.json')
    keys = ['Held Out R2 Mean', 'Held Out R2 Std.', 'Held In R2 Mean', 'Normalized Latency']
    expected = [[r['task'].upper(), str(r['submission']['id']), *[num(r['result'][f"test_split_{r['task']}"][k], 3) for k in keys]]
                for r in hidden['rows']]
    assert tables['Verified hidden-test scores for the selected configurations.'] == expected and len(expected) == 3
    checked, = [r for r in hidden['rows'] if 'verified_container_config' in r]
    container, selected = checked['verified_container_config'], load(ss.STUDY / 'selection' / f"{checked['task']}.json")['hdc']
    assert container['params'] == selected and container['seed'] == pt.SEEDS[0] and checked['task'] == 'm1'
    assert all(r['submission']['status'] == 'finished' for r in hidden['rows'])
    text = ('The table gives the hidden-test scores that the benchmark platform reports for the inner-selected configurations at seed '
            f'{pt.SEEDS[0]}, with standard deviations across sessions. The M1 submission uses the selected code dimension '
            f"$D={selected['dimension']}$, and its container artifacts match the selected configuration and checkpoint. The scores were "
            'read from the platform records, with no score-based configuration choice and no new submission.')
    assert text in document()


def timing_cells(root, held_out, timed):
    """Rows of the timing tables computed from the raw records of session_timing.py, and the records."""
    raw = [load(path) for path in sorted((root / 'raw').glob('*.json'))]
    calls = {(r['device'], r['task'], r['method']): r for r in map(load, sorted((root / 'latency').glob('*.json')))}
    groups, sessions, latency = [], [], []
    spans = {}
    for device, name in [('cuda', 'GPU'), ('cpu', 'CPU')]:
        peak, step = ('cuda_peak_allocated_bytes', 'cuda_increment_allocated_bytes') if device == 'cuda' else ('process_rss_peak_bytes',
                                                                                                             'process_rss_increment_bytes')
        for task in pt.TASKS:
            for method in timed[device]:
                records = [r for r in raw if (r['device'], r['task'], r['method']) == (device, task, method)]
                assert sorted(r['repetition'] for r in records) == list(range(2 * len(held_out[task])))
                rows = [row for r in records for row in r['rows']]
                # Every session is measured first in 2 processes and in a later position in the others.
                assert all(sum(row['name'] == s and row['position'] == 0 for row in rows) == 2 for s in held_out[task])
                first = [np.mean([row['seconds'] for row in rows if row['name'] == s and row['position'] == 0]) for s in held_out[task]]
                later = [np.median([row['seconds'] for row in rows if row['name'] == s and row['position'] > 0]) for s in held_out[task]]
                spans[device, task, method] = first, later
                start = [np.median([r[key] for r in records]) for key in session_timing.STARTUP]
                label = 'HDC (feature-space solve)' if method == 'hdc_primal' else pt.LABEL[method]
                groups.append([name, task.upper(), label, *[num(v, 3) for v in [np.mean(first), np.mean(later), *start]],
                               *[num(max(row[key] for row in rows) / 2 ** 20, 1) for key in [peak, step]]])
        for task in pt.TASKS:
            for j, s in enumerate(held_out[task]):
                sessions += [[name, task.upper(), s, label, *[num(spans[device, task, m][i][j], 3) if m in timed[device] else ''
                                                              for m in session_timing.METHODS]] for i, label in enumerate(['First', 'Recurring'])]
    for task in pt.TASKS:
        for path, label in [('pretrained', 'Pretrained readout'), ('hdc', 'HDC')]:
            ms = {device: np.array(calls[device, task, path]['bin_ms'][calls[device, task, path]['warm_bins']:]) for device in ['cuda', 'cpu']}
            assert {calls[device, task, path]['session'] for device in ms} == {held_out[task][0]}
            latency.append([task.upper(), held_out[task][0], label, *[num(f(ms[device]), 3) for device in ['cuda', 'cpu']
                                                                        for f in [np.median, lambda x: np.percentile(x, 95)]]])
    return groups, sessions, latency, raw, list(calls.values())


def environment_rows(raw, calls):
    """Rows of the environment table computed from the raw records."""
    (environment, versions), = {(json.dumps(r['measurement_environment'], sort_keys=True), json.dumps(r['software_versions'], sort_keys=True))
                                for r in raw + calls}
    environment, versions = json.loads(environment), json.loads(versions)
    (gpu, ), (threads, ) = {r['gpu'] for r in raw + calls if r['device'] == 'cuda'}, {r['threads'] for r in raw + calls}
    loads = {device: [r['system_load_start'][0] for r in raw if r['device'] == device] for device in ['cuda', 'cpu']}
    return [['CPU model', environment['cpu_model']], ['CPU affinity', bs.pinned(environment)], ['GPU', gpu], ['PyTorch', versions['torch']],
            ['CUDA runtime', versions['cuda_runtime']], ['NumPy', versions['numpy']], ['Python', versions['python']], ['Threads', str(threads)],
            *[[f'Load at start, {name} processes', f'minimum {num(min(loads[d]), 2)}, median {num(np.median(loads[d]), 2)}, maximum '
               f'{num(max(loads[d]), 2)}'] for d, name in [('cuda', 'GPU'), ('cpu', 'CPU')]]]


def test_timing_equals_records():
    timed = dict(cuda=session_timing.METHODS, cpu=['hdc', 'closed_linear', 'readout_tag'])
    summary, latency = load(ss.TIMING / 'summary.json'), load(ss.TIMING / 'latency_summary.json')
    groups, sessions, decoded, raw, calls = timing_cells(ss.TIMING, HELD_OUT, timed)
    # The groups, processes and latency records that submission_audit.check_timing expects.
    assert sorted((g['device'], g['task'], g['method']) for g in summary) == sorted((d, t, m) for d in timed for t in pt.TASKS for m in timed[d])
    assert len(summary) == 24 and all(g['repetitions'] == 2 * len(HELD_OUT[g['task']]) and g['complete_rotation'] for g in summary)
    assert len(raw) == 224 and len(latency) == len(calls) == 12
    assert {(r['device'], r['task'], r['method']) for r in latency} == {(d, t, p) for d in timed for t in pt.TASKS for p in session_timing.PATHS}
    for task in pt.TASKS:
        assert [m['name'] for m in load(ss.RESOURCES / f'{task}_prefix_manifest.json')] == HELD_OUT[task]
    environment, *shown = tables('timing')
    assert shown == [groups, sessions, decoded] and len(groups) == 24 and len(sessions) == 2 * 2 * 14 and len(decoded) == 6
    assert environment == environment_rows(raw, calls) and environment[1] == ['CPU affinity', 'performance cores 0, 2, 4, and 6']
    assert {r['seed'] for r in raw + calls} == {101} and {r['protocol'] for r in raw} == {session_timing.PROTOCOL}
    text = joined('timing')
    worst = max(r['max_abs_offline_difference'] for r in calls)
    # A run decodes the first 2,000 bins of the suffix, or the whole suffix where it is shorter, which is the case on M1.
    runs = {task: {(r['bins'], r['bins'] - r['warm_bins'], min(r['bins_requested'], r['suffix_bins'])) for r in calls if r['task'] == task}
            for task in pt.TASKS}
    assert {r['warm_bins'] for r in calls} == {200} and {r['bins_requested'] for r in calls} == {2000}
    assert all(len(runs[task]) == 1 and next(iter(runs[task]))[0] == next(iter(runs[task]))[2] for task in pt.TASKS)
    timed = [next(iter(runs[task]))[1] for task in pt.TASKS]
    assert timed[0] == timed[2] == 1800 and timed[1] < 1800
    for part in ['measured with 4 processor threads on performance cores 0, 2, 4, and 6, in a fresh process for every repetition.',
                 'two AdamW steps on a copy of the model with a 256-bin batch', 'Cholesky factorization, and solve of order 2,048.',
                 'at seed 101 and starts the method afresh for each prefix.',
                 'The session measured first rotates over $2T$ fresh processes per task and method, 14, 6, and 8 on H1, M1, and M2, so each '
                 'session runs first in exactly two processes.', 'Recurring is the median over the 12, 4, and 6 processes on H1, M1, and M2',
                 'Decoding latency is the time of one causal call per 20~ms bin at a batch size of 1, on the scored test suffix',
                 'A run decodes the first 2,000 bins of the scored test suffix of the session, or the whole suffix where it is shorter, and the '
                 f'statistics use the calls after the first 200, which are {bs.listed([f"{n:,}" for n in timed])} calls on H1, M1, and M2.',
                 f"differ from the offline predictions by at most {bs.power(worst, 2) if worst else '0'} target standard deviations.",
                 f"over the {sum(r['device'] == 'cuda' for r in raw)} GPU processes and the {sum(r['device'] == 'cpu' for r in raw)} CPU processes."]:
        assert part in text, part
    # Of the resource records, the section reads the prefix manifests of the timed sessions alone.
    sources = built('timing')[1]
    assert {p for p in sources if p.is_relative_to(ss.RESOURCES)} == {ss.RESOURCES / f'{task}_prefix_manifest.json' for task in pt.TASKS}
    assert len(sources) == 1 + 3 + 3 + 3 + 224 + 12


def averages(rng):
    """System load averages over 1, 5 and 15 min. TEST ONLY numbers."""
    return [float(v) for v in rng.uniform(0.2, 3, 3)]


def timing_fixture(root, resources, held_out, timed):
    """Prefix manifests, raw timing records, latency records and their summaries, as written by session_timing.py on the confirmed
    selections. TEST ONLY numbers.
    """
    rng = np.random.default_rng(29)
    environment, gpu = dict(cpu_model='TEST ONLY', cpu_affinity=[1, 3]), 'TEST ONLY GPU'
    for task in pt.TASKS:
        write(resources / f'{task}_prefix_manifest.json',
              [dict(name=name, prefix_bins=1000 + 37 * i, labeled_bins=300 + 11 * i) for i, name in enumerate(held_out[task])])
    versions = dict(python='TEST ONLY', numpy='TEST ONLY', torch='TEST ONLY', cuda_runtime='TEST ONLY')
    large = dict(checkpoint_sha256='0' * 64, prefix_cache_sha256='1' * 64, software_versions=versions)
    for device, methods in timed.items():
        for task in pt.TASKS:
            manifest = load(resources / f'{task}_prefix_manifest.json')
            for method in methods:
                identity = dict(session_timing.identity(task, method, ss.SELECTED, resources, live=False), **large)
                for repeat in range(2 * len(manifest)):
                    order, rows = session_timing.rotation(repeat, len(manifest)), []
                    for position, index in enumerate(order):
                        base, rise = (int(v) for v in rng.integers(10 ** 6, 10 ** 8, 2))
                        row = dict(position=position, session_index=index, **manifest[index], seconds=float(rng.uniform(0.1, 2)) + (position == 0),
                                   process_rss_base_bytes=base, process_rss_peak_bytes=base + rise, process_rss_increment_bytes=rise)
                        if device == 'cuda':
                            base, rise = (int(v) for v in rng.integers(10 ** 6, 10 ** 8, 2))
                            row.update(cuda_baseline_allocated_bytes=base, cuda_peak_allocated_bytes=base + rise, cuda_increment_allocated_bytes=rise)
                        rows.append(row)
                    forward = float(rng.uniform(0.1, 1))
                    write(root / 'raw' / f'{device}_{task}_{method}_r{repeat}.json',
                          dict(identity, task=task, method=method, threads=4, device=device, repetition=repeat, seed=101, order=order, rows=rows,
                               startup_first_forward_s=forward, startup_gradient_s=forward + float(rng.uniform(0.5, 3)),
                               startup_solver_s=float(rng.uniform(0.1, 0.5)), measurement_environment=environment,
                               system_load_start=averages(rng), system_load_end=averages(rng), gpu=gpu if device == 'cuda' else None,
                               protocol=session_timing.PROTOCOL))
            # The M1 suffix is shorter than the requested run.
            suffix = dict(h1=4000, m1=260, m2=4000)[task]
            for path in session_timing.PATHS:
                ms, warm = [round(float(v), 6) for v in rng.uniform(0.2, 1.5, min(300, suffix))], 50
                write(root / 'latency' / f'{device}_{task}_{path}.json',
                      dict(task=task, method=path, device=device, seed=101, threads=4, **latency_identity(task, path, resources, large),
                           session=manifest[0]['name'], primed_bins=900, suffix_bins=suffix, bins_requested=300, bins=len(ms), warm_bins=warm,
                           timed_bins=len(ms) - warm, median_ms=float(np.median(ms[warm:])), p95_ms=float(np.percentile(ms[warm:], 95)),
                           max_abs_offline_difference=float(rng.uniform(1e-7, 1e-6)), bin_ms=ms, platform='TEST ONLY',
                           measurement_environment=environment, system_load_start=averages(rng), system_load_end=averages(rng),
                           gpu=gpu if device == 'cuda' else None, protocol=session_timing.LATENCY_PROTOCOL))
    summarized(root, resources)


def summarized(root, resources):
    """Summary and validation manifest of the raw timing records and the latency summary, as session_timing.py writes them after its live
    checks of the inputs.
    """
    grouped, hashes, identities = {}, {}, {}
    for path in sorted((root / 'raw').glob('*.json')):
        record = load(path)
        key = record['device'], record['task'], record['method']
        if key not in identities:
            keys = [*session_timing.identity(key[1], key[2], ss.SELECTED, resources, live=False), *session_timing.LARGE]
            identities[key] = {k: record[k] for k in keys}
        grouped.setdefault(key, []).append(record)
        hashes[path.name] = session_timing.mr.fingerprint(path)
    summary = session_timing.summarize(grouped, hashes, identities, None, 4)
    write(root / 'summary.json', summary)
    write(root / 'validation_manifest.json',
          dict(schema_version=1, all_live_input_checks_passed=True, repeats=None, threads=4, summary_sha256=session_timing.mr.fingerprint(root / 'summary.json'),
               raw_records_sha256=hashes, groups=[dict(device=g['device'], task=g['task'], method=g['method'], identity=identities[g['device'], g['task'],
                                                                                                                                 g['method']])
                                                  for g in summary]))
    write(root / 'latency_summary.json', latency_summary(root))


def latency_identity(task, path, resources, large):
    """Source identity of a latency record: the included identities, and the checkpoint hash and software versions as measured."""
    identity = dict(session_timing.mr.included_identity(task, 'hdc', ss.SELECTED, resources),
                    timing_source_sha256=session_timing.mr.fingerprint(session_timing.__file__),
                    data_manifest_sha256=session_timing.mr.fingerprint(pt.ROOT / 'mjcs/results/provenance' / f'manifest_{task}.json'),
                    checkpoint_sha256=large['checkpoint_sha256'], software_versions=large['software_versions'])
    del identity['prefix_manifest_sha256']
    return {**identity, 'configuration': identity['configuration'] if path == 'hdc' else None}


def latency_summary(root):
    """Latency summary rows as session_timing.py writes them, taken from the records without checks."""
    return [dict({key: load(path)[key] for key in ss.LATENCY_KEYS}, record_sha256=session_timing.mr.fingerprint(path))
            for path in sorted((root / 'latency').glob('*.json'))]


def test_timing_fixture():
    held_out = dict(h1=['S6', 'S7', 'S8'], m1=['20121004', '20121017'], m2=['20201030', '20201118'])
    timed = dict(cuda=session_timing.METHODS, cpu=['hdc', 'closed_linear', 'readout_tag'])
    with tempfile.TemporaryDirectory(prefix='supplement_sections_TEST_ONLY_') as temp:
        paths = dict(root=Path(temp) / 'session_timing', resources=Path(temp) / 'resources')
        timing_fixture(**paths, held_out=held_out, timed=timed)
        lines, sources = ss.timing(**paths)
        clean('timing fixture', lines)
        groups, sessions, decoded, raw, calls = timing_cells(paths['root'], held_out, timed)
        environment, *shown = bodies(lines)
        assert shown == [groups, sessions, decoded] and environment == environment_rows(raw, calls)
        assert environment[:3] == [['CPU model', 'TEST ONLY'], ['CPU affinity', 'cores 1 and 3'], ['GPU', 'TEST ONLY GPU']]
        assert len(raw) == 8 * 2 * 7 and len(sources) == len(set(sources)) == 1 + 3 + 3 + 3 + len(raw) + 12
        text = '\n'.join(lines)
        for part in ['measured with 4 processor threads on cores 1 and 3, in a fresh process',
                     'rotates over $2T$ fresh processes per task and method, 6, 4, and 4 on H1, M1, and M2, so each session runs first in exactly two processes.',
                     'Recurring is the median over the 4, 2, and 2 processes on H1, M1, and M2',
                     'A run decodes the first 300 bins of the scored test suffix of the session, or the whole suffix where it is shorter, and the '
                     'statistics use the calls after the first 50, which are 250, 210, and 250 calls on H1, M1, and M2.',
                     'over the 70 GPU processes and the 42 CPU processes.']:
            assert part in text, part
        root = paths['root']
        target = root / 'raw' / 'cpu_m2_closed_linear_r3.json'
        record = load(target)
        moved = {**record, 'rows': [{**row, 'seconds': row['seconds'] + 1} for row in record['rows']]}
        # A raw record that the validation manifest does not describe is refused, and a summary derived from it is used.
        write(target, moved)
        assert rejected(ss.timing, **paths)
        summarized(root, paths['resources'])
        assert not rejected(ss.timing, **paths) and bodies(ss.timing(**paths)[0])[1] == timing_cells(root, held_out, timed)[0] != groups
        write(target, record)
        summarized(root, paths['resources'])
        summary = load(root / 'summary.json')
        write(root / 'summary.json', [{**g, 'first_s': g['first_s'] + 1e-6} for g in summary])
        assert rejected(ss.timing, **paths)
        write(root / 'summary.json', summary)
        call = root / 'latency' / 'cuda_h1_hdc.json'
        record = load(call)
        for change in [dict(median_ms=record['median_ms'] + 1e-3), dict(bin_ms=record['bin_ms'][:-1]), dict(seed=113)]:
            write(call, {**record, **change})
            assert rejected(ss.timing, **paths), change
        write(call, record)
        latency = load(root / 'latency_summary.json')
        write(root / 'latency_summary.json', [{**r, 'p95_ms': r['p95_ms'] + 1e-3} for r in latency])
        assert rejected(ss.timing, **paths)
        write(root / 'latency_summary.json', latency)
        assert not rejected(ss.timing, **paths)
        write(call, {**record, 'session': held_out['h1'][1]})
        write(root / 'latency_summary.json', latency_summary(root))
        assert rejected(ss.timing, **paths)
        write(call, record)
        calls = sorted((root / 'latency').glob('*.json'))
        for path in calls:
            write(path, {**load(path), 'protocol': session_timing.LATENCY_PROTOCOL + ' TEST ONLY'})
        write(root / 'latency_summary.json', latency_summary(root))
        assert rejected(ss.timing, **paths)
        for path in calls:
            write(path, {**load(path), 'protocol': session_timing.LATENCY_PROTOCOL})
        write(root / 'latency_summary.json', latency)
        assert not rejected(ss.timing, **paths)
        kept = sorted((root / 'raw').glob('*.json'))
        for path in kept:
            write(path, {**load(path), 'protocol': session_timing.PROTOCOL + ' TEST ONLY'})
        summarized(root, paths['resources'])
        assert rejected(ss.timing, **paths)
        for path in kept:
            write(path, {**load(path), 'protocol': session_timing.PROTOCOL})
        # A missing task and method, consistently summarized, is refused by the section.
        for path in root.glob('raw/cpu_m2_readout_tag_r*.json'):
            path.unlink()
        summarized(root, paths['resources'])
        assert rejected(ss.timing, **paths)


if __name__ == '__main__':
    names = [name for name in list(globals()) if name.startswith('test_')]
    for name in names:
        globals()[name]()
    print(json.dumps(dict(passed=True, tests=names), indent=2))
