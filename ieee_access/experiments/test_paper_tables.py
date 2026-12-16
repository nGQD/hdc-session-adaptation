"""CPU checks of the manuscript table generator against the study records."""
import contextlib
import io
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import stats

import paper_tables as pt
import pytest

RESULTS = pt.HERE / 'results'
STUDY = RESULTS / 'revised_study'
ENDPOINT = RESULTS / 'revised_endpoint/endpoint_analysis.json'
CACHE = {}


def tables():
    """Generate the production tables once, inside a temporary manuscript tree."""
    if not CACHE:
        CACHE['tree'] = tempfile.TemporaryDirectory(prefix='paper_tables_test_')
        CACHE['folder'] = Path(CACHE['tree'].name) / 'src/tables'
        pt.generate(STUDY, ENDPOINT, RESULTS / 'feature_controls/aggregate.json',
                    RESULTS / 'baseline_robustness/summary.json', CACHE['folder'])
    return CACHE['folder']


def rows(text):
    """Cells of every tabular row in a generated float."""
    result = []
    for line in text.splitlines():
        body, mark, tail = line.rpartition(r' \\')
        if mark and tail in ('', '[2pt]'):
            result.append([cell.strip() for cell in body.split(' & ')])
    return result


def pipe_rows(text):
    return [[cell.strip() for cell in line.strip('|').split('|')] for line in text.splitlines()[4:]]


def bare(cell):
    """A cell without emphasis, note mark, spanning, strut or padding."""
    cell = re.sub(r'\\rlap\{\\textsuperscript\{a\}\}|\\phantom\{[^}]*\}', '', cell.replace(pt.STRUT, ''))
    return re.sub(r'^\\(?:textbf|multicolumn\{\d+\}\{\w\})\{(.*)\}$', r'\1', cell)


def number(cell):
    cell = bare(cell)
    match = re.fullmatch(r'\$(?:(\d)\\times)?10\^\{(-?\d+)\}\$', cell)
    if match:
        return float(match.group(1) or 1) * 10.0 ** int(match.group(2))
    return float(cell.replace('$-$', '-').replace('\u2212', '-').replace(',', ''))


def scores(record):
    """Table metrics recomputed from one stored score matrix."""
    r = np.asarray(record['R'], dtype=float)
    k, t = record['held_in'], len(r) - 1
    final, own = r[-1], np.array([r[j + 1, k + j] for j in range(t)])
    kept = np.mean(final[k:k + t - 1] - own[:t - 1]) if t > 1 else 0.0
    return dict(acc=final.mean(), plasticity=own.mean(), acc_held_out=final[k:].mean(),
                bwt=(np.mean(final[:k] - r[0, :k]) * k + kept * (t - 1)) / (k + t - 1))


def rejects(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('Invalid input was accepted')


def test_largest_is_argmax_with_ties():
    toy = np.array([0.31, 0.52, 0.47, 0.52, 0.10])
    assert pt.largest(list(toy)) == np.flatnonzero(toy == toy.max()).tolist() == [1, 3]
    assert pt.largest([0.2, 0.7, 0.7 - 1e-9]) == [1]
    assert pt.largest([-0.3, -0.1, -0.2]) == [1]
    assert pt.largest([0.5]) == [0]


def test_number_formats():
    assert [pt.tex(v) for v in [-0.0184, 0.4904, -0.0004, 0.0005]] == ['$-$0.018', '0.490', '0.000', '0.001']
    assert pt.fmt(-0.0029) == '\u22120.003' and pt.fmt(-0.00004) == '0.000'
    assert pt.padded(0.028) == r'\phantom{$-$}0.028' and pt.padded(-0.001) == '$-$0.001'
    assert [pt.power(v) for v in [1e-5, 3e-5, 1e-3, 3e-6, 3e-3, 3e-4, 1e7, 100.0]] == [
        '$10^{-5}$', r'$3\times10^{-5}$', '$10^{-3}$', r'$3\times10^{-6}$', r'$3\times10^{-3}$',
        r'$3\times10^{-4}$', '$10^{7}$', '$10^{2}$']
    rejects(lambda: pt.power(2.5e-4))
    assert [pt.plain(v) for v in [2048, 1.0, 3000.0, 10000.0, 30000.0, 0.1]] == ['2048', '1', '3000', '10000', '30000', '0.1']
    rejects(lambda: pt.plain(1e7))
    assert [pt.gmacs(v) for v in [0, 32.27, 4.84, 21.5, 4.1, 2.0, 99.94, 99.96, 918.4, 1881.6, 7342.3]] == [
        '0', '32.3', '4.8', '21.5', '4.1', '2.0', '99.9', '100', '918', '1,882', '7,342']
    assert pt.rules(2, [3, 3]) == r'\cline{2-4}\cline{6-8}' and pt.line('a', ['b'], ['c', 'd']) == r'a & b &  & c & d \\'


def test_lower_bound_formula():
    x = np.array([-0.021, 0.006, -0.004, -0.002, 0.016, -0.025, -0.013, -0.027, -0.028, 0.005])
    se = x.std(ddof=1) / math.sqrt(len(x))
    bound = pt.lower_bound(x, 0.05, 12)
    assert math.isclose(bound, x.mean() - stats.t.ppf(1 - 0.05 / 12, 9) * se, rel_tol=1e-12)
    assert math.isclose(stats.t.ppf(1 - 0.05 / 12, 9), 3.364, abs_tol=5e-4)
    # At the bound, the one-sided test of the mean has exactly the adjusted level.
    assert math.isclose(12 * stats.t.sf((x.mean() - bound) / se, 9), 0.05, rel_tol=1e-9)
    assert math.isclose(pt.lower_bound([0.0, 2.0], 0.05, 1), 1 - math.tan(0.45 * math.pi), rel_tol=1e-9)
    assert pt.lower_bound(x, 0.05, 12) < pt.lower_bound(x, 0.05, 1) < x.mean()


def test_decisions_match_stored():
    endpoint = pt.read(ENDPOINT)
    alpha, family = endpoint['protocol']['alpha'], len(pt.TASKS) * len(pt.REFERENCES)
    assert len(endpoint['comparisons']) == 2 * family * len(endpoint['protocol']['margins'])
    for row in endpoint['comparisons']:
        bound = pt.lower_bound(row['seed_differences'], alpha, family)
        assert (bound > -row['margin']) == row['noninferior_bonferroni_12'], (row['task'], row['reference'], row['endpoint'])
    stored = {(r['task'], r['reference'], r['endpoint']): r for r in endpoint['comparisons'] if r['margin'] == pt.MARGIN}
    quantile = stats.t.ppf(1 - alpha / family, len(pt.SEEDS) - 1)
    method = {label: name for name, label in pt.LABEL.items()}
    printed = [r for r in rows((tables() / 'tost.md').read_text()) if len(r) == 11 and r[0] in ['H1', 'M1', 'M2']]
    assert len(printed) == family and len({(r[0], r[1]) for r in printed}) == family
    tally = dict(stream_acc=0, held_out_r2=0)
    for task, label, d1, b1, gap, d2, b2, interval, gap2, *decision in printed:
        assert gap == gap2 == '' and label.endswith(r'\rlap{\textsuperscript{a}}') == ((task.lower(), method[bare(label)]) == pt.NOTED)
        label = bare(label)
        for name, d, b, word in zip(tally, [d1, d2], [b1, b2], decision):
            row = stored[task.lower(), method[label], name]
            assert abs(number(d) - row['mean_difference']) <= 0.0005 + 1e-12
            assert abs(number(b) - (row['mean_difference'] - quantile * row['standard_error'])) <= 0.0005 + 1e-9
            assert word == ('yes' if row['noninferior_bonferroni_12'] else 'no')
            tally[name] += word == 'yes'
        lo, hi = map(number, interval.strip('()').split(', '))
        expected = stored[task.lower(), method[label], 'held_out_r2']['ci95_crossed_bootstrap']
        assert abs(lo - expected[0]) <= 0.0005 + 1e-12 and abs(hi - expected[1]) <= 0.0005 + 1e-12
    counts = {r['endpoint']: r['bonferroni_12'] for r in endpoint['counts'] if r['margin'] == pt.MARGIN}
    assert tally == counts


def test_selection_entries_match_records():
    chosen = {t: pt.read(STUDY / 'selection' / f'{t}.json') for t in pt.TASKS}
    weight = r'\hspace{1em}EWC weight $\lambda_{\mathrm{EWC}}$'
    data = [r for r in rows((tables() / 'selection_paper.md').read_text()) if len(r) > 1 and r[0] and 'Method' not in r[0]]
    order = [label for name in pt.GRADIENT for label in [pt.LABEL[name]] + [weight] * (name == 'ewc')]
    assert [r[0] for r in data] == order + [pt.LABEL[name] for name in pt.CLOSED]
    printed = {r[0]: r[1:] for r in data}
    checked = 0
    for name in pt.GRADIENT:
        cells = printed[pt.LABEL[name]]
        assert len(cells) == 8 and cells[2] == cells[5] == ''
        for k, task in enumerate(pt.TASKS):
            record = chosen[task]['gradient'][name]
            assert math.isclose(number(cells[3 * k]), record['lr'], rel_tol=1e-12) and cells[3 * k + 1] == str(record['epochs'])
            checked += 2
    weights = printed[weight]
    for k, task in enumerate(pt.TASKS):
        assert weights[2 * k].startswith(r'\multicolumn{2}{c}{')
        assert math.isclose(number(weights[2 * k]), chosen[task]['gradient']['ewc']['ewc'], rel_tol=1e-12)
        checked += 1
    penalty = dict(closed_linear='linear', closed_zero='closed_zero', hdc='hdc', hdc_zero='hdc_zero',
                   hdc_shared='hdc_shared', hdc_bound='hdc')
    for name in pt.CLOSED:
        cells = printed[pt.LABEL[name]]
        assert len(cells) == 11 and cells[3] == cells[7] == ''
        for k, task in enumerate(pt.TASKS):
            record, triple = chosen[task], cells[4 * k:4 * k + 3]
            if name.startswith('closed'):
                assert triple[:2] == ['n/a', 'n/a']
            else:
                assert triple[:2] == [str(record['hdc']['dimension']), f"{record['hdc']['scale']:g}"]
            assert float(triple[2]) == record[penalty[name]]['lam'] and re.fullmatch(r'\d+', triple[2])
            checked += 3
    assert checked == 6 * len(pt.GRADIENT) + 3 + 9 * len(pt.CLOSED)


def test_main_table_follows_score_matrices():
    printed = {r[0]: r[1:] for r in rows((tables() / 'compact.md').read_text()) if len(r) == 16}
    keys = ['acc', 'plasticity', 'acc_held_out', 'bwt']
    mean = {}
    for task in pt.TASKS:
        for folder, names in [('full', pt.MAIN), ('falcon', pt.FALCON)]:
            for name in names:
                runs = [scores(pt.read(STUDY / 'stream' / task / folder / f'{name}_s{seed}.json')) for seed in pt.SEEDS]
                mean[task, name] = {key: float(np.mean([r[key] for r in runs])) for key in keys}
                if name in pt.STORED:
                    assert all(abs(r['plasticity'] - r['acc_held_out']) <= 1e-9 and abs(r['bwt']) <= 1e-12 for r in runs)
    for name in [*pt.MAIN, *pt.FALCON]:
        cells = printed[pt.LABEL[name]]
        assert cells[3] == cells[7] == cells[11] == ''
        for g, key in enumerate(keys):
            for k, task in enumerate(pt.TASKS):
                cell = cells[4 * g + k]
                assert re.fullmatch(r'(\$-\$)?\d\.\d{3}', bare(cell)), cell
                assert abs(number(cell) - mean[task, name][key]) <= 0.0005 + 1e-9
                top = key != 'bwt' and mean[task, name][key] >= max(mean[task, m][key] for m in [*pt.MAIN, *pt.FALCON]) - 1e-12
                assert cell.startswith(r'\textbf{') == top, (name, task, key)
                assert cell.endswith(r'\rlap{\textsuperscript{a}}') == (key != 'bwt' and (task, name) == pt.NOTED)
    other = pt.read(RESULTS / 'baseline_robustness/summary.json')['tasks'][pt.NOTED[0]][pt.NOTED[1]]['incumbent']
    note = next(r[0] for r in rows((tables() / 'compact.md').read_text()) if 'Selected learning rate' in r[0])
    assert (f"at {pt.power(other['config']['lr'])} the {pt.NOTED[0].upper()} entries are {pt.tex(other['summary']['acc']['mean'])} (ACC) "
            f"and {pt.tex(other['summary']['acc_held_out']['mean'])} (plasticity") in note


def test_pipe_tables_follow_records():
    aggregate = {t: pt.read(STUDY / 'stats' / f'{t}_aggregate.json') for t in pt.TASKS}
    text = (tables() / 'macs_main.md').read_text()
    assert text.splitlines()[3] == '|:--|--:|--:|--:|'
    for name, cells in zip(pt.MAIN, pipe_rows(text)):
        assert cells[0] == pt.LABEL[name]
        for task, cell in zip(pt.TASKS, cells[1:]):
            value = aggregate[task][name]['adapt_macs']['mean'] / 1e9
            assert bare(cell) == pt.gmacs(value) and abs(number(cell) - value) <= 0.5
            assert re.fullmatch(r'0|\d{1,2}\.\d|\d{3}|\d{1,3},\d{3}', bare(cell)) and cell.endswith(r'\phantom{.0}') == ('.' not in bare(cell))
    controls = pt.read(RESULTS / 'feature_controls/aggregate.json')
    printed = pipe_rows((tables() / 'feature_controls.md').read_text())
    assert len(printed) == 6
    for cells, (task, kind) in zip(printed, [(t, k) for t in pt.TASKS for k in ['linear_gf', 'relu_matched']]):
        record = controls[task][kind]['hdc_minus_control_acc']
        assert cells[0] == task.upper() and number(cells[2]) == controls[task][kind]['selected']['selected_lambda']
        for cell, key in zip(cells[3:5], ['acc', 'acc_held_out']):
            assert re.fullmatch(r'\d\.\d{3}', cell) and abs(number(cell) - controls[task][kind]['metrics'][key]['mean']) <= 0.0005 + 1e-12
        ends = cells[6].strip('()').split(', ')
        lo, hi = map(number, ends)
        for shown, value in zip([number(cells[5]), lo, hi], [record['mean'], *record['paired_two_way_bootstrap_ci95']]):
            assert abs(shown - value) <= 0.0005 + 1e-12
        for end, value in zip(ends, record['paired_two_way_bootstrap_ci95']):
            assert end.startswith('\u2212') == (value < 0)
        assert re.fullmatch(r'\u2212?\d\.\d{3}', cells[5]) and re.fullmatch(r'\(\u2212?\d\.\d{3}, \u2212?\d\.\d{3}\)', cells[6])


def test_floats_pass_the_build_unchanged():
    for name, label in [('compact', 'main'), ('selection_paper', 'selection'), ('tost', 'tost')]:
        text = (tables() / f'{name}.md').read_text()
        assert text.startswith('\\begin{table*}[!t]\n\\caption{') and text.endswith('\\end{table*}\n')
        assert text.count('\\label{') == 1 and f'\\label{{tab:{label}}}' in text
        # Nothing for the cross-reference pass to rewrite outside mathematics.
        plain = re.sub(r'\$[^$]*\$', '', text)
        assert not re.search(r'\{\{|\[@|<<|---|\n\n|\bSections?\s+\d', plain)
        # The build rewrites slash-joined tokens of ten or more characters.
        assert all(len(m) < 10 for m in re.findall(r'[A-Za-z][\w\-]*(?:/[\w.\-]*\w)+', plain))
        assert text.isascii() and text.count('$') % 2 == 0 and text.count('{') == text.count('}')
    for name, label in [('macs_main', 'macs'), ('feature_controls', 'feature_controls')]:
        assert (tables() / f'{name}.md').read_text().splitlines()[0].endswith(f' {{#tab:{label}}}')


@pytest.mark.skipif(not (pt.ROOT / 'mjcs/results/stats').is_dir(), reason='the schema fixture reads the engine statistics under mjcs/results/stats')
def test_schema_fixture_still_runs():
    with contextlib.redirect_stdout(io.StringIO()) as output:
        pt.self_test()
    assert json.loads(output.getvalue())['passed']


if __name__ == '__main__':
    names = []
    for name in [name for name in list(globals()) if name.startswith('test_')]:
        try:
            globals()[name]()
            names.append(name)
        except pytest.skip.Exception:
            pass
    print(json.dumps(dict(passed=True, tests=names), indent=2))
