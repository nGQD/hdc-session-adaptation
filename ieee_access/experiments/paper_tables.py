#!/usr/bin/env python3
"""Render manuscript tables from the completed revised study, with source checks.

Production input must have complete overlay provenance and endpoint hashes that
match its streams. --self-test uses a temporary, visibly marked schema fixture.
No original gradient result can silently substitute for a revised result.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import stats
from analyze_revision import verify_analysis

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = ['h1', 'm1', 'm2']
SEEDS = [101, 113, 127, 131, 137, 149, 157, 163, 173, 181]
MAIN = ['frozen', 'finetune_full', 'finetune_readout', 'ewc', 'replay',
        'full_tag', 'readout_tag', 'last_tag', 'closed_linear', 'closed_zero',
        'hdc', 'hdc_zero', 'hdc_shared', 'hdc_bound']
GRADIENT = MAIN[1:8]
FALCON = ['wf_zeroshot', 'wf_oracle', 'wf_continual',
          'rnn_zeroshot', 'rnn_oracle', 'rnn_finetune']
REFERENCES = ['finetune_full', 'replay', 'full_tag', 'readout_tag']
# One separately stored correction or model copy per session.
STORED = ['full_tag', 'readout_tag', 'last_tag', 'closed_linear', 'closed_zero', 'hdc', 'hdc_zero']
GROUPS = [('', ['frozen']),
          ('Untagged methods (one set of parameters shared across sessions)',
           ['finetune_full', 'finetune_readout', 'ewc', 'replay', 'hdc_shared']),
          ('Session-tagged methods (a stored correction or model copy retrieved by the session tag)', [*STORED, 'hdc_bound']),
          ('Reference decoders with their own architectures', FALCON)]
CLOSED = ['closed_linear', 'closed_zero', 'hdc', 'hdc_zero', 'hdc_shared', 'hdc_bound']
MARGIN = 0.03
NOTED = ('m2', 'readout_tag')
STRUT = r'\rule{0pt}{8pt}'
LABEL = dict(frozen='Frozen', finetune_full='FT-full', finetune_readout='FT-readout',
             ewc='EWC', replay='Replay', full_tag='FT-full-tag', readout_tag='FT-readout-tag',
             last_tag='FT-last-tag', closed_linear='Closed form', closed_zero='Closed form (zero prior)',
             hdc='HDC', hdc_zero='HDC (zero prior)', hdc_shared='HDC-shared', hdc_bound='HDC-bound',
             wf_zeroshot='WF zero-shot', wf_oracle='WF per-session', wf_continual='WF sequential',
             rnn_zeroshot='RNN zero-shot', rnn_oracle='RNN per-session', rnn_finetune='RNN sequential')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value, digits=3):
    if abs(value) < 0.5 * 10 ** -digits:
        value = 0.0
    return f'{value:.{digits}f}'.replace('-', '−')


def signed(value, digits=3):
    """Fixed decimals that keep the minus sign of a negative value rounding to zero."""
    text = fmt(value, digits)
    return '−' + text if value < 0 and not text.startswith('−') else text


def tex(value, digits=3):
    return fmt(value, digits).replace('−', '$-$')


def padded(value, digits=3):
    """LaTeX number with the width of a minus sign reserved, for alignment inside a cell."""
    text = tex(value, digits)
    return text if text.startswith('$-$') else r'\phantom{$-$}' + text


def power(value):
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa = round(value / 10.0 ** exponent)
    assert 1 <= mantissa <= 9 and math.isclose(mantissa * 10.0 ** exponent, value, rel_tol=1e-9), value
    return '$' + (f'{mantissa}\\times' if mantissa > 1 else '') + f'10^{{{exponent}}}$'


def plain(value):
    text = f'{value:g}'
    assert 'e' not in text, value
    return text


def gmacs(value):
    if value == 0:
        return '0'
    return f'{value:.1f}' if round(value, 1) < 100 else f'{value:,.0f}'


def largest(values):
    """Positions of the largest value, exact ties included."""
    top = max(values)
    return [i for i, v in enumerate(values) if math.isclose(v, top, rel_tol=0, abs_tol=1e-12)]


def lower_bound(differences, alpha, family):
    """One-sided lower confidence bound of the mean, Bonferroni-adjusted over a family of comparisons."""
    x = np.asarray(differences, dtype=float)
    assert x.ndim == 1 and len(x) > 1 and np.isfinite(x).all()
    se = x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean() - stats.t.ppf(1 - alpha / family, len(x) - 1) * se)


def pvalue(value):
    assert math.isfinite(value) and 0 <= value <= 1
    if value == 0:
        return '$<10^{-300}$'
    if value < 0.001:
        mantissa, exponent = f'{value:.1e}'.split('e')
        return '$' + mantissa + r'\times10^{' + str(int(exponent)) + '}$'
    return f'{value:.2g}'


def concise(value):
    return re.sub(r'e([+-])0+(\d+)', r'e\1\2', f'{value:g}').replace('e+', 'e')


def table(caption, label, headers, rows, fixture=False, align=None):
    assert rows and all(len(r) == len(headers) for r in rows)
    align = align or [':-:'] * (len(headers) - 1)
    assert len(align) == len(headers) - 1
    prefix = 'TEST FIXTURE ONLY. ' if fixture else ''
    result = [f'Table: {prefix}{caption} {{#tab:{label}}}', '',
              '| ' + ' | '.join(headers) + ' |',
              '|:--|' + ''.join(a + '|' for a in align)]
    result += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    return '\n'.join(result) + '\n'


def span(count, align, text):
    return rf'\multicolumn{{{count}}}{{{align}}}{{{text}}}'


def bold(text):
    return rf'\textbf{{{text}}}'


def line(first, *groups):
    """One tabular row: a leading cell, then cell groups separated by one empty cell."""
    cells = [first]
    for k, group in enumerate(groups):
        cells += [''] * bool(k) + list(group)
    return ' & '.join(cells) + r' \\'


def rules(first, sizes):
    """Rules under header groups that start at column first and are separated by one empty column."""
    result = ''
    for size in sizes:
        result += rf'\cline{{{first}-{first + size - 1}}}'
        first += size + 1
    return result


def tabular(spec, lines):
    return '\n'.join([r'\fittable{\textwidth}{%', rf'\begin{{tabular}}{{{spec}}}', *lines, r'\end{tabular}}'])


def float_table(caption, label, parts, fixture=False):
    """Two-column float in the wrapper that the manuscript build gives its wide tables."""
    prefix = 'TEST FIXTURE ONLY. ' if fixture else ''
    text = '\n'.join([r'\begin{table*}[!t]', rf'\caption{{{prefix}{caption}}}\label{{tab:{label}}}', r'\centering',
                      r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', *parts, r'\end{table*}']) + '\n'
    assert text.isascii() and '\n\n' not in text
    return text


def validate_gradient_record(record, selected, method):
    """Reject substituted legacy streams even if their summaries are self-consistent."""
    expected = selected['gradient'][method]
    candidate = selected['confirmation']['methods'][method]['selected']
    assert candidate['config'] == expected, 'Inconsistent confirmed selection'
    assert record.get('config') == expected, f'{method}: stream configuration differs from selected configuration'
    assert record.get('candidate_id') == candidate['id'], f'{method}: stream candidate differs from selected candidate'


def load_study(study, fixture=False, endpoint_path=None):
    if not fixture:
        verify_analysis(study, endpoint_path)
    aggregates, pareto, paired, selections, local = {}, {}, {}, {}, {}
    source_paths = [] if fixture else [study/'provenance.json', study/'analysis_provenance.json']
    for task in TASKS:
        paths = [study / 'stats' / f'{task}_{suffix}.json'
                 for suffix in ['aggregate', 'pareto', 'paired']]
        aggregates[task], pareto[task], paired[task] = map(read, paths)
        select_path = study / 'selection' / f'{task}.json'
        selections[task] = read(select_path)
        if not fixture:
            assert selections[task]['confirmation']['complete'], f'{task}: unconfirmed selection'
        source_paths += [*paths, select_path]
        assert set(aggregates[task]) == set(MAIN), f'{task}: unexpected/missing main methods'
        for method in MAIN:
            runs = []
            for seed in SEEDS:
                path = study / 'stream' / task / 'full' / f'{method}_s{seed}.json'
                record = read(path)
                assert record['task'] == task and record['seed'] == seed and record['method'] == method
                if not fixture and method in GRADIENT:
                    validate_gradient_record(record, selections[task], method)
                runs.append(record)
                source_paths.append(path)
            if method in STORED:
                assert all(abs(r['summary']['plasticity'] - r['summary']['acc_held_out']) <= 1e-9 for r in runs), (task, method, 'plasticity differs from final held-out')
            for metric in ['acc', 'acc_held_out', 'acc_held_in', 'bwt', 'plasticity', 'adapt_macs', 'memory']:
                values = [r['summary'][metric] for r in runs]
                stat = aggregates[task][method][metric]
                assert stat['n_seeds'] == 10
                assert math.isclose(stat['mean'], float(np.mean(values)), rel_tol=1e-12, abs_tol=1e-12), (task, method, metric, 'stale aggregate')
                assert math.isclose(stat['sd'], float(np.std(values, ddof=1)), rel_tol=1e-12, abs_tol=1e-12), (task, method, metric, 'stale SD')
            for metric in ['acc', 'bwt', 'adapt_macs']:
                assert math.isclose(pareto[task]['point'][method][metric], aggregates[task][method][metric]['mean'], rel_tol=1e-12, abs_tol=1e-12)
        rows = paired[task]['rows']
        assert len(rows) == 26
        for row in rows:
            assert row['ref'] == 'hdc' and row['n'] == 10
            metric = row['metric']
            expected = aggregates[task]['hdc'][metric]['mean'] - aggregates[task][row['other']][metric]['mean']
            assert math.isclose(row['mean_diff'], expected, abs_tol=1e-12)
        local[task] = {}
        for method in FALCON:
            runs = []
            for seed in SEEDS:
                path = study / 'stream' / task / 'falcon' / f'{method}_s{seed}.json'
                record = read(path)
                assert record['method'] == method and record['seed'] == seed
                runs.append(record)
                source_paths.append(path)
            local[task][method] = {key: float(np.mean([r['summary'][key] for r in runs]))
                                   for key in ['acc', 'plasticity', 'acc_held_out', 'bwt']}
    return aggregates, pareto, paired, selections, local, source_paths


def generate(study, endpoint_path, control_path, baseline_path, output, fixture=False):
    if fixture:
        assert output.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
    aggregate, pareto, paired, selected, local, sources = load_study(study, fixture, endpoint_path)
    endpoint = read(endpoint_path)
    controls = read(control_path)
    baseline = read(baseline_path)
    sources += [endpoint_path, control_path, baseline_path]
    if not fixture:
        expected_paths = {f'{task}/full/{method}_s{seed}.json'
                          for task in TASKS for method in ['hdc', *REFERENCES] for seed in SEEDS}
        assert {x['path'] for x in endpoint['sources']} == expected_paths
        assert len(endpoint['sources']) == len(expected_paths)
        for source in endpoint['sources']:
            assert sha(study / 'stream' / source['path']) == source['sha256'], 'Endpoint input differs from revised stream'
        control_provenance = read(control_path.with_name('provenance.json'))
        assert control_provenance['all_checks_passed']
        assert control_provenance['checks']['outer_records'] == 60
        assert control_provenance['result_sha256']['aggregate.json'] == sha(control_path)
        sources.append(control_path.with_name('provenance.json'))
    parts, counts = {}, {}
    keys = ['acc', 'plasticity', 'acc_held_out', 'bwt']
    assert sorted(m for _, group in GROUPS[:3] for m in group) == sorted(MAIN) and GROUPS[3][1] == FALCON
    listed = [m for _, group in GROUPS for m in group]

    def mean(task, method, key):
        return aggregate[task][method][key]['mean'] if method in MAIN else local[task][method][key]

    best = {(task, key): largest([mean(task, method, key) for method in listed])
            for task in TASKS for key in keys[:3]}
    entry = baseline['tasks'][NOTED[0]][NOTED[1]]
    chosen, other = entry['selected'], entry['incumbent']
    assert other['config']['epochs'] == chosen['config']['epochs'] and other['config']['lr'] != chosen['config']['lr']
    assert abs(other['summary']['plasticity']['mean'] - other['summary']['acc_held_out']['mean']) <= 1e-9
    if not fixture:
        assert chosen['config'] == selected[NOTED[0]]['gradient'][NOTED[1]], 'Note describes a different configuration'
        for key in keys:
            assert math.isclose(chosen['summary'][key]['mean'], aggregate[NOTED[0]][NOTED[1]][key]['mean'], abs_tol=1e-12)

    def score(task, method, key):
        cell = tex(mean(task, method, key))
        if key != 'bwt' and listed.index(method) in best[task, key]:
            cell = bold(cell)
        return cell + r'\rlap{\textsuperscript{a}}' * (key != 'bwt' and (task, method) == NOTED)

    width = len(keys) * (len(TASKS) + 1)
    lines = [r'\hline',
             line('', *[[span(len(TASKS), 'c', bold(name))] for name in ['ACC', 'Plasticity', 'Final held-out $R^2$', 'BWT']]),
             rules(2, [len(TASKS)] * len(keys)),
             line(STRUT + bold('Method'), *[[span(1, 'c', bold(t.upper())) for t in TASKS] for _ in keys]),
             r'\hline']
    rows = 0
    for title, group in GROUPS:
        if title:
            lines.append(line(span(width, 'l', rf'\textit{{{title}}}')))
        for method in group:
            lines.append(line(LABEL[method], *[[score(task, method, key) for task in TASKS] for key in keys]))
            rows += 1
    note = (rf"{STRUT}\textsuperscript{{a}}\,Selected learning rate {power(chosen['config']['lr'])}; at {power(other['config']['lr'])} "
            rf"the {NOTED[0].upper()} entries are {tex(other['summary']['acc']['mean'])} (ACC) and "
            rf"{tex(other['summary']['plasticity']['mean'])} (plasticity and final held-out).")
    lines += [r'\hline', line(span(width, 'l', note))]
    parts['compact'] = float_table(f"Final stream results. Stochastic methods are averaged over {len(SEEDS)} seeds; WF uses one deterministic run per task. ACC averages the final scores of all sessions; plasticity is the held-out $R^2$ immediately after each session's own adaptation; final held-out $R^2$ is scored after the last adaptation; BWT measures retention. Bold marks the largest unrounded mean of each ACC, plasticity, and final held-out column, including exact ties. BWT is zero by construction for methods that keep a separate correction or copy for each session; HDC-bound superposes the code blocks of its corrections in one array, so later sessions change its earlier scores.",
                                   'main', [tabular('l' + 'c'.join(['r' * len(TASKS)] * len(keys)), lines)], fixture)
    counts['compact'] = rows
    rows = []
    for method in MAIN:
        rows.append([LABEL[method], *[gmacs(aggregate[t][method]['adapt_macs']['mean'] / 1e9) for t in TASKS],
                     *[fmt(aggregate[t][method]['plasticity']['mean']) for t in TASKS],
                     *[fmt(pareto[t]['prob_non_dominated'][method], 2) for t in TASKS]])
    parts['macs'] = table('Analytic adaptation cost per held-out session, plasticity immediately after adaptation, and Pareto frequency over 10,000 paired two-way bootstrap draws. Closed-form costs count dense Gram products with the smaller primal or dual factorization; shared-head accumulation remains primal. P(nd) considers ACC, BWT, and MACs jointly.',
                          'macs', ['Method', *[f'{t.upper()} {label}' for label in ['GMACs', 'plast.', 'P(nd)'] for t in TASKS]], rows, fixture)
    counts['macs'] = len(rows)
    compact_rows = []
    for method in MAIN:
        cells = [gmacs(aggregate[t][method]['adapt_macs']['mean'] / 1e9) for t in TASKS]
        # Integers carry an invisible decimal so that units line up in the right-aligned column.
        compact_rows.append([LABEL[method], *[c if '.' in c else c + r'\phantom{.0}' for c in cells]])
    parts['macs_main'] = table('Analytic adaptation cost in GMACs per held-out session at the inner-selected configurations. Closed-form counts include dense Gram products and the smaller primal or dual factorization; shared-head accumulation remains primal. Values below 100 have one decimal; cost ratios use unrounded counts. Pareto frequencies are reported in the supplementary material.',
                               'macs', ['Method', *[f'{t.upper()} GMACs' for t in TASKS]], compact_rows, fixture, ['--:'] * len(TASKS))
    counts['macs_main'] = len(compact_rows)
    lookup = {t: {(r['other'], r['metric']): r for r in paired[t]['rows']} for t in TASKS}
    rows = []
    for method in MAIN:
        if method == 'hdc':
            continue
        cells = []
        for task in TASKS:
            row = lookup[task][method, 'acc']
            cells.append(f"{fmt(row['mean_diff'])} / {fmt(row['cliff_delta'], 2)} / {pvalue(row['p_holm'])}")
        bw = ' / '.join(pvalue(lookup[t][method, 'bwt']['p_holm']) for t in TASKS)
        rows.append([LABEL[method], *cells, bw])
    parts['tests'] = table('Paired Wilcoxon tests over 10 seed-level session means. Task cells give the ACC difference (HDC minus reference), descriptive Cliff $\\delta_{\\mathrm{C}}$, and Holm-adjusted $p$. Adjustment covers 13 comparisons within each task and metric. All-zero BWT differences receive $p=1$.',
                           'tests', ['Reference', *[f'{t.upper()} (diff / $\\delta_{{\\mathrm{{C}}}}$ / $p$)' for t in TASKS], 'BWT $p$ (H1 / M1 / M2)'], rows, fixture)
    counts['tests'] = len(rows)
    endpoint_rows = {(r['task'], r['reference'], r['endpoint']): r for r in endpoint['comparisons'] if r['margin'] == MARGIN}
    family, alpha = len(TASKS) * len(REFERENCES), endpoint['protocol']['alpha']
    level = f'{100 * (1 - alpha):g}'
    assert len(endpoint_rows) == 2 * family
    lines = [r'\hline',
             line('', ['', span(2, 'c', bold('Stream ACC'))], [span(3, 'c', bold('Final held-out $R^2$'))],
                  [span(2, 'c', bold(f'Within {MARGIN:g}'))]),
             rules(3, [2, 3, 2]),
             line(STRUT + bold('Task'), [bold('Reference'), span(1, 'c', bold('Difference')), span(1, 'c', bold('Lower bound'))],
                  [span(1, 'c', bold('Difference')), span(1, 'c', bold('Lower bound')),
                   span(1, 'c', bold(rf'Two-way {level}\% interval'))], [bold('ACC'), bold('Held-out')]),
             r'\hline']
    rows = 0
    for title, group in [('Session-tagged references', [m for m in REFERENCES if m in STORED]),
                         ('Untagged references', [m for m in REFERENCES if m not in STORED])]:
        lines.append(line(span(11, 'l', rf'\textit{{{title}}}')))
        for task in TASKS:
            for method in group:
                cells, decisions = [], []
                for name, metric in [('stream_acc', 'acc'), ('held_out_r2', 'acc_held_out')]:
                    row = endpoint_rows[task, method, name]
                    if not fixture:
                        expected = aggregate[task]['hdc'][metric]['mean'] - aggregate[task][method][metric]['mean']
                        assert math.isclose(row['mean_difference'], expected, abs_tol=1e-12)
                    x = row['seed_differences']
                    assert len(x) == len(SEEDS) and math.isclose(float(np.mean(x)), row['mean_difference'], abs_tol=1e-12)
                    assert math.isclose(float(np.std(x, ddof=1)) / math.sqrt(len(x)), row['standard_error'], rel_tol=1e-9, abs_tol=1e-15)
                    assert row['noninferior_bonferroni_12'] == (row['p_bonferroni_12'] < alpha)
                    bound = lower_bound(x, alpha, family)
                    assert (bound > -MARGIN) == row['noninferior_bonferroni_12'], (task, method, name, 'bound disagrees with stored decision')
                    cells.append([tex(row['mean_difference']), tex(bound)])
                    decisions.append('yes' if bound > -MARGIN else 'no')
                lo, hi = endpoint_rows[task, method, 'held_out_r2']['ci95_crossed_bootstrap']
                mark = r'\rlap{\textsuperscript{a}}' * ((task, method) == NOTED)
                lines.append(line(task.upper(), [LABEL[method] + mark, *cells[0]],
                                  [*cells[1], f'({tex(lo)}, {padded(hi)})'], decisions))
                rows += 1
    # The same comparison at the other learning rate of the noted near tie, from its own outer records.
    folder = baseline_path.parent / 'outer' / NOTED[0] / NOTED[1]
    runs = {}
    for path in sorted(folder.glob('*_s*.json')):
        record = read(path)
        if record['config'] == other['config']:
            runs[record['seed']] = record['summary']
            sources.append(path)
    assert sorted(runs) == SEEDS, 'Outer records of the other learning rate are incomplete'
    noted = {}
    for key in ['acc', 'acc_held_out']:
        assert math.isclose(float(np.mean([runs[s][key] for s in SEEDS])), other['summary'][key]['mean'], abs_tol=1e-12)
        x = [read(study / 'stream' / NOTED[0] / 'full' / f'hdc_s{s}.json')['summary'][key] - runs[s][key] for s in SEEDS]
        noted[key] = (tex(float(np.mean(x))), tex(lower_bound(x, alpha, family)))
    note = (rf"{STRUT}\textsuperscript{{a}}\,At the learning rate {power(other['config']['lr'])} of {LABEL[NOTED[1]]}, the differences are "
            rf"{noted['acc'][0]} (ACC) and {noted['acc_held_out'][0]} (held-out), with lower bounds {noted['acc'][1]} and {noted['acc_held_out'][1]}.")
    lines += [r'\hline', line(span(11, 'l', note))]
    parts['tost'] = float_table(f"Non-inferiority of HDC, separately for stream ACC and final held-out $R^2$. Differences are HDC minus reference over {len(SEEDS)} seeds, conditional on the recorded sessions. The lower bound is the one-sided {level}\\% confidence bound with Bonferroni adjustment over the {family} task-by-reference comparisons of each endpoint; a comparison is within a tolerance when its bound lies above the negative tolerance. The two-way interval is a paired {level}\\% bootstrap interval that resamples sessions and seeds.",
                                'tost', [tabular('llrrcrrrccc', lines)], fixture)
    counts['tost'] = rows
    rows = []
    for task in TASKS:
        for kind, label in [('linear_gf', 'Linear $[g,1,f]$'), ('relu_matched', 'Random ReLU')]:
            cell = controls[task][kind]
            assert cell['n_seeds'] == 10 and not cell['selected']['selected_at_boundary']
            lo, hi = cell['hdc_minus_control_acc']['paired_two_way_bootstrap_ci95']
            rows.append([task.upper(), label, concise(cell['selected']['selected_lambda']),
                         fmt(cell['metrics']['acc']['mean']), fmt(cell['metrics']['acc_held_out']['mean']),
                         fmt(cell['hdc_minus_control_acc']['mean']), f'({signed(lo)}, {signed(hi)})'])
    parts['feature_controls'] = table('Session-tagged, prior-centered feature controls with the same frozen backbone. Ridge penalties were selected on the 3 development seeds; reported means use the 10 outer seeds. Random ReLU uses $2D$ expansion columns, matching the HDC head width and input features. The interval resamples paired seeds and sessions for the ACC difference; an end printed as −0.000 is negative before rounding.',
                                      'feature_controls', ['Task', 'Control', '$\\lambda$', 'ACC', 'Held-out $R^2$', 'HDC minus control', '95% paired two-way interval'], rows, fixture,
                                      [':-:', *['--:'] * 5])
    counts['feature_controls'] = len(rows)
    assert all(selected[t]['hdc']['source'] == 'state' for t in TASKS)
    lines = [line(span(3 * len(TASKS), 'c', '(a) Gradient methods')) + '[2pt]', r'\hline',
             line('', *[[span(2, 'c', bold(t.upper()))] for t in TASKS]), rules(2, [2] * len(TASKS)),
             line(STRUT + bold('Method'), *[[span(1, 'c', bold('Learning rate')), span(1, 'c', bold('Epochs'))] for _ in TASKS]),
             r'\hline']
    rows = 0
    for method in GRADIENT:
        picks = [selected[t]['gradient'][method] for t in TASKS]
        lines.append(line(LABEL[method], *[[power(g['lr']), str(g['epochs'])] for g in picks]))
        rows += 1
        if method == 'ewc':
            lines.append(line(r'\hspace{1em}EWC weight $\lambda_{\mathrm{EWC}}$', *[[span(2, 'c', power(g['ewc']))] for g in picks]))
            rows += 1
    gradient = tabular('l' + 'c'.join(['rr'] * len(TASKS)), [*lines, r'\hline'])
    lines = [line(span(4 * len(TASKS), 'c', '(b) Closed-form methods')) + '[2pt]', r'\hline',
             line('', *[[span(3, 'c', bold(t.upper()))] for t in TASKS]), rules(2, [3] * len(TASKS)),
             line(STRUT + bold('Method'), *[[span(1, 'c', s) for s in ['$D$', r'$\sigma$', r'$\lambda$']] for _ in TASKS]),
             r'\hline']
    for method in CLOSED:
        picks = []
        for task in TASKS:
            s = selected[task]
            if method in ['closed_linear', 'closed_zero']:
                picks.append(['n/a', 'n/a', plain(s['linear' if method == 'closed_linear' else method]['lam'])])
            else:
                h = {**s['hdc'], **s.get(method, {})}
                picks.append([plain(h['dimension']), plain(h['scale']), plain(h['lam'])])
        lines.append(line(LABEL[method], *picks))
        rows += 1
    closed = tabular('l' + 'c'.join(['rrr'] * len(TASKS)), [*lines, r'\hline'])
    parts['selection_paper'] = float_table('Hyperparameters of the primary selection. (a) Gradient methods: learning rate and number of epochs, with the EWC weight. (b) Closed-form methods: code dimension $D$, code scale $\\sigma$, and ridge penalty $\\lambda$ per 1,000 labeled bins; the four HDC methods use the feature $f_t$ as encoder input, and n/a marks the two methods without a code. Frozen has no adaptation hyperparameters.',
                                           'selection', [gradient, r'\par\vspace{6pt}', closed], fixture)
    counts['selection_paper'] = rows
    assert counts == dict(compact=20, macs=14, macs_main=14, tests=13, tost=12, feature_controls=6, selection_paper=14)
    output.mkdir(parents=True, exist_ok=True)
    for name, content in parts.items():
        (output / f'{name}.md').write_text(content)
    manifest = dict(test_fixture_only=fixture, row_counts=counts, study_root=str(study.resolve()),
                    inputs={str(p.resolve()): sha(p) for p in sources},
                    outputs={name + '.md': sha(output / (name + '.md')) for name in parts},
                    source_sha256=sha(Path(__file__)))
    (output / 'table_provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def self_test():
    selected = dict(gradient={'finetune_full': {'lr': 1e-4, 'epochs': 20}},
                    confirmation={'methods': {'finetune_full': {'selected':
                        {'id': 'selected', 'config': {'lr': 1e-4, 'epochs': 20}}}}})
    valid = dict(config={'lr': 1e-4, 'epochs': 20}, candidate_id='selected')
    validate_gradient_record(valid, selected, 'finetune_full')
    for invalid in [{**valid, 'candidate_id': 'incumbent'},
                    {**valid, 'config': {'lr': 1e-3, 'epochs': 20}},
                    {'config': valid['config']}]:
        try:
            validate_gradient_record(invalid, selected, 'finetune_full')
        except AssertionError:
            pass
        else:
            raise AssertionError('Substituted gradient stream was accepted')
    original = ROOT / 'mjcs/results'
    control = HERE / 'results/feature_controls/aggregate.json'
    baseline = HERE / 'results/baseline_robustness/summary.json'
    with tempfile.TemporaryDirectory(prefix='paper_tables_schema_test_') as temp:
        folder = Path(temp)
        endpoint = dict(analysis='TEST FIXTURE ONLY', protocol=dict(alpha=0.05), sources=[], comparisons=[])
        spread = np.linspace(-1, 1, len(SEEDS))
        for task in TASKS:
            for method in REFERENCES:
                for name in ['stream_acc', 'held_out_r2']:
                    x = -0.0123 + (0.03 if name == 'held_out_r2' else 0.001) * spread
                    endpoint['comparisons'].append(dict(task=task, reference=method, endpoint=name,
                                                        margin=MARGIN, mean_difference=float(x.mean()),
                                                        seed_differences=x.tolist(),
                                                        standard_error=float(x.std(ddof=1) / math.sqrt(len(x))),
                                                        ci95_crossed_bootstrap=[-0.02, 0.01],
                                                        p_bonferroni_12=0.12 if name == 'held_out_r2' else 0.01,
                                                        noninferior_bonferroni_12=name == 'stream_acc'))
        endpoint_path = folder / 'synthetic_endpoint_TEST_ONLY.json'
        endpoint_path.write_text(json.dumps(endpoint))
        manifest = generate(original, endpoint_path, control, baseline, folder / 'tables', fixture=True)
        assert manifest['test_fixture_only']
        assert '& yes & no ' in (folder / 'tables/tost.md').read_text()
        assert all('TEST FIXTURE ONLY' in p.read_text() for p in (folder / 'tables').glob('*.md'))
        try:
            generate(original, endpoint_path, control, baseline, folder / 'must_reject_original', fixture=False)
        except (AssertionError, FileNotFoundError, KeyError):
            pass
        else:
            raise AssertionError('Original results accepted for production')
        print(json.dumps(dict(passed=True, schema_fixture_only=True, row_counts=manifest['row_counts'],
                              rejects_original_production_input=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=HERE / 'results/revised_study')
    parser.add_argument('--endpoint', type=Path, default=HERE / 'results/endpoint_analysis/endpoint_analysis.json')
    parser.add_argument('--controls', type=Path, default=HERE / 'results/feature_controls/aggregate.json')
    parser.add_argument('--baseline', type=Path, default=HERE / 'results/baseline_robustness/summary.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'ieee_access/src/tables')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        result = generate(args.study_root, args.endpoint, args.controls, args.baseline, args.output_dir)
        print(json.dumps(dict(output=str(args.output_dir), rows=result['row_counts'])))
