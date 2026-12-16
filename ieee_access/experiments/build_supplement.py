#!/usr/bin/env python3
"""Build a portable, record-derived supplement after the study is complete.

The self-test uses temporary schema fixtures marked TEST ONLY. Production checks
the streams, confirmed selections, endpoint hashes, solver validation, timing
repetitions, controls, and selected hidden-test provenance before writing.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import paper_tables as pt
import measure_resources as mr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
METHODS = ['hdc', 'closed_linear', 'readout_tag', 'finetune_full', 'hdc_primal']
SOLVERS = ['hdc', 'closed_linear', 'hdc_zero', 'closed_zero', 'hdc_bound']
TITLE = dict(stream_acc='Stream ACC', held_out_r2='Final held-out R-squared')
PROPERTY = dict(cpu_model='CPU model', cpu_affinity='CPU affinity', gpu='GPU', torch='PyTorch', cuda_runtime='CUDA runtime', numpy='NumPy',
                python='Python', threads='Threads')
# Logical processors that lie on performance cores, by CPU model.
PERFORMANCE = {'Intel(R) Core(TM) i9-14900HX': range(16)}
# Tolerance of the non-inferiority tests that was fixed first. The other tolerances of the endpoint record are post hoc.
FIXED = 0.03


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tex(str):
    """LaTeX source that esc leaves as written."""


CONTROLS = dict(linear_gf=Tex('Linear $[g,1,f]$'), relu_matched='Random ReLU')


def esc(value):
    if isinstance(value, Tex):
        return value
    value = str(value)
    return ''.join({'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
                    '{': r'\{', '}': r'\}', '\\': r'\textbackslash{}',
                    '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}.get(c, c) for c in value)


def num(value, digits=4):
    if value is None:
        return 'n/a'
    assert math.isfinite(float(value))
    if abs(value) < 0.5 * 10 ** -digits:
        value = 0.0
    return f'{value:.{digits}f}'


def power(value, digits=3):
    """LaTeX form of a number as a mantissa times a power of ten. A mantissa of 1 is dropped."""
    mantissa, exponent = f'{value:.{digits - 1}e}'.split('e')
    mantissa, exponent = mantissa.rstrip('0').rstrip('.') if '.' in mantissa else mantissa, int(exponent)
    ten = {0: '', 1: '10'}.get(exponent, f'10^{{{exponent}}}')
    return Tex('$' + (mantissa if not ten else ten if mantissa == '1' else rf'{mantissa}\times{ten}') + '$')


def prob(value):
    if value == 0:
        return '0'
    return power(value) if 'e' in f'{value:.3g}' else f'{value:.3g}'


def interval(values, digits=4):
    return '(' + ', '.join(num(x, digits) for x in values) + ')'


def listed(values):
    values = [str(v) for v in values]
    return ' and '.join(values) if len(values) < 3 else ', '.join(values[:-1]) + ', and ' + values[-1]


def pinned(environment):
    """Processor affinity of the measurement environment as prose."""
    cores = environment['cpu_affinity']
    kind = 'performance cores' if set(cores) <= set(PERFORMANCE.get(environment['cpu_model'], [])) else 'cores'
    return f'{kind} {listed(cores)}'


def minus(text):
    """LaTeX source with a true minus before every number outside formulas."""
    return re.sub(r'((?<!\\)\$(?:[^$\\]|\\.)*\$)|(?<![\w.$])-(?=\d)', lambda m: m.group(1) or '$-$', text)


def typeset(value):
    """Escaped text, with R-squared set as a formula and a true minus before numbers."""
    return minus(esc(value).replace('R-squared', '$R^2$'))


def tex_table(caption, headers, rows, alignment=None, width=None, block=None, spans=None):
    """Longtable. A row given as one string is a group line across all columns.

    With width, the table takes that share of the text width, its columns spread evenly, and a group line leaves the column widths as they
    are. With block, a page ends only after a multiple of block rows. With spans, pairs of a title and a number of columns, a first header
    line sets each title above its columns, and an empty title leaves its columns open.
    """
    assert rows and all(isinstance(row, str) or len(row) == len(headers) for row in rows)
    assert not block or (len(rows) % block == 0 and not any(isinstance(row, str) for row in rows))
    alignment = alignment or ('l' + 'r' * (len(headers) - 1))
    line = ' & '.join(typeset(x) for x in headers) + r' \\'
    if spans:
        stops = [sum(n for _, n in spans[:i + 1]) for i in range(len(spans))]
        assert stops[-1] == len(headers) and all(n > 0 for _, n in spans)
        top = ' & '.join(rf'\multicolumn{{{n}}}{{c}}{{{typeset(title)}}}' if title else ' & '.join([''] * n) for title, n in spans)
        rules = ''.join(rf'\cmidrule(lr){{{stop - n + 1}-{stop}}}' for (title, n), stop in zip(spans, stops) if title)
        line = top + r' \\' + rules + '\n' + line
    group = r'\multicolumn{' + str(len(headers)) + (r'}{l}{\makebox[0pt][l]{\textit{%s}}} \\' if width else r'}{l}{\textit{%s}} \\')
    size = r'\begingroup\small\setlength{\tabcolsep}{4pt}'
    if width:
        size += r'\setlength{\LTleft}{%g\textwidth}\setlength{\LTright}{\LTleft}' % ((1 - width) / 2)
        alignment = r'@{\hspace{\tabcolsep}\extracolsep{\fill}}' + alignment
    ends = [r' \\*' if block and (i + 1) % block else r' \\' for i in range(len(rows))]
    return '\n'.join([size, r'\begin{longtable}{' + alignment + '}',
                      r'\caption{' + typeset(caption) + r'}\\', r'\toprule', line,
                      r'\midrule\endfirsthead', r'\toprule', line,
                      r'\midrule\endhead', r'\bottomrule\endfoot',
                      *[group % typeset(row) if isinstance(row, str) else ' & '.join(typeset(x) for x in row) + end
                        for row, end in zip(rows, ends)],
                      r'\end{longtable}\endgroup', ''])


def load_all(study, endpoint_path, fixture=False):
    aggregate, pareto, paired, selection, local, sources = pt.load_study(study, fixture, endpoint_path)
    endpoint = read(endpoint_path)
    controls_path = RESULTS / 'feature_controls/aggregate.json'
    controls = read(controls_path)
    control_provenance = read(controls_path.with_name('provenance.json'))
    solver_path = RESULTS / 'efficient_closed_form/summary.json'
    solver = read(solver_path)
    hidden_path = RESULTS / 'hidden_m1_selected/selected_hidden_test_verification.json'
    hidden = read(hidden_path)
    sources += [endpoint_path, controls_path, controls_path.with_name('provenance.json'), solver_path, hidden_path]
    if not fixture:
        expected = {f'{t}/full/{m}_s{s}.json' for t in pt.TASKS for m in ['hdc', *pt.REFERENCES] for s in pt.SEEDS}
        assert len(endpoint['sources']) == len(expected)
        assert {x['path'] for x in endpoint['sources']} == expected
        for record in endpoint['sources']:
            assert sha(study / 'stream' / record['path']) == record['sha256']
        assert len(endpoint['comparisons']) == 96
        for row in endpoint['comparisons']:
            metric = 'acc' if row['endpoint'] == 'stream_acc' else 'acc_held_out'
            expected = aggregate[row['task']]['hdc'][metric]['mean'] - aggregate[row['task']][row['reference']][metric]['mean']
            assert math.isclose(row['mean_difference'], expected, abs_tol=1e-12)
            assert math.isclose(row['p_bonferroni_12'], min(1., 12 * row['p_noninferiority']), abs_tol=1e-14)
            assert row['noninferior_bonferroni_12'] == (row['p_bonferroni_12'] < .05)
        assert solver['complete'] and solver['runs'] == 150
        assert control_provenance['all_checks_passed'] and control_provenance['checks']['outer_records'] == 60
        assert control_provenance['result_sha256']['aggregate.json'] == sha(controls_path)
        assert hidden['all_private'] and hidden['new_submissions_created'] == 0
        assert hidden['m1_backbone_tensor_identity_verified']
        assert hidden['local_m1_submission_artifacts_identical_to_submitted_container']
        assert [r['task'] for r in hidden['rows']] == pt.TASKS and all(r['submission']['status'] == 'finished' for r in hidden['rows'])
        container = hidden['rows'][pt.TASKS.index('m1')]['verified_container_config']
        assert container['params'] == selection['m1']['hdc'] and container['seed'] == pt.SEEDS[0]
    baseline, baseline_selection, mixed = {}, {}, {}
    baseline_summary_path = RESULTS / 'baseline_robustness/summary.json'
    baseline_report = read(baseline_summary_path) if not fixture else None
    if not fixture:
        sources.append(baseline_summary_path)
    for task in pt.TASKS:
        mixed_path = study / 'stats' / f'{task}_mixed.json'
        mixed[task] = read(mixed_path)
        sources.append(mixed_path)
        assert mixed[task]['reference'] == 'hdc'
        for method, row in mixed[task]['coefficients'].items():
            if method != 'intercept':
                expected = aggregate[task][method]['acc']['mean'] - aggregate[task]['hdc']['acc']['mean']
                assert math.isclose(row['estimate'], expected, abs_tol=2e-6), 'Mixed model differs from stream scores'
        if fixture:
            baseline_selection[task] = {'complete': True, 'methods': {}}
            baseline[task] = {}
            for method in pt.GRADIENT:
                cfg = selection[task]['gradient'][method]
                cand = dict(id='fixture', config=cfg, valid=True, incumbent=True,
                            inner_mean_acc=0.5, inner_seed_acc=[0.49, 0.5, 0.51])
                baseline_selection[task]['methods'][method] = dict(selected=cand, incumbent=cand, candidates=[cand], changed=False)
                v = dict(config=cfg, inner_mean_acc=0.5, summary={k: aggregate[task][method][k]
                                                              for k in ['acc', 'acc_held_out', 'bwt', 'adapt_macs']})
                baseline[task][method] = dict(selected=v, incumbent=v, changed=False)
            continue
        path = RESULTS / 'baseline_robustness/selection' / f'{task}.json'
        baseline_selection[task] = read(path)
        sources.append(path)
        assert baseline_selection[task]['complete']
        assert set(baseline_selection[task]['methods']) == set(pt.GRADIENT)
        baseline[task] = baseline_report['tasks'][task]
        for method in pt.GRADIENT:
            detail = baseline_selection[task]['methods'][method]
            assert detail['selected']['config'] == selection[task]['gradient'][method]
            for candidate in detail['candidates']:
                for rel in candidate['inner_record_paths']:
                    path = RESULTS / 'baseline_robustness' / rel
                    assert path.exists()
                    sources.append(path)
            for role in ['incumbent', 'selected']:
                candidate = detail[role]
                rows = []
                for seed in pt.SEEDS:
                    path = RESULTS / 'baseline_robustness/outer' / task / method / f"{candidate['id']}_s{seed}.json"
                    row = read(path)
                    assert row['config'] == candidate['config'] and row['seed'] == seed
                    rows.append(row)
                    sources.append(path)
                for metric in ['acc', 'acc_held_out', 'bwt', 'adapt_macs']:
                    assert math.isclose(baseline[task][method][role]['summary'][metric]['mean'],
                                        float(np.mean([r['summary'][metric] for r in rows])), rel_tol=1e-12, abs_tol=1e-12)
    return dict(aggregate=aggregate, pareto=pareto, paired=paired, mixed=mixed, endpoint=endpoint,
                controls=controls, control_provenance=control_provenance,
                baseline=baseline, baseline_selection=baseline_selection, solver=solver,
                hidden=hidden, sources=sources)


def render(data, fixture=False):
    flag = 'TEST FIXTURE ONLY: NUMBERS ARE NOT SUBMISSION RESULTS. ' if fixture else ''
    margins = data['endpoint']['protocol']['margins']
    others = [num(m, 2) for m in margins if m != FIXED]
    assert len(others) == len(margins) - 1 > 1
    post_hoc = listed(others)
    lines = [r'\documentclass[10pt]{article}', r'\usepackage[T1]{fontenc}',
             r'\usepackage[utf8]{inputenc}', r'\usepackage{lmodern,amsmath,amssymb,booktabs,longtable,graphicx,pdflscape,needspace}',
             r'\usepackage[margin=18mm]{geometry}', r'\usepackage[hidelinks]{hyperref}',
             r'\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}',
             r'\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}',
             r'\begin{document}', r'\begin{center}\Large\textbf{Supplementary Material}\\[5pt]',
             r'\large Gradient-Free Hyperdimensional Session Adaptation of a Causal Recurrent Intracortical Decoder\end{center}',
             esc(flag + 'This supplement reports the confirmation experiments and detailed analyses that accompany the article. All tables and figures are generated from saved experimental records. The source bundle includes the input records and their checksums.'),
             r'\tableofcontents\clearpage', r'\section{Data and inference}',
             'Hyperdimensional computing (HDC) names the proposed decoder with the Fourier holographic reduced representation (FHRR) code. Full-network and readout fine-tuning use the labels FT-full and FT-readout. EWC denotes elastic weight consolidation. Backward transfer (BWT) measures retention. Rectified linear unit (ReLU) names the control activation. Multiply-accumulate operations (MACs) quantify analytic adaptation cost. One GMAC is one billion MACs. CI, SD, and SE denote confidence interval, standard deviation, and standard error, respectively.',
             'Outer evaluations use 10 training seeds (101, 113, 127, 131, 137, 149, 157, 163, 173, 181). Inner selection uses the development seeds 11, 23, and 37. H1, M1, and M2 contain 7, 3, and 4 held-out sessions. Stream ACC includes both retained held-in sessions and adapted held-out sessions. The held-out endpoint isolates final new-session performance.',
             'Seed-level paired tests condition on the recorded sessions. Two-way bootstrap intervals independently resample paired seeds and sessions, retaining the held-in and held-out strata for ACC. Seeds are repeated training runs. They are not additional participants. '
             f'The tolerance of {num(FIXED, 2)} was fixed first, for stream ACC. The held-out endpoint and the tolerances of {post_hoc} are post hoc analyses of the saved predictions, with no outer-score model selection.',
             r'\section{Endpoint and tolerance sensitivity}',
             'A non-inferiority (NI) decision rejects the null hypothesis that the mean difference, HDC minus reference, is at most the negative of the analysis tolerance. Each family contains 12 task-by-reference comparisons within one endpoint and tolerance.']
    rows = [[TITLE[r['endpoint']], num(r['margin'], 2), r['unadjusted'], r['holm_12'], r['bonferroni_12']]
            for r in data['endpoint']['counts']]
    lines.append(tex_table('Numbers of non-inferiority decisions among 12 task-by-reference contrasts.',
                           ['Endpoint', 'Tolerance', 'Unadjusted', 'Holm', 'Bonferroni'], rows))
    for endpoint, title in TITLE.items():
        lines.append(r'\Needspace{10\baselineskip}\subsection{' + title.replace('R-squared', r'\texorpdfstring{$R^2$}{R-squared}') + '}')
        for margin in [0.01, 0.02, 0.03, 0.05]:
            rows = []
            selected = [r for r in data['endpoint']['comparisons'] if r['endpoint'] == endpoint and r['margin'] == margin]
            assert len(selected) == 12
            for r in selected:
                rows.append([r['task'].upper(), pt.LABEL[r['reference']], num(r['mean_difference']),
                             interval(r['ci90_seed']), interval(r['ci95_crossed_bootstrap']),
                             prob(r['p_bonferroni_12']), 'yes' if r['noninferior_bonferroni_12'] else 'no'])
            caption = esc(f'Tolerance {margin:.2f}. Differences are HDC minus reference. The seed interval is two-sided 90%. The paired two-way interval is 95%. ')
            lines.append(tex_table(Tex(caption + 'The $p$ values are Bonferroni-adjusted within endpoint and tolerance.'),
                                   ['Task', 'Reference', 'Difference', '90% seed CI', '95% two-way CI', Tex('Adjusted $p$'), 'NI'], rows))
    if not fixture:
        lines += data['sections']['bounds']
    lines += [r'\clearpage\section{Feature-source and head-width controls}',
              r'The linear control uses $[g_t,1,f_t]$, with a pretrained prior on $[g_t,1]$ and a zero prior on $f_t$. The random rectified-linear control uses $[g_t,1,\sqrt{2}\max(0,f_tW)]$, where $W_{ij}\sim\mathcal{N}(0,1/n_f)$ is fixed by seed and has $2D$ columns. It matches the HDC input features and fitted head width. The random projection contains twice as many columns as the HDC frequency matrix. Total projection storage is therefore reported separately. This comparison isolates feature-map choice at a common fitted head width.',
              r'Both controls store separate session-tagged corrections and solve the same prior-centered ridge objective. Each penalty is selected from the fixed grid using only the 3 development seeds. The smaller primal or dual factorization gives the same ridge solution. Analytic MACs count the implemented dense Gram product, $Ndq$ for $q=\min(N,d)$. Cached-feature analysis times are not deployment measurements.']
    rows = []
    for task in pt.TASKS:
        for kind, label in CONTROLS.items():
            r = data['controls'][task][kind]
            m, d = r['metrics'], r['hdc_minus_control_acc']
            rows.append([task.upper(), label, pt.concise(r['selected']['selected_lambda']),
                         num(m['acc']['mean']) + ' (' + num(m['acc']['sd']) + ')',
                         num(m['acc_held_out']['mean']) + ' (' + num(m['acc_held_out']['sd']) + ')',
                         interval(d['paired_two_way_bootstrap_ci95'], 5)])
    lines.append(tex_table(Tex(r'Control accuracy: mean (seed standard deviation), 10 outer seeds. The column $\lambda$ gives the selected ridge penalty. '
                               'The final interval is for HDC minus control on ACC.'),
                           ['Task', 'Control', Tex(r'$\lambda$'), 'ACC (SD)', 'Held-out (SD)', '95% two-way difference CI'], rows))
    rows = []
    for task in pt.TASKS:
        for kind, label in CONTROLS.items():
            r = data['controls'][task][kind]
            m = r['metrics']
            rows.append([task.upper(), label, num(m['adapt_macs']['mean'] / 1e9, 3),
                         f"{int(m['memory']['mean']):,}", num(m['bwt']['mean']),
                         prob(r['hdc_minus_control_acc']['wilcoxon_holm_p'])])
    lines.append(tex_table('Control resource accounting and seed-conditional paired tests. Retained scalar counts include the backbone, map, prior copy, and session corrections. The Wilcoxon family contains six task-by-control contrasts.',
                           ['Task', 'Control', 'GMACs', 'Retained scalars', 'BWT', Tex('ACC Holm $p$')], rows))
    grid = data['controls']['h1']['linear_gf']['selected']['lambda_grid']
    rows = [[pt.concise(lam), *[num(data['controls'][task][kind]['selected']['mean_inner_acc'][i], 5)
                              for task in pt.TASKS for kind in ['linear_gf', 'relu_matched']]] for i, lam in enumerate(grid)]
    lines.append(tex_table(Tex(r'Mean inner ACC for every control penalty $\lambda$. The maximum within each column selects the outer configuration.'),
                           [Tex(r'$\lambda$'), 'H1 linear', 'H1 ReLU', 'M1 linear', 'M1 ReLU', 'M2 linear', 'M2 ReLU'], rows))
    lines += [r'\clearpage\section{Finite boundary checks for gradient methods}',
              'The confirmation evaluates a fixed candidate list using the development seeds. The largest inner mean ACC selects a configuration, with the incumbent preferred on an exact tie. The list was fixed after the outer evaluation of the base-grid selections and before any confirmation score was inspected, and no candidate was added afterward. Selected and incumbent configurations are then evaluated on the 10 outer seeds. The Python, NumPy, and PyTorch random generators are reset to the run seed immediately before every stream, after the checkpoint is loaded, so the two evaluations of a method differ in configuration alone.']
    rows = []
    for task in pt.TASKS:
        for method in pt.GRADIENT:
            r = data['baseline'][task][method]
            for role in ['incumbent', 'selected']:
                v = r[role]
                s = v['summary']
                rows.append([task.upper(), pt.LABEL[method], role, num(v['inner_mean_acc']),
                             num(s['acc']['mean']), num(s['acc_held_out']['mean']), num(s['bwt']['mean'])])
    lines.append(tex_table('Incumbent and selected configurations: inner objective and outer means over 10 seeds. Selection uses the inner column only.',
                           ['Task', 'Method', 'Role', 'Inner ACC', 'Outer ACC', 'Outer held-out', 'Outer BWT'], rows))
    rows = []
    for task in pt.TASKS:
        for method in pt.GRADIENT:
            detail = data['baseline_selection'][task]['methods'][method]
            for c in detail['candidates']:
                assert {'lr', 'epochs'} <= set(c['config']) <= {'lr', 'epochs', 'ewc'}
                rows.append([task.upper(), pt.LABEL[method], power(c['config']['lr']), f"{c['config']['epochs']:g}",
                             power(c['config']['ewc']) if 'ewc' in c['config'] else '',
                             num(c['inner_mean_acc'], 5) if c['valid'] else 'nonfinite',
                             'yes' if c['id'] == detail['selected']['id'] else '',
                             'yes' if c['incumbent'] else ''])
    lines.append(tex_table('All candidates in the finite confirmation. Nonfinite predictions are ineligible for selection.',
                           ['Task', 'Method', 'Learning rate', 'Epochs', 'EWC weight', 'Inner ACC', 'Selected', 'Incumbent'], rows,
                           'llrrrrcc'))
    lines += [r'\clearpage\section{Exact solver and deployment resources}',
              r'For $N$ fitting rows and $d$ head features, the implementation factors a matrix of dimension $q=\min(N,d)$. It uses the residual form $\Delta=X^\top(XX^\top+\lambda I)^{-1}(Y-XW_0)$ when $N<d$, and the algebraically equivalent primal form otherwise. Shared-head accumulation retains its primal statistics. The table compares the score matrices of this implementation with those of the stream records, which were computed with the feature-space solve. Where both solvers were run, it also compares their predictions.']
    rows = []
    for task in pt.TASKS:
        for method in SOLVERS:
            r = data['solver']['tasks'][task][method]
            rows.append([task.upper(), pt.LABEL[method], len(r['seeds']),
                         prob(r['max_abs_R_difference']),
                         'not checked' if r['max_abs_native_prediction_difference'] is None else prob(r['max_abs_native_prediction_difference']),
                         ', '.join(r['solvers'])])
    caption = esc('Validation of the exact solver against the stream records: largest absolute differences in the score matrices and, where both '
                  'solvers were run, in the predictions. The score-matrix tolerance is ') + power(data['solver']['tolerance']) + '.'
    lines.append(tex_table(Tex(caption), ['Task', 'Method', 'Seeds', 'Max score error', 'Max prediction error', 'Solver'], rows))
    test = data['solver']['self_test']
    lines.append(esc(f"The independent augmented least-squares check used {test['checks']} cases and had a maximum absolute weight error of ")
                 + power(test['max_absolute_weight_error']) + '.')
    rows = []
    for method in pt.MAIN:
        rows.append([pt.LABEL[method],
                     *[f"{data['aggregate'][t][method]['adapt_macs']['mean'] / 1e9:,.2f}" for t in pt.TASKS],
                     *[num(data['aggregate'][t][method]['plasticity']['mean'], 3) for t in pt.TASKS],
                     *[num(data['pareto'][t]['prob_non_dominated'][method], 3) for t in pt.TASKS]])
    lines.append(r'\begin{landscape}')
    lines.append(tex_table('Complete analytic costs, plasticity, and Pareto frequencies for all 14 shared-backbone methods. Plasticity is held-out performance immediately after its own adaptation. P(nd) is the frequency of non-domination over ACC, BWT, and MACs jointly, using 10,000 paired two-way bootstrap draws.',
                           ['Method', 'H1 GMAC', 'M1 GMAC', 'M2 GMAC', 'H1 plast.', 'M1 plast.', 'M2 plast.',
                            'H1 P(nd)', 'M1 P(nd)', 'M2 P(nd)'], rows))
    lines.append(r'\end{landscape}')
    if not fixture:
        lines += data['sections']['timing']
    lines += [r'\clearpage\section{Paired tests}',
              "The paired tables use HDC minus reference. Wilcoxon $p$ values are Holm-adjusted over 13 comparisons within each task and metric. Cliff's delta is descriptive and compares the seed-level distributions. Inference uses the paired seed tests and crossed-bootstrap intervals reported here."]
    for task in pt.TASKS:
        pairs = {(r['other'], r['metric']): r for r in data['paired'][task]['rows']}
        rows = []
        for method in pt.MAIN:
            if method == 'hdc':
                continue
            a, b = pairs[method, 'acc'], pairs[method, 'bwt']
            rows.append([pt.LABEL[method], num(a['mean_diff']), num(a['cliff_delta'], 2),
                         prob(a['p']), prob(a['p_holm']), num(b['mean_diff']), prob(b['p_holm'])])
        lines.append(tex_table(task.upper() + ': paired tests over 10 seeds.',
                               ['Reference', 'ACC diff', "Cliff's delta", Tex('Raw $p$'), Tex('Holm $p$'), 'BWT diff', Tex('BWT Holm $p$')], rows))
    lines += [r'\clearpage\section{Session-level results}',
              r'\begin{figure}[!ht]\centering\includegraphics[width=\textwidth]{figures/f1_per_session.pdf}',
              r'\caption{Final $R^2$ of every session for 9 of the 14 shared-backbone methods. The y-axis ranges differ per task. Large markers are means over 10 seeds and small points are individual seeds. Filled markers are session-tagged methods and open markers are untagged methods. Sessions are labeled by their dataset identifiers, which are the FALCON file identifiers S0 to S12 on H1 and the recording date as month/day on M1 and M2, so 11/18 is the M2 session of November 18. The vertical line separates held-in and held-out sessions. All 14 methods appear in the accompanying statistical tables.}\end{figure}',
              r'\begin{figure}[!ht]\centering\includegraphics[width=\textwidth]{figures/f2_heatmaps.pdf}',
              r'\caption{Mean score matrices for HDC, FT-full, and Replay over 10 seeds. Columns are the sessions in stream order, labeled as in the preceding figure by the FALCON file identifiers S0 to S12 on H1 and by the recording date as month/day on M1 and M2. Rows give the starting decoder and successive adaptations. Colors share limits within each task. The lower limit is the first percentile of plotted cells.}\end{figure}']
    if not fixture:
        for name in ['update', 'cost', 'diagnostics', 'reuse', 'restart', 'dose', 'minival', 'matched']:
            lines += data['sections'][name]
    hidden = data['hidden']['rows']
    checked, = [r for r in hidden if 'verified_container_config' in r]
    container = checked['verified_container_config']
    assert all(r['submission']['status'] == 'finished' for r in hidden) and checked['task'] == 'm1'
    lines += [r'\clearpage\section{Selected hidden-test configuration and provenance}',
              f"The table gives the hidden-test scores that the benchmark platform reports for the inner-selected configurations at seed {container['seed']}, with standard deviations across sessions. The {checked['task'].upper()} submission uses the selected code dimension $D={container['params']['dimension']}$, and its container artifacts match the selected configuration and checkpoint. "
              'The scores were read from the platform records, with no score-based configuration choice and no new submission.']
    rows = []
    for r in hidden:
        v = r['result']['test_split_' + r['task']]
        rows.append([r['task'].upper(), r['submission']['id'],
                     num(v['Held Out R2 Mean'], 3), num(v['Held Out R2 Std.'], 3),
                     num(v['Held In R2 Mean'], 3), num(v['Normalized Latency'], 3)])
    lines.append(tex_table('Verified hidden-test scores for the selected configurations.',
                           ['Task', 'Submission', 'Held-out mean', 'Session SD', 'Held-in mean', 'Norm. latency'], rows))
    if not fixture:
        lines += data['sections']['fixed']
    lines += [r'\section{Reproduction bundle}',
              esc('The bundle contains the LaTeX source of this supplement, its figure files, the input records, the generating scripts, and a checksum manifest. The manifest records SHA-256 hashes of the inputs and generated artifacts. Compile supplement.tex with pdflatex twice. The experiment scripts accompanying the main code release regenerate the analyses from the recorded streams.'),
              r'\end{document}']
    return '\n\n'.join(lines) + '\n'


def fixed_order(resources):
    """Adaptation time and peak memory of measure_resources.py, which measures the held-out sessions in a fixed order without a start-up pass."""
    summary = read(resources / 'summary.json')
    sources = [resources / 'summary.json', resources / 'validation_manifest.json']
    if summary != mr.validate_recorded_resources(expected_repeats=3, threads=4, resource_root=resources):
        raise ValueError('Resource summary differs from currently validated raw measurements')
    groups = {(r['device'], r['task'], r['method']): r for r in summary}
    assert all(('cuda', task, method) in groups for task in pt.TASKS for method in METHODS)
    for key, group in groups.items():
        device, task, method = key
        raw = []
        for repeat in range(3):
            path = resources / 'raw' / f'{device}_{task}_{method}_r{repeat}.json'
            record = read(path)
            assert record['repetition'] == repeat and record['threads'] == 4
            raw.append(record)
            sources.append(path)
        for field in ['benchmark_source_sha256', 'solver_source_sha256', 'checkpoint_sha256',
                      'selection_file_sha256', 'prefix_cache_sha256', 'prefix_manifest_sha256']:
            assert len({r[field] for r in raw}) == 1
        environment = {key: raw[0][key] for key in ['gpu', 'torch', 'numpy', 'python', 'threads']}
        environment = {**raw[0]['measurement_environment'], **environment}
        for session in group['sessions']:
            rows = [next(x for x in r['rows'] if x['name'] == session['session']) for r in raw]
            assert session['repeats'] == 3
            assert math.isclose(session['median_seconds'], float(np.median([x['seconds'] for x in rows])), abs_tol=1e-12)
        assert math.isclose(group['mean_session_median_seconds'], float(np.mean([r['median_seconds'] for r in group['sessions']])), abs_tol=1e-12)
    label = lambda m: 'HDC (feature-space solve)' if m == 'hdc_primal' else pt.LABEL[m]
    lines = [r'\clearpage\section{Resource measurement in a fixed session order}',
             'The measurements below run the held-out sessions of a task in a fixed order and without the start-up pass, so the time of the '
             'first session also includes the initialization of the libraries. The first-update and recurring times in the section on the '
             'exact solver and deployment resources separate the two. The two measurements ran as separate series, so the processor times, '
             'which follow the system load of each series, and the resident memory, which in that section also holds the start-up '
             'allocations, differ between them.',
             'Resource measurements use separate processes and 3 repetitions, with 4 CPU threads. Each isolated update starts from the pretrained model with an empty feature cache. Method initialization, the complete adaptation-prefix feature pass, and the update are timed; loading and normalization are outside the interval for every method. GPU execution is synchronized before recording elapsed time. Session medians are averaged across sessions. These measurements use seed 101 and describe the stated workstation.',
             'GPU peak allocated bytes include model tensors and live workspaces. CPU resident memory includes the interpreter and loaded prefix data and is sampled at 1~ms. Peak values are maxima over repetitions and sessions. Incremental peaks subtract the pre-update baseline. Transient workspace is distinct from the retained-state scalar count.',
             tex_table('Recorded environment of the fixed-order resource measurement.', ['Property', 'Value'],
                       [[PROPERTY[key], pinned(environment) if key == 'cpu_affinity' else value] for key, value in environment.items()], 'll'),
             tex_table('Prefix-inclusive adaptation time and peak memory in the fixed session order. Time is the mean of session medians; memory is in MiB.',
                       ['Device', 'Task', 'Method', 'Seconds', 'Peak MiB', 'Increment MiB'],
                       [[r['device'], r['task'].upper(), label(r['method']), num(r['mean_session_median_seconds'], 3),
                         num(r['max_peak_bytes'] / 2**20, 1), num(r['max_increment_bytes'] / 2**20, 1)] for r in summary]),
             tex_table('Per-session resource measurements in the fixed session order, each based on 3 repetitions.',
                       ['Device', 'Task', 'Method', 'Session', 'Median seconds', 'Peak MiB'],
                       [[r['device'], r['task'].upper(), label(r['method']), s['session'], num(s['median_seconds'], 3),
                         num(s['max_peak_bytes'] / 2**20, 1)] for r in summary for s in r['sessions']])]
    return lines, sources


def sections(study, endpoint, plots=None, folder=None, resources=RESULTS / 'resources'):
    """Lines and records of the sections of supplement_sections.py. Their figures are drawn when plots and folder are given.

    resources holds the prefix manifests of the timed sessions.
    """
    import supplement_sections as ss
    return dict(bounds=ss.bounds(study, endpoint), timing=ss.timing(resources=resources), update=ss.after_update(study),
                cost=ss.session_cost(), fixed=fixed_order(resources), diagnostics=ss.diagnostics(plots, folder), reuse=ss.previous_correction(),
                restart=ss.restart(),
                dose=ss.label_dose(plots, folder, study=study), minival=ss.duplicates(study=study), matched=ss.matched(study, endpoint))


def build(study, endpoint, resources, output, fixture=False):
    if fixture:
        assert output.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
    data = load_all(study, endpoint, fixture)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'figures').mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('supplement_figures', ROOT / 'mjcs/code/figures.py')
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    plots.style()
    # Use Matplotlib's bundled TrueType serif font, avoiding mixed CFF/TrueType
    # declarations produced by some system Nimbus OpenType font installations.
    plots.plt.rcParams['font.serif'] = ['STIXGeneral']
    streams = plots.load(study)
    plots.f1_sessions(streams, output / 'figures')
    plots.f2_heatmaps(streams, output / 'figures')
    if not fixture:
        made = sections(study, endpoint, plots, output / 'figures', resources)
        data['sections'] = {name: lines for name, (lines, _) in made.items()}
        data['sources'] += [path for _, paths in made.values() for path in paths]
    source = render(data, fixture)
    (output / 'supplement.tex').write_text(source)
    for _ in range(2):
        result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'supplement.tex'],
                                cwd=output, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout[-5000:] + result.stderr[-1000:])
    log = (output / 'supplement.log').read_text()
    assert 'Undefined control sequence' not in log and 'undefined references' not in log.lower()
    inputs = {}
    for path in sorted(set(data['sources'])):
        rel = path.resolve().relative_to(ROOT)
        dest = output / 'data' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        inputs[str(rel)] = dict(sha256=sha(path), bundled=str(dest.relative_to(output)))
    shutil.copy2(Path(__file__), output / 'build_supplement.py')
    shutil.copy2(HERE / 'supplement_sections.py', output / 'supplement_sections.py')
    shutil.copy2(HERE / 'paper_tables.py', output / 'paper_tables.py')
    shutil.copy2(HERE / 'analyze_revision.py', output / 'analyze_revision.py')
    shutil.copy2(HERE / 'measure_resources.py', output / 'measure_resources.py')
    shutil.copy2(HERE / 'session_timing.py', output / 'session_timing.py')
    manifest = dict(test_fixture_only=fixture, all_input_checks_passed=True,
                    study_root=str(study.resolve()), inputs=inputs,
                    generator_sha256=sha(Path(__file__)), sections_source_sha256=sha(HERE / 'supplement_sections.py'),
                    figures_source_sha256=sha(ROOT / 'mjcs/code/figures.py'), statistics_source_sha256=sha(ROOT / 'mjcs/code/stats.py'),
                    latex_overfull_box_count=log.count('Overfull \\hbox'),
                    outputs={str(p.relative_to(output)): sha(p) for p in output.rglob('*')
                             if p.is_file() and p.suffix in ['.tex', '.pdf', '.png']})
    (output / 'supplement_provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def self_test():
    with tempfile.TemporaryDirectory(prefix='supplement_schema_TEST_ONLY_') as temp:
        output = Path(temp) / 'supplement'
        manifest = build(ROOT / 'mjcs/results', RESULTS / 'endpoint_analysis/endpoint_analysis.json',
                         RESULTS / 'resources', output, fixture=True)
        assert manifest['test_fixture_only'] and (output / 'supplement.pdf').stat().st_size > 10000
        assert 'TEST FIXTURE ONLY' in (output / 'supplement.tex').read_text()
        print(json.dumps(dict(passed=True, test_fixture_only=True, overfull_boxes=manifest['latex_overfull_box_count'],
                              pdf_bytes=(output / 'supplement.pdf').stat().st_size)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=RESULTS / 'revised_study')
    parser.add_argument('--endpoint', type=Path, default=RESULTS / 'revised_endpoint/endpoint_analysis.json')
    parser.add_argument('--resources', type=Path, default=RESULTS / 'resources')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'ieee_access/supplementary_material')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report = build(args.study_root, args.endpoint, args.resources, args.output_dir)
        print(json.dumps(dict(output=str(args.output_dir), overfull_boxes=report['latex_overfull_box_count'])))
