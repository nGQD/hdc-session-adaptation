#!/usr/bin/env python3
"""Supplement sections on confidence bounds, scores after each update, session cost, session diagnostics, label dose, duplicated bins, the
duration-matched selection and the timing of adaptation and decoding.

Each section function returns its LaTeX lines and the records it read.
"""
import importlib.util
import json
import math
import re

import numpy as np
import paper_tables as pt
import session_timing
from build_supplement import CONTROLS, FIXED, PROPERTY, TITLE, Tex, esc, interval, listed, num, pinned, power, prob, tex_table

# Share of the text width of a table with group lines, which holds the longest group line.
GROUPED = 0.76

RESULTS = pt.HERE / 'results'
STUDY = RESULTS / 'revised_study'
ENDPOINT = RESULTS / 'revised_endpoint/endpoint_analysis.json'
YARDSTICKS = RESULTS / 'tolerance_yardsticks/summary.json'
COST = RESULTS / 'session_cost/summary.json'
DIAGNOSTICS = RESULTS / 'session_diagnostics'
DOSE = RESULTS / 'label_dose'
COUNT = RESULTS / 'label_count_dose'
OVERLAP = RESULTS / 'overlap_segments'
MATCHED = RESULTS / 'matched_selection'
REFITTED = RESULTS / 'matched_diagnostics'
TIMING = session_timing.OUT
RESOURCES = session_timing.mr.OUT
SELECTED = session_timing.mr.CONFIRMED_SELECTION
TOST = pt.ROOT / 'ieee_access/src/tables/tost.md'
ARTICLE = pt.ROOT / 'ieee_access/src/sections'
# Numbers and captions of the figures of the article, which the archive keeps without the article sources.
ARTICLE_FIGURES = RESULTS / 'article_figures.json'
# Fields of a latency record that its summary row repeats.
LATENCY_KEYS = ['device', 'task', 'method', 'session', 'threads', 'bins', 'warm_bins', 'timed_bins', 'median_ms', 'p95_ms',
                'max_abs_offline_difference', 'measurement_environment', 'system_load_start', 'system_load_end']
ENDPOINTS = dict(stream_acc='acc', held_out_r2='acc_held_out')
FITTED = ['frozen', 'hdc', 'closed_linear', 'readout_tag', 'full_tag']
DOSED = ['hdc', 'closed_linear', 'readout_tag', 'full_tag', 'finetune_full', 'replay']
# Task of the time-resolved figure and of the variance ratios per output.
TRACED = 'm2'
# Tasks of the label dose per session, whose sessions are named by recording date.
DATED = ['m1', 'm2']
# An H1 session is named by its FALCON file name, an M1 or M2 session by its recording date.
NAMES = dict(h1=r'S\d+', m1=r'\d{8}', m2=r'\d{8}')
NAMED = 'H1 sessions are listed by their FALCON file names, which count from {}'
ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
N = len(pt.SEEDS)
WF = pt.FALCON[:3]
SIDES = dict(primary='Primary', matched='Duration-matched')
# Encoder input of a code and symbols of its hyperparameters, in the notation of the article.
SOURCE = dict(penultimate=Tex('$g_t$'), state=Tex('$f_t$'))
SYMBOL = dict(lam=r'\lambda', dimension='D', scale=r'\sigma')
FORM = dict(source=SOURCE.get, dimension=str, scale=pt.plain, lam=pt.plain, lr=power, epochs=str, ewc=power)
# Mark of a selected value at an end of the values that its search evaluated. It takes no width, so the digits of a column stay aligned.
MARK = r'\rlap{$^{\ast}$}'
# Labeled prefix bins of the count design that enter the fit, by their share of all labeled prefix bins.
SHARE = {0.25: 'the first quarter', 0.5: 'the first half', 1.0: 'all'}
# Devices of the timing records with the methods that each measures, the decoders of the latency records, and the method labels.
DEVICES = dict(cuda=('GPU', session_timing.METHODS), cpu=('CPU', ['hdc', 'closed_linear', 'readout_tag']))
DECODERS = dict(pretrained='Pretrained readout', hdc='HDC')
SOLVED = dict(pt.LABEL, hdc_primal='HDC (feature-space solve)')


def read(path, sources):
    sources.append(path)
    return json.loads(path.read_text())


def count(value):
    return f'{value:,}'


def half_width(x):
    """Half-width of the two-sided 95% t interval of the mean."""
    return float(np.mean(x) - pt.lower_bound(x, 0.05, 2))


def banded(x):
    return f'{num(np.mean(x), 3)} ({num(half_width(x), 3)})'


def named(task, names):
    """Session names of a task, checked against its naming rule."""
    assert all(re.fullmatch(NAMES[task], name) for name in names), (task, names)
    return names


def naming(names, dated=True):
    """Sentence on the session names in the tables. names are the H1 sessions in stream order, which count up from the first."""
    first = int(named('h1', names)[0][1:])
    assert names == [f'S{first + i}' for i in range(len(names))], names
    return NAMED.format(names[0]) + (', and M1 and M2 sessions by their recording dates.' if dated else '.')


def own(record):
    """Scores of the held-out sessions of a stream immediately after the update on each of them, and their final scores."""
    R, k = np.array(record['R'], float), record['held_in']
    span = range(len(record['names']) - k)
    assert R.shape == (len(span) + 1, len(record['names']))
    return np.array([R[j + 1, k + j] for j in span]), R[-1, k:]


def printed_bounds():
    """Lower-bound cells of the manuscript table, by task and reference label."""
    text = TOST.read_text()
    cells = [line[:-3].split(' & ') for line in text.splitlines() if line.endswith(r' \\')]
    head, = [c for c in cells if c[0].endswith(r'\textbf{Task}')]
    columns = [i for i, cell in enumerate(head) if 'Lower bound' in cell]
    # The first bound column belongs to stream ACC. A reference label may carry a footnote mark.
    assert len(columns) == len(ENDPOINTS) and text.index(r'\textbf{Stream ACC}') < text.index(r'\textbf{Final held-out')
    found = {(c[0], re.sub(r'\\rlap\{.*\}$', '', c[1])): dict(zip(ENDPOINTS, [c[i] for i in columns]))
             for c in cells if len(c) == len(head) and c[0].lower() in pt.TASKS}
    assert len(found) == len(pt.TASKS) * len(pt.REFERENCES)
    return found


def article_figures():
    """Numbers and captions of the figures of the article, in the order of the figures of its assembled sections."""
    part = {name: (ARTICLE / f'{name}.md').read_text() for name in ['introduction', 'literature', 'methods', 'theory', 'results', 'discussion']}
    text = '\n'.join([part['introduction'], part['literature'], part['methods'].replace('<<THEORY>>', part['theory']), part['results'],
                      part['discussion']])
    figures = re.findall(r'^!\[(.*)\]\(\S+?\)\{#(fig:[^\s}]+)', text, flags=re.M)
    return {name: dict(number=i + 1, caption=caption) for i, (caption, name) in enumerate(figures)}


def article_figure(label, task, sources=None):
    """Number of a figure of the article with the panel of a task, and its caption.

    They are read from ARTICLE_FIGURES, which must equal the article sources wherever these are present.
    """
    figures = read(ARTICLE_FIGURES, [] if sources is None else sources)
    if ARTICLE.is_dir():
        assert figures == article_figures(), f'{ARTICLE_FIGURES} differs from the figures of the article'
    caption = figures[label]['caption']
    panel, = re.findall(rf'\((\w)\) {task.upper()}\b', caption)
    return f"Fig.~{figures[label]['number']}({panel})", caption


def bounds(study=STUDY, endpoint_path=ENDPOINT):
    sources, runs, factors, tables = [], {}, set(), []
    endpoint, yard, printed = read(endpoint_path, sources), read(YARDSTICKS, sources), printed_bounds()
    alpha, margins = endpoint['protocol']['alpha'], endpoint['protocol']['margins']
    family, level = len(pt.TASKS) * len(pt.REFERENCES), f'{100 * (1 - alpha):g}'
    tagged = [m for m in pt.REFERENCES if m in pt.STORED]
    assert endpoint['protocol']['seeds'] == yard['seeds'] == pt.SEEDS and yard['tolerance'] == FIXED in margins

    def difference(task, first, second, key):
        for method in [first, second]:
            if (task, method) not in runs:
                runs[task, method] = [read(study / 'stream' / task / 'full' / f'{method}_s{seed}.json', sources)['summary']
                                      for seed in pt.SEEDS]
        return np.array([a[key] - b[key] for a, b in zip(runs[task, first], runs[task, second])])

    for name, key in ENDPOINTS.items():
        rows = []
        for task in pt.TASKS:
            for ref in pt.REFERENCES:
                x = difference(task, 'hdc', ref, key)
                low = pt.lower_bound(x, alpha, family)
                records = [r for r in endpoint['comparisons'] if (r['task'], r['reference'], r['endpoint']) == (task, ref, name)]
                assert [r['margin'] for r in records] == margins
                for r in records:
                    assert np.allclose(x, r['seed_differences'], rtol=0, atol=1e-12)
                    assert math.isclose(r['mean_difference'], x.mean(), abs_tol=1e-12)
                    assert math.isclose(r['standard_error'], x.std(ddof=1) / math.sqrt(N), rel_tol=1e-9)
                    # The printed bound must show the decision that the unrounded bound gives.
                    assert (low > -r['margin']) == r['noninferior_bonferroni_12'] == (float(num(low)) > -r['margin'])
                assert printed[task.upper(), pt.LABEL[ref]][name] == pt.tex(low), (task, ref, name, 'manuscript table differs')
                if name == 'held_out_r2' and ref in tagged:
                    stored = yard['tasks'][task]['held_out_bounds'][f'hdc_minus_{ref}']
                    assert math.isclose(low, stored['lower_bound'], abs_tol=1e-12), (task, ref, 'yardstick record differs')
                r, met = records[0], [m for m in margins if low > -m]
                factors.add(round((r['mean_difference'] - low) / r['standard_error'], 6))
                rows.append([task.upper(), pt.LABEL[ref], num(r['mean_difference']), num(r['standard_error']), num(low),
                             num(met[0], 2) if met else 'none', interval(r['ci95_crossed_bootstrap'])])
        tables.append(tex_table(
            f'{TITLE[name]}: lower confidence bounds of HDC minus reference. Difference is the mean over {N} seeds and SE is its standard error. '
            f'Lower bound is the one-sided {level}% bound with Bonferroni adjustment over the {family} comparisons of the table. Tolerance '
            f'met is the smallest of {listed([num(m, 2) for m in margins])} that the bound meets. The last column is the paired two-way '
            f'{level}% bootstrap interval.',
            ['Task', 'Reference', 'Difference', 'SE', 'Lower bound', 'Tolerance met', f'{level}% two-way CI'], rows))
    rows = []
    for task in pt.TASKS:
        y = yard['tasks'][task]
        for ref in tagged:
            cells = [task.upper(), pt.LABEL[ref]]
            for method in ['hdc', ref]:
                sd = y['methods'][method]['held_out_seed_sd']
                assert math.isclose(sd, np.std([r['acc_held_out'] for r in runs[task, method]], ddof=1), abs_tol=1e-12)
                cells.append(num(sd))
            for other in ['frozen', 'closed_linear']:
                stored, x = y['held_out_bounds'][f'{other}_minus_{ref}'], difference(task, other, ref, 'acc_held_out')
                assert math.isclose(stored['difference'], x.mean(), abs_tol=1e-12)
                assert math.isclose(stored['lower_bound'], pt.lower_bound(x, alpha, family), abs_tol=1e-12)
                cells += [num(stored['difference']), num(stored['lower_bound'])]
            rows.append(cells)
    tables.append(tex_table(
        'Final held-out R-squared: seed standard deviations and lower confidence bounds of Frozen and Closed form. HDC SD and Reference SD '
        f'are the standard deviations of the final held-out R-squared across the {N} seeds. Each diff column is the mean of Frozen or '
        'Closed form minus the reference, and each bound column is its lower confidence bound, computed as for HDC.',
        ['Task', 'Reference', 'HDC SD', 'Reference SD', 'Frozen diff', 'Frozen bound', 'Closed form diff', 'Closed form bound'], rows))
    assert len(factors) == 1
    lines = [r'\clearpage\section{Lower confidence bounds}',
             f'The lower confidence bound of a comparison is the mean difference over the {N} outer seeds minus {factors.pop():.3f} '
             f'standard errors. The factor is the $1-{alpha:g}/{family}$ quantile of the Student $t$ distribution with {N - 1} degrees of '
             rf'freedom. It gives a one-sided {level}\% bound with Bonferroni adjustment over the {family} task-by-reference comparisons of '
             'one endpoint. A comparison meets a tolerance when its bound lies above the negative tolerance, so one bound gives the decision '
             'at every tolerance.',
             *tables[:2],
             rf'\Needspace{{{len(rows) + 12}\baselineskip}}The next table gives two reference scales for the held-out endpoint. The first is '
             r'the standard deviation of the final held-out $R^2$ across seeds. The second is the lower confidence bound of Frozen and of '
             f'Closed form against {listed([esc(pt.LABEL[m]) for m in tagged])}, the session-tagged references.',
             tables[2]]
    return lines, sources


def after_update(study=STUDY):
    """Scores of the held-out sessions immediately after the update of every method on each of them."""
    sources, tables, groups, moved = [], [], pt.GROUPS[:3], set()
    assert not groups[0][0] and sorted(m for _, methods in groups for m in methods) == sorted(pt.MAIN)
    for task in pt.TASKS:
        runs = {m: [read(study / 'stream' / task / 'full' / f'{m}_s{seed}.json', sources) for seed in pt.SEEDS] for m in pt.MAIN}
        names, k = runs['frozen'][0]['names'], runs['frozen'][0]['held_in']
        assert all((r['names'], r['held_in']) == (names, k) for group in runs.values() for r in group)
        rows = []
        for label, methods in groups:
            rows += [label] if label else []
            for method in methods:
                scores, final = map(np.array, zip(*map(own, runs[method])))
                assert np.allclose(scores.mean(1), [r['summary']['plasticity'] for r in runs[method]], rtol=0, atol=1e-12)
                if not np.allclose(scores, final, rtol=0, atol=1e-12):
                    moved.add(method)
                rows.append([pt.LABEL[method], *[num(v, 3) for v in scores.mean(0)], num(scores.mean(), 3)])
        held_out = named(task, names)[k:]
        caption = (f'{task.upper()}: R-squared of every held-out session on its test suffix immediately after the update of the method on '
                   f'that session, means over {N} seeds. Mean is the mean over the {len(held_out)} sessions.')
        tables.append(rf'\Needspace{{{len(rows) + 7}\baselineskip}}' + tex_table(caption, ['Method', *held_out, 'Mean'], rows, width=GROUPED))
        if task == 'h1':
            note = naming(names)
    tagged = groups[2][1]
    rest = [esc(pt.LABEL[m]) for m in tagged if m in moved]
    assert 'frozen' not in moved and len(rest) < len(tagged)
    lines = [r'The tables of this section give the $R^2$ of every held-out session on its test suffix immediately after the update of the '
             f'method on that session, as means over {N} seeds. Each value is the entry of the score matrix in the row of that update and '
             'the column of the session, and the mean over the held-out sessions is the plasticity reported in the article. Frozen has no update, so '
             f"its row gives the pretrained readout. For the session-tagged methods{' other than ' + listed(rest) if rest else ''}, later "
             f'updates leave these scores unchanged, so they are also the final scores. {note}',
             *tables]
    return lines, sources


def session_cost():
    sources = []
    cost = read(COST, sources)
    rate, minutes = cost['bins_per_second'], cost['minutes']
    assert cost['seeds'] == pt.SEEDS
    rows, even = [], []
    for task in pt.TASKS:
        rec = cost['tasks'][task]
        assert set(rec['methods']) == set(pt.MAIN) and set(rec['break_even']) == set(pt.GRADIENT)
        for method in pt.MAIN:
            m = rec['methods'][method]
            stored = m['memory']['per_session']
            assert len(stored) == rec['held_out_sessions'] and m['memory']['fixed'] + sum(stored) == m['memory']['final']
            for k in minutes:
                assert math.isclose(m['total_macs'][str(k)], m['adapt_macs'] + rate * 60 * k * m['decode_macs'], rel_tol=1e-12)
            rows.append([task.upper(), pt.LABEL[method], pt.gmacs(m['adapt_macs'] / 1e9), num(m['decode_macs'] / 1e6, 2),
                         *[pt.gmacs(m['total_macs'][str(k)] / 1e9) for k in minutes], count(round(float(np.mean(stored))))])
    for method in pt.GRADIENT:
        cells = []
        for task in pt.TASKS:
            rec = cost['tasks'][task]
            time, m, hdc = rec['break_even'][method], rec['methods'][method], rec['methods']['hdc']
            if time is None:
                assert m['adapt_macs'] <= hdc['adapt_macs']
                cells.append('none')
                continue
            saving, extra = m['adapt_macs'] - hdc['adapt_macs'], hdc['decode_macs'] - m['decode_macs']
            assert saving > 0 and extra > 0 and math.isclose(time['seconds'], saving / (rate * extra), rel_tol=1e-9)
            assert math.isclose(time['hours'], time['seconds'] / 3600, rel_tol=1e-12)
            cells.append(Tex(num(time['seconds'], 1) + '~s' if time['seconds'] < 3600 else num(time['hours'], 1) + '~h'))
        if set(cells) != {'none'}:
            even.append([pt.LABEL[method], *cells])
    lines = [r'\clearpage\section{Computation of a session}',
             'A session is one adaptation followed by decoding. Its total computation is the adaptation cost plus the number of decoded '
             f'bins times the decoding cost per bin, at {rate} bins per second. The break-even time of HDC against another method is the '
             'decoding time at which the two totals are equal.',
             tex_table(Tex(f'Total computation of one session for the {len(pt.MAIN)} shared-backbone methods. Adaptation is the analytic '
                           f'adaptation cost per held-out session in GMACs, a mean over sessions and {N} seeds. Decoding is the cost per '
                           f'{1000 / rate:g}~ms bin in millions of MACs. The totals add {minutes[0]} and {minutes[1]}~min of decoding to '
                           'the adaptation cost, in GMACs. Stored scalars is the number of scalars that one held-out session adds to '
                           'memory, a mean over sessions for Replay.'),
                       ['Task', 'Method', 'Adaptation', 'Decoding', *[Tex(f'Total, {k}~min') for k in minutes], 'Stored scalars'], rows),
             tex_table(Tex('Break-even decoding time of HDC against the gradient methods: the decoding time at which the totals of the '
                           'two methods are equal. HDC has the smaller total before this time. Times are in seconds (s) below 1~h and in '
                           'hours (h) above. An entry of none means that the totals do not cross.'),
                       ['Method', *[t.upper() for t in pt.TASKS]], even)]
    return lines, sources


def stage(name, sources, root=DIAGNOSTICS, tasks=pt.TASKS):
    """Seed summary of one diagnostics stage with the method records and the session records of every seed, by task."""
    summary = read(root / 'summary.json', sources)
    assert summary['complete'] and summary['outer_seeds'] == pt.SEEDS
    out = {}
    for task in tasks:
        rows = []
        for seed in pt.SEEDS:
            path = root / name / f'{task}_s{seed}.json'
            assert pt.sha(path) == summary['records'][f'{name}/{path.name}'], f'Summary does not describe {path}'
            rows.append(read(path, sources))
        out[task] = summary['tasks'][task][name], [r['methods'] for r in rows], [r['sessions'] for r in rows]
    return out


def mean(node, rows, *keys, spread=False):
    """Seed mean of the summary, checked against the per-seed records; with spread, the seed standard deviation as well."""
    for key in keys:
        node, rows = node[key], [r[key] for r in rows]
    assert np.allclose(node['mean'], np.mean(rows, 0), rtol=0, atol=1e-12)
    if not spread:
        return node['mean']
    assert np.allclose(node['sd'], np.std(rows, 0, ddof=1), rtol=0, atol=1e-12)
    return np.array(node['mean']), np.array(node['sd'])


def time_resolved(plots, folder, summary, rows, rate):
    """One panel per session: running squared-error difference to Frozen over the test suffix."""
    methods = FITTED[1:]
    fig, axes = plots.plt.subplots(2, 2, figsize=(plots.FULL, 10 * plots.CM), sharey=True)
    for i, (ax, (name, s)) in enumerate(zip(axes.flat, summary['sessions'].items())):
        # Every suffix bin is scored, so the stops of the curve are elapsed bins.
        assert s['first_scored_bin'] == s['suffix_start'] and s['scored_bins'] == s['bins'] - s['suffix_start']
        x = np.array(s['curve_bins']) / rate
        ax.axhline(0, color='#222222', lw=0.7)
        for j, m in enumerate(methods):
            y, sd = mean(summary['methods'], rows, m, 'sessions', name, 'curve', spread=True)
            ax.fill_between(x, y - sd, y + sd, color=plots.COLOR[m], alpha=0.18, lw=0, zorder=2)
            ax.plot(x, y, color=plots.COLOR[m], ls=plots.LINESTYLE.get(m, '-'), marker=plots.MARKER[m], ms=3.8, mew=0.9,
                    mfc=plots.fill(m), markevery=(15 + 10 * j, 40), zorder=3)
        ax.set_xlim(0, x[-1])
        ax.set_title(f"{name}: prefix {s['prefix_bins'] / rate:.1f} s", loc='left', fontsize=9, fontweight='bold', pad=2)
        plots.panel(ax, i, dx=-0.05, dy=1.0)
    fig.supxlabel('Time in the test suffix (s)', fontsize=8.5)
    fig.supylabel('Cumulative squared error minus Frozen\n(fraction of the suffix sum of squares)', fontsize=8.5)
    plots.legend(fig, methods, face=plots.fill)
    plots.save(fig, folder, 's3_time_resolved')


def diagnostics(plots=None, folder=None):
    """Session descriptors, suffix thirds and the time-resolved figure, which is drawn when plots and folder are given."""
    sources = []
    fit, cost = stage('fit', sources), read(COST, sources)
    rate, sessions, thirds, gaps, cuts = cost['bins_per_second'], [], [], [], set()
    for task in pt.TASKS:
        summary, rows, seeds = fit[task]
        outputs, parts, apart = cost['tasks'][task]['outputs'], [], []
        assert list(summary['sessions']) == named(task, summary['held_out']) and list(summary['methods']) == FITTED
        for name, s in summary['sessions'].items():
            r2 = {(m, part): mean(summary['methods'], rows, m, 'sessions', name, 'r2', part)
                  for m in FITTED for part in ['prefix', 'suffix', 'thirds']}
            # The input shift describes the recorded inputs, so every seed holds the same values, one per third.
            moved = s['input_shift']
            assert all(seed[name]['input_shift'] == moved for seed in seeds) and len(moved) == len(s['third_bins'])
            assert 0 < s['input_shift_channels'] <= cost['tasks'][task]['channels']
            cuts.add(len(moved))
            sessions.append([task.upper(), name, *[count(s[k]) for k in ['bins', 'prefix_bins', 'labeled_prefix_bins', 'scored_bins']],
                             count(s['days_since_held_in']), num(np.mean(moved), 3),
                             *[num(r2[m, part], 3) for m in ['frozen', 'hdc'] for part in ['prefix', 'suffix']],
                             num(r2['hdc', 'suffix'] - r2['frozen', 'suffix'], 3)])
            apart.append(abs(r2['frozen', 'prefix'] - r2['frozen', 'suffix']))
            variance = s['target_variance']
            assert len(variance['prefix']) == outputs and sum(s['third_bins']) == s['scored_bins']
            assert task == 'h1' or name == s['date'].replace('-', '')
            parts.append([name, 'Prefix', count(s['labeled_prefix_bins']), *[num(r2[m, 'prefix'], 3) for m in FITTED],
                          *[''] * (outputs if task == TRACED else 0)])
            for i, bins in enumerate(s['third_bins']):
                ratios = [num(a / b, 2) for a, b in zip(variance['thirds'][i], variance['prefix'])] if task == TRACED else []
                parts.append([name, f'Third {i + 1}', count(bins), *[num(r2[m, 'thirds'][i], 3) for m in FITTED], *ratios])
        gaps.append(f'{num(np.mean(apart), 3)} on {task.upper()}')
        caption = (f'{task.upper()} held-out sessions: R-squared on the labeled prefix bins (Prefix) and on consecutive thirds of the scored '
                   f'suffix bins, means over {N} seeds. Bins is the number of bins of the part.')
        if task == TRACED:
            caption += (' Each variance ratio is the variance of one target output in the third divided by its variance on the labeled '
                        f'prefix bins, for the {outputs} outputs.')
        heads = [f'Variance ratio {k + 1}' for k in range(outputs)] if task == TRACED else []
        thirds.append(tex_table(caption, ['Session', 'Part', 'Bins', *[pt.LABEL[m] for m in FITTED], *heads], parts,
                                block=len(parts) // len(summary['sessions'])))
    summary, rows, _ = fit[TRACED]
    if plots is not None:
        time_resolved(plots, folder, summary, rows, rate)
    cut, = cuts
    note = naming(fit['h1'][0]['held_in'] + fit['h1'][0]['held_out'])
    lines = [r'\clearpage\section{Session diagnostics}',
             f'Every held-out session has an adaptation prefix and a test suffix, and bins are {1000 / rate:g}~ms. The first table lists '
             r'the sessions with their sizes, the shift of their inputs between prefix and suffix, and the $R^2$ of Frozen and HDC on both '
             r'parts. The prefix $R^2$ is computed on the evaluation-mask bins of the prefix, on which the corrections are fitted, and the '
             r'suffix $R^2$ on the evaluation-mask bins of the test suffix. Averaged over the held-out sessions of a task, the Frozen prefix '
             f'and Frozen suffix columns differ in absolute value by {listed(gaps)}. The next tables, one per task, give the $R^2$ of '
             f'{listed([esc(pt.LABEL[m]) for m in FITTED])} on the labeled prefix bins and on consecutive thirds of the scored bins of '
             f'every test suffix. The {TRACED.upper()} table adds the variance of each target output in the third relative to the prefix, '
             f'and the figure follows the {TRACED.upper()} test suffixes over time. {note}',
             tex_table('Held-out sessions. Bins, Prefix, Labeled, and Scored count the bins of the session, of its adaptation prefix, of '
                       'the evaluation mask within the prefix, and of the evaluation mask within the test suffix. Days is the number of days '
                       'since the last held-in session. Input shift is the absolute difference between the channel means of the input on '
                       'the scored bins of a suffix third and on the labeled prefix bins, in prefix standard deviations, averaged over the '
                       f'channels with a nonzero prefix standard deviation and over the {cut} thirds. The Frozen and HDC columns give '
                       f'the R-squared on the labeled prefix bins and on the scored suffix bins, means over {N} seeds. Difference is HDC '
                       'minus Frozen on the suffix.',
                       ['Task', 'Session', 'Bins', 'Prefix', 'Labeled', 'Scored', 'Days', 'Input shift', 'Prefix', 'Suffix', 'Prefix',
                        'Suffix', 'Difference'], sessions, spans=[('', 8), (pt.LABEL['frozen'], 2), (pt.LABEL['hdc'], 2), ('', 1)]),
             *thirds,
             r'\begin{figure}[!ht]\centering\includegraphics[width=\textwidth]{figures/s3_time_resolved.pdf}',
             rf"\caption{{Cumulative squared-error difference to Frozen in the test suffix of the {len(summary['sessions'])} "
             f'{TRACED.upper()} held-out sessions. The vertical axis is the running sum of the squared error of a method minus that of '
             'Frozen, divided by the total sum of squares of the suffix. A positive value means a larger error than Frozen. Lines are means '
             f'over {N} seeds, and bands span one seed standard deviation on each side. Panel titles give the session and the duration of '
             'its adaptation prefix.}\\end{figure}']
    return lines, sources


def previous_correction():
    sources = []
    reuse = stage('reuse', sources)
    means, sessions = [], []
    for task in pt.TASKS:
        summary, rows, _ = reuse[task]
        assert list(summary['sessions']) == named(task, summary['held_out'])[1:]
        assert [s['source'] for s in summary['sessions'].values()] == summary['held_out'][:-1]
        for method in summary['methods']:
            cells = []
            for name, s in summary['sessions'].items():
                cells.append([mean(summary['methods'], rows, method, 'sessions', name, key) for key in ['frozen', 'own', 'previous']])
                sessions.append([task.upper(), pt.LABEL[method], name, s['source'], *[num(v, 3) for v in cells[-1]]])
            means.append([task.upper(), pt.LABEL[method], len(cells), *[num(v, 3) for v in np.mean(cells, 0)]])
    note = naming(reuse['h1'][0]['held_in'] + reuse['h1'][0]['held_out'])
    lines = [r'\clearpage\section{Decoding with the previous correction}',
             'Each held-out session after the first is decoded on its test suffix with the pretrained readout, with the correction fitted '
             'on its own prefix, and with the correction of the preceding held-out session. The first table averages over sessions and the '
             'second lists them.',
             tex_table('Suffix R-squared with the pretrained readout (Pretrained), with the correction of the same session (Own), and with '
                       'the correction of the preceding held-out session (Previous). Sessions is the number of held-out sessions that follow '
                       f'another held-out session. Values are means over these sessions and {N} seeds.',
                       ['Task', 'Method', 'Sessions', 'Pretrained', 'Own', 'Previous'], means),
             tex_table(f'Suffix R-squared of every session, means over {N} seeds. Source is the preceding held-out session, whose correction '
                       f'gives the Previous column. {note}',
                       ['Task', 'Method', 'Session', 'Source', 'Pretrained', 'Own', 'Previous'], sessions)]
    return lines, sources


def restart():
    sources = []
    reset, rate = stage('reset', sources), read(COST, sources)['bins_per_second']
    keys = [k for k in reset[pt.TASKS[0]][0]['pooled_sessions'] if k.startswith('elapsed_')] + ['suffix']
    seconds = [f"{int(k.split('_')[1]) / rate:g}" for k in keys[:-1]]
    rows = []
    for task in pt.TASKS:
        summary, seeds, _ = reset[task]
        assert all(summary['pooled_sessions'][k] > 0 for k in keys)
        rows.append([task.upper(), 'Sessions pooled', '', *[summary['pooled_sessions'][k] for k in keys]])
        for method in summary['methods']:
            for kind, label in [('carried', 'carried'), ('restarted_minus_carried', 'change')]:
                rows.append([task.upper(), pt.LABEL[method], label,
                             *[num(mean(summary['methods'], seeds, method, 'pooled', kind, k), 3) for k in keys]])
    lines = [r'\clearpage\section{Restart of the decoder state at the first test bin}',
             'The recurrent state, the smoothed input, and the cumulative moments are carried from the adaptation prefix through the gap '
             'into the test suffix. In this analysis they restart at the first bin of the test suffix, and every fitted parameter stays in '
             r'place. The table gives the $R^2$ with the carried state and the change after the restart, for windows that begin at the '
             'restart and for the whole suffix. The sums of squares are pooled over the sessions of a task before the ratio is taken. On M1 '
             'the evaluation mask is sparse, so a window contains the scored bins among the elapsed bins.',
             tex_table(Tex('R-squared with the carried decoder state (carried) and its change after the restart (change, restarted minus '
                           f'carried), means over {N} seeds. The columns are the first {listed(seconds)}~s after the restart and the whole '
                           'test suffix. Sessions pooled is the number of held-out sessions with scored bins in the window.'),
                       ['Task', 'Method', 'Quantity', *[Tex(f'{s}~s') for s in seconds], 'Suffix'], rows)]
    return lines, sources


def by_session(root, task, dosed, still, fractions, sources):
    """Labels design by held-out session of a task: rows of the scores at the end of the stream, the labeled bins of every session by fraction,
    and the scores of every method and fraction by seed and session.

    dosed holds the label-dose records of every method by seed, and still the Frozen streams of the same seeds. A session-tagged method
    decodes a session without labeled bins with the pretrained readout.
    """
    names, k = still[0]['names'], still[0]['held_in']
    assert all((r['names'], r['held_in']) == (names, k) for r in still)
    held_out, base = named(task, names)[k:], np.array([own(r)[1] for r in still])
    scores, labeled = {}, {}
    for method in DOSED:
        for i, f in enumerate(fractions):
            found = []
            for record in dosed[method]:
                rel = f"stream/labels/{task}/{method}_p{f:g}_s{record['seed']}.json"
                assert pt.sha(root / rel) == record['stream_records_sha256'][rel], f'Dose record does not describe {rel}'
                r = read(root / rel, sources)
                assert [r[key] for key in ['task', 'method', 'seed', 'design', 'fraction']] == [task, method, record['seed'], 'labels', f]
                assert (r['names'], r['held_in']) == (names, k)
                assert math.isclose(r['summary']['acc_held_out'], record['acc_held_out'][i], abs_tol=1e-12)
                # Every method and seed fits on the same labeled bins.
                bins = [part['bins'] for part in r['labeled']]
                assert [part['name'] for part in r['labeled']] == held_out and labeled.setdefault(f, bins) == bins
                found.append(own(r))
            after, final = map(np.array, zip(*found))
            assert np.allclose(final.mean(1), [record['acc_held_out'][i] for record in dosed[method]], rtol=0, atol=1e-12)
            if method in pt.GROUPS[2][1]:
                # The scores of a session without labeled bins are those of Frozen, within the tolerance of the dose records.
                bare, slack = [j for j, bins in enumerate(labeled[f]) if not bins], max(r['main_stream']['tolerance'] for r in dosed[method])
                assert np.allclose(after, final, rtol=0, atol=1e-12) and np.allclose(final[:, bare], base[:, bare], rtol=0, atol=slack)
            scores[method, f] = final
    assert all(a <= b for low, high in zip(fractions, fractions[1:]) for a, b in zip(labeled[low], labeled[high]))
    rows = []
    for j, name in enumerate(held_out):
        rows += [[name, pt.LABEL[method], *[banded(scores[method, f][:, j]) for f in fractions]] for method in DOSED]
        rows.append([name, pt.LABEL['frozen'], *[banded(base[:, j])] * len(fractions)])
    return rows, labeled, scores


def count_design(root, summary, study, dosed, still, labeled, scores, sources):
    """Count design on the task of its summary: the labels of the first share of the labeled prefix bins of the labels design at its last
    fraction enter the fit, with its normalization prior and prefix. Returns the table rows by method and share, the shares, the labeled
    bins by share and the largest deviation of the score matrices at the full share from the labels design.

    dosed, still, labeled and scores are the labels-design records, the Frozen streams, the labeled bins and the scores of by_session.
    """
    (task, node), = summary['tasks'].items()
    shares, seeds, last = summary['shares'], summary['seeds'], max(labeled)
    names, k = still[0]['names'], still[0]['held_in']
    assert summary['complete'] and summary['metric'] == 'acc_held_out' and node['validation']['passed']
    assert seeds == [r['seed'] for r in still] and node['sessions'] == names[k:] and node['labeled_prefix_bins'] == labeled[last]
    assert list(node['methods']) == DOSED and shares == sorted(shares) and shares[-1] == 1 and set(shares) <= set(SHARE)
    rows, bins, worst = [], {}, 0.0
    for method in DOSED:
        for share, cell in zip(shares, node['methods'][method]):
            final = []
            for seed, entry in zip(seeds, dosed[method]):
                rel = f'stream/{task}/{method}_c{share}_s{seed}.json'
                assert pt.sha(root / rel) == summary['records_sha256'][rel], f'Count summary does not describe {rel}'
                r = read(root / rel, sources)
                assert [r[key] for key in ['task', 'method', 'seed', 'design', 'share']] == [task, method, seed, 'label_count', share]
                assert (r['names'], r['held_in']) == (names, k) and [p['name'] for p in r['labeled']] == names[k:]
                assert [p['labeled_prefix_bins'] for p in r['labeled']] == labeled[last]
                # The labels of the first share of the labeled prefix bins enter the fit, the same for every method and seed.
                found = [p['bins'] for p in r['labeled']]
                assert bins.setdefault(share, found) == found == [round(share * n) for n in labeled[last]]
                final.append(own(r)[1])
                assert math.isclose(r['summary']['acc_held_out'], final[-1].mean(), abs_tol=1e-12)
                if share == 1:
                    check, rel = r['labels_design'], f'stream/labels/{task}/{method}_p{last:g}_s{seed}.json'
                    assert entry['seed'] == seed and check['source'].endswith(f'/{rel}') and check['sha256'] == entry['stream_records_sha256'][rel]
                    assert check['max_abs_difference'] <= check['tolerance']
                    worst = max(worst, check['max_abs_difference'])
            final = np.array(final)
            if share == 1:
                stored = node['validation']['methods'][method]
                assert stored['seeds'] == seeds and stored['max_abs_difference'] <= stored['tolerance']
                assert np.allclose(final, scores[method, last], rtol=0, atol=stored['tolerance'])
            assert (cell['share'], cell['seeds'], cell['labeled']) == (share, seeds, bins[share])
            assert math.isclose(cell['mean'], final.mean(), abs_tol=1e-12) and math.isclose(cell['half_width'], half_width(final.mean(1)), abs_tol=1e-12)
            assert np.allclose(cell['sessions'], final.mean(0), rtol=0, atol=1e-12)
            rows.append([pt.LABEL[method], f'{share * last:g}', banded(final.mean(1)), *[num(v, 3) for v in final.mean(0)]])
    assert worst == max(m['max_abs_difference'] for m in node['validation']['methods'].values())
    base, frozen = np.array([own(r)[1] for r in still]), node['frozen']
    for seed in seeds:
        rel = f'stream/{task}/full/frozen_s{seed}.json'
        key, = [key for key in frozen['sources_sha256'] if key.endswith(f'/{rel}')]
        assert frozen['sources_sha256'][key] == pt.sha(study / rel)
    assert math.isclose(frozen['mean'], base.mean(), abs_tol=1e-12) and math.isclose(frozen['half_width'], half_width(base.mean(1)), abs_tol=1e-12)
    assert frozen['seeds'] == seeds and np.allclose(frozen['sessions'], base.mean(0), rtol=0, atol=1e-12)
    rows = [['Labeled bins', f'{share * last:g}', '', *[count(b) for b in bins[share]]] for share in shares] + rows
    return rows + [[pt.LABEL['frozen'], '', banded(base.mean(1)), *[num(v, 3) for v in base.mean(0)]]], shares, bins, worst


def label_dose(plots=None, folder=None, root=DOSE, study=STUDY, counting=COUNT):
    """Label-dose tables of both designs and of the count design, and the duration figure, which is drawn when plots and folder are given."""
    sources = []
    summary, tally = read(root / 'summary.json', sources), read(counting / 'summary.json', sources)
    seeds, designs = summary['seeds'], summary['designs']
    assert summary['complete'] and summary['metric'] == 'acc_held_out' and set(designs) == {'labels', 'duration'}
    fractions = [c['fraction'] for c in designs['labels'][pt.TASKS[0]][DOSED[0]]]
    still = {task: [read(study / 'stream' / task / 'full' / f'frozen_s{seed}.json', sources) for seed in seeds] for task in pt.TASKS}
    frozen = {task: [r['summary']['acc_held_out'] for r in still[task]] for task in pt.TASKS}
    scores, dosed, rows = {}, {}, dict(labels=[], duration=[], shift=[])
    for design in ['labels', 'duration']:
        for task in pt.TASKS:
            names = sorted(f'{method}_s{seed}.json' for method in DOSED for seed in seeds)
            assert list(designs[design][task]) == DOSED and sorted(p.name for p in (root / design / task).glob('*.json')) == names
            for method in DOSED:
                runs, cells = [read(root / design / task / f'{method}_s{seed}.json', sources) for seed in seeds], designs[design][task][method]
                assert [(r['task'], r['method'], r['seed'], r['dose']) for r in runs] == [(task, method, seed, fractions) for seed in seeds]
                assert [(c['fraction'], c['seeds']) for c in cells] == [(f, seeds) for f in fractions]
                for r in runs:
                    # The entry at the last fraction repeats the main run of the same seed.
                    check = r.get('main_stream') or r['main_summary']
                    assert check['max_abs_difference'] <= check['tolerance'], (design, task, method, r['seed'])
                for i, c in enumerate(cells):
                    x = scores[design, task, method, c['fraction']] = np.array([r['acc_held_out'][i] for r in runs])
                    assert math.isclose(c['mean'], x.mean(), abs_tol=1e-12) and math.isclose(c['half_width'], half_width(x), abs_tol=1e-12)
                dosed[design, task, method] = runs
                rows[design].append([task.upper(), pt.LABEL[method], *[f"{num(c['mean'], 3)} ({num(c['half_width'], 3)})" for c in cells],
                                     banded(scores[design, task, method, fractions[-1]] - scores[design, task, method, fractions[0]])])
            rows[design].append([task.upper(), pt.LABEL['frozen'],
                                 *[banded(frozen[task]) if design == 'labels' or f == fractions[-1] else '' for f in fractions], ''])
    for task in pt.TASKS:
        for method in DOSED:
            rows['shift'].append([task.upper(), pt.LABEL[method],
                                  *[banded(scores['labels', task, method, f] - scores['duration', task, method, f]) for f in fractions[:-1]]])
    sessions, rows['labeled'], (counted, ) = {}, [], tally['tasks']
    for task in pt.TASKS:
        records, (names, k) = {m: dosed['labels', task, m] for m in DOSED}, [still[task][0][key] for key in ['names', 'held_in']]
        sessions[task], labeled, found = by_session(root, task, records, still[task], fractions, sources)
        rows['labeled'] += [[task.upper(), name, *[count(labeled[f][j]) for f in fractions]] for j, name in enumerate(names[k:])]
        if task == counted:
            rows['count'], shares, bins, worst = count_design(counting, tally, study, records, still[task], labeled, found, sources)
    kept = [method for method in DOSED if method in pt.GROUPS[2][1]]
    assert all(NAMES[task] == NAMES['m2'] for task in DATED) and kept and counted in DATED
    if plots is not None:
        plots.f7_dose(study, folder, root=root / 'duration', methods=DOSED, xlabel='Prefix fraction of session')
        for suffix in ['.pdf', '.png']:
            (folder / f'f7_dose{suffix}').replace(folder / f's4_dose_duration{suffix}')
    n, heads, last = len(seeds), [f'{f:g}' for f in fractions], f'{fractions[-1]:g}'
    cell = rf'Cells give the mean over {n} seeds with the 95\% $t$ half-width in parentheses.'
    drop = f'The last column is the paired difference between the fractions {last} and {heads[0]}.'
    each = len(DOSED) + 1
    bare = [f'the {row[0]} session {row[1]} at the fraction {head}' for row in rows['labeled'] for head, found in zip(heads, row[2:]) if found == '0']
    spare = (f' A session without labeled bins is decoded with the pretrained readout by the {len(kept)} session-tagged methods, which is the '
             f'case for {listed(bare)}.' if bare else '')
    figure, caption = article_figure('fig:dose', counted, sources)
    assert all(SHARE[share] in caption for share in shares[:-1]) and 'labeled prefix bins' in caption
    parts, spots = [SHARE[share] for share in shares], [f'{share * fractions[-1]:g}' for share in shares]
    counts = (f'On {counted.upper()}, {figure} of the article shows a count design. It keeps the normalization prior and the prefix of the '
              f"labels design at the fraction {last} and restricts the labels to {', '.join(parts[:-1])}, or {parts[-1]} of the labeled prefix "
              f'bins of each held-out session, which are {listed([count(round(np.mean(bins[share]))) for share in shares])} bins per session on '
              f'average. The article places these settings at the fractions {listed(spots)}. With all labeled prefix bins, the count design '
              f'reproduces the labels design at the fraction {last}, with a largest absolute difference of '
              f"{power(worst, 2) if worst else '0'} between their score matrices. The last table gives the count design, and the "
              f'labels-design tables above give the dose on {counted.upper()} by time.')
    tables = [tex_table(Tex(f'Labels design on the {len(sessions[task]) // each} held-out sessions of {task.upper()}: R-squared of each '
                            'session on its test suffix at the end of the stream, by fraction of the session whose labels enter the fit. '
                            f'{cell} For the {len(kept)} session-tagged methods these are also the scores immediately after the update on '
                            'the session. Frozen is the pretrained readout in the main runs with the same seeds. Sessions are named by '
                            'their recording dates.'),
                        ['Session', 'Method', *heads], sessions[task], block=each) for task in DATED[::-1]]
    lines = [r'\clearpage\section{Data dose}',
             f'This section varies the labeled data of each held-out session over the fractions {listed(heads)} of the session, in two '
             'designs. In the labels design, the labels of the first fraction of the session enter the fit, and the normalization prior '
             'uses the half-session inputs of the main runs. In the duration design, the prefix itself is shortened, which also shortens '
             'the inputs that set the prior. Both designs score the test suffix of the main runs, so the scored bins are fixed. At the '
             f'fraction {last}, both designs are the setting of the main runs. The labels design is the data-dose analysis of the article on '
             f'{listed([t.upper() for t in pt.TASKS if t != counted])}. The methods are {listed([esc(pt.LABEL[m]) for m in DOSED])}. The first '
             'two tables give the held-out $R^2$ of a task, which is the mean over its held-out sessions at the end of the stream, and the '
             'third table gives its difference between the designs. The tables that follow give the labels design for each held-out session '
             f'of {listed([t.upper() for t in DATED[::-1]])} at the end of the stream, and the next table gives the labeled bins of every '
             f'held-out session at each fraction.{spare}',
             tex_table(Tex(f'Labels design: held-out R-squared by fraction of the session whose labels enter the fit. {cell} {drop} Frozen is '
                           'the pretrained readout in the main runs with the same seeds. It uses no labels, so one value applies to every '
                           'fraction.'),
                       ['Task', 'Method', *heads, f'{last} minus {heads[0]}'], rows['labels']),
             tex_table(Tex(f'Duration design: held-out R-squared by fraction of the session that forms the prefix. {cell} {drop} Frozen is '
                           f'the pretrained readout in the main runs with the same seeds, whose prefix is the fraction {last}.'),
                       ['Task', 'Method', *heads, f'{last} minus {heads[0]}'], rows['duration']),
             tex_table(Tex('Labels design minus duration design: paired difference in held-out R-squared at the fractions below '
                           f'{last}, for the {len(DOSED)} methods. {cell}'),
                       ['Task', 'Method', *heads[:-1]], rows['shift']),
             *tables,
             tex_table('Labels design: number of labeled bins of every held-out session that enter the fit, by fraction of the session. '
                       'They are the evaluation-mask bins within the first fraction of the session and are the same for every method and '
                       f"seed. {naming(still['h1'][0]['names'])}",
                       ['Task', 'Session', *heads], rows['labeled']),
             counts,
             rf"\Needspace{{{len(rows['count']) + 10}\baselineskip}}" + tex_table(Tex(f'Count design on {counted.upper()}: R-squared at the end of the stream when the labels of '
                           f"{', '.join(parts[:-1])}, or {parts[-1]} of the labeled prefix bins of each held-out session enter the fit, with "
                           f'the normalization prior and the prefix of the labels design at the fraction {last}. Fraction places a setting as in '
                           f'{figure} of the article. Held-out R-squared is the mean over {n} seeds with the 95\\% $t$ half-width in '
                           'parentheses, and each session column gives the seed mean of that session. The rows Labeled bins give the labeled '
                           'bins of each session that enter the fit, the same for every method and seed. Frozen is the pretrained readout in the '
                           'main runs with the same seeds. Sessions are named by their recording dates.'),
                       ['Method', 'Fraction', 'Held-out R-squared', *named(counted, tally['tasks'][counted]['sessions'])], rows['count']),
             r'\begin{figure}[!ht]\centering\includegraphics[width=\textwidth]{figures/s4_dose_duration.pdf}',
             r'\caption{Held-out $R^2$ in the duration design against the prefix fraction of the session for (a) H1, (b) M1, and (c) M2. '
             r'Filled markers are session-tagged methods and open markers are untagged methods. '
             rf'Lines are means over {n} seeds, and bands are 95\% $t$ intervals. The scored suffix is fixed. The y-axis ranges differ per '
             r'task.}\end{figure}']
    return lines, sources


def duplicates(root=OVERLAP, study=STUDY):
    sources = []
    counts, rerun = read(root / 'h1_count.json', sources), read(root / 'h1_exclude.json', sources)
    total, name, sides, table = counts['total'], rerun['session'], ['with_duplicates', 'without_duplicates'], rerun['methods']
    keys, files = ['duplicated', 'pretraining', 'gap', 'test', 'scored_test', 'scored_bins'], [f for s in counts['sessions'] for f in s['files']]
    hit, = [s for s in counts['sessions'] if s['scored_test']]
    held_in = [s['session'] for s in counts['sessions']]
    place, note = ORDINAL[held_in.index(name)], naming(held_in, dated=False)
    assert counts['task'] == rerun['task'] == 'h1' and rerun['complete'] and rerun['seeds'] == pt.SEEDS and set(table) == set(pt.MAIN)
    assert all(f['bins'] == f['duplicated'] for f in files) and all(total[k] == sum(s[k] for s in counts['sessions']) for k in keys)
    assert total['duplicated'] == sum(f['bins'] for f in files) == sum(total[k] for k in keys[1:4]) and total['test'] == total['scored_test']
    assert hit['session'] == name and hit['scored_test'] == rerun['excluded_bins'] == len(rerun['excluded_index'])
    assert rerun['scored_bins'] == dict(zip(sides, [hit['scored_bins'], hit['scored_bins'] - hit['scored_test']]))
    assert all(math.isclose(part['share'], part['scored_test'] / part['scored_bins'], abs_tol=1e-12) for part in [hit, total])
    located = [[s['session'], *[count(s[k]) for k in keys]] for s in counts['sessions']] + [['Total', *[count(total[k]) for k in keys]]]
    rows, checks = [], ['max_abs_deviation', 'max_abs_deviation_column']
    for method in pt.MAIN:
        m, paths = table[method], [root / 'exclude' / f'{method}_s{seed}.json' for seed in pt.SEEDS]
        assert all(pt.sha(p) == rerun['records_sha256'][f'exclude/{p.name}'] for p in paths), f'Summary does not describe {method}'
        runs = [read(p, sources) for p in paths]
        stored = [read(study / 'stream' / 'h1' / 'full' / f'{method}_s{seed}.json', sources) for seed in pt.SEEDS]
        assert all(r['names'][:r['held_in']] == held_in for r in stored)
        assert m['seeds'] == pt.SEEDS and all(m[k] <= m['tolerance'] for k in checks)
        assert abs(m['acc'][sides[0]] - np.mean([r['summary']['acc'] for r in stored])) <= m['tolerance']
        cells = []
        for key, value in [('acc', lambda r, side: r['acc'][side]), ('column_final', lambda r, side: r['column'][side][-1])]:
            x = np.array([[value(r, side) for side in sides] for r in runs])
            assert np.allclose([m[key][side] for side in sides], x.mean(0), rtol=0, atol=1e-12)
            assert math.isclose(m[key]['mean_difference'], (x[:, 1] - x[:, 0]).mean(), abs_tol=1e-12)
            cells += [*[num(m[key][side]) for side in sides], num(m[key]['mean_difference'])]
        rows.append([pt.LABEL[method], *cells])
    worst, tagged = max(rerun[k] for k in checks), pt.GROUPS[2][1]
    # Smallest bound with 3 decimals on the change in ACC of every method.
    largest = math.ceil(1000 * max(abs(m['acc']['mean_difference']) for m in table.values()) - 1e-9) / 1000
    assert worst == max(m[k] for m in table.values() for k in checks)
    assert len({tuple(sorted(pt.MAIN, key=lambda method: -table[method]['acc'][side])) for side in sides}) == 1
    assert all(abs(table[method]['column_final'][side] - table['frozen']['column_final'][side]) <= 1e-6 for method in tagged for side in sides)
    removed, methods, held = count(hit['scored_test']), len(pt.MAIN), f'the {place} held-in session (file name {name})'
    lines = [r'\clearpage\section{Duplicate minival bins in the H1 stream}',
             f"The {len(files)} held-in files of the H1 minival split hold {count(total['duplicated'])} bins, and every bin duplicates a "
             f"calibration bin in timestamp and kinematics. All of these bins lie in the {len(counts['sessions'])} held-in sessions, and the "
             f"held-out sessions contain none. Under the split of the held-in sessions, {count(total['pretraining'])} of the duplicated "
             f"bins lie in pretraining portions, {count(total['gap'])} in a gap, and {count(total['test'])} in a test segment. All "
             f"{removed} bins of the test segment are scored, and all lie in {held}, where they are "
             rf"{100 * hit['share']:.1f}\% of the {count(hit['scored_bins'])} scored bins. They are {100 * total['share']:.2f}\% of the "
             f"{count(total['scored_bins'])} scored bins of all held-in test segments. {note} "
             f'The first table locates the duplicated bins by session. For the second table, every stream is repeated with the {removed} '
             f'bins removed from the scored bins of {name}, and {name} is scored with and without them at every evaluation. With the bins, '
             'the scores reproduce the stored stream records: the largest absolute deviation over all methods, seeds, and entries of the '
             f"score matrices is {power(worst, 2) if worst else '0'}. Without the bins, the ACC of a method changes by at most "
             f'{num(largest, 3)}, and the order of the {methods} methods by ACC is the same.',
             tex_table('Duplicated minival bins in the held-in sessions of H1. Duplicated is the number of minival bins that duplicate a '
                       'calibration bin of the session. Pretraining, Gap, and Test give their numbers in the pretraining portion, in the '
                       'gap, and in the test segment of the session. Scored is the number in the evaluation mask of the test segment, and '
                       'All scored is the number of all bins in that mask.',
                       ['Session', 'Duplicated', 'Pretraining', 'Gap', 'Test', 'Scored', 'All scored'], located),
             tex_table(f'H1 stream ACC and R-squared of {held} at the end of the stream with and without the {removed} duplicated bins, '
                       f'means over {N} seeds, for the {methods} shared-backbone methods. Each difference is the mean over seeds of the score '
                       f'without the bins minus the score with them. Frozen and the {len(tagged)} session-tagged methods predict held-in '
                       f'sessions with the pretrained readout and share the {name} score.',
                       ['Method', 'ACC with', 'ACC without', 'ACC difference', f'{name} with', f'{name} without', f'{name} difference'], rows)]
    return lines, sources


def study_statistics():
    """Statistics module of the study, whose paired tests the primary tables report."""
    spec = importlib.util.spec_from_file_location('study_statistics', pt.ROOT / 'mjcs/code/stats.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def two_way(first, second, task, draws=10000):
    """Paired two-way 95% bootstrap interval of the ACC difference of two methods, with the draws of feature_controls.aggregate.

    first and second hold the records of the two methods by seed. Seeds and sessions are resampled, and the numbers of held-in and held-out
    sessions are kept.
    """
    gap = np.array([r['R'][-1] for r in first]) - np.array([r['R'][-1] for r in second])
    n, k = len(second), second[0]['held_in']
    rng = np.random.default_rng(20261023 + pt.TASKS.index(task))
    seeds = rng.integers(0, n, (draws, n))
    held_in = rng.integers(0, k, (draws, k))
    held_out = k + rng.integers(0, gap.shape[1] - k, (draws, gap.shape[1] - k))
    return np.quantile(gap[seeds[:, :, None], np.concatenate([held_in, held_out], 1)[:, None, :]].mean((1, 2)), [0.025, 0.975])


def signed(value, digits=3):
    """Fixed decimals that keep the sign of a negative value which rounds to zero."""
    text = num(value, digits)
    return '-' + text if value < 0 and float(text) == 0 else text


def ends(entry):
    """Hyperparameters of a selection whose value is the smallest or the largest that its search evaluated, with that side."""
    rows, out = entry['stage1'] + entry.get('stage2', []), {}
    for key, value in entry['selected']['config'].items():
        tried = [] if isinstance(value, str) else sorted({r['config'][key] for r in rows})
        if len(tried) > 1 and value in (tried[0], tried[-1]):
            out[key] = 'smallest' if value == tried[0] else 'largest'
    return out


def setting(config, keys, marked=(), form=FORM):
    """Cells of a configuration for the stated hyperparameters. A marked value lies at an end of the values that its search evaluated."""
    return [Tex(f"{form[key](config[key])}{MARK if key in marked else ''}") if key in config else '' for key in keys]


def matched(study=STUDY, endpoint_path=ENDPOINT, root=MATCHED):
    """Duration-matched selection: its selections and, under both selections, outer results, bounds, paired tests, controls and sessions."""
    sources = []
    plan, summary, provenance = [read(root / f'{name}.json', sources) for name in ['plan', 'summary', 'provenance']]
    endpoint, cost = read(endpoint_path, sources), read(COST, sources)
    alpha, margins = endpoint['protocol']['alpha'], endpoint['protocol']['margins']
    family, level, tasks = len(pt.TASKS) * len(pt.REFERENCES), f'{100 * (1 - alpha):g}', listed([t.upper() for t in pt.TASKS])
    assert summary['complete'] and provenance['complete'] and summary['plan_sha256'] == plan['sha256'] and set(summary['tasks']) == set(pt.TASKS)
    assert summary['seeds'] == plan['outer_seeds'] == endpoint['protocol']['seeds'] == cost['seeds'] == pt.SEEDS
    described = {row['output']: row['output_sha256'] for row in provenance['records'] + provenance['controls']}

    def record(path):
        """Record of the duration-matched study, checked against its provenance."""
        assert pt.sha(path) == described[path.relative_to(root).as_posix()], f'Provenance does not describe {path}'
        return read(path, sources)

    windowed, prefixes, pseudo = [], [], set()
    for task in pt.TASKS:
        design, placed = plan['tasks'][task], {}
        bins, length = sorted(design['held_out_bins']), design['length']
        # The window length is the median bin count of the held-out sessions, with a half rounded up.
        assert length == math.floor((bins[(len(bins) - 1) // 2] + bins[len(bins) // 2]) / 2 + 0.5)
        for cut in design['slices']:
            placed.setdefault(cut['session'], []).append(cut)
            assert cut['shift'] == 0 and cut['suffix_start'] - cut['prefix'] == plan['gap']
        for cuts in placed.values():
            # The windows lie at the start, in the middle and at the end of the pretraining portion.
            whole, = {cut['bins'] for cut in cuts}
            assert [cut['window'] for cut in cuts] == plan['windows'] and [cut['start'] for cut in cuts] == [0, (whole - length) // 2, whole - length]
        prefix, = {cut['prefix'] for cut in design['slices']}
        assert prefix == round(length * plan['prefix'])
        windowed.append(count(length))
        prefixes.append(count(prefix))
        pseudo.add(len(placed))
    pseudo, = pseudo
    windows, development = len(plan['windows']), len(plan['dev_seeds'])

    selection = {task: record(root / 'selection' / f'{task}.json') for task in pt.TASKS}
    assert all(sel['complete'] and sel['plan_sha256'] == plan['sha256'] for sel in selection.values())
    tuned, flagged = pt.MAIN[1:], {}
    for task in pt.TASKS:
        sel, first, node = selection[task], read(study / 'selection' / f'{task}.json', sources), summary['tasks'][task]
        for method, grid in plan['grids'].items():
            # A method is searched on the grid of its primary search, and a follower at the stage-1 winner of its parent.
            follow = plan['follows'].get(method, {})
            tried = [{key: value for key, value in r.items() if key not in ['kind', 'acc', *follow.get('keys', [])]}
                     for r in first['log'] if r['kind'] == method]
            assert tried == grid or method not in pt.MAIN
            if follow:
                parent = sel['methods'][follow['parent']]
                winner, = [r['config'] for r in parent['stage1'] if r['id'] == parent['stage1_winner']]
                assert all(r['config'][key] == winner[key] for r in sel['methods'][method]['stage1'] for key in follow['keys'])
        code = {key: first['hdc'][key] for key in plan['follows']['hdc_zero']['keys']}
        kept = dict(first['gradient'], hdc=first['hdc'], hdc_bound=first['hdc'], closed_linear=first['linear'], closed_zero=first['closed_zero'],
                    hdc_zero={**code, **first['hdc_zero']}, hdc_shared={**code, **first['hdc_shared']})
        assert sorted(kept) == sorted(tuned) and all(node[method]['primary']['config'] == kept[method] for method in tuned)

    def chosen(task, method, keys, form=FORM):
        """Row of a selection table: both configurations, then the inner ACC, the inner gain and its standard error where they exist."""
        sel, node = selection[task], summary['tasks'][task][method]
        first, second, entry = node['primary']['config'], node['matched']['config'], sel['methods'].get(method)
        assert node['changed'] == sel['changed'][method] == (first != second)
        marked, tail = {}, ['', '', '']
        if entry:
            rows, pick = entry['stage1'] + entry.get('stage2', []), entry['selected']
            last, cells = entry.get('stage2', entry['stage1']), sel['cells']['wf' if method in WF else 'seeded']
            assert pick['config'] == second and entry['primary'] == first and len(entry['stage1']) == len(plan['grids'][method])
            assert all(grid.items() <= r['config'].items() for grid, r in zip(plan['grids'][method], entry['stage1']))
            # The selection is the first maximum of the mean inner ACC in the order of the candidates.
            assert pick['id'] == max((r for r in last if r['valid']), key=lambda r: r['mean'])['id']
            assert all(len(r['cells']) == len(cells) for r in rows) and math.isclose(pick['mean'], np.mean(pick['cells']), abs_tol=1e-12)
            assert math.isclose(pick['se'], np.std(pick['cells'], ddof=1) / math.sqrt(len(cells)), abs_tol=1e-12)
            marked = flagged[task, method] = ends(entry)
            tail[0] = num(pick['mean'], 3)
            base = [r['cells'] for r in rows if r['config'] == first]
            if base:
                # Every evaluation of the primary configuration gives the same scores, cell by cell.
                assert all(c == base[0] for c in base)
                gap = np.subtract(pick['cells'], base[0])
                tail[1:] = [num(gap.mean()), num(gap.std(ddof=1) / math.sqrt(len(gap)))]
        label = CONTROLS[method] if method in CONTROLS else pt.LABEL[method]
        return [task.upper(), label, *setting(first, keys, form=form), *setting(second, keys, marked, form), *tail]

    heads = dict(lr='Learning rate', epochs='Epochs', ewc=Tex(r'$\lambda_{\mathrm{EWC}}$'), source='Input', dimension=Tex('$D$'),
                 scale=Tex(r'$\sigma$'), lam=Tex(r'$\lambda$'))
    tail, sides = ['Inner ACC', 'Inner gain', 'SE'], [f'{label} selection' for label in SIDES.values()]
    mark = 'An asterisk marks a selected value that is the smallest or the largest value evaluated for its hyperparameter.'
    inner = (f'Inner ACC is the mean inner ACC of the duration-matched configuration over the {development} development seeds and the '
             f'{windows} windows. Inner gain is this value minus that of the primary configuration on the same {development * windows} '
             'seed-by-window streams, and SE is the standard deviation of the paired differences divided by the root of their number. Both '
             f'are given where the primary configuration is among the configurations that the duration-matched search evaluated. {mark}')
    followers = [m for m in pt.CLOSED if plan['follows'].get(m, {}).get('parent') == 'hdc']
    codeless = [m for m in pt.CLOSED if 'dimension' not in summary['tasks'][pt.TASKS[0]][m]['matched']['config']]
    for task in pt.TASKS:
        node = summary['tasks'][task]
        assert 'hdc_bound' not in selection[task]['methods'] and all(node['hdc_bound'][side]['config'] == node['hdc'][side]['config']
                                                                     and node['relu_matched'][side]['config']['dimension']
                                                                     == node['hdc'][side]['config']['dimension'] for side in SIDES)
    tables = []
    for methods, keys, caption in [
            (pt.GRADIENT, ['lr', 'epochs', 'ewc'],
             Tex(f'Selections of the {len(pt.GRADIENT)} gradient methods under the primary selection and under the duration-matched '
                 rf'selection: learning rate, number of epochs, and EWC weight $\lambda_{{\mathrm{{EWC}}}}$. {inner}')),
            (pt.CLOSED, ['source', 'dimension', 'scale', 'lam'],
             Tex(f'Selections of the {len(pt.CLOSED)} closed-form methods under both selections. Input is the encoder input of the code, '
                 r'which is the penultimate activation $g_t$ or the feature $f_t$, $D$ is the code dimension, $\sigma$ is the code scale, '
                 rf'and $\lambda$ is the ridge penalty per 1,000 labeled bins. The code columns are empty for the {len(codeless)} methods '
                 'without a code. '
                 rf'{listed([esc(pt.LABEL[m]) for m in followers])} search $\lambda$ at the code of HDC, and HDC-bound takes the '
                 f'configuration of HDC without a search of its own. {inner}'))]:
        tables.append(tex_table(caption, ['Task', 'Method', *[heads[key] for key in keys] * 2, *tail],
                                [chosen(task, method, keys) for task in pt.TASKS for method in methods],
                                spans=[('', 2), (sides[0], len(keys)), (sides[1], len(keys)), ('', len(tail))], block=len(methods)))
    tables.append(tex_table(
        Tex(rf'Selections of the {len(CONTROLS)} feature controls and of the {len(WF)} Wiener filter (WF) references under both selections: '
            r'ridge penalty $\lambda$, with the inner ACC, the inner gain, and its standard error as in the preceding tables. Random ReLU '
            r'uses $2D$ expansion columns with the $D$ of HDC under the same selection. A WF reference has one deterministic run per '
            f'window, so its values are over the {windows} windows. {mark}'),
        ['Task', 'Method', Tex(rf'{SIDES["primary"]} $\lambda$'), Tex(rf'{SIDES["matched"]} $\lambda$'), *tail],
        ['Feature controls', *[chosen(task, kind, ['lam']) for task in pt.TASKS for kind in CONTROLS],
         'Wiener filter references', *[chosen(task, method, ['lam'], {**FORM, 'lam': power}) for task in pt.TASKS for method in WF]]))
    # HDC-bound takes the configuration of HDC and has no search of its own.
    searched = [m for m in tuned if m != 'hdc_bound']
    stay = [f'{esc(pt.LABEL[m])} on {task.upper()}' for task in pt.TASKS for m in searched if not summary['tasks'][task][m]['changed']]
    total, cases, moved = len(searched) * len(pt.TASKS), {}, []
    for name, group in [('feature controls', CONTROLS), ('WF references', WF)]:
        found = [f'{esc(CONTROLS[m] if m in CONTROLS else pt.LABEL[m])} on {task.upper()}' for task in pt.TASKS for m in group
                 if summary['tasks'][task][m]['changed']]
        moved.append(f'Among the {name}, {len(found)} of the {len(group) * len(pt.TASKS)} selections change'
                     + (f', which are {listed(found)}.' if 0 < len(found) < len(group) * len(pt.TASKS) else '.'))
    for task in pt.TASKS:
        for key, side in flagged[task, 'hdc'].items():
            cases.setdefault((key, summary['tasks'][task]['hdc']['matched']['config'][key], side), []).append(task.upper())
    cases = sorted(cases.items(), key=lambda case: (list(SYMBOL).index(case[0][0]), -case[0][1]))
    grid = [rf'${SYMBOL[key]}={FORM[key](value)}$ is the {side} value of its grid on {listed(found)}' for (key, value, side), found in cases]
    changes = (f'Of the {total} selections of the {len(searched)} searched methods on the {len(pt.TASKS)} tasks, {total - len(stay)} change'
               + (f', and the {len(stay)} that stay are {listed(stay)}. ' if stay else '. ') + 'HDC-bound takes the configuration of HDC. '
               + ' '.join(moved)
               + ' For a gradient method, the evaluated values of a hyperparameter include the boundary neighborhoods of the second search.'
               + (f' For HDC, {listed(grid)}.' if grid else ''))

    runs = {}
    for task in pt.TASKS:
        for method in pt.MAIN:
            first = [read(study / 'stream' / task / 'full' / f'{method}_s{seed}.json', sources) for seed in pt.SEEDS]
            second = [record(root / 'stream' / task / 'full' / f'{method}_s{seed}.json') for seed in pt.SEEDS]
            node = summary['tasks'][task][method]
            # A method with an unchanged selection keeps its primary records.
            assert node['changed'] or first == second
            for side, group in [('primary', first), ('matched', second)]:
                assert [(r['task'], r['method'], r['seed']) for r in group] == [(task, method, seed) for seed in pt.SEEDS]
                assert all(math.isclose(node[side][key], np.mean([r['summary'][key] for r in group]), abs_tol=1e-12) for key in summary['metrics'])
                assert side == 'primary' or not node['changed'] or all(node[side]['config'].items() <= r['config'].items() for r in group)
                runs[side, task, method] = group
            # The adaptation cost of the primary records is the cost of the section on computation.
            assert math.isclose(np.mean([r['summary']['adapt_macs'] for r in first]), cost['tasks'][task]['methods'][method]['adapt_macs'],
                                rel_tol=1e-12)

    def outer(side, task, method, key):
        return float(np.mean([r['summary'][key] for r in runs[side, task, method]]))

    def bound(task, first, ref, key):
        """Cells of a comparison under the duration-matched selection: mean difference, standard error, lower bound and tolerance met."""
        x = np.array([a['summary'][key] - b['summary'][key] for a, b in zip(runs['matched', task, first], runs['matched', task, ref])])
        low = pt.lower_bound(x, alpha, family)
        met = [m for m in margins if low > -m]
        # The printed bound must show the decision that the unrounded bound gives.
        assert all((low > -m) == (float(num(low)) > -m) for m in margins)
        return [num(x.mean()), num(x.std(ddof=1) / math.sqrt(N)), num(low), num(met[0], 2) if met else 'none']

    keys, groups = ['acc', 'plasticity', 'acc_held_out', 'bwt'], pt.GROUPS[:3]
    assert not groups[0][0] and sorted(m for _, methods in groups for m in methods) == sorted(pt.MAIN)
    for task in pt.TASKS:
        rows = []
        for label, methods in groups:
            rows += [label] if label else []
            rows += [[pt.LABEL[m], *[cell for side in SIDES for cell in [*[num(outer(side, task, m, key), 3) for key in keys],
                                                                         pt.gmacs(outer(side, task, m, 'adapt_macs') / 1e9)]]] for m in methods]
        tables.append(tex_table(
            f'{task.upper()}: outer results of the {len(pt.MAIN)} shared-backbone methods under the primary selection and under the '
            f'duration-matched selection, means over {N} seeds. ACC is the stream ACC, Plasticity is the mean R-squared of the held-out '
            'sessions immediately after the update on each, Held-out is the final held-out R-squared, BWT is the backward transfer, and '
            'GMACs is the adaptation cost per held-out session. Frozen has no selected hyperparameters, and a method with an unchanged '
            'selection has the same values under both selections.',
            ['Method', *['ACC', 'Plasticity', 'Held-out', 'BWT', 'GMACs'] * 2], rows, spans=[('', 1), (sides[0], 5), (sides[1], 5)]))
    tagged = [m for m in pt.REFERENCES if m in pt.STORED]
    compared, held = ['Task', 'Reference', 'Difference', 'SE', 'Lower bound', 'Tolerance met'], 'held_out_r2'
    for name, key in ENDPOINTS.items():
        tables.append(tex_table(
            f'{TITLE[name]} under the duration-matched selection: lower confidence bounds of HDC minus reference. Difference is the mean '
            f'over {N} seeds and SE is its standard error. Lower bound is the one-sided {level}% bound with Bonferroni adjustment over the '
            f'{family} comparisons of the table. Tolerance met is the smallest of {listed([num(m, 2) for m in margins])} that the bound '
            'meets.',
            compared, [[task.upper(), pt.LABEL[ref], *bound(task, 'hdc', ref, key)] for task in pt.TASKS for ref in pt.REFERENCES]))
    tables.append(tex_table(
        f'{TITLE[held]} under the duration-matched selection: lower confidence bounds of Frozen minus reference against the '
        'session-tagged references. The columns and the adjustment are those of the preceding table.',
        compared, [[task.upper(), pt.LABEL[ref], *bound(task, 'frozen', ref, ENDPOINTS[held])] for task in pt.TASKS for ref in tagged]))

    st, tests = study_statistics(), []
    for task in pt.TASKS:
        pairs = {(r['other'], r['metric']): r for r in st.paired({m: st.Cell(runs['matched', task, m]) for m in pt.MAIN})['rows']}
        hdc = {key: np.array([r['summary'][key] for r in runs['matched', task, 'hdc']]) for key in ['acc', 'bwt']}
        assert len(pairs) == 2 * (len(pt.MAIN) - 1) and not hdc['bwt'].any()
        for method in pt.MAIN:
            if method == 'hdc':
                continue
            a, b, bwt = pairs[method, 'acc'], pairs[method, 'bwt'], outer('matched', task, method, 'bwt')
            gap = hdc['acc'] - [r['summary']['acc'] for r in runs['matched', task, method]]
            assert math.isclose(a['mean_diff'], gap.mean(), abs_tol=1e-12) and math.isclose(b['mean_diff'], -bwt, abs_tol=1e-12)
            tests.append([task.upper(), pt.LABEL[method], num(gap.mean(), 3), int((gap > 0).sum()), prob(a['p_holm']), num(bwt, 3),
                          prob(b['p_holm'])])
    others = len(pt.MAIN) - 1
    tables.append(tex_table(
        Tex(f'Duration-matched selection: paired Wilcoxon tests of HDC against the other {others} shared-backbone methods over {N} seeds. '
            'ACC difference is HDC minus reference, and Positive seeds is the number of seeds in which it is positive. BWT is the backward '
            'transfer of the reference, and its test compares it with the BWT of HDC, which is 0 in every seed. The $p$ values are '
            f'Holm-adjusted over the {others} comparisons within each task and metric, and a difference of 0 in every seed receives $p=1$.'),
        ['Task', 'Reference', 'ACC difference', 'Positive seeds', Tex('Holm $p$'), 'BWT', Tex('BWT Holm $p$')], tests, block=others))

    rows = []
    for task in pt.TASKS:
        for kind, label in CONTROLS.items():
            group = [record(root / 'feature_controls' / 'outer' / task / f'{kind}_s{seed}.json') for seed in pt.SEEDS]
            node, hdc = summary['tasks'][task][kind]['matched'], runs['matched', task, 'hdc']
            assert [(r['task'], r['seed'], r['configuration']['kind']) for r in group] == [(task, seed, kind) for seed in pt.SEEDS]
            assert all(node['config'].items() <= r['configuration'].items() and (r['names'], r['held_in']) == (hdc[0]['names'], hdc[0]['held_in'])
                       for r in group)
            acc, held_out = [float(np.mean([r['summary'][key] for r in group])) for key in ['acc', 'acc_held_out']]
            assert math.isclose(node['acc'], acc, abs_tol=1e-12) and math.isclose(node['acc_held_out'], held_out, abs_tol=1e-12)
            rows.append([task.upper(), label, pt.plain(node['config']['lam']), num(acc, 3), num(held_out, 3),
                         signed(outer('matched', task, 'hdc', 'acc') - acc), '(' + ', '.join(signed(end) for end in two_way(hdc, group, task)) + ')'])
    zero = any('-' + num(0, 3) in cell for row in rows for cell in row[-2:])
    tables.append(tex_table(
        Tex(rf'Duration-matched selection: feature controls with the same frozen backbone, means over {N} seeds. The column $\lambda$ gives '
            r'the selected ridge penalty. HDC minus control is the difference in ACC, and the interval is its paired two-way 95\% bootstrap '
            'interval, which resamples seeds and sessions.' + (f' An end printed as -{num(0, 3)} is negative before rounding.' if zero else '')),
        ['Task', 'Control', Tex(r'$\lambda$'), 'ACC', 'Held-out R-squared', 'HDC minus control', '95% paired two-way interval'], rows))

    gains = []
    for task in pt.TASKS:
        for side, label in SIDES.items():
            hdc, linear = runs[side, task, 'hdc'], runs[side, task, 'closed_linear']
            gap = np.array([a['summary']['acc'] - b['summary']['acc'] for a, b in zip(hdc, linear)])
            gains.append([task.upper(), label, signed(gap.mean()), int((gap > 0).sum()),
                         '(' + ', '.join(signed(end) for end in two_way(hdc, linear, task)) + ')'])
    negative = any('-' + num(0, 3) in cell for row in gains for cell in row[-1:])

    names, k = runs['primary', TRACED, 'frozen'][0]['names'], runs['primary', TRACED, 'frozen'][0]['held_in']
    assert all((r['names'], r['held_in']) == (names, k) for side in SIDES for m in FITTED for r in runs[side, TRACED, m])
    final = {(side, m): np.mean([own(r)[1] for r in runs[side, TRACED, m]], 0) for side in SIDES for m in FITTED}
    held_out = named(TRACED, names)[k:]
    tables.append(tex_table(
        f'{TRACED.upper()} held-out sessions under both selections: R-squared of each session on its test suffix at the end of the stream, '
        f'means over {N} seeds. The last column is HDC minus Frozen. Sessions are named by their recording dates.',
        ['Session', 'Selection', *[pt.LABEL[m] for m in FITTED], 'HDC minus Frozen'],
        [[name, label, *[num(final[side, m][j], 3) for m in FITTED], num(final[side, 'hdc'][j] - final[side, 'frozen'][j], 3)]
         for j, name in enumerate(held_out) for side, label in SIDES.items()], block=len(SIDES)))

    # Session diagnostics of the fit stage under both selections, on the held-out sessions of the traced task.
    fits, r2 = {side: stage('fit', sources, folder, [TRACED])[TRACED] for side, folder in zip(SIDES, [DIAGNOSTICS, REFITTED])}, {}
    parts = ['Prefix', *[f'Third {i + 1}' for i in range(len(fits['primary'][0]['sessions'][held_out[0]]['third_bins']))]]
    for side, (fit, seeds, _) in fits.items():
        assert fit['held_out'] == held_out and fit['held_in'] == names[:k] and list(fit['methods']) == FITTED
        assert all({key: value for key, value in fit['configuration'][m].items() if key != 'kind'} == summary['tasks'][TRACED][m][side]['config']
                   for m in FITTED[1:])
        for m in FITTED:
            for j, name in enumerate(held_out):
                # The suffix scores of the diagnostics are the final scores of the stream records of the same seeds.
                suffix = [seed[m]['sessions'][name]['r2']['suffix'] for seed in seeds]
                assert np.allclose(suffix, [own(r)[1][j] for r in runs[side, TRACED, m]], rtol=0, atol=1e-6), (side, m, name)
                r2[side, m, name] = [mean(fit['methods'], seeds, m, 'sessions', name, 'r2', 'prefix'),
                                     *mean(fit['methods'], seeds, m, 'sessions', name, 'r2', 'thirds')]
    assert fits['primary'][0]['sessions'] == fits['matched'][0]['sessions']
    assert all(r2['primary', 'frozen', name] == r2['matched', 'frozen', name] for name in held_out)
    short = min(held_out, key=lambda name: fits['primary'][0]['sessions'][name]['prefix_bins'])
    lengths = sorted(fits['primary'][0]['sessions'][name]['prefix_bins'] for name in held_out)
    assert lengths[0] < lengths[1] and all(np.argmin(np.subtract(r2[side, 'hdc', short], r2[side, 'frozen', short])[1:]) == len(parts) - 2
                                           for side in SIDES)
    tables.append(tex_table(
        f'{TRACED.upper()} held-out sessions under both selections: R-squared on the labeled prefix bins (Prefix) and on consecutive thirds of '
        f'the scored suffix bins, means over {N} seeds, as in the section on session diagnostics. Frozen has no selected hyperparameters and '
        'has the same values under both selections. Sessions are named by their recording dates.',
        ['Session', 'Part', 'Selection', *[pt.LABEL[m] for m in FITTED]],
        [[name, part, label, *[num(r2[side, m, name][i], 3) for m in FITTED]] for name in held_out for i, part in enumerate(parts)
         for side, label in SIDES.items()], block=len(parts) * len(SIDES)))

    overhead, inputs = {side: [] for side in SIDES}, []
    for task in pt.TASKS:
        code, node = cost['tasks'][task]['code'], summary['tasks'][task]['hdc']
        # A correction has the penultimate activation, a constant and the 2D code entries as its inputs.
        width, = {s['d'] - 1 - 2 * node[side]['config']['dimension'] for side in SIDES for r in runs[side, task, 'hdc'] for s in r['solver_records']}
        assert code['inputs'] == width + cost['tasks'][task]['channels'] and code['outputs'] == cost['tasks'][task]['outputs']
        for side in SIDES:
            config = node[side]['config']
            n = dict(state=code['inputs'], penultimate=width)[config['source']]
            overhead[side].append(n * config['dimension'] + 2 * config['dimension'] * code['outputs'])
            inputs += [n] if side == 'matched' else []
        assert code['source'] == node['primary']['config']['source'] and overhead['primary'][-1] == code['total']
    decoding = (r'The code of HDC adds $n_vD+2Do$ MACs per bin to the decoder, where $n_v$ is the width of the encoder input and $o$ is the '
                f"number of outputs. Under the duration-matched selection this is {listed([count(v) for v in overhead['matched']])} MACs per "
                rf'bin on {tasks}, with $n_v$ of {listed(inputs)}, and under the primary selection it is '
                f"{listed([count(v) for v in overhead['primary']])}.")
    rate, last, gradient, totals, even = cost['bins_per_second'], cost['minutes'][-1], ['readout_tag', 'full_tag'], {}, {}
    for i, task in enumerate(pt.TASKS):
        base, adapt = cost['tasks'][task]['methods']['frozen']['decode_macs'], {m: outer('matched', task, m, 'adapt_macs') for m in ['hdc', *gradient]}
        assert all(cost['tasks'][task]['methods'][m]['decode_macs'] == base for m in gradient)
        for m, value in adapt.items():
            totals.setdefault(m, []).append(value + rate * 60 * last * (base + overhead['matched'][i] * (m == 'hdc')))
        for m in gradient:
            even.setdefault(m, []).append((adapt[m] - adapt['hdc']) / (rate * overhead['matched'][i]) if adapt[m] > adapt['hdc'] else None)
    # Under this selection HDC adapts with fewer MACs than FT-full-tag on every task and than FT-readout-tag on M1 only.
    assert None not in even['full_tag'] and [v is None for v in even['readout_tag']] == [True, False, True]

    def lasting(seconds):
        return f'{seconds:.0f}~s' if seconds < 600 else f'{seconds / 60:.0f}~min' if seconds < 3600 else f'{seconds / 3600:.1f}~h'

    decoding += (f" With {last}~min of decoding at {rate} bins per second, HDC totals {listed([pt.gmacs(v / 1e9) for v in totals['hdc']])} "
                 f"GMACs under the duration-matched selection, against {listed([pt.gmacs(v / 1e9) for v in totals['readout_tag']])} for "
                 f"FT-readout-tag and {listed([pt.gmacs(v / 1e9) for v in totals['full_tag']])} for FT-full-tag. The adaptation saving of "
                 f"HDC equals the decoding overhead of {lasting(even['readout_tag'][1])} against FT-readout-tag on M1 and of "
                 f"{listed([lasting(v) for v in even['full_tag']])} against FT-full-tag on {tasks}.")

    tables.append(tex_table(
        Tex(f'HDC minus Closed form in ACC under both selections, means over {N} seeds. Positive seeds is the number of seeds in which the '
            r'difference is positive, and the interval is its paired two-way 95\% bootstrap interval, which resamples seeds and sessions '
            'as for the feature controls.' + (f' An end printed as -{num(0, 3)} is negative before rounding.' if negative else '')),
        ['Task', 'Selection', 'HDC minus Closed form', 'Positive seeds', '95% paired two-way interval'], gains, block=len(SIDES)))
    assert len(tables) == 14

    lines = [r'\clearpage\section{Duration-matched selection}',
             'The duration-matched selection repeats the inner searches at the calibration duration of the outer evaluation. Each of the '
             f'last {pseudo} sessions of the inner stream, which take the place of held-out sessions in the inner search, is replaced by a '
             f'window of the median held-out session length, which is {listed(windowed)} bins on {tasks}. A window is split into prefix, gap, '
             'and suffix in the same way as a held-out session, with the normalization prior taken from the window prefix, and the window '
             f'prefixes hold {listed(prefixes)} bins. The window length is the only quantity taken from the held-out sessions. Windows at the '
             f'start, in the middle, and at the end of the pretraining portion of each of these sessions give {windows} inner streams. '
             'Selection maximizes the mean inner ACC over the '
             f'{development} development seeds and the {windows} windows, with the grids and rules of the primary selection. The plan of '
             'windows, grids, and rules was fixed after the outer evaluation of the primary selection and before any score of the duration-matched selection was read, and every selection record carries the hash of the plan. '
             f'Every method whose selection changes is rerun on the {N} outer seeds. The first three tables list the selections of the '
             'gradient methods, of the closed-form methods, and of the feature controls and Wiener filter (WF) references.',
             *tables[:3],
             changes,
             f'The next three tables give the outer results under both selections, one table per task. {decoding}',
             *tables[3:6],
             'The next three tables repeat the lower confidence bounds under the duration-matched selection, computed as in the section on '
             f'lower confidence bounds. The first two give HDC minus each of the {len(pt.REFERENCES)} references for stream ACC and for the '
             r'final held-out $R^2$, and the third gives Frozen in place of HDC against '
             f'{listed([esc(pt.LABEL[m]) for m in tagged])}, the session-tagged references.',
             *tables[6:9],
             f'The paired tests of HDC against the other {others} methods follow the procedure of the section on paired tests.',
             tables[9],
             'The feature controls are selected and evaluated under the duration-matched selection in the same way as the methods, and the '
             'table compares them with HDC at its duration-matched configuration.',
             tables[10],
             'The next table gives the contribution of the FHRR code under both selections: HDC minus Closed form in ACC, with a paired '
             'two-way interval computed as for the feature controls.',
             tables[13],
             f'The next table gives the {len(held_out)} held-out sessions of {TRACED.upper()} under both selections.',
             tables[11],
             rf'\Needspace{{{len(parts) * len(SIDES) + 10}\baselineskip}}The last table gives the $R^2$ of every {TRACED.upper()} held-out '
             'session on its labeled prefix bins and on consecutive thirds of its scored suffix under both selections, and on '
             f'{short}, the session with the shortest prefix, HDC minus Frozen is lowest in the final third under both selections.',
             tables[12]]
    return lines, sources


def latency_rows(paths, selection, resources):
    """Summary rows of the latency records, which are checked against the source identities included in the archive.

    As in publication/check_records.py, the checkpoint hash and the software versions of a record stay as measured.
    """
    mr, rows = session_timing.mr, []
    for path in paths:
        rec = json.loads(path.read_text())
        task, method, ms, warm = rec['task'], rec['method'], rec['bin_ms'], rec['warm_bins']
        shipped = dict(mr.included_identity(task, 'hdc', selection, resources), seed=101, timing_source_sha256=mr.fingerprint(session_timing.__file__),
                       data_manifest_sha256=mr.fingerprint(mr.ROOT / 'mjcs/results/provenance' / f'manifest_{task}.json'))
        del shipped['prefix_manifest_sha256']
        if method != 'hdc':
            shipped['configuration'] = None
        session_timing.check_context(rec, path)
        assert method in session_timing.PATHS and path.name == f"{rec['device']}_{task}_{method}.json", path
        assert all(rec.get(key) == value for key, value in shipped.items()), path
        assert type(warm) is int and 0 <= warm < len(ms) == rec['bins'] == rec['timed_bins'] + warm, path
        assert all(session_timing.number(v, True) for v in ms), path
        assert rec['median_ms'] == float(np.median(ms[warm:])) and rec['p95_ms'] == float(np.percentile(ms[warm:], 95)), path
        rows.append(dict({key: rec[key] for key in LATENCY_KEYS}, record_sha256=mr.fingerprint(path)))
    assert rows
    return rows


def timing(root=TIMING, resources=RESOURCES, selection=SELECTED):
    """Adaptation time, working memory and decoding latency of session_timing.py, validated against its raw records.

    resources holds the prefix manifests of the timed sessions, and selection the confirmed selections of the timed methods.
    """
    sources = []
    cost = read(COST, sources)
    validation, summary, latency = [read(root / f'{name}.json', sources) for name in ['validation_manifest', 'summary', 'latency_summary']]
    manifests = {task: read(resources / f'{task}_prefix_manifest.json', sources) for task in pt.TASKS}
    sources += [selection / f'{task}.json' for task in pt.TASKS]
    raw, calls = [[read(path, sources) for path in sorted((root / folder).glob('*.json'))] for folder in ['raw', 'latency']]
    threads = validation['threads']
    # The summaries are derived again from the raw records, whose inputs are checked first.
    assert session_timing.validate_recorded(validation['repeats'], selection, threads, root, resources) == summary
    assert latency_rows(sorted((root / 'latency').glob('*.json')), selection, resources) == latency
    groups, decoded = {(g['device'], g['task'], g['method']): g for g in summary}, {(r['device'], r['task'], r['method']): r for r in latency}
    assert len(groups) == len(summary) and set(groups) == {(d, t, m) for d, (_, methods) in DEVICES.items() for t in pt.TASKS for m in methods}
    assert len(decoded) == len(latency) == len(calls) and set(decoded) == {(d, t, p) for d in DEVICES for t in pt.TASKS for p in DECODERS}
    # Every session is measured first in 2 of the 2T processes of a task and method.
    (first, ), later = {s['first_runs'] for g in summary for s in g['sessions']}, {}
    assert first == 2 and all(g['repetitions'] == first * len(manifests[g['task']]) and g['complete_rotation'] for g in summary)
    assert len(raw) == sum(g['repetitions'] for g in summary)
    assert all([s['session'] for s in g['sessions']] == named(g['task'], [m['name'] for m in manifests[g['task']]]) for g in summary)
    for g in summary:
        later.setdefault(g['task'], set()).update(s['recurring_runs'] for s in g['sessions'])
    later = [value for task in pt.TASKS for value, in [later[task]]]
    environment, versions = [json.loads(value) for value, in [{json.dumps(r[key], sort_keys=True) for r in raw + calls}
                                                              for key in ['measurement_environment', 'software_versions']]]
    (gpu, ), (seed, ), (protocol, ), (calling, ) = [{r['gpu'] for r in raw + calls if r['device'] == 'cuda'}, {r['seed'] for r in raw + calls},
                                                    {r['protocol'] for r in raw}, {r['protocol'] for r in calls}]
    assert protocol == session_timing.PROTOCOL and calling == session_timing.LATENCY_PROTOCOL and gpu
    assert all(r['gpu'] is None for r in raw + calls if r['device'] == 'cpu') and {r['threads'] for r in raw + calls} == {threads}
    batch, order = map(int, re.search(r'two AdamW training steps on a model copy with a (\d+)-bin batch .* solve of order (\d+) ', protocol).groups())
    width, size = map(int, re.match(r'one (\d+) ms bin per call at batch size (\d+) on the scored suffix of the first held-out session', calling).groups())
    # A run decodes the first bins of the suffix, or the whole suffix where it is shorter, and its first calls are left out.
    (requested, warm), = {(r['bins_requested'], r['warm_bins']) for r in calls}
    runs = {r['task']: (r['bins'], r['timed_bins']) for r in latency}
    assert width == 1000 / cost['bins_per_second'] and all(runs[r['task']] == (r['bins'], r['timed_bins']) for r in latency)
    assert all(r['bins'] == min(requested, r['suffix_bins']) and r['timed_bins'] == r['bins'] - warm > 0 for r in calls)
    assert all({r['session'] for r in latency if r['task'] == task} == {manifests[task][0]['name']} for task in pt.TASKS)
    loads = {device: [rep['start'][0] for g in summary if g['device'] == device for rep in g['system_load_by_repetition']] for device in DEVICES}
    shown = dict(cpu_model=environment['cpu_model'], cpu_affinity=pinned(environment), gpu=gpu, torch=versions['torch'],
                 cuda_runtime=versions['cuda_runtime'], numpy=versions['numpy'], python=versions['python'], threads=threads)
    rows = [[PROPERTY[key], value] for key, value in shown.items()]
    rows += [[f'Load at start, {name} processes', f'minimum {num(min(loads[d]), 2)}, median {num(np.median(loads[d]), 2)}, maximum '
              f'{num(max(loads[d]), 2)}'] for d, (name, _) in DEVICES.items()]
    tables = [tex_table(Tex('Measurement environment of the timing records. Load is the system load average of the last 1~min at the start of '
                            f"a measurement process, with its minimum, median, and maximum over the {count(len(loads['cuda']))} GPU processes "
                            f"and the {count(len(loads['cpu']))} CPU processes."),
                        ['Property', 'Value'], rows, 'll')]
    keys, rows = ['first_s', 'recurring_s', *session_timing.STARTUP], []
    for device, (name, methods) in DEVICES.items():
        rows += [[name, task.upper(), SOLVED[m], *[num(groups[device, task, m][key], 3) for key in keys],
                  *[num(groups[device, task, m][key] / 2 ** 20, 1) for key in ['max_peak_bytes', 'max_increment_bytes']]]
                 for task in pt.TASKS for m in methods]
    tables.append(tex_table(
        f"Adaptation time and working memory at seed {seed}, for {len(DEVICES['cuda'][1])} methods on the GPU and "
        f"{len(DEVICES['cpu'][1])} on the CPU. First is the first-update time and Recurring the recurring time. The start-up columns give the "
        'median over the processes of a task and method: Forward is the first forward pass of the start-up pass, Gradient is that pass with '
        'the two AdamW steps, and Solver is the FHRR encoding, the Gram product, the Cholesky factorization, and the solve. Peak is the largest '
        'peak memory, allocated GPU memory on the GPU and resident process memory on the CPU, and Increment is its largest increase over the '
        'memory before the update. HDC uses the smaller of the two factorizations, and HDC (feature-space solve) solves in the feature space, '
        'as in the stream records.',
        ['Device', 'Task', 'Method', 'First', 'Recurring', 'Forward', 'Gradient', 'Solver', 'Peak', 'Increment'], rows,
        spans=[('', 3), ('Adaptation (s)', 2), ('Start-up (s)', 3), ('Memory (MiB)', 2)]))
    rows = [[name, task.upper(), s['name'], label, *[num(groups[device, task, m]['sessions'][i][key], 3) if m in methods else ''
                                                     for m in session_timing.METHODS]]
            for device, (name, methods) in DEVICES.items() for task in pt.TASKS for i, s in enumerate(manifests[task])
            for key, label in [('first_s', 'First'), ('recurring_s', 'Recurring')]]
    tables.append(tex_table(
        f'Adaptation time of every held-out session, in seconds. First is the mean over the {first} processes that measure the session first, '
        f'and Recurring is the median over the {listed(later)} processes on {listed([t.upper() for t in pt.TASKS])} that measure it in a later '
        'position. Sessions are named as in the section on session diagnostics.',
        ['Device', 'Task', 'Session', 'Time', *[SOLVED[m] for m in session_timing.METHODS]], rows, block=2))
    shorter = ', or the whole suffix where it is shorter' if any(bins < requested for bins, _ in runs.values()) else ''
    tables.append(tex_table(
        Tex(f'Decoding latency per {width}~ms bin: median and 95th percentile of the time of one call in ms. A run decodes the first '
            f'{count(requested)} bins of the scored test suffix of the session{shorter}, and the statistics use the calls after the first '
            f'{count(warm)}, which are {listed([count(runs[t][1]) for t in pt.TASKS])} calls on {listed([t.upper() for t in pt.TASKS])}. '
            'Pretrained readout is the decoder without a correction, and HDC adds the code and the correction fitted on the prefix of the '
            'session.'),
        ['Task', 'Session', 'Decoder', 'Median', '95th percentile', 'Median', '95th percentile'],
        [[task.upper(), manifests[task][0]['name'], label, *[num(decoded[d, task, path][key], 3) for d in DEVICES for key in ['median_ms', 'p95_ms']]]
         for task in pt.TASKS for path, label in DECODERS.items()], spans=[('', 3), ('GPU (ms)', 2), ('CPU (ms)', 2)]))
    worst = max(r['max_abs_offline_difference'] for r in latency)
    lines = [f'Adaptation time and working memory are measured with {threads} processor threads on {pinned(environment)}, in a fresh process '
             'for every repetition. Every process first runs a start-up pass on random arrays, which is timed separately: two AdamW steps on '
             f'a copy of the model with a {count(batch)}-bin batch, an FHRR encoding, and a double-precision Gram product, Cholesky '
             f'factorization, and solve of order {count(order)}. Library initialization is thus charged to neither method family. The process '
             f'then measures the held-out prefixes of a task in sequence at seed {seed} and starts the method afresh for each prefix. Each '
             'measurement begins with an empty feature cache and includes method initialization, the complete normalized prefix pass, and '
             'adaptation. Loading and normalization occur before timing for every method, and GPU execution is synchronized before the time '
             'is read. The session measured first rotates over $2T$ fresh processes per task and method, '
             f'{listed([first * len(manifests[t]) for t in pt.TASKS])} on {listed([t.upper() for t in pt.TASKS])}, so each session runs first '
             'in exactly two processes. The first-update time is the mean over sessions of the time in the first position, and the recurring time is the mean '
             'over sessions of the median time in the later positions. Peak memory is the maximum observed over the processes and sessions of '
             'a task and method: the allocated GPU memory on the GPU, and the resident memory of the process, sampled at 1~ms, on the CPU.',
             *tables[:3],
             f'Decoding latency is the time of one causal call per {width}~ms bin at a batch size of {size}, on the scored test suffix of the '
             'first held-out session of a task. The decoder state is carried from the start of the session by decoding the prefix and the gap '
             'without timing. A timed call covers the running normalization, the smoothing, the backbone step, the readout, and the copy of '
             'the output to host memory, and the HDC correction is fitted in closed form on the prefix of the session. The decoded outputs '
             f"differ from the offline predictions by at most {power(worst, 2) if worst else '0'} target standard deviations.",
             tables[3]]
    return lines, sources
