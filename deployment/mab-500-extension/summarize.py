#!/usr/bin/env python3
"""Participant-paired numeric analysis; uses only complete verified saved runs."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'deployment/paired-support-report'))
import report_data as data

CONDITIONS = data.CONDITIONS
GROUPS = ('all', *data.PROFILES)
WINDOWS = (('first200', 0, 200), ('201–300', 200, 300), ('301–400', 300, 400),
           ('401–500', 400, 500), ('late300', 200, 500))
CHECKPOINTS = (200, 300, 400, 500)


def weights(n, seed, draws=20000):
    indices = np.random.default_rng(seed).integers(0, n, (draws, n))
    codes = indices + np.arange(draws)[:, None] * n
    return np.bincount(codes.ravel(), minlength=draws * n).reshape(draws, n) / n


def stats(values, w):
    a = np.asarray(values, dtype=float)
    lo, hi = np.quantile(w @ a, [.025, .975])
    return {'mean': float(a.mean()), 'ci95': [float(lo), float(hi)],
            'help': int((a > 0).sum()), 'tie': int((a == 0).sum()), 'loss': int((a < 0).sum())}


def band(values, w):
    a = np.asarray(values, dtype=float)
    lo, hi = np.quantile(w @ a, [.025, .975], axis=0)
    return {'mean': a.mean(axis=0).tolist(), 'low': lo.tolist(), 'high': hi.tolist()}


def extract(root):
    m = data.checked(data.read(root / 'manifest.json'))
    v = data.checked(data.read(root / 'VERIFICATION.json'))
    state = data.read(root / 'status.json')
    data.require(state['verified'] and state['status'] == 'complete', 'Verified completion required')
    data.require(v['manifest_sha256'] == m['sha256'] and v['full_jobs_replayed'] == 360 and v['sessions_replayed'] == 1800,
                 'Complete numerical replay required')
    for name, value in v['files_sha256'].items():
        data.require(data.sha(root / name) == value, 'Changed verified artifact: ' + name)
    participants = data.read(root / 'inputs/participants.json')
    people = []
    for p in participants:
        totals = {c: np.zeros(501, dtype=np.int64) for c in CONDITIONS}
        delivery = {c: np.zeros(500, dtype=np.int64) for c in CONDITIONS}
        repeat_ends = {c: [] for c in CONDITIONS}
        for r in range(6):
            saved = json.loads(gzip.decompress((root / 'jobs' / f'{p["id"]}-r{r}.json.gz').read_bytes()))
            data.require(saved['manifest_sha256'] == m['sha256'], 'Wrong job scope')
            job = saved['result']
            data.require(job['first200_rows_and_cues_exact'], 'Prefix equality missing')
            for c in CONDITIONS:
                session = job['sessions'][c]
                rows = session['trials']
                data.require([x['index'] for x in rows] == list(range(1, 501)), 'Incomplete500 history')
                curve = np.r_[0, np.cumsum([int(row['outcome']) for row in rows])]
                data.require(curve[1:].tolist() == [row['score_after'] for row in rows], 'Accumulation mismatch')
                totals[c] += curve
                delivery[c] += np.array([int(row['new_prompt']) for row in rows])
                repeat_ends[c].append(int(curve[-1]))
        people.append({'id': p['id'], 'source_id': p['provenance']['source_id'], 'profile': p['original_profile'],
                       'totals': {c: a.tolist() for c, a in totals.items()},
                       'delivery_totals': {c: a.tolist() for c, a in delivery.items()},
                       'repeat_endpoints': repeat_ends})
    return m, v, people


def summarize(people):
    groups = {}
    for offset, profile in enumerate(GROUPS):
        ps = [p for p in people if profile == 'all' or p['profile'] == profile]
        n = len(ps)
        w = weights(n, 20261204 + offset)
        curves = {c: np.array([p['totals'][c] for p in ps], dtype=np.int64) for c in CONDITIONS}
        series, records, exposure = {}, {}, {}
        for c in CONDITIONS:
            absolute = curves[c] / 6
            delta = (curves[c] - curves['A']) / 6
            series[c] = {'absolute': band(absolute, w), 'delta': band(delta, w)}
            exposure[c] = {'frequency': (np.array([p['delivery_totals'][c] for p in ps]).sum(axis=0) / (6 * n) * 100).tolist(),
                           'first200': sum(sum(p['delivery_totals'][c][:200]) for p in ps) / (6 * n),
                           'late300': sum(sum(p['delivery_totals'][c][200:]) for p in ps) / (6 * n),
                           'total': sum(sum(p['delivery_totals'][c]) for p in ps) / (6 * n)}
        for a, b in data.PAIRS:
            d = (curves[a] - curves[b]) / 6
            r = {'checkpoints': {str(t): stats(d[:, t], w) for t in CHECKPOINTS},
                 'windows': {name: {**stats(d[:, end] - d[:, start], w), 'trials': end - start,
                                      'per_trial': stats((d[:, end] - d[:, start]) / (end - start), w)}
                             for name, start, end in WINDOWS},
                 'late_minus_early_rate': stats((d[:, 500] - d[:, 200]) / 300 - d[:, 200] / 200, w)}
            # Exact integer totals preserve help/tie/loss at the participant level.
            for name, start, end in WINDOWS:
                integers = (curves[a][:, end] - curves[b][:, end]) - (curves[a][:, start] - curves[b][:, start])
                for key, count in (('help', int((integers > 0).sum())), ('tie', int((integers == 0).sum())), ('loss', int((integers < 0).sum()))):
                    r['windows'][name][key] = count
            records[a + '-' + b] = r
        # Late-only bands require participant-paired rebasing before bootstrapping.
        for c in CONDITIONS:
            d = (curves[c] - curves['A']) / 6
            series[c]['late'] = band(d[:, 200:] - d[:, 200, None], w)
        groups[profile] = {'n': n, 'series': series, 'effects': records, 'exposure': exposure}
        print('Summarized', profile, n, flush=True)
    return groups


def audit(groups, root):
    prior = data.checked(data.read(ROOT / 'reports/paired-support-comparison/20261204/VISUAL_DATA.json'))
    maximum = 0.
    count = 0
    for profile in GROUPS:
        for c in CONDITIONS:
            for mode in ('absolute', 'delta'):
                for field in ('mean', 'low', 'high'):
                    current = np.array(groups[profile]['series'][c][mode][field][:201])
                    previous = np.array(prior['series'][profile]['MAB'][c][mode][field])
                    error = float(np.max(np.abs(current - previous)))
                    maximum = max(maximum, error)
                    data.require(error < 1e-7, 'Original curve or CI changed')
                    count += len(current)
            for field in ('mean', 'low', 'high'):
                data.require(groups[profile]['series'][c]['late'][field][0] == 0, 'Late curve not rebased')
            if c != 'A':
                r = groups[profile]['effects'][c + '-A']
                data.require(abs(r['windows']['late300']['mean'] - (r['checkpoints']['500']['mean'] - r['checkpoints']['200']['mean'])) < 1e-8,
                             'Late mean decomposition failed')
    return {'first200_curve_and_band_values_reproduced': count, 'maximum_original_curve_error': maximum,
            'first200_exact_session_trajectories_and_cues': 1800, 'full500_session_replays': 1800,
            'late_curves_rebased_before_bootstrap': True,
            'original_visual_data_sha256': data.sha(ROOT / 'reports/paired-support-comparison/20261204/VISUAL_DATA.json')}


def markdown(report):
    lines = ['# MAB through500 trials', '', 'Verified1,800 sessions; same60 people, six paired repeats, A/C/D/E/F. MAB only.', '',
             '| Contrast | At200 | At500 | Added201–500 (95% CI) | Gain/trial201–500 | Last100 (95% CI) |',
             '|---|---:|---:|---:|---:|---:|']
    def ci(s):
        return f'{s["mean"]:+.2f} [{s["ci95"][0]:+.2f}, {s["ci95"][1]:+.2f}]'
    for key, r in report['groups']['all']['effects'].items():
        lines.append(f'|{key}|{r["checkpoints"]["200"]["mean"]:+.2f}|{r["checkpoints"]["500"]["mean"]:+.2f}|{ci(r["windows"]["late300"])}|{r["windows"]["late300"]["per_trial"]["mean"]:+.3f}|{ci(r["windows"]["401–500"])}|')
    lines += ['', 'Paired person-bootstrap20,000 draws; six repetitions averaged within person. Unadjusted exploratory95% intervals.',
              'No empirical calibration beyond200. Omission time covariate held at200; learning and reversals continue.',
              'C/D25 fixed prompts; E/F maximum25, preserving original cap10 through200. Fixed moderate actor/combined observer.',
              'Cumulative growth is distinct from acceleration; see disjoint windows and late-minus-early reward rates in results.json.',
              'Continuous observation and advice memory persist across200; no mid-session reset. No TBS or refitting.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'reports/mab-500-extension/20261204')
    args = parser.parse_args()
    root = args.directory.resolve()
    m, v, people = extract(root)
    groups = summarize(people)
    report = data.seal({'version': 'mab-500-report-1.0', 'manifest_sha256': m['sha256'],
                       'verification_sha256': v['sha256'], 'conditions': list(CONDITIONS), 'profiles': list(GROUPS),
                       'bootstrap': {'draws': 20000, 'seed': 20261204, 'unit': 'participant, after averaging six repeats'},
                       'people': people, 'groups': groups, 'audit': audit(groups, root),
                       'analysis_code_sha256': {'summarize.py': data.sha(HERE / 'summarize.py'),
                                               'report_data.py': data.sha(ROOT / 'deployment/paired-support-report/report_data.py')}})
    data.write(root / 'results.json', report)
    (root / 'REPORT.md').write_text(markdown(report))
    data.write(root / 'ANALYSIS.json', data.seal({'verified': True, 'simulation_verification_sha256': data.sha(root / 'VERIFICATION.json'),
               'results_sha256': data.sha(root / 'results.json'), 'text_report_sha256': data.sha(root / 'REPORT.md'), 'audit': report['audit']}))
    print(markdown(report), flush=True)


if __name__ == '__main__':
    main()
