#!/usr/bin/env python3
"""Paired longitudinal reward and fixed-path prediction effects from saved runs."""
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

C = data.CONDITIONS
GROUPS = ('all', *data.PROFILES)
METRICS = ('nll', 'brier', 'accuracy')


def weights(n, seed, draws=20000):
    ix = np.random.default_rng(seed).integers(0, n, (draws, n))
    codes = ix + np.arange(draws)[:, None] * n
    return np.bincount(codes.ravel(), minlength=draws * n).reshape(draws, n) / n


def stats(a, w):
    a = np.asarray(a, dtype=float)
    lo, hi = np.quantile(w @ a, [.025, .975])
    return {'mean': float(a.mean()), 'ci95': [float(lo), float(hi)],
            'positive': int((a > 0).sum()), 'zero': int((a == 0).sum()), 'negative': int((a < 0).sum())}


def band(a, w):
    a = np.asarray(a, dtype=float)
    lo, hi = np.quantile(w @ a, [.025, .975], axis=0)
    return {'mean': a.mean(axis=0).tolist(), 'low': lo.tolist(), 'high': hi.tolist()}


def effects(a, w):
    return {'by_session': band(a, w), 'sessions2_6': stats(a[:, 1:].mean(axis=1), w),
            'all6': stats(a.mean(axis=1), w), 'session6': stats(a[:, 5], w)}


def extract(root):
    m = data.checked(data.read(root / 'manifest.json'))
    v = data.checked(data.read(root / 'VERIFICATION.json'))
    state = data.read(root / 'status.json')
    data.require(state['verified'] and state['status'] == 'complete', 'Verified completion required')
    data.require(v['manifest_sha256'] == m['sha256'] and v['full_participant_chains_replayed'] == 60, 'Full chain replay required')
    for name, value in v['files_sha256'].items():
        data.require(data.sha(root / name) == value, 'Changed verified artifact: ' + name)
    people = []
    for person in data.read(root / 'inputs/participants.json'):
        saved = json.loads(gzip.decompress((root / 'jobs' / (person['id'] + '.json.gz')).read_bytes()))
        data.require(saved['manifest_sha256'] == m['sha256'], 'Wrong job scope')
        job = saved['result']
        p = {'id': person['id'], 'source_id': person['provenance']['source_id'], 'profile': person['original_profile'], 'cells': {}}
        for c in C:
            records = job['cells'][c]
            data.require([r['repeat'] for r in records] == list(range(6)), 'Incomplete ordered chain')
            cell = {'reset': {}, 'persistent': {}, 'fixed_path': {}, 'same_live_path': {}}
            for mode in ('reset', 'persistent'):
                cell[mode]['reward'] = [int(r[mode]['curve'][-1] if mode == 'reset' else r[mode]['trials'][-1]['score_after']) for r in records]
                cell[mode]['prompts'] = [r[mode]['exposure']['prompts'] for r in records]
                cell[mode]['prediction'] = {metric: [r[mode]['prediction'][metric] if mode == 'reset' else r[mode]['prediction']['calibrated_same_path'][metric]
                                                     for r in records] for metric in METRICS}
                cell[mode]['responses_scored'] = [r[mode]['prediction']['n'] if mode == 'reset' else r[mode]['prediction']['calibrated_same_path']['n'] for r in records]
            for metric in METRICS:
                cell['fixed_path'][metric] = {mode: [r['shadow'][mode][metric] for r in records] for mode in ('baseline', 'persistent')}
                cell['same_live_path'][metric] = {mode: [r['persistent']['prediction'][mode][metric] for r in records]
                                                   for mode in ('uncalibrated_same_path', 'calibrated_same_path')}
            cell['calibration_start'] = [r['persistent']['calibration']['before']['coefficients'] for r in records]
            cell['calibration_end'] = [r['persistent']['calibration']['after']['coefficients'] for r in records]
            cell['training_n_start'] = [r['persistent']['calibration']['before']['training_responses'] for r in records]
            cell['shadow_training_n_start'] = [r['shadow']['calibration']['before']['training_responses'] for r in records]
            cell['prompt_timing_changes'] = [sum(a != b['new_prompt'] for a, b in zip(r['reset']['delivery'], r['persistent']['trials'])) for r in records]
            cell['fit_projected_gradients'] = [r['persistent']['calibration']['after']['fit']['projected_gradient_max'] for r in records]
            cell['fit_rescues'] = [r['persistent']['calibration']['after']['fit']['rescued'] for r in records]
            p['cells'][c] = cell
        people.append(p)
    data.require(len(people) == 60, 'Common60 required')
    return m, v, people


def summarize(people):
    groups = {}
    for offset, profile in enumerate(GROUPS):
        ps = [p for p in people if profile == 'all' or p['profile'] == profile]
        w = weights(len(ps), 20261204 + offset)
        g = {'n': len(ps), 'series': {}, 'policy_effects': {}, 'fixed_path_effects': {},
             'live_path_effects': {}, 'support_contrasts': {}, 'calibration': {}}
        arrays = {}
        for mode in ('reset', 'persistent'):
            g['series'][mode] = {}
            arrays[mode] = {}
            for c in C:
                a = {key: np.array([p['cells'][c][mode][key] for p in ps]) for key in ('reward', 'prompts')}
                arrays[mode][c] = a
                g['series'][mode][c] = {key: band(value, w) for key, value in a.items()}
                g['series'][mode][c]['prediction'] = {metric: band(np.array([p['cells'][c][mode]['prediction'][metric] for p in ps]), w) for metric in METRICS}
            g['support_contrasts'][mode] = {}
            for a, b in data.PAIRS:
                g['support_contrasts'][mode][a + '-' + b] = effects(arrays[mode][a]['reward'] - arrays[mode][b]['reward'], w)
        for c in C:
            g['policy_effects'][c] = {key: effects(arrays['persistent'][c][key] - arrays['reset'][c][key], w) for key in ('reward', 'prompts')}
            g['fixed_path_effects'][c] = {}
            g['live_path_effects'][c] = {}
            for metric in METRICS:
                fixed = np.array([np.array(p['cells'][c]['fixed_path'][metric]['persistent']) - p['cells'][c]['fixed_path'][metric]['baseline'] for p in ps])
                live = np.array([np.array(p['cells'][c]['same_live_path'][metric]['calibrated_same_path']) - p['cells'][c]['same_live_path'][metric]['uncalibrated_same_path'] for p in ps])
                g['fixed_path_effects'][c][metric] = effects(fixed, w)
                g['live_path_effects'][c][metric] = effects(live, w)
            g['calibration'][c] = {'mean_start': np.array([p['cells'][c]['calibration_start'] for p in ps]).mean(axis=0).tolist(),
                                   'training_n_start': band(np.array([p['cells'][c]['training_n_start'] for p in ps]), w),
                                   'prompt_timing_changes': band(np.array([p['cells'][c]['prompt_timing_changes'] for p in ps]), w)}
        groups[profile] = g
        print('Summarized', profile, len(ps), flush=True)
    return groups


def audit(people, groups):
    source = data.checked(data.read(ROOT / 'reports/mab-500-extension/20261204/results.json'))
    lookup = {p['id']: p for p in source['people']}
    for p in people:
        for c, cell in p['cells'].items():
            data.require(cell['reset']['reward'] == lookup[p['id']]['repeat_endpoints'][c], 'Reset endpoints changed')
            data.require(cell['persistent']['reward'][0] == cell['reset']['reward'][0], 'Session1 control changed')
            if c in ('A', 'C', 'D'):
                data.require(cell['persistent']['reward'] == cell['reset']['reward'], 'A/C/D reward changed')
            data.require(cell['training_n_start'][0] == 0 and all(b > a for a, b in zip(cell['training_n_start'], cell['training_n_start'][1:])), 'Past knowledge did not accumulate')
            for metric in METRICS:
                data.require(cell['fixed_path'][metric]['persistent'][0] == cell['fixed_path'][metric]['baseline'][0], 'First fixed-path score changed')
    for profile in GROUPS:
        for c in C[1:]:
            actual = groups[profile]['support_contrasts']['reset'][c + '-A']['all6']
            expected = source['groups'][profile]['effects'][c + '-A']['checkpoints']['500']
            data.require(abs(actual['mean'] - expected['mean']) < 1e-8 and np.allclose(actual['ci95'], expected['ci95'], atol=1e-8), 'Original paired effect/CI changed')
    return {'reset_endpoints_checked': 1800, 'exact_first_session_trajectories': 300,
            'exact_A_C_D_trajectories': 1080, 'original_paired_reward_means_CIs_reproduced': 20,
            'all_chains_start_empty_and_accumulate_past_only': True,
            'original_results_sha256': data.sha(ROOT / 'reports/mab-500-extension/20261204/results.json'),
            'maximum_live_fit_projected_gradient': max(g for p in people for c in C for g in p['cells'][c]['fit_projected_gradients']),
            'live_numerical_fit_rescues': sum(g for p in people for c in C for g in p['cells'][c]['fit_rescues'])}


def markdown(report):
    all_groups = report['groups']['all']
    def ci(a, scale=1):
        return f'{a["mean"]*scale:+.3f} [{a["ci95"][0]*scale:+.3f}, {a["ci95"][1]*scale:+.3f}]'
    lines = ['# Longitudinal MAB participant calibration', '',
             'Verified 60 participant chains: 1,800 new 500-trial closed-loop sessions plus 1,800 fixed-path forecast evaluations.', '',
             'Primary reward contrast is persistent minus resetting observer, averaged within person across sessions 2–6.', '',
             '| Condition | Reward difference, sessions 2–6 [95% CI] | All-six reward difference | Prompt difference, sessions 2–6 |',
             '|---|---:|---:|---:|']
    for c in C:
        a = all_groups['policy_effects'][c]
        lines.append(f'|{c}|{ci(a["reward"]["sessions2_6"])}|{ci(a["reward"]["all6"])}|{ci(a["prompts"]["sessions2_6"])}|')
    lines += ['', 'Fixed-trajectory forecasts: identical saved choices and silent response positions. Negative NLL/Brier differences favour persistence.', '',
              '| Condition | NLL difference, sessions 2–6 [95% CI] | Brier difference | Accuracy difference (percentage points) |', '|---|---:|---:|---:|']
    for c in C:
        a = all_groups['fixed_path_effects'][c]
        lines.append(f'|{c}|{ci(a["nll"]["sessions2_6"])}|{ci(a["brier"]["sessions2_6"])}|{ci(a["accuracy"]["sessions2_6"],100)}|')
    lines += ['', 'All intervals use 20,000 paired participant-bootstrap draws, preserving each full six-session chain.',
              'Exploratory/unadjusted; fitted-model and response uncertainty omitted. Conditional synthetic results, not human efficacy.',
              'Fresh task state each session; only regularised public choice calibration and past fitting observations persist.',
              'Uptake .6, moderate participant, risk gate and prompt budget unchanged. Session 1 is an exact control; A/C/D paths are unchanged.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'reports/mab-longitudinal/20261204')
    root = parser.parse_args().directory.resolve()
    m, v, people = extract(root)
    groups = summarize(people)
    report = data.seal({'version': 'mab-longitudinal-report-1.0', 'manifest_sha256': m['sha256'],
                       'verification_sha256': v['sha256'], 'profiles': list(GROUPS), 'conditions': list(C),
                       'calibration_names': m['configuration']['calibration']['names'],
                       'bootstrap': {'draws': 20000, 'seed': 20261204, 'unit': 'participant, whole six-session chain'},
                       'people': people, 'groups': groups, 'audit': audit(people, groups),
                       'analysis_code_sha256': {'summarize.py': data.sha(HERE / 'summarize.py'),
                                               'report_data.py': data.sha(ROOT / 'deployment/paired-support-report/report_data.py')}})
    data.write(root / 'results.json', report)
    (root / 'REPORT.md').write_text(markdown(report))
    data.write(root / 'ANALYSIS.json', data.seal({'complete': True, 'results_sha256': data.sha(root / 'results.json'),
               'text_sha256': data.sha(root / 'REPORT.md'), 'simulation_verification_sha256': data.sha(root / 'VERIFICATION.json'), 'audit': report['audit']}))
    print(markdown(report), flush=True)


if __name__ == '__main__':
    main()
