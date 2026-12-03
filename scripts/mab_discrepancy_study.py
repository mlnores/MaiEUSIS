#!/usr/bin/env python3
"""Diagnose fixed-actor MAB score discrepancies and conditional continuation drift.

No actor refits, assistance, profile targets, or recovered historical random seeds.
Uses the verified v2 archive and its exact frozen executable runtime.
"""
import argparse
import ast
from collections import defaultdict
import concurrent.futures
import gzip
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import tbs_feature_ablation as helper
import mab_discrepancy_diagnostics as diagnostic

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/profile-fidelity-v2/mab-discrepancy-drift'
SOURCE = ROOT / 'profile-fidelity-v2-received/fidelity-v2-mab-results'
VERSION = 'mab-discrepancy-study-1.0'
VARIANTS = ('H', 'OH')
PROFILES = helper.PROFILES
read, write, seal, checked, sha, digest, require, lease = (getattr(helper, k) for k in ('read', 'write', 'seal', 'checked', 'sha', 'digest', 'require', 'lease'))


def implementation():
    return {'scripts': {Path(p).name: sha(p) for p in (__file__, diagnostic.__file__, helper.__file__)},
            'packages': {k: importlib.metadata.version(k) for k in ('numpy', 'scipy')}}


def frozen_model(root):
    runtime = Path(root).resolve() / 'provenance/runtime'
    sys.path.insert(0, str(runtime))
    module = importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    require(Path(module.__file__).resolve().is_relative_to(runtime), 'A different MAB runtime is already loaded; use a fresh process')
    task = importlib.import_module('socratic_prototype.tasks.mab_execution')
    require(np.array_equal(np.array(task.INITIAL), diagnostic.INITIAL), 'Task-law initial probabilities differ')
    return module


def environment_evidence(source_text, old_audit):
    tree = ast.parse(source_text)
    seed_calls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'seed']
    headers = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'writerow' and node.args:
            try:
                value = ast.literal_eval(node.args[0])
            except (ValueError, TypeError):
                continue
            if isinstance(value, list) and value and value[0] == 'trial_number':
                headers.append(value)
    audit = old_audit['mab']
    require(old_audit['verified'] and audit['initial_probabilities_and_outcomes_matched']
            and audit['jump_before_volatile_choice'] and audit['stages'] == [[1, 50], [2, 150]]
            and audit['blue_jump_probability'] == 1 / 16 and audit['red_jump_probability'] == 1 / 4
            and audit['swap'] == 'positive and neutral probabilities; negative unchanged', 'Task-law evidence differs')
    require(headers == [['trial_number', 'stage', 'selected_arm', 'outcome', 'total_score', 'penalty_points', 'response_time']], 'Unexpected supplied MAB logging header')
    return {'method': 'Read-only AST inspection and prior task-contract audit; PsychoPy source is never executed.',
        'explicit_seed_calls': seed_calls, 'MAB_csv_headers': headers,
        'historical_seed_or_probability_trajectory_recovered': False,
        'four_state_model': 'Known initial colour parities; independent blue/red swaps before each volatile choice; chosen-arm reward emissions.',
        'scope': 'The supplied handover and audited source contain no retained seeds or probability trajectories. Other collection records may exist outside this supplied material.',
        'version_limit': 'Agreement with supplied task source does not prove it was the collection version for every person.'}


def prepare(root, source, engineering=False):
    manifest = checked(read(source / 'manifest.json'))
    verification = checked(read(source / 'VERIFICATION.json'))
    require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'] and not manifest['engineering'], 'Use verified scientific MAB source')
    for name, expected in verification['files_sha256'].items():
        require(sha(source / name) == expected, 'Changed verified source: ' + name)
    actors, histories = read(source / 'participants.json'), read(source / 'histories.json')
    require(digest(actors) == manifest['actor_sha256'] and digest(histories) == manifest['histories_sha256'], 'Source cohort changed')
    require(len(actors) == len(histories) == 60 and all(a['provenance']['source_id'] not in ('E002', 'E003') for a in actors), 'Expected common 60')
    require(implementation()['packages'] == manifest['implementation']['packages'], 'Use source NumPy/SciPy versions in .venv')
    require(not root.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(root.resolve()), 'Keep study separate from source')
    require(not root.exists() or not any(root.iterdir()), 'Prepare a new empty study directory')
    fixtures = [next(a['id'] for a in actors if a['original_profile'] == p and a['provenance']['split'] == 'development') for p in PROFILES]
    selected = [a for a in actors if a['id'] in fixtures] if engineering else actors
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'inputs/participants.json', selected)
    write(root / 'inputs/histories.json', histories)
    for variant in VARIANTS:
        for role in ('train', 'full'):
            original = source / f'fits/{role}/{variant}/model.json'
            fit = checked(read(original))
            require(fit['role'] == role and fit['cutoff'] == (150 if role == 'train' else 200) and fit['manifest_sha256'] == manifest['sha256'], 'Wrong frozen fit')
            shutil.copyfile(original, root / f'inputs/{variant}-{role}.json')
        for actor in selected:
            destination = root / 'inputs/simulations' / f'{variant}-{actor["id"]}.json'
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / 'simulation/jobs' / destination.name, destination)
    provenance = root / 'provenance'
    runtime = source / 'provenance/runtime/socratic_prototype'
    for name, expected in manifest['implementation']['runtime_files'].items():
        require(sha(runtime / name) == expected, 'Archived runtime changed: ' + name)
        destination = provenance / 'runtime/socratic_prototype' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runtime / name, destination)
    for p in (__file__, diagnostic.__file__, helper.__file__):
        destination = provenance / 'scripts' / Path(p).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, destination)
    evidence_root = ROOT / 'socratic_prototype/data/reconstruction_review_20261122'
    old_audit = read(evidence_root / 'source_contract_audit.json')
    psychopy = evidence_root / old_audit['source_snapshot']
    require(sha(psychopy) == old_audit['source_sha256'], 'Task source evidence changed')
    for original in (psychopy, evidence_root / 'source_contract_audit.json'):
        destination = provenance / 'evidence' / original.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    shutil.copyfile(ROOT / 'deployment/mab-discrepancy-drift/DESIGN.txt', provenance / 'DESIGN.txt')
    write(root / 'ENVIRONMENT_EVIDENCE.json', seal(environment_evidence(psychopy.read_text(), old_audit)))
    cfg = {'variants': list(VARIANTS), 'training_cutoff': 150, 'fresh_window_repeats': 4 if engineering else 64,
        'branch_repeats': 16 if engineering else 128, 'source_score_repeats': 256,
        'anchors': {str(k): list(v) for k, v in diagnostic.ANCHORS.items()}, 'windows': [list(x) for x in diagnostic.WINDOWS],
        'branch_seed': 'mab-discrepancy-drift-20261130-v1', 'fresh_source_seed': manifest['configuration']['seed'],
        'no_refits_or_assistance': True, 'no_profile_or_score_targets': True,
        'continuation_RT_missingness': 'Training-prefix missing fraction among responses; new independent missingness draws, no historical suffix mask.'}
    files = {str(p.relative_to(root)): sha(p) for folder in ('inputs', 'provenance') for p in sorted((root / folder).rglob('*')) if p.is_file()}
    result = seal({'version': VERSION, 'engineering': engineering, 'source_manifest_sha256': manifest['sha256'],
        'source_verification_sha256': verification['sha256'], 'implementation': implementation(), 'configuration': cfg,
        'fixtures': fixtures, 'files_sha256': files,
        'limits': ['Fixed-actor internal diagnostic on previously examined people; no independent human validation.',
            'All simulation intervals condition on point-fitted actor and population parameters; fitted-parameter uncertainty is not propagated.',
            'Exact environment filtering is conditional on the supplied task law/version. It infers distributions over four states, not historical seeds or realised reversals.',
            'Full-history local and fresh analyses are reconstruction. Only train-through-150 actors supply held-out continuation forecasts.',
            'The feedback-conditioned comparator sees actual intermediate choices, rewards and available timing; free branches do not. Synthetic calibration estimates this information advantage.',
            'Continuation choice forecasts condition on endpoint response and weight branch states by response probability; realised omissions still affect all earlier generated histories.',
            'Continuation timing availability assumes missing-at-random using the training-prefix rate. Timing is recorded RT, not a physical deadline simulation.',
            'Reward/choice-value decomposition concerns observed historical states, not a causal decomposition of fresh-score error.',
            'Repetitions do not increase participant count. Profile labels are reporting metadata and never enter policies or environment filtering.',
            'Group distributions use one source simulation per person at each of 256 matched repeat indices; they are conditional model checks, not p-values or parameter confidence intervals.',
            'Window simulations reuse the first 64 archived seeds; full-score distribution checks reuse all 256 verified draws. Overlapping forecast anchors remain dependent.',
            'Participant bootstrap intervals are exploratory and unadjusted; model selection and shared-fitting uncertainty remain unresolved.']})
    write(root / 'manifest.json', result)
    write(root / 'status.json', {'status': 'prepared', 'verified': False, 'completed_jobs': 0, 'total_jobs': len(selected), 'engineering': engineering})
    return result


def load(root):
    manifest = checked(read(root / 'manifest.json'))
    require(manifest['version'] == VERSION and manifest['implementation'] == implementation(), 'Frozen study code/dependencies changed')
    for name, expected in manifest['files_sha256'].items():
        require(sha(root / name) == expected, 'Frozen input/provenance changed: ' + name)
    return manifest, read(root / 'inputs/participants.json')


def read_job(path):
    return checked(json.loads(gzip.decompress(path.read_bytes())))


def save_job(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(gzip.compress(json.dumps(seal(value), separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    temporary.replace(path)


def run_person(root, manifest, actor):
    started = time.monotonic()
    model = frozen_model(root)
    history = read(root / 'inputs/histories.json')[actor['id']]
    cfg = manifest['configuration']
    results = []
    for variant in VARIANTS:
        full = checked(read(root / f'inputs/{variant}-full.json'))
        train = checked(read(root / f'inputs/{variant}-train.json'))
        source = checked(read(root / f'inputs/simulations/{variant}-{actor["id"]}.json'))
        require(source['manifest_sha256'] == manifest['source_manifest_sha256'], 'Wrong simulation scope')
        source = source['result']
        require([d['repeat'] for d in source['draws']] == list(range(256)), 'Incomplete source draws')
        pars = train['actors'][actor['id']]['parameters']
        check = model.likelihood(history, variant, pars, train['population'], cutoff=150)
        reference = train['actors'][actor['id']]['prediction']
        require(abs(check['joint_nll'] - reference['joint_nll']) < 1e-8 and all(abs(check['components'][k] - reference['components'][k]) < 1e-8 for k in check['components']), 'Source held-out prediction replay differs')
        local = {}
        for role, fit in (('full', full), ('train', train)):
            local[role] = diagnostic.local_audit(model, history, variant,
                {'actors': fit['actors'][actor['id']]['parameters'], 'population': fit['population']}, role)
        windows = [{'first': first, 'last': last, 'observed': diagnostic.window_metrics(history, first, last), 'draws': []} for first, last in diagnostic.WINDOWS]
        replay_hashes = []
        for repeat in range(cfg['fresh_window_repeats']):
            seed = f'{cfg["fresh_source_seed"]}:free:{actor["id"]}:{repeat}'
            generated, _ = model.simulate(variant, full['actors'][actor['id']]['parameters'], full['population'], seed,
                [r['response_ms'] is not None for r in history])
            require(sum(r['outcome'] for r in generated) == source['draws'][repeat]['MAB_FinalAccumulatedPoints'], 'Source fresh-score replay differs')
            replay_hashes.append(digest(generated))
            for window in windows:
                window['draws'].append(diagnostic.window_metrics(generated, window['first'], window['last']))
        responses = [r for r in history[:150] if not r['timed_out']]
        rt_missing = mean(r['response_ms'] is None for r in responses)
        anchors = []
        for start, horizons in diagnostic.ANCHORS.items():
            seeds = [f'{cfg["branch_seed"]}:{actor["id"]}:{start}:{r}' for r in range(cfg['branch_repeats'])]
            anchors.append(diagnostic.anchor_audit(model, history, variant, pars, train['population'], start, seeds, horizons, rt_missing))
        results.append({'variant': variant, 'local': local, 'windows': windows, 'continuations': anchors,
            'source_score_draws': [d['MAB_FinalAccumulatedPoints'] for d in source['draws']],
            'observed_score': source['empirical']['MAB_FinalAccumulatedPoints'], 'fresh_trajectory_hashes': replay_hashes,
            'training_RT_missing_fraction': rt_missing, 'source_prediction_reproduced': True})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'models': results,
            'elapsed_seconds': time.monotonic() - started}


def worker(root, identity, preflight=False, replay=False):
    root = Path(root)
    manifest, actors = load(root)
    actor = next(a for a in actors if a['id'] == identity)
    path = root / ('preflight/jobs' if preflight else 'jobs') / (identity + '.json.gz')
    if path.exists() and not replay:
        saved = read_job(path)
        require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong job scope')
        return identity, sha(path)
    result = run_person(root, manifest, actor)
    if replay:
        saved = read_job(path)
        require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong replay scope')
        require({k: v for k, v in result.items() if k != 'elapsed_seconds'} ==
                {k: v for k, v in saved['result'].items() if k != 'elapsed_seconds'}, 'Full numerical replay differs: ' + identity)
    else:
        save_job(path, {'manifest_sha256': manifest['sha256'], 'result': result})
    return identity, sha(path)


def run_stage(root, workers, preflight=False, replay=False):
    manifest, actors = load(root)
    selected = [a for a in actors if not preflight or a['id'] in manifest['fixtures']]
    completed = 0
    if not preflight:
        write(root / 'status.json', {'status': 'verifying' if replay else 'running', 'verified': False,
            'completed_jobs': 0, 'total_jobs': len(selected), 'engineering': manifest['engineering']})
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, str(root), a['id'], preflight, replay) for a in selected]
        for f in concurrent.futures.as_completed(futures):
            identity, h = f.result()
            completed += 1
            hashes[f'jobs/{identity}.json.gz'] = h
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed', identity, f'{completed}/{len(selected)}', flush=True)
            if not preflight:
                write(root / 'status.json', {'status': 'verifying' if replay else 'running', 'verified': False,
                    'completed_jobs': completed, 'total_jobs': len(selected), 'engineering': manifest['engineering']})
    if preflight:
        write(root / 'PREFLIGHT.json', seal({'manifest_sha256': manifest['sha256'], 'ready': True,
            'participants': [a['id'] for a in selected], 'checks': 'Source prediction and fresh-score references reproduced; exact prefix filtering and one-step free/conditioned identity checked.'}))
    return hashes


def effect(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261130)
    draws = values[rng.integers(0, len(values), (20000, len(values)))].mean(axis=1)
    return {'participants': len(values), 'mean': float(values.mean()), 'participant_bootstrap_95': np.quantile(draws, [.025, .975]).tolist()}


def distribution(values, observed):
    values = np.asarray(values, dtype=float)
    return {'observed': float(observed), 'generated_mean': float(values.mean()),
        'simulation_95_interval': np.quantile(values, [.025, .975]).tolist(),
        'fraction_at_or_below_observed': float(np.mean(values <= observed)),
        'fraction_at_or_above_observed': float(np.mean(values >= observed))}


def summarize(root, save=True):
    manifest, actors = load(root)
    jobs = []
    for actor in actors:
        job = read_job(root / 'jobs' / (actor['id'] + '.json.gz'))
        require(job['manifest_sha256'] == manifest['sha256'], 'Wrong summary job scope')
        jobs.append(job['result'])
    score_groups, gap_groups, window_groups, local_groups = [], [], [], []
    continuation_people, continuation_groups, comparisons = [], [], []
    for variant in VARIANTS:
        individuals = [{'participant': j['participant'], 'profile': j['profile'],
            'data': next(m for m in j['models'] if m['variant'] == variant)} for j in jobs]
        for profile in ('all', *PROFILES):
            selected = [r for r in individuals if profile == 'all' or r['profile'] == profile]
            draws = np.array([r['data']['source_score_draws'] for r in selected])
            observed = np.array([r['data']['observed_score'] for r in selected])
            averages = draws.mean(axis=1)
            individual_intervals = np.quantile(draws, [.025, .975], axis=1)
            loo = (draws.sum(axis=1)[:, None] - draws) / (draws.shape[1] - 1)
            noise_mae = np.abs(draws - loo).mean(axis=0)
            observed_mae = float(np.abs(observed - averages).mean())
            score_groups.append({'variant': variant, 'profile': profile, 'participants': len(selected),
                'score': distribution(draws.mean(axis=0), observed.mean()), 'observed_minus_generated_mean': effect(observed - averages),
                'observed_individual_MAE': observed_mae, 'model_noise_MAE_reference': distribution(noise_mae, observed_mae),
                'individual_score_interval_coverage': float(np.mean((individual_intervals[0] <= observed) & (observed <= individual_intervals[1])))})
            for first, last in diagnostic.WINDOWS:
                windows = [next(w for w in r['data']['windows'] if w['first'] == first) for r in selected]
                metrics = {}
                for metric in windows[0]['observed']:
                    valid = [w for w in windows if w['observed'][metric] is not None and all(d[metric] is not None for d in w['draws'])]
                    if valid:
                        values = np.array([[d[metric] for d in w['draws']] for w in valid])
                        actual = np.array([w['observed'][metric] for w in valid])
                        metrics[metric] = {'participants': len(valid), **distribution(values.mean(axis=0), actual.mean()),
                            'observed_minus_generated': effect(actual - values.mean(axis=1))}
                window_groups.append({'variant': variant, 'profile': profile, 'first': first, 'last': last, 'metrics': metrics})
            for role, first, last in (('full', 1, 200), ('full', 1, 50), ('full', 51, 200), ('train', 151, 200)):
                per_person = []
                for row in selected:
                    records = [r for r in row['data']['local'][role] if first <= r['index'] <= last]
                    eligible = [r for r in records if r['choice_loss'] is not None]
                    per_person.append({'reward_residual': sum(r['reward_residual'] for r in records),
                        'choice_value_residual': sum(r['choice_value_residual'] for r in records),
                        'choice_loss': mean(r['choice_loss'] for r in eligible), 'brier': mean(r['brier'] for r in eligible),
                        'reward_nll': mean(-math.log(r['observed_reward_probability']) for r in records if not r['timed_out'])})
                local_groups.append({'variant': variant, 'profile': profile, 'role': role, 'first': first, 'last': last,
                    'metrics': {metric: effect([r[metric] for r in per_person]) for metric in per_person[0]}})
        dual = [r for r in individuals if r['profile'] == 'Dual-regime']
        low = [r for r in individuals if r['profile'] == 'Low-expression']
        gap = np.mean([r['data']['source_score_draws'] for r in dual], axis=0) - np.mean([r['data']['source_score_draws'] for r in low], axis=0)
        observed_gap = mean(r['data']['observed_score'] for r in dual) - mean(r['data']['observed_score'] for r in low)
        gap_groups.append({'variant': variant, **distribution(gap, observed_gap), 'fraction_negative': float(np.mean(gap < 0)),
            'cohort_gap_replicates': gap.tolist(), 'Dual_participants': len(dual), 'Low_participants': len(low)})
        for person in individuals:
            diagnostics = [d for anchor in person['data']['continuations'] for d in anchor['diagnostics']]
            for horizon in (1, 5, 10, 25, 50):
                selected = [d for d in diagnostics if d['horizon'] == horizon]
                eligible = [d for d in selected if d['eligible_choice']]
                row = {'participant': person['participant'], 'profile': person['profile'], 'variant': variant,
                    'horizon': horizon, 'anchors': len(selected), 'eligible_choices': len(eligible),
                    'score_MAE': mean(abs(d['observed_score_delta'] - d['predicted_score_delta']) for d in selected),
                    'score_bias': mean(d['observed_score_delta'] - d['predicted_score_delta'] for d in selected),
                    'score_interval_coverage': mean(d['score_covered'] for d in selected)}
                if eligible:
                    for key in ('free_choice_loss', 'conditioned_choice_loss', 'model_expected_information_gap', 'free_brier', 'conditioned_brier'):
                        row[key] = mean(d[key] for d in eligible)
                    row['observed_information_gap'] = row['free_choice_loss'] - row['conditioned_choice_loss']
                    row['excess_information_gap'] = row['observed_information_gap'] - row['model_expected_information_gap']
                continuation_people.append(row)
        for profile in ('all', *PROFILES):
            for horizon in (1, 5, 10, 25, 50):
                rows = [r for r in continuation_people if r['variant'] == variant and r['horizon'] == horizon and (profile == 'all' or r['profile'] == profile)]
                metrics = {}
                for metric in ('score_MAE', 'score_bias', 'score_interval_coverage', 'free_choice_loss', 'conditioned_choice_loss',
                               'model_expected_information_gap', 'observed_information_gap', 'excess_information_gap', 'free_brier', 'conditioned_brier'):
                    values = [r[metric] for r in rows if metric in r]
                    if values:
                        metrics[metric] = effect(values)
                continuation_groups.append({'variant': variant, 'profile': profile, 'horizon': horizon,
                    'participants': len(rows), 'eligible_choices': sum(r['eligible_choices'] for r in rows), 'metrics': metrics})
    for horizon in (1, 5, 10, 25, 50):
        for profile in ('all', *PROFILES):
            index = {(r['participant'], r['variant']): r for r in continuation_people if r['horizon'] == horizon and (profile == 'all' or r['profile'] == profile)}
            people = sorted({who for who, _ in index})
            metrics = {}
            for metric in ('free_choice_loss', 'conditioned_choice_loss', 'excess_information_gap', 'score_MAE'):
                differences = [index[who, 'OH'][metric] - index[who, 'H'][metric] for who in people if all(metric in index[who, v] for v in VARIANTS)]
                if differences:
                    metrics[metric] = effect(differences)
            comparisons.append({'horizon': horizon, 'profile': profile, 'direction': 'OH minus H', 'metrics': metrics})
    result = {'manifest_sha256': manifest['sha256'], 'score_groups': score_groups, 'gap_groups': gap_groups,
        'window_groups': window_groups, 'local_groups': local_groups, 'continuation_individual': continuation_people,
        'continuation_groups': continuation_groups, 'OH_minus_H': comparisons, 'limits': manifest['limits'],
        'aggregation': 'Anchor/repetition means within person, then people equally; bootstrap people, not trials or branches.'}
    if save:
        write(root / 'summary.json', seal(result))
        report(root, result, manifest)
    return result


def report(root, summary, manifest):
    lines = ['MAB DISCREPANCY AND DRIFT: FIXED H/OH ACTORS', '=' * 88, '',
        f"Participants: {read(root / 'status.json')['total_jobs']}; engineering: {manifest['engineering']}.",
        'No actor refits, assistance or profile targets. Positive observed-minus-model bias means underprediction.',
        'Model-generated intervals and frequencies are conditional diagnostics, not formal p-values.', '',
        'OBSERVED DUAL-MINUS-LOW GAP VERSUS SINGLE-SESSION GENERATED COHORTS']
    for row in summary['gap_groups']:
        lines.append(f"{row['variant']}: observed {row['observed']:+.2f}; generated mean {row['generated_mean']:+.2f}; 95% {row['simulation_95_interval']}; fraction >= observed {row['fraction_at_or_above_observed']:.4f}; fraction reversed {row['fraction_negative']:.4f}.")
    lines += ['', 'FULL-SCORE DISCREPANCY AND MODEL-NOISE REFERENCE',
        'Actor  Profile             Observed   Simulated    Score MAE  Noise MAE  Fraction noise MAE >= observed']
    for row in summary['score_groups']:
        lines.append(f"{row['variant']:5s}  {row['profile']:18s} {row['score']['observed']:9.2f} {row['score']['generated_mean']:11.2f} {row['observed_individual_MAE']:12.2f} {row['model_noise_MAE_reference']['generated_mean']:10.2f} {row['model_noise_MAE_reference']['fraction_at_or_above_observed']:9.4f}")
    lines += ['', '25-TRIAL SCORE WINDOWS: LOW AND DUAL GROUPS',
        'Actor  Profile             Trials       Observed  Generated   95% generated cohort score interval']
    for row in summary['window_groups']:
        if row['profile'] in ('Dual-regime', 'Low-expression'):
            values = row['metrics']['score']
            lines.append(f"{row['variant']:5s}  {row['profile']:18s} {row['first']:3d}-{row['last']:<3d} {values['observed']:11.2f} {values['generated_mean']:10.2f} {values['simulation_95_interval']}")
    lines += ['', 'PAST-ONLY LOCAL REWARD DECOMPOSITION (FULL-FIT RECONSTRUCTION)',
        'Observed reward - policy expected reward = reward residual + choice-value residual.',
        'This concerns observed historical states, not the fresh-score error.',
        'Actor  Profile              Reward residual   Choice-value residual  Choice loss']
    for row in summary['local_groups']:
        if row['role'] == 'full' and row['first'] == 1 and row['last'] == 200:
            m = row['metrics']
            lines.append(f"{row['variant']:5s}  {row['profile']:18s} {m['reward_residual']['mean']:+17.2f} {m['choice_value_residual']['mean']:+23.2f} {m['choice_loss']['mean']:12.5f}")
    lines += ['', 'HELD-OUT CONTINUATIONS: ALL PARTICIPANTS, TRAIN-THROUGH-150 FITS',
        'Free branches use exact prefix-filtered environment uncertainty and their own generated feedback.',
        'Conditioned forecasts see actual intermediate feedback; the synthetic reference calibrates this advantage.',
        'Actor  Horizon    Free loss   Cond loss   Expected gap   Excess gap [participant bootstrap 95%]    Score coverage']
    for row in summary['continuation_groups']:
        if row['profile'] == 'all':
            m = row['metrics']
            lines.append(f"{row['variant']:5s} {row['horizon']:7d} {m['free_choice_loss']['mean']:12.6f} {m['conditioned_choice_loss']['mean']:11.6f} {m['model_expected_information_gap']['mean']:14.6f} {m['excess_information_gap']['mean']:+12.6f} {m['excess_information_gap']['participant_bootstrap_95']} {m['score_interval_coverage']['mean']:9.4f}")
    lines += ['', 'INTERPRETATION BOUNDARY',
        'One-step free/conditioned identity, source held-out likelihood and source fresh totals are enforced.',
        'A smaller gap alone does not establish improvement: absolute loss and score calibration matter.',
        'ENVIRONMENT_EVIDENCE.json records why historical seeds/paths were not recovered.',
        'summary.json retains every profile, local phase, behaviour window and person-level drift result.',
        'jobs retain exact prefix probabilities, conditional comparisons, endpoint replicas and full branch trajectory hashes.',
        '', 'LIMITS', *('- ' + x for x in summary['limits'])]
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def verify(root, workers):
    manifest, _ = load(root)
    hashes = run_stage(root, workers, replay=True)
    require(checked(read(root / 'summary.json')) == seal(summarize(root, False)), 'Summary replay differs')
    evidence_dir = root / 'provenance/evidence'
    expected_evidence = seal(environment_evidence((evidence_dir / 'PsychoPy_MAB_TBS_supplied_20261122.py').read_text(),
        read(evidence_dir / 'source_contract_audit.json')))
    require(read(root / 'ENVIRONMENT_EVIDENCE.json') == expected_evidence, 'Environment evidence replay differs')
    hashes.update(manifest['files_sha256'])
    for name in ('summary.json', 'REPORT.txt', 'ENVIRONMENT_EVIDENCE.json', 'PREFLIGHT.json'):
        hashes[name] = sha(root / name)
    write(root / 'VERIFICATION.json', seal({'manifest_sha256': manifest['sha256'], 'verified': True,
        'full_jobs_replayed': len(read(root / 'inputs/participants.json')), 'files_sha256': hashes,
        'scope': 'Every local probability/decomposition, source-score replay, generated continuation trajectory hash, endpoint/reference calculation, evidence and summary replayed exactly. Actor parameters are not refitted.'}))
    n = len(read(root / 'inputs/participants.json'))
    write(root / 'status.json', {'status': 'complete', 'verified': True, 'completed_jobs': n, 'total_jobs': n, 'engineering': manifest['engineering']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--stage', choices=('prepare', 'preflight', 'run', 'summarize', 'verify', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--engineering', action='store_true')
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    root = args.output_dir.resolve()
    if args.stage == 'prepare' or args.stage == 'all' and not (root / 'manifest.json').exists():
        prepare(root, args.source.resolve(), args.engineering)
        if args.stage == 'prepare':
            return
    with lease(root / '.runner.lock'):
        manifest, _ = load(root)
        require(args.engineering == manifest['engineering'], 'Engineering/scientific mode mismatch')
        status = read(root / 'status.json')
        if args.stage == 'all' and status['status'] == 'complete' and status['verified']:
            verification = checked(read(root / 'VERIFICATION.json'))
            require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'], 'Verification scope changed')
            for name, expected in verification['files_sha256'].items():
                require(sha(root / name) == expected, 'Verified artifact changed: ' + name)
            print('Already complete and verified; matching results reused unchanged.', flush=True)
            return
        try:
            if args.stage in ('preflight', 'all'):
                run_stage(root, args.workers, preflight=True)
            if args.stage in ('run', 'all'):
                preflight = checked(read(root / 'PREFLIGHT.json'))
                require(preflight['ready'] and preflight['manifest_sha256'] == manifest['sha256'], 'Complete preflight first')
                run_stage(root, args.workers)
            if args.stage in ('summarize', 'all'):
                summarize(root)
            if args.stage in ('verify', 'all'):
                verify(root, args.workers)
        except BaseException as error:
            previous = read(root / 'status.json')
            write(root / 'status.json', {**previous, 'status': 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                'verified': False, 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
