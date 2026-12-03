#!/usr/bin/env python3
"""Exploratory TBS feature ablations using the frozen, received v2 runtime.

Example (the local .venv matches the server's NumPy/SciPy versions):
  .venv/bin/python -B scripts/tbs_feature_ablation.py --workers 4

Fits prefixes ending at trials 64/96/128 and forecasts the next 64 trials.
No simulation, actor replacement, assistance, or tuning on held-out scores.
Completed participant jobs resume only with identical code/configuration.
"""
import argparse
from collections import Counter
import concurrent.futures
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'profile-fidelity-v2-received/fidelity-v2-tbs-results'
DEFAULT_OUTPUT = ROOT / 'reports/profile-fidelity-v2/tbs-ablation'
VERSION = 'tbs-feature-ablation-1.0'
PROFILES = ('MAB-specialised', 'TBS-specialised', 'Dual-regime', 'Low-expression')
EXTRAS = ('previous_risky_x_gain', 'lag2_risky', 'session_progress')
SPECS = {
    'legacy': {'base': 'legacy', 'extras': [], 'progress_penalty': 1.},
    'latent_pair': {'base': 'latent_pair', 'extras': [], 'progress_penalty': 1.},
    'goal_pair': {'base': 'goal_pair', 'extras': [], 'progress_penalty': 1.},
    'goal_previous_gain': {'base': 'goal_pair', 'extras': [EXTRAS[0]], 'progress_penalty': 1.},
    'goal_lag2': {'base': 'goal_pair', 'extras': [EXTRAS[1]], 'progress_penalty': 1.},
    'goal_progress': {'base': 'goal_pair', 'extras': [EXTRAS[2]], 'progress_penalty': 1.},
    'goal_history_no_progress': {'base': 'goal_pair', 'extras': list(EXTRAS[:2]), 'progress_penalty': 1.},
    'goal_history_pair': {'base': 'goal_pair', 'extras': list(EXTRAS), 'progress_penalty': 1.},
    'goal_history_progress_ridge10': {'base': 'goal_pair', 'extras': list(EXTRAS), 'progress_penalty': 10.},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(value):
    return {**value, 'sha256': digest(value)}


def checked(value):
    require(value['sha256'] == digest({k: v for k, v in value.items() if k != 'sha256'}), 'Broken checkpoint seal')
    return value


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@contextlib.contextmanager
def lease(path):
    with Path(path).open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another coordinator owns this output directory') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def frozen_model(source):
    runtime = Path(source).resolve() / 'provenance/runtime'
    sys.path.insert(0, str(runtime))
    model = importlib.import_module('socratic_prototype.reconstruction.tbs_structure')
    require(Path(model.__file__).resolve().is_relative_to(runtime), 'A different TBS runtime is already imported; use a fresh process')
    return model


def validate_source(source):
    source = Path(source)
    manifest = checked(read(source / 'manifest.json'))
    verification = checked(read(source / 'VERIFICATION.json'))
    require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'], 'Source is not verified')
    require(not manifest['engineering'], 'Use the completed scientific cohort')
    for rel, expected in verification['files_sha256'].items():
        require(sha(source / rel) == expected, 'Changed source artifact: ' + rel)
    runtime = source / 'provenance/runtime/socratic_prototype'
    for rel, expected in manifest['implementation']['runtime_files'].items():
        require(sha(runtime / rel) == expected, 'Changed frozen runtime: ' + rel)
    actors = read(source / 'participants.json')
    histories = read(source / 'histories.json')
    require(digest(actors) == manifest['actors_sha256'] and digest(histories) == manifest['histories_sha256'], 'Changed source cohort')
    require(len(actors) == len(histories) == 60, 'Expected the common-60 cohort')
    packages = {key: importlib.metadata.version(key) for key in ('numpy', 'scipy')}
    require(packages == manifest['implementation']['packages'], 'Use the frozen NumPy/SciPy versions: ' + str(manifest['implementation']['packages']))
    return manifest, actors, histories, packages


def feature_names(model, variant):
    spec = SPECS[variant]
    return list(model.feature_names(spec['base'])) + spec['extras']


def matrix(model, history, variant):
    """Build prospective features; gains constrain fitting, never prediction."""
    names = feature_names(model, variant)
    spec = SPECS[variant]
    source_variant = 'goal_history_pair' if spec['base'] == 'goal_pair' else spec['base']
    positions = [model.feature_names(source_variant).index(name) for name in names]
    x, y, gains, indices, blocks, past = [], [], [], [], [], []
    for row in history:
        if not row['timed_out'] and row.get('choice') in ('safe', 'risky'):
            event = model.evaluation('TBS', row)
            designs = [model.features(source_variant, event, past, pair) for pair in model.PAIRS]
            x.append([[values[i] for i in positions] for values in designs])
            y.append(int(row['choice'] == 'risky'))
            gains.append([[model.latent.gain_probability(pair, side, row['outcome']) for side in (0, 1)] for pair in model.PAIRS])
            indices.append(row['index'])
            blocks.append(row['block'])
        past.append(row)
    return {'x': np.asarray(x), 'y': np.asarray(y), 'gains': np.asarray(gains),
            'indices': np.asarray(indices), 'blocks': np.asarray(blocks), 'names': names}


def select_matrix(full, names):
    positions = [full['names'].index(name) for name in names]
    return {**full, 'x': full['x'][:, :, positions], 'names': names}


def penalty_for(names, variant):
    penalty = np.array([.001] + [1.] * len(names))
    if 'session_progress' in names:
        penalty[1 + names.index('session_progress')] = SPECS[variant]['progress_penalty']
    return penalty


def fit_matrix(model, data, variant, cutoff):
    training = data['indices'] <= cutoff
    x = np.ascontiguousarray(data['x'][training])
    y, gains = data['y'][training], data['gains'][training]
    require(len(y) >= 20, 'Insufficient training choices')
    means = x.mean(axis=(0, 1))
    scales = x.reshape(-1, x.shape[-1]).std(axis=0, ddof=1)
    scales[scales < 1e-12] = 1.
    z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - means) / scales], axis=2)
    penalty = penalty_for(data['names'], variant)
    results, messages = [], []
    for intercept in (0., -1., 1.):
        start = np.zeros(z.shape[-1])
        start[0] = intercept
        result = minimize(model.latent.objective, start, args=(z, y, gains, penalty), jac=True,
                          method='L-BFGS-B', options=dict(maxiter=1500, ftol=1e-12, gtol=1e-7))
        messages.append(str(result.message))
        if result.success and math.isfinite(result.fun):
            results.append(result)
    require(bool(results), 'No converged fit: ' + variant)
    best = min(results, key=lambda r: r.fun)
    parameters = {'features': data['names'], 'intercept': float(best.x[0]),
                  'coefficients': best.x[1:].tolist(), 'means': means.tolist(), 'scales': scales.tolist()}
    return parameters, {'converged': True, 'converged_starts': len(results), 'optimizer_messages': messages,
                        'penalized_joint_nll': float(best.fun), 'training_choices': len(y)}


def probabilities(data, parameters):
    z = (data['x'] - np.asarray(parameters['means'])) / np.asarray(parameters['scales'])
    return expit(parameters['intercept'] + z @ np.asarray(parameters['coefficients'])).mean(axis=1)


def predict_rows(data, parameters, cutoff, horizon):
    predicted = probabilities(data, parameters)
    selected = (data['indices'] > cutoff) & (data['indices'] <= cutoff + horizon)
    rows = []
    for i in np.flatnonzero(selected):
        p, y = float(predicted[i]), int(data['y'][i])
        true_probability = p if y else 1 - p
        rows.append({'index': int(data['indices'][i]), 'block': int(data['blocks'][i]),
                     'observed_risky': y, 'risky_probability': p,
                     'choice_log_loss': -math.log(max(1e-12, true_probability)), 'brier': (p - y) ** 2,
                     'true_choice_probability': true_probability})
    require(bool(rows), 'No forecast choices')
    return rows


def forecast_diagnostics(data, parameters, rows, cutoff):
    train = data['x'][data['indices'] <= cutoff]
    test = data['x'][(data['indices'] > cutoff) & (data['indices'] <= rows[-1]['index'])]
    low, high = train.min(axis=(0, 1)), train.max(axis=(0, 1))
    outside = ((test < low) | (test > high)).any(axis=1).mean(axis=0)
    return {'choices': len(rows), 'mean_choice_log_loss': float(np.mean([r['choice_log_loss'] for r in rows])),
            'mean_brier': float(np.mean([r['brier'] for r in rows])),
            'observed_risky_rate': float(np.mean([r['observed_risky'] for r in rows])),
            'predicted_risky_rate': float(np.mean([r['risky_probability'] for r in rows])),
            'minimum_true_choice_probability': min(r['true_choice_probability'] for r in rows),
            'true_choice_probability_below_01': sum(r['true_choice_probability'] < .01 for r in rows),
            'true_choice_probability_below_001': sum(r['true_choice_probability'] < .001 for r in rows),
            'feature_outside_training_range_fraction': dict(zip(data['names'], map(float, outside)))}


def run_participant(payload):
    source, actor, history, cutoffs, horizon = payload
    model = frozen_model(source)
    all_goal = matrix(model, history, 'goal_history_pair')
    matrices = {'legacy': matrix(model, history, 'legacy'), 'latent_pair': matrix(model, history, 'latent_pair')}
    for variant in SPECS:
        if variant not in matrices:
            matrices[variant] = select_matrix(all_goal, feature_names(model, variant))
    saved = checked(read(Path(source) / 'jobs' / (actor['id'] + '.json')))
    references = {x['variant']: x for x in saved['result']['models']}
    forecasts = []
    started = time.monotonic()
    for cutoff in cutoffs:
        for variant in SPECS:
            data = matrices[variant]
            if variant == 'legacy':
                parameters, fit = model.fit([r for r in history if r['index'] <= cutoff], 'legacy')
                parameters = {**parameters, 'features': feature_names(model, variant)}
            else:
                parameters, fit = fit_matrix(model, data, variant, cutoff)
            rows = predict_rows(data, parameters, cutoff, horizon)
            reproduction = None
            if cutoff == 128 and variant in references:
                ref = [r for r in references[variant]['prediction'] if r['index'] <= cutoff + horizon]
                require([r['index'] for r in rows] == [r['index'] for r in ref], 'Reference forecast indices differ')
                reproduction = max(abs(a['risky_probability'] - b['risky_probability']) for a, b in zip(rows, ref))
                require(reproduction < 1e-6, 'Frozen baseline prediction not reproduced: ' + actor['id'] + ' ' + variant)
            diagnostics = forecast_diagnostics(data, parameters, rows, cutoff)
            forecasts.append({'variant': variant, 'cutoff': cutoff, 'horizon': horizon, 'parameters': parameters,
                              'fit': fit, 'diagnostics': diagnostics, 'prediction': rows,
                              'v2_reference_max_probability_error': reproduction})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'forecasts': forecasts,
            'elapsed_seconds': time.monotonic() - started}


def paired(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261130)
    boot = a[rng.integers(0, len(a), (20000, len(a)))].mean(axis=1)
    return {'participants': len(a), 'mean_difference': float(a.mean()),
            'bootstrap_95_interval': np.quantile(boot, [.025, .975]).tolist(),
            'improved': int((a < 0).sum()), 'worse': int((a > 0).sum()), 'tied': int((a == 0).sum())}


def summarize(results, manifest):
    indexed = {(j['participant'], f['cutoff'], f['variant']): f for j in results for f in j['forecasts']}
    groups, comparisons, worst = [], [], []
    for cutoff in manifest['configuration']['cutoffs']:
        for profile in ('all', *PROFILES):
            subset = [j for j in results if profile == 'all' or j['profile'] == profile]
            if not subset:
                continue
            for variant in SPECS:
                fs = [indexed[j['participant'], cutoff, variant] for j in subset]
                ds = [f['diagnostics'] for f in fs]
                groups.append({'cutoff': cutoff, 'profile': profile, 'variant': variant, 'participants': len(fs),
                    **{key: float(np.mean([d[key] for d in ds])) for key in ('mean_choice_log_loss', 'mean_brier', 'observed_risky_rate', 'predicted_risky_rate')},
                    'choices_with_true_probability_below_01': sum(d['true_choice_probability_below_01'] for d in ds),
                    'participants_with_true_probability_below_01': sum(d['true_choice_probability_below_01'] > 0 for d in ds)})
                for baseline in ('legacy', 'goal_pair', 'goal_history_pair'):
                    if variant == baseline:
                        continue
                    comparison = paired([indexed[j['participant'], cutoff, variant]['diagnostics']['mean_choice_log_loss']
                                         - indexed[j['participant'], cutoff, baseline]['diagnostics']['mean_choice_log_loss'] for j in subset])
                    comparisons.append({'cutoff': cutoff, 'profile': profile, 'candidate': variant, 'baseline': baseline, **comparison})
        for j in results:
            baseline = indexed[j['participant'], cutoff, 'legacy']['diagnostics']['mean_choice_log_loss']
            for variant in SPECS:
                f = indexed[j['participant'], cutoff, variant]
                worst.append({'participant': j['participant'], 'profile': j['profile'], 'cutoff': cutoff,
                              'variant': variant, 'loss_minus_legacy': f['diagnostics']['mean_choice_log_loss'] - baseline,
                              **f['diagnostics']})
    repro = [f['v2_reference_max_probability_error'] for j in results for f in j['forecasts'] if f['v2_reference_max_probability_error'] is not None]
    return {'manifest_sha256': manifest['sha256'], 'participants': len(results), 'groups': groups,
            'paired_comparisons': comparisons, 'individual': worst,
            'worst_prediction_deteriorations': sorted(worst, key=lambda x: x['loss_minus_legacy'], reverse=True)[:30],
            'v2_baselines_reproduced': len(repro), 'v2_max_probability_error': max(repro) if repro else None,
            'limits': manifest['limits']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--participants', nargs='+', help='Optional explicit participant IDs for an engineering subset')
    parser.add_argument('--cutoffs', nargs='+', type=int, default=[64, 96, 128])
    parser.add_argument('--horizon', type=int, default=64)
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    require(args.horizon >= 8 and args.horizon % 8 == 0, 'Use a whole-block forecast horizon')
    require(len(set(args.cutoffs)) == len(args.cutoffs) and all(c >= 32 and c % 8 == 0 and c + args.horizon <= 192 for c in args.cutoffs), 'Invalid chronological cutoffs')
    source = args.source_root.resolve()
    source_manifest, actors, histories, packages = validate_source(source)
    if args.participants:
        require(len(set(args.participants)) == len(args.participants), 'Duplicate participant IDs')
        require(set(args.participants) <= {a['id'] for a in actors}, 'Unknown participant')
        actors = [a for a in actors if a['id'] in args.participants]
    configuration = {'participants': [a['id'] for a in actors], 'cutoffs': args.cutoffs, 'horizon': args.horizon,
                     'variants': SPECS, 'starts': [0., -1., 1.], 'maxiter': 1500, 'intercept_penalty': .001,
                     'slope_penalty': 1., 'training_only_standardization': True,
                     'selection': 'No automatic model selection, actor promotion, or profile/score targets.'}
    manifest = seal({'version': VERSION, 'source_manifest_sha256': source_manifest['sha256'],
                     'runner_sha256': sha(__file__), 'source_runtime': source_manifest['implementation']['runtime_files'],
                     'packages': packages, 'configuration': configuration, 'engineering': bool(args.participants),
                     'limits': ['Exploratory analysis motivated by previously inspected v2 outcomes; no untouched validation claim.',
                         'Fixed ridge-10 progress sensitivity is not a cross-validated hyperparameter choice.',
                         'Forecast windows overlap; report each cutoff separately and do not count them as independent participants.',
                         'Participant bootstrap intervals use 20000 resamples, seed 20261130, and are not multiplicity-adjusted.',
                         'Profile labels enter reporting only. Every participant is retained, including E007.',
                         'Missing offers remain uniformly marginalized; current gains constrain training only.',
                         'No score simulations or mechanistic recovery in this diagnostic round.']})
    output = args.output_dir.resolve()
    require(not output.is_relative_to(source) and not source.is_relative_to(output), 'Keep diagnostic output separate from the source export')
    output.mkdir(parents=True, exist_ok=True)
    with lease(output / '.runner.lock'):
        path = output / 'manifest.json'
        if path.exists():
            require(checked(read(path)) == manifest, 'Resume refused: code, inputs, packages or configuration changed; choose a fresh output directory')
        else:
            require(not any(p.name != '.runner.lock' for p in output.iterdir()), 'Use an empty output directory')
            write(path, manifest)
        results, todo = [], []
        for actor in actors:
            path = output / 'jobs' / (actor['id'] + '.json')
            if path.exists():
                saved = checked(read(path))
                require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong participant checkpoint scope')
                results.append(saved['result'])
            else:
                todo.append(actor)
        write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_participant, (str(source), a, histories[a['id']], args.cutoffs, args.horizon)): a for a in todo}
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    write(output / 'jobs' / (result['participant'] + '.json'), seal({'manifest_sha256': manifest['sha256'], 'result': result}))
                    results.append(result)
                    write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
                    print(f"Completed {result['participant']} ({len(results)}/{len(actors)}) in {result['elapsed_seconds']:.1f}s", flush=True)
            results.sort(key=lambda r: r['participant'])
            summary = summarize(results, manifest)
            write(output / 'summary.json', seal(summary))
            write(output / 'status.json', {'status': 'complete', 'completed_participants': len(results), 'total_participants': len(actors),
                                          'fits': sum(len(j['forecasts']) for j in results), 'v2_baselines_reproduced': summary['v2_baselines_reproduced'],
                                          'engineering': manifest['engineering']})
            for group in summary['groups']:
                if group['profile'] == 'all':
                    print(group['cutoff'], group['variant'], f"{group['mean_choice_log_loss']:.6f}", flush=True)
        except BaseException as error:
            write(output / 'status.json', {'status': 'failed', 'completed_participants': len(results), 'total_participants': len(actors), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
