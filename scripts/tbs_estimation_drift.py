#!/usr/bin/env python3
"""Compare fixed TBS features under joint versus marginal-choice estimation.

Separate prefix prediction, conditional continuation diagnostics, and full-history
fresh reconstruction. Run with the frozen .venv, after the earlier ablation and
fresh-fidelity comparisons. Outputs are resumable and never install actors.
"""
import argparse
import concurrent.futures
import math
import os
from pathlib import Path
from statistics import mean
import time

import tbs_feature_ablation as ab
import tbs_fresh_fidelity as fresh
import tbs_rollout_diagnostics as rollout
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/profile-fidelity-v2/tbs-estimation-drift'
FEATURES = ('goal_pair', 'goal_previous_gain')
OBJECTIVES = ('joint', 'choice')
CUTOFFS = (64, 96, 128)
require, read, checked, write, seal, sha = ab.require, ab.read, ab.checked, ab.write, ab.seal, ab.sha


def choice_objective(beta, z, y, penalty):
    """Uniform offer mixture: -log(mean_pair P(observed choice | pair))."""
    logits = z @ beta
    chosen = np.where(y[:, None] == 1, -np.logaddexp(0, -logits), -np.logaddexp(0, logits))
    total = logsumexp(chosen, axis=1)
    weights = np.exp(chosen - total[:, None])
    derivative = weights * (y[:, None] - expit(logits))
    value = -float((total - math.log(z.shape[1])).sum()) + .5 * float(np.dot(penalty * beta, beta))
    gradient = -(z * derivative[:, :, None]).sum(axis=(0, 1)) + penalty * beta
    return value, gradient


def fit(model, data, feature_set, objective, cutoff):
    require(objective in OBJECTIVES, 'Unknown fitting objective')
    if objective == 'joint':
        parameters, diagnostic = ab.fit_matrix(model, data, feature_set, cutoff)
        diagnostic = {**diagnostic, 'objective': objective, 'penalized_objective': diagnostic['penalized_joint_nll']}
    else:
        selected = data['indices'] <= cutoff
        x, y = np.ascontiguousarray(data['x'][selected]), data['y'][selected]
        require(len(y) >= 20, 'Insufficient choices')
        means = x.mean(axis=(0, 1))
        scales = x.reshape(-1, x.shape[-1]).std(axis=0, ddof=1)
        scales[scales < 1e-12] = 1.
        z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - means) / scales], axis=2)
        penalty = ab.penalty_for(data['names'], feature_set)
        results, messages = [], []
        for intercept in (0., -1., 1.):
            start = np.zeros(z.shape[-1])
            start[0] = intercept
            result = minimize(choice_objective, start, args=(z, y, penalty), jac=True, method='L-BFGS-B',
                              options=dict(maxiter=1500, ftol=1e-12, gtol=1e-7))
            messages.append(str(result.message))
            if result.success and math.isfinite(result.fun):
                results.append(result)
        require(bool(results), 'Choice-only fit failed')
        best = min(results, key=lambda r: r.fun)
        parameters = {'features': data['names'], 'intercept': float(best.x[0]), 'coefficients': best.x[1:].tolist(),
                      'means': means.tolist(), 'scales': scales.tolist()}
        diagnostic = {'objective': objective, 'converged': True, 'converged_starts': len(results),
                      'optimizer_messages': messages, 'training_choices': len(y), 'penalized_objective': float(best.fun)}
    # Re-evaluate the saved solution rather than accepting the optimizer value.
    selected = data['indices'] <= cutoff
    x = np.ascontiguousarray(data['x'][selected])
    z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - parameters['means']) / parameters['scales']], axis=2)
    beta = np.array([parameters['intercept'], *parameters['coefficients']])
    penalty = ab.penalty_for(data['names'], feature_set)
    if objective == 'joint':
        value, _ = model.latent.objective(beta, z, data['y'][selected], data['gains'][selected], penalty)
    else:
        value, _ = choice_objective(beta, z, data['y'][selected], penalty)
    require(math.isclose(value, diagnostic['penalized_objective'], rel_tol=1e-12, abs_tol=1e-9), 'Fit objective recomputation failed')
    return parameters, {**diagnostic, 'objective_recomputed': True}


def validate_previous(path, source_manifest):
    manifest = checked(read(path / 'manifest.json'))
    require(manifest['source_manifest_sha256'] == source_manifest['sha256'] and not manifest['engineering'], 'Wrong previous scientific run')
    require(read(path / 'status.json')['status'] == 'complete', 'Previous run incomplete')
    if (path / 'VERIFICATION.json').exists():
        verification = checked(read(path / 'VERIFICATION.json'))
        require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'], 'Previous verification scope changed')
        for name, expected in verification['files_sha256'].items():
            require(sha(path / name) == expected, 'Changed previous artifact: ' + name)
    return manifest


def run_person(payload):
    source, prior_ablation, prior_fresh, actor, history, fresh_repeats, branch_repeats = payload
    started = time.monotonic()
    model = ab.frozen_model(source)
    source_manifest = checked(read(Path(source) / 'manifest.json'))
    aj = checked(read(Path(prior_ablation) / 'jobs' / (actor['id'] + '.json')))['result']
    fj = checked(read(Path(prior_fresh) / 'jobs' / (actor['id'] + '.json')))['result']
    previous_forecasts = {(f['cutoff'], f['variant']): f for f in aj['forecasts']}
    previous_full = {m['variant']: m for m in fj['models']}
    all_goal = ab.matrix(model, history, 'goal_history_pair')
    matrices = {name: ab.select_matrix(all_goal, ab.feature_names(model, name)) for name in FEATURES}
    empirical = fresh.empirical_metrics(history)
    prefix_results, full_results = [], []
    reference_errors, projection_errors = [], []
    spot_replays = 0
    seed_prefix = source_manifest['configuration']['seed']
    for feature_set in FEATURES:
        data = matrices[feature_set]
        for objective in OBJECTIVES:
            for cutoff in CUTOFFS:
                parameters, diagnostic = fit(model, data, feature_set, objective, cutoff)
                prediction = ab.predict_rows(data, parameters, cutoff, 64)
                if objective == 'joint':
                    reference = previous_forecasts[cutoff, feature_set]['prediction']
                    require([r['index'] for r in prediction] == [r['index'] for r in reference], 'Changed forecast denominator')
                    error = max(abs(a['risky_probability'] - b['risky_probability']) for a, b in zip(prediction, reference))
                    require(error < 1e-6, 'Joint prefix reference differs')
                    reference_errors.append(error)
                embedded = rollout.embed_parameters(model, parameters)
                projected = model.predictive(history, 'goal_history_pair', embedded, cutoff=cutoff)
                projected = [r for r in projected if r['index'] <= cutoff + 64]
                error = max(abs(a['risky_probability'] - b['risky_probability']) for a, b in zip(prediction, projected))
                require(error < 1e-12, 'Policy embedding changes prefix probabilities')
                projection_errors.append(error)
                omission = (sum(r['timed_out'] for r in history[:cutoff]) + .5) / (cutoff + 1)
                anchors = []
                for start in range(cutoff, cutoff + 64):
                    position = start % 8 + 1
                    if position not in rollout.HORIZONS:
                        continue
                    seeds = [f'estimation-drift-v1:{actor["id"]}:{cutoff}:{start + 1}:{r}' for r in range(branch_repeats)]
                    anchors.extend(rollout.anchor_diagnostics(model, embedded, history, start, seeds, omission, rollout.HORIZONS[position]))
                drift = rollout.summarize_anchors(anchors)
                # Keep aggregate calibration draws; raw rows still retain all
                # observed endpoints and model probabilities/state forecasts.
                for row in anchors:
                    row.pop('reference_gap_replicates')
                prefix_results.append({'feature_set': feature_set, 'objective': objective, 'cutoff': cutoff,
                    'parameters': parameters, 'fit': diagnostic, 'prediction': prediction,
                    'mean_choice_loss': mean(r['choice_log_loss'] for r in prediction),
                    'mean_brier': mean(r['brier'] for r in prediction), 'drift': drift, 'anchors': anchors})
            parameters, diagnostic = fit(model, data, feature_set, objective, 192)
            embedded = rollout.embed_parameters(model, parameters)
            omission = (sum(r['timed_out'] for r in history) + .5) / 193
            if objective == 'joint':
                reference = previous_full[feature_set]
                draws = reference['draws'][:fresh_repeats]
                require([d['repeat'] for d in draws] == list(range(fresh_repeats)), 'Incomplete joint source simulations')
            else:
                draws = []
                for repeat in range(fresh_repeats):
                    h, native = model.simulate(embedded, 'goal_history_pair', f'{seed_prefix}:{actor["id"]}:{repeat}', omission)
                    draws.append({'repeat': repeat, **fresh.metrics(h, native)})
            for repeat in fresh.replay_indices(fresh_repeats):
                h, native = model.simulate(embedded, 'goal_history_pair', f'{seed_prefix}:{actor["id"]}:{repeat}', omission)
                fresh.close_metrics(fresh.metrics(h, native), {key: draws[repeat][key] for key in fresh.METRICS})
                spot_replays += 1
            full_results.append({'feature_set': feature_set, 'objective': objective, 'parameters': parameters,
                                 'fit': diagnostic, 'draw_source': 'previous verified joint draws' if objective == 'joint' else 'new choice-only draws', 'draws': draws})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'empirical': empirical,
            'prefix_fits': prefix_results, 'full_fits': full_results,
            'joint_prefix_references_reproduced': len(reference_errors),
            'maximum_joint_reference_probability_error': max(reference_errors),
            'maximum_projection_probability_error': max(projection_errors), 'fresh_spot_replays': spot_replays,
            'elapsed_seconds': time.monotonic() - started}


def summarize(results, manifest):
    prediction_groups, prediction_comparisons, drift_groups, drift_comparisons = [], [], [], []
    fresh_groups, fresh_comparisons, individuals = [], [], []
    prefix = {(j['participant'], f['feature_set'], f['objective'], f['cutoff']): f for j in results for f in j['prefix_fits']}
    full = {(j['participant'], f['feature_set'], f['objective']): f for j in results for f in j['full_fits']}
    for j in results:
        for feature in FEATURES:
            for objective in OBJECTIVES:
                f = full[j['participant'], feature, objective]
                values = {}
                for metric in fresh.METRICS:
                    samples = np.array([d[metric] for d in f['draws']])
                    low, high = np.quantile(samples, [.025, .975])
                    average = float(samples.mean())
                    observed = j['empirical'][metric]
                    values[metric] = {'observed': observed, 'simulated_mean': average,
                        'absolute_error': abs(average - observed), 'simulation_95_interval': [float(low), float(high)],
                        'covered': bool(low <= observed <= high)}
                individuals.append({'participant': j['participant'], 'profile': j['profile'], 'feature_set': feature,
                                    'objective': objective, 'fresh_metrics': values})
    index = {(r['participant'], r['feature_set'], r['objective']): r for r in individuals}
    for profile in ('all', *ab.PROFILES):
        subset = [j for j in results if profile == 'all' or j['profile'] == profile]
        if not subset:
            continue
        for feature in FEATURES:
            for cutoff in CUTOFFS:
                for objective in OBJECTIVES:
                    fs = [prefix[j['participant'], feature, objective, cutoff] for j in subset]
                    prediction_groups.append({'profile': profile, 'feature_set': feature, 'objective': objective, 'cutoff': cutoff,
                        'participants': len(fs), 'mean_choice_loss': mean(f['mean_choice_loss'] for f in fs), 'mean_brier': mean(f['mean_brier'] for f in fs)})
                    for position, horizons in rollout.HORIZONS.items():
                        for horizon in horizons:
                            ds = [next(d for d in f['drift'] if d['anchor_position'] == position and d['horizon'] == horizon) for f in fs]
                            reference = np.mean([d['reference_gap_replicates'] for d in ds], axis=0)
                            drift_groups.append({'profile': profile, 'feature_set': feature, 'objective': objective, 'cutoff': cutoff,
                                'anchor_position': position, 'horizon': horizon, 'participants': len(ds),
                                **{key: mean(d[key] for d in ds) for key in ('free_choice_loss', 'conditioned_choice_loss', 'observed_information_gap',
                                    'model_expected_information_gap', 'excess_information_gap', 'free_brier', 'conditioned_brier', 'points_mae', 'points_interval_coverage')},
                                'reference_information_gap_95_interval': np.quantile(reference, [.025, .975]).tolist(),
                                'excess_gap_participant_bootstrap': ab.paired([d['excess_information_gap'] for d in ds])})
                differences = [prefix[j['participant'], feature, 'choice', cutoff]['mean_choice_loss']
                               - prefix[j['participant'], feature, 'joint', cutoff]['mean_choice_loss'] for j in subset]
                prediction_comparisons.append({'profile': profile, 'feature_set': feature, 'cutoff': cutoff,
                                               'direction': 'choice objective minus joint objective', **ab.paired(differences)})
                for position, horizons in rollout.HORIZONS.items():
                    for horizon in horizons:
                        differences = []
                        for j in subset:
                            values = {obj: next(d for d in prefix[j['participant'], feature, obj, cutoff]['drift']
                                               if d['anchor_position'] == position and d['horizon'] == horizon) for obj in OBJECTIVES}
                            differences.append(values['choice']['free_choice_loss'] - values['joint']['free_choice_loss'])
                        drift_comparisons.append({'profile': profile, 'feature_set': feature, 'cutoff': cutoff,
                            'anchor_position': position, 'horizon': horizon, 'direction': 'choice minus joint free-forecast loss', **ab.paired(differences)})
            for objective in OBJECTIVES:
                rows = [index[j['participant'], feature, objective] for j in subset]
                fresh_groups.append({'profile': profile, 'feature_set': feature, 'objective': objective, 'participants': len(rows),
                    'metrics': {metric: {'mae': mean(r['fresh_metrics'][metric]['absolute_error'] for r in rows),
                        'observed_mean': mean(r['fresh_metrics'][metric]['observed'] for r in rows),
                        'simulated_mean': mean(r['fresh_metrics'][metric]['simulated_mean'] for r in rows),
                        'simulation_interval_coverage': mean(r['fresh_metrics'][metric]['covered'] for r in rows)} for metric in fresh.METRICS}})
            fresh_comparisons.append({'profile': profile, 'feature_set': feature, 'direction': 'choice minus joint absolute error',
                'metrics': {metric: ab.paired([index[j['participant'], feature, 'choice']['fresh_metrics'][metric]['absolute_error']
                                             - index[j['participant'], feature, 'joint']['fresh_metrics'][metric]['absolute_error'] for j in subset])
                            for metric in fresh.METRICS}})
    return {'manifest_sha256': manifest['sha256'], 'participants': len(results), 'prediction_groups': prediction_groups,
            'prediction_objective_comparisons': prediction_comparisons, 'drift_groups': drift_groups,
            'drift_objective_comparisons': drift_comparisons, 'fresh_groups': fresh_groups,
            'fresh_objective_comparisons': fresh_comparisons, 'individual': individuals, 'limits': manifest['limits']}


def report(output, summary, manifest, verification):
    lines = ['TBS ESTIMATION OBJECTIVE AND MULTI-STEP DRIFT', '=' * 78, '',
        f"Participants: {summary['participants']}; features held fixed; same priors, scaling and three starts.",
        f"Fresh runs/person/model: {manifest['configuration']['fresh_repeats']}; continuation replicas/anchor: {manifest['configuration']['branch_repeats']}.",
        'Joint = likelihood of choice and gain, with offers marginalized uniformly.',
        'Choice = likelihood of choice alone, with offers marginalized uniformly.', '',
        'CHRONOLOGICAL CHOICE LOSS (next 64 trials; lower is better)', '',
        f"{'Features':23s} {'Objective':10s} {'64':>10s} {'96':>10s} {'128':>10s}"]
    for feature in FEATURES:
        for objective in OBJECTIVES:
            gs = [next(g for g in summary['prediction_groups'] if g['profile'] == 'all' and g['feature_set'] == feature
                       and g['objective'] == objective and g['cutoff'] == cutoff) for cutoff in CUTOFFS]
            lines.append(f'{feature:23s} {objective:10s}' + ''.join(f"{g['mean_choice_loss']:10.6f}" for g in gs))
    lines += ['', 'CHOICE MINUS JOINT: PAIRED PREDICTION LOSS DIFFERENCES', '']
    for c in summary['prediction_objective_comparisons']:
        if c['profile'] == 'all':
            low, high = c['bootstrap_95_interval']
            lines.append(f"{c['feature_set']:23s} cutoff {c['cutoff']:3d}: {c['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}]; improved {c['improved']}/{c['participants']}")
    lines += ['', 'FRESH FULL-HISTORY RECONSTRUCTION: INDIVIDUAL ABSOLUTE ERRORS',
        'Rate errors in percentage points. These are not held-out forecasts.', '',
        f"{'Features':23s} {'Objective':10s} {'Score MAE':>11s} {'Attain pp':>11s} {'Risk pp':>10s} {'Final pp':>10s} {'Repeat pp':>10s}"]
    for g in summary['fresh_groups']:
        if g['profile'] == 'all':
            m = g['metrics']
            lines.append(f"{g['feature_set']:23s} {g['objective']:10s} {m['score']['mae']:11.2f}" + ''.join(f"{100 * m[k]['mae']:11.3f}" for k in ('attainment', 'risky_rate', 'final_risky_rate', 'choice_repeat_rate')))
    lines += ['', 'CHOICE MINUS JOINT: PAIRED FRESH ABSOLUTE-ERROR DIFFERENCES', '']
    for c in summary['fresh_objective_comparisons']:
        if c['profile'] == 'all':
            lines.append(c['feature_set'] + ':')
            for metric, v in c['metrics'].items():
                factor = 1 if metric == 'score' else 100
                low, high = v['bootstrap_95_interval']
                lines.append(f"  {metric:20s} {factor * v['mean_difference']:+9.3f} [{factor * low:+9.3f}, {factor * high:+9.3f}]; improved {v['improved']}/{v['participants']}")
    lines += ['', 'MULTI-STEP DIAGNOSTIC AT CUTOFF 128',
        'Anchors at block positions 1 and 5 share the same anchors across their horizons.',
        'Free loss uses model-generated feedback; conditioned loss uses recorded feedback.',
        'The gap includes the legitimate benefit of observing intermediate feedback.',
        'Excess gap subtracts the model-generated, leave-one-out calibration of that benefit.', '',
        f"{'Features':23s} {'Obj':6s} {'Pos':>3s} {'H':>2s} {'Free':>9s} {'Cond':>9s} {'Gap':>9s} {'Expected':>9s} {'Excess':>9s} {'Excess 95% interval':>25s}"]
    for g in summary['drift_groups']:
        if g['profile'] == 'all' and g['cutoff'] == 128:
            low, high = g['excess_gap_participant_bootstrap']['bootstrap_95_interval']
            lines.append(f"{g['feature_set']:23s} {g['objective']:6s} {g['anchor_position']:3d} {g['horizon']:2d} "
                f"{g['free_choice_loss']:9.5f} {g['conditioned_choice_loss']:9.5f} {g['observed_information_gap']:9.5f} "
                f"{g['model_expected_information_gap']:9.5f} {g['excess_information_gap']:9.5f} [{low:+.5f}, {high:+.5f}]")
    lines += ['', 'VALIDATION', f"Joint prefix forecasts reproduced: {verification['joint_prefix_references_reproduced']}.",
        f"Maximum joint reference probability difference: {verification['maximum_joint_reference_probability_error']:.3g}.",
        f"Maximum sampler embedding difference: {verification['maximum_projection_probability_error']:.3g}.",
        f"Fit objectives independently recomputed: {verification['fit_objectives_recomputed']}.",
        f"Fresh sessions spot-replayed: {verification['fresh_spot_replays']}.", '', 'LIMITS', *('- ' + s for s in summary['limits']), '',
        'See summary.json for all cutoffs, profiles, paired comparisons and state errors.',
        'Participant jobs retain fits, per-trial prefix forecasts, conditional anchors,',
        'model-generated gap calibration replicates and fresh-session metric draws.']
    (output / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ab.DEFAULT_SOURCE)
    parser.add_argument('--ablation-root', type=Path, default=fresh.DEFAULT_ABLATION)
    parser.add_argument('--fresh-root', type=Path, default=fresh.DEFAULT_OUTPUT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fresh-repeats', type=int, default=256)
    parser.add_argument('--branch-repeats', type=int, default=128)
    parser.add_argument('--participants', nargs='+', help='Optional engineering subset')
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    require(2 <= args.fresh_repeats <= 256 and args.branch_repeats >= 4, 'Invalid repetition count')
    source, prior_ablation, prior_fresh, output = [p.resolve() for p in (args.source_root, args.ablation_root, args.fresh_root, args.output_dir)]
    sm, actors, histories, packages = ab.validate_source(source)
    am, fm = validate_previous(prior_ablation, sm), validate_previous(prior_fresh, sm)
    require(am['runner_sha256'] == sha(ab.__file__) and fm['runner_sha256'] == sha(fresh.__file__), 'Previous helper implementation changed')
    require(am['configuration']['horizon'] == 64 and all(c in am['configuration']['cutoffs'] for c in CUTOFFS), 'Wrong prefix comparison scope')
    if args.participants:
        require(len(set(args.participants)) == len(args.participants) and set(args.participants) <= {a['id'] for a in actors}, 'Invalid participant IDs')
        actors = [a for a in actors if a['id'] in args.participants]
    for actor in actors:
        for path, manifest in ((prior_ablation, am), (prior_fresh, fm)):
            j = checked(read(path / 'jobs' / (actor['id'] + '.json')))
            require(j['manifest_sha256'] == manifest['sha256'] and j['result']['participant'] == actor['id'], 'Changed participant source')
    manifest = seal({'version': 'tbs-estimation-drift-1.0', 'runner_sha256': sha(__file__), 'rollout_sha256': sha(rollout.__file__),
        'ablation_runner_sha256': sha(ab.__file__), 'fresh_runner_sha256': sha(fresh.__file__), 'source_manifest_sha256': sm['sha256'],
        'ablation_manifest_sha256': am['sha256'], 'fresh_manifest_sha256': fm['sha256'], 'packages': packages,
        'configuration': {'participants': [a['id'] for a in actors], 'feature_sets': list(FEATURES), 'objectives': list(OBJECTIVES),
            'cutoffs': list(CUTOFFS), 'forecast_trials': 64,
            'horizons_by_anchor_position': {str(k): list(v) for k, v in rollout.HORIZONS.items()},
            'fresh_repeats': args.fresh_repeats, 'branch_repeats': args.branch_repeats, 'slope_penalty': 1., 'intercept_penalty': .001,
            'starts': [0., -1., 1.], 'maxiter': 1500, 'no_profile_or_score_targets': True},
        'engineering': bool(args.participants) or args.fresh_repeats != 256 or args.branch_repeats != 128,
        'limits': ['Exploratory follow-up on an already examined cohort; no independent validation or automatic actor replacement.',
            'Feature sets and ridge penalties are fixed. Only the estimation objective differs within each feature comparison.',
            'A choice-only fit discards the current-gain constraint but retains past observed feedback and uniform offer marginalization.',
            'Prefix windows overlap; each cutoff is reported separately. Bootstrap unit is participant, with 20000 unadjusted resamples.',
            'Continuation targets are recorded and fixed within a block. Future offers, actions and gains are newly sampled; historical offers are not imputed.',
            'Conditioned forecasts have extra feedback information. Synthetic leave-one-out gap calibration is conditional on fitted parameters, not a definitive specification test.',
            'At positions 1 and 5, horizons share anchors within each position; comparisons across positions condition on different information.',
            'Continuation choices are evaluated conditional on responding. Prior simulated omissions remain in the state dynamics.',
            'Full-history fresh simulations assess reconstruction, not out-of-prefix prediction; parameter uncertainty is omitted.',
            'Joint fresh draws are reused with spot replay; new choice-only fresh draws are spot-replayed, not fully replayed.',
            'No new mechanism, partial-pooling fit, mechanistic recovery or assistance experiment is included.']})
    for protected in (source, prior_ablation, prior_fresh):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output), 'Keep outputs separate from prior results')
    output.mkdir(parents=True, exist_ok=True)
    with ab.lease(output / '.runner.lock'):
        mp = output / 'manifest.json'
        if mp.exists():
            require(checked(read(mp)) == manifest, 'Resume refused: changed code, inputs, dependencies or configuration')
        else:
            require(not any(p.name != '.runner.lock' for p in output.iterdir()), 'Use an empty output directory')
            write(mp, manifest)
        results, todo = [], []
        for actor in actors:
            path = output / 'jobs' / (actor['id'] + '.json')
            if path.exists():
                saved = checked(read(path))
                require(saved['manifest_sha256'] == manifest['sha256'] and saved['result']['participant'] == actor['id'], 'Wrong checkpoint scope')
                results.append(saved['result'])
            else:
                todo.append(actor)
        write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_person, (str(source), str(prior_ablation), str(prior_fresh), a, histories[a['id']], args.fresh_repeats, args.branch_repeats)): a for a in todo}
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    write(output / 'jobs' / (result['participant'] + '.json'), seal({'manifest_sha256': manifest['sha256'], 'result': result}))
                    results.append(result)
                    write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
                    print(f"Completed {result['participant']} ({len(results)}/{len(actors)}) in {result['elapsed_seconds']:.1f}s", flush=True)
            results.sort(key=lambda r: r['participant'])
            summary = summarize(results, manifest)
            write(output / 'summary.json', seal(summary))
            verification = {'manifest_sha256': manifest['sha256'], 'verified': True,
                'scope': 'source integrity, objective recomputation, policy projection, joint forecast reproduction, horizon-one equality and sampled fresh replay',
                'joint_prefix_references_reproduced': sum(r['joint_prefix_references_reproduced'] for r in results),
                'maximum_joint_reference_probability_error': max(r['maximum_joint_reference_probability_error'] for r in results),
                'maximum_projection_probability_error': max(r['maximum_projection_probability_error'] for r in results),
                'fit_objectives_recomputed': sum(f['fit']['objective_recomputed'] for r in results for f in [*r['prefix_fits'], *r['full_fits']]),
                'fresh_spot_replays': sum(r['fresh_spot_replays'] for r in results),
                'files_sha256': {str(p.relative_to(output)): sha(p) for p in [output / 'summary.json', *sorted((output / 'jobs').glob('*.json'))]}}
            write(output / 'VERIFICATION.json', seal(verification))
            report(output, summary, manifest, verification)
            write(output / 'status.json', {'status': 'complete', 'completed_participants': len(results), 'total_participants': len(actors),
                'fits': len(results) * 16, 'new_fresh_sessions': len(results) * args.fresh_repeats * 2,
                'joint_fresh_sessions_reused': len(results) * args.fresh_repeats * 2,
                'continuation_branches': len(results) * 4 * 3 * 16 * args.branch_repeats,
                'engineering': manifest['engineering'], 'verified': True})
            print('Saved', output / 'REPORT.txt', flush=True)
        except BaseException as error:
            write(output / 'status.json', {'status': 'failed', 'completed_participants': len(results), 'total_participants': len(actors), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
