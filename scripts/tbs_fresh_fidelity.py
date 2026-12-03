#!/usr/bin/env python3
"""Fresh TBS fidelity for goal_previous_gain versus the three v2 baselines.

Use the frozen source runtime, dependencies and 256 v2 matched seed streams.
Reuse verified baseline draws, with deterministic spot replays. Fit the new
candidate to full histories for reconstruction, never for held-out prediction.
"""
import argparse
import concurrent.futures
import importlib.metadata
import math
import os
from pathlib import Path
from statistics import mean
import time

import tbs_feature_ablation as ab
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'reports/profile-fidelity-v2/tbs-fresh'
DEFAULT_ABLATION = ROOT / 'reports/profile-fidelity-v2/tbs-ablation'
VARIANTS = ('legacy', 'latent_pair', 'goal_pair', 'goal_previous_gain')
BASELINES = VARIANTS[:3]
CANDIDATE = VARIANTS[-1]
METRICS = ('score', 'attainment', 'risky_rate', 'final_risky_rate', 'choice_repeat_rate', 'omission_rate')
require, checked, read, write, seal, sha = ab.require, ab.checked, ab.read, ab.write, ab.seal, ab.sha


def metrics(history, native):
    valid = [r for r in history if not r['timed_out']]
    pairs = [(a, b) for a, b in zip(history, history[1:])
             if a['block'] == b['block'] and not a['timed_out'] and not b['timed_out']]
    final = [r for r in valid if r['remaining'] == 1]
    return {'attainment': native['targets_attained'] / 24, 'score': native['score'],
            'risky_rate': sum(r['choice'] == 'risky' for r in valid) / len(valid) if valid else 0.,
            'final_risky_rate': sum(r['choice'] == 'risky' for r in final) / len(final) if final else 0.,
            'choice_repeat_rate': sum(a['choice'] == b['choice'] for a, b in pairs) / len(pairs) if pairs else 0.,
            'omission_rate': sum(r['timed_out'] for r in history) / 192}


def empirical_metrics(history):
    ends = [r for r in history if r['remaining'] == 1]
    require(len(history) == 192 and len(ends) == 24, 'Expected 24 full TBS blocks')
    return metrics(history, {'targets_attained': sum(r['adjusted_after'] >= r['target'] for r in ends),
                             'score': sum(r['adjusted_after'] for r in ends)})


def embed_parameters(model, parameters):
    """Represent the selected features in the frozen sampler with exact zeros."""
    full_names = list(model.feature_names('goal_history_pair'))
    require(parameters['features'] == ab.feature_names(model, CANDIDATE), 'Wrong candidate feature set')
    require(set(parameters['features']) <= set(full_names), 'Unsupported feature')
    require(all(len(parameters[key]) == len(parameters['features']) for key in ('coefficients', 'means', 'scales')), 'Incomplete candidate parameters')
    require(all(s > 0 for s in parameters['scales']), 'Nonpositive feature scale')
    mapped = {name: (c, m, s) for name, c, m, s in zip(parameters['features'], parameters['coefficients'], parameters['means'], parameters['scales'])}
    return {'intercept': parameters['intercept'], 'features': full_names,
            'coefficients': [mapped.get(name, (0., 0., 1.))[0] for name in full_names],
            'means': [mapped.get(name, (0., 0., 1.))[1] for name in full_names],
            'scales': [mapped.get(name, (0., 0., 1.))[2] for name in full_names]}


def close_metrics(actual, expected):
    require(set(actual) == set(expected) == set(METRICS), 'Metric keys differ')
    for key in METRICS:
        require(math.isclose(actual[key], expected[key], rel_tol=1e-12, abs_tol=1e-10), 'Metric replay differs: ' + key)


def replay_indices(repeats):
    return sorted({0, repeats // 2, repeats - 1})


def run_participant(payload):
    source, ablation, actor, history, repeats = payload
    started = time.monotonic()
    model = ab.frozen_model(source)
    source_manifest = checked(read(Path(source) / 'manifest.json'))
    saved = checked(read(Path(source) / 'jobs' / (actor['id'] + '.json')))
    require(saved['manifest_sha256'] == source_manifest['sha256'], 'Wrong baseline source scope')
    reference = {m['variant']: m for m in saved['result']['models']}
    empirical = empirical_metrics(history)
    close_metrics(empirical, saved['result']['empirical'])
    forecasts = checked(read(Path(ablation) / 'jobs' / (actor['id'] + '.json')))
    candidate_forecast = next(f for f in forecasts['result']['forecasts'] if f['cutoff'] == 128 and f['variant'] == CANDIDATE)
    seed_prefix = source_manifest['configuration']['seed']
    omission = (sum(r['timed_out'] for r in history) + .5) / (len(history) + 1)
    models = []
    baseline_replays = 0
    for variant in BASELINES:
        original = reference[variant]
        draws = [d for d in original['draws'] if d['condition'] == 'fresh'][:repeats]
        require([d['repeat'] for d in draws] == list(range(repeats)), 'Incomplete baseline draw set')
        for repeat in replay_indices(repeats):
            h, native = model.simulate(original['full_parameters'], variant, f'{seed_prefix}:{actor["id"]}:{repeat}', omission)
            close_metrics(metrics(h, native), {k: draws[repeat][k] for k in METRICS})
            baseline_replays += 1
        models.append({'variant': variant, 'fit_source': 'verified v2 full-history fit',
                       'full_parameters': original['full_parameters'], 'full_fit': original['full_fit'],
                       'heldout_choice_loss_cutoff128': mean(r['choice_log_loss'] for r in original['prediction']),
                       'draw_source': 'verified v2 fresh draws, matched source seeds',
                       'draws': [{k: d[k] for k in ('repeat', *METRICS)} for d in draws]})
    data = ab.matrix(model, history, CANDIDATE)
    parameters, fit = ab.fit_matrix(model, data, CANDIDATE, 192)
    embedded = embed_parameters(model, parameters)
    direct = ab.probabilities(data, parameters)
    projected = model.predictive(history, 'goal_history_pair', embedded, cutoff=0)
    projection_error = max(abs(float(p) - row['risky_probability']) for p, row in zip(direct, projected))
    require(len(direct) == len(projected) and projection_error < 1e-12, 'Sampler embedding changes candidate policy')
    draws = []
    for repeat in range(repeats):
        h, native = model.simulate(embedded, 'goal_history_pair', f'{seed_prefix}:{actor["id"]}:{repeat}', omission)
        draw = {'repeat': repeat, **metrics(h, native)}
        # Omissions use a shared stream and common fitted omission probability.
        require(draw['omission_rate'] == models[0]['draws'][repeat]['omission_rate'], 'Matched omission streams differ')
        draws.append(draw)
    candidate_replays = 0
    for repeat in replay_indices(repeats):
        h, native = model.simulate(embedded, 'goal_history_pair', f'{seed_prefix}:{actor["id"]}:{repeat}', omission)
        close_metrics(metrics(h, native), {key: draws[repeat][key] for key in METRICS})
        candidate_replays += 1
    # Recompute the fitting objective on the saved solution, independently of
    # the optimizer's reported value. No evaluation scores enter this fit.
    x = np.ascontiguousarray(data['x'])
    z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - parameters['means']) / parameters['scales']], axis=2)
    beta = np.array([parameters['intercept'], *parameters['coefficients']])
    objective, _ = model.latent.objective(beta, z, data['y'], data['gains'], ab.penalty_for(data['names'], CANDIDATE))
    require(math.isclose(objective, fit['penalized_joint_nll'], rel_tol=1e-12, abs_tol=1e-9), 'Full-fit objective differs')
    models.append({'variant': CANDIDATE, 'fit_source': 'new full-history reconstruction fit',
                   'full_parameters': parameters, 'sampler_parameters': embedded, 'full_fit': fit,
                   'heldout_choice_loss_cutoff128': candidate_forecast['diagnostics']['mean_choice_log_loss'],
                   'draw_source': 'new fresh draws, matched v2 source seeds', 'draws': draws})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'empirical': empirical,
            'models': models, 'baseline_runs_replayed': baseline_replays, 'candidate_runs_replayed': candidate_replays,
            'candidate_projection_max_probability_error': projection_error,
            'candidate_objective_recomputed': True, 'elapsed_seconds': time.monotonic() - started}


def summarize(results, manifest):
    repeats = manifest['configuration']['repeats']
    indexed = {(j['participant'], m['variant']): m for j in results for m in j['models']}
    individual = []
    for j in results:
        for variant in VARIANTS:
            m = indexed[j['participant'], variant]
            require(len(m['draws']) == repeats and m['full_fit']['converged'], 'Incomplete participant model')
            row = {'participant': j['participant'], 'profile': j['profile'], 'variant': variant,
                   'heldout_choice_loss_cutoff128': m['heldout_choice_loss_cutoff128'], 'metrics': {}}
            for metric in METRICS:
                draws = np.array([d[metric] for d in m['draws']])
                observed = j['empirical'][metric]
                average = float(draws.mean())
                low, high = np.quantile(draws, [.025, .975])
                row['metrics'][metric] = {'observed': observed, 'simulated_mean': average,
                    'error': average - observed, 'absolute_error': abs(average - observed),
                    'simulation_95_interval': [float(low), float(high)],
                    'observed_inside_simulation_interval': bool(low <= observed <= high),
                    'mean_monte_carlo_se': float(draws.std(ddof=1) / math.sqrt(repeats))}
            individual.append(row)
    ri = {(r['participant'], r['variant']): r for r in individual}
    groups, comparisons = [], []
    for profile in ('all', *ab.PROFILES):
        subset = [j for j in results if profile == 'all' or j['profile'] == profile]
        if not subset:
            continue
        for variant in VARIANTS:
            rows = [ri[j['participant'], variant] for j in subset]
            group = {'profile': profile, 'variant': variant, 'participants': len(rows),
                     'heldout_choice_loss_cutoff128': mean(r['heldout_choice_loss_cutoff128'] for r in rows), 'metrics': {}}
            for metric in METRICS:
                values = [r['metrics'][metric] for r in rows]
                observed = np.array([v['observed'] for v in values])
                simulated = np.array([v['simulated_mean'] for v in values])
                cohort_draws = np.array([[d[metric] for d in indexed[j['participant'], variant]['draws']] for j in subset]).mean(axis=0)
                group['metrics'][metric] = {'observed_mean': float(observed.mean()), 'simulated_mean': float(simulated.mean()),
                    'mae': float(np.abs(simulated - observed).mean()), 'rmse': float(np.sqrt(np.square(simulated - observed).mean())),
                    'median_absolute_error': float(np.median(np.abs(simulated - observed))),
                    'p90_absolute_error': float(np.quantile(np.abs(simulated - observed), .9)),
                    'score_correlation': float(np.corrcoef(observed, simulated)[0, 1]) if observed.std() > 0 and simulated.std() > 0 else None,
                    'simulation_95_interval_coverage': mean(v['observed_inside_simulation_interval'] for v in values),
                    'cohort_simulated_mean_monte_carlo_se': float(cohort_draws.std(ddof=1) / math.sqrt(repeats))}
            groups.append(group)
        for baseline in BASELINES:
            comparison = {'profile': profile, 'candidate': CANDIDATE, 'baseline': baseline, 'metrics': {}}
            for metric in METRICS:
                deltas = [ri[j['participant'], CANDIDATE]['metrics'][metric]['absolute_error']
                          - ri[j['participant'], baseline]['metrics'][metric]['absolute_error'] for j in subset]
                shifts = np.array([[a[metric] - b[metric] for a, b in zip(indexed[j['participant'], CANDIDATE]['draws'], indexed[j['participant'], baseline]['draws'])] for j in subset]).mean(axis=0)
                comparison['metrics'][metric] = {**ab.paired(deltas),
                    'cohort_simulated_mean_shift': float(shifts.mean()),
                    'mean_shift_monte_carlo_se': float(shifts.std(ddof=1) / math.sqrt(repeats))}
            comparisons.append(comparison)
    return {'manifest_sha256': manifest['sha256'], 'participants': len(results), 'groups': groups,
            'paired_absolute_error_comparisons': comparisons, 'individual': individual,
            'limits': manifest['limits']}


def render_report(output, summary, verification, repeats):
    all_groups = {g['variant']: g for g in summary['groups'] if g['profile'] == 'all'}
    all_comp = {c['baseline']: c for c in summary['paired_absolute_error_comparisons'] if c['profile'] == 'all'}
    lines = ['TBS FRESH-TASK FIDELITY: GOAL_PREVIOUS_GAIN', '=' * 78, '',
             f"Participants: {summary['participants']}; full-history point-fit reconstruction.",
             'Held-out losses below come from separate prefix fits; simulations use full fits.',
             f'Fresh targets, offers and outcomes; matched v2 streams; {repeats} repetitions/person.', '',
             'COHORT RESULTS: MEAN INDIVIDUAL ABSOLUTE ERROR (lower is better)', '',
             f"{'Variant':23s} {'Choice loss*':>12s} {'Score MAE':>11s} {'Attain pp':>11s} {'Risk pp':>10s} {'Final pp':>10s} {'Repeat pp':>10s}"]
    for variant in VARIANTS:
        g = all_groups[variant]
        m = g['metrics']
        lines.append(f"{variant:23s} {g['heldout_choice_loss_cutoff128']:12.6f} {m['score']['mae']:11.2f} "
                     + ' '.join(f"{100 * m[k]['mae']:10.3f}" for k in ('attainment', 'risky_rate', 'final_risky_rate', 'choice_repeat_rate')))
    lines += ['', '* Prediction of trials 129-192 using parameters fit only through trial 128.',
              'Rates are percentage points; score units are multiplied task points.', '',
              'PAIRED INDIVIDUAL ABSOLUTE-ERROR DIFFERENCES',
              'Candidate minus baseline. Negative is better. 95% participant bootstrap intervals.', '']
    for baseline in BASELINES:
        lines.append('Versus ' + baseline + ':')
        for metric in METRICS:
            c = all_comp[baseline]['metrics'][metric]
            low, high = c['bootstrap_95_interval']
            factor = 1 if metric == 'score' else 100
            lines.append(f"  {metric:20s} {factor * c['mean_difference']:+10.3f} [{factor * low:+10.3f}, {factor * high:+10.3f}]; improved {c['improved']}/{c['participants']}")
    lines += ['', 'SIMULATED COHORT MEANS AND SCORE DISTRIBUTION COVERAGE', '']
    for variant in VARIANTS:
        g = all_groups[variant]['metrics']
        lines.append(f"{variant:23s} score {g['score']['simulated_mean']:.2f} (observed {g['score']['observed_mean']:.2f}); "
                     f"attainment {100 * g['attainment']['simulated_mean']:.2f}% (observed {100 * g['attainment']['observed_mean']:.2f}%); "
                     f"score interval coverage {100 * g['score']['simulation_95_interval_coverage']:.1f}%")
    lines += ['', 'PROFILE RESULTS: SCORE AND ATTAINMENT ABSOLUTE ERROR', '']
    for profile in ab.PROFILES:
        for g in summary['groups']:
            if g['profile'] == profile:
                lines.append(f"{profile:18s} n={g['participants']:2d} {g['variant']:23s} score MAE {g['metrics']['score']['mae']:9.2f}; attain MAE {100 * g['metrics']['attainment']['mae']:6.3f} pp")
    lines += ['', 'LARGEST SCORE-ERROR DETERIORATIONS VERSUS LEGACY', '']
    rows = {(r['participant'], r['variant']): r for r in summary['individual']}
    deltas = sorted([(r['metrics']['score']['absolute_error'] - rows[r['participant'], 'legacy']['metrics']['score']['absolute_error'], r)
                     for r in summary['individual'] if r['variant'] == CANDIDATE], key=lambda x: x[0], reverse=True)
    for difference, row in deltas[:10]:
        lines.append(f"{row['participant']:22s} {row['profile']:18s} score MAE change {difference:+9.2f}")
    lines += ['', 'VALIDATION', f"Baseline runs spot-replayed: {verification['baseline_runs_replayed']}.",
              f"Candidate runs spot-replayed: {verification['candidate_runs_replayed']}.",
              f"Candidate fitting objectives recomputed: {verification['candidate_objectives_recomputed']}.",
              f"Maximum sampler probability-projection error: {verification['maximum_projection_probability_error']:.3g}.",
              'Spot replay is not full replay of all generated sessions.', '', 'LIMITS', *('- ' + s for s in summary['limits']), '',
              'Files: summary.json (all comparisons), jobs/*.json (parameters and all draws),',
              'VERIFICATION.json (audit), manifest.json (frozen settings and source provenance).']
    (output / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ab.DEFAULT_SOURCE)
    parser.add_argument('--ablation-root', type=Path, default=DEFAULT_ABLATION)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=256)
    parser.add_argument('--participants', nargs='+', help='Optional engineering subset')
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    require(2 <= args.repeats <= 256, 'Use 2-256 matched source repetitions')
    source, ablation, output = args.source_root.resolve(), args.ablation_root.resolve(), args.output_dir.resolve()
    sm, actors, histories, packages = ab.validate_source(source)
    am = checked(read(ablation / 'manifest.json'))
    require(am['source_manifest_sha256'] == sm['sha256'] and not am['engineering'], 'Wrong scientific ablation source')
    require(am['runner_sha256'] == sha(ab.__file__) and am['packages'] == packages, 'Ablation implementation changed')
    require(read(ablation / 'status.json')['status'] == 'complete', 'Complete the ablation comparison first')
    asm = checked(read(ablation / 'summary.json'))
    require(asm['manifest_sha256'] == am['sha256'], 'Wrong ablation summary')
    if args.participants:
        require(len(set(args.participants)) == len(args.participants) and set(args.participants) <= {a['id'] for a in actors}, 'Invalid participant IDs')
        actors = [a for a in actors if a['id'] in args.participants]
    for actor in actors:
        job = checked(read(ablation / 'jobs' / (actor['id'] + '.json')))
        require(job['manifest_sha256'] == am['sha256'] and job['result']['participant'] == actor['id'], 'Wrong ablation participant scope')
    manifest = seal({'version': 'tbs-fresh-fidelity-1.0', 'runner_sha256': sha(__file__), 'ablation_runner_sha256': sha(ab.__file__),
                     'source_manifest_sha256': sm['sha256'], 'ablation_manifest_sha256': am['sha256'], 'packages': packages,
                     'configuration': {'variants': list(VARIANTS), 'participants': [a['id'] for a in actors], 'repeats': args.repeats,
                        'condition': 'fresh', 'fit_history': 'all 192 trials, reconstruction only',
                        'seed': sm['configuration']['seed'], 'replay_repeats': replay_indices(args.repeats),
                        'penalties': 'intercept .001, all slopes 1; standardized full-history features',
                        'no_profile_or_score_targets': True},
                     'engineering': bool(args.participants) or args.repeats != 256,
                     'limits': ['Exploratory comparison on the previously examined common-60 cohort; not external validation.',
                         'New candidate was selected after inspecting this cohort; bootstrap intervals are descriptive, unadjusted for selection/multiplicity.',
                         'Full-history fits assess reconstruction; held-out choice losses come from the separate prefix fits.',
                         'Simulations condition on point-fit parameters and omit fitting uncertainty. Repetitions do not enlarge the participant sample.',
                         'Uniform latent-offer law and fresh task generator are inherited from the verified v2 runtime; missing historical offers are not recovered.',
                         'Baseline draws are reused from the verified v2 export and spot-replayed; candidate sessions are also spot-replayed, not all replayed.',
                         'No mechanistic recovery, actor promotion or assistance experiment in this round.']})
    for protected in (source, ablation):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output), 'Keep outputs separate from source results')
    output.mkdir(parents=True, exist_ok=True)
    with ab.lease(output / '.runner.lock'):
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            require(checked(read(manifest_path)) == manifest, 'Resume refused: changed code, inputs, packages or configuration')
        else:
            require(not any(p.name != '.runner.lock' for p in output.iterdir()), 'Use an empty output directory')
            write(manifest_path, manifest)
        results, todo = [], []
        for actor in actors:
            path = output / 'jobs' / (actor['id'] + '.json')
            if path.exists():
                saved = checked(read(path))
                require(saved['manifest_sha256'] == manifest['sha256'] and saved['result']['participant'] == actor['id'], 'Wrong result checkpoint')
                results.append(saved['result'])
            else:
                todo.append(actor)
        write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_participant, (str(source), str(ablation), a, histories[a['id']], args.repeats)): a for a in todo}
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
                'verification_scope': 'source hashes, fit objectives, policy projection, sampled deterministic session replay and complete draw counts',
                'baseline_runs_replayed': sum(r['baseline_runs_replayed'] for r in results),
                'candidate_runs_replayed': sum(r['candidate_runs_replayed'] for r in results),
                'candidate_objectives_recomputed': sum(r['candidate_objective_recomputed'] for r in results),
                'maximum_projection_probability_error': max(r['candidate_projection_max_probability_error'] for r in results),
                'files_sha256': {str(p.relative_to(output)): sha(p) for p in [output / 'summary.json', *sorted((output / 'jobs').glob('*.json'))]}}
            write(output / 'VERIFICATION.json', seal(verification))
            render_report(output, summary, verification, args.repeats)
            write(output / 'status.json', {'status': 'complete', 'completed_participants': len(results), 'total_participants': len(actors),
                'new_candidate_sessions': len(results) * args.repeats, 'baseline_sessions_reused': len(results) * args.repeats * 3,
                'engineering': manifest['engineering'], 'verified': True})
            print('Saved', output / 'REPORT.txt', flush=True)
        except BaseException as error:
            write(output / 'status.json', {'status': 'failed', 'completed_participants': len(results), 'total_participants': len(actors), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
