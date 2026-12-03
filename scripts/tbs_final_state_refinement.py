#!/usr/bin/env python3
"""Fixed TBS final-state ablations and shrinkage under joint estimation.

Keeps the task, uniform missing-offer law and earlier artifacts frozen. Reports
final and nonfinal prefix prediction, conditional final-step calibration, and
full-history fresh reconstruction. No automatic actor selection or replacement.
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
import tbs_estimation_drift as previous
import tbs_rollout_diagnostics as rollout
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/profile-fidelity-v2/tbs-final-state'
FAMILIES = ('goal_pair', 'goal_previous_gain')
CUTOFFS = (64, 96, 128)
SCHEMES = {
    'reference': {'drop': [], 'shrink': []},
    'drop_final_gain': {'drop': ['final_required_gain'], 'shrink': []},
    'final_gain_ridge10': {'drop': [], 'shrink': ['final_required_gain']},
    'state_ridge10': {'drop': [], 'shrink': ['pressure', 'final_required_gain', 'offer_goal_attainment_difference']},
}
FINAL_ANCHORS = ((1, 8), (5, 4))
require, read, checked, write, seal, sha = ab.require, ab.read, ab.checked, ab.write, ab.seal, ab.sha


def penalty(names, scheme):
    return np.array([.001] + [10. if k in SCHEMES[scheme]['shrink'] else 1. for k in names])


def design(model, all_data, family, scheme):
    names = [k for k in ab.feature_names(model, family) if k not in SCHEMES[scheme]['drop']]
    return ab.select_matrix(all_data, names)


def fit(model, data, scheme, cutoff):
    selected = data['indices'] <= cutoff
    x = np.ascontiguousarray(data['x'][selected])
    y, gains = data['y'][selected], data['gains'][selected]
    require(len(y) >= 20, 'Insufficient training choices')
    means = x.mean(axis=(0, 1))
    scales = x.reshape(-1, x.shape[-1]).std(axis=0, ddof=1)
    scales[scales < 1e-12] = 1.
    z = np.concatenate([np.ones((*x.shape[:2], 1)), (x - means) / scales], axis=2)
    weights = penalty(data['names'], scheme)
    successful, messages = [], []
    for intercept in (0., -1., 1.):
        initial = np.zeros(z.shape[-1])
        initial[0] = intercept
        result = minimize(model.latent.objective, initial, args=(z, y, gains, weights), jac=True,
                          method='L-BFGS-B', options=dict(maxiter=1500, ftol=1e-12, gtol=1e-7))
        messages.append(str(result.message))
        if result.success and math.isfinite(result.fun):
            successful.append(result)
    require(bool(successful), 'No converged joint fit')
    best = min(successful, key=lambda r: r.fun)
    parameters = {'features': data['names'], 'intercept': float(best.x[0]), 'coefficients': best.x[1:].tolist(),
                  'means': means.tolist(), 'scales': scales.tolist()}
    value, _ = model.latent.objective(np.array([parameters['intercept'], *parameters['coefficients']]), z, y, gains, weights)
    require(math.isclose(value, best.fun, rel_tol=1e-12, abs_tol=1e-9), 'Fit objective differs on reevaluation')
    return parameters, {'converged': True, 'converged_starts': len(successful), 'optimizer_messages': messages,
        'training_choices': len(y), 'penalized_joint_nll': float(best.fun), 'objective_recomputed': True,
        'slope_penalties': dict(zip(data['names'], weights[1:].tolist()))}


def sampler_parameters(model, parameters, family):
    """Insert exact zero coefficients for removed features, preserving the policy."""
    full = ab.feature_names(model, family)
    require(set(parameters['features']) <= set(full), 'Unexpected features')
    require(all(len(parameters[k]) == len(parameters['features']) for k in ('coefficients', 'means', 'scales')), 'Incomplete parameters')
    values = dict(zip(parameters['features'], zip(parameters['coefficients'], parameters['means'], parameters['scales'])))
    expanded = {'features': full, 'intercept': parameters['intercept'],
        'coefficients': [values.get(k, (0., 0., 1.))[0] for k in full],
        'means': [values.get(k, (0., 0., 1.))[1] for k in full],
        'scales': [values.get(k, (0., 0., 1.))[2] for k in full]}
    return rollout.embed_parameters(model, expanded)


def prediction_strata(rows):
    output = {}
    for name in ('all', 'final', 'nonfinal'):
        selected = [r for r in rows if name == 'all' or (r['index'] % 8 == 0) == (name == 'final')]
        require(bool(selected), 'Empty prediction stratum')
        output[name] = {'choices': len(selected), 'choice_loss': mean(r['choice_log_loss'] for r in selected),
            'brier': mean(r['brier'] for r in selected), 'observed_risky_rate': mean(r['observed_risky'] for r in selected),
            'predicted_risky_rate': mean(r['risky_probability'] for r in selected),
            'signed_risk_calibration_error': mean(r['risky_probability'] - r['observed_risky'] for r in selected)}
    return output


def run_person(payload):
    source, prior, actor, history, fresh_repeats, branch_repeats = payload
    started = time.monotonic()
    model = ab.frozen_model(source)
    sm = checked(read(Path(source) / 'manifest.json'))
    old = checked(read(Path(prior) / 'jobs' / (actor['id'] + '.json')))['result']
    prefix_reference = {(f['feature_set'], f['cutoff']): f for f in old['prefix_fits'] if f['objective'] == 'joint'}
    full_reference = {f['feature_set']: f for f in old['full_fits'] if f['objective'] == 'joint'}
    all_data = ab.matrix(model, history, 'goal_history_pair')
    prefix_fits, full_fits, reference_errors, projection_errors = [], [], [], []
    replays = 0
    for family in FAMILIES:
        for scheme in SCHEMES:
            data = design(model, all_data, family, scheme)
            for cutoff in CUTOFFS:
                parameters, diagnostic = fit(model, data, scheme, cutoff)
                prediction = ab.predict_rows(data, parameters, cutoff, 64)
                embedded = sampler_parameters(model, parameters, family)
                projected = model.predictive(history, 'goal_history_pair', embedded, cutoff=cutoff)
                projected = [r for r in projected if r['index'] <= cutoff + 64]
                error = max(abs(a['risky_probability'] - b['risky_probability']) for a, b in zip(prediction, projected))
                require(len(prediction) == len(projected) and error < 1e-12, 'Sampler embedding changes forecasts')
                projection_errors.append(error)
                if scheme == 'reference':
                    ref = prefix_reference[family, cutoff]
                    require([r['index'] for r in prediction] == [r['index'] for r in ref['prediction']], 'Reference choices differ')
                    error = max(abs(a['risky_probability'] - b['risky_probability']) for a, b in zip(prediction, ref['prediction']))
                    require(error < 1e-6, 'Reference prefix fit differs')
                    reference_errors.append(error)
                    anchors, drift = ref['anchors'], ref['drift']
                else:
                    omission = (sum(r['timed_out'] for r in history[:cutoff]) + .5) / (cutoff + 1)
                    anchors = []
                    for start in range(cutoff, cutoff + 64):
                        position = start % 8 + 1
                        if position not in rollout.HORIZONS:
                            continue
                        seeds = [f'estimation-drift-v1:{actor["id"]}:{cutoff}:{start + 1}:{r}' for r in range(branch_repeats)]
                        anchors.extend(rollout.anchor_diagnostics(model, embedded, history, start, seeds, omission, rollout.HORIZONS[position]))
                    drift = rollout.summarize_anchors(anchors)
                    for row in anchors:
                        row.pop('reference_gap_replicates')
                prefix_fits.append({'family': family, 'scheme': scheme, 'cutoff': cutoff, 'parameters': parameters, 'fit': diagnostic,
                                    'prediction': prediction, 'strata': prediction_strata(prediction), 'anchors': anchors, 'drift': drift})
            parameters, diagnostic = fit(model, data, scheme, 192)
            embedded = sampler_parameters(model, parameters, family)
            omission = (sum(r['timed_out'] for r in history) + .5) / 193
            if scheme == 'reference':
                draws = full_reference[family]['draws'][:fresh_repeats]
                require([d['repeat'] for d in draws] == list(range(fresh_repeats)), 'Incomplete fresh reference')
            else:
                draws = []
                for repeat in range(fresh_repeats):
                    h, native = model.simulate(embedded, 'goal_history_pair', f'{sm["configuration"]["seed"]}:{actor["id"]}:{repeat}', omission)
                    draws.append({'repeat': repeat, **fresh.metrics(h, native)})
            for repeat in fresh.replay_indices(fresh_repeats):
                h, native = model.simulate(embedded, 'goal_history_pair', f'{sm["configuration"]["seed"]}:{actor["id"]}:{repeat}', omission)
                fresh.close_metrics(fresh.metrics(h, native), {key: draws[repeat][key] for key in fresh.METRICS})
                replays += 1
            full_fits.append({'family': family, 'scheme': scheme, 'parameters': parameters, 'fit': diagnostic,
                             'draw_source': 'verified prior reference draws' if scheme == 'reference' else 'new matched fresh draws', 'draws': draws})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'empirical': fresh.empirical_metrics(history),
        'prefix_fits': prefix_fits, 'full_fits': full_fits, 'prefix_references_reproduced': len(reference_errors),
        'maximum_reference_probability_error': max(reference_errors), 'maximum_projection_probability_error': max(projection_errors),
        'fresh_spot_replays': replays, 'elapsed_seconds': time.monotonic() - started}


def summarize(results, manifest):
    prefix = {(j['participant'], f['family'], f['scheme'], f['cutoff']): f for j in results for f in j['prefix_fits']}
    full = {(j['participant'], f['family'], f['scheme']): f for j in results for f in j['full_fits']}
    pg, pc, dg, dc, fg, fc, calibration = [], [], [], [], [], [], []
    for profile in ('all', *ab.PROFILES):
        subset = [j for j in results if profile == 'all' or j['profile'] == profile]
        if not subset:
            continue
        for family in FAMILIES:
            for scheme in SCHEMES:
                for cutoff in CUTOFFS:
                    fits = [prefix[j['participant'], family, scheme, cutoff] for j in subset]
                    for stratum in ('all', 'final', 'nonfinal'):
                        values = [f['strata'][stratum] for f in fits]
                        pg.append({'profile': profile, 'family': family, 'scheme': scheme, 'cutoff': cutoff, 'stratum': stratum,
                            'participants': len(values), **{key: mean(v[key] for v in values) for key in ('choice_loss', 'brier',
                                'observed_risky_rate', 'predicted_risky_rate', 'signed_risk_calibration_error')}})
                        if scheme != 'reference':
                            pc.append({'profile': profile, 'family': family, 'scheme': scheme, 'cutoff': cutoff, 'stratum': stratum,
                                'choice_loss': ab.paired([prefix[j['participant'], family, scheme, cutoff]['strata'][stratum]['choice_loss']
                                    - prefix[j['participant'], family, 'reference', cutoff]['strata'][stratum]['choice_loss'] for j in subset]),
                                'brier': ab.paired([prefix[j['participant'], family, scheme, cutoff]['strata'][stratum]['brier']
                                    - prefix[j['participant'], family, 'reference', cutoff]['strata'][stratum]['brier'] for j in subset])})
                        rows = [r for f in fits for r in f['prediction'] if stratum == 'all' or (r['index'] % 8 == 0) == (stratum == 'final')]
                        for lo, hi in zip((0., .2, .4, .6, .8), (.2, .4, .6, .8, 1.)):
                            selected = [r for r in rows if lo <= r['risky_probability'] and (r['risky_probability'] < hi or hi == 1.)]
                            calibration.append({'profile': profile, 'family': family, 'scheme': scheme, 'cutoff': cutoff, 'stratum': stratum,
                                'bin': [lo, hi], 'choices': len(selected),
                                'mean_predicted': mean(r['risky_probability'] for r in selected) if selected else None,
                                'observed_rate': mean(r['observed_risky'] for r in selected) if selected else None})
                    for position, horizon in FINAL_ANCHORS:
                        ds = [next(d for d in f['drift'] if d['anchor_position'] == position and d['horizon'] == horizon) for f in fits]
                        dg.append({'profile': profile, 'family': family, 'scheme': scheme, 'cutoff': cutoff,
                            'anchor_position': position, 'horizon': horizon, 'participants': len(ds),
                            **{key: mean(d[key] for d in ds) for key in ('free_choice_loss', 'conditioned_choice_loss', 'observed_information_gap',
                                'model_expected_information_gap', 'excess_information_gap', 'free_brier', 'conditioned_brier', 'points_mae', 'points_interval_coverage')},
                            'excess_gap_bootstrap': ab.paired([d['excess_information_gap'] for d in ds])})
                        if scheme != 'reference':
                            differences = {key: [] for key in ('free_choice_loss', 'conditioned_choice_loss')}
                            for j, d in zip(subset, ds):
                                ref = next(x for x in prefix[j['participant'], family, 'reference', cutoff]['drift'] if x['anchor_position'] == position and x['horizon'] == horizon)
                                for key in differences:
                                    differences[key].append(d[key] - ref[key])
                            dc.append({'profile': profile, 'family': family, 'scheme': scheme, 'cutoff': cutoff,
                                       'anchor_position': position, 'horizon': horizon, **{k: ab.paired(v) for k, v in differences.items()}})
                metrics = {}
                differences = {}
                for metric in fresh.METRICS:
                    observed = [j['empirical'][metric] for j in subset]
                    simulated = [mean(d[metric] for d in full[j['participant'], family, scheme]['draws']) for j in subset]
                    metrics[metric] = {'observed_mean': mean(observed), 'simulated_mean': mean(simulated),
                        'mae': mean(abs(a - b) for a, b in zip(observed, simulated))}
                    if scheme != 'reference':
                        differences[metric] = ab.paired([abs(s - j['empirical'][metric])
                            - abs(mean(d[metric] for d in full[j['participant'], family, 'reference']['draws']) - j['empirical'][metric]) for s, j in zip(simulated, subset)])
                fg.append({'profile': profile, 'family': family, 'scheme': scheme, 'participants': len(subset), 'metrics': metrics})
                if differences:
                    fc.append({'profile': profile, 'family': family, 'scheme': scheme, 'metrics': differences})
    return {'manifest_sha256': manifest['sha256'], 'participants': len(results), 'prediction_groups': pg, 'prediction_comparisons': pc,
        'final_drift_groups': dg, 'final_drift_comparisons': dc, 'fresh_groups': fg, 'fresh_comparisons': fc,
        'calibration_bins': calibration, 'limits': manifest['limits']}


def render_report(output, summary, manifest, verification):
    lines = ['TBS FINAL-STATE REFINEMENT UNDER JOINT FITTING', '=' * 88, '',
        f"Participants: {summary['participants']}; three prefix cutoffs, 256 fresh sessions/model/person.",
        'Fixed schemes: reference; remove final_required_gain; ridge-10 on that feature;',
        'ridge-10 on pressure, final_required_gain and offer_goal_attainment_difference.',
        'The wider state penalty affects nonfinal trials too. is_final remains in all models.', '',
        'CHRONOLOGICAL CHOICE LOSS',
        f"{'Family':22s} {'Scheme':20s} {'64 all':>9s} {'96 all':>9s} {'128 all':>9s} {'128 final':>11s} {'128 other':>11s}"]
    for family in FAMILIES:
        for scheme in SCHEMES:
            values = [next(g['choice_loss'] for g in summary['prediction_groups'] if g['profile'] == 'all' and g['family'] == family
                           and g['scheme'] == scheme and g['cutoff'] == cutoff and g['stratum'] == stratum)
                      for cutoff, stratum in ((64, 'all'), (96, 'all'), (128, 'all'), (128, 'final'), (128, 'nonfinal'))]
            lines.append(f'{family:22s} {scheme:20s}' + ''.join(f'{x:11.6f}' for x in values))
    lines += ['', 'PAIRED FINAL-TRIAL CHOICE LOSS CHANGE VERSUS REFERENCE',
        'Negative is better; unadjusted 95% participant bootstrap intervals.', '']
    for c in summary['prediction_comparisons']:
        if c['profile'] == 'all' and c['stratum'] == 'final':
            v = c['choice_loss']; low, high = v['bootstrap_95_interval']
            lines.append(f"{c['family']:22s} {c['scheme']:20s} cutoff {c['cutoff']:3d}: {v['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}]; improved {v['improved']}/{v['participants']}")
    lines += ['', 'FRESH FULL-HISTORY RECONSTRUCTION: INDIVIDUAL ABSOLUTE ERROR',
        f"{'Family':22s} {'Scheme':20s} {'Score':>10s} {'Attain pp':>11s} {'Risk pp':>10s} {'Final pp':>10s} {'Repeat pp':>10s}"]
    for g in summary['fresh_groups']:
        if g['profile'] == 'all':
            m = g['metrics']
            lines.append(f"{g['family']:22s} {g['scheme']:20s} {m['score']['mae']:10.2f}" + ''.join(f"{100 * m[k]['mae']:11.3f}" for k in ('attainment', 'risky_rate', 'final_risky_rate', 'choice_repeat_rate')))
    lines += ['', 'FINAL-STEP DRIFT AT CUTOFF 128, STARTING AT BLOCK POSITION 1',
        'Conditioned loss uses actual prior feedback; free loss averages generated histories.',
        'Excess gap subtracts the model-expected conditioning advantage; closer to zero',
        'alone does not establish improvement. Absolute prediction errors also matter.', '',
        f"{'Family':22s} {'Scheme':20s} {'Free loss':>11s} {'Cond loss':>11s} {'Excess gap':>11s}"]
    for g in summary['final_drift_groups']:
        if g['profile'] == 'all' and g['cutoff'] == 128 and g['anchor_position'] == 1:
            lines.append(f"{g['family']:22s} {g['scheme']:20s} {g['free_choice_loss']:11.6f} {g['conditioned_choice_loss']:11.6f} {g['excess_information_gap']:11.6f}")
    lines += ['', 'VALIDATION', f"Reference prefix forecasts reproduced: {verification['prefix_references_reproduced']}.",
        f"Maximum reference probability difference: {verification['maximum_reference_probability_error']:.3g}.",
        f"Maximum sampler embedding error: {verification['maximum_projection_probability_error']:.3g}.",
        f"Fit objectives reevaluated: {verification['fit_objectives_recomputed']}.",
        f"Fresh sessions spot-replayed: {verification['fresh_spot_replays']}.", '', 'LIMITS', *('- ' + s for s in summary['limits']), '',
        'summary.json includes all cutoffs/profiles, nonfinal controls, Brier scores,',
        'fixed probability-bin calibration tables, and paired absolute-error comparisons.',
        'jobs/*.json retains per-participant parameters, predictions and simulation draws.']
    (output / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ab.DEFAULT_SOURCE)
    parser.add_argument('--previous-root', type=Path, default=previous.OUTPUT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fresh-repeats', type=int, default=256)
    parser.add_argument('--branch-repeats', type=int, default=128)
    parser.add_argument('--participants', nargs='+', help='Optional engineering subset')
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid workers')
    require(2 <= args.fresh_repeats <= 256 and args.branch_repeats >= 4, 'Invalid repetitions')
    source, prior, output = [p.resolve() for p in (args.source_root, args.previous_root, args.output_dir)]
    sm, actors, histories, packages = ab.validate_source(source)
    pm = previous.validate_previous(prior, sm)
    require(pm['runner_sha256'] == sha(previous.__file__) and pm['rollout_sha256'] == sha(rollout.__file__), 'Previous implementation changed')
    require(pm['ablation_runner_sha256'] == sha(ab.__file__) and pm['fresh_runner_sha256'] == sha(fresh.__file__), 'Previous fitting helpers changed')
    require(args.branch_repeats == pm['configuration']['branch_repeats'] or args.participants, 'Scientific comparisons require the matched reference branch count')
    if args.participants:
        require(len(set(args.participants)) == len(args.participants) and set(args.participants) <= {a['id'] for a in actors}, 'Invalid participants')
        actors = [a for a in actors if a['id'] in args.participants]
    for actor in actors:
        j = checked(read(prior / 'jobs' / (actor['id'] + '.json')))
        require(j['manifest_sha256'] == pm['sha256'] and j['result']['participant'] == actor['id'], 'Wrong participant source')
    manifest = seal({'version': 'tbs-final-state-refinement-1.0', 'runner_sha256': sha(__file__), 'source_manifest_sha256': sm['sha256'],
        'previous_manifest_sha256': pm['sha256'], 'helpers_sha256': {Path(p).name: sha(p) for p in (ab.__file__, fresh.__file__, previous.__file__, rollout.__file__)},
        'packages': packages, 'configuration': {'participants': [a['id'] for a in actors], 'families': list(FAMILIES), 'schemes': SCHEMES,
            'cutoffs': list(CUTOFFS), 'fresh_repeats': args.fresh_repeats, 'branch_repeats': args.branch_repeats,
            'objective': 'joint choice and gain, uniformly marginalized offers', 'intercept_penalty': .001,
            'default_slope_penalty': 1., 'targeted_slope_penalty': 10., 'starts': [0., -1., 1.], 'maxiter': 1500,
            'training_only_scaling': True, 'no_profile_or_score_targets': True},
        'engineering': bool(args.participants) or args.fresh_repeats != 256 or args.branch_repeats != 128,
        'limits': ['Exploratory sensitivity analysis motivated by repeated inspection of this cohort; not independent validation.',
            'Six fixed changes across two families; ridge-10 is prespecified here, not selected by cross-validation.',
            'Only final_required_gain is removed in the reduced scheme. Pressure and is_final remain.',
            'The wider state penalty also shrinks pressure and horizon-aware goal contrast, so it can affect nonfinal choices.',
            'No success is declared from a smaller free/conditioned gap alone; final, overall and fresh behavioural errors must be examined together.',
            'Prefix windows overlap. Bootstrap resamples participants, uses 20000 replicates and is unadjusted for multiplicity/selection.',
            'Full-history fits assess reconstruction. Simulations use point estimates and omit fitting uncertainty.',
            'Future branch offers/choices/gains are newly generated under fixed recorded targets; historical missing offers remain latent.',
            'Reference fresh draws and continuation diagnostics are reused after prefix reproduction and sampled fresh replays.',
            'No actor promotion, new latent mechanism, partial pooling or assistance study is included.']})
    for protected in (source, prior):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output), 'Keep outputs separate from sources')
    output.mkdir(parents=True, exist_ok=True)
    with ab.lease(output / '.runner.lock'):
        if (output / 'manifest.json').exists():
            require(checked(read(output / 'manifest.json')) == manifest, 'Resume refused: code, inputs, dependencies or configuration changed')
        else:
            require(not any(p.name != '.runner.lock' for p in output.iterdir()), 'Use an empty output directory')
            write(output / 'manifest.json', manifest)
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
                futures = {pool.submit(run_person, (str(source), str(prior), a, histories[a['id']], args.fresh_repeats, args.branch_repeats)): a for a in todo}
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
                'scope': 'source hashes, reference reproduction, sampler projection, objective reevaluation and sampled fresh replay',
                'prefix_references_reproduced': sum(r['prefix_references_reproduced'] for r in results),
                'maximum_reference_probability_error': max(r['maximum_reference_probability_error'] for r in results),
                'maximum_projection_probability_error': max(r['maximum_projection_probability_error'] for r in results),
                'fit_objectives_recomputed': sum(f['fit']['objective_recomputed'] for j in results for f in [*j['prefix_fits'], *j['full_fits']]),
                'fresh_spot_replays': sum(r['fresh_spot_replays'] for r in results),
                'files_sha256': {str(p.relative_to(output)): sha(p) for p in [output / 'summary.json', *sorted((output / 'jobs').glob('*.json'))]}}
            write(output / 'VERIFICATION.json', seal(verification))
            render_report(output, summary, manifest, verification)
            write(output / 'status.json', {'status': 'complete', 'participants': len(results), 'fits': len(results) * 32,
                'new_fresh_sessions': len(results) * 6 * args.fresh_repeats, 'reference_fresh_sessions_reused': len(results) * 2 * args.fresh_repeats,
                'new_continuation_branches': len(results) * 6 * 3 * 16 * args.branch_repeats, 'engineering': manifest['engineering'], 'verified': True})
            print('Saved', output / 'REPORT.txt', flush=True)
        except BaseException as error:
            write(output / 'status.json', {'status': 'failed', 'completed_participants': len(results), 'total_participants': len(actors), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
