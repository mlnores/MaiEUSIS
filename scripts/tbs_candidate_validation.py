#!/usr/bin/env python3
"""Freeze and internally validate the selected TBS state-ridge candidate.

Full candidate numerical replay, fixed nonoverlapping forecast windows, new-seed
fresh simulations and conditional synthetic recovery. No model tuning, actor
installation, or claim of validation on new human observations.
"""
import argparse
import concurrent.futures
import math
import os
from pathlib import Path
from statistics import mean
import shutil
import time

import tbs_feature_ablation as ab
import tbs_fresh_fidelity as fresh
import tbs_estimation_drift as estimation
import tbs_rollout_diagnostics as rollout
import tbs_final_state_refinement as refinement
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/profile-fidelity-v2/tbs-candidate-validation'
CANDIDATE = 'previous_gain_state_ridge10'
PROCEDURES = {
    'legacy': {'family': 'legacy', 'scheme': None},
    'goal_pair_reference': {'family': 'goal_pair', 'scheme': 'reference'},
    'previous_gain_reference': {'family': 'goal_previous_gain', 'scheme': 'reference'},
    'previous_gain_drop_final_gain': {'family': 'goal_previous_gain', 'scheme': 'drop_final_gain'},
    CANDIDATE: {'family': 'goal_previous_gain', 'scheme': 'state_ridge10'},
}
ROLLING_CUTOFFS = tuple(range(48, 177, 16))
HELPERS = (ab, fresh, estimation, rollout, refinement)
require, read, checked, write, seal, sha = ab.require, ab.read, ab.checked, ab.write, ab.seal, ab.sha


def close(actual, expected, location='replay'):
    if isinstance(actual, bool) or isinstance(expected, bool):
        require(type(actual) is type(expected) and actual == expected, location)
    elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), location)
    elif isinstance(actual, dict) and isinstance(expected, dict):
        require(actual.keys() == expected.keys(), location + ' keys')
        for key in actual:
            close(actual[key], expected[key], location + '/' + str(key))
    elif isinstance(actual, list) and isinstance(expected, list):
        require(len(actual) == len(expected), location + ' length')
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, location + '/' + str(i))
    else:
        require(actual == expected, location)


def align_parameters(recovered, truth):
    """Express recovered logits in the generating feature standardization."""
    require(recovered['features'] == truth['features'], 'Recovery feature orders differ')
    raw = np.asarray(recovered['coefficients']) / np.asarray(recovered['scales'])
    intercept = recovered['intercept'] - float(raw @ recovered['means']) + float(raw @ truth['means'])
    return {'intercept': intercept, **dict(zip(truth['features'], (raw * truth['scales']).tolist()))}


def fit_procedure(model, history, all_data, procedure, cutoff):
    spec = PROCEDURES[procedure]
    if spec['family'] == 'legacy':
        p, diagnostic = model.fit([r for r in history if r['index'] <= cutoff], 'legacy')
        p = {**p, 'features': list(model.feature_names('legacy'))}
        return p, diagnostic
    data = refinement.design(model, all_data, spec['family'], spec['scheme'])
    return refinement.fit(model, data, spec['scheme'], cutoff)


def forecasts(model, history, all_data, parameters, procedure, cutoff, horizon=64):
    spec = PROCEDURES[procedure]
    if spec['family'] == 'legacy':
        rows = model.predictive(history, 'legacy', parameters, cutoff=cutoff)
        return [{**r, 'observed_risky': int(history[r['index'] - 1]['choice'] == 'risky')}
                for r in rows if r['index'] <= cutoff + horizon]
    data = refinement.design(model, all_data, spec['family'], spec['scheme'])
    return ab.predict_rows(data, parameters, cutoff, horizon)


def sample(model, procedure, parameters, seed, omission):
    spec = PROCEDURES[procedure]
    if spec['family'] == 'legacy':
        return model.simulate(parameters, 'legacy', seed, omission)
    embedded = refinement.sampler_parameters(model, parameters, spec['family'])
    return model.simulate(embedded, 'goal_history_pair', seed, omission)


def score_rows(rows, final=False):
    selected = [r for r in rows if not final or r['index'] % 8 == 0]
    return mean(r['choice_log_loss'] for r in selected) if selected else None


def winner_weights(scores, tolerance=1e-8):
    best = min(scores.values())
    winners = [name for name, loss in scores.items() if abs(loss - best) < tolerance]
    return {name: 1 / len(winners) for name in winners}


def policy_error(actual, predicted):
    require(len(actual) == len(predicted) > 0, 'Different forecast denominators')
    p = np.clip(np.asarray(actual), 1e-12, 1 - 1e-12)
    q = np.clip(np.asarray(predicted), 1e-12, 1 - 1e-12)
    return {'probability_rmse': float(np.sqrt(np.square(p - q).mean())),
            'probability_mae': float(np.abs(p - q).mean()),
            'bernoulli_kl': max(0., float(np.mean(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))))}


def run_person(payload):
    source, selected_root, actor, history, fresh_repeats, recovery_repeats = payload
    started = time.monotonic()
    model = ab.frozen_model(source)
    sm = checked(read(Path(source) / 'manifest.json'))
    old = checked(read(Path(selected_root) / 'jobs' / (actor['id'] + '.json')))['result']
    legacy = next(m for m in checked(read(Path(source) / 'jobs' / (actor['id'] + '.json')))['result']['models'] if m['variant'] == 'legacy')
    all_data = ab.matrix(model, history, 'goal_history_pair')
    old_prefix = {(f['family'], f['scheme'], f['cutoff']): f for f in old['prefix_fits']}
    old_full = {(f['family'], f['scheme']): f for f in old['full_fits']}
    truths, full_parameters = {}, {}
    for procedure, spec in PROCEDURES.items():
        if procedure == 'legacy':
            truths[procedure] = legacy['training_parameters']
            full_parameters[procedure] = legacy['full_parameters']
        else:
            truths[procedure] = old_prefix[spec['family'], spec['scheme'], 128]['parameters']
            full_parameters[procedure] = old_full[spec['family'], spec['scheme']]['parameters']
    candidate_source = [old_prefix['goal_previous_gain', 'state_ridge10', cutoff] for cutoff in refinement.CUTOFFS]
    prefix_replays, branch_replays = 0, 0
    for saved in candidate_source:
        cutoff = saved['cutoff']
        p, _ = fit_procedure(model, history, all_data, CANDIDATE, cutoff)
        close(p, saved['parameters'], 'candidate prefix fit')
        rows = forecasts(model, history, all_data, p, CANDIDATE, cutoff)
        close(rows, saved['prediction'], 'candidate prefix prediction')
        embedded = refinement.sampler_parameters(model, p, 'goal_previous_gain')
        omission = (sum(r['timed_out'] for r in history[:cutoff]) + .5) / (cutoff + 1)
        anchors = []
        for start in range(cutoff, cutoff + 64):
            position = start % 8 + 1
            if position not in rollout.HORIZONS:
                continue
            seeds = [f'estimation-drift-v1:{actor["id"]}:{cutoff}:{start + 1}:{r}' for r in range(128)]
            anchors.extend(rollout.anchor_diagnostics(model, embedded, history, start, seeds, omission, rollout.HORIZONS[position]))
            branch_replays += len(seeds)
        drift = rollout.summarize_anchors(anchors)
        close(drift, saved['drift'], 'candidate continuation calibration')
        for row in anchors:
            row.pop('reference_gap_replicates')
        close(anchors, saved['anchors'], 'candidate continuation anchors')
        prefix_replays += 1
    p, _ = fit_procedure(model, history, all_data, CANDIDATE, 192)
    saved_full = old_full['goal_previous_gain', 'state_ridge10']
    close(p, saved_full['parameters'], 'candidate full fit')
    omission_full = (sum(r['timed_out'] for r in history) + .5) / 193
    for d in saved_full['draws']:
        h, native = sample(model, CANDIDATE, p, f'{sm["configuration"]["seed"]}:{actor["id"]}:{d["repeat"]}', omission_full)
        fresh.close_metrics(fresh.metrics(h, native), {k: d[k] for k in fresh.METRICS})
    rolling = []
    for cutoff in ROLLING_CUTOFFS:
        for procedure in PROCEDURES:
            fitted, diagnostic = fit_procedure(model, history, all_data, procedure, cutoff)
            require(diagnostic['converged'], 'Nonconverged rolling fit')
            rows = forecasts(model, history, all_data, fitted, procedure, cutoff, 16)
            require(bool(rows), 'No rolling forecast choices')
            rolling.append({'procedure': procedure, 'cutoff': cutoff, 'prediction': rows,
                            'choice_loss': score_rows(rows), 'final_choice_loss': score_rows(rows, final=True)})
    novel_draws = {}
    for procedure in PROCEDURES:
        draws = []
        for repeat in range(fresh_repeats):
            h, native = sample(model, procedure, full_parameters[procedure], f'candidate-validation-fresh-v1:{actor["id"]}:{repeat}', omission_full)
            draws.append({'repeat': repeat, **fresh.metrics(h, native)})
        novel_draws[procedure] = draws
    recovery = []
    omission_train = (sum(r['timed_out'] for r in history[:128]) + .5) / 129
    for generator in PROCEDURES:
        truth = truths[generator]
        for repeat in range(recovery_repeats):
            h, _ = sample(model, generator, truth, f'candidate-validation-recovery-v1:{actor["id"]}:{generator}:{repeat}', omission_train)
            design = ab.matrix(model, h, 'goal_history_pair')
            oracle = forecasts(model, h, design, truth, generator, 128)
            scores, errors, recovered_own = {}, {}, None
            for procedure in PROCEDURES:
                fitted, diagnostic = fit_procedure(model, h, design, procedure, 128)
                require(diagnostic['converged'], 'Nonconverged recovery fit')
                predicted = forecasts(model, h, design, fitted, procedure, 128)
                require([r['index'] for r in predicted] == [r['index'] for r in oracle], 'Recovery forecast denominators differ')
                scores[procedure] = score_rows(predicted)
                errors[procedure] = policy_error([r['risky_probability'] for r in oracle], [r['risky_probability'] for r in predicted])
                if procedure == generator:
                    recovered_own = align_parameters(fitted, truth)
            truth_coefficients = {'intercept': truth['intercept'], **dict(zip(truth['features'], truth['coefficients']))}
            recovery.append({'generator': generator, 'repeat': repeat, 'oracle_choice_loss': score_rows(oracle),
                'choice_losses': scores, 'predictive_selection_weights': winner_weights(scores), 'policy_errors': errors,
                'true_coefficients': truth_coefficients, 'matched_recovered_coefficients_on_generating_scale': recovered_own})
    return {'participant': actor['id'], 'profile': actor['original_profile'], 'empirical': old['empirical'],
        'replay': {'prefix_fits_and_predictions': prefix_replays, 'full_fit': True, 'fresh_sessions': len(saved_full['draws']),
                   'continuation_branches': branch_replays, 'continuation_anchors_and_calibration': True},
        'rolling': rolling, 'novel_draws': novel_draws, 'recovery': recovery, 'elapsed_seconds': time.monotonic() - started}


def influence(values):
    a = np.asarray(values, dtype=float)
    require(len(a) >= 2, 'Need at least two participants for influence analysis')
    leave_one = (a.sum() - a) / (len(a) - 1)
    remove = min(5, len(a) - 1)
    worst = np.sort(a)[remove:]
    return {'participants': len(a), 'mean_difference': float(a.mean()),
            'leave_one_out_mean_range': [float(leave_one.min()), float(leave_one.max())],
            'mean_after_removing_largest_five_improvements': float(worst.mean()),
            'removed_for_sensitivity_only': remove}


def summarize(results, manifest):
    rolling_groups, rolling_comparisons, stability, novel_groups, novel_comparisons = [], [], [], [], []
    for profile in ('all', *ab.PROFILES):
        subset = [j for j in results if profile == 'all' or j['profile'] == profile]
        if not subset:
            continue
        for procedure in PROCEDURES:
            people_rows = [[r for w in j['rolling'] if w['procedure'] == procedure for r in w['prediction']] for j in subset]
            rolling_groups.append({'profile': profile, 'procedure': procedure, 'participants': len(subset),
                'choice_loss': mean(score_rows(r) for r in people_rows), 'final_choice_loss': mean(score_rows(r, True) for r in people_rows)})
            for cutoff in ROLLING_CUTOFFS:
                windows = [next(w for w in j['rolling'] if w['procedure'] == procedure and w['cutoff'] == cutoff) for j in subset]
                final_values = [w['final_choice_loss'] for w in windows if w['final_choice_loss'] is not None]
                rolling_groups.append({'profile': profile, 'procedure': procedure, 'cutoff': cutoff, 'participants': len(windows),
                    'choice_loss': mean(w['choice_loss'] for w in windows),
                    'final_choice_loss': mean(final_values) if final_values else None, 'final_eligible_participants': len(final_values)})
            metrics = {}
            for metric in fresh.METRICS:
                observed = [j['empirical'][metric] for j in subset]
                simulated = [mean(d[metric] for d in j['novel_draws'][procedure]) for j in subset]
                metrics[metric] = {'observed_mean': mean(observed), 'simulated_mean': mean(simulated),
                                  'mae': mean(abs(a - b) for a, b in zip(observed, simulated))}
            novel_groups.append({'profile': profile, 'procedure': procedure, 'participants': len(subset), 'metrics': metrics})
        for baseline in PROCEDURES:
            if baseline == CANDIDATE:
                continue
            differences = []
            for j in subset:
                candidate_rows = [r for w in j['rolling'] if w['procedure'] == CANDIDATE for r in w['prediction']]
                baseline_rows = [r for w in j['rolling'] if w['procedure'] == baseline for r in w['prediction']]
                require([r['index'] for r in candidate_rows] == [r['index'] for r in baseline_rows], 'Rolling denominators differ')
                differences.append(score_rows(candidate_rows) - score_rows(baseline_rows))
            comparison = {'profile': profile, 'baseline': baseline, 'candidate': CANDIDATE, **ab.paired(differences)}
            if len(differences) >= 2:
                comparison['influence'] = influence(differences)
            rolling_comparisons.append(comparison)
            novel_comparisons.append({'profile': profile, 'baseline': baseline, 'candidate': CANDIDATE,
                'metrics': {metric: ab.paired([abs(mean(d[metric] for d in j['novel_draws'][CANDIDATE]) - j['empirical'][metric])
                    - abs(mean(d[metric] for d in j['novel_draws'][baseline]) - j['empirical'][metric]) for j in subset]) for metric in fresh.METRICS}})
    for cutoff in ROLLING_CUTOFFS:
        differences = [next(w['choice_loss'] for w in j['rolling'] if w['procedure'] == CANDIDATE and w['cutoff'] == cutoff)
                       - next(w['choice_loss'] for w in j['rolling'] if w['procedure'] == 'previous_gain_reference' and w['cutoff'] == cutoff) for j in results]
        stability.append({'cutoff': cutoff, **ab.paired(differences)})
    selections = {g: {p: 0. for p in PROCEDURES} for g in PROCEDURES}
    family_selection = {}
    policy_recovery, parameter_recovery = [], []
    for generator in PROCEDURES:
        cases = [c for j in results for c in j['recovery'] if c['generator'] == generator]
        for case in cases:
            for winner, weight in case['predictive_selection_weights'].items():
                selections[generator][winner] += weight
        for procedure in PROCEDURES:
            policy_recovery.append({'generator': generator, 'fitting_procedure': procedure, 'cases': len(cases),
                **{metric: mean(c['policy_errors'][procedure][metric] for c in cases) for metric in ('probability_rmse', 'probability_mae', 'bernoulli_kl')},
                'mean_choice_loss': mean(c['choice_losses'][procedure] for c in cases)})
        family_selection[generator] = {}
        for procedure, count in selections[generator].items():
            family = PROCEDURES[procedure]['family']
            family_selection[generator][family] = family_selection[generator].get(family, 0.) + count
        for feature in cases[0]['true_coefficients']:
            truths, recovered = [], []
            all_errors = []
            for j in results:
                cs = [c for c in j['recovery'] if c['generator'] == generator]
                true = cs[0]['true_coefficients'][feature]
                recovered_values = [c['matched_recovered_coefficients_on_generating_scale'][feature] for c in cs]
                truths.append(true)
                recovered.append(mean(recovered_values))
                all_errors.extend(v - true for v in recovered_values)
            a, b = np.asarray(truths), np.asarray(recovered)
            correlation = float(np.corrcoef(a, b)[0, 1]) if len(a) >= 2 and a.std() > 1e-12 and b.std() > 1e-12 else None
            parameter_recovery.append({'generating_procedure': generator, 'feature': feature, 'participants': len(results),
                'correlation_of_true_and_person_mean_recovered': correlation, 'mean_bias': float(np.mean(all_errors)),
                'rmse': float(np.sqrt(np.mean(np.square(all_errors)))), 'generating_coefficient_sd': float(a.std())})
    omitted_profiles = []
    for omitted in ab.PROFILES:
        subset = [j for j in results if j['profile'] != omitted]
        if not subset:
            continue
        values = []
        for j in subset:
            cs = [r for w in j['rolling'] if w['procedure'] == CANDIDATE for r in w['prediction']]
            bs = [r for w in j['rolling'] if w['procedure'] == 'previous_gain_reference' for r in w['prediction']]
            values.append(score_rows(cs) - score_rows(bs))
        omitted_profiles.append({'profile_omitted_for_sensitivity_only': omitted, **ab.paired(values)})
    return {'manifest_sha256': manifest['sha256'], 'participants': len(results), 'rolling_groups': rolling_groups,
        'rolling_comparisons': rolling_comparisons, 'rolling_window_stability': stability, 'leave_one_profile_out': omitted_profiles,
        'novel_seed_fresh_groups': novel_groups, 'novel_seed_fresh_comparisons': novel_comparisons,
        'synthetic_predictive_selection_counts': selections, 'synthetic_feature_family_selection_counts': family_selection,
        'policy_recovery': policy_recovery, 'parameter_recovery': parameter_recovery, 'limits': manifest['limits']}


def render_report(output, summary, verification, manifest):
    lines = ['FROZEN TBS CANDIDATE: INTERNAL VALIDATION', '=' * 84, '',
        'Candidate: goal_previous_gain / state_ridge10.',
        'Status: frozen research candidate; no existing actor is replaced.',
        f"Participants: {summary['participants']}. New human validation data: none.", '',
        'FULL NUMERICAL REPLAY OF THE SELECTED CANDIDATE',
        f"Prefix fits/predictions replayed: {verification['prefix_fits_and_predictions_replayed']}.",
        f"Full-history fits replayed: {verification['full_fits_replayed']}.",
        f"Original fresh sessions replayed: {verification['fresh_sessions_replayed']}.",
        f"Continuation branches, anchors and synthetic calibration replayed: {verification['continuation_branches_replayed']}.", '',
        'FIXED TWO-BLOCK FORWARD FORECAST WINDOWS',
        'Train through trials 48,64,...,176; forecast the following 16 trials.',
        'Forecast windows do not overlap; nested training sets remain dependent.',
        'All these human records were examined previously, so this is temporal sensitivity.', '',
        f"{'Procedure':36s} {'Choice loss':>13s} {'Final loss':>13s}"]
    for g in summary['rolling_groups']:
        if g['profile'] == 'all' and 'cutoff' not in g:
            lines.append(f"{g['procedure']:36s} {g['choice_loss']:13.6f} {g['final_choice_loss']:13.6f}")
    lines += ['', 'CANDIDATE MINUS BASELINE: PAIRED FORWARD LOSS', '']
    for c in summary['rolling_comparisons']:
        if c['profile'] == 'all':
            low, high = c['bootstrap_95_interval']
            lines.append(f"{c['baseline']:36s} {c['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}]; improved {c['improved']}/{c['participants']}")
            if 'influence' in c:
                low, high = c['influence']['leave_one_out_mean_range']
                lines.append(f"  Leave-one-person-out mean range [{low:+.6f}, {high:+.6f}]. Removing the five largest improvements: {c['influence']['mean_after_removing_largest_five_improvements']:+.6f}.")
    lines += ['', 'NEW-SEED FRESH SIMULATIONS: INDIVIDUAL ABSOLUTE ERRORS',
        f"{'Procedure':36s} {'Score':>10s} {'Attain pp':>11s} {'Risk pp':>10s} {'Final pp':>10s} {'Repeat pp':>10s}"]
    for g in summary['novel_seed_fresh_groups']:
        if g['profile'] == 'all':
            m = g['metrics']
            lines.append(f"{g['procedure']:36s} {m['score']['mae']:10.2f}" + ''.join(f"{100 * m[k]['mae']:11.3f}" for k in ('attainment', 'risky_rate', 'final_risky_rate', 'choice_repeat_rate')))
    lines += ['', 'CONDITIONAL SYNTHETIC PREDICTIVE SELECTION',
        f"{manifest['configuration']['recovery_repeats']} datasets per generating procedure/person; every fitting procedure refit to trials 1-128, then scored on 129-192.",
        'Rows indicate the procedure supplying generating point estimates; columns count',
        'best held-out loss. These are fitting procedures, NOT distinct psychological',
        'mechanisms. In particular, ridge and reference share the same feature family.', '']
    for generator, counts in summary['synthetic_predictive_selection_counts'].items():
        lines.append(generator + ': ' + ', '.join(f'{name}={count:.1f}' for name, count in counts.items()))
    lines += ['', 'CANDIDATE POLICY RECOVERY UNDER CANDIDATE-GENERATED DATA', '']
    for r in summary['policy_recovery']:
        if r['generator'] == CANDIDATE:
            lines.append(f"{r['fitting_procedure']:36s} probability RMSE {r['probability_rmse']:.5f}; KL {r['bernoulli_kl']:.6f}")
    lines += ['', 'MATCHED CANDIDATE PARAMETER RECOVERY',
        'Recovered coefficients are mapped to the generating standardization before comparison.',
        'Correlations use one mean recovered coefficient per participant, not 240 independent people.', '']
    for r in summary['parameter_recovery']:
        if r['generating_procedure'] == CANDIDATE:
            correlation = 'undefined' if r['correlation_of_true_and_person_mean_recovered'] is None else f"{r['correlation_of_true_and_person_mean_recovered']:.3f}"
            lines.append(f"{r['feature']:36s} correlation {correlation:>9s}; bias {r['mean_bias']:+.4f}; RMSE {r['rmse']:.4f}; true SD {r['generating_coefficient_sd']:.4f}")
    lines += ['', 'LIMITS', *('- ' + s for s in summary['limits']), '',
        'CANDIDATE.json freezes the procedure, code hashes and all source candidate parameters.',
        'summary.json includes profiles, temporal influence and recovery comparisons.',
        'provenance/scripts and provenance/runtime retain the code used for this validation.']
    (output / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ab.DEFAULT_SOURCE)
    parser.add_argument('--selected-root', type=Path, default=refinement.OUTPUT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fresh-repeats', type=int, default=256)
    parser.add_argument('--recovery-repeats', type=int, default=4)
    parser.add_argument('--participants', nargs='+', help='Optional engineering subset')
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    require(args.fresh_repeats >= 2 and args.recovery_repeats >= 1, 'Invalid repetitions')
    source, selected, output = [p.resolve() for p in (args.source_root, args.selected_root, args.output_dir)]
    sm, actors, histories, packages = ab.validate_source(source)
    fm = estimation.validate_previous(selected, sm)
    require(fm['runner_sha256'] == sha(refinement.__file__), 'Selected implementation changed')
    for helper in (ab, fresh, estimation, rollout):
        require(fm['helpers_sha256'][Path(helper.__file__).name] == sha(helper.__file__), 'Selected helper changed')
    if args.participants:
        require(len(set(args.participants)) == len(args.participants) and set(args.participants) <= {a['id'] for a in actors}, 'Invalid participants')
        actors = [a for a in actors if a['id'] in args.participants]
    snapshots = {}
    for actor in actors:
        saved = checked(read(selected / 'jobs' / (actor['id'] + '.json')))
        require(saved['manifest_sha256'] == fm['sha256'] and saved['result']['participant'] == actor['id'], 'Wrong selected participant scope')
        j = saved['result']
        snapshots[actor['id']] = {'prefix_parameters': {str(f['cutoff']): f['parameters'] for f in j['prefix_fits']
            if f['family'] == 'goal_previous_gain' and f['scheme'] == 'state_ridge10'},
            'full_parameters': next(f['parameters'] for f in j['full_fits'] if f['family'] == 'goal_previous_gain' and f['scheme'] == 'state_ridge10')}
    code = {Path(helper.__file__).name: sha(helper.__file__) for helper in HELPERS}
    code[Path(__file__).name] = sha(__file__)
    manifest = seal({'version': 'tbs-candidate-validation-1.0', 'source_manifest_sha256': sm['sha256'],
        'selected_manifest_sha256': fm['sha256'], 'code_sha256': code, 'packages': packages,
        'configuration': {'candidate': CANDIDATE, 'procedures': PROCEDURES, 'participants': [a['id'] for a in actors],
            'rolling_cutoffs': list(ROLLING_CUTOFFS), 'rolling_horizon': 16, 'fresh_repeats': args.fresh_repeats,
            'recovery_repeats': args.recovery_repeats, 'recovery_fit_cutoff': 128, 'full_selected_candidate_replay': True,
            'no_tuning_or_actor_promotion': True},
        'engineering': bool(args.participants) or args.fresh_repeats != 256 or args.recovery_repeats != 4,
        'limits': ['Internal validation on an already examined human cohort. No new human observations and no external validation claim.',
            'The candidate was selected using this cohort. New forecast windows, seeds and synthetic data do not remove selection bias.',
            'Forward test windows do not overlap, but training sets are nested. Participant is the bootstrap unit; intervals are unadjusted for selection/multiplicity.',
            'Influence exclusions are sensitivity checks only. Every participant remains in the primary analysis.',
            'Synthetic recovery is conditional on the fitted generating range, known uniform offer law, task generator and point estimates.',
            'Fitting procedures with different penalties but identical features are not distinct generative mechanisms. Selection counts do not establish mechanism identification.',
            'Parameter recovery aligns scaling before comparison and averages replicates within participant. Shrinkage bias and small generating ranges can limit correlations.',
            'Policy recovery is measured on synthetic held-out states and does not establish correctness on human or intervention-generated states.',
            'Fresh full-history simulations measure reconstruction and omit parameter uncertainty; fresh seeds supply simulation sensitivity, not independent human replication.',
            'No existing actor is changed and no assistance experiment is launched.']})
    frozen = seal({'candidate_id': 'tbs_goal_previous_gain_state_ridge10_v1', 'selected_source_manifest_sha256': fm['sha256'],
        'validation_manifest_sha256': manifest['sha256'], 'family': 'goal_previous_gain', 'scheme': 'state_ridge10',
        'features': ab.feature_names(ab.frozen_model(source), 'goal_previous_gain'), 'code_sha256': code,
        'penalty': {'intercept': .001, 'other_slopes': 1., 'targeted_slopes': 10., 'targeted_features': refinement.SCHEMES['state_ridge10']['shrink']},
        'parameters': snapshots, 'status': 'frozen research candidate, not installed'})
    for protected in (source, selected):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output), 'Keep validation outputs separate from source artifacts')
    output.mkdir(parents=True, exist_ok=True)
    with ab.lease(output / '.runner.lock'):
        if (output / 'manifest.json').exists():
            require(checked(read(output / 'manifest.json')) == manifest, 'Resume refused: code, inputs, packages or configuration changed')
            require(checked(read(output / 'CANDIDATE.json')) == frozen, 'Frozen candidate changed')
        else:
            require(not any(p.name != '.runner.lock' for p in output.iterdir()), 'Use an empty output directory')
            write(output / 'manifest.json', manifest)
            write(output / 'CANDIDATE.json', frozen)
            scripts = output / 'provenance/scripts'
            scripts.mkdir(parents=True)
            for path in [Path(helper.__file__) for helper in HELPERS] + [Path(__file__)]:
                shutil.copy2(path, scripts / path.name)
            shutil.copytree(source / 'provenance/runtime', output / 'provenance/runtime')
        for name, expected in code.items():
            require(sha(output / 'provenance/scripts' / name) == expected, 'Validation code snapshot changed')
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
                futures = {pool.submit(run_person, (str(source), str(selected), a, histories[a['id']], args.fresh_repeats, args.recovery_repeats)): a for a in todo}
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    write(output / 'jobs' / (result['participant'] + '.json'), seal({'manifest_sha256': manifest['sha256'], 'result': result}))
                    results.append(result)
                    write(output / 'status.json', {'status': 'running', 'completed_participants': len(results), 'total_participants': len(actors)})
                    print(f"Validated {result['participant']} ({len(results)}/{len(actors)}) in {result['elapsed_seconds']:.1f}s", flush=True)
            results.sort(key=lambda r: r['participant'])
            summary = summarize(results, manifest)
            write(output / 'summary.json', seal(summary))
            paths = [output / 'summary.json', output / 'CANDIDATE.json', *sorted((output / 'jobs').glob('*.json')),
                     *sorted(p for p in (output / 'provenance').rglob('*') if p.is_file())]
            verification = {'manifest_sha256': manifest['sha256'], 'numerical_replay_verified': True,
                'prefix_fits_and_predictions_replayed': sum(j['replay']['prefix_fits_and_predictions'] for j in results),
                'full_fits_replayed': len(results), 'fresh_sessions_replayed': sum(j['replay']['fresh_sessions'] for j in results),
                'continuation_branches_replayed': sum(j['replay']['continuation_branches'] for j in results),
                'files_sha256': {str(p.relative_to(output)): sha(p) for p in paths}, 'external_validation': False, 'candidate_promoted': False}
            write(output / 'VERIFICATION.json', seal(verification))
            render_report(output, summary, verification, manifest)
            write(output / 'status.json', {'status': 'complete', 'participants': len(results), 'numerical_replay_verified': True,
                'new_seed_sessions': len(results) * len(PROCEDURES) * args.fresh_repeats,
                'synthetic_recovery_datasets': len(results) * len(PROCEDURES) * args.recovery_repeats,
                'synthetic_recovery_fits': len(results) * len(PROCEDURES) ** 2 * args.recovery_repeats,
                'rolling_fits': len(results) * len(PROCEDURES) * len(ROLLING_CUTOFFS),
                'engineering': manifest['engineering'], 'external_validation': False, 'candidate_promoted': False})
            print('Saved', output / 'REPORT.txt', flush=True)
        except BaseException as error:
            write(output / 'status.json', {'status': 'failed', 'completed_participants': len(results), 'total_participants': len(actors), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
