#!/usr/bin/env python3
"""Describe score/behaviour error against fitted-model replicate variability.

This is a conditional noise reference, not independent validation or a refit
bootstrap. Leave-one-out centering avoids scoring a replica against a mean
that contains that same replica.
"""
import argparse
from pathlib import Path

import tbs_feature_ablation as ab
import tbs_estimation_drift as study
import tbs_fresh_fidelity as fresh
import numpy as np


def checked_run(path):
    manifest = ab.checked(ab.read(path / 'manifest.json'))
    verification = ab.checked(ab.read(path / 'VERIFICATION.json'))
    ab.require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'], 'Verification scope differs')
    ab.require(ab.read(path / 'status.json')['status'] == 'complete' and not manifest['engineering'], 'Use a completed scientific run')
    for name, expected in verification['files_sha256'].items():
        ab.require(ab.sha(path / name) == expected, 'Changed result artifact: ' + name)
    return manifest


def reference(samples, observed):
    samples, observed = np.asarray(samples, dtype=float), np.asarray(observed, dtype=float)
    ab.require(samples.ndim == 2 and samples.shape[0] == len(observed) and samples.shape[1] >= 2, 'Wrong replica dimensions')
    n = samples.shape[1]
    means = samples.mean(axis=1)
    empirical_error = np.abs(observed - means)
    replica_errors = np.abs(samples - (samples.sum(axis=1, keepdims=True) - samples) / (n - 1))
    cohort_errors = replica_errors.mean(axis=0)
    return {'participants': len(observed), 'replicas': n, 'observed_mae': float(empirical_error.mean()),
        'model_expected_leave_one_out_mae': float(cohort_errors.mean()),
        'replicate_cohort_mae_95_interval': np.quantile(cohort_errors, [.025, .975]).tolist(),
        'observed_mae_inside_reference_interval': bool(np.quantile(cohort_errors, .025) <= empirical_error.mean() <= np.quantile(cohort_errors, .975))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--estimation-root', type=Path, default=study.OUTPUT)
    parser.add_argument('--fresh-root', type=Path, default=fresh.DEFAULT_OUTPUT)
    args = parser.parse_args()
    current, previous = args.estimation_root.resolve(), args.fresh_root.resolve()
    cm, pm = checked_run(current), checked_run(previous)
    ab.require(cm['fresh_manifest_sha256'] == pm['sha256'], 'Different source cohort')
    cohort = cm['configuration']['participants']
    ab.require(cohort == pm['configuration']['participants'] and len(cohort) == 60, 'Cohort mismatch')
    models = {variant + '/joint': [] for variant in fresh.VARIANTS}
    models.update({variant + '/choice': [] for variant in study.FEATURES})
    observations = []
    for who in cohort:
        old = ab.checked(ab.read(previous / 'jobs' / (who + '.json')))['result']
        new = ab.checked(ab.read(current / 'jobs' / (who + '.json')))['result']
        ab.require(new['empirical'] == old['empirical'], 'Different empirical outcomes')
        observations.append(new['empirical'])
        for model in old['models']:
            models[model['variant'] + '/joint'].append(model['draws'])
        for model in new['full_fits']:
            if model['objective'] == 'choice':
                models[model['feature_set'] + '/choice'].append(model['draws'])
    # Legacy is a choice-only refit in v2, despite the shared key format above.
    models['legacy/choice'] = models.pop('legacy/joint')
    result = {'runner_sha256': ab.sha(__file__), 'estimation_manifest_sha256': cm['sha256'],
              'fresh_manifest_sha256': pm['sha256'], 'models': {}, 'limits': [
                  'A fitted-model replicate reference, not an empirical human repeat-session estimate or independent validation.',
                  'Observed outcomes also contributed to full-history fitting; favorable agreement can reflect in-sample fitting.',
                  'Parameters remain fixed: this reference omits fitting uncertainty and does not simulate/refit the estimation procedure.',
                  'Replicas use leave-one-out means. The observed outcome uses the mean of all 256 simulations.',
                  'The interval is variation across hypothetical cohort realizations under the fitted model, not a confidence interval for model adequacy.']}
    for name, people in models.items():
        result['models'][name] = {metric: reference([[d[metric] for d in draws] for draws in people], [o[metric] for o in observations])
                                  for metric in fresh.METRICS}
    ab.write(current / 'NOISE_REFERENCE.json', ab.seal(result))
    lines = ['TBS SCORE ERROR AND FITTED-MODEL REPLICATE VARIABILITY', '=' * 78, '',
        '60 participants; 256 fresh task realizations per fitted person.',
        'Reference errors compare each replica with the mean of the other 255.', '',
        f"{'Model/objective':32s} {'Observed MAE':>13s} {'Expected MAE':>13s} {'Reference 95% range':>25s}"]
    for name, values in result['models'].items():
        score = values['score']
        low, high = score['replicate_cohort_mae_95_interval']
        lines.append(f"{name:32s} {score['observed_mae']:13.2f} {score['model_expected_leave_one_out_mae']:13.2f} [{low:10.2f}, {high:10.2f}]")
    lines += ['', 'Interpretation: an observed score error comparable to this reference can',
              'arise from outcome/task variability already present in the fitted model.',
              'This comparison alone neither proves model adequacy nor establishes an',
              'irreducible ceiling on fidelity. Repeat human sessions would be needed',
              'to measure empirical repeatability.', '', 'LIMITS', *('- ' + s for s in result['limits'])]
    (current / 'NOISE_REFERENCE.txt').write_text('\n'.join(lines) + '\n')
    print('Saved', current / 'NOISE_REFERENCE.txt')


if __name__ == '__main__':
    main()
