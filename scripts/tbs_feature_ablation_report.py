#!/usr/bin/env python3
"""Render auditable plain-text summaries of the completed TBS ablation."""
import argparse
from pathlib import Path

from tbs_feature_ablation import DEFAULT_OUTPUT, SPECS, checked, read, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    manifest = checked(read(root / 'manifest.json'))
    summary = checked(read(root / 'summary.json'))
    status = read(root / 'status.json')
    require(status['status'] == 'complete', 'Complete the comparison first')
    require(summary['manifest_sha256'] == manifest['sha256'], 'Wrong summary scope')
    jobs = []
    for who in manifest['configuration']['participants']:
        saved = checked(read(root / 'jobs' / (who + '.json')))
        require(saved['manifest_sha256'] == manifest['sha256'] and saved['result']['participant'] == who, 'Wrong participant checkpoint')
        jobs.append(saved['result'])
    cutoffs = manifest['configuration']['cutoffs']
    require(len(jobs) == summary['participants'], 'Participant count mismatch')
    require(all(len(j['forecasts']) == len(cutoffs) * len(SPECS) for j in jobs), 'Missing forecasts')
    groups = {(g['cutoff'], g['variant']): g for g in summary['groups'] if g['profile'] == 'all'}
    comparisons = {(c['cutoff'], c['candidate'], c['baseline']): c for c in summary['paired_comparisons'] if c['profile'] == 'all'}
    lines = [
        'TBS FEATURE ABLATION AND PARTICIPANT DIAGNOSTICS',
        '=' * 70,
        '',
        'Exploratory follow-up to fidelity v2, 30 November 2026.',
        f"Participants: {len(jobs)}; fits: {status['fits']}; forecast horizon: {manifest['configuration']['horizon']} trials.",
        f"Original-model forecasts reproduced at cutoff 128: {summary['v2_baselines_reproduced']}.",
        f"Maximum probability difference from v2: {summary['v2_max_probability_error']:.3g}.",
        f"Frozen packages: {manifest['packages']}.",
        f"Source manifest SHA256: {manifest['source_manifest_sha256']}",
        f"Diagnostic manifest SHA256: {manifest['sha256']}",
        '',
        'MEAN CHRONOLOGICAL CHOICE LOG LOSS (lower is better)',
        'Cutoff is the last training trial. Each forecast covers the next 64 trials.',
        '',
        f"{'Variant':34s}" + ''.join(f"{c:>12d}" for c in cutoffs),
        '-' * (34 + 12 * len(cutoffs)),
    ]
    for variant in SPECS:
        lines.append(f'{variant:34s}' + ''.join(f"{groups[c, variant]['mean_choice_log_loss']:12.6f}" for c in cutoffs))
    lines += ['', 'PAIRED DIFFERENCES FOR GOAL_PREVIOUS_GAIN',
              'Candidate minus baseline. Intervals resample participants, not trials.',
              '20000 bootstrap resamples; exploratory, without multiplicity adjustment.', '']
    for cutoff in cutoffs:
        for baseline in ('legacy', 'goal_pair', 'goal_history_pair'):
            c = comparisons[cutoff, 'goal_previous_gain', baseline]
            low, high = c['bootstrap_95_interval']
            lines.append(f"cutoff {cutoff:3d} vs {baseline:20s}: {c['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}]; improved {c['improved']}/{c['participants']}")
    lines += ['', 'INTERPRETATION',
        '- The isolated previous-risky-choice x positive-gain feature gives the',
        '  lowest mean loss at all three cutoffs. Its incremental benefit over',
        '  goal_pair is uncertain: all three paired 95% intervals include zero.',
        '- Adding session progress alone worsens mean prediction at each cutoff.',
        '  Removing progress from the full history model improves prediction',
        '  at each cutoff, but does not establish that the other history terms',
        '  improve on the simpler models.',
        '- Tenfold progress shrinkage reduces the full model failures but its',
        '  mean loss remains above legacy at each cutoff.',
        '- A short-list candidate is not an approved actor replacement. Check',
        '  fresh behavioural/outcome fidelity and recovery before promotion.',
        '- These ablations were motivated by inspected v2 results. The overlapping',
        '  windows are sensitivity checks, not independent replication.', '']
    lines += ['SEVERE FORECAST ERRORS AT CUTOFF 128',
              'Observed choices assigned probability below 1%; descriptive counts.', '']
    if 128 in cutoffs:
        for variant in SPECS:
            g = groups[128, variant]
            lines.append(f"{variant:34s} {g['choices_with_true_probability_below_01']:4d} choices in {g['participants_with_true_probability_below_01']:2d} participants")
    example = next((j for j in jobs if j['participant'] == 'reconstructed_E007'), None)
    if example is not None:
        lines += ['', 'E007: SESSION-PROGRESS FAILURE CASE',
                  'Retained in every aggregate; never removed or used alone to tune a model.', '']
        for f in example['forecasts']:
            if f['cutoff'] == 128:
                d = f['diagnostics']
                lines.append(f"{f['variant']:34s} loss {d['mean_choice_log_loss']:.6f}; predicted risky {d['predicted_risky_rate']:.6f}; observed {d['observed_risky_rate']:.6f}")
        lines += ['', 'Removing progress reduces the extreme E007 failure, but does not',
                  'make the remaining history terms better than goal_pair for this person.']
    lines += ['', 'PROFILE CHECK: GOAL_PREVIOUS_GAIN MINUS LEGACY AT CUTOFF 128', '']
    for c in summary['paired_comparisons']:
        if c['cutoff'] == 128 and c['candidate'] == 'goal_previous_gain' and c['baseline'] == 'legacy' and c['profile'] != 'all':
            low, high = c['bootstrap_95_interval']
            lines.append(f"{c['profile']:20s} n={c['participants']:2d}; delta {c['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}]; improved {c['improved']}")
    lines += ['', 'LIMITS', *('- ' + limit for limit in manifest['limits']), '',
              'REPRODUCE / RESUME',
              '.venv/bin/python -B scripts/tbs_feature_ablation.py --workers 4',
              '.venv/bin/python -B scripts/tbs_feature_ablation_report.py', '',
              'See PARTICIPANTS.txt for every participant/window/model; sealed jobs',
              'retain coefficients, scaling, optimizer diagnostics and per-trial forecasts.']
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
    individual = ['TBS PARTICIPANT FORECAST DIAGNOSTICS',
                  'Losses are per eligible held-out choice. Profiles are reporting metadata.',
                  'Tail count = observed choices assigned probability below 1%.', '']
    for job in jobs:
        individual += [job['participant'] + ' | ' + job['profile'], '-' * 100,
                       f"{'Cutoff':>6s} {'Variant':34s} {'N':>3s} {'Loss':>9s} {'Brier':>9s} {'Risk obs':>9s} {'Risk pred':>9s} {'Tail':>5s}"]
        for f in job['forecasts']:
            d = f['diagnostics']
            individual.append(f"{f['cutoff']:6d} {f['variant']:34s} {d['choices']:3d} {d['mean_choice_log_loss']:9.6f} {d['mean_brier']:9.6f} {d['observed_risky_rate']:9.6f} {d['predicted_risky_rate']:9.6f} {d['true_choice_probability_below_01']:5d}")
        individual.append('')
    (root / 'PARTICIPANTS.txt').write_text('\n'.join(individual) + '\n')
    print('Saved', root / 'REPORT.txt')
    print('Saved', root / 'PARTICIPANTS.txt')


if __name__ == '__main__':
    main()
