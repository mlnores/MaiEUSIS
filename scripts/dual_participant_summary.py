"""Person-first, task-separated contrasts and generator/observer mismatch checks."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
import dual_participant_support as study

CONTRASTS = (('targeted', 'generic'), ('generic', 'A'), ('targeted', 'A'),
             ('targeted', 'untargeted'), ('targeted', 'focus_ignored'), ('targeted', 'history_shuffled'))


def effect(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261203)
    boot = a[rng.integers(0, len(a), (20000, len(a)))].mean(axis=1)
    return {'participants': len(a), 'mean': float(a.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(),
            'better': int(np.sum(a > 0)), 'worse': int(np.sum(a < 0)), 'tied': int(np.sum(a == 0))}


def calibration(records):
    bins = []
    for i in range(10):
        rows = [r['calibration_bins'][i] for r in records]
        n = sum(r['n'] for r in rows)
        confidence = sum(r['confidence_sum'] for r in rows) / n if n else None
        accuracy = sum(r['correct_sum'] for r in rows) / n if n else None
        bins.append({'bin': i, 'n': n, 'confidence': confidence, 'accuracy': accuracy})
    total = sum(b['n'] for b in bins)
    return {'bins': bins, 'pooled_ece': sum(b['n'] * abs(b['confidence'] - b['accuracy']) for b in bins if b['n']) / total if total else None,
            'scope': 'Top-choice confidence bins; descriptive pooled trials, no trial-level inference.'}


def summarize(root, save=True):
    m = study.load(root)
    people = {a['id']: a for a in study.read(root / 'inputs/participants.json')}
    ids = m['configuration']['ids']
    contrasts, human, prediction = [], [], []
    person_effects = defaultdict(list)
    person_predictions = defaultdict(list)
    baseline_outcomes = defaultdict(list)
    gate_rates = defaultdict(list)
    unaided_gate_rates = defaultdict(list)
    coverage = Counter()
    for who in ids:
        for repeat in range(m['configuration']['repeats']):
            job = study.read_job(root / 'jobs' / f'{who}-r{repeat}.json.gz')
            study.require(job['manifest_sha256'] == m['sha256'], 'Wrong summary scope')
            result = job['result']
            coverage.update(result['coverage'])
            if repeat == 0:
                human.append({'participant': who, 'models': result['human_validation']})
            by_cell = defaultdict(dict)
            for session in result['sessions']:
                task, generator, observer = (session[k] for k in ('task', 'generator', 'observer'))
                cell = (task, generator, observer)
                by_cell[cell][session['arm'], session['scenario']] = session
                if session['arm'] == 'A':
                    person_predictions[who, *cell].append(session['prediction'])
                    baseline_outcomes[who, *cell].append(session['metrics'])
                    unaided_gate_rates[who, *cell].append(mean(int(c['intervene']) for c in session['shadow_events']))
                if session['scenario'] == 'review':
                    gate_rates[who, *cell, session['arm']].append(mean(int(c['decision']['evidence']['shadow_intervene']) for c in session['cues']))
            for cell, sessions in by_cell.items():
                for scenario in study.SCENARIOS:
                    for left, right in CONTRASTS:
                        l = sessions[left, scenario]
                        r = sessions['A', 'unassisted'] if right == 'A' else sessions[right, scenario]
                        person_effects[who, *cell, scenario, left + '-' + right].append(l['metrics']['primary'] - r['metrics']['primary'])
    for key, values in person_effects.items():
        who, task, generator, observer, scenario, contrast = key
        contrasts.append({'participant': who, 'profile': people[who]['original_profile'], 'task': task,
                          'generator': generator, 'observer': observer, 'scenario': scenario, 'contrast': contrast,
                          'effect': mean(values), 'per_repeat': values})
    groups = []
    cell_keys = sorted({tuple(r[k] for k in ('task', 'generator', 'observer', 'scenario', 'contrast')) for r in contrasts})
    for task, generator, observer, scenario, contrast in cell_keys:
        for profile in ('all', *study.helper.PROFILES):
            rows = [r for r in contrasts if (r['task'], r['generator'], r['observer'], r['scenario'], r['contrast']) == (task, generator, observer, scenario, contrast)
                    and (profile == 'all' or r['profile'] == profile)]
            if rows:
                groups.append({'task': task, 'generator': generator, 'observer': observer, 'scenario': scenario,
                               'contrast': contrast, 'profile': profile, **effect([r['effect'] for r in rows])})
    for key, records in person_predictions.items():
        who, task, generator, observer = key
        prediction.append({'participant': who, 'task': task, 'generator': generator, 'observer': observer,
                           **{metric: mean(r[metric] for r in records) for metric in ('nll', 'brier', 'top1_accuracy')},
                           'calibration': calibration(records),
                           'baseline_primary': mean(r['primary'] for r in baseline_outcomes[key]),
                           'unassisted_shadow_gate_rate': mean(unaided_gate_rates[key]),
                           'targeted_shadow_gate_rate': mean(gate_rates[who, task, generator, observer, 'targeted'])})
    forecasts = []
    for cell in sorted({tuple(r[k] for k in ('task', 'generator', 'observer')) for r in prediction}):
        rows = [r for r in prediction if tuple(r[k] for k in ('task', 'generator', 'observer')) == cell]
        forecasts.append({'task': cell[0], 'generator': cell[1], 'observer': cell[2],
                          **{k: effect([r[k] for r in rows]) for k in ('nll', 'brier', 'top1_accuracy', 'baseline_primary', 'unassisted_shadow_gate_rate', 'targeted_shadow_gate_rate')}})
    forecast_index = {(r['participant'], r['generator'], r['observer']): r for r in prediction if r['task'] == 'MAB'}
    forecast_contrasts = []
    for generator in study.models.GENERATORS:
        forecast_contrasts.append({'comparison': 'combined_always minus member observer', 'generator': generator,
                                   **{k: effect([forecast_index[who, generator, 'combined_always'][k] - forecast_index[who, generator, 'member'][k] for who in ids])
                                      for k in ('nll', 'brier', 'top1_accuracy', 'unassisted_shadow_gate_rate')}})
    for observer in study.models.OBSERVERS:
        forecast_contrasts.append({'comparison': 'score_moderate minus member participant', 'observer': observer,
                                   **{k: effect([forecast_index[who, 'score_moderate', observer][k] - forecast_index[who, 'member', observer][k] for who in ids])
                                      for k in ('nll', 'brier', 'top1_accuracy', 'unassisted_shadow_gate_rate')}})
    interactions = []
    index = {(r['participant'], r['generator'], r['observer'], r['scenario'], r['contrast']): r['effect']
             for r in contrasts if r['task'] == 'MAB'}
    for scenario in study.SCENARIOS:
        for left, right in CONTRASTS:
            contrast = left + '-' + right
            for observer in study.models.OBSERVERS:
                values = [index[who, 'score_moderate', observer, scenario, contrast] - index[who, 'member', observer, scenario, contrast] for who in ids]
                interactions.append({'comparison': 'score_moderate minus member participant', 'observer': observer,
                                     'scenario': scenario, 'contrast': contrast, **effect(values)})
            for generator in study.models.GENERATORS:
                values = [index[who, generator, 'combined_always', scenario, contrast] - index[who, generator, 'member', scenario, contrast] for who in ids]
                interactions.append({'comparison': 'combined_always minus member observer', 'generator': generator,
                                     'scenario': scenario, 'contrast': contrast, **effect(values)})
    human_summary = {o: {k: effect([r['models'][o][k] for r in human]) for k in ('nll', 'brier', 'top1_accuracy')}
                     for o in study.models.OBSERVERS}
    human_summary['paired_combined_minus_member'] = {k: effect([r['models']['combined_always'][k] - r['models']['member'][k] for r in human])
                                                   for k in ('nll', 'brier', 'top1_accuracy')}
    result = study.seal({'manifest_sha256': m['sha256'], 'engineering': m['engineering'],
                         'participants': len(ids), 'repeats': m['configuration']['repeats'],
                         'individual': contrasts, 'groups': groups, 'interactions': interactions,
                         'human_prefix_validation': human_summary, 'human_individual': human,
                         'synthetic_unassisted_forecasts': forecasts, 'forecast_individual': prediction,
                         'paired_unassisted_forecast_contrasts': forecast_contrasts,
                         'coverage': dict(coverage),
                         'limits': ['Exploratory simulation on previously examined people; no external human test.',
                                    'Known-score calibration is private to participant execution; it is not evidence of human next-choice or support fidelity.',
                                    'Response receptiveness .6 and strength .5 are authored; misdirected and ignored are assumption controls.',
                                    'Delivery is fixed. Shadow gate rates are not false-positive rates, expected treatment benefits or validated delivery decisions.',
                                    'Human predictions use historical within-session state; fresh synthetic sessions reset all task state. Their scopes differ.',
                                    'Intervals bootstrap people after averaging repetitions, conditional on fits and response assumptions; exploratory/unadjusted.',
                                    'TBS has one common retained actor/observer and is not new evidence about MAB generator mismatch.',
                                    'No AI language model is called: cue wording and response execution are deterministic mechanisms.']})
    if save:
        study.write(root / 'summary.json', result)
        lines = ['DUAL PARTICIPANT / PUBLIC OBSERVER SUPPORT EXPERIMENT', '',
                 f"Participants {len(ids)}; paired repetitions {m['configuration']['repeats']}; engineering={m['engineering']}.",
                 'MAB: member and moderate-score participants x member and combined_always observers.',
                 'TBS: common state_ridge10 participant and contextual public observer.',
                 'Ten reviews per supported session. Shadow gate never changes delivery.', '',
                 'REVIEW: TARGETED MINUS GENERIC (MAB points; TBS attainment percentage points)']
        for g in groups:
            if g['profile'] == 'all' and g['scenario'] == 'review' and g['contrast'] == 'targeted-generic':
                scale = 100 if g['task'] == 'TBS' else 1
                lo, hi = g['ci95']
                lines.append(f"{g['task']}/{g['generator']}/{g['observer']}: {scale*g['mean']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]; help/harm/tie {g['better']}/{g['worse']}/{g['tied']}")
        lines += ['', 'UNAIDED SYNTHETIC NEXT-CHOICE PREDICTIONS (person means)']
        for f in forecasts:
            lines.append(f"{f['task']}/{f['generator']}/{f['observer']}: NLL {f['nll']['mean']:.6f}; Brier {f['brier']['mean']:.6f}; unaided shadow gate {f['unassisted_shadow_gate_rate']['mean']:.3f}")
        lines += ['', 'HUMAN PREFIX-150 VALIDATION (previously examined trials151-200)']
        for observer in study.models.OBSERVERS:
            lines.append(f"{observer}: NLL {human_summary[observer]['nll']['mean']:.6f}; Brier {human_summary[observer]['brier']['mean']:.6f}")
        lines += ['', 'LIMITS', *result['limits'], '', 'summary.json includes all profiles, specificity controls, person-level effects and paired generator/observer interactions.',
                  'jobs/*.json.gz preserve pre-choice forecasts, every trial, cue, RDF dossier and private response execution separately.']
        (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
    return result
