"""Participant-first contrasts for recipient processing and carryover packages."""
from collections import Counter, defaultdict
from statistics import mean
import reconsideration_study as study
import dual_participant_summary as previous_statistics

CONTRASTS = (('targeted', 'generic'), ('generic', 'A'), ('targeted', 'A'),
             ('targeted', 'untargeted'), ('targeted', 'focus_ignored'), ('targeted', 'history_shuffled'))
effect = previous_statistics.effect


def summarize(root, save=True):
    m = study.load(root); cfg = m['configuration']; ids = cfg['ids']
    people = {a['id']: a for a in study.read(root / 'inputs/participants.json')}
    effects, exposure, baselines = defaultdict(list), defaultdict(list), defaultdict(list)
    coverage = Counter()
    for who, repeat in study.tasks(m):
        saved = study.old.read_job(root / 'jobs' / f'{who}-r{repeat}.json.gz')
        study.require(saved['manifest_sha256'] == m['sha256'], 'Wrong summary scope')
        result = saved['result']; coverage.update(result['coverage'])
        by_key = {(r['task'], r['response_mode'], r['arm'], r['scenario']): r for r in result['sessions']}
        for task, _, _ in study.TASKS:
            a = by_key[task, 'A', 'A', 'unassisted']; baselines[who, task].append(a['metrics']['primary'])
            for mode in study.response.MODES:
                for scenario in study.old.SCENARIOS:
                    for left, right in CONTRASTS:
                        l = by_key[task, mode, left, scenario]
                        r = a if right == 'A' else by_key[task, mode, right, scenario]
                        effects[who, task, mode, scenario, left + '-' + right].append(l['metrics']['primary'] - r['metrics']['primary'])
                    for arm in study.old.ARMS:
                        row = by_key[task, mode, arm, scenario]
                        exposure[who, task, mode, scenario, arm].append({**row['exposure'], 'prediction_nll': row['prediction']['nll']})
    individual = []
    for (who, task, mode, scenario, contrast), values in effects.items():
        individual.append({'participant': who, 'profile': people[who]['original_profile'], 'task': task,
                           'response_mode': mode, 'scenario': scenario, 'contrast': contrast,
                           'effect': mean(values), 'per_repeat': values})
    groups = []
    for task, mode, scenario, contrast in sorted({tuple(r[k] for k in ('task', 'response_mode', 'scenario', 'contrast')) for r in individual}):
        for profile in ('all', *study.old.helper.PROFILES):
            rows = [r for r in individual if (r['task'], r['response_mode'], r['scenario'], r['contrast']) == (task, mode, scenario, contrast)
                    and (profile == 'all' or r['profile'] == profile)]
            if rows: groups.append({'task': task, 'response_mode': mode, 'scenario': scenario, 'contrast': contrast,
                                    'profile': profile, **effect([r['effect'] for r in rows])})
    indexed = {(r['participant'], r['task'], r['response_mode'], r['scenario'], r['contrast']): r['effect'] for r in individual}
    interactions = []
    pairs = [('own_immediate', 'legacy'), ('own_half5', 'legacy'), ('own_half20', 'legacy'),
             ('own_half5', 'own_immediate'), ('own_half20', 'own_immediate')]
    for task, _, _ in study.TASKS:
        for scenario in study.old.SCENARIOS:
            for left, right in pairs:
                for a, b in CONTRASTS:
                    contrast = a + '-' + b
                    values = [indexed[who, task, left, scenario, contrast] - indexed[who, task, right, scenario, contrast] for who in ids]
                    interactions.append({'task': task, 'scenario': scenario, 'comparison': left + ' minus ' + right,
                                         'contrast': contrast, **effect(values)})
    exposure_people = []
    for (who, task, mode, scenario, arm), rows in exposure.items():
        exposure_people.append({'participant': who, 'task': task, 'response_mode': mode, 'scenario': scenario, 'arm': arm,
                                **{k: mean(r[k] for r in rows) for k in rows[0]}})
    process_groups = []
    for task, mode, scenario, arm in sorted({tuple(r[k] for k in ('task', 'response_mode', 'scenario', 'arm')) for r in exposure_people}):
        rows = [r for r in exposure_people if (r['task'], r['response_mode'], r['scenario'], r['arm']) == (task, mode, scenario, arm)]
        process_groups.append({'task': task, 'response_mode': mode, 'scenario': scenario, 'arm': arm,
                               **{k: effect([r[k] for r in rows]) for k in ('sum_strength', 'sum_tv', 'active_steps', 'between_question_active_steps', 'prediction_nll')}})
    baseline_people = [{'participant': who, 'task': task, 'mean': mean(values)} for (who, task), values in baselines.items()]
    dual = [r['mean'] for r in baseline_people if r['task'] == 'MAB' and people[r['participant']]['original_profile'] == 'Dual-regime']
    low = [r['mean'] for r in baseline_people if r['task'] == 'MAB' and people[r['participant']]['original_profile'] == 'Low-expression']
    result = study.seal({'manifest_sha256': m['sha256'], 'engineering': m['engineering'], 'participants': len(ids),
                         'repeats': cfg['repeats'], 'groups': groups, 'individual': individual,
                         'response_interactions': interactions, 'process_groups': process_groups,
                         'process_individual': exposure_people, 'coverage': dict(coverage),
                         'unassisted_individual': baseline_people, 'unassisted_MAB_Dual_minus_Low': mean(dual) - mean(low),
                         'limits': ['Moderate participant/combined observer frozen; no score or actor refitting. Unassisted and all legacy outputs must exactly match prior study.',
                                    'Own reconsideration and persistence are authored assumptions, not estimated human comprehension, trust or support efficacy.',
                                    'Carryover changes duration and cumulative response exposure; cross-mode contrasts are package tests. Within-mode generic/targeted planned budgets match.',
                                    'Assistant and its pooled MAB public-quality criterion are fixed to isolate recipient response. Shadow gate never changes ten common review points.',
                                    'Same people and random streams reused for paired mechanism sensitivity, not new independent validation. No external language model is called.',
                                    'Intervals bootstrap people after averaging repeats, omit fitting/response uncertainty and are exploratory/unadjusted.']})
    if save:
        study.write(root / 'summary.json', result)
        lines = ['PARTICIPANT-OWNED RECONSIDERATION', '', f"People {len(ids)}, repeats {cfg['repeats']}, engineering={m['engineering']}.",
                 'MAB: score_moderate participant, prefix150 combined_always observer.',
                 'TBS: retained state_ridge10 participant and unchanged contextual observer.',
                 'Both task A and every legacy path exactly reproduce the prior verified run.', '',
                 'REVIEW: TARGETED MINUS GENERIC; MAB points / TBS percentage points']
        for g in groups:
            if g['profile'] == 'all' and g['scenario'] == 'review' and g['contrast'] == 'targeted-generic':
                scale = 100 if g['task'] == 'TBS' else 1; lo, hi = g['ci95']
                lines.append(f"{g['task']}/{g['response_mode']}: {scale*g['mean']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]; help/harm/tie {g['better']}/{g['worse']}/{g['tied']}")
        lines += ['', 'REVIEW: TARGETED MINUS A']
        for g in groups:
            if g['profile'] == 'all' and g['scenario'] == 'review' and g['contrast'] == 'targeted-A':
                scale = 100 if g['task'] == 'TBS' else 1; lo, hi = g['ci95']
                lines.append(f"{g['task']}/{g['response_mode']}: {scale*g['mean']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]")
        lines += ['', 'EXPOSURE: GENERIC REVIEW (summed strength; probability-change TV; between-question active steps)']
        for p in process_groups:
            if p['scenario'] == 'review' and p['arm'] == 'generic':
                lines.append(f"{p['task']}/{p['response_mode']}: {p['sum_strength']['mean']:.3f}; {p['sum_tv']['mean']:.3f}; {p['between_question_active_steps']['mean']:.1f}")
        lines += ['', f"Unassisted MAB Dual-Low mean gap: {result['unassisted_MAB_Dual_minus_Low']:.3f} points (unchanged source streams).", '',
                  'CONTROLS: source A and legacy equality, ignored/A, focus-ignored/generic, common timing/dose,',
                  'matched within-mode planned processing budget and unchanged omissions are required in every job.', '',
                  'LIMITS', *result['limits'], '', 'summary.json contains paired response interactions, specificity controls, profiles and person-level results.']
        (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')
    return result
