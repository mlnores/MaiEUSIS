"""Opt-in, attributed profile priors and public-behaviour support selection.

Profiles are supplied baseline information, never actor parameters or a diagnosis.
They adjust delivery weakly; observed task-specific needs choose content. Nothing
here changes graph acceptance, an option-ranking proof, or the unassisted actor.
"""
import copy
import math
from .records import fields, require, number

VERSION = 'needs-support-0.1'
PROFILES = ('MAB-specialised', 'TBS-specialised', 'Dual-regime', 'Low-expression')
FOCI = {'MAB': ('evidence_comparison', 'change_review', 'sampling_balance'),
        'TBS': ('expected_gain', 'target_gap', 'final_multiplier')}


def configuration(value):
    result = copy.deepcopy(value)
    fields(result, ['version', 'mode', 'prior'], ['withhold_calibration', 'processing'])
    require(result['version'] == VERSION and result['mode'] in {'prior', 'needs'}, 'Invalid support assignment')
    prior = result['prior']
    fields(prior, ['profile', 'scores', 'source', 'status'])
    require(prior['profile'] in PROFILES and prior['status'] == 'supplied-baseline', 'Invalid profile prior')
    require(isinstance(prior['source'], str) and 0 < len(prior['source']) <= 240, 'A profile prior needs attribution')
    fields(prior['scores'], ['MAB', 'TBS'])
    require(all(v is None or number(v, -10, 10) for v in prior['scores'].values()), 'Invalid continuous profile scores')
    require(type(result.get('withhold_calibration', False)) is bool, 'Invalid calibration access')
    require(result.get('processing','content') in {'content','reference'}, 'Invalid content processing assumption')
    return result


def context(session, history):
    value = session.get('support_configuration')
    if value is None:
        return None
    require(session['condition'] in {'E', 'F'} and session['phase'] == 'assisted', 'Support is personalised and assisted only')
    config = configuration(value)
    prior = config['prior']; task = session['task']; score = prior['scores'][task]
    if score is None:
        strong = prior['profile'] == 'Dual-regime' or prior['profile'] == task + '-specialised'
        score = .5 if strong else -.5
    # Equivalent to at most eight observations, reduced by calibration and each
    # completed unaided choice. Full calibration should dominate a coarse label.
    calibration = session.get('calibration_profile') or {}
    ncal = calibration.get('samples', calibration.get('policy', {}).get('samples', 0))
    return {'version': VERSION, 'mode': config['mode'], 'processing': config.get('processing','content'), 'prior': prior,
            'strength': math.tanh(score), 'calibration_samples': ncal,
            'history': [{k: r[k] for k in ('trial_id', 'choice', 'outcome', 'timed_out', 'index')}
                        for r in history[-12:]],
            'limits': 'Supplied historical classification is a weak prior, not an inferred deficit or actor truth.'}


def select(task, evaluation, snapshot):
    """Pre-choice, task-specific needs, including contrary evidence to a prior."""
    ctx = snapshot['participant'].get('support_context')
    if not ctx:
        return None
    model = snapshot['participant'].get('online_task', {})
    n = model.get('choice_updates', 0)
    weight = 8 / (8 + ctx['calibration_samples'] + n)
    h = [r for r in ctx['history'] if not r['timed_out']]
    evidence = [r['trial_id'] for r in h]
    need = 0.; focus = None; reason = 'No specific adaptive need supported by the current public prefix.'
    if task == 'MAB':
        arms = snapshot['environment']['arms']
        if len(h) >= 6:
            switches = sum(a['choice'] != b['choice'] for a, b in zip(h, h[1:])) / (len(h) - 1)
            repeated = len({r['choice'] for r in h[-4:]}) == 1
            changed = max(a['change']['posterior'] for a in arms if a['samples'] >= 6) if any(a['samples'] >= 6 for a in arms) else 0
            if repeated and changed >= .6:
                focus = 'change_review'; need = min(1., changed)
                reason = 'Repeated recent choices coexist with a public change-model signal; review rather than assume a true change.'
            elif switches >= .75:
                focus = 'sampling_balance'; need = switches
                reason = 'Frequent recent switching warrants comparing accumulated evidence before another switch.'
            else:
                focus = 'evidence_comparison'; need = .35
                reason = 'Compare the publicly ranked alternatives while preserving uncertainty about hidden returns.'
    else:
        prediction = model.get('prediction', {})
        p = {a: v['mean'] for a, v in prediction.items()}
        if p:
            options = evaluation['options']
            if evaluation['remaining'] == 1:
                values = {o['id']: o['probability'] * float((evaluation['points'] + o['amount']) * evaluation['multiplier'] >= evaluation['target']) +
                          (1-o['probability']) * float(evaluation['points'] >= evaluation['target']) for o in options}
                focus = 'final_multiplier'
                reason = 'Check final target feasibility and the win-conditional multiplier, rather than expected points alone.'
            else:
                values = {o['id']: o['probability'] * o['amount'] for o in options}
                scale = max(values.values()); values = {a: v/scale for a, v in values.items()}
                # A repeated policy near the horizon prompts a goal review.
                if evaluation['remaining'] <= 3 and len(h) >= 3 and len({r['choice'] for r in h[-3:]}) == 1:
                    focus = 'target_gap'
                    reason = 'A repeated choice near the horizon warrants checking the remaining gap; it does not establish neglect.'
                else:
                    focus = 'expected_gain'
                    reason = 'Compare displayed gain and probability, distinguishing immediate expectation from eventual target success.'
            need = max(values.values()) - sum(p[a]*v for a,v in values.items())
    return {'version': VERSION, 'mode': ctx['mode'], 'processing': ctx['processing'], 'focus': focus if ctx['mode'] == 'needs' else None,
            'observed_focus': focus, 'need': need, 'evidence': evidence,
            'prior_weight': weight, 'strength': ctx['strength'], 'reason': reason,
            'delivery_adjustment': max(-.06, min(.06, -.06*ctx['strength']*weight + (.04*need if ctx['mode'] == 'needs' else 0))),
            'limits': ctx['limits']}


def decorate(candidate, support, task, style):
    """Content is an authored attention cue attached to existing accepted proofs."""
    candidate['needs_support'] = copy.deepcopy(support)
    if candidate.get('argument_evaluation') == 'unresolved-clarification':
        return  # Keep the explicitly warranted clarification verbatim.
    if not support or not support['focus']:
        return
    focus = support['focus']
    wording = {
        'evidence_comparison': ('Compare the recorded return estimates and their uncertainty.', 'What do the recorded returns and their uncertainty suggest about these two alternatives?'),
        'change_review': ('Review recent outcomes against earlier evidence; a change signal is not proof of a change.', 'Does the recent evidence justify revising your view, or could ordinary outcome noise explain it?'),
        'sampling_balance': ('Weigh accumulated evidence before switching again; frequent switching alone does not establish a mistake.', 'What evidence would justify switching again rather than retaining the better-supported alternative?'),
        'expected_gain': ('Compare probability times gain; this describes immediate expected points, not eventual target success.', 'How do probability and gain jointly affect immediate expected points, and what does that leave unresolved about the target?'),
        'target_gap': ('Check the target gap against the choices remaining; this is a planning cue, not an optimal future policy.', 'How does the remaining target gap change what you need from the choices left?'),
        'final_multiplier': ('Check both win and no-gain branches; the multiplier applies only after a final-trial win.', 'Which final outcomes reach the target when the multiplier applies only after a win?')}
    direct, question = wording[focus]
    # A direct recommendation retains its exact ranked option and criterion.
    candidate['messages'] = [candidate['messages'][0] + ' ' + direct] if style == 'direct' else [question]


def processing_target(evaluation, base, intervention):
    """Declared content-response sensitivity, shared by actor and observer.

    No profile, fit parameter, reward surprise, hidden probability or future
    outcome enters this target. It is an assumption about attention, not a
    fitted human response. Direct advice continues to target its one option.
    """
    support = intervention.get('needs_support') or {}
    if support.get('processing') == 'reference':
        return None
    focus = support.get('focus')
    if intervention['style'] != 'socratic' or not focus:
        return None
    if intervention['task'] == 'MAB':
        comparisons = intervention.get('comparisons', [])
        if len(comparisons) != 2:
            return None
        # Fixed 100-point temperature; uncertainty stays in the communication.
        logits = {c['option_id']: c['details']['estimated_value']/100 for c in comparisons}
        top = max(logits.values()); raw = {a: math.exp(v-top) for a,v in logits.items()}
    elif focus == 'expected_gain' and evaluation['remaining'] > 1:
        raw = {o['id']: o['probability']*o['amount'] for o in evaluation['options']}
    else:
        return None  # Existing goal/final response remains the reference.
    total = sum(raw.values())
    return {a: raw.get(a, 0)/total for a in base} if total else dict(base)
