"""Public repeated-review policy and explicit, bounded response hypothesis.

Fixed delivery times do not depend on arm, performance, actor coefficients or
forecast risk. A public review dossier is distinct from the old native delivery
gate. The private response executor receives a choice distribution only after
the public decision has been computed.
"""
import copy
import hashlib
import json
import math

from rdflib import Graph, Literal, Namespace, RDF

from . import anticipation as observer

VERSION = 'repeated-socratic-1.1'
ARMS = ('generic', 'targeted', 'untargeted', 'focus_ignored', 'history_shuffled')
SCENARIOS = ('review', 'misdirected', 'ignored')
NS = Namespace('https://example.org/socratic/repeated-review/')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def slots(total):
    """Ten fixed preparation points at 10%,20%,...,100% of a full task."""
    if total not in (192, 200):
        raise ValueError('Use a full MAB or TBS task')
    return tuple(round(total * k / 10) for k in range(1, 11))


def dossier(decision):
    g = Graph()
    root = NS['review/' + digest({k: v for k, v in decision.items() if k != 'reasoning_graph'})[:24]]
    g.add((root, RDF.type, NS.PublicReviewDecision))
    for key in ('task', 'index', 'focus', 'reason', 'historical_digest', 'current_digest'):
        g.add((root, NS[key], Literal(decision[key])))
    g.add((root, NS.criterion, Literal(decision['criterion']['criterion'])))
    g.add((root, NS.scope, Literal('Scheduled observational review; not a native deficit/delivery judgment.')))
    for action, value in decision['quality'].items():
        node = NS['review/' + str(root).rsplit('/', 1)[-1] + '/' + action]
        g.add((root, NS.hasAlternative, node))
        g.add((node, NS.action, Literal(action)))
        g.add((node, NS.publicCriterionValue, Literal(value)))
        g.add((node, NS.forecastProbability, Literal(decision['forecast']['probabilities'][action])))
    return sorted([str(s), str(p), o.n3()] for s, p, o in g)


def bounded_signals(task, current, event, quality):
    """Keep public magnitude; do not make all two-choice rankings +/-1."""
    def centered(values, scale):
        average = sum(values.values()) / len(values)
        return {a: max(-1., min(1., (v - average) / scale)) for a, v in values.items()}
    if task == 'MAB':
        previous = current[-1].get('choice') if current and not current[-1].get('timed_out') else None
        counts = {a: sum(r.get('choice') == a and not r.get('timed_out') for r in current) for a in quality}
        return {'evidence_review': centered(quality, 400.),
            'repetition_review': {a: 1. if a == previous else -1. for a in quality},
            'sampling_review': centered({a: 1 / math.sqrt(1 + counts[a]) for a in quality}, 1.)}
    offers = {o['id']: o for o in event['options']}
    need = max(0, event['target'] - event['points']) / event['remaining']
    return {'target_gap_review': centered(quality, .5),
        'expected_gain_review': centered({a: o['probability'] * o['amount'] for a, o in offers.items()}, 100.),
        'pressure_review': centered({a: o['probability'] * o['amount'] / (1 + abs(o['amount'] - need)) for a, o in offers.items()}, 100.)}


def decide(task, historical_sessions, current, event, key):
    """Only attributed public histories and the current visible task event."""
    historical = [observer.rows(s) for s in historical_sessions]
    current = observer.rows(current)
    event = observer.evaluation(task, event)
    forecast = observer.forecast(task, historical, current, event)
    quality, criterion = observer.quality(task, current, event)
    alternatives = list(quality)
    component = bounded_signals(task, current, event, quality)
    focus = 'balanced_review'
    reason = 'Balanced review; individual-focus requirements are not met.'
    evidence = {}
    if task == 'MAB':
        long = observer.tendency([r for s in historical for r in s])
        recent = observer.tendency(current[-24:])
        # The supplied data have one historical session. Do not manufacture
        # adjacent transitions across sessions if multi-session inputs arrive.
        if len(historical) != 1:
            raise ValueError('This frozen study expects one attributed historical session')
        previous = current[-1].get('choice') if current and not current[-1].get('timed_out') else None
        best = sorted(quality, key=lambda a: (-quality[a], a))[0]
        qualified = observer.qualifies(long) and observer.qualifies(recent)
        if qualified and previous == best and max(quality.values()) > min(quality.values()):
            focus = 'repetition_review'
            reason = 'Historical and recent switching after gains; the previous option has the strongest current public reward estimate.'
        elif qualified and max(quality.values()) > min(quality.values()):
            focus = 'evidence_review'
            reason = 'Historical and recent switching after gains; review accumulated public reward evidence. Frequent switching alone is not a deficit.'
        evidence = {'historical_tendency': long, 'recent_tendency': recent, 'qualified': qualified}
    elif task == 'TBS':
        probabilities = forecast['probabilities']
        valid = sum(probabilities[a] for a in alternatives)
        best = max(quality.values())
        regret = sum(probabilities[a] / valid * (best - quality[a]) for a in alternatives)
        if regret >= .015 and forecast['historical_observations'] >= 20 and len(current) >= 8:
            focus = 'target_gap_review'
            reason = 'This person-specific public forecast assigns probability to choices below the declared target-attainment benchmark.'
        evidence = {'forecast_regret': regret, 'threshold': .015}
    else:
        raise ValueError('Unknown task')
    foci = tuple(component)
    random_focus = foci[int(digest([key, 'untargeted'])[:12], 16) % len(foci)]
    result = {'task': task, 'index': event['index'], 'focus': focus, 'reason': reason,
        'untargeted_focus': random_focus, 'forecast': forecast, 'quality': quality, 'criterion': criterion,
        'pair': alternatives, 'signals': component, 'evidence': evidence,
        'signal_scales': 'Centered public quantities: reward/400, novelty/1, attainment/.5, expected gain/100, pressure proxy/100; clipped to [-1,1].',
        'historical_digest': digest(historical), 'current_digest': digest(current),
        'boundary': 'Public observations and current visible options only; no actor parameters, hidden state, outcomes to come or profile labels.'}
    result['reasoning_graph'] = dossier(result)
    return result


def signal(decision, arm):
    if arm not in ARMS:
        raise ValueError('Unknown Socratic arm')
    components = decision['signals']
    if arm in ('generic', 'focus_ignored'):
        return {a: sum(values[a] for values in components.values()) / len(components) for a in decision['pair']}
    focus = decision['untargeted_focus'] if arm == 'untargeted' else decision['focus']
    if focus == 'balanced_review':
        return signal(decision, 'generic')
    return dict(components[focus])


def wording(decision, arm):
    aliases = {'generic': 'socratic_generic', 'targeted': 'socratic_targeted', 'untargeted': 'socratic_untargeted',
               'focus_ignored': 'socratic_focus_ignored', 'history_shuffled': 'socratic_targeted'}
    return observer.wording(decision, aliases[arm])


def response(base, decision, arm, scenario, receptiveness=.6, strength=.5):
    """Equal full-action-space review budget; no personalization bonus.

Does not change omission, response-state, reward or learning parameters. This
function is execution of an authored response assumption, not an observer.
"""
    if scenario not in SCENARIOS or arm not in ARMS:
        raise ValueError('Unknown response condition')
    if not 0 <= receptiveness <= 1 or not 0 <= strength <= 1:
        raise ValueError('Invalid response settings')
    if set(base) != set(decision['pair']) or abs(sum(base.values()) - 1) > 1e-10 or any(p < 0 for p in base.values()):
        raise ValueError('Invalid private response distribution')
    if scenario == 'ignored' or receptiveness == 0 or strength == 0:
        return copy.deepcopy(base)
    direction = 1 if scenario == 'review' else -1
    values = signal(decision, arm)
    weights = {a: p * math.exp(direction * strength * values[a]) for a, p in base.items()}
    total = sum(weights.values())
    return {a: (1 - receptiveness) * base[a] + receptiveness * weights[a] / total for a in base}
