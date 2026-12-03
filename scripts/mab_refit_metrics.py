"""Past-only task-law values and matched late-session refit statistics."""
import math
from statistics import mean

import numpy as np
from scipy.special import expit

import mab_discrepancy_diagnostics as environment
import mab_joint_refit as fitting

VERSION='mab-refit-metrics-1.0'


def task_values(model, history):
    rows=model.canonical(history)
    belief=environment.EnvironmentBelief()
    values,chosen=[],[]
    for row in rows:
        current=environment.arm_values(belief.predict(row['index']))
        values.append(current.tolist())
        chosen.append(-200. if row['timed_out'] else float(current[model.ARMS.index(row['choice'])]))
        belief.observe(row)
    return {'arm_values':values,'chosen_expected_values':chosen}


def evaluate(model, history, parameters, population, values, cutoff=150, reference=True):
    data=fitting.design(model,history,len(history))
    theta=np.array([parameters[k] for k in model.names('H')])
    predicted=fitting.evaluate(model,theta,data)
    probabilities=predicted['probabilities']
    omission=float(expit(parameters['omission_logit']))
    actor_values=(1-omission)*np.sum(probabilities*np.asarray(values['arm_values']),axis=1)-200*omission
    residual=np.asarray(values['chosen_expected_values'])-actor_values
    indices=np.flatnonzero(data['eligible'] & (np.arange(len(history))>=cutoff))
    actions=data['actions'][indices]
    loss=-np.log(probabilities[indices,actions])
    brier=np.sum((probabilities[indices]-np.eye(6)[actions])**2,axis=1)
    result={'value_bias':float(residual[cutoff:].sum()), 'choice_loss':float(loss.mean()),
        'value_abs_error':float(abs(residual[cutoff:].sum())), 'brier':float(brier.mean()),
        'heldout_choices':len(indices), 'omission_probability':omission,
        'heldout_probabilities':probabilities[cutoff:].tolist(),
        'heldout_value_residuals':residual[cutoff:].tolist(),
        'value_by_25_trials':[float(residual[i:i+25].sum()) for i in (150,175)]}
    if reference:
        check=model.likelihood(history,'H',parameters,population,cutoff=cutoff)
        assert abs(result['choice_loss']-check['components']['choice_nll']/check['counts']['choices'])<1e-9
    return result


def groups(people, mode):
    profiles=('all','MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
    result=[]
    for profile in profiles:
        rows=[p for p in people if (profile=='all' or p['profile']==profile) and mode in p['metrics']]
        if not rows:continue
        result.append({'profile':profile,'mode':mode,'participants':len(rows),
            **{metric:mean(p['metrics'][mode][metric] for p in rows) for metric in ('value_bias','choice_loss','value_abs_error','brier')}})
    return result
