"""Unassisted TBS candidates: latent offers and horizon-aware goal comparison.

All candidate pairs are summed in the joint likelihood. The observed gain
constrains training pairs, never the prediction of the current choice.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from ..tasks import tbs_latent as latent,tbs_empirical as legacy
from ..tasks.tbs import RULES
from ..empirical.data import evaluation

VERSION='tbs-structured-reconstruction-1.0'
VARIANTS=('legacy','latent_pair','goal_pair','goal_history_pair')
PAIRS=tuple(tuple(tuple(o) for o in pair) for pair in RULES['options'])
require=latent.require


@lru_cache(maxsize=100000)
def future(points,target,multiplier,remaining):
    return sum(max(action_value(points,target,multiplier,remaining,amount,p) for amount,p in pair) for pair in PAIRS)/len(PAIRS)


def action_value(points,target,multiplier,remaining,amount,p):
    if remaining==1:return p*float((points+amount)*multiplier>=target)+(1-p)*float(points>=target)
    return p*future(points+amount,target,multiplier,remaining-1)+(1-p)*future(points,target,multiplier,remaining-1)


def feature_names(variant):
    require(variant in VARIANTS,'Unknown structured TBS candidate')
    if variant=='legacy':return legacy.FEATURES
    if variant=='latent_pair':return latent.FEATURES
    return (*legacy.FEATURES,'offer_ev_difference','offer_probability_difference','offer_goal_attainment_difference',
            *(('previous_risky_x_gain','lag2_risky','session_progress') if variant=='goal_history_pair' else ()))


def features(variant,ev,past,pair):
    if variant=='legacy':return legacy.features(ev,past)
    if variant=='latent_pair':return latent.features(ev,past,pair)
    values=legacy.features(ev,past)
    q=[action_value(ev['points'],ev['target'],ev['multiplier'],ev['remaining'],amount,p) for amount,p in pair]
    values.extend([(pair[1][0]*pair[1][1]-pair[0][0]*pair[0][1])/100,pair[1][1]-pair[0][1],q[1]-q[0]])
    if variant=='goal_history_pair':
        previous=past[-1] if past and past[-1].get('block')==ev['block'] else {}
        lag2=past[-2] if len(past)>=2 and all(r.get('block')==ev['block'] and not r['timed_out'] for r in past[-2:]) else {}
        values.extend([float(previous.get('choice')=='risky' and previous.get('outcome',0)>0 and not previous.get('timed_out')),
                       float(lag2.get('choice')=='risky'),(ev['index']-1)/191])
    return values


def probability(values,parameters):
    z=[(v-m)/s for v,m,s in zip(values,parameters['means'],parameters['scales'])]
    return legacy.sigmoid(parameters['intercept']+sum(c*v for c,v in zip(parameters['coefficients'],z)))


def design(history,variant):
    x=[];y=[];g=[];past=[]
    for r in history:
        if not r['timed_out'] and r.get('choice') in ('safe','risky'):
            ev=evaluation('TBS',r);x.append([features(variant,ev,past,pair) for pair in PAIRS]);y.append(int(r['choice']=='risky'))
            g.append([[latent.gain_probability(pair,side,r['outcome']) for side in (0,1)] for pair in PAIRS])
        past.append(r)
    return np.asarray(x),np.asarray(y),np.asarray(g)


def fit(history,variant):
    if variant=='legacy':
        from ..empirical.fitting import fit_tbs
        return fit_tbs(history,dict(ridge_intercept=.001,ridge_slopes=1.,default_offer_sensitivity=0.))
    x,y,g=design(history,variant);require(len(y)>=20,'Insufficient observed TBS choices')
    means=x.mean(axis=(0,1));scales=x.reshape(-1,x.shape[-1]).std(axis=0,ddof=1);scales[scales<1e-12]=1
    z=np.concatenate([np.ones((*x.shape[:2],1)),(x-means)/scales],axis=2);penalty=np.array([.001]+[1.]*len(feature_names(variant)))
    results=[]
    for intercept in (0.,-1.,1.):
        start=np.zeros(z.shape[-1]);start[0]=intercept
        r=minimize(latent.objective,start,args=(z,y,g,penalty),jac=True,method='L-BFGS-B',options=dict(maxiter=1500,ftol=1e-12,gtol=1e-7))
        if r.success and math.isfinite(r.fun):results.append(r)
    require(bool(results),'TBS structured fit did not converge');best=min(results,key=lambda r:r.fun)
    parameters=dict(model=VERSION,variant=variant,features=list(feature_names(variant)),intercept=float(best.x[0]),
                    coefficients=list(map(float,best.x[1:])),means=list(map(float,means)),scales=list(map(float,scales)))
    return parameters,dict(converged=True,penalized_joint_nll=float(best.fun),observations=len(y),parameters=1+len(feature_names(variant)),
                            scope='Uniform latent pair marginalisation; full-history fits are reconstruction only.')


def predictive(history,variant,parameters,cutoff=128):
    past=[];rows=[]
    for r in history:
        if r['index']>cutoff and not r['timed_out'] and r.get('choice') in ('safe','risky'):
            ev=evaluation('TBS',r)
            probabilities=[probability(features(variant,ev,past,pair),parameters) for pair in PAIRS]
            p=sum(probabilities)/8
            rows.append(dict(index=r['index'],risky_probability=p,choice_log_loss=-math.log(max(1e-12,p if r['choice']=='risky' else 1-p)),
                             brier=(p-float(r['choice']=='risky'))**2))
        past.append(r)
    return rows


def simulate(parameters,variant,seed,omission,targets=None):
    from ..tasks.tbs_execution import Environment
    from ..simulation import uniform,select
    env=Environment('full',seed,uniform);history=[];evaluations=[]
    while not env.done:
        ev=env.evaluation('structured_tbs',env.index+1)
        if targets is not None:ev.update(target=targets[ev['block']-1][0],multiplier=targets[ev['block']-1][1])
        pair=[(o['amount'],o['probability']) for o in ev['options']]
        p=probability(features(variant,ev,history,pair),parameters)
        c=select({'safe':1-p,'risky':p},uniform(seed,'choice',ev['index']))
        if uniform(seed,'omission',ev['index'])<omission:c='NO_RESPONSE'
        fb=env.outcome(ev,c)
        history.append({**fb,'choice_eligible':not fb['timed_out'],'model_eligible':not fb['timed_out'],
                        'block':ev['block'],'remaining':ev['remaining'],'target':ev['target'],'multiplier':ev['multiplier'],'points_before':ev['points']})
        evaluations.append(ev)
    return history,env.metrics()
