"""Assistant-only, prefix-fitted TBS switching corrections to ContextForecast.

No actor, fitted score, current outcome, future record, or inferred offer is an
input to predict. Historical offers are unavailable, so no offer coefficient is
estimated. The same interface accepts real visible events at deployment.
"""
import copy
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'deployment/participant-reconsideration'))
from participant_response import ContextForecast

VARIANTS = ('contextual', 'context_calibrated', 'duration', 'last_outcome', 'outcome_streak')
SETTINGS = {'warmup': 32, 'population_ridge': 10., 'individual_ridge': 10.,
            'cutoffs': [64,96,128], 'horizon':64, 'primary_cutoff':128,
            'duration_bins':[1,2,3,4,'5+'], 'outcome_streak_cap':4,
            'probability_clip':1e-9, 'bootstrap_samples':20000, 'bootstrap_seed':20261204}
COMMON = ('intercept','previous_risky','pressure','remaining','final','multiplier','final_gap')
DURATION = tuple('duration_'+str(k) for k in (2,3,4,'5+'))
LATEST = ('success',)+tuple(k+'_x_success' for k in DURATION)
OUTCOMES = tuple(kind+'_'+str(k) for kind in ('success_run','failure_run') for k in (2,3,'4+'))


def names(variant):
    if variant not in VARIANTS: raise ValueError('Unknown observer variant')
    if variant=='contextual': return ()
    result=list(COMMON)
    for fields,available in ((DURATION,('duration','last_outcome','outcome_streak')),
                             (LATEST,('last_outcome','outcome_streak')),
                             (OUTCOMES,('outcome_streak',))):
        if variant in available:
            result.extend(fields);result.extend('previous_risky_x_'+f for f in fields)
    return tuple(result)


def public_event(row):
    """Only known before-choice state, without the row's choice or outcome."""
    return {**{k:row[k] for k in ('index','block','target','remaining','multiplier')},
            'points':row['points_before'], 'options':[]}


class StreakState:
    def __init__(self):
        self.index=0; self.block=None;self.choice=None;self.length=0;self.success=None;self.outcome_length=0

    def view(self,event):
        if event['index']!=self.index+1:raise ValueError('Predict sequentially before feedback')
        if self.block!=event['block'] or self.choice is None:return None
        return {'previous':self.choice,'length':self.length,'success':self.success,
                'outcome_length':self.outcome_length}

    def observe(self,row):
        if row['index']!=self.index+1:raise ValueError('Observe sequentially')
        if row['timed_out'] or row.get('choice') not in ('safe','risky'):
            self.choice=None;self.length=0;self.success=None;self.outcome_length=0
        else:
            success=row['outcome']>0
            same=self.block==row['block'] and self.choice==row['choice']
            self.length=self.length+1 if same else 1
            self.outcome_length=self.outcome_length+1 if same and success==self.success else 1
            self.choice=row['choice'];self.success=success
        self.index=row['index'];self.block=row['block']


def features(variant,event,state):
    if state is None:return None
    previous=float(state['previous']=='risky');success=float(state['success'])
    gap=max(0.,event['target']-event['points'])
    values={'intercept':1.,'previous_risky':previous,
            'pressure':min(4.,gap/max(1,event['remaining'])/300.),
            'remaining':event['remaining']/8.,'final':float(event['remaining']==1),
            'multiplier':event['multiplier']/4.2,
            'final_gap':float(np.clip((event['target']/event['multiplier']-event['points'])/300.,-4,4)) if event['remaining']==1 else 0.,
            'success':success}
    length=min(5,state['length'])
    for field,k in zip(DURATION,(2,3,4,5)):
        values[field]=float(length==k);values[field+'_x_success']=values[field]*success
    for field in OUTCOMES:
        kind,bucket=field.rsplit('_',1)
        values[field]=float(state['success']==(kind=='success_run') and min(4,state['outcome_length'])==int(bucket.rstrip('+')))
    for f in list(values):values['previous_risky_x_'+f]=previous*values[f]
    return np.array([values[k] for k in names(variant)],dtype=float)


def switch_offset(probabilities,state):
    other='safe' if state['previous']=='risky' else 'risky'
    return float(logit(np.clip(probabilities[other],SETTINGS['probability_clip'],1-SETTINGS['probability_clip'])))


def objective(beta,x,y,offset,prior,ridge):
    z=offset+x@beta
    residual=beta-prior
    return (float(np.sum(np.logaddexp(0,z)-y*z)+.5*ridge*(residual@residual)),
            x.T@(expit(z)-y)+ridge*residual)


def fit(x,y,offset,prior,ridge):
    prior=np.asarray(prior,dtype=float)
    if len(y)==0:return prior.copy(),{'converged':True,'observations':0,'fallback':'population prior'}
    result=minimize(objective,prior.copy(),args=(x,y,offset,prior,ridge),jac=True,
                    method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
    if not result.success or not np.isfinite(result.fun):raise ValueError('Switching fit failed: '+str(result.message))
    return result.x,{'converged':True,'observations':len(y),'objective':float(result.fun),
                     'gradient_max':float(np.max(np.abs(result.jac))), 'iterations':int(result.nit)}


def training_design(history,cutoff):
    """Causal offsets: first32 historical warmup, then forecast/update to cutoff.

    Choice/outcome on row t is used only as its training response and, after
    prediction, feedback for t+1. No retrospective context counts or later data.
    """
    warmup=SETTINGS['warmup'];prefix=history[:cutoff]
    observer=ContextForecast(prefix[:warmup]);state=StreakState()
    for row in prefix[:warmup]:state.observe(row)
    x=[];y=[];offset=[];indices=[]
    for row in prefix[warmup:]:
        event=public_event(row);p=observer.predict(event);view=state.view(event)
        if view is not None and not row['timed_out'] and row.get('choice') in ('safe','risky'):
            x.append(features('outcome_streak',event,view));y.append(float(row['choice']!=view['previous']))
            offset.append(switch_offset(p,view));indices.append(row['index'])
        observer.observe(row);state.observe(row)
    return {'x':np.asarray(x).reshape(-1,len(names('outcome_streak'))),
            'y':np.asarray(y),'offset':np.asarray(offset),'indices':indices}


def select(data,variant):
    positions=[names('outcome_streak').index(n) for n in names(variant)]
    return data['x'][:,positions],data['y'],data['offset']


class Forecast:
    """Drop-in public predictor; coefficients freeze, state updates online.

    Caller can apply the existing advice carryover adjustment to predict's raw
    distribution, exactly as with ContextForecast. No recipient is accepted.
    """
    def __init__(self,historical,variant,coefficients=None,*,continuation=False):
        self.context=ContextForecast(historical);self.state=StreakState();self.variant=variant
        self.coefficients=np.asarray(coefficients if coefficients is not None else [],dtype=float)
        if self.coefficients.shape!=(len(names(variant)),):raise ValueError('Wrong coefficient count')
        if continuation:
            for row in historical:self.state.observe(row)

    def predict(self,event):
        base=self.context.predict(event);view=self.state.view(event)
        if self.variant=='contextual' or view is None:return copy.deepcopy(base)
        probability=float(expit(switch_offset(base,view)+features(self.variant,event,view)@self.coefficients))
        risky=1-probability if view['previous']=='risky' else probability
        return {'safe':1-risky,'risky':risky}

    def observe(self,row):
        self.context.observe(row);self.state.observe(row)
