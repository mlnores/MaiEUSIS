"""Unassisted task-structured MAB candidates, separate from frozen H/OH actors.

C separates staying within a colour from returning to the option two trials
ago. B adds five regularised option preferences (RED3 reference). Neither
profile labels, desired scores nor actual simulator reversals enter fitting.
"""
import math
import numpy as np
from scipy.special import expit
from . import mab_dynamic as old

VERSION='mab-structured-reconstruction-1.0'
VARIANTS=('M0','H','HC','HCB','OH','OHC','OHCB')
ARMS=old.ARMS
GLOBAL_NAMES=old.GLOBAL_NAMES
GLOBAL_DEFAULT=old.GLOBAL_DEFAULT
GLOBAL_SCALES=old.GLOBAL_SCALES
COMMON=old.COMMON
CONTEXT=('same_colour','lag2_return')
BIASES=tuple('bias_'+a for a in ARMS[:-1])
EXTRA=CONTEXT+BIASES
BOUNDS={**old.BOUNDS,**{k:(-4.,4.) for k in EXTRA}}
PRIOR_SCALES={**old.PRIOR_SCALES,**{k:1. for k in CONTEXT},**{k:.7 for k in BIASES}}
SETTINGS={**old.SETTINGS,'extra_features':'C: previous colour and adjacent two-step return; B: regularised option intercepts with RED3 reference',
          'no_profile_or_score_targets':True}
canonical=old.canonical
require=old.require


def base_variant(variant):
    if variant in old.VARIANTS:return variant
    require(variant in VARIANTS,'Unknown structured model')
    return 'OH' if variant.startswith('O') else 'H'


def extra_names(variant):
    return () if variant in old.VARIANTS else CONTEXT+(BIASES if variant.endswith('B') else ())


def names(variant):return old.names(base_variant(variant))+extra_names(variant)
def mechanisms(variant):return old.mechanisms(base_variant(variant))|({'C'} if extra_names(variant) else set())|({'B'} if variant.endswith('B') else set())


def default_prior(histories):return {**old.default_prior(histories),**{k:0. for k in EXTRA}}


class Filter(old.Filter):
    def __init__(self,variant,parameters,global_parameters=None,gradient=False):
        require(set(parameters)==set(names(variant)),'Structured actor parameter schema differs')
        base=base_variant(variant)
        super().__init__(base,{k:parameters[k] for k in old.names(base)},global_parameters,False)
        self.variant=variant;self.parameter_names=names(variant);self.extra=extra_names(variant)
        for k in self.extra:
            value=float(parameters[k]);require(math.isfinite(value) and BOUNDS[k][0]<=value<=BOUNDS[k][1],'Invalid structured coefficient')
            self.p[k]=value
        self.derivative_names=(*self.parameter_names,*GLOBAL_NAMES) if gradient else ()
        self.d=len(self.derivative_names);self.eye={k:np.eye(self.d)[i] for i,k in enumerate(self.derivative_names)};self.zero=np.zeros(self.d)
        self.dq=np.zeros((6,self.d));self.dm=np.zeros((6,self.d));self.ds=np.zeros((6,self.d));self.dposterior=np.zeros((2,self.d))
        self.lag2=None;self.augmented=False

    def predict(self,index):
        if self.cache is not None and self.augmented:return self.cache
        pred=super().predict(index)
        if not self.extra or (not self.d and all(self.p[k]==0 for k in self.extra)):
            self.augmented=True;return pred
        features={
            'same_colour':np.array([float(self.previous is not None and a[:3]==ARMS[self.previous][:3]) for a in ARMS]),
            'lag2_return':np.eye(6)[self.lag2] if self.lag2 is not None else np.zeros(6),
            **{'bias_'+a:np.eye(6)[j] for j,a in enumerate(ARMS[:-1])}}
        offset=np.zeros(6);derivative=np.zeros((6,self.d))
        for key in self.extra:
            value,grad=self.value(key);offset+=value*features[key];derivative+=features[key][:,None]*grad
        original=pred['choices'][0];weights=np.log(original)+offset;weights-=weights.max();b=np.exp(weights);b/=b.sum()
        dz=pred['dchoices'][0]/original[:,None]+derivative
        db=b[:,None]*(dz-(b[:,None]*dz).sum(axis=0))
        entropy=-float(b@np.log(b))/math.log(6);dh=-(db*(np.log(b)+1)[:,None]).sum(axis=0)/math.log(6)
        old_dh=-(pred['dchoices'][0]*(np.log(original)+1)[:,None]).sum(axis=0)/math.log(6)
        if 'O' in self.active:
            value,grad=self.value('lapse_logit');lapse=float(expit(value));dlapse=lapse*(1-lapse)*grad
            choices=np.array([b,(1-lapse)*b+lapse/6]);dc=np.array([db,(1-lapse)*db+(1/6-b)[:,None]*dlapse])
        else:choices=np.array([b,b]);dc=np.array([db,db])
        conflict,dconflict=self.value('rt_conflict');difference=entropy-pred['entropy']
        locations=pred['rt_locations']+conflict*difference
        dlocations=pred['drt_locations']+difference*dconflict+conflict*(dh-old_dh)
        response=pred['prior']*(1-pred['omissions'])
        self.cache={**pred,'choices':choices,'dchoices':dc,'rt_locations':locations,'drt_locations':dlocations,
                    'conditional_choices':(response[:,None]*choices).sum(axis=0)/response.sum(),'entropy':entropy}
        self.augmented=True;return self.cache

    def observe(self,row):
        previous=self.previous;result=super().observe(row)
        self.lag2=previous if self.previous is not None else None
        self.augmented=False;return result


def likelihood(history,variant,parameters,population=None,gradient=False,cutoff=0,trace=False):
    if not extra_names(variant):return old.likelihood(history,variant,parameters,population,gradient,cutoff,trace)
    state=Filter(variant,parameters,population,gradient);total=0.;derivative=np.zeros(state.d)
    components=dict(choice_nll=0.,omission_nll=0.,rt_nll=0.);counts=dict(trials=0,choices=0,omissions=0,response_times=0);predictions=[]
    for row in canonical(history):
        pred=state.predict(row['index'])
        if trace:predictions.append(dict(index=row['index'],attention_prior=pred['prior'].tolist(),choices=dict(zip(ARMS,map(float,pred['conditional_choices']))),omission_probability=pred['omission_probability']))
        value,grad,parts=state.observe(row)
        if row['index']>cutoff:
            total+=value;derivative+=grad
            for k in parts:components[k]+=parts[k]
            counts['trials']+=1;counts['omissions']+=row['timed_out'];counts['choices']+=not row['timed_out'] and row['choice_eligible']
            counts['response_times']+=not row['timed_out'] and row['response_ms'] is not None
    require(math.isfinite(total) and np.isfinite(derivative).all(),'Nonfinite structured likelihood')
    return dict(joint_nll=total,gradient=derivative,components=components,counts=counts,predictions=predictions)


def fit(history,variant,prior,population=None,starts=3,maxiter=500,seed=0,initial=None):
    if not extra_names(variant):return old.fit(history,variant,prior,population,starts,maxiter,seed,initial)
    from scipy.optimize import minimize
    keys=names(variant);means=np.array([prior[k] for k in keys]);scales=np.array([PRIOR_SCALES[k] for k in keys]);rng=np.random.default_rng(seed)
    bounds=[BOUNDS[k] for k in keys];require(starts>=1,'Positive starts required')
    seeds=[means if initial is None else np.array([initial[k] for k in keys])]
    seeds.extend(np.clip(means+rng.normal(0,.35,len(keys)),*[np.array(x) for x in zip(*bounds)]) for _ in range(starts-1))
    def objective(x):
        result=likelihood(history,variant,dict(zip(keys,x)),population,True);error=(x-means)/scales
        return result['joint_nll']+.5*float(error@error),result['gradient'][:len(keys)]+error/scales
    results=[minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=maxiter,ftol=1e-10,gtol=1e-5,maxls=30)) for start in seeds]
    converged=[r for r in results if r.success and math.isfinite(r.fun)];best=min(converged or results,key=lambda r:r.fun)
    parameters=dict(zip(keys,map(float,best.x)));scored=likelihood(history,variant,parameters,population)
    return dict(parameters=parameters,converged=bool(converged),objective=float(best.fun),joint_nll=scored['joint_nll'],components=scored['components'],counts=scored['counts'],
                iterations=int(best.nit),gradient_max=float(np.max(np.abs(best.jac))),starts=starts,converged_starts=len(converged),optimizer_messages=[str(r.message) for r in results],
                boundary_parameters=[k for k,x,(lo,hi) in zip(keys,best.x,bounds) if min(x-lo,hi-x)<1e-4*(hi-lo)])


def fit_population_attention(histories,variant,parameters,initial=None,maxiter=100):
    if not extra_names(variant):return old.fit_population_attention(histories,variant,parameters,initial,maxiter)
    if 'O' not in mechanisms(variant):return dict(GLOBAL_DEFAULT),dict(enabled=False,converged=True)
    from scipy.optimize import minimize
    means=np.array([GLOBAL_DEFAULT[k] for k in GLOBAL_NAMES]);scales=np.array([GLOBAL_SCALES[k] for k in GLOBAL_NAMES]);start=np.array([(initial or GLOBAL_DEFAULT)[k] for k in GLOBAL_NAMES])
    def objective(x):
        population=dict(zip(GLOBAL_NAMES,x));error=(x-means)/scales;loss=.5*float(error@error);grad=error/scales
        for h,p in zip(histories,parameters):
            r=likelihood(h,variant,p,population,True);loss+=r['joint_nll'];grad+=r['gradient'][-len(GLOBAL_NAMES):]
        return loss,grad
    result=minimize(objective,start,jac=True,bounds=[BOUNDS[k] for k in GLOBAL_NAMES],method='L-BFGS-B',options=dict(maxiter=maxiter,ftol=1e-9,gtol=1e-5,maxls=30))
    return dict(zip(GLOBAL_NAMES,map(float,result.x))),dict(enabled=True,converged=bool(result.success),objective=float(result.fun),iterations=int(result.nit),message=str(result.message))


def pooled_prior(parameters,base,variant):return {**base,**{k:float((sum(p[k] for p in parameters)+base[k])/(len(parameters)+1)) for k in names(variant)}}


def simulate(variant,parameters,population,seed,rt_mask=None,trials=200):
    if not extra_names(variant):return old.simulate(variant,parameters,population,seed,rt_mask,trials)
    from statistics import NormalDist
    from ..simulation import Environment,uniform,select
    require(trials==200,'Full 200-trial MAB required')
    state=Filter(variant,parameters,population);env=Environment('MAB','full',seed);history=[];latent=[];z=0
    for i in range(1,201):
        ev=env.evaluation('structured_reconstruction',i);pred=state.predict(i)
        if 'O' in state.active:
            if i==1:z=int(uniform(seed,'dynamic-attention-initial',i)<pred['prior'][1])
            else:
                onset,recovery,_,_=state.transition(i);z=int(uniform(seed,'dynamic-attention-transition',i)<(onset if z==0 else 1-recovery))
        missed=bool(uniform(seed,'dynamic-omission',i)<pred['omissions'][z])
        choice='NO_RESPONSE' if missed else select(dict(zip(ARMS,pred['choices'][z])),uniform(seed,'dynamic-choice',i));rt=None
        if not missed:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',i)));rt=1000*math.exp(pred['rt_locations'][z]+pred['rt_scale']*NormalDist().inv_cdf(u))
        feedback=env.outcome(ev,choice)
        row=dict(index=i,trial_id=ev['trial_id'],choice=choice,timed_out=missed,choice_eligible=not missed,model_eligible=not missed,outcome=feedback['outcome'],score_after=feedback['score_after'],response_ms=rt if rt_mask is None or rt_mask[i-1] else None)
        state.observe(row);history.append(row);latent.append(z)
    return history,dict(attention_states=latent,scope='Research-only evaluator latent states; never assistant inputs')


def sequence_metrics(history):
    pairs=[(a,b) for a,b in zip(history,history[1:]) if not a['timed_out'] and not b['timed_out']]
    triples=[(a,b,c) for a,b,c in zip(history,history[1:],history[2:]) if all(not r['timed_out'] for r in (a,b,c)) and a['choice']!=b['choice']]
    valid=[r for r in history if not r['timed_out']]
    return dict(same_colour_rate=sum(a['choice'][:3]==b['choice'][:3] for a,b in pairs)/len(pairs) if pairs else None,
                lag2_return_after_switch=sum(a['choice']==c['choice'] for a,b,c in triples)/len(triples) if triples else None,
                red_choice_rate=sum(r['choice'].startswith('red') for r in valid)/len(valid) if valid else None)
