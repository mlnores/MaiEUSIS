"""Five frozen candidates separating H choice trends, RT trends and pooling.

No changes to earlier runtime/study code. Progress is public task index only.
"""
import math
from statistics import NormalDist

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

import mab_joint_refit as original

VERSION='mab-progress-models-1.0'
VARIANTS=('H','weak_H','choice_trend','rt_trend','both_trends')
CHOICE='choice_progress'
TIMING='rt_progress'
STRUCTURES=('H','choice_trend','rt_trend','both_trends')


def require(ok,message):
    if not ok:raise ValueError(message)


def extras(variant):
    require(variant in VARIANTS,'Unknown progress model')
    return ((CHOICE,) if variant in ('choice_trend','both_trends') else ())+((TIMING,) if variant in ('rt_trend','both_trends') else ())


def names(model,variant):return (*model.names('H'),*extras(variant))
def progress(indices):return (np.asarray(indices,dtype=float)-1)/199-.5


def design(model,history,cutoff):
    data=original.design(model,history,cutoff)
    data['progress']=progress(np.arange(1,cutoff+1))
    return data


def defaults(model,histories):return {**model.default_prior(histories),CHOICE:0.,TIMING:0.}
def bounds(model,key):return (-2.,2.) if key in (CHOICE,TIMING) else model.BOUNDS[key]


def scales(model,variant):
    return np.array([.5 if k in (CHOICE,TIMING) else model.PRIOR_SCALES[k]*(2 if variant=='weak_H' and k in original.policy.KEYS else 1)
        for k in names(model,variant)])


def evaluate(model,variant,theta,data):
    keys=names(model,variant);p=dict(zip(keys,theta));n=len(data['actions']);d=len(keys)
    q,dq=np.zeros(6),np.zeros((6,2));values=np.zeros((n,6));derivatives=np.zeros((n,6,2))
    alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']])
    for i in range(n):
        values[i],derivatives[i]=q,dq
        if data['updates'][i]:
            a=data['actions'][i];delta=data['rewards'][i]-q[a];k=0 if delta>=0 else 1
            dq[a]*=1-alpha[k];dq[a,k]+=alpha[k]*(1-alpha[k])*delta;q[a]+=alpha[k]*delta
    trend=p.get(CHOICE,0.)
    beta=np.full(n,math.exp(p['log_beta'])) if trend==0 else np.exp(p['log_beta']+trend*data['progress'])
    logits=beta[:,None]*values+data['features']@np.array([p[k] for k in ('repetition','reward_repetition','exploration')])
    dl=np.zeros((n,6,d));dl[:,:,:2]=beta[:,None,None]*derivatives
    dl[:,:,keys.index('log_beta')]=beta[:,None]*values
    for j,key in enumerate(('repetition','reward_repetition','exploration')):dl[:,:,keys.index(key)]=data['features'][:,:,j]
    if CHOICE in keys:dl[:,:,keys.index(CHOICE)]=beta[:,None]*values*data['progress'][:,None]
    logp=logits-logsumexp(logits,axis=1)[:,None];probabilities=np.exp(logp)
    dlogp=dl-np.sum(probabilities[:,:,None]*dl,axis=1)[:,None,:]
    eligible=np.flatnonzero(data['eligible']);chosen=data['actions'][eligible]
    choice=-float(logp[eligible,chosen].sum());gradient=-dlogp[eligible,chosen].sum(axis=0)
    entropy=-np.sum(probabilities*logp,axis=1)/math.log(6)
    dh=-np.sum(probabilities[:,:,None]*dlogp*(logp+1)[:,:,None],axis=1)/math.log(6)
    mu=p['rt_location']+p['rt_conflict']*(entropy-.5)+p.get(TIMING,0.)*data['progress']
    dm=p['rt_conflict']*dh
    dm[:,keys.index('rt_location')]+=1;dm[:,keys.index('rt_conflict')]+=entropy-.5
    if TIMING in keys:dm[:,keys.index(TIMING)]+=data['progress']
    valid=data['timing'];x=data['log_rt'][valid];residual=mu[valid]-x;sigma=math.exp(p['log_rt_scale'])
    rt=float(np.sum(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*(residual/sigma)**2))
    gradient+=np.sum(residual[:,None]/sigma**2*dm[valid],axis=0)
    gradient[keys.index('log_rt_scale')]+=float(np.sum(1-(residual/sigma)**2))
    misses=int(data['missed'].sum());om=p['omission_logit'];omission=float(misses*np.logaddexp(0,-om)+(n-misses)*np.logaddexp(0,om))
    gradient[keys.index('omission_logit')]+=n*expit(om)-misses
    return {'joint_nll':choice+rt+omission,'components':{'choice_nll':choice,'rt_nll':rt,'omission_nll':omission},
        'gradient':gradient,'probabilities':probabilities,'rt_locations':mu,'omission_probability':float(expit(om))}


def objective(theta,model,variant,data,means,widths):
    r=evaluate(model,variant,theta,data);delta=(theta-means)/widths
    return r['joint_nll']+.5*float(delta@delta),r['gradient']+delta/widths


def scalar_trace(model,history,parameters):
    base={k:parameters[k] for k in model.names('H')};state=model.Filter('H',base,model.GLOBAL_DEFAULT)
    rows=[]
    for row in model.canonical(history):
        t=float(progress(row['index']))
        state.p['log_beta']=base['log_beta']+parameters.get(CHOICE,0.)*t
        pred=state.predict(row['index'])
        pred['rt_locations']=pred['rt_locations']+parameters.get(TIMING,0.)*t
        rows.append({'probabilities':pred['conditional_choices'].copy(),'rt_location':float(pred['rt_locations'][0]),
            'omission_probability':pred['omission_probability']})
        state.observe(row)
    return rows


def reference_check(model,variant,history,parameters):
    data=design(model,history,len(history));r=evaluate(model,variant,np.array([parameters[k] for k in names(model,variant)]),data)
    scalar=scalar_trace(model,history,parameters)
    pe=float(np.max(np.abs(r['probabilities']-np.array([x['probabilities'] for x in scalar]))))
    te=float(np.max(np.abs(r['rt_locations']-np.array([x['rt_location'] for x in scalar]))))
    require(pe<1e-12 and te<1e-11,'Scalar/vector trend projection differs')
    if not extras(variant):original.check_reference(model,history,parameters,model.GLOBAL_DEFAULT,len(history))
    keys=names(model,variant);theta=np.array([parameters[k] for k in keys]);fd_error=0.
    for key in extras(variant):
        j=keys.index(key);high,low=theta.copy(),theta.copy();high[j]+=1e-5;low[j]-=1e-5
        numeric=(evaluate(model,variant,high,data)['joint_nll']-evaluate(model,variant,low,data)['joint_nll'])/2e-5
        fd_error=max(fd_error,abs(numeric-r['gradient'][j]))
    require(fd_error<1e-4,'Trend-coordinate gradient differs from finite differences')
    return {'maximum_probability_error':pe,'maximum_RT_location_error':te,'trend_gradient_error':fd_error}


def fit(model,history,variant,prior,seed,initial=None,starts=3,maxiter=500):
    keys=names(model,variant);data=design(model,history,len(history));means=np.array([prior[k] for k in keys]);widths=scales(model,variant)
    limits=[bounds(model,k) for k in keys];lo=np.array([x[0] for x in limits]);hi=np.array([x[1] for x in limits])
    random=np.random.default_rng(seed);base_noise=random.normal(0,.35,(starts-1,len(model.names('H'))))
    candidates=[means if initial is None else np.array([initial[k] for k in keys])]
    extra_noise={key:np.random.default_rng((seed+(104729 if key==CHOICE else 130363))%2**32).normal(0,.35,starts-1) for key in extras(variant)}
    for j in range(starts-1):
        noise=np.array([base_noise[j,model.names('H').index(k)] if k in model.names('H') else extra_noise[k][j] for k in keys])
        candidates.append(np.clip(means+noise,lo,hi))
    args=(model,variant,data,means,widths)
    results=[minimize(objective,x,args=args,jac=True,method='L-BFGS-B',bounds=limits,
        options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-5,'maxls':30}) for x in candidates]
    good=[r for r in results if r.success and math.isfinite(r.fun)];rescued=False
    if not good:
        rescued=True
        results.extend(minimize(objective,x,args=args,jac=True,method='L-BFGS-B',bounds=limits,
            options={'maxiter':maxiter*4,'ftol':1e-10,'gtol':1e-5,'maxls':60}) for x in candidates)
        good=[r for r in results if r.success and math.isfinite(r.fun)]
    require(bool(good),'No converged trend fit: '+variant)
    best=min(good,key=lambda r:r.fun);value,gradient=objective(best.x,*args)
    require(abs(value-best.fun)<1e-8,'Objective recomputation differs')
    parameters=dict(zip(keys,map(float,best.x)));check=reference_check(model,variant,history,parameters)
    return {'parameters':parameters,'converged':True,'objective':value,'joint_nll':evaluate(model,variant,best.x,data)['joint_nll'],
        'iterations':int(best.nit),'converged_starts':len(good),'numerical_rescue':rescued,'gradient_max':float(np.max(np.abs(gradient))),
        'optimizer_messages':[str(r.message) for r in results],
        'boundary_parameters':[k for k,x,(a,b) in zip(keys,best.x,limits) if min(x-a,b-x)<1e-4*(b-a)],'reference_check':check}


def cohort_fit(model,histories,identities,variant,seed_for,cutoff,starts=3,maxiter=500,rounds=2,callback=None):
    training={who:model.canonical(histories[who][:cutoff]) for who in identities}
    require(all(len(h)==cutoff for h in training.values()),'Incomplete fitting prefixes')
    base=defaults(model,list(training.values()));prior=dict(base);previous={};trace=[]
    for iteration in range(rounds+1):
        fits={who:fit(model,training[who],variant,prior,seed_for(who,cutoff),
            initial=previous[who]['parameters'] if who in previous else None,starts=starts,maxiter=maxiter) for who in identities}
        trace.append({'iteration':iteration,'prior':dict(prior),'fits':fits})
        if callback:callback(variant,iteration)
        if iteration<rounds:prior={**base,**{k:(sum(fits[who]['parameters'][k] for who in identities)+base[k])/(len(identities)+1) for k in names(model,variant)}}
        previous=fits
    return {'variant':variant,'cutoff':cutoff,'base_prior':base,'final_prior':prior,'trace':trace,'actors':previous}


def score(model,variant,history,parameters,values,cutoff,end):
    data=design(model,history,end);r=evaluate(model,variant,np.array([parameters[k] for k in names(model,variant)]),data)
    indices=np.flatnonzero(data['eligible']&(np.arange(end)>=cutoff));p=r['probabilities'];a=data['actions'][indices]
    rt_indices=np.flatnonzero(data['timing']&(np.arange(end)>=cutoff));sigma=math.exp(parameters['log_rt_scale'])
    x=data['log_rt'][rt_indices];res=x-r['rt_locations'][rt_indices]
    rt=x+math.log(sigma)+.5*math.log(2*math.pi)+.5*(res/sigma)**2
    om=r['omission_probability'];miss=data['missed'][cutoff:end]
    om_loss=float(np.sum(np.where(miss,-math.log(om),-math.log1p(-om))))
    choice=-np.log(p[indices,a]);brier=np.sum((p[indices]-np.eye(6)[a])**2,axis=1)
    actor=(1-om)*np.sum(p*np.asarray(values['arm_values'][:end]),axis=1)-200*om
    residual=np.asarray(values['chosen_expected_values'][:end])-actor
    return {'cutoff':cutoff,'end':end,'choice_loss':float(choice.mean()),'brier':float(brier.mean()),
        'rt_loss':float(rt.mean()) if len(rt) else None,'joint_loss':float((choice.sum()+rt.sum()+om_loss)/(end-cutoff)),
        'value_bias':float(residual[cutoff:end].sum()),'value_abs_error':float(abs(residual[cutoff:end].sum())),
        'choice_count':len(indices),'rt_count':len(rt_indices),'probabilities':p[cutoff:end].tolist(),
        'rt_locations':r['rt_locations'][cutoff:end].tolist(),'value_residuals':residual[cutoff:end].tolist()}


def scalar_simulate(model,parameters,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    base={k:parameters[k] for k in model.names('H')};state=model.Filter('H',base,model.GLOBAL_DEFAULT)
    env=Environment('MAB','full',seed);rows=[]
    for index in range(1,201):
        event=env.evaluation('trend_recovery',index);t=float(progress(index));state.p['log_beta']=base['log_beta']+parameters.get(CHOICE,0.)*t
        pred=state.predict(index);pred['rt_locations']=pred['rt_locations']+parameters.get(TIMING,0.)*t
        missed=uniform(seed,'dynamic-omission',index)<pred['omissions'][0]
        choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,pred['choices'][0])),uniform(seed,'dynamic-choice',index))
        rt=None
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)))
            rt=1000*math.exp(pred['rt_locations'][0]+pred['rt_scale']*NormalDist().inv_cdf(u))
        feedback=env.outcome(event,choice)
        row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,
            'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        state.observe(row);rows.append(row)
    return rows
