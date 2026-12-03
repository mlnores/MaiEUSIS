"""Matched vectorized full-task draws, checked against scalar archived actors."""
import hashlib
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.special import expit

import mab_trend_models as models


def streams(model,prefix,repeats):
    from socratic_prototype.simulation import uniform
    result={'seeds':[f'{prefix}:{r}' for r in range(repeats)]}
    for key in ('choice','omission','rt','blue','red'):
        result[key]=np.zeros((repeats,200))
    result['outcome']=np.empty((repeats,200,6))
    normal=NormalDist()
    for r,seed in enumerate(result['seeds']):
        for i in range(1,201):
            result['choice'][r,i-1]=uniform(seed,'dynamic-choice',i)
            result['omission'][r,i-1]=uniform(seed,'dynamic-omission',i)
            u=min(1-1e-12,max(1e-12,uniform(seed,'dynamic-recorded-rt',i)))
            result['rt'][r,i-1]=normal.inv_cdf(u)
            if i>50:
                result['blue'][r,i-1]=uniform(seed,'jump',i,'blue')
                result['red'][r,i-1]=uniform(seed,'jump',i,'red')
            for a,arm in enumerate(model.ARMS):result['outcome'][r,i-1,a]=uniform(seed,'outcome',i,arm)
    return result


def simulate(model,parameters,random,mask):
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n)
    q,counts=np.zeros((n,6)),np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n)
    parity=np.zeros((n,2),dtype=bool);initial=np.array(INITIAL)
    alpha=expit([parameters['alpha_plus_logit'],parameters['alpha_minus_logit']]);om=expit(parameters['omission_logit'])
    choice=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16)
    rt=np.zeros((n,200));rt_mask=np.zeros((n,200),dtype=bool)
    for i in range(200):
        if i>=50:
            parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        t=float(models.progress(i+1));beta=math.exp(parameters['log_beta']+parameters.get(models.CHOICE,0.)*t)
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None]
        logits+=parameters['exploration']*novelty
        valid=previous>=0
        logits[rows[valid],previous[valid]]+=parameters['repetition']
        logits[rows[valid],previous[valid]]+=parameters['reward_repetition']*previous_reward[valid]/2
        probabilities=np.exp(logits-logits.max(axis=1)[:,None]);probabilities/=probabilities.sum(axis=1)[:,None]
        selected=np.sum(random['choice'][:,i,None]>=np.cumsum(probabilities,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<om
        colour=(selected>=3).astype(int);swapped=parity[rows,colour]
        p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100)
        gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(probabilities*np.log(probabilities),axis=1)/math.log(6)
        mu=parameters['rt_location']+parameters['rt_conflict']*(entropy-.5)+parameters.get(models.TIMING,0.)*t
        available=(~missed)&bool(mask[i]);rt_mask[:,i]=available
        rt[available,i]=1000*np.exp(mu[available]+math.exp(parameters['log_rt_scale'])*random['rt'][available,i])
        choice[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain
        valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]]
        q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1
        previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100)
    return {'choices':choice,'outcomes':outcomes,'response_ms':rt,'rt_available':rt_mask}


def checks(model,parameters,random,mask,arrays):
    indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    maximum=0.
    for repeat in indices:
        reference=models.scalar_simulate(model,parameters,random['seeds'][repeat],mask)
        choices=np.array([-1 if r['timed_out'] else model.ARMS.index(r['choice']) for r in reference])
        models.require(np.array_equal(choices,arrays['choices'][repeat]),'Scalar/batch choices differ')
        models.require(np.array_equal([r['outcome'] for r in reference],arrays['outcomes'][repeat]),'Scalar/batch rewards differ')
        available=np.array([r['response_ms'] is not None for r in reference]);models.require(np.array_equal(available,arrays['rt_available'][repeat]),'Scalar/batch RT masks differ')
        expected=np.array([r['response_ms'] or 0. for r in reference]);actual=arrays['response_ms'][repeat]
        error=float(np.max(np.abs(actual-expected)/np.maximum(1.,np.abs(expected))));maximum=max(maximum,error)
        models.require(error<1e-11,'Scalar/batch RT differs')
    return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}


def draws(arrays,first=1,last=200):
    sl=slice(first-1,last);choices=arrays['choices'][:,sl];gains=arrays['outcomes'][:,sl];valid=choices>=0
    pairs=valid[:,1:]&valid[:,:-1];positive=pairs&(gains[:,:-1]>0)
    data={'score':gains.sum(axis=1),'omission_rate':1-valid.mean(axis=1)}
    def divide(numerator,denominator):
        return [float(a/b) if b else None for a,b in zip(numerator,denominator)]
    data['switch_rate']=divide(np.sum(pairs&(choices[:,1:]!=choices[:,:-1]),axis=1),pairs.sum(axis=1))
    data['post_gain_stay']=divide(np.sum(positive&(choices[:,1:]==choices[:,:-1]),axis=1),positive.sum(axis=1))
    data['red_rate']=divide(np.sum((choices>=3)&valid,axis=1),valid.sum(axis=1))
    rt=arrays['response_ms'][:,sl];rt_mask=arrays['rt_available'][:,sl]
    data['recorded_rt_mean']=divide(rt.sum(axis=1),rt_mask.sum(axis=1))
    return [{k:None if value[r] is None else float(value[r]) for k,value in data.items()} for r in range(len(choices))]


def hashes(arrays):
    return [hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][r]).tobytes() for k in ('choices','outcomes','response_ms','rt_available'))).hexdigest()
        for r in range(len(arrays['choices']))]


def save(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as handle:np.savez_compressed(handle,**arrays)
    temporary.replace(path)


def verify(path,arrays):
    with np.load(path,allow_pickle=False) as saved:
        models.require(set(saved.files)==set(arrays),'Fresh array schema differs')
        for key in arrays:models.require(saved[key].dtype==arrays[key].dtype and np.array_equal(saved[key],arrays[key]),'Fresh full trajectory array replay differs: '+key)
