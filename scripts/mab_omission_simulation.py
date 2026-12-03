"""Complete-task H simulation with a separately controlled omission process."""
import math
from statistics import NormalDist

import numpy as np
from scipy.special import expit

import mab_omission_model as head
import mab_trend_simulation as archived

streams,draws,hashes,save,verify=(getattr(archived,k) for k in ('streams','draws','hashes','save','verify'))


def simulate(model,parameters,intercept,slope,random,mask):
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n)
    q,counts=np.zeros((n,6)),np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n)
    parity=np.zeros((n,2),dtype=bool);initial=np.array(INITIAL)
    alpha=expit([parameters['alpha_plus_logit'],parameters['alpha_minus_logit']]);beta=math.exp(parameters['log_beta'])
    choice=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16)
    rt=np.zeros((n,200));rt_mask=np.zeros((n,200),dtype=bool)
    for i in range(200):
        if i>=50:
            parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None]
        logits+=parameters['exploration']*novelty
        valid=previous>=0
        logits[rows[valid],previous[valid]]+=parameters['repetition']
        logits[rows[valid],previous[valid]]+=parameters['reward_repetition']*previous_reward[valid]/2
        probabilities=np.exp(logits-logits.max(axis=1)[:,None]);probabilities/=probabilities.sum(axis=1)[:,None]
        selected=np.sum(random['choice'][:,i,None]>=np.cumsum(probabilities,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<head.probabilities(intercept,slope,i+1)
        colour=(selected>=3).astype(int);swapped=parity[rows,colour]
        p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100)
        gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(probabilities*np.log(probabilities),axis=1)/math.log(6)
        mu=parameters['rt_location']+parameters['rt_conflict']*(entropy-.5)
        available=(~missed)&bool(mask[i]);rt_mask[:,i]=available
        rt[available,i]=1000*np.exp(mu[available]+math.exp(parameters['log_rt_scale'])*random['rt'][available,i])
        choice[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain
        valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]]
        q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1
        previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100)
    return {'choices':choice,'outcomes':outcomes,'response_ms':rt,'rt_available':rt_mask}


def scalar(model,parameters,intercept,slope,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    state=model.Filter('H',dict(parameters),model.GLOBAL_DEFAULT);env=Environment('MAB','full',seed);rows=[]
    for index in range(1,201):
        event=env.evaluation('omission_recovery',index)
        state.p['omission_logit']=intercept+slope*float(head.progress(index));pred=state.predict(index)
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


def history(model,arrays,repeat):
    score=0.;rows=[]
    for i in range(200):
        action=int(arrays['choices'][repeat,i]);missed=action<0;gain=float(arrays['outcomes'][repeat,i]);score+=gain
        rows.append({'index':i+1,'choice':'NO_RESPONSE' if missed else model.ARMS[action],
            'timed_out':missed,'choice_eligible':not missed,'model_eligible':not missed,'outcome':gain,
            'response_ms':float(arrays['response_ms'][repeat,i]) if arrays['rt_available'][repeat,i] else None,'score_after':score})
    return rows


def checks(model,parameters,intercept,slope,random,mask,arrays):
    repeats=len(random['seeds']);indices=sorted({0,min(1,repeats-1),min(63,repeats-1),repeats-1});maximum=0.
    for repeat in indices:
        reference=scalar(model,parameters,intercept,slope,random['seeds'][repeat],mask);actual=history(model,arrays,repeat)
        for expected,row in zip(reference,actual):
            for key in ('index','choice','timed_out','choice_eligible','model_eligible','outcome','score_after'):head.require(row[key]==expected[key],'Scalar/batch trajectory differs: '+key)
            head.require((row['response_ms'] is None)==(expected['response_ms'] is None),'Scalar/batch RT mask differs')
            if row['response_ms'] is not None:maximum=max(maximum,abs(row['response_ms']-expected['response_ms'])/max(1.,abs(expected['response_ms'])))
    head.require(maximum<1e-11,'Scalar/batch RT differs')
    return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}
