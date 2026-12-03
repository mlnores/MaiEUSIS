"""Matched full tasks with passive observation or bounded reconstruction changes."""
import hashlib
import math
from statistics import NormalDist
import numpy as np
from scipy.special import expit
import mab_window_observer as observer
import mab_omission_simulation as original

streams,save,verify=(getattr(original,k) for k in ('streams','save','verify'))


class BatchObserver:
    def __init__(self,n):
        self.choice=np.zeros((n,20,6));self.reward=np.zeros((n,20,6));self.eligible=np.zeros((n,20),dtype=bool);self.index=0

    def predict(self):
        n=self.eligible.sum(axis=1);den=np.sqrt(np.maximum(1,n));choice=self.choice.sum(axis=1)/den[:,None];reward=self.reward.sum(axis=1)/den[:,None];reward-=reward.mean(axis=1)[:,None]
        strength=np.linalg.norm(choice,axis=1);flag=(n>=8)&(strength>=1.)
        return np.stack([choice,reward],axis=2),strength,flag

    def observe(self,selected,gain,valid,base,q):
        rows=np.arange(len(valid));slot=self.index%20;self.eligible[:,slot]=valid;self.choice[:,slot]=np.where(valid[:,None],-base,0.)
        self.choice[rows[valid],slot,selected[valid]]+=1;self.reward[:,slot]=0.
        self.reward[rows[valid],slot,selected[valid]]=gain[valid]/100-q[rows[valid],selected[valid]];self.index+=1


def hashes(arrays):return [hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][r]).tobytes() for k in sorted(arrays))).hexdigest() for r in range(len(arrays['choices']))]


def simulate(model,p,intercept,slope,gains,variant,random,mask):
    from socratic_prototype.tasks.mab_execution import INITIAL
    observer.require(variant in observer.VARIANTS,'Unknown simulation condition');n=len(random['seeds']);rows=np.arange(n);monitor=BatchObserver(n)
    q,counts=np.zeros((n,6)),np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n);parity=np.zeros((n,2),dtype=bool);initial=np.array(INITIAL)
    alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']]);beta=math.exp(p['log_beta']);gains=np.asarray(gains)
    choice=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16);rt=np.zeros((n,200));rt_mask=np.zeros((n,200),dtype=bool)
    flags=np.zeros((n,200),dtype=bool);actions=np.zeros((n,200),dtype=bool);strengths=np.zeros((n,200));maximum=np.zeros((n,200))
    for i in range(200):
        if i>=50:
            parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None];logits+=p['exploration']*novelty
        valid=previous>=0;logits[rows[valid],previous[valid]]+=p['repetition'];logits[rows[valid],previous[valid]]+=p['reward_repetition']*previous_reward[valid]/2
        base=np.exp(logits-logits.max(axis=1)[:,None]);base/=base.sum(axis=1)[:,None]
        features,strength,flag=monitor.predict();allowed=variant=='always_correction' or variant=='window_correction' and observer.period(i+1)!='outside';active=flag&allowed
        shift=np.zeros((n,6));probabilities=base
        if np.any(active) and np.any(gains):
            shift[active]=np.tanh(features[active]@gains);probabilities=base.copy();z=np.log(base[active])+shift[active];z-=z.max(axis=1)[:,None]
            pp=np.exp(z);pp/=pp.sum(axis=1)[:,None];probabilities[active]=pp
        flags[:,i]=flag;actions[:,i]=np.any(shift!=0,axis=1);strengths[:,i]=strength;maximum[:,i]=np.max(np.abs(shift),axis=1)
        selected=np.sum(random['choice'][:,i,None]>=np.cumsum(probabilities,axis=1),axis=1).clip(0,5);missed=random['omission'][:,i]<original.head.probabilities(intercept,slope,i+1)
        colour=(selected>=3).astype(int);swapped=parity[rows,colour];p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100);gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(probabilities*np.log(probabilities),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5);available=(~missed)&bool(mask[i]);rt_mask[:,i]=available
        rt[available,i]=1000*np.exp(mu[available]+math.exp(p['log_rt_scale'])*random['rt'][available,i]);choice[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain
        valid=~missed;monitor.observe(selected,gain,valid,base,q);delta=gain[valid]/100-q[rows[valid],selected[valid]]
        q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta;counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1
        previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100)
    return {'choices':choice,'outcomes':outcomes,'response_ms':rt,'rt_available':rt_mask,'flagged':flags,'applied':actions,'strength':strengths,'maximum_shift':maximum}


def scalar(model,p,a,b,gains,variant,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);monitor=observer.Observer();env=Environment('MAB','full',seed);rows=[];records=[]
    for index in range(1,201):
        event=env.evaluation('window_observer',index);pred=state.predict(index);base=pred['choices'][0];record=monitor.predict(index);prob,shift,applied=observer.correct(base,record,gains,variant)
        missed=uniform(seed,'dynamic-omission',index)<original.head.probabilities(a,b,index);choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,prob)),uniform(seed,'dynamic-choice',index));rt=None
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)));entropy=-float(prob@np.log(prob))/math.log(6)
            rt=1000*math.exp(p['rt_location']+p['rt_conflict']*(entropy-.5)+math.exp(p['log_rt_scale'])*NormalDist().inv_cdf(u))
        feedback=env.outcome(event,choice);row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,
            'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        records.append({**record,'applied':applied,'maximum_shift':float(np.max(np.abs(shift)))})
        monitor.observe(row,model.ARMS,base,state.q.copy());state.observe(row);rows.append(row)
    return rows,records


def checks(model,p,a,b,gains,variant,random,mask,arrays):
    maximum=0.;indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    for r in indices:
        rows,records=scalar(model,p,a,b,gains,variant,random['seeds'][r],mask)
        observer.require(np.array_equal([-1 if v['timed_out'] else model.ARMS.index(v['choice']) for v in rows],arrays['choices'][r]),'Scalar/batch correction choices differ')
        observer.require(np.array_equal([v['outcome'] for v in rows],arrays['outcomes'][r]),'Scalar/batch correction rewards differ')
        observer.require(np.array_equal([v['response_ms'] is not None for v in rows],arrays['rt_available'][r]),'Scalar/batch correction RT mask differs')
        for key in ('flagged','applied'):observer.require(np.array_equal([v[key] for v in records],arrays[key][r]),'Scalar/batch observer flags differ')
        observer.require(np.max(np.abs(np.array([v['strength'] for v in records])-arrays['strength'][r]))<1e-11,'Observer strength differs')
        observer.require(np.max(np.abs(np.array([v['maximum_shift'] for v in records])-arrays['maximum_shift'][r]))<1e-11,'Observer shifts differ')
        rt=np.array([v['response_ms'] or 0. for v in rows]);maximum=max(maximum,float(np.max(np.abs(rt-arrays['response_ms'][r])/np.maximum(1.,np.abs(rt)))))
    observer.require(maximum<1e-11,'Scalar/batch correction RT differs');return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}


def draws(arrays):
    rows=original.draws(arrays)
    for i,r in enumerate(rows):
        r.update(flag_rate=float(arrays['flagged'][i].mean()),applied_rate=float(arrays['applied'][i].mean()),
            early_applied_rate=float(arrays['applied'][i,25:100].mean()),late_applied_rate=float(arrays['applied'][i,150:175].mean()),
            outside_applied_rate=float(np.mean(arrays['applied'][i,np.r_[0:25,100:150,175:200]])))
    return rows
