"""Full-task set policies with scalar/list and vector/last-visit implementations."""
import hashlib
import math
from statistics import NormalDist
import numpy as np
from scipy.special import expit
import mab_set_models as policy
import mab_omission_simulation as original

streams,draws,save,verify=(getattr(original,k) for k in ('streams','draws','save','verify'))


class BatchSets:
    def __init__(self,n):self.last=np.full((n,6),-1000,dtype=int);self.masks=np.zeros((n,3),dtype=np.int8);self.runs=np.zeros((n,3),dtype=np.int8)

    def observe(self,index,selected,gain,valid):
        rows=np.arange(len(valid));self.last[~valid]=-1000;self.last[rows[valid],selected[valid]]=index;order=np.argsort(self.last,axis=1)[:,::-1];new=np.zeros_like(self.masks)
        for k in (1,2,3):
            enough=np.all(np.take_along_axis(self.last,order[:,:k],axis=1)>=index+1-20,axis=1);new[:,k-1]=np.where(enough,np.sum(1<<order[:,:k],axis=1),0)
        sign=np.where(valid,np.sign(gain),0).astype(np.int8);carry=(new==self.masks)&(np.sign(self.runs)==sign[:,None])
        self.runs=np.where(new!=0,sign[:,None]*np.where(carry,np.minimum(3,np.abs(self.runs)+1),1),0).astype(np.int8);self.masks=new


def hashes(arrays):return [hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][r]).tobytes() for k in sorted(arrays))).hexdigest() for r in range(len(arrays['choices']))]


def add_states(arrays):
    sets=BatchSets(len(arrays['choices']));masks=np.zeros((*arrays['choices'].shape,3),dtype=np.int8);runs=np.zeros_like(masks)
    for i in range(200):
        masks[:,i]=sets.masks;runs[:,i]=sets.runs;sets.observe(i+1,arrays['choices'][:,i],arrays['outcomes'][:,i],arrays['choices'][:,i]>=0)
    return {**arrays,'set_masks':masks,'streaks':runs}


def simulate(model,p,a,b,variant,theta,random,mask):
    if variant=='H' or not np.any(theta):return add_states(original.simulate(model,p,a,b,random,mask))
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n);sets=BatchSets(n);lookup=policy.table(variant,theta);q=np.zeros((n,6));counts=np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n)
    parity=np.zeros((n,2),dtype=bool);initial=np.array(INITIAL);alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']]);beta=math.exp(p['log_beta'])
    choices=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16);rt=np.zeros((n,200));available=np.zeros((n,200),dtype=bool);masks=np.zeros((n,200,3),dtype=np.int8);runs=np.zeros_like(masks)
    for i in range(200):
        if i>=50:parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None];logits+=p['exploration']*novelty
        valid=previous>=0;logits[rows[valid],previous[valid]]+=p['repetition'];logits[rows[valid],previous[valid]]+=p['reward_repetition']*previous_reward[valid]/2
        masks[:,i]=sets.masks;runs[:,i]=sets.runs;event=np.where(sets.runs==0,0,np.abs(sets.runs)+np.where(sets.runs>0,0,3));weights=lookup[np.arange(3)[None,:],event]
        membership=(sets.masks[:,None,:]&(1<<np.arange(6))[None,:,None])!=0;logits+=np.sum(membership*weights[:,None,:],axis=2)
        prob=np.exp(logits-logits.max(axis=1)[:,None]);prob/=prob.sum(axis=1)[:,None];selected=np.sum(random['choice'][:,i,None]>=np.cumsum(prob,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<original.head.probabilities(a,b,i+1);colour=(selected>=3).astype(int);swapped=parity[rows,colour]
        p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)];u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100)
        gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(prob*np.log(prob),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5);eligible=(~missed)&bool(mask[i]);available[:,i]=eligible
        rt[eligible,i]=1000*np.exp(mu[eligible]+math.exp(p['log_rt_scale'])*random['rt'][eligible,i]);choices[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain
        valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]];q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1;previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100);sets.observe(i+1,selected,gain,valid)
    return {'choices':choices,'outcomes':outcomes,'response_ms':rt,'rt_available':available,'set_masks':masks,'streaks':runs}


def scalar(model,p,a,b,variant,theta,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);sets=policy.Sets();env=Environment('MAB','full',seed);rows=[];states=[];lookup=policy.table(variant,theta)
    for index in range(1,201):
        event=env.evaluation('set_persistence',index);pred=state.predict(index);s=sets.predict(index);states.append(s);shift=np.zeros(6)
        for k,(bits,run) in enumerate(zip(s['masks'],s['runs'])):
            code=0 if not run else abs(run)+(0 if run>0 else 3)
            for arm in range(6):
                if bits&(1<<arm):shift[arm]+=lookup[k,code]
        base=pred['choices'][0]
        if np.any(shift):logits=np.log(base)+shift;prob=np.exp(logits-logits.max());prob/=prob.sum()
        else:prob=base.copy()
        missed=uniform(seed,'dynamic-omission',index)<original.head.probabilities(a,b,index);choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,prob)),uniform(seed,'dynamic-choice',index));rt=None
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)));entropy=-float(prob@np.log(prob))/math.log(6)
            rt=1000*math.exp(p['rt_location']+p['rt_conflict']*(entropy-.5)+math.exp(p['log_rt_scale'])*NormalDist().inv_cdf(u))
        feedback=env.outcome(event,choice);row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        sets.observe(row,model.ARMS);state.observe(row);rows.append(row)
    return rows,states


def checks(model,p,a,b,variant,theta,random,mask,arrays):
    maximum=0.;indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    for r in indices:
        rows,states=scalar(model,p,a,b,variant,theta,random['seeds'][r],mask)
        policy.require(np.array_equal([-1 if v['timed_out'] else model.ARMS.index(v['choice']) for v in rows],arrays['choices'][r]),'Scalar/batch set choices differ')
        policy.require(np.array_equal([v['outcome'] for v in rows],arrays['outcomes'][r]),'Scalar/batch set rewards differ')
        policy.require(np.array_equal([v['response_ms'] is not None for v in rows],arrays['rt_available'][r]),'Scalar/batch set RT mask differs')
        policy.require(np.array_equal([v['masks'] for v in states],arrays['set_masks'][r]) and np.array_equal([v['runs'] for v in states],arrays['streaks'][r]),'Scalar/batch set/streak state differs')
        rt=np.array([v['response_ms'] or 0. for v in rows]);maximum=max(maximum,float(np.max(np.abs(rt-arrays['response_ms'][r])/np.maximum(1.,np.abs(rt)))))
    policy.require(maximum<1e-11,'Scalar/batch set RT differs');return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}
