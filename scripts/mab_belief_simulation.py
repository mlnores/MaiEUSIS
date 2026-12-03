"""Fresh belief learners, rebuilding all payoff evidence inside each draw."""
import math
from statistics import NormalDist
import numpy as np
from scipy.special import expit
import mab_belief_models as policy
import mab_omission_simulation as original

streams,draws,save,verify,hashes=(getattr(original,k) for k in ('streams','draws','save','verify','hashes'))


class BatchBelief:
    def __init__(self,n,variant):
        self.n=n;self.rows=np.arange(n);self.counts=np.ones((n,6,3));self.groups=np.arange(6) if variant=='arm_belief' else np.array([0,0,0,1,1,1])
        self.hazards=np.array([1/16]*3+[1/4]*3) if variant=='arm_belief' else np.array([1/16,1/4]);self.posterior=np.zeros((n,len(self.hazards)))

    def predict(self,index):
        self.prior=self.posterior if index<=50 else self.hazards+(1-2*self.hazards)*self.posterior
        p=self.counts/self.counts.sum(axis=2)[:,:,None];b=self.prior[:,self.groups]
        return ((1-b)*p[:,:,0]+b*p[:,:,1]-p[:,:,2])*np.array([1.,1.,1.,2.,2.,2.])

    def observe(self,index,selected,gain,valid):
        rows=self.rows[valid];a=selected[valid];k=np.where(gain[valid]>0,0,np.where(gain[valid]==0,1,2));self.posterior=self.prior.copy()
        if index<=50:self.counts[rows,a,k]+=1
        else:
            g=self.groups[a];p=self.counts[rows,a];p=p/p.sum(axis=1)[:,None];b=self.prior[rows,g]
            l0=p[np.arange(len(rows)),k];l1=p[np.arange(len(rows)),np.array([1,0,2])[k]]
            self.posterior[rows,g]=b*l1/((1-b)*l0+b*l1)


def simulate(model,variant,p,intercept,slope,random,mask):
    if variant=='H':return original.simulate(model,p,intercept,slope,random,mask)
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n);belief=BatchBelief(n,variant)
    q,counts=np.zeros((n,6)),np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n)
    parity=np.zeros((n,2),dtype=bool);initial=np.array(INITIAL)
    alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']]);beta=math.exp(p['log_beta'])
    choice=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16);rt=np.zeros((n,200));rt_mask=np.zeros((n,200),dtype=bool)
    for i in range(200):
        if i>=50:
            parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None];logits+=p['exploration']*novelty
        valid=previous>=0;logits[rows[valid],previous[valid]]+=p['repetition']+p['reward_repetition']*previous_reward[valid]/2
        logits+=p[policy.WEIGHT]*belief.predict(i+1)
        probabilities=np.exp(logits-logits.max(axis=1)[:,None]);probabilities/=probabilities.sum(axis=1)[:,None]
        selected=np.sum(random['choice'][:,i,None]>=np.cumsum(probabilities,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<original.head.probabilities(intercept,slope,i+1)
        colour=(selected>=3).astype(int);swapped=parity[rows,colour];p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100)
        gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(probabilities*np.log(probabilities),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5)
        available=(~missed)&bool(mask[i]);rt_mask[:,i]=available;rt[available,i]=1000*np.exp(mu[available]+math.exp(p['log_rt_scale'])*random['rt'][available,i])
        choice[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain;valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]]
        q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1
        previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100);belief.observe(i+1,selected,gain,valid)
    return {'choices':choice,'outcomes':outcomes,'response_ms':rt,'rt_available':rt_mask}


def scalar(model,variant,p,intercept,slope,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    state=model.Filter('H',{k:p[k] for k in model.names('H')},model.GLOBAL_DEFAULT);belief=policy.Belief(variant);env=Environment('MAB','full',seed);rows=[]
    for index in range(1,201):
        event=env.evaluation('belief_learning',index);pred=state.predict(index);value=belief.predict(index)
        logits=np.log(pred['choices'][0])+p.get(policy.WEIGHT,0.)*value;logits-=logits.max();prob=np.exp(logits);prob/=prob.sum()
        missed=uniform(seed,'dynamic-omission',index)<original.head.probabilities(intercept,slope,index)
        choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,prob)),uniform(seed,'dynamic-choice',index));rt=None
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)));entropy=-float(prob@np.log(prob))/math.log(6)
            rt=1000*math.exp(p['rt_location']+p['rt_conflict']*(entropy-.5)+math.exp(p['log_rt_scale'])*NormalDist().inv_cdf(u))
        feedback=env.outcome(event,choice);row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,
            'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        state.observe(row);belief.observe(row,model.ARMS);rows.append(row)
    return rows


def checks(model,variant,p,intercept,slope,random,mask,arrays):
    maximum=0.;indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    for r in indices:
        rows=scalar(model,variant,p,intercept,slope,random['seeds'][r],mask)
        policy.require(np.array_equal([-1 if v['timed_out'] else model.ARMS.index(v['choice']) for v in rows],arrays['choices'][r]),'Scalar/batch belief choices differ')
        policy.require(np.array_equal([v['outcome'] for v in rows],arrays['outcomes'][r]),'Scalar/batch belief rewards differ')
        policy.require(np.array_equal([v['response_ms'] is not None for v in rows],arrays['rt_available'][r]),'Scalar/batch belief RT mask differs')
        rt=np.array([v['response_ms'] or 0. for v in rows]);error=float(np.max(np.abs(rt-arrays['response_ms'][r])/np.maximum(1.,np.abs(rt))));maximum=max(maximum,error)
    policy.require(maximum<1e-11,'Scalar/batch belief RT differs');return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}
