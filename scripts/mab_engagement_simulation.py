"""Fresh set-duration policies; archived H/streak are preserved byte exactly."""
import math
from statistics import NormalDist
import numpy as np
from scipy.special import expit
import mab_engagement_models as policy
import mab_duration_simulation as original

oldstreams,draws,save,verify,hashes=(getattr(original,k) for k in ('streams','draws','save','verify','hashes'))


class Layer:
    def __init__(self,n,g,eta,variant):self.n=n;self.g=np.array(g);self.eta=np.array(eta);self.kind=policy.kind(variant);self.posterior=np.zeros(n);self.z=np.zeros(n,dtype=np.int8)

    def predict(self,index,base,habit,mu,a,b):
        g=self.g;eta=self.eta;onset=expit(g[0]+eta[0]+g[5]*((index-1)/199-.5));recovery=expit(g[1]+eta[1]);w=np.full(self.n,onset/(onset+recovery)) if index==1 else onset+(1-onset-recovery)*self.posterior
        if self.kind==2:w=np.zeros(self.n);onset=recovery=0.
        q=expit(np.array([a+b*((index-1)/199-.5)+eta[2],a+b*((index-1)/199-.5)+eta[2]+g[3]]));mus=np.stack([mu+(g[4] if self.kind==2 else 0.),mu+g[4]],axis=1)
        if self.kind==2:q[1]=q[0]
        pi=np.stack([base,(1-g[2])*base+g[2]*(habit if self.kind==1 else np.ones_like(base)/6)],axis=1);prior=np.stack([1-w,w],axis=1);response=prior*(1-q)[None,:];conditional=np.sum(response[:,:,None]*pi,axis=1)/response.sum(axis=1)[:,None]
        self.record=(prior,q,pi,mus);return w,conditional,prior@q,onset,recovery

    def observe(self,selected,missed,rt,available,sigma):
        prior,q,pi,mus=self.record;rows=np.arange(self.n);logw=np.log(np.maximum(prior,1e-300))+np.where(missed[:,None],np.log(q)[None,:],np.log1p(-q)[None,:])
        valid=~missed;logw[valid]+=np.log(pi[rows[valid],:,selected[valid]])
        x=np.log(rt[available]/1000);logw[available]+=-x[:,None]-math.log(sigma)-.5*math.log(2*math.pi)-.5*((x[:,None]-mus[available])/sigma)**2
        logw-=logw.max(axis=1)[:,None];weights=np.exp(logw);self.posterior=weights[:,1]/weights.sum(axis=1)
        if self.kind==2:self.posterior[:]=0.


def simulate(model,p,a,b,variant,theta,g,eta,random,mask):
    core=None
    if variant in ('H','member') or (not np.any(np.asarray(g)[2:5]) and eta[2]==0.):core=original.simulate(model,p,a,b,'H' if variant=='H' else 'duration_member',theta,random,mask)
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n);state=original.BatchEpisodes(n);layer=Layer(n,g,eta,variant);q=np.zeros((n,6));counts=np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n);parity=np.zeros((n,2),dtype=bool)
    initial=np.array(INITIAL);alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']]);beta=math.exp(p['log_beta']);choices=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16);rt=np.zeros((n,200));available=np.zeros((n,200),dtype=bool)
    masks=np.zeros((n,200,3),dtype=np.int8);runs=np.zeros_like(masks);ages=np.zeros((n,200,3),dtype=np.int16);members=np.zeros((n,200,3,6),dtype=np.int8)
    prior=np.zeros((n,200));posterior=np.zeros_like(prior);latent=np.zeros((n,200),dtype=np.int8);conditional=np.zeros((n,200,6));omissions=np.zeros_like(prior)
    for i in range(200):
        if i>=50:parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None];logits+=p['exploration']*novelty
        valid=previous>=0;logits[rows[valid],previous[valid]]+=p['repetition'];logits[rows[valid],previous[valid]]+=p['reward_repetition']*previous_reward[valid]/2
        masks[:,i]=state.base.masks;runs[:,i]=state.base.runs;ages[:,i]=state.ages;members[:,i]=state.members
        if variant!='H':logits+=original.shift(state,'duration_member',theta)
        base=np.exp(logits-logits.max(axis=1)[:,None]);base/=base.sum(axis=1)[:,None];entropy=-np.sum(base*np.log(base),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5)
        habit=np.full((n,6),1/6);valid=previous>=0;habit[valid]=np.eye(6)[previous[valid]];w,prob,om,onset,recovery=layer.predict(i+1,base,habit,mu,a,b)
        if layer.kind!=2:layer.z=(random['attention_initial']<w if i==0 else random['attention_transition'][:,i]<np.where(layer.z==0,onset,1-recovery)).astype(np.int8)
        prior[:,i]=w;latent[:,i]=layer.z;conditional[:,i]=prob;omissions[:,i]=om
        pi=layer.record[2][rows,layer.z];selected=np.sum(random['choice'][:,i,None]>=np.cumsum(pi,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<layer.record[1][layer.z];colour=(selected>=3).astype(int);swapped=parity[rows,colour];p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100);gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        if core is not None:missed=core['choices'][:,i]<0;selected=np.maximum(core['choices'][:,i],0);gain=core['outcomes'][:,i]
        eligible=(~missed)&bool(mask[i]);available[:,i]=eligible;rt[eligible,i]=1000*np.exp(layer.record[3][rows[eligible],layer.z[eligible]]+math.exp(p['log_rt_scale'])*random['rt'][eligible,i])
        if core is not None:rt[:,i]=core['response_ms'][:,i]
        choices[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain;layer.observe(selected,missed,rt[:,i],eligible,math.exp(p['log_rt_scale']));posterior[:,i]=layer.posterior
        valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]];q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1;previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100);state.observe(i+1,selected,gain,valid)
    arrays={'choices':choices,'outcomes':outcomes,'response_ms':rt,'rt_available':available,'set_masks':masks,'streaks':runs,'episode_age':ages,'member_runs':members}

    if core is not None:
        for key in ('choices','outcomes','rt_available','set_masks','streaks','episode_age','member_runs'):policy.require(np.array_equal(core[key],arrays[key]),'Passive engagement state changed: '+key)
        arrays=core
    return {**arrays,'attention_prior':prior,'attention_posterior':posterior,'attention_state':latent,'conditional_probabilities':conditional,'omission_probabilities':omissions}


def scalar(model,p,a,b,variant,theta,g,eta,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    from mab_engagement_reference import sigmoid
    actor=model.Filter('H',p,model.GLOBAL_DEFAULT);episodes=policy.member.Episodes();env=Environment('MAB','full',seed);rows=[];records=[];post=0.;latent=0;previous=None;kind=policy.kind(variant)
    for index in range(1,201):
        event=env.evaluation('set_duration',index);s=episodes.predict(index);base=actor.predict(index)['choices'][0];extra=policy.member.features([s],'H' if variant=='H' else 'duration_member')[0]@np.asarray(theta)
        if np.any(extra):z=np.log(base)+extra;base=np.exp(z-z.max());base/=base.sum()
        onset=sigmoid(g[0]+eta[0]+g[5]*((index-1)/199-.5));recovery=sigmoid(g[1]+eta[1]);w=onset/(onset+recovery) if index==1 else (1-post)*onset+post*(1-recovery)
        if kind==2:w=0.;latent=0
        else:latent=int(uniform(seed,'dynamic-attention-initial',index)<w) if index==1 else int(uniform(seed,'dynamic-attention-transition',index)<(onset if latent==0 else 1-recovery))
        q=np.array([sigmoid(a+b*((index-1)/199-.5)+eta[2]),sigmoid(a+b*((index-1)/199-.5)+eta[2]+g[3])]);habit=np.ones(6)/6 if previous is None else np.eye(6)[previous]
        if kind==2:q[1]=q[0]
        pi=np.stack([base,(1-g[2])*base+g[2]*(habit if kind==1 else np.ones(6)/6)]);state=np.array([1-w,w]);conditional=np.sum((state*(1-q))[:,None]*pi,axis=0)/float(state@(1-q))
        missed=uniform(seed,'dynamic-omission',index)<q[latent];choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,pi[latent])),uniform(seed,'dynamic-choice',index));rt=None
        mu=p['rt_location']+p['rt_conflict']*(-float(base@np.log(base))/math.log(6)-.5);mus=np.array([mu+(g[4] if kind==2 else 0.),mu+g[4]])
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)));rt=1000*math.exp(mus[latent]+math.exp(p['log_rt_scale'])*NormalDist().inv_cdf(u))
        weights=state*(q if missed else 1-q)
        if not missed:weights*=pi[:,model.ARMS.index(choice)]
        if rt is not None:
            x=math.log(rt/1000);sigma=math.exp(p['log_rt_scale']);weights*=np.exp(-x-math.log(sigma)-.5*math.log(2*math.pi)-.5*((x-mus)/sigma)**2)
        weights/=weights.sum();post=float(weights[1]);feedback=env.outcome(event,choice)
        row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        records.append({**s,'attention_prior':w,'attention_posterior':post,'attention_state':latent,'conditional_probabilities':conditional.tolist(),'omission_probabilities':float(state@q)})
        episodes.observe(row,model.ARMS);actor.observe(row);previous=model.ARMS.index(choice) if not missed else None;rows.append(row)
    return rows,records


def checks(model,p,a,b,variant,theta,g,eta,random,mask,arrays):
    maximum=0.;indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    for r in indices:
        rows,records=scalar(model,p,a,b,variant,theta,g,eta,random['seeds'][r],mask)
        policy.require(np.array_equal([-1 if v['timed_out'] else model.ARMS.index(v['choice']) for v in rows],arrays['choices'][r]),'Scalar/batch engagement choices differ')
        policy.require(np.array_equal([v['outcome'] for v in rows],arrays['outcomes'][r]),'Scalar/batch engagement rewards differ');policy.require(np.array_equal([v['response_ms'] is not None for v in rows],arrays['rt_available'][r]),'Scalar/batch engagement timing mask differs')
        for field,key in (('masks','set_masks'),('runs','streaks'),('ages','episode_age'),('member_runs','member_runs'),('attention_state','attention_state')):policy.require(np.array_equal([s[field] for s in records],arrays[key][r]),'Scalar/batch engagement state differs: '+field)
        for key in ('attention_prior','attention_posterior','conditional_probabilities','omission_probabilities'):policy.require(np.max(np.abs(np.array([s[key] for s in records])-arrays[key][r]))<1e-11,'Scalar/batch filter differs: '+key)
        rt=np.array([v['response_ms'] or 0. for v in rows]);maximum=max(maximum,float(np.max(np.abs(rt-arrays['response_ms'][r])/np.maximum(1.,np.abs(rt)))))
    policy.require(maximum<1e-11,'Scalar/batch engagement RT differs');return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}


def streams(model,seed,repeats):
    from socratic_prototype.simulation import uniform
    random=oldstreams(model,seed,repeats);random['attention_initial']=np.array([uniform(s,'dynamic-attention-initial',1) for s in random['seeds']]);random['attention_transition']=np.array([[uniform(s,'dynamic-attention-transition',i) for i in range(1,201)] for s in random['seeds']]);return random
