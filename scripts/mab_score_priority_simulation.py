"""Fresh set-duration policies; archived H/streak are preserved byte exactly."""
import math
from statistics import NormalDist
import numpy as np
from scipy.special import expit
import mab_score_priority_models as policy
import mab_duration_simulation as original

streams,draws,save,verify,hashes=(getattr(original,k) for k in ('streams','draws','save','verify','hashes'))


def simulate(model,p,a,b,theta,anchor,weight,random,mask):
    if weight==0:return original.simulate(model,p,a,b,'duration_member',theta,random,mask)
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);rows=np.arange(n);state=original.BatchEpisodes(n);q=np.zeros((n,6));counts=np.zeros((n,6));previous=np.full(n,-1,dtype=int);previous_reward=np.zeros(n);parity=np.zeros((n,2),dtype=bool)
    initial=np.array(INITIAL);alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']]);beta=math.exp(p['log_beta']);choices=np.empty((n,200),dtype=np.int8);outcomes=np.empty((n,200),dtype=np.int16);rt=np.zeros((n,200));available=np.zeros((n,200),dtype=bool)
    masks=np.zeros((n,200,3),dtype=np.int8);runs=np.zeros_like(masks);ages=np.zeros((n,200,3),dtype=np.int16);members=np.zeros((n,200,3,6),dtype=np.int8)
    for i in range(200):
        if i>=50:parity[:,0]^=random['blue'][:,i]<1/16;parity[:,1]^=random['red'][:,i]<1/4
        logits=beta*q;novelty=1/np.sqrt(1+counts);novelty-=novelty.mean(axis=1)[:,None];logits+=p['exploration']*novelty
        valid=previous>=0;logits[rows[valid],previous[valid]]+=p['repetition'];logits[rows[valid],previous[valid]]+=p['reward_repetition']*previous_reward[valid]/2
        masks[:,i]=state.base.masks;runs[:,i]=state.base.runs;ages[:,i]=state.ages;members[:,i]=state.members;logits+=original.shift(state,'duration_member',theta)
        prob=np.exp(logits-logits.max(axis=1)[:,None]);prob/=prob.sum(axis=1)[:,None];prob=policy.mixture(prob,anchor,weight);selected=np.sum(random['choice'][:,i,None]>=np.cumsum(prob,axis=1),axis=1).clip(0,5)
        missed=random['omission'][:,i]<original.original.original.head.probabilities(a,b,i+1);colour=(selected>=3).astype(int);swapped=parity[rows,colour];p0=initial[selected,np.where(swapped,1,0)];p1=initial[selected,np.where(swapped,0,1)]
        u=random['outcome'][rows,i,selected];magnitude=np.where(selected>=3,200,100);gain=np.where(u<p0,magnitude,np.where(u<p0+p1,0,-magnitude));gain[missed]=-200
        entropy=-np.sum(prob*np.log(prob),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5);eligible=(~missed)&bool(mask[i]);available[:,i]=eligible;rt[eligible,i]=1000*np.exp(mu[eligible]+math.exp(p['log_rt_scale'])*random['rt'][eligible,i])
        choices[:,i]=np.where(missed,-1,selected);outcomes[:,i]=gain;valid=~missed;delta=gain[valid]/100-q[rows[valid],selected[valid]];q[rows[valid],selected[valid]]+=np.where(delta>=0,alpha[0],alpha[1])*delta
        counts*=model.SETTINGS['count_retention'];counts[rows[valid],selected[valid]]+=1;previous=np.where(missed,-1,selected);previous_reward=np.where(missed,0,gain/100);state.observe(i+1,selected,gain,valid)
    return {'choices':choices,'outcomes':outcomes,'response_ms':rt,'rt_available':available,'set_masks':masks,'streaks':runs,'episode_age':ages,'member_runs':members}


def scalar(model,p,a,b,theta,anchor,weight,seed,mask):
    from socratic_prototype.simulation import Environment,uniform,select
    actor=model.Filter('H',p,model.GLOBAL_DEFAULT);episodes=policy.member.Episodes();env=Environment('MAB','full',seed);rows=[];states=[]
    for index in range(1,201):
        event=env.evaluation('set_duration',index);pred=actor.predict(index);s=episodes.predict(index);states.append(s);extra=policy.member.features([s],'duration_member')[0]@np.asarray(theta);base=pred['choices'][0]
        if np.any(extra):z=np.log(base)+extra;prob=np.exp(z-z.max());prob/=prob.sum()
        else:prob=base.copy()
        prob=policy.mixture(prob,anchor,weight)
        missed=uniform(seed,'dynamic-omission',index)<original.original.original.head.probabilities(a,b,index);choice='NO_RESPONSE' if missed else select(dict(zip(model.ARMS,prob)),uniform(seed,'dynamic-choice',index));rt=None
        if not missed and mask[index-1]:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',index)));entropy=-float(prob@np.log(prob))/math.log(6);rt=1000*math.exp(p['rt_location']+p['rt_conflict']*(entropy-.5)+math.exp(p['log_rt_scale'])*NormalDist().inv_cdf(u))
        feedback=env.outcome(event,choice);row={'index':index,'choice':choice,'timed_out':bool(missed),'choice_eligible':not missed,'model_eligible':not missed,'outcome':float(feedback['outcome']),'response_ms':rt,'score_after':feedback['score_after']}
        episodes.observe(row,model.ARMS);actor.observe(row);rows.append(row)
    return rows,states


def checks(model,p,a,b,theta,anchor,weight,random,mask,arrays):
    maximum=0.;indices=sorted({0,min(1,len(random['seeds'])-1),min(63,len(random['seeds'])-1),len(random['seeds'])-1})
    for r in indices:
        rows,states=scalar(model,p,a,b,theta,anchor,weight,random['seeds'][r],mask)
        policy.require(np.array_equal([-1 if v['timed_out'] else model.ARMS.index(v['choice']) for v in rows],arrays['choices'][r]),'Scalar/batch duration choices differ')
        policy.require(np.array_equal([v['outcome'] for v in rows],arrays['outcomes'][r]),'Scalar/batch duration rewards differ');policy.require(np.array_equal([v['response_ms'] is not None for v in rows],arrays['rt_available'][r]),'Scalar/batch duration timing mask differs')
        for field,key in (('masks','set_masks'),('runs','streaks'),('ages','episode_age'),('member_runs','member_runs')):policy.require(np.array_equal([s[field] for s in states],arrays[key][r]),'Scalar/batch episode state differs: '+field)
        rt=np.array([v['response_ms'] or 0. for v in rows]);maximum=max(maximum,float(np.max(np.abs(rt-arrays['response_ms'][r])/np.maximum(1.,np.abs(rt)))))
    policy.require(maximum<1e-11,'Scalar/batch duration RT differs');return {'full_scalar_paths':len(indices),'maximum_relative_RT_error':maximum}
