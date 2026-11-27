"""Joint MAB choice/status/recorded-RT model, with three optional mechanisms.

S: feedback-derived adaptation of dual RW learning rates.
O: persistent two-state lapse/omission/RT observation model.
H: reward-independent repetition, reward modulation and count-based exploration.

All state updates use observed prefixes. True simulator reversals, profile labels
and contemporaneous RT never enter a pre-choice prediction. This module is a
research actor, deliberately separate from the legacy assistance actor interface:
correlated state/choice/omission/timing draws must be sampled jointly.
"""
import math

import numpy as np
from scipy.special import expit, logsumexp

from ..tasks.mab import ARMS

VERSION = 'mab-dynamic-reconstruction-1.0'
VARIANTS = ('M0','S','O','H','SO','SH','OH','SOH')
COMMON = ('alpha_plus_logit','alpha_minus_logit','log_beta','omission_logit',
          'rt_location','log_rt_scale','rt_conflict')
EXTENSIONS = {'S':('adaptation_gain',), 'O':('onset_logit','recovery_logit'),
              'H':('repetition','reward_repetition','exploration')}
GLOBAL_NAMES = ('log_omission_shift','lapse_logit','rt_shift','onset_time_slope')
GLOBAL_DEFAULT = {'log_omission_shift':math.log(1.5),'lapse_logit':math.log(.3/.7),
                  'rt_shift':0.,'onset_time_slope':0.}
GLOBAL_SCALES = {'log_omission_shift':.7,'lapse_logit':1.,'rt_shift':.5,'onset_time_slope':1.}
BOUNDS = {'alpha_plus_logit':(-6.9,6.9),'alpha_minus_logit':(-6.9,6.9),'log_beta':(math.log(.01),math.log(30)),
          'omission_logit':(-10,-.05),'rt_location':(-4,2),'log_rt_scale':(math.log(.1),math.log(2)),
          'rt_conflict':(-2,2),'adaptation_gain':(-4,4),'onset_logit':(-8,0),'recovery_logit':(-5,2),
          'repetition':(-5,5),'reward_repetition':(-5,5),'exploration':(-6,6),
          'log_omission_shift':(math.log(.1),math.log(8)),'lapse_logit':(-4,2),
          'rt_shift':(-1.5,1.5),'onset_time_slope':(-4,4)}
PRIOR_SCALES = {'alpha_plus_logit':1.5,'alpha_minus_logit':1.5,'log_beta':1.2,'omission_logit':1.,
                'rt_location':.6,'log_rt_scale':.4,'rt_conflict':.5,'adaptation_gain':1.,
                'onset_logit':1.,'recovery_logit':1.,'repetition':1.,'reward_repetition':1.,'exploration':1.}
SETTINGS = {'reward_scale':100.,'surprise_decay':.2,'surprise_floor':.25,
            'count_retention':.98,'session_trials':200,
            'timing_model':'lognormal recorded RT conditional on response; missing RT marginalized',
            'omission_model':'separate response-status emission; recorded RT does not create another timeout',
            'attention_encoding':'attention changes observation/action emissions; every eligible reward updates Q',
            'uncertainty_proxy':'1/sqrt(1+discounted observed choice count); not an exact posterior uncertainty'}


def require(ok,message):
    if not ok:raise ValueError(message)


def mechanisms(variant):
    require(variant in VARIANTS,'Unknown dynamic MAB variant')
    return set() if variant=='M0' else set(variant)


def names(variant):
    active=mechanisms(variant)
    return COMMON+tuple(n for key in ('S','O','H') if key in active for n in EXTENSIONS[key])


def logit(p):return math.log(p/(1-p))


def default_prior(histories):
    """Common prior learned only from the supplied fitting prefix, never scores."""
    rows=[row for h in histories for row in h]
    require(rows,'Empty population fitting prefix')
    rt=[math.log(row['response_ms']/1000.) for row in rows if not row['timed_out'] and row.get('response_ms') is not None]
    mu=float(np.mean(rt)) if rt else 0.;sd=max(.2,min(1.5,float(np.std(rt)))) if rt else .5
    omission=(sum(row['timed_out'] for row in rows)+.5)/(len(rows)+1)
    values={'alpha_plus_logit':logit(.4),'alpha_minus_logit':logit(.3),'log_beta':math.log(2),
            'omission_logit':logit(omission),'rt_location':mu,'log_rt_scale':math.log(sd),
            'rt_conflict':0.,'adaptation_gain':0.,'onset_logit':logit(.02),'recovery_logit':logit(.2),
            'repetition':0.,'reward_repetition':0.,'exploration':0.}
    return {k:float(np.clip(v,*BOUNDS[k])) for k,v in values.items()}


def canonical(history):
    """Explicit projection prevents profile/future/latent fields becoming inputs."""
    result=[]
    for i,row in enumerate(history,1):
        require(row['index']==i,'MAB observations must be consecutive from trial one')
        choice=row.get('choice');miss=bool(row['timed_out']);rt=row.get('response_ms')
        require(choice in (*ARMS,'NO_RESPONSE',None),'Invalid MAB choice')
        require(not miss or choice in ('NO_RESPONSE',None),'Timeout with a valid choice')
        require(row['outcome'] in (-200,-100,0,100,200),'Observed reward is outside the MAB task support')
        if rt is not None:require(math.isfinite(rt) and rt>0,'Recorded RT must be positive or missing')
        result.append({'index':i,'choice':choice,'timed_out':miss,'response_ms':None if miss else rt,
                       'choice_eligible':bool(row.get('choice_eligible',choice in ARMS)),
                       'model_eligible':bool(row.get('model_eligible',choice in ARMS)),
                       'outcome':float(row['outcome'])})
    return result


class Filter:
    """Deterministic learning state and exact forward attention-state filter.

    Optional forward sensitivities give the joint likelihood gradient without
    approximating the latent state sequence or conditioning on future data.
    """
    def __init__(self,variant,parameters,global_parameters=None,gradient=False):
        self.variant=variant;self.active=mechanisms(variant);self.parameter_names=names(variant)
        require(set(parameters)==set(self.parameter_names),'Dynamic actor parameter schema differs')
        self.p={k:float(parameters[k]) for k in self.parameter_names}
        self.g=dict(GLOBAL_DEFAULT if global_parameters is None else global_parameters)
        require(set(self.g)==set(GLOBAL_NAMES),'Population attention schema differs')
        for k,v in {**self.p,**self.g}.items():require(math.isfinite(v) and BOUNDS[k][0]<=v<=BOUNDS[k][1],f'Parameter outside bounds: {k}')
        self.derivative_names=(*self.parameter_names,*GLOBAL_NAMES) if gradient else ()
        self.d=len(self.derivative_names);self.eye={k:np.eye(self.d)[i] for i,k in enumerate(self.derivative_names)}
        self.zero=np.zeros(self.d);self.q=np.zeros(6);self.dq=np.zeros((6,self.d))
        self.mean_pe=np.zeros(6);self.second_pe=np.zeros(6);self.dm=np.zeros((6,self.d));self.ds=np.zeros((6,self.d))
        self.counts=np.zeros(6);self.previous=None;self.previous_reward=0.;self.index=0
        self.posterior=np.array([1.,0.]);self.dposterior=np.zeros((2,self.d));self.cache=None

    def value(self,k):return self.p.get(k,self.g.get(k,0.)),self.eye.get(k,self.zero)

    def transition(self,index):
        x=(index-1)/(SETTINGS['session_trials']-1)-.5
        onset,don=self.value('onset_logit');fat,dfat=self.value('onset_time_slope');rec,drec=self.value('recovery_logit')
        p=float(expit(onset+fat*x));dp=p*(1-p)*(don+x*dfat)
        r=float(expit(rec));dr=r*(1-r)*drec
        return p,r,dp,dr

    def predict(self,index):
        require(index==self.index+1,'Only next-prefix predictions are supported')
        if self.cache is not None:return self.cache
        beta,dbeta=self.value('log_beta');beta=math.exp(beta);dbeta=beta*dbeta
        logits=beta*self.q;dlogits=beta*self.dq+self.q[:,None]*dbeta
        if 'H' in self.active:
            novelty=1/np.sqrt(1+self.counts);novelty-=novelty.mean()
            for key,feature in [('exploration',novelty),('repetition',np.eye(6)[self.previous] if self.previous is not None else np.zeros(6)),
                                ('reward_repetition',(np.eye(6)[self.previous]*self.previous_reward/2) if self.previous is not None else np.zeros(6))]:
                v,dv=self.value(key);logits+=v*feature;dlogits+=feature[:,None]*dv
        base=np.exp(logits-logits.max());base/=base.sum()
        db=base[:,None]*(dlogits-(base[:,None]*dlogits).sum(axis=0))
        entropy=-float(np.dot(base,np.log(base)))/math.log(6)
        dh=-(db*(np.log(base)+1)[:,None]).sum(axis=0)/math.log(6)
        if 'O' in self.active:
            on,rec,don,drec=self.transition(index)
            if self.index==0:
                p=on/(on+rec);dp=(don*rec-on*drec)/(on+rec)**2
            else:
                p=self.posterior[0]*on+self.posterior[1]*(1-rec)
                dp=self.dposterior[0]*on+self.posterior[0]*don+self.dposterior[1]*(1-rec)-self.posterior[1]*drec
            prior=np.array([1-p,p]);dprior=np.array([-dp,dp])
            e,de=self.value('lapse_logit');e=float(expit(e));de=e*(1-e)*de
            choices=np.array([base,(1-e)*base+e/6]);dc=np.array([db,(1-e)*db+(1/6-base)[:,None]*de])
            shift,ds=self.value('log_omission_shift');shift=math.exp(shift);ds=shift*ds
        else:
            prior=np.array([1.,0.]);dprior=np.zeros((2,self.d));choices=np.array([base,base]);dc=np.array([db,db]);shift=0.;ds=self.zero
        o,do=self.value('omission_logit');om=expit(np.array([o,o+shift]));dom=om[:,None]*(1-om)[:,None]*np.array([do,do+ds])
        mu,dmu=self.value('rt_location');conf,dconf=self.value('rt_conflict');rs,drs=self.value('rt_shift')
        mus=np.array([mu+conf*(entropy-.5),mu+conf*(entropy-.5)+(rs if 'O' in self.active else 0.)])
        dm=dmu+(entropy-.5)*dconf+conf*dh;dmus=np.array([dm,dm+(drs if 'O' in self.active else self.zero)])
        ls,dls=self.value('log_rt_scale');sigma=math.exp(ls)
        response=prior*(1-om);response_mass=float(response.sum())
        conditional=(response[:,None]*choices).sum(axis=0)/response_mass
        self.cache={'index':index,'prior':prior,'dprior':dprior,'choices':choices,'dchoices':dc,'omissions':om,'domissions':dom,
                    'rt_locations':mus,'drt_locations':dmus,'rt_scale':sigma,'dlog_rt_scale':dls,
                    'conditional_choices':conditional,'omission_probability':1-response_mass,'entropy':entropy}
        return self.cache

    def observe(self,row):
        pred=self.predict(row['index']);pi=pred['prior'];dpi=pred['dprior'];om=pred['omissions'];dom=pred['domissions']
        positive=pi>0
        logpi=np.full(2,-np.inf);logpi[positive]=np.log(pi[positive]);dlpi=np.zeros((2,self.d));dlpi[positive]=dpi[positive]/pi[positive,None]
        if row['timed_out']:
            logw=logpi+np.log(om);dlw=dlpi+dom/om[:,None]
            joint=float(logsumexp(logw));components={'omission_nll':-joint,'choice_nll':0.,'rt_nll':0.}
        else:
            logw=logpi+np.log1p(-om);dlw=dlpi-dom/(1-om)[:,None]
            response=float(logsumexp(logw));choice_mass=response
            if row['choice_eligible'] and row['choice'] in ARMS:
                a=ARMS.index(row['choice']);p=pred['choices'][:,a];dp=pred['dchoices'][:,a]
                logw=logw+np.log(p);dlw=dlw+dp/p[:,None];choice_mass=float(logsumexp(logw))
            if row['response_ms'] is not None:
                x=math.log(row['response_ms']/1000.);mu=pred['rt_locations'];sigma=pred['rt_scale'];res=x-mu
                logw=logw-x-math.log(sigma)-.5*math.log(2*math.pi)-.5*(res/sigma)**2
                dlw=dlw+res[:,None]/sigma**2*pred['drt_locations']+((res/sigma)**2-1)[:,None]*pred['dlog_rt_scale']
            joint=float(logsumexp(logw));components={'omission_nll':-response,'choice_nll':response-choice_mass,'rt_nll':choice_mass-joint}
        posterior=np.exp(logw-joint);gradient=(posterior[:,None]*dlw).sum(axis=0)
        self.posterior=posterior;self.dposterior=posterior[:,None]*(dlw-gradient)
        self.counts*=SETTINGS['count_retention']
        if not row['timed_out'] and row['model_eligible'] and row['choice'] in ARMS:
            a=ARMS.index(row['choice']);delta=row['outcome']/100-self.q[a];ddelta=-self.dq[a]
            key='alpha_plus_logit' if delta>=0 else 'alpha_minus_logit';value,dvalue=self.value(key)
            if 'S' in self.active:
                m=self.mean_pe[a];ss=self.second_pe[a];floor=SETTINGS['surprise_floor'];eps=1e-12
                numer=math.sqrt(m*m+eps)-math.sqrt(eps);den=math.sqrt(ss+floor);evidence=numer/den
                de=(m/math.sqrt(m*m+eps)*self.dm[a])/den-.5*numer/(ss+floor)**1.5*self.ds[a]
                g,dg=self.value('adaptation_gain');value+=g*evidence;dvalue=dvalue+evidence*dg+g*de
            alpha=float(expit(value));da=alpha*(1-alpha)*dvalue
            self.q[a]+=alpha*delta;self.dq[a]+=da*delta+alpha*ddelta
            lam=SETTINGS['surprise_decay'];self.mean_pe[a]=(1-lam)*self.mean_pe[a]+lam*delta
            self.dm[a]=(1-lam)*self.dm[a]+lam*ddelta
            self.second_pe[a]=(1-lam)*self.second_pe[a]+lam*delta*delta
            self.ds[a]=(1-lam)*self.ds[a]+2*lam*delta*ddelta
        if not row['timed_out'] and row['choice_eligible'] and row['choice'] in ARMS:
            a=ARMS.index(row['choice']);self.counts[a]+=1;self.previous=a;self.previous_reward=row['outcome']/100
        else:self.previous=None;self.previous_reward=0.
        self.index=row['index'];self.cache=None
        return -joint,-gradient,components


def likelihood(history,variant,parameters,population=None,gradient=False,cutoff=0,trace=False):
    rows=canonical(history);state=Filter(variant,parameters,population,gradient)
    total=0.;derivative=np.zeros(state.d);components=dict(choice_nll=0.,omission_nll=0.,rt_nll=0.)
    counts=dict(trials=0,choices=0,omissions=0,response_times=0);predictions=[]
    for row in rows:
        pred=state.predict(row['index'])
        if trace:predictions.append({'index':row['index'],'attention_prior':pred['prior'].tolist(),
                                   'choices':dict(zip(ARMS,map(float,pred['conditional_choices']))),
                                   'omission_probability':pred['omission_probability']})
        value,grad,parts=state.observe(row)
        if row['index']>cutoff:
            total+=value;derivative+=grad
            for key in parts:components[key]+=parts[key]
            counts['trials']+=1;counts['omissions']+=row['timed_out']
            counts['choices']+=not row['timed_out'] and row['choice_eligible'] and row['choice'] in ARMS
            counts['response_times']+=not row['timed_out'] and row['response_ms'] is not None
    require(math.isfinite(total) and np.all(np.isfinite(derivative)),'Nonfinite joint likelihood')
    return {'joint_nll':total,'gradient':derivative,'components':components,'counts':counts,'predictions':predictions}


def fit(history,variant,prior,population=None,starts=3,maxiter=250,seed=0,initial=None):
    from scipy.optimize import minimize
    keys=names(variant);means=np.array([prior[k] for k in keys]);scales=np.array([PRIOR_SCALES[k] for k in keys]);rng=np.random.default_rng(seed)
    bounds=[BOUNDS[k] for k in keys]
    candidates=[means if initial is None else np.array([initial[k] for k in keys])]
    candidates.extend(np.clip(means+rng.normal(0,.35,len(keys)),*[np.array(x) for x in zip(*bounds)]) for _ in range(starts-1))
    require(starts>=1,'At least one optimizer start required')
    def objective(x):
        result=likelihood(history,variant,dict(zip(keys,x)),population,True)
        error=(x-means)/scales
        return result['joint_nll']+.5*float(error@error),result['gradient'][:len(keys)]+error/scales
    results=[]
    for start in candidates:
        res=minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-5,'maxls':30})
        results.append(res)
    converged=[r for r in results if r.success and math.isfinite(r.fun)]
    best=min(converged or results,key=lambda r:r.fun)
    params=dict(zip(keys,map(float,best.x)));scored=likelihood(history,variant,params,population)
    return {'parameters':params,'converged':bool(converged),'objective':float(best.fun),
            'joint_nll':scored['joint_nll'],'components':scored['components'],'counts':scored['counts'],
            'iterations':int(best.nit),'gradient_max':float(np.max(np.abs(best.jac))),
            'starts':starts,'converged_starts':len(converged),'optimizer_messages':[str(r.message) for r in results],
            'boundary_parameters':[k for k,x,(lo,hi) in zip(keys,best.x,bounds) if min(x-lo,hi-x)<1e-4*(hi-lo)]}


def fit_population_attention(histories,variant,parameters,initial=None,maxiter=100):
    """Population parameters share information without using profile labels."""
    from scipy.optimize import minimize
    if 'O' not in mechanisms(variant):return dict(GLOBAL_DEFAULT),{'enabled':False,'converged':True}
    means=np.array([GLOBAL_DEFAULT[k] for k in GLOBAL_NAMES]);scales=np.array([GLOBAL_SCALES[k] for k in GLOBAL_NAMES])
    start=np.array([(initial or GLOBAL_DEFAULT)[k] for k in GLOBAL_NAMES])
    def objective(x):
        pop=dict(zip(GLOBAL_NAMES,x));error=(x-means)/scales;loss=.5*float(error@error);grad=error/scales
        for history,params in zip(histories,parameters):
            r=likelihood(history,variant,params,pop,True);loss+=r['joint_nll'];grad+=r['gradient'][-len(GLOBAL_NAMES):]
        return loss,grad
    result=minimize(objective,start,jac=True,bounds=[BOUNDS[k] for k in GLOBAL_NAMES],method='L-BFGS-B',
                    options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-5,'maxls':30})
    return dict(zip(GLOBAL_NAMES,map(float,result.x))),{'enabled':True,'converged':bool(result.success),'objective':float(result.fun),
                                                      'iterations':int(result.nit),'message':str(result.message)}


def pooled_prior(parameters,base,variant):
    """Exact coordinate update of shared Gaussian prior locations, fixed scales.

    Population location prior has the same scale as each individual prior, so
    it supplies one pseudo-observation at the prespecified initial location.
    """
    return {**base,**{k:float((sum(p[k] for p in parameters)+base[k])/(len(parameters)+1)) for k in names(variant)}}


def simulate(variant,parameters,population,seed,rt_mask=None,trials=200):
    """Joint latent-state/response/choice/RT draws on the public task protocol."""
    from statistics import NormalDist
    from ..simulation import Environment,uniform,select
    require(trials==200,'Dynamic reconstruction uses the full 200-choice MAB protocol')
    state=Filter(variant,parameters,population);env=Environment('MAB','full',seed);history=[];latent=[];z=0
    for i in range(1,trials+1):
        ev=env.evaluation('dynamic_reconstruction',i);p=state.predict(i)
        if 'O' in state.active:
            if i==1:z=int(uniform(seed,'dynamic-attention-initial',i)<p['prior'][1])
            else:
                onset,recovery,_,_=state.transition(i)
                z=int(uniform(seed,'dynamic-attention-transition',i)<(onset if z==0 else 1-recovery))
        missed=bool(uniform(seed,'dynamic-omission',i)<p['omissions'][z])
        choice='NO_RESPONSE' if missed else select(dict(zip(ARMS,p['choices'][z])),uniform(seed,'dynamic-choice',i))
        rt=None
        if not missed:
            u=max(1e-12,min(1-1e-12,uniform(seed,'dynamic-recorded-rt',i)))
            rt=1000*math.exp(p['rt_locations'][z]+p['rt_scale']*NormalDist().inv_cdf(u))
        feedback=env.outcome(ev,choice)
        row={'index':i,'trial_id':ev['trial_id'],'choice':choice,'timed_out':missed,
             'choice_eligible':not missed,'model_eligible':not missed,'outcome':feedback['outcome'],'score_after':feedback['score_after'],
             'response_ms':rt if rt_mask is None or rt_mask[i-1] else None}
        state.observe(row);history.append(row);latent.append(z)
    return history,{'attention_states':latent,'scope':'research-only latent states; never predictors or assistant inputs'}
