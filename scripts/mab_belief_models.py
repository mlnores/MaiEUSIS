"""Past-feedback learned emissions and option/colour parity beliefs, no oracle."""
import math
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
import mab_joint_refit as original

VARIANTS=('H','arm_belief','colour_belief')
WEIGHT='belief_weight'


def require(ok,message):
    if not ok:raise ValueError(message)


class Belief:
    """One scalar actor; learned templates are frozen after stable trial 50."""
    def __init__(self,variant):
        require(variant in VARIANTS,'Unknown belief variant');self.variant=variant
        self.groups=np.arange(6) if variant=='arm_belief' else np.array([0,0,0,1,1,1])
        self.hazards=np.array([1/16]*3+[1/4]*3) if variant=='arm_belief' else np.array([1/16,1/4])
        self.counts=np.ones((6,3));self.posterior=np.zeros(len(self.hazards));self.index=0

    def predict(self,index):
        require(index==self.index+1,'Belief must predict the next trial')
        self.prior=self.posterior if index<=50 else self.hazards+(1-2*self.hazards)*self.posterior
        p=self.counts/self.counts.sum(axis=1)[:,None];b=self.prior[self.groups]
        value=((1-b)*p[:,0]+b*p[:,1]-p[:,2])*np.array([1.,1.,1.,2.,2.,2.])
        return value

    def observe(self,row,arms):
        self.predict(row['index']);self.posterior=self.prior.copy()
        valid=not row['timed_out'] and row['model_eligible'] and row['choice'] in arms
        if valid:
            a=arms.index(row['choice']);k=0 if row['outcome']>0 else 1 if row['outcome']==0 else 2
            if row['index']<=50:self.counts[a,k]+=1
            else:
                g=self.groups[a];p=self.counts[a]/self.counts[a].sum();l0=p[k];l1=p[[1,0,2][k]];b=self.prior[g]
                self.posterior[g]=b*l1/((1-b)*l0+b*l1)
        self.index=row['index']


def names(model,variant):return (*model.names('H'),*((WEIGHT,) if variant!='H' else ()))
def widths(model,variant):return np.array([1. if k==WEIGHT else model.PRIOR_SCALES[k] for k in names(model,variant)])
def limits(model,variant):return [(-4.,4.) if k==WEIGHT else model.BOUNDS[k] for k in names(model,variant)]


def design(model,history,cutoff,variant):
    rows=model.canonical(history[:cutoff]);data=original.design(model,rows,cutoff);state=Belief(variant);features=[]
    for row in rows:
        features.append(state.predict(row['index']));state.observe(row,model.ARMS)
    data['belief_values']=np.array(features) if variant!='H' else np.zeros((cutoff,6))
    data['learned_counts']=state.counts.tolist();data['belief_posterior']=state.posterior.tolist();return data


def evaluate(model,variant,theta,data):
    keys=names(model,variant);p=dict(zip(keys,theta));n=len(data['actions']);d=len(keys)
    q,dq=np.zeros(6),np.zeros((6,2));values=np.zeros((n,6));derivatives=np.zeros((n,6,2))
    alpha=expit([p['alpha_plus_logit'],p['alpha_minus_logit']])
    for i in range(n):
        values[i],derivatives[i]=q,dq
        if data['updates'][i]:
            a=data['actions'][i];delta=data['rewards'][i]-q[a];k=0 if delta>=0 else 1
            dq[a]*=1-alpha[k];dq[a,k]+=alpha[k]*(1-alpha[k])*delta;q[a]+=alpha[k]*delta
    beta=math.exp(p['log_beta']);logits=beta*values+data['features']@np.array([p[k] for k in ('repetition','reward_repetition','exploration')])
    dl=np.zeros((n,6,d));dl[:,:,:2]=beta*derivatives;dl[:,:,keys.index('log_beta')]=beta*values
    for j,key in enumerate(('repetition','reward_repetition','exploration')):dl[:,:,keys.index(key)]=data['features'][:,:,j]
    if WEIGHT in keys:logits+=p[WEIGHT]*data['belief_values'];dl[:,:,keys.index(WEIGHT)]=data['belief_values']
    logp=logits-logsumexp(logits,axis=1)[:,None];probabilities=np.exp(logp)
    dlogp=dl-np.sum(probabilities[:,:,None]*dl,axis=1)[:,None,:]
    eligible=np.flatnonzero(data['eligible']);chosen=data['actions'][eligible]
    choice=-float(logp[eligible,chosen].sum());gradient=-dlogp[eligible,chosen].sum(axis=0)
    entropy=-np.sum(probabilities*logp,axis=1)/math.log(6)
    dh=-np.sum(probabilities[:,:,None]*dlogp*(logp+1)[:,:,None],axis=1)/math.log(6)
    mu=p['rt_location']+p['rt_conflict']*(entropy-.5);dm=p['rt_conflict']*dh
    dm[:,keys.index('rt_location')]+=1;dm[:,keys.index('rt_conflict')]+=entropy-.5
    valid=data['timing'];x=data['log_rt'][valid];residual=mu[valid]-x;sigma=math.exp(p['log_rt_scale'])
    rt=float(np.sum(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*(residual/sigma)**2))
    gradient+=np.sum(residual[:,None]/sigma**2*dm[valid],axis=0);gradient[keys.index('log_rt_scale')]+=float(np.sum(1-(residual/sigma)**2))
    misses=int(data['missed'].sum());om=p['omission_logit'];omission=float(misses*np.logaddexp(0,-om)+(n-misses)*np.logaddexp(0,om))
    gradient[keys.index('omission_logit')]+=n*expit(om)-misses
    return {'joint_nll':choice+rt+omission,'components':{'choice_nll':choice,'rt_nll':rt,'omission_nll':omission},
        'gradient':gradient,'probabilities':probabilities,'rt_locations':mu}


def scalar_trace(model,history,variant,p):
    state=model.Filter('H',{k:p[k] for k in model.names('H')},model.GLOBAL_DEFAULT);belief=Belief(variant);trace=[]
    for row in model.canonical(history):
        pred=state.predict(row['index']);b=belief.predict(row['index']);base=pred['choices'][0]
        logits=np.log(base)+p.get(WEIGHT,0.)*b;logits-=logits.max();prob=np.exp(logits);prob/=prob.sum()
        entropy=-float(prob@np.log(prob))/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5)
        trace.append({'probabilities':prob.tolist(),'rt_location':mu,'belief_values':b.tolist()})
        state.observe(row);belief.observe(row,model.ARMS)
    return trace


def projection(model,history,variant,p):
    data=design(model,history,len(history),variant);r=evaluate(model,variant,np.array([p[k] for k in names(model,variant)]),data)
    scalar=scalar_trace(model,history,variant,p);prob=float(np.max(np.abs(r['probabilities']-[s['probabilities'] for s in scalar])))
    rt=float(np.max(np.abs(r['rt_locations']-[s['rt_location'] for s in scalar])))
    require(prob<1e-12 and rt<1e-12,'Scalar/batch belief policy differs')
    if variant=='H':original.check_reference(model,history,p,model.GLOBAL_DEFAULT,len(history))
    return {'maximum_probability_error':prob,'maximum_RT_location_error':rt}


def objective(theta,model,variant,data,means,sd):
    r=evaluate(model,variant,theta,data);delta=(theta-means)/sd
    return r['joint_nll']+.5*float(delta@delta),r['gradient']+delta/sd


def fit(model,history,variant,prior,source,seed):
    keys=names(model,variant);data=design(model,history,len(history),variant);means=np.array([prior[k] if k!=WEIGHT else 0. for k in keys]);sd=widths(model,variant);bounds=limits(model,variant)
    rng=np.random.default_rng(seed);perturb=rng.normal(0,.35,(2,len(model.names('H'))));extra=rng.normal(0,.35,2)
    starts=[np.array([source[k] if k!=WEIGHT else 0. for k in keys])]
    starts.extend(np.clip(means+np.r_[perturb[j],*([extra[j]] if variant!='H' else [])],*[np.array(v) for v in zip(*bounds)]) for j in range(2))
    def run(budget):return [minimize(objective,x,args=(model,variant,data,means,sd),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':budget,'ftol':1e-10,'gtol':1e-5,'maxls':30 if budget==500 else 60}) for x in starts]
    fits=run(500);good=[r for r in fits if r.success and math.isfinite(r.fun)];rescue=not good
    if rescue:fits+=run(2000);good=[r for r in fits if r.success and math.isfinite(r.fun)]
    require(bool(good),'No converged belief-model fit');best=min(good,key=lambda r:r.fun);p=dict(zip(keys,map(float,best.x)))
    value,gradient=objective(best.x,model,variant,data,means,sd);require(abs(value-best.fun)<1e-8,'Saved objective mismatch')
    projected=gradient.copy()
    for j,(lo,hi) in enumerate(bounds):
        if best.x[j]<=lo+1e-7 and gradient[j]>0 or best.x[j]>=hi-1e-7 and gradient[j]<0:projected[j]=0.
    return {'parameters':p,'objective':value,'converged':True,'converged_starts':len(good),'numerical_rescue':rescue,'iterations':int(best.nit),
        'projected_gradient_max':float(np.max(np.abs(projected))),'bound_parameters':[k for k,x,(lo,hi) in zip(keys,best.x,bounds) if min(x-lo,hi-x)<1e-4*(hi-lo)],
        'learned_counts':data['learned_counts'],'belief_posterior':data['belief_posterior'],'scalar_projection':projection(model,history,variant,p)}
