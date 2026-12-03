"""Recent unordered choice sets, episode reward runs and pooled residual policies."""
import math
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
import mab_joint_refit as original

VARIANTS=('H','set_only','last_outcome','streak')
EVENTS=('success1','success2','success3plus','failure1','failure2','failure3plus')


def require(ok,message):
    if not ok:raise ValueError(message)


def names(variant):
    require(variant in VARIANTS,'Unknown set policy')
    if variant=='H':return ()
    return tuple(f'set{k}' for k in (1,2,3))+tuple(f'set{k}_{event}' for k in (1,2,3) for event in (() if variant=='set_only' else ('success','failure') if variant=='last_outcome' else EVENTS))


class Sets:
    def __init__(self):self.history=[];self.masks=[0,0,0];self.runs=[0,0,0];self.index=0

    def predict(self,index):
        require(index==self.index+1,'Set state must predict next trial')
        return {'index':index,'masks':list(self.masks),'runs':list(self.runs)}

    def observe(self,row,arms):
        require(row['index']==self.index+1,'Out-of-order set feedback');self.index=row['index']
        valid=not row['timed_out'] and row['choice_eligible'] and row['model_eligible'] and row['choice'] in arms
        if not valid:self.history=[];self.masks=[0,0,0];self.runs=[0,0,0];return
        self.history.append((row['index'],arms.index(row['choice'])));self.history=[v for v in self.history if v[0]>=row['index']+1-20]
        recent=[]
        for _,a in reversed(self.history):
            if a not in recent:recent.append(a)
        masks=[sum(1<<a for a in recent[:k]) if len(recent)>=k else 0 for k in (1,2,3)];sign=int(np.sign(row['outcome']));runs=[]
        for old,new,run in zip(self.masks,masks,self.runs):
            runs.append(0 if not new or not sign else sign*(min(3,abs(run)+1) if new==old and int(np.sign(run))==sign else 1))
        self.masks,self.runs=masks,runs


def features(states,variant):
    x=np.zeros((len(states),6,len(names(variant))))
    if variant=='H':return x
    width=0 if variant=='set_only' else 2 if variant=='last_outcome' else 6
    for i,state in enumerate(states):
        for k,(mask,run) in enumerate(zip(state['masks'],state['runs'])):
            member=np.array([bool(mask&(1<<a)) for a in range(6)],dtype=float);x[i,:,k]=member
            if width and run:
                event=(0 if run>0 else 1) if width==2 else (abs(run)-1+(0 if run>0 else 3))
                x[i,:,3+k*width+event]=member
    return x


def states(model,history):
    state=Sets();out=[]
    for row in model.canonical(history):out.append(state.predict(row['index']));state.observe(row,model.ARMS)
    return out


def design(model,history,cutoff,p,variant):
    rows=model.canonical(history[:cutoff]);data=original.design(model,rows,cutoff);r=original.evaluate(model,np.array([p[k] for k in model.names('H')]),data)
    sequence=states(model,rows)
    return {'x':features(sequence,variant),'base':r['probabilities'],'actions':data['actions'],'eligible':data['eligible'],'states':sequence}


def probabilities(data,theta):
    if not len(theta) or not np.any(theta):return data['base'].copy()
    z=np.log(data['base'])+data['x']@theta;return np.exp(z-logsumexp(z,axis=1)[:,None])


def objective(theta,x,offsets,actions,prior,sd):
    z=offsets+x@theta;logp=z-logsumexp(z,axis=1)[:,None];p=np.exp(logp);rows=np.arange(len(actions));error=p.copy();error[rows,actions]-=1
    delta=(theta-prior)/sd
    return -float(logp[rows,actions].sum())+.5*float(delta@delta),np.sum(x*error[:,:,None],axis=(0,1))+delta/sd


def hessian(theta,x,offsets,sd):
    z=offsets+x@theta;p=np.exp(z-logsumexp(z,axis=1)[:,None]);weighted=(x*np.sqrt(p)[:,:,None]).reshape(-1,len(theta));expected=np.sum(x*p[:,:,None],axis=1)
    return weighted.T@weighted-expected.T@expected+np.eye(len(theta))/sd**2


def fit(x,base,actions,eligible,prior,sd):
    prior=np.array(prior,dtype=float);x=x[eligible];offset=np.log(base[eligible]);y=actions[eligible];bounds=[(-3.,3.)]*len(prior)
    def run(start,budget):return minimize(objective,start,args=(x,offset,y,prior,sd),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':budget,'ftol':1e-13 if budget==1000 else 1e-15,'gtol':1e-7,'maxls':50})
    def projected(theta):
        g=objective(theta,x,offset,y,prior,sd)[1].copy()
        for j,(lo,hi) in enumerate(bounds):
            if theta[j]<=lo+1e-7 and g[j]>0 or theta[j]>=hi-1e-7 and g[j]<0:g[j]=0.
        return float(np.max(np.abs(g)))
    result=run(prior,1000);rescue=not result.success or projected(result.x)>1e-5
    if rescue:result=run(result.x if np.isfinite(result.fun) else prior,3000)
    theta=result.x.copy();polish_steps=0
    for iteration in range(50):
        if projected(theta)<=1e-5:break
        value,g=objective(theta,x,offset,y,prior,sd);free=np.array([not (v<=-3+1e-7 and d>0 or v>=3-1e-7 and d<0) for v,d in zip(theta,g)])
        direction=np.zeros(len(theta));H=hessian(theta,x,offset,sd);direction[free]=-np.linalg.solve(H[np.ix_(free,free)],g[free]);accepted=False
        for candidate_direction in (direction,-g):
            rate=1.
            for step in range(50):
                candidate=np.clip(theta+rate*candidate_direction,-3,3);delta=candidate-theta;trial,_=objective(candidate,x,offset,y,prior,sd)
                slack=64*np.finfo(float).eps*max(1.,abs(value))
                if float(g@delta)<0 and trial<=value+1e-4*float(g@delta)+slack:theta=candidate;accepted=True;break
                rate*=.5
            if accepted:break
        if not accepted:break
        polish_steps+=1
    value,_=objective(theta,x,offset,y,prior,sd);require(math.isfinite(value) and projected(theta)<=1e-5,'Set-policy convex optimisation did not converge: '+str(projected(theta))+' '+str(result.message))
    return {'coefficients':theta.tolist(),'prior':prior.tolist(),'prior_SD':sd,'objective':value,'projected_gradient_max':projected(theta),'converged':True,
        'numerical_rescue':rescue,'newton_polish_steps':polish_steps,'optimizer_message':str(result.message),'iterations':int(result.nit),'choices':len(y),
        'active_columns':np.any(x!=0,axis=(0,1)).tolist(),'bound_indices':[j for j,v in enumerate(theta) if abs(v)>3-1e-5]}


def table(variant,theta):
    result=np.zeros((3,7))
    if variant=='H':return result
    width=0 if variant=='set_only' else 2 if variant=='last_outcome' else 6
    for k in range(3):
        result[k,:]=theta[k]
        for event in range(1,7):
            if width:result[k,event]+=theta[3+k*width+((0 if event<=3 else 1) if width==2 else event-1)]
    return result


def scalar_trace(model,history,p,variant,theta):
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);sets=Sets();trace=[];lookup=table(variant,theta)
    for row in model.canonical(history):
        pred=state.predict(row['index']);s=sets.predict(row['index']);shift=np.zeros(6)
        for k,(mask,run) in enumerate(zip(s['masks'],s['runs'])):
            event=0 if run==0 else abs(run)+(0 if run>0 else 3)
            for a in range(6):
                if mask&(1<<a):shift[a]+=lookup[k,event]
        base=pred['choices'][0]
        if np.any(shift):z=np.log(base)+shift;prob=np.exp(z-z.max());prob/=prob.sum()
        else:prob=base.copy()
        trace.append({**s,'probabilities':prob.tolist(),'rt_location':p['rt_location']+p['rt_conflict']*(-float(prob@np.log(prob))/math.log(6)-.5)})
        sets.observe(row,model.ARMS);state.observe(row)
    return trace
