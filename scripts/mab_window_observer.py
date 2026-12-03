"""Past-only mismatch observation and a bounded two-gain reconstruction rule."""
from collections import deque
import math
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

VARIANTS=('baseline','observe_only','window_correction','always_correction')
BUFFER=20
MIN_RESPONSES=8
THRESHOLD=1.


def require(ok,message):
    if not ok:raise ValueError(message)


def period(index):return 'early' if 26<=index<=100 else 'late' if 151<=index<=175 else 'outside'


class Observer:
    """One actor, with no access to later trials or environment truth."""
    def __init__(self):self.buffer=deque(maxlen=BUFFER);self.index=0

    def predict(self,index):
        require(index==self.index+1,'Observer must predict next trial')
        n=sum(e['eligible'] for e in self.buffer);den=math.sqrt(max(1,n))
        choice=sum((e['choice'] for e in self.buffer),np.zeros(6))/den
        reward=sum((e['reward'] for e in self.buffer),np.zeros(6))/den;reward-=reward.mean()
        strength=float(np.linalg.norm(choice));flag=n>=MIN_RESPONSES and strength>=THRESHOLD
        return {'index':index,'period':period(index),'responses_in_buffer':n,'strength':strength,'flagged':flag,
            'features':np.stack([choice,reward],axis=1).tolist()}

    def observe(self,row,arms,probabilities,q):
        require(row['index']==self.index+1,'Out-of-order feedback')
        choice=np.zeros(6);reward=np.zeros(6);eligible=not row['timed_out'] and row['choice_eligible'] and row['choice'] in arms
        if eligible:choice=-np.asarray(probabilities).copy();choice[arms.index(row['choice'])]+=1
        if not row['timed_out'] and row['model_eligible'] and row['choice'] in arms:
            a=arms.index(row['choice']);reward[a]=row['outcome']/100-q[a]
        self.buffer.append({'eligible':bool(eligible),'choice':choice,'reward':reward});self.index=row['index']


def permitted(variant,record):
    require(variant in VARIANTS,'Unknown correction condition')
    return bool(record['flagged'] and (variant=='always_correction' or variant=='window_correction' and record['period']!='outside'))


def correct(base,record,gains,variant):
    active=permitted(variant,record);shift=np.tanh(np.asarray(record['features'])@np.asarray(gains)) if active else np.zeros(6)
    if not np.any(shift):return np.asarray(base).copy(),shift,False
    logp=np.log(base)+shift;logp-=logsumexp(logp);return np.exp(logp),shift,True


def trace(model,history,p,gains,variant):
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);observer=Observer();records=[]
    for row in model.canonical(history):
        pred=state.predict(row['index']);base=pred['choices'][0];record=observer.predict(row['index']);prob,shift,applied=correct(base,record,gains,variant)
        entropy=-float(prob@np.log(prob))/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5)
        records.append({**record,'baseline_probabilities':base.tolist(),'probabilities':prob.tolist(),'shift':shift.tolist(),'applied':applied,'rt_location':mu,
            'observed_choice':row['choice'],'observed_reward':row['outcome'],'timed_out':row['timed_out']})
        observer.observe(row,model.ARMS,base,state.q.copy());state.observe(row)
    return records


def training(model,histories,parameters,ids,cutoff):
    xs=[];offsets=[];actions=[]
    for who in ids:
        rows=model.canonical(histories[who][:cutoff]);records=trace(model,rows,parameters[who],[0.,0.],'observe_only')
        for row,record in zip(rows,records):
            if not row['timed_out'] and row['choice_eligible']:
                xs.append(np.asarray(record['features'])*float(record['flagged']));offsets.append(np.log(record['baseline_probabilities']));actions.append(model.ARMS.index(row['choice']))
    return np.array(xs),np.array(offsets),np.array(actions,dtype=int)


def apply_records(base_records,p,gains,variant):
    result=[]
    for r in base_records:
        prob,shift,applied=correct(r['baseline_probabilities'],r,gains,variant)
        entropy=-float(prob@np.log(prob))/math.log(6)
        result.append({**r,'probabilities':prob.tolist(),'shift':shift.tolist(),'applied':applied,'rt_location':p['rt_location']+p['rt_conflict']*(entropy-.5)})
    return result


def objective(gains,features,offsets,actions):
    shift=np.tanh(features@gains);z=offsets+shift;logp=z-logsumexp(z,axis=1)[:,None];p=np.exp(logp);rows=np.arange(len(actions))
    error=p.copy();error[rows,actions]-=1
    value=-float(logp[rows,actions].sum())+2*float(gains@gains)
    gradient=np.sum(error[:,:,None]*(1-shift**2)[:,:,None]*features,axis=(0,1))+4*gains
    return value,gradient


def fit(features,offsets,actions):
    def run(budget):return [minimize(objective,np.array(x),args=(features,offsets,actions),jac=True,method='L-BFGS-B',bounds=[(-2,2)]*2,
        options={'maxiter':budget,'ftol':1e-12,'gtol':1e-7,'maxls':50}) for x in ((0.,0.),(.25,-.25),(-.25,.25))]
    results=run(500);good=[r for r in results if r.success and math.isfinite(r.fun)];rescued=not good
    if rescued:results+=run(2000);good=[r for r in results if r.success and math.isfinite(r.fun)]
    require(bool(good),'No converged observer gain fit');best=min(good,key=lambda r:r.fun);value,gradient=objective(best.x,features,offsets,actions)
    return {'gains':best.x.tolist(),'objective':value,'gradient_max':float(np.max(np.abs(gradient))),'converged':True,'numerical_rescue':rescued,
        'choices':len(actions),'flagged_choices':int(np.sum(np.any(features!=0,axis=(1,2))))}
