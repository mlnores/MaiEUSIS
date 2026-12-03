"""Matched batch TBS sampler, projected against the frozen scalar simulator."""
import math
from functools import reduce
import numpy as np
from scipy.special import expit

_TABLE=None


def streams(model,prefix,repeats):
    from socratic_prototype.simulation import uniform
    seeds=[f'{prefix}:{r}' for r in range(repeats)];data={'seeds':seeds}
    for key in ('choice','omission','pair','safe','risky'):data[key]=np.empty((repeats,192))
    data['target']=np.empty((repeats,24),dtype=int)
    for r,seed in enumerate(seeds):
        for b in range(1,25):data['target'][r,b-1]=int(uniform(seed,'target',b)*len(model.RULES['targets']))
        for t in range(1,193):
            data['choice'][r,t-1]=uniform(seed,'choice',t);data['omission'][r,t-1]=uniform(seed,'omission',t)
            data['pair'][r,t-1]=int(uniform(seed,'pair',t)*len(model.PAIRS))
            for side in ('safe','risky'):data[side][r,t-1]=uniform(seed,'outcome',t,side)
    return data


def table(model):
    global _TABLE
    if _TABLE is not None:return _TABLE
    pairs=np.array(model.PAIRS);step=reduce(math.gcd,[int(v) for v in pairs[:,:,0].ravel()]);maximum=7*int(pairs[:,:,0].max())
    goals=np.empty((len(model.RULES['targets']),8,maximum//step+1,len(pairs)))
    for k,(target,multiplier) in enumerate(zip(model.RULES['targets'],model.RULES['multipliers'])):
        for remaining in range(1,9):
            for points in range(0,maximum+1,step):
                for j,pair in enumerate(model.PAIRS):
                    q=[model.action_value(points,target,multiplier,remaining,a,p) for a,p in pair];goals[k,remaining-1,points//step,j]=q[1]-q[0]
    _TABLE=(pairs,step,goals);return _TABLE


def simulate(model,parameters,random,omission):
    pairs,step,goals=table(model);n=len(random['seeds']);rows=np.arange(n)
    points=np.zeros(n,dtype=int);previous=np.full(n,-1,dtype=int);gain_before=np.zeros(n,dtype=int)
    choices=np.empty((n,192),dtype=np.int8);outcomes=np.empty((n,192),dtype=np.int16);scores=np.empty((n,24),dtype=np.float64)
    targets=np.array(model.RULES['targets'])[random['target']];mult=np.array(model.RULES['multipliers'])[random['target']]
    means=np.array(parameters['means']);scales=np.array(parameters['scales']);coef=np.array(parameters['coefficients'])
    for t in range(192):
        block=t//8;remaining=8-t%8
        if remaining==8:points[:]=0;previous[:]=-1;gain_before[:]=0
        target=targets[:,block];multiplier=mult[:,block];pair_idx=random['pair'][:,t].astype(int);pair=pairs[pair_idx]
        raw=np.c_[np.maximum(0,target-points)/remaining,np.full(n,remaining),np.full(n,float(remaining==1)),
            target/multiplier-points if remaining==1 else np.zeros(n),previous==1,previous>=0,gain_before>0,
            (pair[:,1,0]*pair[:,1,1]-pair[:,0,0]*pair[:,0,1])/100,pair[:,1,1]-pair[:,0,1],
            goals[random['target'][:,block],remaining-1,points//step,pair_idx],(previous==1)&(gain_before>0)]
        p=expit(parameters['intercept']+((raw-means)/scales)@coef);risky=random['choice'][:,t]>=1-p;missed=random['omission'][:,t]<omission
        side=risky.astype(int);selected=pairs[pair_idx,side];u=np.where(risky,random['risky'][:,t],random['safe'][:,t])
        gain=np.where((u<selected[:,1])&(~missed),selected[:,0],0).astype(int);points+=gain
        choices[:,t]=np.where(missed,-1,side);outcomes[:,t]=gain;previous=np.where(missed,-1,side);gain_before=gain
        if remaining==1:scores[:,block]=points*np.where(gain>0,multiplier,1)
    available=choices>=0
    return {'choices':choices,'outcomes':outcomes,'block_scores':scores,'targets':targets.astype(np.int16),
        'response_ms':np.where(available,700.,5000.),'rt_available':available}


def draws(arrays):
    c=arrays['choices'];gain=arrays['outcomes'];valid=c>=0;final=np.arange(192)%8==7
    pairs=valid[:,1:]&valid[:,:-1]&(np.arange(1,192)%8!=0)[None,:]
    def ratio(a,b):return np.divide(a,b,out=np.zeros(len(a),dtype=float),where=b>0)
    values={'score':arrays['block_scores'].sum(axis=1),'attainment':np.mean(arrays['block_scores']>=arrays['targets'],axis=1),
        'risky_rate':ratio(np.sum(c==1,axis=1),valid.sum(axis=1)),
        'final_risky_rate':ratio(np.sum((c==1)[:,final],axis=1),valid[:,final].sum(axis=1)),
        'choice_repeat_rate':ratio(np.sum(pairs&(c[:,1:]==c[:,:-1]),axis=1),pairs.sum(axis=1)),
        'omission_rate':np.mean(~valid,axis=1)}
    return [{k:float(v[r]) for k,v in values.items()} for r in range(len(c))]


def checks(model,embedded,random,omission,arrays):
    count=0
    for r in sorted({0,1,len(random['seeds'])-1}):
        if r>=len(random['seeds']):continue
        history,metrics=model.simulate(embedded,'goal_history_pair',random['seeds'][r],omission)
        expected=[-1 if row['timed_out'] else int(row['choice']=='risky') for row in history]
        if not np.array_equal(expected,arrays['choices'][r]) or not np.array_equal([h['outcome'] for h in history],arrays['outcomes'][r]):raise ValueError('Scalar/batch TBS trajectory differs')
        if abs(metrics['score']-float(arrays['block_scores'][r].sum()))>1e-8 or metrics['targets_attained']!=int(np.sum(arrays['block_scores'][r]>=arrays['targets'][r])):raise ValueError('Scalar/batch TBS final metrics differ')
        count+=1
    return {'complete_scalar_paths':count}
