"""Score-targeted static preference mixtures with independent-seed evaluation."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from scipy.special import expit
import mab_duration_models as member
import mab_duration_simulation as original

VARIANTS=('member','mild','moderate','score_mean','score_run')
CAPS={'member':0.,'mild':.25,'moderate':.5,'score_mean':.99,'score_run':.99}
COARSE=(.05,.1,.15,.2,.25,.35,.5,.65,.8,.9,.95,.99)
require=member.require
_NATIVE=None


def native():
    global _NATIVE
    source=Path(__file__).with_name('mab_score_priority_core.c');key=hashlib.sha256(source.read_bytes()).hexdigest();folder=source.parents[1]/'tmp/mab-score-priority-native';folder.mkdir(parents=True,exist_ok=True);target=folder/(key+'.dylib')
    if not target.exists():subprocess.run(['/usr/bin/clang','-O3','-dynamiclib','-Wl,-no_uuid',str(source),'-o',str(target)],check=True,capture_output=True,text=True)
    if _NATIVE is None:
        lib=ctypes.CDLL(str(target));fn=lib.score_grid;D=ctypes.POINTER(ctypes.c_double);S=ctypes.POINTER(ctypes.c_int16);B=ctypes.POINTER(ctypes.c_uint8);I=ctypes.POINTER(ctypes.c_int32);fn.argtypes=[ctypes.c_int,ctypes.c_int,D,S,B,D,D,I,D,D,ctypes.POINTER(ctypes.c_int8)];fn.restype=None;_NATIVE=fn
    return _NATIVE,target


def mixture(base,anchor,weight):
    if weight==0:return np.asarray(base).copy()
    result=(1-weight)*np.asarray(base);result[...,anchor]+=weight;return result


def environment(random,a,b):
    from socratic_prototype.tasks.mab_execution import INITIAL
    n=len(random['seeds']);parity=np.zeros((n,2),dtype=bool);payoff=np.empty((n,200,6),dtype=np.int16);initial=np.array(INITIAL)
    for t in range(200):
        if t>=50:parity[:,0]^=random['blue'][:,t]<1/16;parity[:,1]^=random['red'][:,t]<1/4
        for arm in range(6):
            swap=parity[:,int(arm>=3)];p0=np.where(swap,initial[arm,1],initial[arm,0]);p1=np.where(swap,initial[arm,0],initial[arm,1]);draw=random['outcome'][:,t,arm];magnitude=200 if arm>=3 else 100
            payoff[:,t,arm]=np.where(draw<p0,magnitude,np.where(draw<p0+p1,0,-magnitude))
    miss=random['omission']<original.original.original.head.probabilities(a,b,np.arange(1,201))[None,:]
    return np.ascontiguousarray(payoff),np.ascontiguousarray(miss,dtype=np.uint8)


def scores(p,theta,random,env,candidates,with_choices=False):
    payoff,miss=env;n=len(random['seeds']);anchors=np.ascontiguousarray([c[0] for c in candidates],dtype=np.int32);weights=np.ascontiguousarray([c[1] for c in candidates],dtype=np.float64)
    pars=np.ascontiguousarray([*expit([p['alpha_plus_logit'],p['alpha_minus_logit']]),np.exp(p['log_beta']),p['repetition'],p['reward_repetition'],p['exploration']],dtype=np.float64);theta=np.ascontiguousarray(theta,dtype=np.float64);u=np.ascontiguousarray(random['choice'],dtype=np.float64);out=np.empty((len(candidates),n));fn,_=native();D=ctypes.POINTER(ctypes.c_double)
    require(theta.shape==(36,) and np.all((weights>=0)&(weights<=.99)) and np.all((anchors>=0)&(anchors<6)),'Invalid score candidates')
    choices=np.empty((len(candidates),n,200),dtype=np.int8) if with_choices else None
    fn(n,len(candidates),u.ctypes.data_as(D),payoff.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),miss.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),pars.ctypes.data_as(D),theta.ctypes.data_as(D),anchors.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),weights.ctypes.data_as(D),out.ctypes.data_as(D),None if choices is None else choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)));return (out,choices) if with_choices else out


def select(candidates,draws,target,variant):
    cap=CAPS[variant];means=draws.mean(axis=1);loss=np.mean(np.abs(draws-target),axis=1) if variant=='score_run' else np.abs(means-target)
    available=[i for i,c in enumerate(candidates) if c[1]<=cap+1e-12];best=min(available,key=lambda i:(loss[i],candidates[i][1],candidates[i][0]));return best,float(loss[best])


def calibrate(p,theta,random,heads,target):
    env=environment(random,*heads);candidates=[(0,0.)]+[(a,w) for a in range(6) for w in COARSE];draws=scores(p,theta,random,env,candidates);extra=[]
    for v in VARIANTS[1:]:
        idx,_=select(candidates,draws,target,v);anchor,weight=candidates[idx]
        for w in np.linspace(max(0.,weight-.05),min(CAPS[v],weight+.05),9):
            pair=(anchor,float(w))
            if pair not in candidates and pair not in extra:extra.append(pair)
    if extra:draws=np.concatenate([draws,scores(p,theta,random,env,extra)]);candidates+=extra
    fits={}
    for v in VARIANTS:
        i,loss=select(candidates,draws,target,v);anchor,weight=candidates[i];fits[v]={'anchor':anchor,'weight':weight,'cap':CAPS[v],'objective':'mean_absolute_per_run_score_error' if v=='score_run' else 'absolute_mean_score_error','calibration_loss':loss,'calibration_mean_score':float(draws[i].mean()),'candidate_index':i}
    return {'candidates':[[a,w] for a,w in candidates],'score_draws':draws.tolist(),'fits':fits,'target_score':target,'calibration_repeats':len(random['seeds'])}
