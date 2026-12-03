"""Recoverable engagement layer on fixed H/member policies; native analytic filter."""
import ctypes
import hashlib
import math
from pathlib import Path
import subprocess
import numpy as np
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
import mab_duration_models as member

VARIANTS=('H','member','status_timing','random_constant','random_time','habit_constant','habit_time')
ATTENTION=VARIANTS[3:]
NEW_VARIANTS=VARIANTS[2:]
GLOBAL_NAMES=('onset_base','recovery_base','lapse_strength','omission_shift','rt_shift','onset_time_slope')
INDIVIDUAL_NAMES=('onset_offset','recovery_offset','omission_offset')
GMEAN=np.array([math.log(.02/.98),math.log(.2/.8),0.,0.,0.,0.]);GSD=np.array([1.,1.,.3,1.,.35,1.]);ISD=np.array([1.,1.,.5])
GB=[(-8.,0.),(-5.,2.),(0.,.95),(0.,4.),(-1.5,1.5),(-4.,4.)];IB=[(-2.5,2.5)]*3
AGE_LABELS,EVENTS,age_code=member.AGE_LABELS,member.EVENTS,member.age_code
require=member.require
_LIBRARY=None


def native():
    global _LIBRARY
    source=Path(__file__).with_name('mab_engagement_core.c');key=hashlib.sha256(source.read_bytes()).hexdigest();folder=source.parents[1]/'tmp/mab-engagement-native';folder.mkdir(parents=True,exist_ok=True);target=folder/(key+'.dylib')
    if not target.exists():subprocess.run(['/usr/bin/clang','-O3','-dynamiclib','-Wl,-no_uuid',str(source),'-o',str(target)],check=True,capture_output=True,text=True)
    if _LIBRARY is None:
        lib=ctypes.CDLL(str(target));fn=lib.engagement;ptr=ctypes.POINTER(ctypes.c_double);fn.argtypes=[ctypes.c_int]*3+[ptr]*5;fn.restype=ctypes.c_double;_LIBRARY=fn
    return _LIBRARY,target


def kind(variant):return 2 if variant in ('H','member','status_timing') else 1 if variant.startswith('habit') else 0


def design(model,history,cutoff,p,theta,head):
    rows=model.canonical(history[:cutoff]);data=member.design(model,rows,cutoff,p,'duration_member' if len(theta) else 'H');base=member.probabilities(data,np.array(theta));a,b=head
    mu=p['rt_location']+p['rt_conflict']*(-np.sum(base*np.log(base),axis=1)/math.log(6)-.5);values=np.zeros((cutoff,20));values[:,:6]=base;previous=None
    for j,row in enumerate(rows):
        values[j,6:12]=np.ones(6)/6 if previous is None else np.eye(6)[previous];values[j,12:15]=[a+b*(j/199-.5),mu[j],math.exp(p['log_rt_scale'])]
        values[j,15]=data['actions'][j];values[j,16]=data['eligible'][j];values[j,17]=row['timed_out'];values[j,18]=not row['timed_out'] and row['response_ms'] is not None;values[j,19]=math.log(row['response_ms']/1000) if values[j,18] else 0.
        previous=model.ARMS.index(row['choice']) if not row['timed_out'] and row['choice_eligible'] and row['choice'] in model.ARMS else None
    return values


def evaluate(data,g,eta,variant,trace=False):
    data=np.ascontiguousarray(data,dtype=np.float64)
    if data.ndim==2:data=data[None,:,:]
    require(data.ndim==3 and data.shape[2]==20,'Bad attention data');n,t,_=data.shape;g=np.ascontiguousarray(g,dtype=np.float64);eta=np.ascontiguousarray(eta,dtype=np.float64).reshape(n,3)
    require(g.shape==(6,) and np.all(np.isfinite(data)) and np.all(data[:,:,:6]>0),'Invalid attention inputs')
    grad=np.zeros((n,9));out=np.empty((n,t,17)) if trace else None;ptr=ctypes.POINTER(ctypes.c_double);fn,_=native()
    value=fn(n,t,kind(variant),data.ctypes.data_as(ptr),g.ctypes.data_as(ptr),eta.ctypes.data_as(ptr),grad.ctypes.data_as(ptr),None if out is None else out.ctypes.data_as(ptr))
    require(math.isfinite(value) and np.all(np.isfinite(grad)),'Nonfinite engagement likelihood');return value,grad,out


def bounds(variant,n,population):
    globals=list(GB)
    if not variant.endswith('_time'):globals[5]=(0.,0.)
    if variant=='status_timing':globals=[(float(v),float(v)) if j!=4 else GB[4] for j,v in enumerate(GMEAN)];individual=[(0.,0.),(0.,0.),IB[2]]
    else:individual=IB
    return (globals if population else [])+individual*n


def objective(theta,data,variant,population,g=None):
    n=1 if data.ndim==2 else len(data);gg=theta[:6] if population else np.asarray(g);eta=theta[6:].reshape(n,3) if population else theta.reshape(n,3)
    value,derivative,_=evaluate(data,gg,eta,variant);value+=.5*float(np.sum((eta/ISD)**2));ig=derivative[:,6:]+eta/ISD**2
    if population:
        value+=.5*float(np.sum(((gg-GMEAN)/GSD)**2));gradient=np.r_[derivative[:,:6].sum(axis=0)+(gg-GMEAN)/GSD**2,ig.ravel()]
    else:gradient=ig.ravel()
    return value,gradient


def fit(data,variant,population=False,g=None):
    n=1 if data.ndim==2 else len(data);limits=bounds(variant,n,population);low,high=np.array(limits).T;starts=[]
    for j in range(1 if variant=='status_timing' else 3):
        eta=np.zeros((n,3))
        if j:eta[:,0]=.25 if j==1 else -.25;eta[:,1]=-eta[:,0]
        gg=GMEAN.copy()
        if variant!='status_timing':gg[2:5]=([.2,.5,.15] if j==0 else [.5,1.,-.15] if j==1 else [0.,0.,0.]);gg[5]=.5 if j==1 and variant.endswith('_time') else -.5 if j==2 and variant.endswith('_time') else 0.
        starts.append(np.clip(np.r_[gg,eta.ravel()] if population else eta.ravel(),low,high))
    def run(start,budget,ftol):return minimize(objective,start,args=(data,variant,population,g),jac=True,method='L-BFGS-B',bounds=limits,options={'maxiter':budget,'ftol':ftol,'gtol':1e-6,'maxls':50})
    def projected(theta):
        gradient=objective(theta,data,variant,population,g)[1];gradient[((theta<=low+1e-7)&(gradient>0))|((theta>=high-1e-7)&(gradient<0))]=0.;return float(np.max(np.abs(gradient)))
    results=[run(s,500,1e-11) for s in starts];good=[r for r in results if r.success and math.isfinite(r.fun)];rescued=not good
    if not good:results += [run(s,2000,1e-13) for s in starts];good=[r for r in results if r.success and math.isfinite(r.fun)]
    require(bool(good),'No converged engagement start');best=min(good,key=lambda r:r.fun);polish=projected(best.x)>1e-4
    if polish:
        extra=run(best.x,2000,1e-15)
        if math.isfinite(extra.fun) and extra.fun<=best.fun+1e-8:best=extra
    theta=best.x.copy();steps=0
    for iteration in range(20):
        if projected(theta)<=1e-4:break
        value,gradient=objective(theta,data,variant,population,g)
        free=np.flatnonzero(~(((theta<=low+1e-7)&(gradient>0))|((theta>=high-1e-7)&(gradient<0))|(low==high)))
        def partial(z):
            trial=theta.copy();trial[free]=z;return objective(trial,data,variant,population,g)[1][free]
        h=approx_derivative(partial,theta[free],bounds=(low[free],high[free]));h=(h+h.T)/2;ev,vectors=np.linalg.eigh(h);direction=np.zeros_like(theta);direction[free]=-vectors@((vectors.T@gradient[free])/np.maximum(ev,1e-6));accepted=False
        for candidate_direction in (direction,-gradient):
            rate=1.
            for attempt in range(50):
                candidate=np.clip(theta+rate*candidate_direction,low,high);delta=candidate-theta;trial=objective(candidate,data,variant,population,g)[0];slack=64*np.finfo(float).eps*max(1.,abs(value))
                if gradient@delta<0 and trial<=value+1e-4*(gradient@delta)+slack:theta=candidate;accepted=True;break
                rate*=.5
            if accepted:break
        if not accepted:break
        steps+=1
    require(projected(theta)<=1e-4,'Engagement projected gradient too large: '+str(projected(theta)))
    gg=theta[:6] if population else np.asarray(g);eta=theta[6:].reshape(n,3) if population else theta.reshape(n,3)
    return {'global':gg.tolist(),'individual':eta.tolist(),'objective':float(objective(theta,data,variant,population,g)[0]),'converged':True,'converged_starts':len(good),'numerical_rescue':rescued,'gradient_polish':polish,'newton_polish_steps':steps,'projected_gradient_max':projected(theta),'iterations':int(best.nit),'optimizer_message':str(best.message),'bound_indices':np.flatnonzero((theta-low<1e-6)|(high-theta<1e-6)).tolist()}
