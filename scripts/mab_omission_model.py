"""Strictly convex logistic omission heads with one shared time coefficient.

H choice/recorded-RT parameters are not fitted by this module. Fixed-prior
intercepts are solved by monotone bisection; the shared profile derivative is
monotone and solved by Brent's method, with explicit bound/KKT checks.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

VARIANTS=('archived_H','constant','shared_time')
FAMILIES=('constant','decrease','increase','empirical')
INTERCEPT_BOUNDS=(-10.,-.05)
SLOPE_BOUNDS=(-8.,8.)
SLOPE_SD=2.


def require(ok,message):
    if not ok:raise ValueError(message)


def progress(indices):return (np.asarray(indices,dtype=float)-1)/199-.5


def probabilities(intercept,slope,indices):return expit(intercept+slope*progress(indices))


def base_prior(missed):
    p=(float(np.sum(missed))+.5)/(np.size(missed)+1)
    return float(np.clip(math.log(p/(1-p)),*INTERCEPT_BOUNDS))


def objective(theta,missed,prior,temporal):
    n,t=missed.shape;intercepts=theta[:n];slope=float(theta[n]) if temporal else 0.
    x=progress(np.arange(1,t+1));z=intercepts[:,None]+slope*x
    error=expit(z)-missed
    loss=float(np.sum(np.logaddexp(0,z)-missed*z)+.5*np.sum((intercepts-prior)**2)+.5*(slope/SLOPE_SD)**2)
    gradient=np.sum(error,axis=1)+intercepts-prior
    if temporal:gradient=np.append(gradient,float(np.sum(error*x)+slope/SLOPE_SD**2))
    return loss,gradient


def intercept_roots(missed,prior,slope):
    x=progress(np.arange(1,missed.shape[1]+1));lo=np.full(len(missed),INTERCEPT_BOUNDS[0]);hi=np.full(len(missed),INTERCEPT_BOUNDS[1])
    totals=np.sum(missed,axis=1)
    for _ in range(70):
        middle=(lo+hi)/2
        gradient=np.sum(expit(middle[:,None]+slope*x),axis=1)-totals+middle-prior
        lo=np.where(gradient<0,middle,lo);hi=np.where(gradient>=0,middle,hi)
    return (lo+hi)/2


def fit(missed,prior,temporal):
    missed=np.asarray(missed,dtype=float);require(missed.ndim==2 and missed.shape[1]>=1,'Incomplete omission matrix')
    require(np.all((missed==0)|(missed==1)),'Nonbinary omissions')
    n,t=missed.shape;x=progress(np.arange(1,t+1))
    def profile_gradient(slope):
        intercepts=intercept_roots(missed,prior,slope)
        return float(np.sum((expit(intercepts[:,None]+slope*x)-missed)*x)+slope/SLOPE_SD**2)
    if temporal:
        lo,hi=SLOPE_BOUNDS
        slope=lo if profile_gradient(lo)>=0 else hi if profile_gradient(hi)<=0 else float(brentq(profile_gradient,lo,hi,xtol=1e-11,rtol=1e-12,maxiter=100))
    else:slope=0.
    intercepts=intercept_roots(missed,prior,slope);theta=np.append(intercepts,slope) if temporal else intercepts
    value,gradient=objective(theta,missed,prior,temporal)
    bounds=[INTERCEPT_BOUNDS]*n+([SLOPE_BOUNDS] if temporal else []);projected=gradient.copy()
    for i,(a,b) in enumerate(bounds):
        if theta[i]<=a+1e-8 and gradient[i]>0 or theta[i]>=b-1e-8 and gradient[i]<0:projected[i]=0.
    require(float(np.max(np.abs(projected)))<1e-7,'Omission profile root failed KKT check')
    # Independent scalar likelihood recomputation, not the vectorized kernel.
    likelihood=0.
    for i in range(n):
        for j in range(t):
            z=float(intercepts[i]+slope*x[j]);likelihood+=max(z,0)+math.log1p(math.exp(-abs(z)))-missed[i,j]*z
    penalty=.5*float(np.sum((intercepts-prior)**2))+.5*(slope/SLOPE_SD)**2
    require(abs(value-likelihood-penalty)<1e-8,'Scalar/vector omission likelihood differs')
    return {'intercepts':intercepts.tolist(),'slope':slope,'objective':value,'omission_nll':float(likelihood),
        'projected_gradient_max':float(np.max(np.abs(projected))),
        'intercept_bound_indices':[i for i,a in enumerate(intercepts) if min(a-INTERCEPT_BOUNDS[0],INTERCEPT_BOUNDS[1]-a)<1e-6],
        'slope_at_bound':temporal and min(slope-SLOPE_BOUNDS[0],SLOPE_BOUNDS[1]-slope)<1e-6}


def cohort(missed,temporal,rounds=2):
    missed=np.asarray(missed,dtype=float);base=base_prior(missed);prior=base;trace=[]
    for iteration in range(rounds+1):
        fitted=fit(missed,prior,temporal);trace.append({'iteration':iteration,'prior':prior,**fitted})
        if iteration<rounds:prior=(sum(fitted['intercepts'])+base)/(len(missed)+1)
    return {'temporal':temporal,'base_prior':base,'cutoff':missed.shape[1],'participants':len(missed),
        'final_prior':prior,'trace':trace,'intercepts':fitted['intercepts'],'slope':fitted['slope']}


def from_histories(histories,identities,cutoff,temporal):
    prefixes=[histories[who][:cutoff] for who in identities]
    require(all(len(h)==cutoff for h in prefixes),'Incomplete omission training prefixes')
    return cohort([[row['timed_out'] for row in h] for h in prefixes],temporal)


def score(base,history,values,intercept,slope):
    cutoff,end=base['cutoff'],base['end'];p=probabilities(intercept,slope,np.arange(cutoff+1,end+1))
    missed=np.array([r['timed_out'] for r in history[cutoff:end]],dtype=float);z=intercept+slope*progress(np.arange(cutoff+1,end+1))
    nll=float(np.sum(np.logaddexp(0,z)-missed*z))
    conditional=np.sum(np.array(base['probabilities'])*np.asarray(values['arm_values'])[cutoff:end],axis=1)
    chosen=np.array(values['chosen_expected_values'])[cutoff:end]
    choice=(1-missed)*(chosen-conditional);omission=(p-missed)*(conditional+200)
    residual=choice+omission
    return {k:base[k] for k in ('cutoff','end','choice_loss','brier','rt_loss','choice_count','rt_count','probabilities','rt_locations')} | {
        'omission_nll':nll,'omission_loss':nll/(end-cutoff),'omission_brier':float(np.mean((p-missed)**2)),
        'joint_loss':base['joint_loss']+(nll-base['source_omission_nll'])/(end-cutoff),
        'expected_omissions':float(np.sum(p)),'observed_omissions':int(np.sum(missed)),
        'count_bias':float(np.sum(p-missed)),'omission_probabilities':p.tolist(),
        'value_bias':float(np.sum(residual)),'value_abs_error':float(abs(np.sum(residual))),
        'responded_choice_component':float(np.sum(choice)),'omission_component':float(np.sum(omission)),
        'omission_abs_component':float(abs(np.sum(omission))),'value_residuals':residual.tolist(),
        'conditional_choice_values':conditional.tolist(),'observed_choice_values':chosen.tolist()}


def matched_intercept(target_probability,slope):
    # Generating intercept can lie outside estimation bounds; do not clip truth.
    x=progress(np.arange(1,201))
    return float(brentq(lambda a:float(np.mean(expit(a+slope*x)))-target_probability,-30,10,xtol=1e-12))
