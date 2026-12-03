"""Demographic empirical-Bayes priors and regularized omission moderation."""
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import mab_omission_model as omission

VARIANTS=('reference','pooled','age','sex','both','shuffled')
RIDGE=10.


def features(variant):return () if variant in ('reference','pooled') else ('age',) if variant=='age' else ('sex',) if variant=='sex' else ('age','sex')


def encoding(metadata,ids,variant):
    keys=features(variant)
    return {'features':list(keys),'age_mean':float(np.mean([metadata[i]['age_years'] for i in ids])),
        'female_mean':float(np.mean([metadata[i]['recorded_sex']=='f' for i in ids])),'age_scale':10.}


def covariates(metadata,ids,code):
    return np.array([[(metadata[i]['age_years']-code['age_mean'])/10 if k=='age' else float(metadata[i]['recorded_sex']=='f')-code['female_mean'] for k in code['features']] for i in ids],dtype=float).reshape(len(ids),len(code['features']))


def prior_regression(metadata,ids,variant,targets,center,widths):
    code=encoding(metadata,ids,variant);x=covariates(metadata,ids,code);center=np.asarray(center);widths=np.asarray(widths)
    y=(np.asarray(targets)-center)/widths
    weights=np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]),x.T@y) if x.shape[1] else np.zeros((0,len(center)))
    return {'encoding':code,'weights':weights.tolist(),'center':center.tolist(),'widths':widths.tolist(),'ridge':RIDGE,'training_ids':ids}


def prior_for(regression,metadata,who):
    x=covariates(metadata,[who],regression['encoding']);w=np.array(regression['weights']).reshape(x.shape[1],len(regression['center']))
    return np.array(regression['center'])+np.array(regression['widths'])*(x@w)[0]


def omission_cohort(y,metadata,ids,variant):
    y=np.asarray(y,dtype=float);code=encoding(metadata,ids,variant);x=covariates(metadata,ids,code);z=np.c_[np.ones(len(ids)),x]
    if not x.shape[1]:
        fit=omission.cohort(y,True)
        return {**fit,'encoding':code,'beta':[fit['slope']],'training_ids':ids}
    t=omission.progress(np.arange(1,y.shape[1]+1));sd=np.array([2.]+[1.]*x.shape[1]);bounds=[(-8.,8.)]+[(-4.,4.)]*x.shape[1]
    base=omission.base_prior(y);prior=base;trace=[]
    for iteration in range(3):
        def objective(beta):
            slopes=z@beta;a=omission.intercept_roots(y,prior,slopes[:,None]);logits=a[:,None]+slopes[:,None]*t
            error=expit(logits)-y
            value=float(np.sum(np.logaddexp(0,logits)-y*logits)+.5*np.sum((a-prior)**2)+.5*np.sum((beta/sd)**2))
            gradient=z.T@np.sum(error*t,axis=1)+beta/sd**2
            return value,gradient
        starts=[np.zeros(z.shape[1]) for _ in range(3)];starts[1][0]=-1.;starts[2][0]=1.
        results=[minimize(objective,start,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':500,'ftol':1e-13,'gtol':1e-8,'maxls':50}) for start in starts]
        good=[r for r in results if r.success and math.isfinite(r.fun)];omission.require(bool(good),'No converged demographic omission fit')
        best=min(good,key=lambda r:r.fun);beta=best.x;slopes=z@beta;a=omission.intercept_roots(y,prior,slopes[:,None]);value,gradient=objective(beta)
        projected=gradient.copy()
        for j,(lo,hi) in enumerate(bounds):
            if beta[j]<=lo+1e-7 and gradient[j]>0 or beta[j]>=hi-1e-7 and gradient[j]<0:projected[j]=0.
        omission.require(float(np.max(np.abs(projected)))<2e-5,'Demographic omission gradient too large')
        trace.append({'iteration':iteration,'prior':prior,'intercepts':a.tolist(),'beta':beta.tolist(),'objective':value,
            'projected_gradient_max':float(np.max(np.abs(projected))),'bound_indices':[j for j,(b,(lo,hi)) in enumerate(zip(beta,bounds)) if min(b-lo,hi-b)<1e-5]})
        if iteration<2:prior=(float(a.sum())+base)/(len(ids)+1)
    return {'encoding':code,'beta':beta.tolist(),'intercepts':a.tolist(),'base_prior':base,'final_prior':prior,'trace':trace,'training_ids':ids,'cutoff':y.shape[1]}


def omission_for(fitted,metadata,who,prefix):
    x=covariates(metadata,[who],fitted['encoding']);slope=float(np.r_[1.,x[0]]@fitted['beta'])
    a=float(omission.intercept_roots(np.array([[r['timed_out'] for r in prefix]],dtype=float),fitted['final_prior'],slope)[0])
    return a,slope


def fit_tbs(model,data,cutoff,prior):
    selected=data['indices']<=cutoff;x=np.ascontiguousarray(data['x'][selected]);y=data['y'][selected];gains=data['gains'][selected]
    means=x.mean(axis=(0,1));scales=x.reshape(-1,x.shape[-1]).std(axis=0,ddof=1);scales[scales<1e-12]=1.
    z=np.concatenate([np.ones((*x.shape[:2],1)),(x-means)/scales],axis=2)
    penalty=np.array([.001]+[10. if k in ('pressure','final_required_gain','offer_goal_attainment_difference') else 1. for k in data['names']])
    prior=np.asarray(prior);omission.require(len(prior)==z.shape[-1],'Wrong TBS prior dimension')
    def objective(theta):
        value,gradient=model.latent.objective(theta,z,y,gains,np.zeros(len(theta)))
        delta=theta-prior
        return value+.5*float(np.sum(penalty*delta**2)),gradient+penalty*delta
    results=[]
    for intercept in (0.,-1.,1.):
        start=prior.copy();start[0]+=intercept
        results.append(minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':1500,'ftol':1e-12,'gtol':1e-7}))
    good=[r for r in results if r.success and math.isfinite(r.fun)];omission.require(bool(good),'No converged demographic TBS fit');best=min(good,key=lambda r:r.fun)
    p={'features':data['names'],'intercept':float(best.x[0]),'coefficients':best.x[1:].tolist(),'means':means.tolist(),'scales':scales.tolist()}
    return p,{'converged':True,'objective':float(best.fun),'prior':prior.tolist(),'gradient_max':float(np.max(np.abs(objective(best.x)[1]))),'training_choices':len(y)}
