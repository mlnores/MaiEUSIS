"""Outcome-constrained latent-pair TBS policy, separate from frozen legacy fits.

Pairs are summed inside a joint choice/gain likelihood. No MAP imputation or
outcome-conditioned prospective choice prediction is permitted.
"""
import math
from ..records import fields,require,number
from .tbs_empirical import features as state_features,sigmoid
VERSION='tbs-latent-pair-0.1'
MODEL='tbs_latent_pair_v1'
FEATURES=('pressure','remaining','is_final','final_required_gain','previous_risky','previous_choice_known','previous_gain',
          'offer_ev_difference','offer_probability_difference','offer_final_attainment_difference')


def features(ev,history,pair):
    def attainment(o):
        return o[1]*float((ev['points']+o[0])*ev['multiplier']>=ev['target'])+(1-o[1])*float(ev['points']>=ev['target'])
    return state_features(ev,history)+[(pair[1][0]*pair[1][1]-pair[0][0]*pair[0][1])/100,
        pair[1][1]-pair[0][1],attainment(pair[1])-attainment(pair[0]) if ev['remaining']==1 else 0.]


def gain_probability(pair,side,gain):
    amount,p=pair[side]
    return p if gain==amount else 1-p if gain==0 else 0.


def probabilities(raw,parameters):
    return sigmoid(parameters['intercept']+sum(c*(v-m)/s for c,v,m,s in zip(parameters['coefficients'],raw,parameters['means'],parameters['scales'])))


def baseline(history,parameters,evaluation):
    opts={o['id']:o for o in evaluation['options']};pair=[(opts[a]['amount'],opts[a]['probability']) for a in ('safe','risky')]
    p=probabilities(features(evaluation,history,pair),parameters)
    return {'safe':1-p,'risky':p}


def validate_actor(p):
    fields(p,['model','features','intercept','coefficients','means','scales'])
    require(p['model']==MODEL and p['features']==list(FEATURES),'Unknown latent TBS policy')
    require(number(p['intercept']),'Invalid intercept')
    for k in ('coefficients','means','scales'):
        require(isinstance(p[k],list) and len(p[k])==len(FEATURES) and all(number(v) for v in p[k]),'Invalid latent TBS '+k)
    require(all(v>0 for v in p['scales']),'Latent TBS scaling must be positive')


def design(history,unknown='exclude'):
    import numpy as np
    from ..empirical.data import evaluation
    from .tbs import RULES
    require(unknown in {'exclude','marginalize'},'Unknown missing-choice sensitivity')
    xs=[];ys=[];likelihoods=[];indices=[];past=[]
    for row in history:
        if not row['timed_out'] and (row['choice'] in ('safe','risky') or unknown=='marginalize'):
            xs.append([features(evaluation('TBS',row),past,pair) for pair in RULES['options']])
            known=row['choice'] in ('safe','risky');ys.append(int(row['choice']=='risky') if known else -1)
            likelihoods.append([[gain_probability(pair,side,row['outcome']) for side in (0,1)] for pair in RULES['options']]);indices.append(row['index'])
        past.append(row)
    return np.asarray(xs),np.asarray(ys),np.asarray(likelihoods),indices


def objective(beta,z,y,gain,penalty):
    import numpy as np
    from scipy.special import expit,logsumexp
    logits=z@beta;logp=-np.logaddexp(0,-logits);logq=-np.logaddexp(0,logits)
    known=y>=0;side=np.where(y==1,1,0)
    with np.errstate(divide='ignore'):logg=np.log(gain)
    joint=np.stack([logq,logp],axis=2)+logg-math.log(8)
    mask=np.where(known[:,None,None],np.arange(2)[None,None,:]==side[:,None,None],True)
    joint=np.where(mask,joint,-np.inf);total=logsumexp(joint,axis=(1,2))
    require(np.isfinite(total).all(),'Observed gain incompatible with every design pair')
    responsibilities=np.exp(joint-total[:,None,None])
    derivative=responsibilities[:,:,1]*(1-expit(logits))-responsibilities[:,:,0]*expit(logits)
    return float(-total.sum()+.5*np.dot(penalty*beta,beta)),-(z*derivative[:,:,None]).sum(axis=(0,1))+penalty*beta


def fit(history,unknown='exclude'):
    import numpy as np
    from scipy.optimize import minimize
    x,y,gain,indices=design(history,unknown);require(len(y)>=20,'Insufficient latent TBS observations')
    # Uniform pair grid and training states only; never scale by inferred outcomes.
    means=x.mean(axis=(0,1));scales=x.reshape(-1,x.shape[-1]).std(axis=0,ddof=1);scales[scales<1e-12]=1
    z=np.concatenate([np.ones((*x.shape[:2],1)),(x-means)/scales],axis=2);penalty=np.array([.001]+[1.]*len(FEATURES));results=[]
    for shift in (0.,-1.,1.):
        start=np.zeros(z.shape[-1]);start[0]=shift
        r=minimize(objective,start,args=(z,y,gain,penalty),jac=True,method='L-BFGS-B',options={'maxiter':1500,'ftol':1e-12,'gtol':1e-7})
        if r.success and math.isfinite(r.fun):results.append(r)
    require(bool(results),'Latent pair fit did not converge');best=min(results,key=lambda r:r.fun)
    parameters={'model':MODEL,'features':list(FEATURES),'intercept':float(best.x[0]),'coefficients':list(map(float,best.x[1:])),
                'means':list(map(float,means)),'scales':list(map(float,scales))};validate_actor(parameters)
    return parameters,{'converged':True,'penalized_joint_nll':float(best.fun),'observations':len(y),'unknown_choices_included':int((y<0).sum()),
        'missingness':unknown,'pair_prior':'uniform 1/8 with replacement, confirmed in supplied PsychoPy source',
        'limits':'Conditional on source sampling law. Missingness unresolved; marginalization is a sensitivity, not proof of missing at random.'}


def predictive(history,parameters,last_training_block=16):
    """Choice prediction marginalises offers WITHOUT seeing the current gain."""
    from ..empirical.data import evaluation
    from .tbs import RULES
    past=[];rows=[]
    for row in history:
        if row['block']>last_training_block and not row['timed_out'] and row['choice'] in ('safe','risky'):
            ev=evaluation('TBS',row);probs=[probabilities(features(ev,past,k),parameters) for k in RULES['options']];risky=sum(probs)/8
            p=risky if row['choice']=='risky' else 1-risky
            joint=sum((v if row['choice']=='risky' else 1-v)*gain_probability(k,int(row['choice']=='risky'),row['outcome']) for v,k in zip(probs,RULES['options']))/8
            rows.append({'index':row['index'],'choice_log_loss':-math.log(max(p,1e-300)),
                         'choice_gain_joint_log_loss':-math.log(max(joint,1e-300)),'risky_probability':risky})
        past.append(row)
    return {'eligible_choices':len(rows),'mean_choice_log_loss':sum(r['choice_log_loss'] for r in rows)/len(rows) if rows else None,
            'mean_joint_log_loss':sum(r['choice_gain_joint_log_loss'] for r in rows)/len(rows) if rows else None},rows
