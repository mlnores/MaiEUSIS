#!/usr/bin/env python3
"""Parallel, resumable MAB fidelity diagnostics; no assisted or revised actors."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import copy
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from statistics import median,mean
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype import pilot
from socratic_prototype.empirical.evaluation import metrics,predict
from socratic_prototype.tasks import mab_empirical
from socratic_prototype.records import require
from audit_reconstruction_concerns import verify_vector

VERSION='mab-fidelity-0.1'
VARIANTS=('original','alpha_plus_pooled','alpha_minus_pooled','beta_pooled','omission_zero','training_fit')
METRICS=('score','switch_rate','post_positive_stay','post_nonpositive_switch','stable_exploration','volatile_exploration')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def simulate(spec,parameters,repeats,seed,omission):
    """Independent fresh paths. Identical PCG64 streams across sensitivity variants."""
    from socratic_prototype.tasks.mab_execution import INITIAL
    q=np.zeros((repeats,6));score=np.zeros(repeats);flipped=np.zeros((repeats,2),bool)
    base=np.asarray(INITIAL);mag=np.array([100,100,100,200,200,200]);rng=np.random.default_rng(seed)
    counts=np.zeros((repeats,5));denoms=np.zeros((repeats,5));last=np.full(repeats,-1);last_gain=np.zeros(repeats);previous_valid=np.zeros(repeats,bool);ix=np.arange(repeats)
    for t in range(1,201):
        u=rng.random((repeats,5))
        if t>50:flipped^=u[:,:2]<np.array([1/16,1/4])
        logits=parameters['beta']*q;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
        a=np.minimum((u[:,2,None]>=p.cumsum(axis=1)).sum(axis=1),5)
        flip=flipped[ix,a//3];pos=np.where(flip,base[a,1],base[a,0]);neutral=np.where(flip,base[a,0],base[a,1])
        gain=np.where(u[:,3]<pos,mag[a],np.where(u[:,3]<pos+neutral,0,-mag[a]));valid=u[:,4]>=omission
        gain=np.where(valid,gain,-200);score+=gain
        adjacent=valid&previous_valid;paired=valid&(last>=0);switch=a!=last
        masks=[adjacent,paired&(last_gain>0),paired&(last_gain<=0),valid&(t<=50),valid&(t>50)]
        outcomes=[switch,~switch,switch,q[ix,a]<q.max(axis=1)-1e-10,q[ix,a]<q.max(axis=1)-1e-10]
        for j,(m,v) in enumerate(zip(masks,outcomes)):denoms[:,j]+=m;counts[:,j]+=m&v
        pe=gain/100-q[ix,a];q[ix,a]+=np.where(valid,np.where(pe>=0,parameters['alpha_plus'],parameters['alpha_minus'])*pe,0)
        last=np.where(valid,a,last);last_gain=np.where(valid,gain,last_gain);previous_valid=valid
    values=np.divide(counts,denoms,out=np.full_like(counts,np.nan),where=denoms>0)
    return np.column_stack([score,values])


def actor_job(payload):
    spec,training,history,source,pooled,repeats,seed=payload
    expected_score=source['MAB_FinalAccumulatedPoints']
    require(sum(r['outcome'] for r in history)==history[-1]['score_after']==expected_score,'Empirical score does not match recorded rewards')
    # Full-data likelihood checks reconstruction; chronological prediction uses
    # the separate frozen training-only fit, not the full-data actor.
    pars=spec['task_models']['MAB'];nll,_=mab_empirical.nll_gradient([pars[k] for k in ('alpha_plus','alpha_minus','beta')],history)
    empirical=metrics('MAB',history,pars);prediction,_=predict('MAB',history,training['task_models']['MAB'],150)
    variant_rows=[];arrays={}
    for variant in VARIANTS:
        parameters=copy.deepcopy(pars);omission=spec['baseline_omission']['MAB']
        if variant.endswith('_pooled'):parameters[variant[:-7]]=pooled[variant[:-7]]
        if variant=='omission_zero':omission=0
        if variant=='training_fit':parameters=training['task_models']['MAB'];omission=training['baseline_omission']['MAB']
        values=simulate(spec,parameters,repeats,seed,omission);arrays[variant]=values
        for j,name in enumerate(METRICS):
            v=values[:,j];v=v[np.isfinite(v)]
            variant_rows.append({'variant':variant,'metric':name,'mean':float(v.mean()) if len(v) else None,
                'sd':float(v.std(ddof=1)) if len(v)>1 else None,'monte_carlo_se':float(v.std(ddof=1)/len(v)**.5) if len(v)>1 else None,
                'predictive_025':float(np.quantile(v,.025)) if len(v) else None,'predictive_975':float(np.quantile(v,.975)) if len(v) else None})
    return {'participant':spec['id'],'profile':spec['original_profile'],'split':spec['provenance']['split'],'empirical':empirical,
        'empirical_score':expected_score,'full_fit_nll':nll,'chronological_prediction':prediction,'sensitivities':variant_rows},arrays


def analyse(root,manifest,rows):
    people=manifest['people'];groups=[];contrasts=[]
    for scope in ('all','development','evaluation'):
        for profile in (*dict.fromkeys(p['original_profile'] for p in people),'all'):
            ids=[p['id'] for p in people if (scope=='all' or p['split']==scope) and (profile=='all' or p['original_profile']==profile)]
            done=[i for i in ids if i in rows]
            if len(done)!=len(ids) or not done:continue
            for variant in VARIANTS:
                arrays=np.stack([np.load(root/'jobs'/i/'draws.npz')[variant] for i in done])
                scores=arrays[:,:,0].mean(axis=0)
                groups.append({'scope':scope,'profile':profile,'variant':variant,'actors':len(done),'empirical_score':mean(rows[i]['empirical_score'] for i in done),
                    'simulation_score':float(scores.mean()),'group_mean_mcse':float(scores.std(ddof=1)/len(scores)**.5),
                    'fresh_group_mean_025':float(np.quantile(scores,.025)),'fresh_group_mean_975':float(np.quantile(scores,.975)),
                    'behaviour_means':{m:float(np.nanmean(arrays[:,:,j])) for j,m in enumerate(METRICS)}})
    if len(rows)==len(people):
        for variant in VARIANTS:
            by={p:np.stack([np.load(root/'jobs'/a['id']/'draws.npz')[variant][:,0] for a in people if a['original_profile']==p]).mean(axis=0)
                for p in ('Dual-regime','Low-expression')}
            gap=by['Dual-regime']-by['Low-expression'];triple=gap[:len(gap)//3*3].reshape(-1,3).mean(axis=1)
            contrasts.append({'variant':variant,'empirical_dual_minus_low':2070,'mean_dual_minus_low':float(gap.mean()),
                'fraction_three_repeat_reversals':float(np.mean(triple<0)),
                'fraction_three_repeat_gaps_at_least_original_reversal':float(np.mean(triple<=-1143.333333333334)),
                'independent_three_repeat_batches':len(triple)})
    result={'version':VERSION,'complete':len(rows)==len(people),'actors_completed':len(rows),'actors_expected':len(people),
        'groups':groups,'dual_low_sensitivities':contrasts,'individual':list(rows.values()),
        'limits':['Sensitivity substitutions are diagnostics, not selected replacement models or fit-uncertainty intervals.',
            'Original empirical schedules are unavailable. Fresh-run discrepancies do not isolate environment realisation from model misspecification.',
            'Original profile labels were derived from historical data; regeneration need not reproduce their exact ordering.',
            'Training-only chronological prediction uses earlier observed test feedback. These already examined cohorts are not external validation.',
            'Fitted parameter uncertainty and alternate cognitive models remain follow-up work; no group-score matching is imposed.']}
    pilot.write(root/'analysis.json',result);pilot.write(root/'status.json',{'status':'complete' if result['complete'] else 'incomplete','completed_jobs':len(rows),'total_jobs':len(people)})
    return result


def run(inputs,output,workers=64,repeats=1536,max_jobs=None,cohort_selection="all"):
    from pilot_parallel import lease
    root=Path(output);root.mkdir(parents=True,exist_ok=True);inputs=Path(inputs)
    require(type(repeats) is int and repeats>=6 and repeats%3==0,'Use a multiple of three repetitions, at least six')
    require(1<=workers<=min(64,os.cpu_count() or 1),'Invalid worker count')
    with lease(root/'.runner.lock'):
        names=('participants.all.json','participants.all.training.json','cohort.json','observations.json','source_measures.json','bundle_manifest.json')
        bound={name:sha(inputs/name) for name in names};runtime=pilot.implementation()
        source={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('audit_reconstruction_concerns.py')]}
        actors=pilot.read(inputs/'participants.all.json');training={a['id']:a for a in pilot.read(inputs/'participants.all.training.json')}
        cohort=pilot.read(inputs/'cohort.json');history=pilot.read(inputs/'observations.json')['MAB'];measures=pilot.read(inputs/'source_measures.json')
        from socratic_prototype.research_cohort import select as select_cohort,evidence as cohort_evidence
        actors=select_cohort(actors,cohort_selection)
        selected_ids={a['id'] for a in actors}
        cohort['people']=[p for p in cohort['people'] if p['id'] in selected_ids]
        exclusion_audit=cohort_evidence(pilot.read(inputs/'observations.json')) if cohort_selection=='common60' else None
        amap={a['id']:a for a in actors}
        for person in cohort['people']:
            a=amap[person['id']];sid=person['source_id'];pars=a['task_models']['MAB']
            require(pars==person['mab_supplied'],'Imported MAB parameters differ from supplied fits')
            nll,_=mab_empirical.nll_gradient([pars[k] for k in ('alpha_plus','alpha_minus','beta')],history[sid])
            require(abs(nll-person['mab_fit_diagnostics']['NLL'])<1e-6,'Full-data RW likelihood differs from supplied fit')
        mpath=root/'manifest.json'
        if mpath.exists():
            m=pilot.read(mpath);require(m['inputs']==bound and m['implementation']==runtime and m['coordinator']==source and m['repeats']==repeats and m.get('cohort_selection','all')==cohort_selection,'Frozen fidelity inputs/runtime/repetitions changed')
        else:
            require(not any(p.name!='.runner.lock' for p in root.iterdir()),'Use an empty output directory')
            original=pilot.read(inputs/'bundle_manifest.json')
            for n in names[:-1]:require(bound[n]==original['files'][n],'Original empirical input changed: '+n)
            m={'version':VERSION,'inputs':bound,'implementation':runtime,'coordinator':source,'repeats':repeats,'people':cohort['people'],'cohort_selection':cohort_selection,'exclusion_audit':exclusion_audit,'vector_verification':verify_vector(actors)}
            pilot.write(mpath,m)
        require(m['version']==VERSION,'Unknown fidelity manifest')
        pooled={k:median(a['task_models']['MAB'][k] for a in actors) for k in ('alpha_plus','alpha_minus','beta')}
        rows={};pending=[]
        for a in actors:
            job=root/'jobs'/a['id'];result=job/'result.json'
            if result.exists():
                value=pilot.read(result);require(value['manifest_sha256']==pilot.fingerprint(m) and value['draws_sha256']==sha(job/'draws.npz') and value['sha256']==pilot.fingerprint(value['result']),'Fidelity checkpoint changed')
                rows[a['id']]=value['result'];continue
            sid=a['provenance']['source_id'];seed=int(hashlib.sha256(('mab-fidelity-20261123:'+a['id']).encode()).hexdigest()[:16],16)
            pending.append((a,training[a['id']],history[sid],measures[sid],pooled,repeats,seed))
        if max_jobs:pending=pending[:max_jobs]
        analyse(root,m,rows)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(actor_job,item):item[0]['id'] for item in pending}
            for f in as_completed(futures):
                result,arrays=f.result();identifier=futures[f];job=root/'jobs'/identifier;job.mkdir(parents=True,exist_ok=True)
                tmp=job/'draws.tmp.npz';np.savez_compressed(tmp,**arrays);tmp.replace(job/'draws.npz')
                pilot.write(job/'result.json',{'manifest_sha256':pilot.fingerprint(m),'draws_sha256':sha(job/'draws.npz'),'sha256':pilot.fingerprint(result),'result':result})
                rows[identifier]=result;analyse(root,m,rows);print('Complete',len(rows),'/',len(actors),identifier,flush=True)
        return analyse(root,m,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,default=Path('socratic_prototype/data/empirical_20261105_v2'))
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=min(64,os.cpu_count() or 1));p.add_argument('--repeats',type=int,default=1536);p.add_argument('--max-jobs',type=int)
    p.add_argument('--cohort',choices=('all','common60'),default='all')
    a=p.parse_args();run(a.inputs,a.output_dir,a.workers,a.repeats,a.max_jobs,a.cohort)
