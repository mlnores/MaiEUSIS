#!/usr/bin/env python3
"""Frozen task-structured MAB fidelity comparison. No AI assistance.

Stages: prepare, preflight, fit (train/full), predict, simulate, recover, verify, export.
Population locations and attention emissions use fitting-prefix data only.
Full-history reconstruction is separately labeled and never scores prediction.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import copy
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from statistics import mean

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime' if (ROOT/'runtime').exists() else ROOT))
from socratic_prototype.reconstruction import mab_structure as model

VERSION='mab-fidelity-v2-pilot-1.0'
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')


def require(ok,msg):
    if not ok:raise ValueError(msg)


def read(p):return json.loads(Path(p).read_text())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def seal(v):return {**v,'sha256':digest(v)}


def checked(v):
    require(v['sha256']==digest({k:x for k,x in v.items() if k!='sha256'}),'Broken checkpoint seal');return v


def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def implementation():
    root=Path(model.__file__).resolve().parents[1]
    files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and
           p.suffix in ('.py','.json','.ttl') and 'data' not in p.relative_to(root).parts}
    return {'runner_sha256':sha(__file__),'runtime_files':files,'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


@contextlib.contextmanager
def lease(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another coordinator owns '+str(p))
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def prepare(root,inputs,engineering=False,starts=3,maxiter=250,rounds=2,repeats=256,recovery_repeats=8):
    root=Path(root).resolve();inputs=Path(inputs).resolve()
    require(not root.exists() or not any(root.iterdir()),'Prepare a new empty run directory')
    actors=read(inputs/'participants.json');source=read(inputs/'observations.json')
    histories=source.get('MAB',source)
    require(len(actors)==60 and len({a['id'] for a in actors})==60,'Use the common-60 cohort')
    require(not any(a['provenance']['source_id'] in ('E002','E003') for a in actors),'Excluded participants reappeared')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in PROFILES]
    if engineering:actors=[a for a in actors if a['id'] in fixtures]
    rows={a['id']:model.canonical(histories[a['provenance']['source_id']]) for a in actors}
    require(all(len(h)==200 for h in rows.values()),'Each actor needs all 200 MAB observations')
    require(starts>=1 and maxiter>=1 and rounds>=1 and repeats>=1 and recovery_repeats>=1,'Positive frozen compute settings required')
    cfg={'variants':list(model.VARIANTS),'training_cutoff':150,'starts':starts,'maxiter':maxiter,'pooling_rounds':rounds,
         'simulation_repeats':repeats,'recovery_repeats':recovery_repeats,'recovery_participants':fixtures,
         'seed':'structured-mab-20261129-v1','cohort':'common60','profile_labels_used_for_fitting':False,
         'selection':'No automatic actor promotion; predictive comparison and conditional recovery are descriptive.'}
    m={'version':VERSION,'model_version':model.VERSION,'engineering':engineering,'configuration':cfg,
       'settings':model.SETTINGS,'bounds':model.BOUNDS,'prior_scales':model.PRIOR_SCALES,
       'global_default':model.GLOBAL_DEFAULT,'global_scales':model.GLOBAL_SCALES,
       'implementation':implementation(),'inputs_sha256':{n:sha(inputs/n) for n in ('participants.json','observations.json')},
       'input_provenance':read(inputs/'PROVENANCE.json') if (inputs/'PROVENANCE.json').exists() else {'notice':'No additional source provenance supplied'},
       'actor_sha256':digest(actors),'histories_sha256':digest(rows),
       'scope':'MAB reconstruction only. Research-only joint sampler; not compatible with the legacy independent-omission assistance actor interface.',
       'limits':['Attention states are statistical hypotheses, not diagnoses. Recorded RT is conditional on response status and not a physical deadline simulator.',
                 'No actual reversal labels, profile scores, future outcomes or current RT enter pre-choice predictions.',
                 'Pooling scales, attention-state count and adaptation/count time constants are frozen assumptions.',
                 'Recovery conditions on estimated population hyperparameters; it does not recover their uncertainty.',
                 'Fresh simulations condition on point fits; they do not propagate fitted-parameter uncertainty.',
                 'The cohort and profile solution were previously examined; this is internal predictive evaluation, not external human validation.']}
    root.mkdir(parents=True,exist_ok=True);write(root/'participants.json',actors);write(root/'histories.json',rows);write(root/'manifest.json',seal(m))
    return checked(read(root/'manifest.json'))


def load(root):
    root=Path(root);m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['model_version']==model.VERSION,'Version mismatch')
    require(m['implementation']==implementation(),'Frozen code or dependencies changed')
    require(digest(read(root/'participants.json'))==m['actor_sha256'] and digest(read(root/'histories.json'))==m['histories_sha256'],'Frozen inputs changed')
    return m,read(root/'participants.json'),read(root/'histories.json')


def seed(*values):return int(digest(list(values))[:16],16)%(2**32)


def summary_score(score):return {k:score[k] for k in ('joint_nll','components','counts')}


def preflight(root):
    m,actors,histories=load(root);worst=0.;fit_checks=[]
    from socratic_prototype.tasks import mab_empirical as legacy
    import numpy as np
    for actor in actors:
        if actor['id'] not in m['configuration']['recovery_participants']:continue
        h=histories[actor['id']];prefix=h[:150];prior=model.default_prior([prefix])
        for variant in model.VARIANTS:
            p={k:prior[k] for k in model.names(variant)}
            if 'S' in model.mechanisms(variant):p['adaptation_gain']=.5
            if 'H' in model.mechanisms(variant):p.update(repetition=.3,reward_repetition=-.2,exploration=.4)
            short=prefix[:12];r=model.likelihood(short,variant,p,model.GLOBAL_DEFAULT,True)
            for j,key in enumerate((*model.names(variant),*model.GLOBAL_NAMES)):
                plus=p.copy();minus=p.copy();gp=model.GLOBAL_DEFAULT.copy();gm=gp.copy()
                if key in p:plus[key]+=1e-5;minus[key]-=1e-5
                else:gp[key]+=1e-5;gm[key]-=1e-5
                fd=(model.likelihood(short,variant,plus,gp)['joint_nll']-model.likelihood(short,variant,minus,gm)['joint_nll'])/2e-5
                error=abs(fd-r['gradient'][j]);worst=max(worst,error);require(error<1e-5,'Joint gradient preflight failed')
            poisoned=copy.deepcopy(h);poisoned[151]['outcome']=100 if h[151]['outcome']==0 else -h[151]['outcome'];poisoned[150]['response_ms']=3500
            a=model.likelihood(h,variant,p,trace=True)['predictions'];b=model.likelihood(poisoned,variant,p,trace=True)['predictions']
            require(a[:151]==b[:151],'Current/future RT or feedback entered a prediction')
        p={k:prior[k] for k in model.names('M0')};pars={'alpha_plus':float(model.expit(p['alpha_plus_logit'])),
            'alpha_minus':float(model.expit(p['alpha_minus_logit'])),'beta':math.exp(p['log_beta'])}
        f=model.Filter('M0',p);past=[]
        for row in prefix:
            expected=legacy.probabilities(legacy.values(past,pars),pars['beta']);pred=f.predict(row['index'])
            require(np.allclose(pred['conditional_choices'],[expected[a] for a in legacy.ARMS],atol=1e-13,rtol=1e-13),'Nested RW preflight failed')
            f.observe(row);past.append(row)
        fit=model.fit(prefix,'OHCB',prior,starts=1,maxiter=max(250,m['configuration']['maxiter']),seed=seed(actor['id'],'preflight'))
        require(fit['converged'],'Full mechanism preflight optimizer did not converge')
        fit_checks.append({'participant':actor['id'],'iterations':fit['iterations'],'converged':True})
        print('Preflight passed',actor['id'],flush=True)
    require(len(fit_checks)==4,'One development fixture per profile required')
    value=seal({'manifest_sha256':m['sha256'],'ready':True,'maximum_gradient_error':worst,
                'nested_rw_checked':True,'prefix_information_boundary_checked':True,'full_mechanism_fits':fit_checks})
    write(Path(root)/'preflight.json',value);return value


def gate(root,m):
    g=checked(read(Path(root)/'preflight.json'));require(g['ready'] and g['manifest_sha256']==m['sha256'],'Run this frozen manifest\'s preflight first')


def fit_worker(payload):
    identity,h,variant,prior,population,cfg,role,initial=payload
    cutoff=cfg['training_cutoff'] if role=='train' else 200
    result=model.fit(h[:cutoff],variant,prior,population,starts=cfg['starts'],maxiter=cfg['maxiter'],seed=seed(identity,variant,role),initial=initial)
    require(result['converged'],'No converged fit: '+identity+' '+variant+' '+role+' '+str(result['optimizer_messages']))
    if role=='train':result['prediction']=summary_score(model.likelihood(h,variant,result['parameters'],population,cutoff=cutoff))
    return result


def fit_path(root,role,variant):return Path(root)/'fits'/role/variant/'model.json'


def fit_stage(root,workers,role):
    root=Path(root);m,actors,histories=load(root);gate(root,m);cfg=m['configuration'];cutoff=150 if role=='train' else 200
    base=model.default_prior([h[:cutoff] for h in histories.values()]);results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for variant in cfg['variants']:
            target=fit_path(root,role,variant)
            if target.exists():
                result=checked(read(target));require(result['manifest_sha256']==m['sha256'],'Fit scope mismatch');results.append(result);continue
            population=dict(model.GLOBAL_DEFAULT);prior=dict(base);previous={};trace=[]
            for iteration in range(cfg['pooling_rounds']+1):
                final=iteration==cfg['pooling_rounds'];label='final' if final else 'round-'+str(iteration)
                stamp=digest({'manifest':m['sha256'],'role':role,'variant':variant,'iteration':iteration,'prior':prior,'population':population})
                found={};futures={}
                for actor in actors:
                    identity=actor['id'];path=target.parent/label/(identity+'.json')
                    if path.exists():
                        old=checked(read(path));require(old['scope']==stamp,'Pooling checkpoint changed');found[identity]=old['fit'];continue
                    payload=(identity,histories[identity],variant,prior,population,cfg,role,previous.get(identity,{}).get('parameters'))
                    futures[pool.submit(fit_worker,payload)]=(identity,path)
                for f in concurrent.futures.as_completed(futures):
                    identity,path=futures[f];found[identity]=f.result();write(path,seal({'scope':stamp,'participant':identity,'fit':found[identity]}))
                    write(root/'status.json',{'status':'running','stage':'fit','role':role,'variant':variant,'round':label,
                                              'completed_fits_in_round':len(found),'actors':len(actors),'workers':workers})
                    print(role,variant,label,len(found),'/',len(actors),identity,flush=True)
                require(len(found)==len(actors),'Incomplete population round')
                if final:
                    result=seal({'manifest_sha256':m['sha256'],'variant':variant,'role':role,'cutoff':cutoff,'prior':prior,
                                 'population':population,'actors':found,'population_trace':trace,
                                 'inference':'Partially pooled MAP with fixed prior scales and a fixed coordinate-update budget; no automatic actor promotion.'})
                    write(target,result);results.append(result);break
                step=target.parent/(label+'-population.json')
                if step.exists():
                    cached=checked(read(step));require(cached['scope']==stamp,'Population checkpoint changed')
                    prior=cached['next_prior'];population=cached['next_population'];diagnostic=cached['diagnostic']
                else:
                    ids=[a['id'] for a in actors];params=[found[i]['parameters'] for i in ids]
                    next_population,diagnostic=model.fit_population_attention([histories[i][:cutoff] for i in ids],variant,params,population)
                    require(diagnostic['converged'],'Population attention optimizer failed: '+variant)
                    prior=model.pooled_prior(params,base,variant);population=next_population
                    write(step,seal({'scope':stamp,'next_prior':prior,'next_population':population,'diagnostic':diagnostic}))
                trace.append({'iteration':iteration,'population':population,'prior':prior,'diagnostic':diagnostic});previous=found
    write(root/'status.json',{'status':'complete','stage':'fit','role':role,'models':len(results),'actors':len(actors),'engineering':m['engineering']})
    return {'models':len(results),'role':role,'actors':len(actors)}


def prediction_stage(root):
    root=Path(root);m,actors,histories=load(root);gate(root,m);individual=[]
    for variant in m['configuration']['variants']:
        fit=checked(read(fit_path(root,'train',variant)));require(fit['manifest_sha256']==m['sha256'],'Prediction fit scope')
        for actor in actors:
            identity=actor['id'];score=model.likelihood(histories[identity],variant,fit['actors'][identity]['parameters'],fit['population'],cutoff=150)
            expected=fit['actors'][identity]['prediction'];require(abs(score['joint_nll']-expected['joint_nll'])<1e-8,'Cached prediction differs')
            row={'participant':identity,'profile':actor['original_profile'],'split':actor['provenance']['split'],'variant':variant,
                 'joint_nll':score['joint_nll'],'per_trial_joint_nll':score['joint_nll']/score['counts']['trials'],'counts':score['counts']}
            for kind,count in [('choice','choices'),('omission','trials'),('rt','response_times')]:
                row[kind+'_nll']=score['components'][kind+'_nll'];n=score['counts'][count]
                row['mean_'+kind+'_nll']=score['components'][kind+'_nll']/n if n else None
            individual.append(row)
    baseline={r['participant']:r for r in individual if r['variant']=='M0'}
    for row in individual:
        b=baseline[row['participant']];require(row['counts']==b['counts'],'Candidate observation denominators differ')
        for metric in ('per_trial_joint_nll','mean_choice_nll','mean_omission_nll','mean_rt_nll'):
            row[metric+'_minus_M0']=row[metric]-b[metric] if row[metric] is not None else None
    groups=[]
    for scope,profile,variant in itertools.product(('all','development','evaluation'),(*PROFILES,'all'),m['configuration']['variants']):
        rows=[r for r in individual if r['variant']==variant and (scope=='all' or r['split']==scope) and (profile=='all' or r['profile']==profile)]
        if not rows:continue
        group={'scope':scope,'profile':profile,'variant':variant,'actors':len(rows)}
        for metric in ('per_trial_joint_nll','mean_choice_nll','mean_omission_nll','mean_rt_nll'):
            valid=[r for r in rows if r[metric] is not None];group[metric]=mean(r[metric] for r in valid) if valid else None
            group[metric+'_minus_M0']=mean(r[metric+'_minus_M0'] for r in valid) if valid else None
        groups.append(group)
    result={'manifest_sha256':m['sha256'],'engineering':m['engineering'],'individual':individual,'groups':groups,
            'limits':m['limits'],'direction':'Lower predictive NLL is better. RT density uses seconds and may have negative NLL. No score/profile ranking enters selection.'}
    write(root/'prediction.json',result);return {'actor_model_predictions':len(individual)}


def behavior(history,legacy_parameters):
    from socratic_prototype.empirical.evaluation import metrics
    result=metrics('MAB',history,legacy_parameters)
    rt=[r['response_ms'] for r in history if r['response_ms'] is not None and not r['timed_out']]
    result['mean_recorded_rt_ms']=mean(rt) if rt else None
    result['omission_pairs']=sum(a['timed_out'] and b['timed_out'] for a,b in zip(history,history[1:]))
    runs=[];last=None;n=0
    for row in history:
        choice=row['choice'] if not row['timed_out'] else None
        if choice is not None and choice==last:n+=1
        else:
            if n:runs.append(n)
            n=int(choice is not None)
        last=choice
    if n:runs.append(n)
    result['mean_choice_run_length']=mean(runs) if runs else None
    return {**result,**model.sequence_metrics(history)}


def simulation_worker(payload):
    actor,historical,variant,fit,cfg=payload;identity=actor['id'];rows=[]
    for repeat in range(cfg['simulation_repeats']):
        stream=f'{cfg["seed"]}:free:{identity}:{repeat}'
        h,_=model.simulate(variant,fit['actors'][identity]['parameters'],fit['population'],stream,[r['response_ms'] is not None for r in historical])
        rows.append({'repeat':repeat,**behavior(h,actor['task_models']['MAB'])})
    # Common original RW diagnostic defines exploration in every candidate.
    empirical=behavior([{**r,'score_after':sum(x['outcome'] for x in historical[:r['index']])} for r in historical],actor['task_models']['MAB'])
    return {'participant':identity,'profile':actor['original_profile'],'split':actor['provenance']['split'],'variant':variant,
            'empirical':empirical,'draws':rows,'means':{k:mean(r[k] for r in rows if r[k] is not None) if any(r[k] is not None for r in rows) else None for k in empirical}}


def simulation_stage(root,workers,max_jobs=None):
    root=Path(root);m,actors,histories=load(root);gate(root,m);jobs=[]
    for variant in m['configuration']['variants']:
        fit=checked(read(fit_path(root,'full',variant)));require(fit['manifest_sha256']==m['sha256'],'Simulation fit scope')
        for actor in actors:jobs.append((actor,histories[actor['id']],variant,fit,m['configuration']))
    results=run_jobs(root,m,'simulation',jobs,simulation_worker,lambda p:p[2]+'-'+p[0]['id'],workers,max_jobs)
    groups=[]
    for profile,variant in itertools.product((*PROFILES,'all'),m['configuration']['variants']):
        rows=[r for r in results if r['variant']==variant and (profile=='all' or r['profile']==profile)]
        if not rows:continue
        keys=rows[0]['means'];group={'profile':profile,'variant':variant,'actors':len(rows),'metrics':{}}
        for metric in keys:
            valid=[r for r in rows if r['means'][metric] is not None and r['empirical'][metric] is not None]
            if valid:group['metrics'][metric]={'observed_mean':mean(r['empirical'][metric] for r in valid),'simulated_mean':mean(r['means'][metric] for r in valid),
                                              'mean_absolute_actor_error':mean(abs(r['means'][metric]-r['empirical'][metric]) for r in valid)}
        groups.append(group)
    write(root/'simulation.json',{'manifest_sha256':m['sha256'],'complete':len(results)==len(jobs),'groups':groups,
                                 'limits':m['limits'],'notice':'Fidelity is evaluated without forcing empirical profile ordering. Simulations condition on point fits.'})
    return {'completed_jobs':len(results),'total_jobs':len(jobs)}


def recovery_worker(payload):
    actor,historical,generator,fits,cfg,repeat=payload;identity=actor['id'];truth=fits[generator];mask=[r['response_ms'] is not None for r in historical]
    h,_=model.simulate(generator,truth['actors'][identity]['parameters'],truth['population'],f'{cfg["seed"]}:recovery:{identity}:{generator}:{repeat}',mask)
    candidates={}
    for variant in cfg['variants']:
        base=fits[variant];fit=model.fit(h[:150],variant,base['prior'],base['population'],starts=cfg['starts'],maxiter=cfg['maxiter'],seed=seed(identity,generator,repeat,variant))
        require(fit['converged'],'Conditional recovery fit failed: '+variant)
        score=model.likelihood(h,variant,fit['parameters'],base['population'],cutoff=150)
        candidates[variant]={'parameters':fit['parameters'],'prediction':summary_score(score),'converged':True}
    best=min(r['prediction']['joint_nll'] for r in candidates.values());winners=[v for v,r in candidates.items() if abs(r['prediction']['joint_nll']-best)<1e-8]
    recovered=candidates[generator]['parameters'];actual=truth['actors'][identity]['parameters']
    return {'participant':identity,'generator':generator,'repeat':repeat,'winners':winners,'candidates':candidates,
            'individual_parameter_errors':{k:recovered[k]-actual[k] for k in actual},
            'notice':'Conditional recovery: candidate population parameters/prior locations fixed from real training fits. Not recovery of population hyperparameters or external validation.'}


def recovery_stage(root,workers,max_jobs=None):
    root=Path(root);m,actors,histories=load(root);gate(root,m);cfg=m['configuration']
    fits={v:checked(read(fit_path(root,'train',v))) for v in cfg['variants']}
    require(all(f['manifest_sha256']==m['sha256'] for f in fits.values()),'Recovery fit scope')
    jobs=[(a,histories[a['id']],v,fits,cfg,r) for a in actors if a['id'] in cfg['recovery_participants'] for v in cfg['variants'] for r in range(cfg['recovery_repeats'])]
    result=run_jobs(root,m,'recovery',jobs,recovery_worker,lambda p:p[2]+'-'+p[0]['id']+'-'+str(p[-1]),workers,max_jobs)
    confusion={g:{v:0. for v in cfg['variants']} for g in cfg['variants']}
    for r in result:
        for winner in r['winners']:confusion[r['generator']][winner]+=1/len(r['winners'])
    write(root/'recovery.json',{'manifest_sha256':m['sha256'],'complete':len(result)==len(jobs),'completed_jobs':len(result),'total_jobs':len(jobs),
                              'conditional_model_confusion':confusion,'limits':m['limits'],
                              'notice':'Ambiguous recovery must be reported; no automatic attention/strategy interpretation or actor promotion.'})
    return {'completed_jobs':len(result),'total_jobs':len(jobs)}


def close(a,b,where='verification'):
    if isinstance(a,bool) or isinstance(b,bool):require(type(a) is type(b) and a==b,where)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        require(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8),where+' numeric')
    elif isinstance(a,dict) and isinstance(b,dict):
        require(a.keys()==b.keys(),where+' keys')
        for k in a:close(a[k],b[k],where+'.'+str(k))
    elif isinstance(a,list) and isinstance(b,list):
        require(len(a)==len(b),where+' length')
        for x,y in zip(a,b):close(x,y,where)
    else:require(a==b,where)


def verify_simulation_worker(payload):
    job,path=payload;actual=simulation_worker(job);expected=checked(read(path))['result'];close(actual,expected,'Fresh-run replay')
    return len(actual['draws'])*200


def verification_stage(root,workers):
    import numpy as np
    root=Path(root);m,actors,histories=load(root);gate(root,m);cfg=m['configuration'];fitted={}
    for role in ('train','full'):
        fitted[role]={v:checked(read(fit_path(root,role,v))) for v in cfg['variants']}
        for variant,fit in fitted[role].items():
            require(fit['manifest_sha256']==m['sha256'] and set(fit['actors'])==set(histories),'Complete fit grid required')
            for actor in actors:
                identity=actor['id'];saved=fit['actors'][identity];score=model.likelihood(histories[identity][:fit['cutoff']],variant,saved['parameters'],fit['population'])
                close(summary_score(score),{k:saved[k] for k in ('joint_nll','components','counts')},'Fitted likelihood replay')
                penalty=.5*sum(((saved['parameters'][k]-fit['prior'][k])/model.PRIOR_SCALES[k])**2 for k in model.names(variant))
                close(score['joint_nll']+penalty,saved['objective'],'MAP objective replay')
    require(read(root/'simulation.json')['complete'] and read(root/'recovery.json')['complete'],'Complete simulations and recovery before verification')
    simulation_jobs=[]
    for variant in cfg['variants']:
        for actor in actors:
            path=root/'simulation/jobs'/(variant+'-'+actor['id']+'.json')
            saved=checked(read(path));require(saved['manifest_sha256']==m['sha256'],'Simulation checkpoint scope')
            simulation_jobs.append(((actor,histories[actor['id']],variant,fitted['full'][variant],cfg),str(path)))
    simulated_trials=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i,count in enumerate(pool.map(verify_simulation_worker,simulation_jobs),1):
            simulated_trials+=count
            if i%10==0 or i==len(simulation_jobs):print('Verified free-run packages',i,'/',len(simulation_jobs),flush=True)
    recovery_cases=0;recovery_predictions=0
    for actor in actors:
        identity=actor['id']
        if identity not in cfg['recovery_participants']:continue
        for generator in cfg['variants']:
            truth=fitted['train'][generator]
            for repeat in range(cfg['recovery_repeats']):
                path=root/'recovery/jobs'/(generator+'-'+identity+'-'+str(repeat)+'.json');saved=checked(read(path))
                require(saved['manifest_sha256']==m['sha256'],'Recovery checkpoint scope');r=saved['result']
                h,_=model.simulate(generator,truth['actors'][identity]['parameters'],truth['population'],f'{cfg["seed"]}:recovery:{identity}:{generator}:{repeat}',[x['response_ms'] is not None for x in histories[identity]])
                require(set(r['candidates'])==set(cfg['variants']),'Recovery candidate grid')
                for variant,fit in r['candidates'].items():
                    score=model.likelihood(h,variant,fit['parameters'],fitted['train'][variant]['population'],cutoff=150)
                    close(summary_score(score),fit['prediction'],'Recovery prediction replay');recovery_predictions+=1
                best=min(c['prediction']['joint_nll'] for c in r['candidates'].values())
                require(r['winners']==[v for v,c in r['candidates'].items() if abs(c['prediction']['joint_nll']-best)<1e-8],'Recovery winner mismatch')
                close(r['individual_parameter_errors'],{k:r['candidates'][generator]['parameters'][k]-v for k,v in truth['actors'][identity]['parameters'].items()},'Recovery parameter errors')
                recovery_cases+=1
    prediction_stage(root)
    digests={str(p.relative_to(root)):sha(p) for p in root.rglob('*.json') if p.name not in ('VERIFICATION.json','status.json')}
    value=seal({'manifest_sha256':m['sha256'],'verified':True,'engineering':m['engineering'],
                'fit_models_replayed':2*len(cfg['variants'])*len(actors),'free_simulation_trials_replayed':simulated_trials,
                'recovery_cases_replayed':recovery_cases,'recovery_predictions_replayed':recovery_predictions,
                'files_sha256':digests,'limits':'Numerical replay and conditional recovery; no ontology/assistance/human-response validation or automatic actor promotion.'})
    write(root/'VERIFICATION.json',value);return {k:v for k,v in value.items() if k!='files_sha256'}


def run_jobs(root,m,stage,jobs,function,key,workers,max_jobs):
    done=[];pending=[]
    for job in jobs:
        path=root/stage/'jobs'/(key(job)+'.json')
        if path.exists():
            saved=checked(read(path));require(saved['manifest_sha256']==m['sha256'],'Wrong stage checkpoint');done.append(saved['result'])
        else:pending.append((job,path))
    if max_jobs is not None:require(max_jobs>0,'Positive job limit required');pending=pending[:max_jobs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        fs={pool.submit(function,job):path for job,path in pending}
        for f in concurrent.futures.as_completed(fs):
            r=f.result();write(fs[f],seal({'manifest_sha256':m['sha256'],'result':r}));done.append(r)
            write(root/'status.json',{'status':'running','stage':stage,'completed_jobs':len(done),'total_jobs':len(jobs),'workers':workers,'engineering':m['engineering']})
            print(stage,len(done),'/',len(jobs),fs[f].stem,flush=True)
    write(root/'status.json',{'status':'complete' if len(done)==len(jobs) else 'incomplete','stage':stage,'completed_jobs':len(done),'total_jobs':len(jobs),'engineering':m['engineering']})
    return done


def export(root,output):
    root=Path(root);m,actors,h=load(root);gate(root,m);output=Path(output).resolve()
    require(not output.exists() and not Path(str(output)+'.sha256').exists(),'Use a fresh export filename')
    require(root.resolve() not in output.parents,'Export outside the run directory')
    verification=checked(read(root/'VERIFICATION.json'))
    require(verification['verified'] and verification['manifest_sha256']==m['sha256'],'Run numerical verification before export')
    for rel,h in verification['files_sha256'].items():require(sha(root/rel)==h,'Verified results changed: '+rel)
    for name in ('simulation.json','recovery.json'):
        result=read(root/name);require(result['complete'] and result['manifest_sha256']==m['sha256'],'Complete '+name+' before export')
    with tempfile.TemporaryDirectory(prefix='dynamic-export-') as td:
        stage=Path(td)/'fidelity-v2-mab-results';shutil.copytree(root,stage,ignore=shutil.ignore_patterns('*.lock','*.tmp'))
        runtime=Path(model.__file__).resolve().parents[1]
        for rel in m['implementation']['runtime_files']:
            target=stage/'provenance/runtime/socratic_prototype'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/rel,target)
        target=stage/'provenance/scripts';target.mkdir(parents=True);shutil.copy2(__file__,target/Path(__file__).name)
        paths=sorted(p for p in stage.rglob('*') if p.is_file())
        (stage/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in paths))
        with tarfile.open(output,'w:gz') as tf:tf.add(stage,arcname=stage.name)
    Path(str(output)+'.sha256').write_text(sha(output)+'  '+output.name+'\n')
    return {'archive':str(output),'sha256':sha(output),'engineering':m['engineering']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('prepare','preflight','fit','predict','simulate','recover','verify','export'),required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    p.add_argument('--engineering',action='store_true');p.add_argument('--workers',type=int,default=2);p.add_argument('--role',choices=('train','full'),default='train')
    p.add_argument('--starts',type=int,default=3);p.add_argument('--maxiter',type=int,default=500);p.add_argument('--pooling-rounds',type=int,default=2)
    p.add_argument('--repeats',type=int,default=256);p.add_argument('--recovery-repeats',type=int,default=8);p.add_argument('--max-jobs',type=int);p.add_argument('--archive',type=Path)
    a=p.parse_args();require(1<=a.workers<=min(64,os.cpu_count() or 1),'Invalid worker count');root=a.output_dir.resolve()
    with lease(root/'.runner.lock'):
        try:
            if a.stage=='prepare':
                # The active lock is the only permitted pre-existing file.
                require(not any(x.name!='.runner.lock' for x in root.iterdir()),'Prepare into an empty new directory')
                result=prepare_locked(root,a)
            elif a.stage=='preflight':result=preflight(root)
            elif a.stage=='fit':result=fit_stage(root,a.workers,a.role)
            elif a.stage=='predict':result=prediction_stage(root)
            elif a.stage=='simulate':result=simulation_stage(root,a.workers,a.max_jobs)
            elif a.stage=='recover':result=recovery_stage(root,a.workers,a.max_jobs)
            elif a.stage=='verify':result=verification_stage(root,a.workers)
            else:
                require(a.archive is not None,'Supply --archive');result=export(root,a.archive)
            m,_,_=load(root)
            stages={}
            for role in ('train','full'):
                stages['fit_'+role]=all(fit_path(root,role,v).exists() for v in m['configuration']['variants'])
            stages['preflight']=(root/'preflight.json').exists() and checked(read(root/'preflight.json'))['ready']
            for name in ('prediction','simulation','recovery'):
                path=root/(name+'.json');stages[name]=path.exists() and (name=='prediction' or read(path)['complete'])
            stages['verification']=(root/'VERIFICATION.json').exists() and checked(read(root/'VERIFICATION.json'))['verified']
            stage_complete=not ('completed_jobs' in result and result['completed_jobs']!=result['total_jobs'])
            write(root/'status.json',{'status':'complete' if all(stages.values()) else 'incomplete','last_stage':a.stage,
                                      'stage_status':'complete' if stage_complete else 'incomplete','stages':stages,'engineering':m['engineering']})
            print(json.dumps(result,indent=2),flush=True)
        except BaseException as error:
            if (root/'manifest.json').exists():write(root/'status.json',{'status':'failed','stage':a.stage,'error':str(error)})
            raise


def prepare_locked(root,args):
    """Build atomically in a sibling directory while retaining the run lease."""
    with tempfile.TemporaryDirectory(prefix='dynamic-prepare-',dir=root.parent) as td:
        stage=Path(td)/'run'
        result=prepare(stage,args.inputs,args.engineering,args.starts,args.maxiter,args.pooling_rounds,args.repeats,args.recovery_repeats)
        for p in stage.iterdir():shutil.move(str(p),root/p.name)
    return {'prepared':str(root),'manifest_sha256':result['sha256'],'engineering':result['engineering']}


if __name__=='__main__':main()
