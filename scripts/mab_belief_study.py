#!/usr/bin/env python3
"""Frozen minimal task-structured MAB belief experiment with full replay."""
import argparse
import concurrent.futures
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import mab_belief_models as policy
import mab_belief_simulation as simulation
import mab_belief_summary as summary
import mab_omission_model as head
import mab_refit_metrics as values
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/profile-fidelity-v2/demographic-profiles-20261202'
OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-belief-learning-20261202'
VERSION='mab-learned-belief-study-1.0'
CUTOFFS=(100,125,150,175,200)
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    modules=(__file__,policy.__file__,simulation.__file__,summary.__file__,policy.original.__file__,policy.original.policy.__file__,simulation.original.__file__,simulation.original.archived.__file__,
        simulation.original.archived.models.__file__,head.__file__,values.__file__,source_helpers.__file__,source_helpers.diagnostic.__file__,helper.__file__,summary.confidence.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in modules},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def prepare(root,engineering):
    m,v=checked(read(SOURCE/'manifest.json')),checked(read(SOURCE/'VERIFICATION.json'))
    require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Use verified scientific source')
    for name,value in v['files_sha256'].items():require(sha(SOURCE/name)==value,'Source changed: '+name)
    require(implementation()['packages']==m['implementation']['packages'],'Use frozen .venv numerical packages')
    require(not root.exists() or not any(root.iterdir()),'Prepare a new empty directory')
    actors=[a for a in read(SOURCE/'inputs/participants.json') if not engineering or a['id'] in m['configuration']['fixtures']];ids=[a['id'] for a in actors]
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/MAB-histories.json',root/'inputs/histories.json')
    for fold in range(5):
        for cutoff in CUTOFFS:
            job=source_helpers.read_job(SOURCE/'jobs'/f'train-MAB-{fold}-{cutoff}.json.gz')['result']
            write(root/'inputs'/f'prior-{fold}-{cutoff}.json',seal({'training_ids':job['training_ids'],'prior':job['cohort_fit']['final_prior']}))
    for who in ids:
        j=source_helpers.read_job(SOURCE/'jobs'/f'evaluate-MAB-{who}.json.gz')['result'];r=j['models']['pooled']
        write(root/'inputs'/f'reference-{who}.json',seal({'fold':j['fold'],'parameters':r['parameters'],'omission_heads':r['omission_heads'],'source_fresh_mean_score':mean(d['score'] for d in r['fresh'])}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    shutil.copyfile(ROOT/'deployment/mab-belief-learning/DESIGN.txt',root/'provenance/DESIGN.txt')
    write(root/'provenance/source-manifest.json',m);write(root/'provenance/source-verification.json',v)
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'variants':list(policy.VARIANTS),'cutoffs':list(CUTOFFS),'fresh_repeats':4 if engineering else 256,
        'seed':m['configuration']['MAB_seed'],'fold_assignment':m['configuration']['fold_assignment'],'primary':[150,200]},'implementation':implementation(),'files_sha256':files,
        'limits':['Internal exploratory study in the previously examined cohort, not independent human validation.',
            'Known phase boundary/hazards are protocol-conditioned model assumptions; learned templates contain only first-50 chosen feedback.',
            'Fixed H-derived population priors exclude the whole target fold. New coefficient is zero-centred; no candidate-specific population refits.',
            'Frozen payoff templates and one additive belief-value coefficient are a limited mechanistic test, not all possible structured learners.',
            'Shared timeout head fixed across conditions; full-history reconstruction is separate from chronological prediction.',
            'Intervals condition on fits and omit model-selection/fitting uncertainty. Primary and rolling scopes overlap. No assistance-response gains or actor promotion.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(ids),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen belief code/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen belief input changed: '+name)
    return m,read(root/'inputs/participants.json')


def score(model,variant,history,p,intercept,slope,cutoff,end,task_values):
    data=policy.design(model,history,end,variant);r=policy.evaluate(model,variant,np.array([p[k] for k in policy.names(model,variant)]),data)
    selected=np.flatnonzero(data['eligible']&(np.arange(end)>=cutoff));chosen=data['actions'][selected];prob=r['probabilities'];loss=-np.log(prob[selected,chosen])
    timing=np.flatnonzero(data['timing']&(np.arange(end)>=cutoff));x=data['log_rt'][timing];sigma=math.exp(p['log_rt_scale'])
    rt=x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-r['rt_locations'][timing])/sigma)**2
    miss=data['missed'][cutoff:end];om=p['omission_logit'];old_nll=float(np.sum(np.logaddexp(0,om)-miss*om))
    base={'cutoff':cutoff,'end':end,'choice_loss':float(loss.mean()),'brier':float(np.mean(np.sum((prob[selected]-np.eye(6)[chosen])**2,axis=1))),
        'rt_loss':float(rt.mean()) if len(rt) else None,'joint_loss':float((loss.sum()+rt.sum()+old_nll)/(end-cutoff)),
        'choice_count':len(selected),'rt_count':len(timing),'probabilities':prob[cutoff:end].tolist(),'rt_locations':r['rt_locations'][cutoff:end].tolist(),'source_omission_nll':old_nll}
    return head.score(base,history,task_values,intercept,slope)


def participant(root,who,replay=False):
    m,actors=load(root);cfg=m['configuration'];model=source_helpers.frozen_model(root);history=read(root/'inputs/histories.json')[who]
    actor=next(a for a in actors if a['id']==who);reference=checked(read(root/'inputs'/f'reference-{who}.json'));fold=reference['fold']
    random=simulation.streams(model,f"{cfg['seed']}:free:{who}",cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history];task_values=values.task_values(model,history);models={}
    for variant in policy.VARIANTS:
        fits={};forecasts=[]
        for cutoff in CUTOFFS:
            training=checked(read(root/'inputs'/f'prior-{fold}-{cutoff}.json'));require(who not in training['training_ids'],'Target person leaked into population prior')
            seed=int(digest([who,cutoff,'belief-learning-common-starts-v1'])[:16],16)%2**32
            fit=policy.fit(model,history[:cutoff],variant,training['prior'],reference['parameters'][str(cutoff)],seed);fits[str(cutoff)]=fit
            if cutoff<200:forecasts.append(score(model,variant,history,fit['parameters'],*reference['omission_heads'][str(cutoff)],cutoff,cutoff+25,task_values))
        primary=score(model,variant,history,fits['150']['parameters'],*reference['omission_heads']['150'],150,200,task_values)
        p=fits['200']['parameters'];a,b=reference['omission_heads']['200'];arrays=simulation.simulate(model,variant,p,a,b,random,mask)
        check=simulation.checks(model,variant,p,a,b,random,mask,arrays);target=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        models[variant]={'fits':fits,'primary':primary,'forecasts':forecasts,'fresh':simulation.draws(arrays),'trajectory_hashes':simulation.hashes(arrays),'array_file':str(target.relative_to(root)),'scalar_reference':check}
    return {'participant':who,'profile':actor['original_profile'],'fold':fold,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),
        'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)},'models':models}


def worker(root,who,replay):
    root=Path(root);m,_=load(root);path=root/'jobs'/(who+'.json.gz')
    if path.exists() and not replay:require(source_helpers.read_job(path)['manifest_sha256']==m['sha256'],'Wrong cached belief scope');return who,sha(path)
    started=time.monotonic();value=participant(root,who,replay)
    if replay:require(source_helpers.read_job(path)['result']==value,'Complete belief replay differs: '+who)
    else:source_helpers.save_job(path,{'manifest_sha256':m['sha256'],'result':value,'elapsed_seconds':time.monotonic()-started})
    return who,sha(path)


def run(root,workers,replay):
    m,_=load(root);files={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(worker,str(root),who,replay) for who in m['configuration']['ids']]):
            who,value=f.result();files['jobs/'+who+'.json.gz']=value;write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,
                'completed_jobs':len(files),'total_jobs':len(m['configuration']['ids']),'latest_job':who,'engineering':m['engineering']});print('Replayed' if replay else 'Completed',who,flush=True)
    return files


def aggregate(root,save=True):
    m,_=load(root);s=summary.summarize(root,m,source_helpers.read_job)
    if save:write(root/'summary.json',seal(s));summary.report(root,s)
    return seal(s)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=OUTPUT);p.add_argument('--engineering',action='store_true');p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();root=args.output_dir.resolve();require(1<=args.workers<=os.cpu_count(),'Invalid workers')
    if not (root/'manifest.json').exists():prepare(root,args.engineering)
    with lease(root/'.runner.lock'):
        m,_=load(root);require(m['engineering']==args.engineering,'Engineering/scientific mode mismatch')
        if read(root/'status.json').get('verified'):
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Wrong verification scope')
            for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Verified result changed: '+name)
            print('Already complete and verified; matching results reused unchanged.');return
        try:
            run(root,args.workers,False);saved=aggregate(root);files=run(root,args.workers,True);require(saved==aggregate(root,False),'Belief aggregate replay differs')
            files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')})
            files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')});write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,
                'full_jobs_replayed':len(m['configuration']['ids']),'files_sha256':files,'scope':'Every prefix fit, scalar projection, forecast, fresh array/hash and aggregate replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(m['configuration']['ids']),'total_jobs':len(m['configuration']['ids']),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
