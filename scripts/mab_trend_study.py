#!/usr/bin/env python3
"""Frozen five-model MAB progress/pooling comparison on the common 60 cohort."""
import argparse
import concurrent.futures
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import mab_trend_models as trend
import mab_trend_simulation as simulation
import mab_trend_summary as analysis
import mab_joint_refit as original
import mab_refit_metrics as metrics
import mab_objective_fit as policy
import mab_discrepancy_study as old
import mab_discrepancy_diagnostics as environment
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'profile-fidelity-v2-received/fidelity-v2-mab-results'
PREVIOUS=ROOT/'reports/profile-fidelity-v2/mab-refit-calibration'
OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-progress-comparison'
VERSION='mab-progress-comparison-1.0'
CUTOFFS=(100,125,150,175,200)
VARIANTS=trend.VARIANTS
PROFILES=helper.PROFILES
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    files=(__file__,trend.__file__,simulation.__file__,analysis.__file__,original.__file__,metrics.__file__,policy.__file__,old.__file__,environment.__file__,helper.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in files},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def validate_source(root):
    m,v=checked(read(root/'manifest.json')),checked(read(root/'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256']==m['sha256'] and not m['engineering'],'Use verified scientific source')
    for name,expected in v['files_sha256'].items():require(sha(root/name)==expected,'Changed source artifact: '+name)
    return m,v


def prepare(root,source,previous,engineering):
    sm,sv=validate_source(source);pm,pv=validate_source(previous)
    require(pm['source_manifest_sha256']==sm['sha256'],'Source scopes differ')
    require(implementation()['packages']==sm['implementation']['packages'],'Use frozen .venv NumPy/SciPy')
    actors,histories=read(source/'participants.json'),read(source/'histories.json')
    require(len(actors)==60 and digest(actors)==sm['actor_sha256'] and digest(histories)==sm['histories_sha256'],'Changed common-60 cohort')
    require(all(a['provenance']['source_id'] not in ('E002','E003') for a in actors),'Excluded participants reappeared')
    require(not root.exists() or not any(root.iterdir()),'Use a new empty study directory')
    for protected in (source,previous):require(not root.resolve().is_relative_to(protected.resolve()) and not protected.resolve().is_relative_to(root.resolve()),'Keep comparison separate')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in PROFILES]
    selected=[a for a in actors if a['id'] in fixtures] if engineering else actors
    root.mkdir(parents=True,exist_ok=True);write(root/'inputs/participants.json',selected);write(root/'inputs/histories.json',histories)
    for role in ('train','full'):shutil.copyfile(source/f'fits/{role}/H/model.json',root/f'inputs/archived-H-{role}.json')
    for name,expected in sm['implementation']['runtime_files'].items():
        path=source/'provenance/runtime/socratic_prototype'/name;require(sha(path)==expected,'Changed archived runtime: '+name)
        destination=root/'provenance/runtime/socratic_prototype'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,destination)
    for name in implementation()['scripts']:
        destination=root/'provenance/scripts'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(__file__).parent/name,destination)
    for name,value in (('source-manifest.json',sm),('source-verification.json',sv),('previous-manifest.json',pm),('previous-verification.json',pv)):
        write(root/'provenance/evidence'/name,value)
    shutil.copyfile(ROOT/'deployment/mab-progress-comparison/DESIGN.txt',root/'provenance/DESIGN.txt')
    cfg={'variants':list(VARIANTS),'cutoffs':list(CUTOFFS),'rolling_forecast_trials':25,'primary_cutoff':150,'primary_end':200,
        'starts':3,'maxiter':500,'pooling_rounds':2,'fresh_repeats':4 if engineering else 256,'window_repeats':4 if engineering else 64,
        'recovery_levels':['empirical','fixed_signal'],'recovery_repeats_per_level':1 if engineering else 2,
        'recovery_structures':list(trend.STRUCTURES),'fixed_signal_magnitude':.75,
        'progress':'(trial_index - 1)/199 - .5, known fixed full-task scale; no future data used for normalization.',
        'choice_trend':'log beta(t) = log beta0 + choice_progress * progress(t)',
        'RT_trend':'log RT location(t) = location0 + rt_conflict*(choice entropy-.5) + rt_progress*progress(t)',
        'trend_prior_sd':.5,'trend_bounds':[-2.,2.],'weak_policy_prior_scale_multiplier':2.,
        'fresh_seed':sm['configuration']['seed'],'recovery_seed':'mab-progress-recovery-20261201-v1',
        'fixtures':fixtures,'no_assistance_or_actor_promotion':True}
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    m=seal({'version':VERSION,'engineering':engineering,'source_manifest_sha256':sm['sha256'],'previous_manifest_sha256':pm['sha256'],
        'implementation':implementation(),'configuration':cfg,'files_sha256':files,
        'limits':['Internal exploratory comparison on the same examined 60 people, not independent human validation.',
            'All individual parameters and shared priors are fitted on prefixes only. Full-history fits generate reconstruction/recovery data, never prospective observed forecasts.',
            'The original 150-to-200 comparison is reported separately from rolling 25-trial forecasts; overlapping evaluation scopes are not independent samples.',
            'Trends are one signed linear coefficient each on known task progress. They are descriptive and do not identify a human mechanism.',
            'Weak H changes only the six policy prior scales; nuisance priors and original empirical-Bayes location update rules are retained.',
            'Recovery includes empirical full-fit effects and fixed balanced +/- .75 effects. Weak H is a fitting procedure in the static H family, not a separate generating mechanism.',
            'Recovery selection uses both held-out choice loss and joint likelihood. Joint likelihood can be dominated by timing; it does not select the empirical winner by itself.',
            'Generating parameters, task law, historical RT-availability masks and the lognormal recorded-RT model remain conditional assumptions, not physical deadline models.',
            'Participant bootstrap intervals omit fitting/shared-prior/model-selection uncertainty and are unadjusted exploratory comparisons.',
            'Score/profile ordering is never a fitting target. Value residuals are conditional expected-value diagnostics, not causal realised-score differences.',
            'Optimization can stop near nonsmooth learning-rate boundaries; source projection checks and replay do not establish global optima.']})
    write(root/'manifest.json',m);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(all_keys(m,len(selected))),'engineering':engineering})
    return m


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen study code/dependencies changed')
    for name,expected in m['files_sha256'].items():require(sha(root/name)==expected,'Frozen input/provenance changed: '+name)
    return m,read(root/'inputs/participants.json')


def recovery_keys(m):
    return [f'recovery-{level}-{structure}-{r}' for level in m['configuration']['recovery_levels'] for structure in trend.STRUCTURES
        for r in range(m['configuration']['recovery_repeats_per_level'])]


def all_keys(m,n):return [*[f'fit-{c}' for c in CUTOFFS],*[f'evaluate-{i}' for i in range(n)],*recovery_keys(m)]
def seed_for(who,cutoff):return int(digest([who,'H','full' if cutoff==200 else 'train' if cutoff==150 else f'train-{cutoff}'])[:16],16)%2**32


def fit_parameters(root,cutoff):
    p=checked(read(root/'fits'/f'scope-{cutoff}-parameters.json'))
    require(p['manifest_sha256']==checked(read(root/'manifest.json'))['sha256'] and p['cutoff']==cutoff,'Wrong parameter-export scope')
    return p['models']


def export_parameters(result,manifest_sha,job_sha):
    return seal({'manifest_sha256':manifest_sha,'fit_job_sha256':job_sha,'cutoff':result['cutoff'],
        'models':{v:{'prior':r['final_prior'],'actors':{who:f['parameters'] for who,f in r['actors'].items()}} for v,r in result['models'].items()}})


def fit_scope(root,m,actors,cutoff):
    model=old.frozen_model(root);histories=read(root/'inputs/histories.json');ids=[a['id'] for a in actors];cfg=m['configuration'];fits={}
    for variant in VARIANTS:
        def callback(v,iteration):write(root/'progress'/f'fit-{cutoff}.json',{'variant':v,'round':iteration,'cutoff':cutoff})
        fits[variant]=trend.cohort_fit(model,histories,ids,variant,seed_for,cutoff,starts=cfg['starts'],maxiter=cfg['maxiter'],
            rounds=cfg['pooling_rounds'],callback=callback)
    return {'cutoff':cutoff,'models':fits}


def evaluate_person(root,m,actor,replay=False):
    model=old.frozen_model(root);cfg=m['configuration'];who=actor['id'];history=read(root/'inputs/histories.json')[who]
    fits={c:fit_parameters(root,c) for c in CUTOFFS};values=metrics.task_values(model,history)
    mask=[r['response_ms'] is not None for r in history]
    random=simulation.streams(model,f'{cfg["fresh_seed"]}:free:{who}',cfg['fresh_repeats']);models={};array_files=[]
    for variant in VARIANTS:
        forecasts=[trend.score(model,variant,history,fits[c][variant]['actors'][who],values,c,c+25) for c in CUTOFFS if c<200]
        primary=trend.score(model,variant,history,fits[150][variant]['actors'][who],values,150,200)
        parameters=fits[200][variant]['actors'][who];arrays=simulation.simulate(model,parameters,random,mask)
        reference=simulation.checks(model,parameters,random,mask,arrays)
        path=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(path,arrays)
        else:simulation.save(path,arrays)
        array_files.append(str(path.relative_to(root)))
        small={k:v[:cfg['window_repeats']] for k,v in arrays.items()}
        models[variant]={'forecasts':forecasts,'primary':primary,'fresh':simulation.draws(arrays),
            'fresh_trajectory_hashes':simulation.hashes(arrays),'fresh_array_file':str(path.relative_to(root)),
            'scalar_reference':reference,'windows':[{'first':a,'last':b,'observed':environment.window_metrics(history,a,b),
                'draws':simulation.draws(small,a,b)} for a,b in environment.WINDOWS]}
    return {'participant':who,'profile':actor['original_profile'],'models':models,'array_files':array_files,
        'observed':{**environment.window_metrics(history,1,200),'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)}}


def fixed_signs(identities,key):
    ordered=sorted(identities,key=lambda who:digest([who,key,'balanced-trend-sign']))
    return {who:(1 if i<len(identities)//2 else -1) for i,who in enumerate(ordered)}


def recovery_case(root,m,actors,key):
    _,level,structure,repeat=key.split('-');repeat=int(repeat);cfg=m['configuration'];model=old.frozen_model(root)
    ids=[a['id'] for a in actors];full=fit_parameters(root,200);original_histories=read(root/'inputs/histories.json')
    choice_sign=fixed_signs(ids,'choice');RT_sign=fixed_signs(ids,'timing');truth={};histories={}
    for who in ids:
        if level=='empirical':parameters=dict(full[structure]['actors'][who])
        else:
            parameters=dict(full['H']['actors'][who])
            if trend.CHOICE in trend.extras(structure):parameters[trend.CHOICE]=cfg['fixed_signal_magnitude']*choice_sign[who]
            if trend.TIMING in trend.extras(structure):parameters[trend.TIMING]=cfg['fixed_signal_magnitude']*RT_sign[who]
        truth[who]=parameters
        stream=f'{cfg["recovery_seed"]}:{level}:{repeat}:{who}'
        histories[who]=trend.scalar_simulate(model,parameters,stream,[r['response_ms'] is not None for r in original_histories[who]])
    fits={}
    for variant in VARIANTS:
        def callback(v,iteration):write(root/'progress'/(key+'.json'),{'variant':v,'round':iteration})
        fits[variant]=trend.cohort_fit(model,histories,ids,variant,seed_for,150,starts=cfg['starts'],maxiter=cfg['maxiter'],rounds=cfg['pooling_rounds'],callback=callback)
    people=[]
    for actor in actors:
        who=actor['id'];history=histories[who];values=metrics.task_values(model,history)
        true_score=trend.score(model,structure,history,truth[who],values,150,200);scores={}
        for variant in VARIANTS:
            score=trend.score(model,variant,history,fits[variant]['actors'][who]['parameters'],values,150,200)
            score['policy_RMSE']=float(np.sqrt(np.mean((np.array(score['probabilities'])-true_score['probabilities'])**2)))
            scores[variant]=score
        people.append({'participant':who,'profile':actor['original_profile'],'scores':scores,
            'true_choice_progress':truth[who].get(trend.CHOICE,0.),'true_rt_progress':truth[who].get(trend.TIMING,0.),
            'estimated_choice_progress':fits['both_trends']['actors'][who]['parameters'][trend.CHOICE],
            'estimated_rt_progress':fits['both_trends']['actors'][who]['parameters'][trend.TIMING]})
    return {'key':key,'level':level,'structure':structure,'repeat':repeat,'truth':truth,'histories':histories,'fits':fits,'individual':people}


def job_path(root,key):return root/'jobs'/(key+'.json.gz')


def worker(root,key,replay=False):
    root=Path(root);m,actors=load(root);path=job_path(root,key)
    if path.exists() and not replay:
        j=old.read_job(path);require(j['manifest_sha256']==m['sha256'],'Wrong cached job scope');return key,sha(path)
    started=time.monotonic()
    if key.startswith('fit-'):result=fit_scope(root,m,actors,int(key.split('-')[1]))
    elif key.startswith('evaluate-'):result=evaluate_person(root,m,actors[int(key.split('-')[1])],replay)
    else:result=recovery_case(root,m,actors,key)
    result['elapsed_seconds']=time.monotonic()-started
    if replay:
        saved=old.read_job(path);require(saved['manifest_sha256']==m['sha256'],'Wrong replay scope')
        require({k:v for k,v in result.items() if k!='elapsed_seconds'}=={k:v for k,v in saved['result'].items() if k!='elapsed_seconds'},'Complete model/trajectory replay differs: '+key)
    else:old.save_job(path,{'manifest_sha256':m['sha256'],'result':result})
    if key.startswith('fit-'):
        export=export_parameters(result,m['sha256'],old.read_job(path)['sha256']);target=root/'fits'/f'scope-{result["cutoff"]}-parameters.json'
        if replay:require(read(target)==export,'Parameter export replay differs')
        else:write(target,export)
    return key,sha(path)


def run_keys(root,keys,workers,replay=False):
    hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(root),key,replay) for key in keys]
        for future in concurrent.futures.as_completed(futures):
            key,h=future.result();hashes[str(job_path(root,key).relative_to(root))]=h
            m,_=load(root);paths=list((root/'jobs').glob('*.json.gz'))
            write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,
                'completed_jobs':len(hashes) if replay else len(paths),'total_jobs':len(all_keys(m,m['configuration'].get('actors',len(read(root/'inputs/participants.json'))))),
                'latest_job':key,'engineering':m['engineering']})
            print('Replayed' if replay else 'Completed',key,flush=True)
    return hashes


def preflight(root,workers):
    m,actors=load(root)
    run_keys(root,[f'fit-{c}' for c in CUTOFFS],workers)
    fixtures=[i for i,a in enumerate(actors) if a['id'] in m['configuration']['fixtures']]
    run_keys(root,[f'evaluate-{i}' for i in fixtures],workers)
    write(root/'PREFLIGHT.json',seal({'manifest_sha256':m['sha256'],'ready':True,
        'checks':'All five fitting scopes completed; complete fresh-task scalar/vector checks passed for four fixed development fixtures. Jobs reused unchanged.'}))


def run(root,workers):
    m,actors=load(root);p=checked(read(root/'PREFLIGHT.json'));require(p['ready'] and p['manifest_sha256']==m['sha256'],'Complete preflight first')
    run_keys(root,[f'fit-{c}' for c in CUTOFFS],workers)
    run_keys(root,[f'evaluate-{i}' for i in range(len(actors))],workers)
    run_keys(root,recovery_keys(m),workers)


def summarize(root,save=True):
    m,actors=load(root);result=analysis.summarize(root,m,actors,old.read_job)
    if save:write(root/'summary.json',seal(result));analysis.report(root,result,m)
    return result


def verify(root,workers):
    m,actors=load(root);hashes={}
    for keys in ([f'fit-{c}' for c in CUTOFFS],[f'evaluate-{i}' for i in range(len(actors))],recovery_keys(m)):
        hashes.update(run_keys(root,keys,workers,replay=True))
    require(checked(read(root/'summary.json'))==seal(summarize(root,False)),'Summary replay differs')
    hashes.update(m['files_sha256'])
    for folder in ('fresh','fits'):
        for path in (root/folder).rglob('*'):
            if path.is_file():hashes[str(path.relative_to(root))]=sha(path)
    for name in ('summary.json','REPORT.txt','PREFLIGHT.json'):hashes[name]=sha(root/name)
    write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(all_keys(m,len(actors))),
        'files_sha256':hashes,'scope':'Every empirical fit/shared-prior round, rolling/primary forecast, full fresh array and trajectory hash, scalar reference, recovery dataset/refit and aggregate replayed exactly.'}))
    n=len(all_keys(m,len(actors)));write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':n,'total_jobs':n,'engineering':m['engineering']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--previous',type=Path,default=PREVIOUS)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--engineering',action='store_true')
    parser.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','all'),default='all')
    args=parser.parse_args();require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count');root=args.output_dir.resolve()
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.source.resolve(),args.previous.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m,_=load(root);require(args.engineering==m['engineering'],'Engineering/scientific mode mismatch')
        status=read(root/'status.json')
        if args.stage=='all' and status['status']=='complete' and status['verified']:
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Verification scope changed')
            for name,expected in v['files_sha256'].items():require(sha(root/name)==expected,'Verified artifact changed: '+name)
            print('Already complete and verified; matching results reused unchanged.',flush=True);return
        try:
            if args.stage in ('preflight','all'):preflight(root,args.workers)
            if args.stage in ('run','all'):run(root,args.workers)
            if args.stage in ('summarize','all'):summarize(root)
            if args.stage in ('verify','all'):verify(root,args.workers)
        except BaseException as error:
            current=read(root/'status.json');write(root/'status.json',{**current,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','verified':False,'error':str(error)});raise


if __name__=='__main__':main()
