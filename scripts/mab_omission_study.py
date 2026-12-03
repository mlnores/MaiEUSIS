#!/usr/bin/env python3
"""Frozen common-60 controlled study of a shared time-varying omission head."""
import argparse
import concurrent.futures
import importlib.metadata
import os
from pathlib import Path
import shutil
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.special import expit
import mab_omission_model as head
import mab_omission_simulation as simulation
import mab_omission_summary as analysis
import mab_trend_models as policy
import mab_trend_simulation as archived
import mab_refit_metrics as metrics
import mab_joint_refit as joint
import mab_objective_fit as six
import mab_discrepancy_study as old
import mab_discrepancy_diagnostics as environment
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/profile-fidelity-v2/mab-progress-comparison'
OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-omission-calibration'
VERSION='mab-shared-omission-1.0'
CUTOFFS=(100,125,150,175,200)
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    modules=(__file__,head.__file__,simulation.__file__,analysis.__file__,policy.__file__,archived.__file__,metrics.__file__,joint.__file__,six.__file__,old.__file__,environment.__file__,helper.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in modules},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def all_keys(m):
    cfg=m['configuration']
    return [*[f'fit-{c}' for c in CUTOFFS],*[f'evaluate-{i}' for i in range(cfg['participants'])],
        *['generate-'+f for f in head.FAMILIES],*[f'recovery-{f}-{r}' for f in head.FAMILIES for r in range(cfg['recovery_cohorts_per_family'])],
        *[f'bootstrap-{r}' for r in range(cfg['bootstrap_refits'])]]


def prepare(root,source,engineering):
    sm,sv=checked(read(source/'manifest.json')),checked(read(source/'VERIFICATION.json'))
    require(sv['verified'] and sv['manifest_sha256']==sm['sha256'] and not sm['engineering'],'Use verified scientific source')
    for name,value in sv['files_sha256'].items():require(sha(source/name)==value,'Source changed: '+name)
    derivatives=checked(read(source/'DERIVED_ARTIFACTS.json'))
    require(derivatives['verification_file_sha256']==sha(source/'VERIFICATION.json'),'Changed source verification')
    for name,value in derivatives['files_sha256'].items():require(sha(source/name)==value,'Source diagnostic changed: '+name)
    require(implementation()['packages']==sm['implementation']['packages'],'Use frozen .venv NumPy/SciPy')
    require(not root.exists() or not any(root.iterdir()),'Use new empty output directory')
    require(not root.is_relative_to(source) and not source.is_relative_to(root),'Keep source study separate')
    actors=read(source/'inputs/participants.json');require(len(actors)==60,'Expected common 60')
    require(all(a['provenance']['source_id'] not in ('E002','E003') for a in actors),'Excluded participants reappeared')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in helper.PROFILES]
    selected=[a for a in actors if a['id'] in fixtures] if engineering else actors
    write(root/'inputs/participants.json',selected);shutil.copyfile(source/'inputs/histories.json',root/'inputs/histories.json')
    reference={}
    for index,a in enumerate(actors):
        if a['id'] not in {x['id'] for x in selected}:continue
        data=old.read_job(source/'jobs'/f'evaluate-{index}.json.gz')['result']
        reference[a['id']]={'primary':data['models']['H']['primary'],'forecasts':data['models']['H']['forecasts'],'observed':data['observed']}
        target=root/'inputs/source-fresh'/f'{a["id"]}.npz';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/'fresh/H'/f'{a["id"]}.npz',target)
    write(root/'inputs/reference.json',reference)
    for cutoff in CUTOFFS:shutil.copyfile(source/'fits'/f'scope-{cutoff}-parameters.json',root/'inputs'/f'policy-{cutoff}.json')
    for name in sm['files_sha256']:
        if name.startswith('provenance/runtime/'):
            target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(__file__).parent/name,target)
    write(root/'provenance/source-manifest.json',sm);write(root/'provenance/source-verification.json',sv)
    write(root/'provenance/source-derivatives.json',derivatives)
    shutil.copyfile(source/'VALUE_COMPONENTS.json',root/'provenance/source-value-components.json')
    shutil.copyfile(ROOT/'deployment/mab-omission-calibration/DESIGN.txt',root/'provenance/DESIGN.txt')
    n=len(selected);b=4 if engineering else 256
    write(root/'inputs/bootstrap-indices.json',np.random.default_rng(20261201).integers(0,n,(b,n)).tolist())
    cfg={'participants':n,'cutoffs':list(CUTOFFS),'variants':list(head.VARIANTS),'fixtures':fixtures,
        'fresh_repeats':4 if engineering else 256,'window_repeats':4 if engineering else 64,
        'recovery_cohorts_per_family':2 if engineering else 64,'recovery_families':list(head.FAMILIES),'bootstrap_refits':b,
        'signal_slopes':{'constant':0.,'decrease':-2.,'increase':2.},'bootstrap_seed':20261201,
        'fresh_seed':sm['configuration']['fresh_seed'],'recovery_seed':'mab-omission-recovery-20261201-v1',
        'progress':'(trial-1)/199-.5','intercept_bounds':list(head.INTERCEPT_BOUNDS),'intercept_prior_SD':1.,
        'shared_slope_bounds':list(head.SLOPE_BOUNDS),'shared_slope_prior_SD':head.SLOPE_SD,'shared_slope_prior_mean':0.,
        'pooling_updates':2,'intercept_bisections':70,'shared_root_max_iterations':100,
        'non_omission_H_parameters':'Frozen at matching source prefix for empirical forecasts; frozen full-H point estimates for full-task generation/recovery.'}
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    m=seal({'version':VERSION,'engineering':engineering,'source_manifest_sha256':sm['sha256'],
        'implementation':implementation(),'configuration':cfg,'files_sha256':files,
        'limits':['Internal follow-up motivated by a post-hoc finding in the same 60 people, not independent human validation.',
            'Only omission heads are refitted. Conditional-on-history choice and recorded-RT forecasts must stay exactly unchanged.',
            'Different sampled omissions change later feedback/learning in fresh tasks, despite fixed choice-policy parameters.',
            'Primary 150-to-200 forecasts and rolling next-25 forecasts overlap; they are reported separately.',
            'Fixed-head paired participant intervals omit shared-fitting uncertainty; separate cluster bootstrap refits quantify shared-slope uncertainty only.',
            'Recovery is conditional on fixed full-H policy/RT point estimates, supplied task law and historical RT-availability masks. It is not whole-H policy-estimation recovery.',
            'Known-process forecasts are used only in synthetic recovery; no true human omission process is assumed.',
            'A separate Bernoulli omission process is not a physical RT/deadline model. Source EEG-marker timing is not revalidated or repaired here.',
            'A shared linear log-odds trend is descriptive, not a causal account of practice, fatigue or attention.',
            'All comparisons are exploratory and unadjusted. No profile ordering, actor promotion or assistance benefit is optimized.']})
    write(root/'manifest.json',m);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(all_keys(m)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen study code/dependencies changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen input changed: '+name)
    return m,read(root/'inputs/participants.json')


def source_policy(root,cutoff):return checked(read(root/'inputs'/f'policy-{cutoff}.json'))['models']['H']['actors']
def job_path(root,key):return root/'jobs'/(key+'.json.gz')
def result(root,key):return old.read_job(job_path(root,key))['result']


def heads(root,cutoff,actors):
    fitted=result(root,f'fit-{cutoff}')['models'];original=source_policy(root,cutoff)
    return {'archived_H':{a['id']:(original[a['id']]['omission_logit'],0.) for a in actors},
        **{v:{a['id']:(f['intercepts'][i],f['slope']) for i,a in enumerate(actors)} for v,f in fitted.items()}}


def base_score(model,history,values,parameters,cutoff,end):
    score=policy.score(model,'H',history,parameters,values,cutoff,end);om=parameters['omission_logit']
    missed=np.array([r['timed_out'] for r in history[cutoff:end]],dtype=float)
    score['source_omission_nll']=float(np.sum(np.logaddexp(0,om)-missed*om))
    return score


def fit_scope(root,actors,cutoff):
    histories=read(root/'inputs/histories.json');ids=[a['id'] for a in actors]
    return {'cutoff':cutoff,'models':{v:head.from_histories(histories,ids,cutoff,v=='shared_time') for v in ('constant','shared_time')}}


def evaluate_person(root,m,actors,index,replay):
    model=old.frozen_model(root);cfg=m['configuration'];actor=actors[index];who=actor['id']
    history=read(root/'inputs/histories.json')[who];values=metrics.task_values(model,history);reference=read(root/'inputs/reference.json')[who]
    policies={c:source_policy(root,c)[who] for c in CUTOFFS};fitted={c:heads(root,c,actors) for c in CUTOFFS}
    bases={c:base_score(model,history,values,policies[c],c,c+25) for c in CUTOFFS if c<200}
    primary=base_score(model,history,values,policies[150],150,200)
    for actual,expected in [(primary,reference['primary']),*zip(bases.values(),reference['forecasts'])]:
        for key in ('choice_loss','brier','rt_loss','joint_loss','value_bias'):require(abs(actual[key]-expected[key])<1e-8,'Archived H forecast projection differs: '+key)
    random=simulation.streams(model,f'{cfg["fresh_seed"]}:free:{who}',cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history]
    models={}
    for variant in head.VARIANTS:
        forecasts=[head.score(base,history,values,*fitted[c][variant][who]) for c,base in bases.items()]
        score=head.score(primary,history,values,*fitted[150][variant][who]);intercept,slope=fitted[200][variant][who]
        arrays=simulation.simulate(model,policies[200],intercept,slope,random,mask)
        check=simulation.checks(model,policies[200],intercept,slope,random,mask,arrays)
        if variant=='archived_H':
            with np.load(root/'inputs/source-fresh'/f'{who}.npz',allow_pickle=False) as expected:
                for key in arrays:require(np.array_equal(arrays[key],expected[key][:cfg['fresh_repeats']]),'Archived complete H fresh array differs: '+key)
        path=root/'fresh'/variant/f'{who}.npz'
        if replay:simulation.verify(path,arrays)
        else:simulation.save(path,arrays)
        small={k:v[:cfg['window_repeats']] for k,v in arrays.items()}
        models[variant]={'primary':score,'forecasts':forecasts,'fresh':simulation.draws(arrays),'fresh_array_file':str(path.relative_to(root)),
            'fresh_trajectory_hashes':simulation.hashes(arrays),'scalar_reference':check,
            'windows':[{'first':a,'last':b,'observed':environment.window_metrics(history,a,b),'draws':simulation.draws(small,a,b)} for a,b in environment.WINDOWS]}
    return {'participant':who,'profile':actor['original_profile'],'observed':reference['observed'],'models':models}


def generate(root,m,actors,family,replay):
    model=old.frozen_model(root);cfg=m['configuration'];policies=source_policy(root,200);fitted=heads(root,200,actors)['shared_time']
    histories=read(root/'inputs/histories.json');people={}
    for actor in actors:
        who=actor['id'];p=policies[who]
        if family=='empirical':intercept,slope=fitted[who]
        else:
            slope=cfg['signal_slopes'][family]
            intercept=p['omission_logit'] if slope==0 else head.matched_intercept(float(expit(p['omission_logit'])),slope)
        random=simulation.streams(model,f'{cfg["recovery_seed"]}:free:{who}',cfg['recovery_cohorts_per_family'])
        mask=[r['response_ms'] is not None for r in histories[who]];arrays=simulation.simulate(model,p,intercept,slope,random,mask)
        check=simulation.checks(model,p,intercept,slope,random,mask,arrays);path=root/'recovery_arrays'/family/f'{who}.npz'
        if replay:simulation.verify(path,arrays)
        else:simulation.save(path,arrays)
        people[who]={'intercept':intercept,'slope':slope,'array_file':str(path.relative_to(root)),
            'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':check,
            'expected_full_omissions':float(np.sum(head.probabilities(intercept,slope,np.arange(1,201))))}
    return {'family':family,'people':people}


def recovery(root,m,actors,family,repeat):
    model=old.frozen_model(root);truth=result(root,'generate-'+family)['people'];policies=source_policy(root,200);histories={}
    for actor in actors:
        who=actor['id']
        with np.load(root/truth[who]['array_file'],allow_pickle=False) as data:histories[who]=simulation.history(model,data,repeat)
    ids=[a['id'] for a in actors];fits={v:head.from_histories(histories,ids,150,v=='shared_time') for v in ('constant','shared_time')};people=[]
    for i,actor in enumerate(actors):
        who=actor['id'];history=histories[who];values=metrics.task_values(model,history);base=base_score(model,history,values,policies[who],150,200)
        scores={v:head.score(base,history,values,f['intercepts'][i],f['slope']) for v,f in fits.items()}
        oracle=head.score(base,history,values,truth[who]['intercept'],truth[who]['slope']);scores['known_process']=oracle
        for score in scores.values():score['probability_RMSE']=float(np.sqrt(np.mean((np.array(score['omission_probabilities'])-oracle['omission_probabilities'])**2)))
        people.append({'participant':who,'profile':actor['original_profile'],'history_sha256':digest(history),'scores':scores})
    return {'family':family,'repeat':repeat,'true_slope':next(iter(truth.values()))['slope'],
        'estimated_slope':fits['shared_time']['slope'],'fits':fits,'individual':people}


def bootstrap(root,actors,index):
    indices=read(root/'inputs/bootstrap-indices.json')[index];histories=read(root/'inputs/histories.json')
    ids=[a['id'] for a in actors];missed=[[r['timed_out'] for r in histories[ids[i]][:150]] for i in indices]
    fitted=head.cohort(missed,True)
    count=sum(float(np.sum(head.probabilities(a,fitted['slope'],np.arange(151,201)))) for a in fitted['intercepts'])
    return {'index':index,'indices':indices,'source_people':[ids[i] for i in indices],'fit':fitted,
        'future_expected_omissions_in_resampled_cohort':count,'no_future_observations_used':True}


def worker(root,key,replay=False):
    root=Path(root);m,actors=load(root);path=job_path(root,key)
    if path.exists() and not replay:
        require(old.read_job(path)['manifest_sha256']==m['sha256'],'Wrong cached job scope');return key,sha(path)
    started=time.monotonic()
    if key.startswith('fit-'):value=fit_scope(root,actors,int(key.split('-')[1]))
    elif key.startswith('evaluate-'):value=evaluate_person(root,m,actors,int(key.split('-')[1]),replay)
    elif key.startswith('generate-'):value=generate(root,m,actors,key.split('-')[1],replay)
    elif key.startswith('bootstrap-'):value=bootstrap(root,actors,int(key.split('-')[1]))
    else:
        _,family,repeat=key.split('-');value=recovery(root,m,actors,family,int(repeat))
    value['elapsed_seconds']=time.monotonic()-started
    if replay:
        saved=old.read_job(path);require(saved['manifest_sha256']==m['sha256'],'Wrong replay scope')
        require({k:v for k,v in value.items() if k!='elapsed_seconds'}=={k:v for k,v in saved['result'].items() if k!='elapsed_seconds'},'Complete omission replay differs: '+key)
    else:old.save_job(path,{'manifest_sha256':m['sha256'],'result':value})
    return key,sha(path)


def run_keys(root,keys,workers,replay=False,completed=0):
    m,_=load(root);hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(root),key,replay) for key in keys]
        for future in concurrent.futures.as_completed(futures):
            key,value=future.result();hashes[str(job_path(root,key).relative_to(root))]=value
            write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,
                'completed_jobs':completed+len(hashes) if replay else len(list((root/'jobs').glob('*.json.gz'))),
                'total_jobs':len(all_keys(m)),'latest_job':key,'engineering':m['engineering']})
            print('Replayed' if replay else 'Completed',key,flush=True)
    return hashes


def stages(m):
    cfg=m['configuration']
    return [[f'fit-{c}' for c in CUTOFFS],[f'evaluate-{i}' for i in range(cfg['participants'])],['generate-'+f for f in head.FAMILIES],
        [f'recovery-{f}-{r}' for f in head.FAMILIES for r in range(cfg['recovery_cohorts_per_family'])],
        [f'bootstrap-{i}' for i in range(cfg['bootstrap_refits'])]]


def preflight(root,workers):
    m,actors=load(root);run_keys(root,stages(m)[0],workers)
    fixtures=[f'evaluate-{i}' for i,a in enumerate(actors) if a['id'] in m['configuration']['fixtures']]
    run_keys(root,fixtures,workers)
    write(root/'PREFLIGHT.json',seal({'manifest_sha256':m['sha256'],'ready':True,
        'scope':'All empirical omission heads solved; four fixed development fixtures reproduce source H forecasts and every archived H fresh array, and pass complete scalar/task checks.'}))


def summarize(root,save=True):
    m,actors=load(root);value=analysis.summarize(root,m,actors,old.read_job)
    if save:write(root/'summary.json',seal(value));analysis.report(root,value,m)
    return value


def verify_study(root,workers):
    m,_=load(root);hashes={}
    for keys in stages(m):hashes.update(run_keys(root,keys,workers,True,len(hashes)))
    require(checked(read(root/'summary.json'))==seal(summarize(root,False)),'Summary replay differs')
    hashes.update(m['files_sha256'])
    for folder in ('fresh','recovery_arrays'):
        for path in sorted((root/folder).rglob('*.npz')):hashes[str(path.relative_to(root))]=sha(path)
    for name in ('summary.json','REPORT.txt','PREFLIGHT.json'):hashes[name]=sha(root/name)
    write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(all_keys(m)),
        'files_sha256':hashes,'scope':'Every omission fit/prior round, observed forecast/component, full fresh/recovery array and hash, scalar reference, synthetic refit, cluster-bootstrap refit and aggregate replayed exactly.'}))
    write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(all_keys(m)),'total_jobs':len(all_keys(m)),'engineering':m['engineering']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=OUTPUT);p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--engineering',action='store_true');p.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','all'),default='all')
    args=p.parse_args();root=args.output_dir.resolve();require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count')
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.source.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m,_=load(root);require(m['engineering']==args.engineering,'Engineering/scientific mode mismatch');status=read(root/'status.json')
        if args.stage=='all' and status['status']=='complete' and status['verified']:
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Wrong verification scope')
            for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Verified artifact changed: '+name)
            print('Already complete and verified; matching results reused unchanged.',flush=True);return
        try:
            if args.stage in ('preflight','all'):preflight(root,args.workers)
            if args.stage in ('run','all'):
                check=checked(read(root/'PREFLIGHT.json'));require(check['ready'] and check['manifest_sha256']==m['sha256'],'Complete preflight first')
                for keys in stages(m):run_keys(root,keys,args.workers)
            if args.stage in ('summarize','all'):summarize(root)
            if args.stage in ('verify','all'):verify_study(root,args.workers)
        except BaseException as error:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','verified':False,'error':str(error)});raise


if __name__=='__main__':main()
