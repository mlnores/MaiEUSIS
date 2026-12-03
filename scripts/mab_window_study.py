#!/usr/bin/env python3
"""Frozen observer/correction comparison with fold-heldout, lagged evaluation."""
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
import mab_window_observer as observer
import mab_window_simulation as simulation
import mab_window_summary as summary
import mab_joint_refit as fitting
import mab_omission_model as head
import mab_refit_metrics as values
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'reports/profile-fidelity-v2/demographic-profiles-20261202';OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-window-observer-20261202'
VERSION='mab-window-observer-1.0'
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    modules=(__file__,observer.__file__,simulation.__file__,summary.__file__,fitting.__file__,fitting.policy.__file__,simulation.original.__file__,simulation.original.archived.__file__,
        simulation.original.archived.models.__file__,head.__file__,values.__file__,source_helpers.__file__,source_helpers.diagnostic.__file__,helper.__file__,summary.confidence.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in modules},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def prepare(root,engineering):
    m,v=checked(read(SOURCE/'manifest.json')),checked(read(SOURCE/'VERIFICATION.json'));require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified source required')
    for name,value in v['files_sha256'].items():require(sha(SOURCE/name)==value,'Source changed: '+name)
    require(implementation()['packages']==m['implementation']['packages'],'Use frozen numerical packages');require(not root.exists() or not any(root.iterdir()),'Use new output directory')
    actors=[a for a in read(SOURCE/'inputs/participants.json') if not engineering or a['id'] in m['configuration']['fixtures']];ids=[a['id'] for a in actors];cutoffs=[25,150,200] if engineering else [25,50,75,100,125,150,175,200]
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/MAB-histories.json',root/'inputs/histories.json')
    for fold in range(5):
        for cutoff in cutoffs:
            if cutoff<100:continue
            j=source_helpers.read_job(SOURCE/'jobs'/f'train-MAB-{fold}-{cutoff}.json.gz')['result']
            write(root/'inputs'/f'population-{fold}-{cutoff}.json',seal({'training_ids':j['training_ids'],'cohort':j['cohort_fit'],'omission':j['models']['pooled']['omission']}))
    for who in ids:
        j=source_helpers.read_job(SOURCE/'jobs'/f'evaluate-MAB-{who}.json.gz')['result'];r=j['models']['pooled']
        write(root/'inputs'/f'reference-{who}.json',seal({'fold':j['fold'],'parameters':r['parameters'],'omission_heads':r['omission_heads'],'fresh_mean_score':mean(d['score'] for d in r['fresh'])}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    shutil.copyfile(ROOT/'deployment/mab-window-observer/DESIGN.txt',root/'provenance/DESIGN.txt');write(root/'provenance/source-manifest.json',m);write(root/'provenance/source-verification.json',v)
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'population_ids':m['configuration']['ids'],'fold_assignment':m['configuration']['fold_assignment'],
        'variants':list(observer.VARIANTS),'cutoffs':cutoffs,'fresh_repeats':4 if engineering else 256,'seed':m['configuration']['MAB_seed']},'implementation':implementation(),'files_sha256':files,
        'limits':['Internal exploratory study; time windows were selected after inspecting this same cohort. No independent human validation.',
            'Flags are fixed heuristics based on lagged choice residuals, not tests of significance or proof of a latent change.',
            'Correction gains use only other-fold people through the matching cutoff; target uses only its own prefix for H adaptation.',
            'Training H offsets are in-sample within the training prefix; full target fold exclusion and next-block evaluation prevent target-future leakage.',
            'Window and always conditions share identical gains; phase calendar changes permission only. No profile score targets or reward changes.',
            'Full-history reconstruction and observed full traces are separate from next25 future forecasts; generated observers consume their own histories only.',
            '61440 scientific condition trajectories include exact observe-only baseline duplicates; repeats are not new people.',
            '20000 paired participant bootstrap intervals condition on fitted models, omit fitting/selection uncertainty and are exploratory/unadjusted. Scopes overlap.',
            'No assistant prompts, actor promotion or modification of earlier studies. Outcome calibration does not establish a human correction mechanism.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(manifest)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen window code/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen window input changed: '+name)
    return m,read(root/'inputs/participants.json')


def keys(m):return [*[f'train-{fold}-{c}' for fold in range(5) for c in m['configuration']['cutoffs']],*['evaluate-'+i for i in m['configuration']['ids']]]
def path(root,key):return root/'jobs'/(key+'.json.gz')
def job(root,key):return source_helpers.read_job(path(root,key))['result']


def train(root,m,fold,cutoff):
    model=source_helpers.frozen_model(root);cfg=m['configuration'];ids=[i for i in cfg['population_ids'] if cfg['fold_assignment'][i]!=fold];histories=read(root/'inputs/histories.json')
    if cutoff<100:
        cohort=fitting.cohort_fit(model,histories,ids,'pooled',lambda who:int(digest([who,fold,cutoff,'window-population'])[:16],16)%2**32,cutoff=cutoff)
        omission=head.from_histories(histories,ids,cutoff,True)
    else:
        previous=checked(read(root/'inputs'/f'population-{fold}-{cutoff}.json'));require(previous['training_ids']==ids,'Wrong population members');cohort=previous['cohort'];omission=previous['omission']
    parameters={i:cohort['actors'][i]['parameters'] for i in ids};x,offset,y=observer.training(model,histories,parameters,ids,cutoff);correction=observer.fit(x,offset,y)
    return {'fold':fold,'cutoff':cutoff,'training_ids':ids,'cohort':cohort,'omission':omission,'correction':correction,'new_population_fit':cutoff<100}


def score_records(model,history,records,p,a,b,first,last,task_values):
    scored=[]
    for row,r in zip(history,records):
        i=row['index']
        if not first<=i<=last:continue
        prob=np.array(r['probabilities']);eligible=not row['timed_out'] and row['choice_eligible'];action=model.ARMS.index(row['choice']) if eligible else None
        loss=-math.log(prob[action]) if eligible else None;brier=float(np.sum((prob-np.eye(6)[action])**2)) if eligible else None
        x=math.log(row['response_ms']/1000) if not row['timed_out'] and row['response_ms'] is not None else None;sigma=math.exp(p['log_rt_scale'])
        rt=x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-r['rt_location'])/sigma)**2 if x is not None else None
        z=a+b*((i-1)/199-.5);miss=float(row['timed_out']);om=float(np.logaddexp(0,z)-miss*z)
        conditional=float(prob@np.array(task_values['arm_values'][i-1]));chosen=task_values['chosen_expected_values'][i-1]
        choice_component=(1-miss)*(chosen-conditional);om_component=(float(head.probabilities(a,b,i))-miss)*(conditional+200)
        scored.append({**r,'choice_nll':loss,'brier':brier,'rt_nll':rt,'omission_nll':om,'value_residual':choice_component+om_component,'responded_choice_component':choice_component,'omission_component':om_component})
    return scored


def evaluate(root,m,actors,who,replay):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);history=read(root/'inputs/histories.json')[who];actor=next(a for a in actors if a['id']==who);reference=checked(read(root/'inputs'/f'reference-{who}.json'));fold=reference['fold']
    parameters={};heads={};early_fits={};gains={};base_records={};task_values=values.task_values(model,history)
    for cutoff in cfg['cutoffs']:
        training=job(root,f'train-{fold}-{cutoff}');require(who not in training['training_ids'],'Target leaked into corrections');gains[cutoff]=training['correction']['gains']
        if cutoff<100:
            prior=training['cohort']['final_prior'];seed=int(digest([who,cutoff,'window-target-H'])[:16],16)%2**32;fit=fitting.fit(model,history[:cutoff],prior,model.GLOBAL_DEFAULT,seed);parameters[cutoff]=fit['parameters'];early_fits[str(cutoff)]=fit
            om=training['omission'];heads[cutoff]=[float(head.intercept_roots(np.array([[r['timed_out'] for r in history[:cutoff]]],dtype=float),om['final_prior'],om['slope'])[0]),om['slope']]
        else:parameters[cutoff]=reference['parameters'][str(cutoff)];heads[cutoff]=reference['omission_heads'][str(cutoff)]
        end=200 if cutoff==200 else cutoff+25;base_records[cutoff]=observer.trace(model,history[:end],parameters[cutoff],[0.,0.],'observe_only')
    random=simulation.streams(model,f"{cfg['seed']}:free:{who}",cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history];models={};baseline=None
    for variant in observer.VARIANTS:
        forecasts=[]
        for cutoff in cfg['cutoffs']:
            if cutoff==200:continue
            p=parameters[cutoff];trace=observer.apply_records(base_records[cutoff],p,gains[cutoff],variant)
            forecasts.extend(score_records(model,history[:cutoff+25],trace,p,*heads[cutoff],cutoff+1,cutoff+25,task_values))
        full_trace=observer.apply_records(base_records[200],parameters[200],gains[200],variant)
        full_scored=score_records(model,history,full_trace,parameters[200],*heads[200],1,200,task_values)
        arrays=simulation.simulate(model,parameters[200],*heads[200],gains[200],variant,random,mask);scalar=simulation.checks(model,parameters[200],*heads[200],gains[200],variant,random,mask,arrays)
        if variant=='baseline':
            baseline=arrays;original=simulation.original.simulate(model,parameters[200],*heads[200],random,mask)
            for k in original:require(np.array_equal(original[k],arrays[k]),'Original H source baseline differs: '+k)
            if not m['engineering']:require(mean(d['score'] for d in simulation.draws(arrays))==reference['fresh_mean_score'],'Source baseline score differs')
        else:
            require(np.array_equal(arrays['choices']<0,baseline['choices']<0),'Omission control differs')
            if variant=='observe_only':
                for k in arrays:require(np.array_equal(arrays[k],baseline[k]),'Observation-only changed baseline')
            if variant=='window_correction':
                for k in ('choices','outcomes','response_ms','rt_available'):require(np.array_equal(arrays[k][:,:25],baseline[k][:,:25]),'Correction changed prewindow behaviour')
                require(not np.any(arrays['applied'][:,np.r_[0:25,100:150,175:200]]),'Correction applied outside permitted windows')
        require(float(arrays['maximum_shift'].max())<=1.,'Correction exceeded bound');target=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        models[variant]={'forecasts':forecasts,'full_history_observations':full_scored,'fresh':simulation.draws(arrays),'array_file':str(target.relative_to(root)),'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':scalar}
    return {'participant':who,'profile':actor['original_profile'],'fold':fold,'parameters':{str(k):v for k,v in parameters.items()},'heads':{str(k):v for k,v in heads.items()},'early_fits':early_fits,
        'gains':{str(k):v for k,v in gains.items()},'models':models,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),
            'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)},
        'controls':{'baseline_source_exact':True,'observe_only_exact':True,'omissions_identical':True,'prewindow_exact':True,'window_bounds_respected':True}}


def worker(root,key,replay):
    root=Path(root);m,actors=load(root);target=path(root,key)
    if target.exists() and not replay:require(source_helpers.read_job(target)['manifest_sha256']==m['sha256'],'Wrong cached observer scope');return key,sha(target)
    start=time.monotonic()
    if key.startswith('train-'):
        _,fold,cutoff=key.split('-');result=train(root,m,int(fold),int(cutoff))
    else:result=evaluate(root,m,actors,key[len('evaluate-'):],replay)
    if replay:require(source_helpers.read_job(target)['result']==result,'Complete observer replay differs: '+key)
    else:source_helpers.save_job(target,{'manifest_sha256':m['sha256'],'result':result,'elapsed_seconds':time.monotonic()-start})
    return key,sha(target)


def run(root,selected,workers,replay,completed=0):
    m,_=load(root);files={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(worker,str(root),key,replay) for key in selected]):
            key,value=f.result();files['jobs/'+key+'.json.gz']=value;write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,'completed_jobs':completed+len(files),
                'total_jobs':len(keys(m)),'latest_job':key,'engineering':m['engineering']});print('Replayed' if replay else 'Completed',key,flush=True)
    return files


def aggregate(root,save=True):
    m,_=load(root);s=summary.summarize(root,m,source_helpers.read_job)
    if save:write(root/'summary.json',seal(s));summary.report(root,s)
    return seal(s)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUTPUT);parser.add_argument('--engineering',action='store_true');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.output_dir.resolve();require(1<=args.workers<=os.cpu_count(),'Invalid workers')
    if not (root/'manifest.json').exists():prepare(root,args.engineering)
    with lease(root/'.runner.lock'):
        m,_=load(root);require(m['engineering']==args.engineering,'Engineering/scientific mode mismatch')
        if read(root/'status.json').get('verified'):
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Wrong verification scope')
            for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Verified result changed: '+name)
            print('Already complete and verified; matching results reused unchanged.');return
        try:
            stages=[[k for k in keys(m) if k.startswith(prefix)] for prefix in ('train-','evaluate-')]
            for stage in stages:run(root,stage,args.workers,False,sum(len(s) for s in stages[:stages.index(stage)]))
            saved=aggregate(root);files={}
            for stage in stages:files.update(run(root,stage,args.workers,True,len(files)))
            require(saved==aggregate(root,False),'Observer aggregate replay differs');files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')});files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')})
            write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),'files_sha256':files,
                'scope':'Every early population/target fit, shared correction fit, lagged forecast and full observation trace, source/exact controls, fresh arrays/hashes and aggregates replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
