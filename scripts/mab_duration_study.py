#!/usr/bin/env python3
"""Frozen duration duration/member-credit comparison with full numerical replay."""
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
import mab_duration_models as policy
import mab_duration_simulation as simulation
import mab_duration_summary as summary
import mab_omission_model as head
import mab_refit_metrics as values
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'reports/profile-fidelity-v2/mab-set-persistence-20261202';OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-set-duration-20261202';VERSION='mab-set-duration-1.0'
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    modules=(__file__,policy.__file__,simulation.__file__,summary.__file__,policy.original.__file__,policy.original.original.__file__,policy.original.original.policy.__file__,simulation.original.__file__,simulation.original.original.__file__,simulation.original.original.archived.__file__,simulation.original.original.archived.models.__file__,head.__file__,values.__file__,source_helpers.__file__,source_helpers.diagnostic.__file__,helper.__file__,summary.confidence.__file__,summary.source_summary.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in modules},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def prepare(root,engineering):
    m,v=checked(read(SOURCE/'manifest.json')),checked(read(SOURCE/'VERIFICATION.json'));require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified source required')
    for name,value in v['files_sha256'].items():require(sha(SOURCE/name)==value,'Source changed: '+name)
    require(implementation()['packages']==m['implementation']['packages'],'Use frozen numerical packages');require(not root.exists() or not any(root.iterdir()),'Use new output directory')
    all_actors=read(SOURCE/'inputs/participants.json');fixtures=[next(a['id'] for a in all_actors if a['original_profile']==p and a['provenance']['split']=='development') for p in helper.PROFILES]
    actors=[a for a in all_actors if not engineering or a['id'] in fixtures];ids=[a['id'] for a in actors];cutoffs=[25,150,200] if engineering else [25,50,75,100,125,150,175,200]
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/histories.json',root/'inputs/histories.json')
    for fold in range(5):
        for cutoff in cutoffs:
            name=f'inputs/training-{fold}-{cutoff}.json';j=checked(read(SOURCE/name))
            write(root/'inputs'/f'training-{fold}-{cutoff}.json',seal({'training_ids':j['training_ids'],'parameters':j['parameters'],'source_input':name,'source_input_sha256':sha(SOURCE/name)}))
    for who in ids:
        name='jobs/evaluate-'+who+'.json.gz';j=source_helpers.read_job(SOURCE/name)['result'];source_input='inputs/reference-'+who+'.json';h=checked(read(SOURCE/source_input));mapping={'H':'H','current_streak':'streak'}
        write(root/'inputs'/f'reference-{who}.json',seal({'fold':j['fold'],'parameters':h['parameters'],'heads':h['heads'],'fresh_mean_score':h['fresh_mean_score'],
            'archived':{v:j['models'][old] for v,old in mapping.items()},'archive_cells':{role:{v:j['cells'][role][old] for v,old in mapping.items()} for role in ('full','primary')},
            'source_input':source_input,'source_input_sha256':sha(SOURCE/source_input),'source_job':name,'source_job_sha256':sha(SOURCE/name)}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    shutil.copyfile(ROOT/'deployment/mab-set-duration/DESIGN.txt',root/'provenance/DESIGN.txt');write(root/'provenance/source-manifest.json',m);write(root/'provenance/source-verification.json',v)
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'population_ids':m['configuration']['population_ids'],'fold_assignment':m['configuration']['fold_assignment'],
        'variants':list(policy.VARIANTS),'cutoffs':cutoffs,'fresh_repeats':4 if engineering else 256,'seed':m['configuration']['seed'],'population_SD':.5,'individual_SD':.25,'primary':[150,200]},
        'implementation':implementation(),'files_sha256':files,'limits':['Internal exploratory study on an already examined cohort; no independent human validation.',
            'Age bins1/2/3/4-7/8-15/16+ control episode duration; member package changes both credit location and memory unit. Not all duration representations are tested.',
            'Sets are most-recent-distinct repertoires within20 trial positions, not recovered latent intentions. Neutral breaks runs; timeout/ineligible feedback clears episodes.',
            'Staying is scored against the set frozen before the current choice. Three means3 or more; cells can be sparse or empty.',
            'H offsets and timeout heads are fixed source fits; new parameters describe residual choice effects, not a fully refitted cognitive/RT hierarchy.',
            'Population residual coefficients use other-fold people only, target adapts using its own prefix; training H offsets are in-sample within the matching training prefix.',
            'Fixed SDs .5/.25 and bounds +/-3 are authored shrinkage assumptions. Population/H fitting uncertainty is not propagated.',
            'Primary, rolling and descriptive full-history scopes overlap. Full-history reconstruction is not future prediction.',
            '20000 participant bootstrap draws condition on fits; intervals are exploratory/unadjusted. Cell intervals resample complete people, not individual trials.',
            'No causal success/failure effect, desired profile ordering, assistant response, actor promotion or changes to earlier frozen studies.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(manifest)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen duration code/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen duration input changed: '+name)
    return m,read(root/'inputs/participants.json')


def keys(m):return [*[f'train-{fold}-{c}' for fold in range(5) for c in m['configuration']['cutoffs']],*['evaluate-'+i for i in m['configuration']['ids']]]
def path(root,key):return root/'jobs'/(key+'.json.gz')
def job(root,key):return source_helpers.read_job(path(root,key))['result']


def train(root,m,fold,cutoff):
    model=source_helpers.frozen_model(root);receipt=checked(read(root/'inputs'/f'training-{fold}-{cutoff}.json'));ids=receipt['training_ids'];history=read(root/'inputs/histories.json')
    require(ids==[i for i in m['configuration']['population_ids'] if m['configuration']['fold_assignment'][i]!=fold],'Wrong training fold')
    data=[policy.design(model,history[i],cutoff,receipt['parameters'][i],'duration_streak') for i in ids];base=np.concatenate([d['base'] for d in data]);actions=np.concatenate([d['actions'] for d in data]);eligible=np.concatenate([d['eligible'] for d in data]);models={}
    for variant in policy.NEW_VARIANTS:
        x=np.concatenate([policy.features(d['states'],variant) for d in data]);models[variant]=policy.fit(x,base,actions,eligible,np.zeros(len(policy.names(variant))),.5)
    return {'fold':fold,'cutoff':cutoff,'training_ids':ids,'models':models}


def score(model,history,data,p,theta,a,b,cutoff,end,task_values):
    prob=policy.probabilities(data,np.array(theta));chosen_rows=np.flatnonzero(data['eligible']&(np.arange(end)>=cutoff));chosen=data['actions'][chosen_rows];loss=-np.log(prob[chosen_rows,chosen]);entropy=-np.sum(prob*np.log(prob),axis=1)/math.log(6);mu=p['rt_location']+p['rt_conflict']*(entropy-.5)
    timing=[j for j in range(cutoff,end) if not history[j]['timed_out'] and history[j]['response_ms'] is not None];sigma=math.exp(p['log_rt_scale']);rt=[]
    for j in timing:
        x=math.log(history[j]['response_ms']/1000);rt.append(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-mu[j])/sigma)**2)
    miss=np.array([r['timed_out'] for r in history[cutoff:end]]);old_om=float(np.sum(np.logaddexp(0,p['omission_logit'])-miss*p['omission_logit']))
    base={'cutoff':cutoff,'end':end,'choice_loss':float(loss.mean()),'brier':float(np.mean(np.sum((prob[chosen_rows]-np.eye(6)[chosen])**2,axis=1))),
        'rt_loss':mean(rt) if rt else None,'joint_loss':float((loss.sum()+sum(rt)+old_om)/(end-cutoff)),'choice_count':len(chosen_rows),'rt_count':len(rt),
        'probabilities':prob[cutoff:end].tolist(),'rt_locations':mu[cutoff:end].tolist(),'source_omission_nll':old_om}
    return head.score(base,history,task_values,a,b)


def evaluate(root,m,actors,who,replay):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);history=read(root/'inputs/histories.json')[who];actor=next(a for a in actors if a['id']==who);ref=checked(read(root/'inputs'/f'reference-{who}.json'));fold=ref['fold'];fits={v:{} for v in policy.VARIANTS};full_data={};training_data={};task_values=values.task_values(model,history)
    for cutoff in cfg['cutoffs']:
        training=job(root,f'train-{fold}-{cutoff}');require(who not in training['training_ids'],'Target leaked into pooled set coefficients');p=ref['parameters'][str(cutoff)]
        train_data=policy.design(model,history,cutoff,p,'duration_streak');training_data[cutoff]=train_data
        for variant in policy.VARIANTS:
            if variant in ('H','current_streak'):f=dict(ref['archived'][variant]['fits'][str(cutoff)])
            else:
                x=policy.features(train_data['states'],variant);f=policy.fit(x,train_data['base'],train_data['actions'],train_data['eligible'],training['models'][variant]['coefficients'],.25)
            fits[variant][str(cutoff)]=f
        end=200 if cutoff in (150,200) else cutoff+25;full_data[cutoff]=policy.design(model,history,end,p,'duration_streak')
    random=simulation.streams(model,f"{cfg['seed']}:free:{who}",cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history];models={};cell_records={'full':{},'primary':{}};age_records={'full':{},'primary':{}};baseline=None
    for variant in policy.VARIANTS:
        forecasts=[];primary=None
        for cutoff in cfg['cutoffs']:
            d={**full_data[cutoff],'x':policy.features(full_data[cutoff]['states'],variant)};p=ref['parameters'][str(cutoff)];theta=fits[variant][str(cutoff)]['coefficients'];a,b=ref['heads'][str(cutoff)]
            if cutoff<200:
                rolling_data={k:(value[:cutoff+25] if isinstance(value,(list,np.ndarray)) else value) for k,value in d.items()};forecasts.append(score(model,history,rolling_data,p,theta,a,b,cutoff,cutoff+25,task_values))
            if cutoff==150:primary=score(model,history,d,p,theta,a,b,150,200,task_values)
            if cutoff in (150,200):
                prob=policy.probabilities(d,np.array(theta));cell_records['primary' if cutoff==150 else 'full'][variant]=summary.cells(model,history,d['states'],prob,151 if cutoff==150 else 1,200)
                age_records['primary' if cutoff==150 else 'full'][variant]=summary.age_cells(model,history,d['states'],prob,151 if cutoff==150 else 1,200)
                trace=policy.scalar_trace(model,history[:len(d['base'])],p,variant,theta);error=float(np.max(np.abs(prob-[r['probabilities'] for r in trace])));require(error<1e-12,'Scalar/vector set probabilities differ')
                if variant in policy.NEW_VARIANTS:fits[variant][str(cutoff)]['scalar_projection']={'maximum_probability_error':error}
        p=ref['parameters']['200'];theta=fits[variant]['200']['coefficients'];arrays=simulation.simulate(model,p,*ref['heads']['200'],variant,theta,random,mask);check=simulation.checks(model,p,*ref['heads']['200'],variant,theta,random,mask,arrays)
        if variant=='H':baseline=arrays
        else:require(np.array_equal(arrays['choices']<0,baseline['choices']<0),'Timeout control changed')
        if variant in ('H','current_streak'):
            archive=ref['archived'][variant];core={k:arrays[k] for k in ('choices','outcomes','response_ms','rt_available','set_masks','streaks')}
            require(simulation.hashes(core)==archive['trajectory_hashes'][:cfg['fresh_repeats']],'Archived trajectory changed')
            require(simulation.draws(arrays)==archive['fresh'][:cfg['fresh_repeats']],'Archived fresh metrics changed')
            require(primary==archive['primary'] and forecasts==[s for s in archive['forecasts'] if s['cutoff'] in cfg['cutoffs']],'Archived forecasts changed')
            for role in ('full','primary'):require(cell_records[role][variant]==ref['archive_cells'][role][variant],'Archived cells changed')
        target=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        models[variant]={'fits':fits[variant],'primary':primary,'forecasts':forecasts,'fresh':simulation.draws(arrays),'array_file':str(target.relative_to(root)),'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':check}
    return {'participant':who,'profile':actor['original_profile'],'fold':fold,'models':models,'cells':cell_records,'age_cells':age_records,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),
        'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)}}


def worker(root,key,replay):
    root=Path(root);m,actors=load(root);target=path(root,key)
    if target.exists() and not replay:require(source_helpers.read_job(target)['manifest_sha256']==m['sha256'],'Wrong cached set scope');return key,sha(target)
    start=time.monotonic()
    if key.startswith('train-'):
        _,fold,cutoff=key.split('-');result=train(root,m,int(fold),int(cutoff))
    else:result=evaluate(root,m,actors,key[len('evaluate-'):],replay)
    if replay:require(source_helpers.read_job(target)['result']==result,'Complete set replay differs: '+key)
    else:source_helpers.save_job(target,{'manifest_sha256':m['sha256'],'result':result,'elapsed_seconds':time.monotonic()-start})
    return key,sha(target)


def run(root,selected,workers,replay,completed):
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
            stages=[[k for k in keys(m) if k.startswith(prefix)] for prefix in ('train-','evaluate-')];done=0
            for stage in stages:run(root,stage,args.workers,False,done);done+=len(stage)
            saved=aggregate(root);files={}
            for stage in stages:files.update(run(root,stage,args.workers,True,len(files)))
            require(saved==aggregate(root,False),'Duration aggregate replay differs');files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')});files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')})
            write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),'files_sha256':files,
                'scope':'All pooled/individual shrinkage fits, frozen-past set/streak/age/member cells, primary/rolling forecasts, scalar and source controls, fresh arrays/hashes and aggregates replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
