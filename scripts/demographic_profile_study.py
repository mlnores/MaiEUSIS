#!/usr/bin/env python3
"""Frozen participant-heldout demographic profile experiment for MAB and TBS."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
from statistics import mean
import time

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import demographic_profile_models as demo
import demographic_tbs_simulation as tbs_sim
import demographic_profile_summary as summary
import mab_joint_refit as mab_fit
import mab_objective_fit as six
import mab_trend_models as mab_policy
import mab_omission_model as om
import mab_omission_simulation as mab_sim
import mab_trend_simulation as array_io
import mab_refit_metrics as values
import mab_discrepancy_study as old
import mab_discrepancy_diagnostics as environment
import tbs_feature_ablation as ab
import tbs_final_state_refinement as tbs_fit
import tbs_rollout_diagnostics as rollout
import tbs_fresh_fidelity as tbs_metrics

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'reports/profile-fidelity-v2/demographic-profiles-20261202'
MAB=ROOT/'reports/profile-fidelity-v2/mab-omission-calibration'
TBS=ROOT/'profile-fidelity-v2-received/fidelity-v2-tbs-results'
TBS_SELECTED=ROOT/'reports/profile-fidelity-v2/tbs-final-state'
DEMOGRAPHICS=ROOT/'reports/profile-fidelity-v2/demographics-20261202'
VERSION='demographic-profile-fidelity-1.1'
CUTOFFS={'MAB':(100,125,150,175,200),'TBS':(64,96,128,160,192)}
read,write,seal,checked,sha,digest,require,lease=(getattr(ab,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    modules=(__file__,demo.__file__,tbs_sim.__file__,summary.__file__,summary.confidence.__file__,mab_fit.__file__,six.__file__,mab_policy.__file__,om.__file__,mab_sim.__file__,array_io.__file__,values.__file__,old.__file__,environment.__file__,ab.__file__,tbs_fit.__file__,tbs_fit.previous.__file__,rollout.__file__,tbs_metrics.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in modules},'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def validated(root):
    m,v=checked(read(root/'manifest.json')),checked(read(root/'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256']==m['sha256'] and not m['engineering'],'Use verified scientific source')
    for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Source changed: '+name)
    return m,v


def folds(actors,k):
    assigned={};sizes=[0]*k;counts={'m':[0]*k,'f':[0]*k}
    for sex in ('f','m'):
        selected=sorted([a for a in actors if a['recorded_sex']==sex],key=lambda a:digest([a['participant_id'],'demographic-fold-v1']))
        for actor in selected:
            f=min(range(k),key=lambda j:(counts[sex][j],sizes[j],j));assigned[actor['participant_id']]=f;sizes[f]+=1;counts[sex][f]+=1
    return assigned


def keys(m):
    cfg=m['configuration'];ids=cfg['ids']
    return [*['point-TBS-'+i for i in ids],*[f'train-{task}-{fold}-{c}' for task in CUTOFFS for fold in range(cfg['folds']) for c in CUTOFFS[task]],
        *[f'evaluate-{task}-{i}' for task in CUTOFFS for i in ids]]


def prepare(root,engineering):
    mm,mv=validated(MAB);tm,ta,th,packages=ab.validate_source(TBS);sm,sv=validated(TBS_SELECTED)
    require(packages==implementation()['packages'],'Use frozen .venv numerical packages')
    dv=checked(read(DEMOGRAPHICS/'VERIFICATION.json'))
    for name,value in dv['files_sha256'].items():require(sha(DEMOGRAPHICS/name)==value,'Demographic import changed')
    metadata=checked(read(DEMOGRAPHICS/'participants-common60.json'))
    require(sha(Path(metadata['source']['workbook']))==metadata['source']['workbook_sha256'],'Demographic workbook changed')
    require(metadata['source']['cohort_manifest_sha256']==mm['sha256'],'Demographic cohort scope differs')
    actors=read(MAB/'inputs/participants.json');require({a['id'] for a in actors}=={a['id'] for a in ta},'Task cohorts differ')
    require(not root.exists() or not any(root.iterdir()),'Use new empty output directory')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in ab.PROFILES]
    reference_indices={a['id']:i for i,a in enumerate(actors)}
    actors=[a for a in actors if not engineering or a['id'] in fixtures];ids=[a['id'] for a in actors]
    write(root/'inputs/participants.json',actors);write(root/'inputs/demographics.json',metadata)
    write(root/'inputs/MAB-reference-indices.json',reference_indices)
    write(root/'inputs/MAB-histories.json',read(MAB/'inputs/histories.json'));write(root/'inputs/TBS-histories.json',th)
    for c in CUTOFFS['MAB']:
        shutil.copyfile(MAB/'inputs'/f'policy-{c}.json',root/'inputs'/f'MAB-reference-{c}.json')
        write(root/'inputs'/f'MAB-omission-{c}.json',seal(old.read_job(MAB/'jobs'/f'fit-{c}.json.gz')['result']['models']['shared_time']))
    reference={}
    for actor in actors:
        who=actor['id'];j=checked(read(TBS_SELECTED/'jobs'/f'{who}.json'))['result']
        reference[who]={str(r['cutoff']):r['parameters'] for r in j['prefix_fits'] if r['family']=='goal_previous_gain' and r['scheme']=='state_ridge10'}
        reference[who]['192']=next(r['parameters'] for r in j['full_fits'] if r['family']=='goal_previous_gain' and r['scheme']=='state_ridge10')
    write(root/'inputs/TBS-reference.json',reference)
    for path in (MAB/'provenance/runtime').rglob('*.py'):
        rel=path.relative_to(MAB/'provenance/runtime');other=TBS/'provenance/runtime'/rel
        require(other.exists() and sha(other)==sha(path),'Task runtimes differ: '+str(rel))
        target=root/'provenance/runtime'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(__file__).parent/name,target)
    for name,value in (('MAB-manifest',mm),('MAB-verification',mv),('TBS-manifest',tm),('TBS-selected-manifest',sm),('TBS-selected-verification',sv),('demographic-verification',dv)):
        write(root/'provenance'/f'{name}.json',value)
    shutil.copyfile(ROOT/'deployment/demographic-profiles/DESIGN.txt',root/'provenance/DESIGN.txt')
    by={p['participant_id']:p for p in metadata['participants']};selected=[by[i] for i in ids];k=2 if engineering else 5
    shuffled=sorted(ids,key=lambda i:digest([i,'joint-demographic-shuffle-20261202']))
    donor={who:shuffled[(j+1)%len(ids)] for j,who in enumerate(shuffled)}
    cfg={'ids':ids,'folds':k,'fold_assignment':folds(selected,k),'variants':list(demo.VARIANTS),'fixtures':fixtures,
        'shuffled_donor':donor,'ridge':demo.RIDGE,'fresh_repeats':4 if engineering else 256,
        'MAB_seed':mm['configuration']['fresh_seed'],'TBS_seed':'demographic-TBS-fidelity-20261202-v1',
        'cutoffs':{t:list(c) for t,c in CUTOFFS.items()},'primary':{'MAB':[150,200],'TBS':[128,192]},
        'age_scale_years':10.,'sex_coding':'f=1,m=0, centered in training people; recorded Sex, not inferred gender identity',
        'prior_SD_and_optimizer':'Existing individual H and TBS penalties/budgets retained; no demographic slopes forced by sign.',
        'MAB_omission_moderators':'Shared time coefficient prior SD 2, age/sex modifiers SD 1, each signed with bounds +/-4; shared bounds +/-8.'}
    require(set(cfg['fold_assignment'])==set(ids),'Incomplete folds')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    m=seal({'version':VERSION,'engineering':engineering,'configuration':cfg,'implementation':implementation(),'files_sha256':files,
        'limits':['Internal exploratory study on the same examined 60 people, not independent human validation or causal demographic attribution.',
            'Primary demographic comparison is against the same participant-heldout pooled baseline; the previous MAB reference uses all-60 prefix priors and is descriptive.',
            'Demographic prior regressions use point-fitted parameters and fixed ridge 10. Standardized coefficient associations are not unbiased cognitive mechanisms.',
            'TBS retains its existing participant-specific feature standardization, latent uniform offer law, state penalties and separate constant omission probability.',
            'MAB tests demographic-conditioned policy/RT priors and omission-time slopes together, with losses decomposed by component. It does not identify a physical deadline mechanism.',
            'Full-history individual refits generate reconstruction tasks only; prospective forecasts use prefixes and exclude the target person from population learning.',
            'One prespecified joint age/sex shuffle is a diagnostic control, not a permutation significance test.',
            'Participant bootstrap intervals condition on fitted fold models and omit fitting/model-selection uncertainty; overlapping primary/rolling scopes are not independent replications.',
            'No profile score or experimental outcome ordering is used as a fitting target. No assistance-response benefits or actor promotion are tested.']})
    write(root/'manifest.json',m);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(m)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen demographic code/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen demographic input changed: '+name)
    return m,read(root/'inputs/participants.json')


def meta(root,m,variant):
    by={p['participant_id']:p for p in checked(read(root/'inputs/demographics.json'))['participants']}
    return {i:by[m['configuration']['shuffled_donor'][i]] for i in m['configuration']['ids']} if variant=='shuffled' else by


def path(root,key):return root/'jobs'/(key+'.json.gz')
def result(root,key):return old.read_job(path(root,key))['result']
def model_for(root,task):return old.frozen_model(root) if task=='MAB' else ab.frozen_model(root)


def tbs_data(model,history,cutoff):return ab.matrix(model,history[:cutoff],'goal_previous_gain')


def point_tbs(root,who):
    model=model_for(root,'TBS');history=read(root/'inputs/TBS-histories.json')[who];reference=read(root/'inputs/TBS-reference.json')[who];fits={}
    for c in CUTOFFS['TBS']:
        data=tbs_data(model,history,c);p,diagnostic=tbs_fit.fit(model,data,'state_ridge10',c)
        if str(c) in reference:require(float(np.max(np.abs(ab.probabilities(data,p)-ab.probabilities(data,reference[str(c)]))))<1e-6,'Archived TBS candidate projection differs')
        fits[str(c)]={'parameters':p,'fit':diagnostic}
    return {'participant':who,'fits':fits}


def train(root,m,task,fold,cutoff):
    ids=[i for i in m['configuration']['ids'] if m['configuration']['fold_assignment'][i]!=fold];model=model_for(root,task)
    histories=read(root/'inputs'/f'{task}-histories.json');fits={}
    if task=='MAB':
        cohort=mab_fit.cohort_fit(model,histories,ids,'pooled',lambda who:int(digest([who,fold,cutoff,'demographic-training'])[:16],16)%2**32,cutoff=cutoff)
        names=[k for k in model.names('H') if k!='omission_logit'];targets=[[cohort['actors'][i]['parameters'][k] for k in names] for i in ids]
        center=[cohort['final_prior'][k] for k in names];widths=[model.PRIOR_SCALES[k] for k in names]
        y=[[r['timed_out'] for r in histories[i][:cutoff]] for i in ids]
    else:
        points={i:result(root,'point-TBS-'+i)['fits'][str(cutoff)]['parameters'] for i in ids};names=['intercept',*next(iter(points.values()))['features']]
        targets=[[p['intercept'],*p['coefficients']] for p in points.values()];center=(np.sum(targets,axis=0)/(len(ids)+1)).tolist()
        weights=tbs_fit.penalty(names[1:],'state_ridge10');widths=(1/np.sqrt(weights)).tolist();cohort={'individual_point_fit_ids':ids}
    for variant in demo.VARIANTS[1:]:
        metadata=meta(root,m,variant);reg=demo.prior_regression(metadata,ids,variant,targets,center,widths)
        fitted={'prior_regression':reg}
        if task=='MAB':fitted['omission']=demo.omission_cohort(y,metadata,ids,variant)
        fits[variant]=fitted
    return {'task':task,'fold':fold,'cutoff':cutoff,'training_ids':ids,'parameter_names':names,'cohort_fit':cohort,'models':fits}


def hashes(arrays):
    return [hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][r]).tobytes() for k in sorted(arrays))).hexdigest() for r in range(len(arrays['choices']))]


def mab_score(model,history,parameters,intercept,slope,cutoff,end):
    task_values=values.task_values(model,history);base=mab_policy.score(model,'H',history,parameters,task_values,cutoff,end)
    old_om=parameters['omission_logit'];miss=np.array([r['timed_out'] for r in history[cutoff:end]])
    base['source_omission_nll']=float(np.sum(np.logaddexp(0,old_om)-miss*old_om))
    return om.score(base,history,task_values,intercept,slope)


def tbs_score(model,history,parameters,cutoff,end):
    data=ab.matrix(model,history[:end],'goal_previous_gain');rows=ab.predict_rows(data,parameters,cutoff,end-cutoff)
    final=[r for r in rows if r['index']%8==0]
    return {'cutoff':cutoff,'end':end,'choice_loss':mean(r['choice_log_loss'] for r in rows),'brier':mean(r['brier'] for r in rows),
        'rt_loss':None,'omission_loss':None,'value_bias':None,'value_abs_error':None,
        'final_choice_loss':mean(r['choice_log_loss'] for r in final) if final else None,'risk_calibration':mean(r['risky_probability']-r['observed_risky'] for r in rows),'prediction':rows}


def evaluate(root,m,actors,task,who,replay):
    model=model_for(root,task);cfg=m['configuration'];fold=cfg['fold_assignment'][who];history=read(root/'inputs'/f'{task}-histories.json')[who]
    actor=next(a for a in actors if a['id']==who);trained={c:result(root,f'train-{task}-{fold}-{c}') for c in CUTOFFS[task]};models={}
    if task=='MAB':
        random=mab_sim.streams(model,f'{cfg["MAB_seed"]}:free:{who}',cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history]
        original_index=read(root/'inputs/MAB-reference-indices.json')[who]
        reference_om={c:checked(read(root/'inputs'/f'MAB-omission-{c}.json')) for c in CUTOFFS[task]}
        observed={**environment.window_metrics(history,1,200),'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)}
    else:
        random=tbs_sim.streams(model,f'{cfg["TBS_seed"]}:{who}',cfg['fresh_repeats']);observed=tbs_metrics.empirical_metrics(history)
    for variant in demo.VARIANTS:
        parameters={};fit_records={};heads={};forecasts=[]
        for cutoff,training in trained.items():
            require(who not in training['training_ids'],'Target person leaked into population fit')
            if variant=='reference':
                if task=='MAB':
                    p=checked(read(root/'inputs'/f'MAB-reference-{cutoff}.json'))['models']['H']['actors'][who]
                    heads[cutoff]=(reference_om[cutoff]['intercepts'][original_index],reference_om[cutoff]['slope'])
                else:p=result(root,'point-TBS-'+who)['fits'][str(cutoff)]['parameters']
                diagnostic={'source_reference':True}
            else:
                metadata=meta(root,m,variant);reg=training['models'][variant]['prior_regression'];prior=demo.prior_for(reg,metadata,who)
                if task=='MAB':
                    prior_dict=dict(training['cohort_fit']['final_prior'])
                    prior_dict.update({k:float(np.clip(a,*model.BOUNDS[k])) for k,a in zip(training['parameter_names'],prior)})
                    fitted=mab_fit.fit(model,history[:cutoff],prior_dict,model.GLOBAL_DEFAULT,int(digest([who,cutoff,'demographic-test'])[:16],16)%2**32)
                    p=fitted['parameters'];diagnostic=fitted;heads[cutoff]=demo.omission_for(training['models'][variant]['omission'],metadata,who,history[:cutoff])
                else:p,diagnostic=demo.fit_tbs(model,tbs_data(model,history,cutoff),cutoff,prior)
            parameters[str(cutoff)]=p;fit_records[str(cutoff)]=diagnostic
            if cutoff<CUTOFFS[task][-1]:
                end=cutoff+(25 if task=='MAB' else 32)
                forecasts.append(mab_score(model,history,p,*heads[cutoff],cutoff,end) if task=='MAB' else tbs_score(model,history,p,cutoff,end))
        c,end=cfg['primary'][task];primary=mab_score(model,history,parameters[str(c)],*heads[c],c,end) if task=='MAB' else tbs_score(model,history,parameters[str(c)],c,end)
        full=CUTOFFS[task][-1];p=parameters[str(full)]
        if task=='MAB':
            arrays=mab_sim.simulate(model,p,*heads[full],random,mask);check=mab_sim.checks(model,p,*heads[full],random,mask,arrays);draws=mab_sim.draws(arrays)
        else:
            omission=(sum(r['timed_out'] for r in history)+.5)/(len(history)+1)
            arrays=tbs_sim.simulate(model,p,random,omission);check=tbs_sim.checks(model,tbs_fit.sampler_parameters(model,p,'goal_previous_gain'),random,omission,arrays);draws=tbs_sim.draws(arrays)
        target=root/'fresh'/task/variant/f'{who}.npz'
        if replay:array_io.verify(target,arrays)
        else:array_io.save(target,arrays)
        models[variant]={'parameters':parameters,'fit_records':fit_records,'omission_heads':{str(k):list(v) for k,v in heads.items()},
            'primary':primary,'forecasts':forecasts,'fresh':draws,'array_file':str(target.relative_to(root)),'trajectory_hashes':hashes(arrays),'scalar_reference':check}
    return {'task':task,'participant':who,'profile':actor['original_profile'],'fold':fold,'observed':observed,'models':models}


def worker(root,key,replay=False):
    root=Path(root);m,actors=load(root);target=path(root,key)
    if target.exists() and not replay:
        require(old.read_job(target)['manifest_sha256']==m['sha256'],'Wrong cached scope');return key,sha(target)
    started=time.monotonic()
    if key.startswith('point-TBS-'):value=point_tbs(root,key[len('point-TBS-'):])
    elif key.startswith('train-'):
        _,task,fold,cutoff=key.split('-');value=train(root,m,task,int(fold),int(cutoff))
    else:
        _,task,who=key.split('-');value=evaluate(root,m,actors,task,who,replay)
    value['elapsed_seconds']=time.monotonic()-started
    if replay:
        saved=old.read_job(target);require(saved['manifest_sha256']==m['sha256'],'Wrong replay scope')
        require({k:v for k,v in value.items() if k!='elapsed_seconds'}=={k:v for k,v in saved['result'].items() if k!='elapsed_seconds'},'Complete demographic replay differs: '+key)
    else:old.save_job(target,{'manifest_sha256':m['sha256'],'result':value})
    return key,sha(target)


def run_keys(root,selected,workers,replay=False,completed=0):
    m,_=load(root);hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for future in concurrent.futures.as_completed([pool.submit(worker,str(root),key,replay) for key in selected]):
            key,value=future.result();hashes[str(path(root,key).relative_to(root))]=value
            write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,'completed_jobs':completed+len(hashes) if replay else len(list((root/'jobs').glob('*.gz'))),
                'total_jobs':len(keys(m)),'latest_job':key,'engineering':m['engineering']})
            print('Replayed' if replay else 'Completed',key,flush=True)
    return hashes


def stages(m):
    all_keys=keys(m)
    return [[k for k in all_keys if k.startswith(prefix)] for prefix in ('point-','train-MAB-','train-TBS-','evaluate-MAB-','evaluate-TBS-')]


def summarize(root,save=True):
    m,actors=load(root);result=summary.summarize(root,m,actors,old.read_job)
    if save:write(root/'summary.json',seal(result));summary.report(root,result,m)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=OUTPUT);p.add_argument('--engineering',action='store_true');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--stage',choices=('prepare','run','summarize','verify','all'),default='all');args=p.parse_args();root=args.output_dir.resolve()
    require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count')
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m,_=load(root);require(m['engineering']==args.engineering,'Engineering/scientific mode mismatch')
        if args.stage=='all' and read(root/'status.json').get('verified'):
            v=checked(read(root/'VERIFICATION.json'))
            require(v['manifest_sha256']==m['sha256'] and v['verified'],'Wrong verification scope')
            for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Verified result changed: '+name)
            print('Already complete and verified; matching results reused unchanged.');return
        try:
            if args.stage in ('run','all'):
                for selected in stages(m):run_keys(root,selected,args.workers)
            if args.stage in ('summarize','all'):summarize(root)
            if args.stage in ('verify','all'):
                hashes={}
                for selected in stages(m):hashes.update(run_keys(root,selected,args.workers,True,len(hashes)))
                require(checked(read(root/'summary.json'))==seal(summarize(root,False)),'Summary replay differs')
                hashes.update(m['files_sha256'])
                for f in (root/'fresh').rglob('*.npz'):hashes[str(f.relative_to(root))]=sha(f)
                for name in ('summary.json','REPORT.txt'):hashes[name]=sha(root/name)
                write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),
                    'files_sha256':hashes,'scope':'Every participant-only training fit, demographic prior and omission fit, heldout-person adaptation/forecast, full-task array/hash/scalar projection and aggregate replayed exactly.'}))
                write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as error:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','verified':False,'error':str(error)});raise


if __name__=='__main__':main()
