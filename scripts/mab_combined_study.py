#!/usr/bin/env python3
"""Frozen factorial composition of demographic, belief and observer components."""
import argparse
import concurrent.futures
import importlib.metadata
import os
from pathlib import Path
import shutil
from statistics import mean
import time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import mab_combined_models as policy
import mab_combined_simulation as simulation
import mab_combined_summary as summary
import mab_duration_study as legacy

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'reports/profile-fidelity-v2/mab-set-duration-20261202';DEMO=ROOT/'reports/profile-fidelity-v2/demographic-profiles-20261202';OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-combined-20261202';VERSION='mab-combined-1.0'
read,write,seal,checked,sha,digest,require,lease,source_helpers,helper=(getattr(legacy,k) for k in ('read','write','seal','checked','sha','digest','require','lease','source_helpers','helper'))


def implementation():
    old=legacy.implementation();paths=(__file__,policy.__file__,simulation.__file__,summary.__file__,policy.belief.__file__,policy.window.__file__,policy.demographic.__file__,simulation.learned.__file__,simulation.monitored.__file__)
    return {'scripts':{**old['scripts'],**{Path(p).name:sha(p) for p in paths}},'packages':old['packages']}


def prepare(root,engineering):
    sources={'duration':SOURCE,'demographic':DEMO,'belief':SOURCE.parent/'mab-belief-learning-20261202','window':SOURCE.parent/'mab-window-observer-20261202'};receipts={}
    for key,path in sources.items():
        m,v=checked(read(path/'manifest.json')),checked(read(path/'VERIFICATION.json'));require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified source required: '+key)
        for name,value in v['files_sha256'].items():require(sha(path/name)==value,'Source changed: '+key+'/'+name)
        require(implementation()['packages']==m['implementation']['packages'],'Use frozen numerical packages');receipts[key]=(m,v)
    m=receipts['duration'][0];require(m['configuration']['fold_assignment']==receipts['demographic'][0]['configuration']['fold_assignment'],'Source folds differ')
    require(not root.exists() or not any(root.iterdir()),'Use new output directory');all_actors=read(SOURCE/'inputs/participants.json');assignment=m['configuration']['fold_assignment']
    actors=[a for a in all_actors if not engineering or assignment[a['id']]==0 and a['provenance']['split']=='development']
    if engineering:actors=actors[:3]
    ids=[a['id'] for a in actors];cutoffs=[150,200] if engineering else [100,125,150,175,200];folds=[0] if engineering else list(range(5))
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/histories.json',root/'inputs/histories.json');shutil.copyfile(DEMO/'inputs/demographics.json',root/'inputs/demographics.json')
    for fold in folds:
        for c in cutoffs:
            dn=f'jobs/train-MAB-{fold}-{c}.json.gz';sn=f'jobs/train-{fold}-{c}.json.gz';d=source_helpers.read_job(DEMO/dn)['result'];s=source_helpers.read_job(SOURCE/sn)['result']
            write(root/'inputs'/f'training-{fold}-{c}.json',seal({'training_ids':d['training_ids'],'parameters':{i:f['parameters'] for i,f in d['cohort_fit']['actors'].items()},
                'prior':d['cohort_fit']['final_prior'],'parameter_names':d['parameter_names'],'regression':d['models']['both']['prior_regression'],'member_pooled':s['models']['duration_member'],
                'bindings':[{'source':'demographic','path':dn,'sha256':sha(DEMO/dn)},{'source':'duration','path':sn,'sha256':sha(SOURCE/sn)}]}))
    for who in ids:
        sn=f'jobs/evaluate-{who}.json.gz';dn=f'jobs/evaluate-MAB-{who}.json.gz';hn=f'inputs/reference-{who}.json';s=source_helpers.read_job(SOURCE/sn)['result'];d=source_helpers.read_job(DEMO/dn)['result'];h=checked(read(SOURCE/hn))
        write(root/'inputs'/f'reference-{who}.json',seal({'fold':s['fold'],'parameters':{'pooled':h['parameters'],'demo':d['models']['both']['parameters']},'heads':{'common':h['heads'],'demo':d['models']['both']['omission_heads']},
            'archived':{'H':s['models']['H'],'member':s['models']['duration_member']},'bindings':[{'source':'duration','path':sn,'sha256':sha(SOURCE/sn)},{'source':'duration','path':hn,'sha256':sha(SOURCE/hn)},{'source':'demographic','path':dn,'sha256':sha(DEMO/dn)}]}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    for key,(sm,sv) in receipts.items():write(root/'provenance'/f'{key}-manifest.json',sm);write(root/'provenance'/f'{key}-verification.json',sv)
    shutil.copyfile(ROOT/'deployment/mab-combined/DESIGN.txt',root/'provenance/DESIGN.txt')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'population_ids':m['configuration']['population_ids'],'fold_assignment':assignment,'folds_to_run':folds,
        'variants':list(policy.VARIANTS),'cutoffs':cutoffs,'fresh_repeats':4 if engineering else 256,'seed':m['configuration']['seed'],'primary':[150,200]},'implementation':implementation(),'files_sha256':files,
        'limits':['Internal exploratory study on an already examined cohort; no independent human validation, causal demographic or assistant-response claim.',
            'Main D factor changes policy/RT priors, not common omission heads; combined_demo_head separately tests demographic response-status moderation.',
            'Belief dynamics are reused, but the belief/member residuals are jointly fitted with H fixed, unlike the earlier all-H-parameter belief refit.',
            'Training H demographic regressions and within-prefix residual calibration are in-sample within the training48; target whole fold is excluded.',
            'Common prefix scope100/125/150/175/200: rolling101-200 only. Early26-100 windows are tested in generated full tasks, not held-out early forecasts.',
            'Population/parameter fitting and model selection uncertainty omitted;20000 person-bootstrap intervals are conditional, exploratory/unadjusted and overlapping.',
            'Full-history fitted reconstruction and task-noise gap intervals are distinct from future prediction and independent new people.',
            'No desired scores, profile-label predictors, hidden reversals, empirical future injection, live actor promotion or changes to older studies.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(manifest)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen combined code/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen combined input changed: '+name)
    return m,read(root/'inputs/participants.json')


def keys(m):return [*[f'train-{fold}-{c}' for fold in m['configuration']['folds_to_run'] for c in m['configuration']['cutoffs']],*['evaluate-'+i for i in m['configuration']['ids']]]
def path(root,key):return root/'jobs'/(key+'.json.gz')
def job(root,key):return source_helpers.read_job(path(root,key))['result']


def train(root,m,fold,cutoff):
    model=source_helpers.frozen_model(root);receipt=checked(read(root/'inputs'/f'training-{fold}-{cutoff}.json'));ids=receipt['training_ids'];history=read(root/'inputs/histories.json');metadata={p['participant_id']:p for p in checked(read(root/'inputs/demographics.json'))['participants']}
    require(ids==[i for i in m['configuration']['population_ids'] if m['configuration']['fold_assignment'][i]!=fold],'Wrong training fold');demographic={}
    for who in ids:
        prior=dict(receipt['prior']);pred=policy.demographic.prior_for(receipt['regression'],metadata,who);prior.update({k:float(np.clip(v,*model.BOUNDS[k])) for k,v in zip(receipt['parameter_names'],pred)})
        seed=int(digest([who,fold,cutoff,'combined-demographic-training'])[:16],16)%2**32
        fit=policy.member.original.original.fit(model,history[who][:cutoff],prior,model.GLOBAL_DEFAULT,seed,initial=receipt['parameters'][who]);demographic[who]={**fit,'prior':prior,'seed':seed}
    families={}
    for family in policy.FAMILIES:
        parameters={who:demographic[who]['parameters'] if policy.CONFIG[family][0] else receipt['parameters'][who] for who in ids}
        data={who:policy.design(model,history[who],cutoff,parameters[who],family) for who in ids}
        if family=='member':pooled=receipt['member_pooled']
        else:
            joined={k:np.concatenate([data[who][k] for who in ids]) for k in ('x','base','actions','eligible')};pooled=policy.fit(joined,np.zeros(len(policy.names(family))),family,True)
        adapted={};xs=[];offsets=[];actions=[]
        for who in ids:
            adapted[who]=policy.fit(data[who],policy.prior_for(pooled,family),family);x,off,y=policy.observer_data(model,model.canonical(history[who][:cutoff]),parameters[who],family,adapted[who]['coefficients'],data[who]);xs.append(x);offsets.append(off);actions.append(y)
        gain=policy.window.fit(np.concatenate(xs),np.concatenate(offsets),np.concatenate(actions));families[family]={'pooled':pooled,'adapted':adapted,'observer':gain}
    return {'fold':fold,'cutoff':cutoff,'training_ids':ids,'demographic_H':demographic,'models':families}


def evaluate(root,m,actors,who,replay):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);history=model.canonical(read(root/'inputs/histories.json')[who]);actor=next(a for a in actors if a['id']==who);ref=checked(read(root/'inputs'/f'reference-{who}.json'));fold=ref['fold'];fits={f:{} for f in policy.FAMILIES};full_data={};trained={};task_values=legacy.values.task_values(model,history)
    for c in cfg['cutoffs']:
        training=job(root,f'train-{fold}-{c}');require(who not in training['training_ids'],'Target leaked into training');trained[c]=training
        for family in policy.FAMILIES:
            p=ref['parameters']['demo' if policy.CONFIG[family][0] else 'pooled'][str(c)];data=policy.design(model,history,c,p,family)
            fits[family][str(c)]=dict(ref['archived']['member']['fits'][str(c)]) if family=='member' else policy.fit(data,policy.prior_for(training['models'][family]['pooled'],family),family)
        end=200 if c in (150,200) else c+25
        for mode in ('pooled','demo'):full_data[c,mode]=policy.design(model,history,end,ref['parameters'][mode][str(c)],'demo_belief')
    random=simulation.streams(model,f"{cfg['seed']}:free:{who}",cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history];models={};cell_records={'full':{},'primary':{}};age_records={'full':{},'primary':{}};cores={}
    for variant in policy.VARIANTS:
        family=policy.family(variant);variant_fits=ref['archived']['H']['fits'] if variant=='H' else fits[family];forecasts=[];primary=None;period_records={}
        for c in cfg['cutoffs']:
            mode='demo' if policy.CONFIG[variant][0] else 'pooled';p=ref['parameters'][mode][str(c)];theta=variant_fits[str(c)]['coefficients'];gain=trained[c]['models'][family]['observer']['gains'];data=full_data[c,mode];data={**data,'x':policy.features(data['states'],variant)}
            records=policy.trace(model,history[:len(data['base'])],p,variant,theta,gain,data);prob=np.array([r['probabilities'] for r in records]);scored={'base':prob,'x':np.zeros((*prob.shape,0)),'actions':data['actions'],'eligible':data['eligible']};heads=ref['heads']['demo' if variant=='combined_demo_head' else 'common'][str(c)]
            if c<200:
                end=c+25;rolling={k:v[:end] for k,v in scored.items()};forecasts.append(legacy.score(model,history,rolling,p,[],*heads,c,end,task_values))
            if c==150:
                primary=legacy.score(model,history,scored,p,[],*heads,150,200,task_values)
                period_records={name:legacy.score(model,history,{k:v[:end] for k,v in scored.items()},p,[],*heads,start,end,task_values) for name,start,end in (('late',150,175),('after',175,200))}
            if c in (150,200):
                role='primary' if c==150 else 'full';first=151 if c==150 else 1
                cell_records[role][variant]=summary.cells(model,history,data['states'],prob,first,200);age_records[role][variant]=summary.age_cells(model,history,data['states'],prob,first,200)
        p=ref['parameters']['demo' if policy.CONFIG[variant][0] else 'pooled']['200'];theta=variant_fits['200']['coefficients'];gain=trained[200]['models'][family]['observer']['gains'];heads=ref['heads']['demo' if variant=='combined_demo_head' else 'common']['200']
        arrays=simulation.simulate(model,p,*heads,variant,theta,gain,random,mask);check=simulation.checks(model,p,*heads,variant,theta,gain,random,mask,arrays)
        if variant in ('H','member'):
            archive=ref['archived'][variant];core={k:arrays[k] for k in ('choices','outcomes','response_ms','rt_available','set_masks','streaks','episode_age','member_runs')}
            require(simulation.hashes(core)==archive['trajectory_hashes'][:cfg['fresh_repeats']],'Archived arrays changed');require(simulation.draws(arrays)==archive['fresh'][:cfg['fresh_repeats']],'Archived metrics changed')
            require(primary==archive['primary'] and forecasts==[s for s in archive['forecasts'] if s['cutoff'] in cfg['cutoffs']],'Archived forecasts changed')
        if variant!='combined_demo_head' and cores:require(np.array_equal(arrays['choices']<0,cores['H']['choices']<0),'Common timeout control changed')
        if policy.CONFIG[variant][2]=='observe_only':cores[variant]=arrays
        if variant in ('window','demo_window','belief_window','combined'):
            for k in ('choices','outcomes','rt_available'):require(np.array_equal(arrays[k][:,:25],cores[family][k][:,:25]),'Window correction changed first25')
        target=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        selected_fits={str(c):variant_fits[str(c)] for c in cfg['cutoffs']}
        rates={name:float(arrays[name].mean()) for name in ('flagged','applied')};rates['early_applied']=float(arrays['applied'][:,25:100].mean());rates['late_applied']=float(arrays['applied'][:,150:175].mean());rates['outside_applied']=float(arrays['applied'][:,np.r_[0:25,100:150,175:200]].mean())
        models[variant]={'fits':selected_fits,'primary':primary,'forecasts':forecasts,'periods':period_records,'fresh':simulation.draws(arrays),'observer_rates':rates,'array_file':str(target.relative_to(root)),'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':check}
    return {'participant':who,'profile':actor['original_profile'],'fold':fold,'models':models,'cells':cell_records,'age_cells':age_records,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)}}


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
            require(saved==aggregate(root,False),'Combined aggregate replay differs');files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')});files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')})
            write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),'files_sha256':files,
                'scope':'All pooled/individual shrinkage fits, frozen-past combined belief/observer cells, primary/rolling forecasts, scalar and source controls, fresh arrays/hashes and aggregates replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
