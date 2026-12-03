#!/usr/bin/env python3
"""Frozen two-state engagement test on the retained member actor."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import platform
import shutil
from statistics import mean
import subprocess
import time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import mab_engagement_models as policy
import mab_engagement_simulation as simulation
import mab_engagement_summary as summary
import mab_engagement_reference as reference
import mab_duration_study as legacy

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'reports/profile-fidelity-v2/mab-set-duration-20261202';WINDOW=SOURCE.parent/'mab-window-observer-20261202';OUTPUT=SOURCE.parent/'mab-engagement-20261202';VERSION='mab-engagement-1.0'
read,write,seal,checked,sha,digest,require,lease,source_helpers,helper=(getattr(legacy,k) for k in ('read','write','seal','checked','sha','digest','require','lease','source_helpers','helper'))


def implementation():
    _,binary=policy.native();old=legacy.implementation();paths=(__file__,policy.__file__,simulation.__file__,summary.__file__,reference.__file__,Path(policy.__file__).with_name('mab_engagement_core.c'))
    return {'scripts':{**old['scripts'],**{Path(p).name:sha(p) for p in paths}},'packages':old['packages'],'native':{'binary_sha256':sha(binary),'source_sha256':sha(paths[-1]),'compiler':subprocess.run(['/usr/bin/clang','--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0],'architecture':platform.machine(),'flags':['-O3','-dynamiclib','-Wl,-no_uuid']}}


def prepare(root,engineering):
    sources={'duration':SOURCE,'window':WINDOW};receipts={}
    for key,path in sources.items():
        m,v=checked(read(path/'manifest.json')),checked(read(path/'VERIFICATION.json'));require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified source required')
        for name,value in v['files_sha256'].items():require(sha(path/name)==value,'Source changed: '+key+'/'+name)
        require(implementation()['packages']==m['implementation']['packages'],'Frozen numerical packages required');receipts[key]=(m,v)
    m=receipts['duration'][0];require(not root.exists() or not any(root.iterdir()),'Use new output directory');all_actors=read(SOURCE/'inputs/participants.json');assignment=m['configuration']['fold_assignment']
    actors=[a for a in all_actors if not engineering or assignment[a['id']]==0 and a['provenance']['split']=='development']
    if engineering:actors=actors[:3]
    ids=[a['id'] for a in actors];cutoffs=[150,200] if engineering else [25,50,75,100,125,150,175,200];folds=[0] if engineering else list(range(5))
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/histories.json',root/'inputs/histories.json')
    for fold in folds:
        for c in cutoffs:
            dn=f'inputs/training-{fold}-{c}.json';pn=f'jobs/train-{fold}-{c}.json.gz';d=checked(read(SOURCE/dn));pool=source_helpers.read_job(SOURCE/pn)['result']['models']['duration_member'];w=source_helpers.read_job(WINDOW/pn)['result']
            require(d['training_ids']==w['training_ids'],'Training people differ');require(d['parameters']=={i:f['parameters'] for i,f in w['cohort']['actors'].items()},'Source H offsets differ')
            write(root/'inputs'/f'training-{fold}-{c}.json',seal({'training_ids':d['training_ids'],'parameters':d['parameters'],'member_pooled':pool,
                'heads':{who:[w['omission']['intercepts'][j],w['omission']['slope']] for j,who in enumerate(w['training_ids'])},
                'bindings':[{'source':'duration','path':dn,'sha256':sha(SOURCE/dn)},{'source':'duration','path':pn,'sha256':sha(SOURCE/pn)},{'source':'window','path':pn,'sha256':sha(WINDOW/pn)}]}))
    for who in ids:
        sn=f'jobs/evaluate-{who}.json.gz';hn=f'inputs/reference-{who}.json';s=source_helpers.read_job(SOURCE/sn)['result'];h=checked(read(SOURCE/hn))
        write(root/'inputs'/f'reference-{who}.json',seal({'fold':s['fold'],'parameters':h['parameters'],'heads':h['heads'],'archived':{'H':s['models']['H'],'member':s['models']['duration_member']},
            'bindings':[{'source':'duration','path':sn,'sha256':sha(SOURCE/sn)},{'source':'duration','path':hn,'sha256':sha(SOURCE/hn)}]}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    _,binary=policy.native();target=root/'provenance/native'/binary.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(binary,target)
    for key,(sm,sv) in receipts.items():write(root/'provenance'/f'{key}-manifest.json',sm);write(root/'provenance'/f'{key}-verification.json',sv)
    shutil.copyfile(ROOT/'deployment/mab-engagement/DESIGN.txt',root/'provenance/DESIGN.txt')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'population_ids':m['configuration']['population_ids'],'fold_assignment':assignment,'folds_to_run':folds,'variants':list(policy.VARIANTS),
        'cutoffs':cutoffs,'fresh_repeats':4 if engineering else 256,'seed':m['configuration']['seed'],'primary':[150,200]},'implementation':implementation(),'files_sha256':files,
        'limits':['Internal exploratory study on an already examined cohort; latent states are model variables, not observed fatigue/distraction labels.',
            'Fixed H/member policy and learning updates: new layer models choices, statuses and recorded RT, not reduced feedback encoding or learning.',
            'Population offsets use training48 within-prefix calibration; whole target fold excluded. Source fits and priors remain frozen.',
            'Random/habit lapse choices, two-state Markov dynamics and initial stationary occupancy are authored restrictions; not all engagement models or an IID control.',
            'Time slope signed; neither declining focus nor increased timeouts forced. Source time-varying omission offsets remain and individual levels can adjust.',
            'State joint emissions can change timeout masks; only original H/member source arrays remain exact. Current RT updates next-state inference, never its own choice prediction.',
            '20000 person-bootstrap intervals condition on fits; fitting/model-selection uncertainty omitted, scopes overlap, comparisons unadjusted.',
            'Full-history fitted reconstruction and task-noise gap intervals are distinct from future prediction/new humans. No actor promotion or assistance efficacy.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(manifest)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen engagement code/native/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen engagement input changed: '+name)
    return m,read(root/'inputs/participants.json')


def keys(m):return [*[f'train-{fold}-{c}' for fold in m['configuration']['folds_to_run'] for c in m['configuration']['cutoffs']],*['evaluate-'+i for i in m['configuration']['ids']]]
def path(root,key):return root/'jobs'/(key+'.json.gz')
def job(root,key):return source_helpers.read_job(path(root,key))['result']


def train(root,m,fold,cutoff):
    model=source_helpers.frozen_model(root);r=checked(read(root/'inputs'/f'training-{fold}-{cutoff}.json'));ids=r['training_ids'];history=read(root/'inputs/histories.json');adapted={};data=[]
    require(ids==[i for i in m['configuration']['population_ids'] if m['configuration']['fold_assignment'][i]!=fold],'Wrong training fold')
    for who in ids:
        d=policy.member.design(model,history[who],cutoff,r['parameters'][who],'duration_member');adapted[who]=policy.member.fit(d['x'],d['base'],d['actions'],d['eligible'],r['member_pooled']['coefficients'],.25)
        data.append(policy.design(model,history[who],cutoff,r['parameters'][who],adapted[who]['coefficients'],r['heads'][who]))
    matrix=np.stack(data);models={v:policy.fit(matrix,v,True) for v in policy.NEW_VARIANTS}
    return {'fold':fold,'cutoff':cutoff,'training_ids':ids,'member_adapted':adapted,'models':models}


def score(history,data,trace,cutoff,end,task_values):
    pred=trace[cutoff:end];rows=history[cutoff:end];eligible=data[cutoff:end,16].astype(bool);timed=data[cutoff:end,18].astype(bool);actions=data[cutoff:end,15].astype(int);prob=pred[:,3:9];missed=data[cutoff:end,17];q=pred[:,2]
    conditional=np.sum(prob*np.asarray(task_values['arm_values'])[cutoff:end],axis=1);chosen=np.array(task_values['chosen_expected_values'])[cutoff:end];choice=(1-missed)*(chosen-conditional);omission=(q-missed)*(conditional+200);residual=choice+omission
    return {'cutoff':cutoff,'end':end,'choice_loss':float(pred[eligible,10].mean()),'brier':float(np.mean(np.sum((prob[eligible]-np.eye(6)[actions[eligible]])**2,axis=1))),
        'rt_loss':float(pred[timed,11].mean()) if np.any(timed) else None,'omission_loss':float(pred[:,9].mean()),'joint_loss':float(pred[:,9:12].sum()/(end-cutoff)),
        'choice_count':int(eligible.sum()),'rt_count':int(timed.sum()),'probabilities':prob.tolist(),'rt_locations':pred[:,12:14].tolist(),'attention_prior':pred[:,0].tolist(),'attention_posterior':pred[:,1].tolist(),
        'omission_nll':float(pred[:,9].sum()),'omission_probabilities':q.tolist(),'omission_brier':float(np.mean((q-missed)**2)),'expected_omissions':float(q.sum()),'observed_omissions':int(missed.sum()),
        'value_bias':float(residual.sum()),'value_abs_error':float(abs(residual.sum())),'responded_choice_component':float(choice.sum()),'omission_component':float(omission.sum())}


def evaluate(root,m,actors,who,replay):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);history=model.canonical(read(root/'inputs/histories.json')[who]);actor=next(a for a in actors if a['id']==who);ref=checked(read(root/'inputs'/f'reference-{who}.json'));fold=ref['fold'];fits={v:{} for v in policy.VARIANTS};full_data={};values=legacy.values.task_values(model,history)
    for c in cfg['cutoffs']:
        trained=job(root,f'train-{fold}-{c}');require(who not in trained['training_ids'],'Target leaked into engagement population');p=ref['parameters'][str(c)];theta=ref['archived']['member']['fits'][str(c)]['coefficients'];head=ref['heads'][str(c)];data=policy.design(model,history,c,p,theta,head)
        for v in policy.VARIANTS:
            fits[v][str(c)]={'global':policy.GMEAN.tolist(),'individual':[[0.,0.,0.]],'source_baseline':True} if v in ('H','member') else policy.fit(data,v,g=trained['models'][v]['global'])
        end=200 if c in (150,200) else c+25
        for v in ('H','member'):full_data[c,v]=policy.design(model,history,end,p,[] if v=='H' else theta,head)
    random=simulation.streams(model,f"{cfg['seed']}:free:{who}",cfg['fresh_repeats']);mask=[r['response_ms'] is not None for r in history];models={}
    for v in policy.VARIANTS:
        forecasts=[];primary=None;full_trace=None;maximum=0.
        for c in cfg['cutoffs']:
            data=full_data[c,'H' if v=='H' else 'member'];fit=fits[v][str(c)];_,_,output=policy.evaluate(data,fit['global'],fit['individual'],v,True);trace=output[0]
            if c in (150,200):
                other=reference.trace(data,fit['global'],fit['individual'][0],policy.kind(v));error=float(np.max(np.abs(trace-other)));require(error<1e-10,'Native/independent engagement projection differs');maximum=max(maximum,error)
            if c<200:
                scored=score(history,data,trace,c,c+25,values)
                if v in ('H','member'):
                    old=next(x for x in ref['archived'][v]['forecasts'] if x['cutoff']==c)
                    for key in ('choice_loss','brier','rt_loss','omission_loss','value_bias','joint_loss'):require(scored[key] is old[key] is None or scored[key] is not None and old[key] is not None and abs(scored[key]-old[key])<1e-9,'Source forecast changed: '+key)
                    scored=old
                forecasts.append(scored)
            if c==150:
                primary=score(history,data,trace,150,200,values)
                if v in ('H','member'):
                    for key in ('choice_loss','brier','rt_loss','omission_loss','value_bias','joint_loss'):require(primary[key] is ref['archived'][v]['primary'][key] is None or primary[key] is not None and ref['archived'][v]['primary'][key] is not None and abs(primary[key]-ref['archived'][v]['primary'][key])<1e-9,'Source primary changed: '+key)
                    primary=ref['archived'][v]['primary']
            if c==200:full_trace=trace
        p=ref['parameters']['200'];theta=[] if v=='H' else ref['archived']['member']['fits']['200']['coefficients'];fit=fits[v]['200'];g=fit['global'];eta=fit['individual'][0];arrays=simulation.simulate(model,p,*ref['heads']['200'],v,theta,g,eta,random,mask);check=simulation.checks(model,p,*ref['heads']['200'],v,theta,g,eta,random,mask,arrays)
        if v in ('H','member'):
            core={k:arrays[k] for k in ('choices','outcomes','response_ms','rt_available','set_masks','streaks','episode_age','member_runs')};old=ref['archived'][v]
            require(simulation.hashes(core)==old['trajectory_hashes'][:cfg['fresh_repeats']],'Archived arrays changed');require(simulation.draws(arrays)==old['fresh'][:cfg['fresh_repeats']],'Archived fresh metrics changed')
        target=root/'fresh'/v/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        state={'observed_history_mean_prior':float(full_trace[:,0].mean()),'observed_history_mean_posterior':float(full_trace[:,1].mean()),'observed_history_prior_by25':[float(full_trace[j:j+25,0].mean()) for j in range(0,200,25)],
            'fresh_true_lapse_rate':float(arrays['attention_state'].mean()),'fresh_prior_mean':float(arrays['attention_prior'].mean()),'fresh_first50_lapse':float(arrays['attention_state'][:,:50].mean()),'fresh_last50_lapse':float(arrays['attention_state'][:,150:].mean())}
        models[v]={'fits':fits[v],'primary':primary,'forecasts':forecasts,'fresh':simulation.draws(arrays),'array_file':str(target.relative_to(root)),'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':check,'native_reference_max_error':maximum,'full_trace':full_trace.tolist(),'state_diagnostics':state}
    return {'participant':who,'profile':actor['original_profile'],'fold':fold,'models':models,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),'recorded_rt_mean':mean(r['response_ms'] for r in history if not r['timed_out'] and r['response_ms'] is not None)}}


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
            require(saved==aggregate(root,False),'Engagement aggregate replay differs');files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')});files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')})
            write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),'files_sha256':files,
                'scope':'All pooled/individual shrinkage fits, all engagement filters, primary/rolling forecasts, scalar and source controls, fresh arrays/hashes and aggregates replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
