#!/usr/bin/env python3
"""Score-controlled reconstruction with sealed calibration and disjoint validation."""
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
import mab_score_priority_models as policy
import mab_score_priority_simulation as simulation
import mab_score_priority_summary as summary
import mab_duration_study as legacy

ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'reports/profile-fidelity-v2/mab-set-duration-20261202';OUTPUT=SOURCE.parent/'mab-score-priority-20261203';VERSION='mab-score-priority-1.0'
read,write,seal,checked,sha,digest,require,lease,source_helpers,helper=(getattr(legacy,k) for k in ('read','write','seal','checked','sha','digest','require','lease','source_helpers','helper'))


def implementation():
    _,binary=policy.native();old=legacy.implementation();paths=(__file__,policy.__file__,simulation.__file__,summary.__file__,Path(policy.__file__).with_name('mab_score_priority_core.c'))
    return {'scripts':{**old['scripts'],**{Path(p).name:sha(p) for p in paths}},'packages':old['packages'],'native':{'binary_sha256':sha(binary),'source_sha256':sha(paths[-1]),'compiler':subprocess.run(['/usr/bin/clang','--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0],'architecture':platform.machine(),'flags':['-O3','-dynamiclib','-Wl,-no_uuid']}}


def prepare(root,engineering):
    m,v=checked(read(SOURCE/'manifest.json')),checked(read(SOURCE/'VERIFICATION.json'));require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified source required')
    for name,value in v['files_sha256'].items():require(sha(SOURCE/name)==value,'Source changed: '+name)
    require(implementation()['packages']==m['implementation']['packages'],'Frozen numerical packages required');require(not root.exists() or not any(root.iterdir()),'Use new output directory')
    actors=read(SOURCE/'inputs/participants.json');fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in helper.PROFILES];actors=[a for a in actors if not engineering or a['id'] in fixtures];ids=[a['id'] for a in actors]
    write(root/'inputs/participants.json',actors);shutil.copyfile(SOURCE/'inputs/histories.json',root/'inputs/histories.json')
    for who in ids:
        name=f'jobs/evaluate-{who}.json.gz';hname=f'inputs/reference-{who}.json';j=source_helpers.read_job(SOURCE/name)['result'];h=checked(read(SOURCE/hname))
        write(root/'inputs'/f'reference-{who}.json',seal({'parameters':h['parameters']['200'],'heads':h['heads']['200'],'member_fit':j['models']['duration_member']['fits']['200'],
            'source_job':name,'source_job_sha256':sha(SOURCE/name),'source_input':hname,'source_input_sha256':sha(SOURCE/hname)}))
    for p in (SOURCE/'provenance/runtime').rglob('*.py'):
        target=root/'provenance/runtime'/p.relative_to(SOURCE/'provenance/runtime');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for name in implementation()['scripts']:
        target=root/'provenance/scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'scripts'/name,target)
    _,binary=policy.native();target=root/'provenance/native'/binary.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(binary,target)
    write(root/'provenance/source-manifest.json',m);write(root/'provenance/source-verification.json',v);shutil.copyfile(ROOT/'deployment/mab-score-priority/DESIGN.txt',root/'provenance/DESIGN.txt')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in (root/folder).rglob('*') if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':{'ids':ids,'variants':list(policy.VARIANTS),'calibration_repeats':16 if engineering else 256,'evaluation_repeats':16 if engineering else 1024,
        'calibration_seed':'score-calibration-20261203','evaluation_seed':'score-validation-20261203','bootstrap_seed':20261203},'implementation':implementation(),'files_sha256':files,
        'limits':['Conditional reconstruction fitted to each known realised full score; no unknown-score or new-human predictive claim. One realised total mixes skill and reward luck.',
            'Full-history choice diagnostics are NOT prospective forecasts. Source H/member/timeout parameters fixed; new static preference calibrated only for score.',
            'Independent RNG validation tests Monte Carlo generalisation of the calibrated generator, not independence from the empirical target score.',
            'No rejected validation runs, seed selection, reward/score rewriting, hidden-state policy inputs or profile-gap fitting.',
            'Finite authored candidate grid; caps constrain one-step probability changes, not whole-path behaviour. Strong preference may distort adaptation.',
            'Mean-score MAE, per-run score error and cohort distribution are different endpoints; matching individual totals can overdisperse repeated-run population scores.',
            '20000 paired-person bootstraps conditional on calibration, exploratory/unadjusted; fitting/selection/luck uncertainty omitted. No actor promotion or assistance efficacy.']})
    write(root/'manifest.json',manifest);write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':len(keys(manifest)),'engineering':engineering})


def load(root):
    m=checked(read(root/'manifest.json'));require(m['version']==VERSION and m['implementation']==implementation(),'Frozen score-priority code/native/packages changed')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Frozen score-priority input changed: '+name)
    return m,read(root/'inputs/participants.json')


def keys(m):return [prefix+who for prefix in ('calibrate-','evaluate-') for who in m['configuration']['ids']]
def path(root,key):return root/'jobs'/(key+'.json.gz')
def job(root,key):return source_helpers.read_job(path(root,key))['result']


def calibrate(root,m,who):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);r=checked(read(root/'inputs'/f'reference-{who}.json'));history=read(root/'inputs/histories.json')[who];target=float(sum(row['outcome'] for row in history));random=simulation.streams(model,cfg['calibration_seed']+':'+who,cfg['calibration_repeats'])
    result=policy.calibrate(r['parameters'],r['member_fit']['coefficients'],random,r['heads'],target);return {'participant':who,**result}


def evaluate(root,m,actors,who,replay):
    cfg=m['configuration'];model=source_helpers.frozen_model(root);r=checked(read(root/'inputs'/f'reference-{who}.json'));history=model.canonical(read(root/'inputs/histories.json')[who]);actor=next(a for a in actors if a['id']==who);cal=job(root,'calibrate-'+who);p=r['parameters'];theta=r['member_fit']['coefficients'];heads=r['heads'];mask=[row['response_ms'] is not None for row in history]
    random=simulation.streams(model,cfg['evaluation_seed']+':'+who,cfg['evaluation_repeats']);cal_random=simulation.streams(model,cfg['calibration_seed']+':'+who,cfg['calibration_repeats']);require(not set(random['seeds'])&set(cal_random['seeds']),'Calibration/evaluation seeds overlap');data=policy.member.design(model,history,200,p,'duration_member');base=policy.member.probabilities(data,np.array(theta));chosen=np.flatnonzero(data['eligible']);actions=data['actions'][chosen];models={};baseline=None
    for variant in policy.VARIANTS:
        fit=cal['fits'][variant];anchor,weight=fit['anchor'],fit['weight'];prob=policy.mixture(base,anchor,weight);arrays=simulation.simulate(model,p,*heads,theta,anchor,weight,random,mask);scalar=simulation.checks(model,p,*heads,theta,anchor,weight,random,mask,arrays)
        if variant=='member':baseline=arrays
        else:require(np.array_equal(arrays['choices']<0,baseline['choices']<0),'Common timeout masks changed')
        target=root/'fresh'/variant/(who+'.npz')
        if replay:simulation.verify(target,arrays)
        else:simulation.save(target,arrays)
        models[variant]={'fit':fit,'fresh':simulation.draws(arrays),'array_file':str(target.relative_to(root)),'trajectory_hashes':simulation.hashes(arrays),'scalar_reference':scalar,
            'historical_choice_loss':float(-np.log(prob[chosen,actions]).mean()),'historical_brier':float(np.mean(np.sum((prob[chosen]-np.eye(6)[actions])**2,axis=1))),
            'historical_probabilities':prob.tolist(),'historical_mean_total_variation':float(np.mean(.5*np.abs(prob-base).sum(axis=1)))}
    return {'participant':who,'profile':actor['original_profile'],'target_score':cal['target_score'],'models':models,'observed':{**source_helpers.diagnostic.window_metrics(history,1,200),'recorded_rt_mean':mean(row['response_ms'] for row in history if not row['timed_out'] and row['response_ms'] is not None)}}


def worker(root,key,replay):
    root=Path(root);m,actors=load(root);target=path(root,key)
    if target.exists() and not replay:require(source_helpers.read_job(target)['manifest_sha256']==m['sha256'],'Wrong cached set scope');return key,sha(target)
    start=time.monotonic()
    if key.startswith('calibrate-'):result=calibrate(root,m,key[len('calibrate-'):])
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
            stages=[[k for k in keys(m) if k.startswith(prefix)] for prefix in ('calibrate-','evaluate-')];done=0
            for stage in stages:run(root,stage,args.workers,False,done);done+=len(stage)
            saved=aggregate(root);files={}
            for stage in stages:files.update(run(root,stage,args.workers,True,len(files)))
            require(saved==aggregate(root,False),'Score-priority aggregate replay differs');files.update(m['files_sha256']);files.update({str(f.relative_to(root)):sha(f) for f in (root/'fresh').rglob('*.npz')});files.update({k:sha(root/k) for k in ('summary.json','REPORT.txt')})
            write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':len(keys(m)),'files_sha256':files,
                'scope':'All finite-grid calibration scores/selections, disjoint validation paths, descriptive historical choice diagnostics, scalar/reference controls, fresh arrays/hashes and aggregates replayed exactly.'}))
            write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':len(keys(m)),'total_jobs':len(keys(m)),'engineering':m['engineering']})
        except BaseException as e:
            write(root/'status.json',{**read(root/'status.json'),'status':'interrupted' if isinstance(e,KeyboardInterrupt) else 'failed','verified':False,'error':str(e)});raise


if __name__=='__main__':main()
