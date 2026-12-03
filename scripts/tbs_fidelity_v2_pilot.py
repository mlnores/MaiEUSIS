#!/usr/bin/env python3
"""Unassisted latent-offer TBS fidelity study; no assistance or anticipation."""
import argparse
import concurrent.futures
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from statistics import mean

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime' if (ROOT/'runtime').exists() else ROOT))
import mab_fidelity_v2_pilot as helper
from socratic_prototype.reconstruction import tbs_structure as model
from socratic_prototype.empirical.evaluation import omission_rate

VERSION='tbs-fidelity-v2-pilot-1.0'
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,n) for n in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():return {**helper.implementation(),'runner_sha256':sha(__file__),'helper_runner_sha256':sha(helper.__file__)}


def prepare(root,inputs,engineering=False,repeats=256,recovery_repeats=4):
    root=Path(root);inputs=Path(inputs);require(not root.exists() or not any(root.iterdir()),'Use a new empty output directory')
    actors=read(inputs/'participants.json');obs=read(inputs/'observations.json')
    require(len(actors)==60 and all(a['provenance']['source_id'] not in ('E002','E003') for a in actors),'Common-60 source required')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in helper.PROFILES]
    if engineering:actors=[a for a in actors if a['id'] in fixtures]
    histories={a['id']:obs['TBS'][a['provenance']['source_id']] for a in actors}
    require(repeats>=2 and recovery_repeats>=1 and all(len(h)==192 for h in histories.values()),'Full TBS histories and positive simulation/recovery counts required')
    require(all(r['timed_out'] or r['choice'] in ('safe','risky') for h in histories.values() for r in h),'Unknown choice in retained cohort')
    m=seal(dict(version=VERSION,engineering=engineering,configuration=dict(variants=list(model.VARIANTS),training_cutoff=128,repeats=repeats,
        seed='tbs-fidelity-20261129-v1',conditions=['fresh','observed_targets'],profile_labels_used_for_fitting=False,recovery_repeats=recovery_repeats),
        implementation=implementation(),input_files={n:sha(inputs/n) for n in ('participants.json','observations.json','PROVENANCE.json')},
        actors_sha256=digest(actors),histories_sha256=digest(histories),
        scope='Choice prediction and unassisted task/behavior reconstruction; no AI intervention. Latent offers are marginalised, never recovered with certainty.'))
    write(root/'manifest.json',m);write(root/'participants.json',actors);write(root/'histories.json',histories)
    return m


def load(root):
    root=Path(root);m=checked(read(root/'manifest.json'));a=read(root/'participants.json');h=read(root/'histories.json')
    require(m['version']==VERSION and m['implementation']==implementation(),'Frozen TBS code/dependencies changed')
    require(digest(a)==m['actors_sha256'] and digest(h)==m['histories_sha256'],'Frozen TBS inputs changed')
    return m,a,h


def metrics(history,task):
    valid=[r for r in history if not r['timed_out']];pairs=[(a,b) for a,b in zip(history,history[1:]) if a.get('block')==b.get('block') and not a['timed_out'] and not b['timed_out']]
    final=[r for r in valid if r['remaining']==1]
    return dict(attainment=task['targets_attained']/24,score=task['score'],risky_rate=sum(r['choice']=='risky' for r in valid)/len(valid) if valid else 0.,
        final_risky_rate=sum(r['choice']=='risky' for r in final)/len(final) if final else 0.,
        choice_repeat_rate=sum(a['choice']==b['choice'] for a,b in pairs)/len(pairs) if pairs else 0.,
        omission_rate=sum(r['timed_out'] for r in history)/192)


def empirical_metrics(h):
    ends=[r for r in h if r['remaining']==1]
    return metrics(h,dict(targets_attained=sum(r['adjusted_after']>=r['target'] for r in ends),score=sum(r['adjusted_after'] for r in ends)))


def run_case(actor,h,cfg):
    targets=[(r['target'],r['multiplier']) for r in h if r['remaining']==1];out=[]
    for variant in cfg['variants']:
        train,td=model.fit(h[:128],variant);full,fd=model.fit(h,variant)
        legacy_error=None
        if variant=='legacy':
            frozen=actor['task_models']['TBS'];past=[];errors=[]
            for row in h:
                ev=model.evaluation('TBS',row);x=model.features('legacy',ev,past,model.PAIRS[0])
                errors.append(abs(model.probability(x,full)-model.probability(x,frozen)));past.append(row)
            legacy_error=max(errors);require(legacy_error<1e-5,'Refitted legacy TBS does not reproduce frozen baseline probabilities')
        prediction=model.predictive(h,variant,train)
        draws=[]
        for condition in cfg['conditions']:
            for repeat in range(cfg['repeats']):
                seed=f'{cfg["seed"]}:{actor["id"]}:{repeat}'
                hh,native=model.simulate(full,variant,seed,omission_rate(h),targets if condition=='observed_targets' else None)
                draws.append(dict(condition=condition,repeat=repeat,**metrics(hh,native)))
        recovery=[]
        for repeat in range(cfg['recovery_repeats']):
            generated,_=model.simulate(train,variant,f'{cfg["seed"]}:recovery:{actor["id"]}:{variant}:{repeat}',omission_rate(h[:128]))
            scores={}
            for candidate in cfg['variants']:
                fitted,_=model.fit(generated[:128],candidate)
                pred=model.predictive(generated,candidate,fitted);scores[candidate]=mean(r['choice_log_loss'] for r in pred)
            minimum=min(scores.values());recovery.append(dict(repeat=repeat,heldout_choice_log_loss=scores,winners=[v for v,x in scores.items() if abs(x-minimum)<1e-8]))
        out.append(dict(variant=variant,training_parameters=train,training_fit=td,full_parameters=full,full_fit=fd,
                        legacy_reference_max_probability_error=legacy_error,prediction=prediction,draws=draws,conditional_recovery=recovery))
    # All candidates get the same training prefix, held-out trials, target schedules and streams.
    return dict(participant=actor['id'],profile=actor['original_profile'],empirical=empirical_metrics(h),models=out)


def worker(root,who):
    root=Path(root);m,actors,h=load(root);path=root/'jobs'/(who+'.json')
    with lease(path.with_suffix('.lock')):
        if path.exists():
            value=checked(read(path));require(value['manifest_sha256']==m['sha256'],'Wrong job manifest');return value
        result=run_case(next(a for a in actors if a['id']==who),h[who],m['configuration'])
        value=seal(dict(manifest_sha256=m['sha256'],result=result));write(path,value);return value


def summarize(root,save=True):
    root=Path(root);m,actors,_=load(root);jobs=[checked(read(root/'jobs'/(a['id']+'.json'))) for a in actors]
    require(all(j['manifest_sha256']==m['sha256'] for j in jobs),'Mixed TBS scopes')
    rows=[]
    for job in jobs:
        result=job['result']
        for candidate in result['models']:
            for condition in m['configuration']['conditions']:
                draws=[r for r in candidate['draws'] if r['condition']==condition]
                for metric,observed in result['empirical'].items():
                    simulated=mean(r[metric] for r in draws)
                    rows.append(dict(participant=result['participant'],profile=result['profile'],variant=candidate['variant'],condition=condition,metric=metric,
                        observed=observed,simulated=simulated,error=simulated-observed,mean_test_log_loss=mean(r['choice_log_loss'] for r in candidate['prediction'])))
    groups=[]
    for variant in m['configuration']['variants']:
        for condition in m['configuration']['conditions']:
            for profile in ('all',*helper.PROFILES):
                for metric in jobs[0]['result']['empirical']:
                    rr=[r for r in rows if r['variant']==variant and r['condition']==condition and r['metric']==metric and (profile=='all' or r['profile']==profile)]
                    if rr:groups.append(dict(variant=variant,condition=condition,profile=profile,metric=metric,actors=len(rr),observed_mean=mean(r['observed'] for r in rr),simulated_mean=mean(r['simulated'] for r in rr),
                        mae=mean(abs(r['error']) for r in rr),rmse=math.sqrt(mean(r['error']**2 for r in rr)),mean_test_log_loss=mean(r['mean_test_log_loss'] for r in rr)))
    value=seal(dict(manifest_sha256=m['sha256'],engineering=m['engineering'],individual=rows,groups=groups,
        notice='Point fits. Fresh and observed-target simulations are separate estimands; neither replays missing historical displayed pairs. No score or profile ranking is a fitting target.'))
    if save:write(root/'summary.json',value)
    return value


def verify_case(root,who):
    root=Path(root);m,actors,h=load(root);path=root/'jobs'/(who+'.json')
    saved=checked(read(path));require(saved['manifest_sha256']==m['sha256'],'Wrong checkpoint scope')
    require(saved['result']==run_case(next(a for a in actors if a['id']==who),h[who],m['configuration']),'TBS refit/prediction/simulation replay differs')
    return str(path.relative_to(root)),sha(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('prepare','run','summarize','verify','export'),required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'inputs');p.add_argument('--engineering',action='store_true');p.add_argument('--repeats',type=int,default=256);p.add_argument('--recovery-repeats',type=int,default=4);p.add_argument('--workers',type=int,default=64);p.add_argument('--max-jobs',type=int);p.add_argument('--archive',type=Path)
    args=p.parse_args();root=args.output_dir;require(args.workers>0,'Positive workers required')
    if args.stage=='prepare':m=prepare(root,args.inputs,args.engineering,args.repeats,args.recovery_repeats);print(m['sha256']);return
    with lease(root/'.runner.lock'):
        m,actors,_=load(root)
        if args.stage=='run':
            todo=[a['id'] for a in actors if not (root/'jobs'/(a['id']+'.json')).exists()]
            if args.max_jobs is not None:require(args.max_jobs>0,'Positive job limit');todo=todo[:args.max_jobs]
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                fs=[pool.submit(worker,str(root),i) for i in todo]
                for f in concurrent.futures.as_completed(fs):f.result();print('Completed TBS participant',flush=True)
            complete=sum((root/'jobs'/(a['id']+'.json')).exists() for a in actors)
            write(root/'status.json',dict(status='run_complete' if complete==len(actors) else 'incomplete',completed_jobs=complete,total_jobs=len(actors),verified=False))
        elif args.stage=='summarize':summarize(root)
        elif args.stage=='verify':
            files={}
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                for name,h in pool.map(verify_case,[str(root)]*len(actors),[a['id'] for a in actors]):files[name]=h
            require(checked(read(root/'summary.json'))==summarize(root,False),'TBS summary replay differs')
            files['summary.json']=sha(root/'summary.json');write(root/'VERIFICATION.json',seal(dict(manifest_sha256=m['sha256'],verified=True,files_sha256=files)))
            write(root/'status.json',dict(status='complete',verified=True,engineering=m['engineering'],completed_jobs=len(actors),total_jobs=len(actors)))
        else:
            require(args.archive is not None and not args.archive.exists(),'Fresh external archive required')
            require(root.resolve() not in args.archive.resolve().parents,'Export outside run directory')
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Verify before export')
            for name,h in v['files_sha256'].items():require(sha(root/name)==h,'Verified TBS artifact changed')
            with tempfile.TemporaryDirectory() as td:
                stage=Path(td)/'fidelity-v2-tbs-results';shutil.copytree(root,stage,ignore=shutil.ignore_patterns('*.lock','*.tmp'))
                runtime=Path(model.__file__).resolve().parents[1]
                for name,h in m['implementation']['runtime_files'].items():
                    require(sha(runtime/name)==h,'Frozen runtime changed');target=stage/'provenance/runtime/socratic_prototype'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/name,target)
                for script in (Path(__file__),Path(helper.__file__)):
                    target=stage/'provenance/scripts'/script.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(script,target)
                paths=sorted(p for p in stage.rglob('*') if p.is_file());(stage/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in paths))
                with tarfile.open(args.archive,'w:gz') as tf:tf.add(stage,arcname=stage.name)
            Path(str(args.archive)+'.sha256').write_text(sha(args.archive)+'  '+args.archive.name+'\n')


if __name__=='__main__':
    try:main()
    except Exception as error:
        if '--output-dir' in sys.argv:
            target=Path(sys.argv[sys.argv.index('--output-dir')+1])
            if (target/'manifest.json').exists():
                write(target/'status.json',dict(status='failed',error=str(error),verified=False))
        raise
