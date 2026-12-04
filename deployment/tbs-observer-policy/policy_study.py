#!/usr/bin/env python3
"""Paired current/challenger assistant A/C/D/E/F TBS outcome experiment."""
import argparse
import concurrent.futures
import copy
import os
from pathlib import Path
import shutil
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'deployment/tbs-observer-streak'))
import observer_study as source_study
import paired_sessions as sessions
parent=sessions.parent
read,write,sha,seal,checked,require,digest,lease=(getattr(parent,k) for k in ('read','write','sha','seal','checked','require','digest','lease'))
VERSION='tbs-observer-policy-1.0'


def implementation():
    return {'observer_source':source_study.implementation(),
            'experiment':{p.name:sha(p) for p in sorted(HERE.glob('*.py'))}}


def snapshot(root):
    parent.snapshot(root)
    package=root/'provenance/package'
    for folder in (ROOT/'deployment/tbs-observer-streak',HERE):
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix in ('.py','.md','.sh'):
                target=package/'deployment'/folder.name/p.name
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)


def prepare(root,source,engineering=False):
    require(not root.exists() or not any(root.iterdir()),'Use a fresh output directory')
    sm=source_study.load(source);verification=checked(read(source/'VERIFICATION.json'))
    require(verification['verified'] and verification['manifest_sha256']==sm['sha256'] and verification['replayed_cutoffs']==3,'Verified empirical observer study required')
    for name,value in verification['files_sha256'].items():require(sha(source/name)==value,'Changed observer source '+name)
    source_study.check_actor_source(checked(read(source/'inputs/SOURCE.json')))
    actors=ROOT/'deployment/proactive-tbs-style/inputs';parent.validate_inputs(actors)
    assistant=checked(read(source/'assistant-observers.json'))
    require(assistant['role']=='assistant_prediction_only' and assistant['training_cutoff']==128,'Prefix128 assistant fits required')
    people=read(actors/'participants.json')
    require(set(assistant['people'])=={p['id'] for p in people},'Common60 assistant/person mismatch')
    for who,p in assistant['people'].items():
        require(p['last_outcome']['features']==list(sessions.streak.names('last_outcome')),'Changed challenger feature set')
        require(all(i<=128 for i in p['last_outcome']['training_transition_indices']),'Future empirical response in fit')
    fixtures=[next(p['id'] for p in people if p['original_profile']==group and p['provenance']['split']=='development') for group in parent.old.helper.PROFILES]
    cfg={'seed':'proactive-style-20261203-v1','repeats':1 if engineering else 6,
         'ids':fixtures if engineering else [p['id'] for p in people],'fixtures':fixtures,
         'observers':list(sessions.OBSERVERS),'challenger':'last_outcome',
         'slots':{'TBS':list(parent.old.policy.slots(192))},
         'settings':copy.deepcopy(sessions.policy.SETTINGS),'tbs_settings':copy.deepcopy(sessions.policy.TBS_SETTINGS),
         'sessions_per_job':30,'primary_executed_sessions_per_job':10,'primary_distinct_design_cells_per_job':7}
    root.mkdir(parents=True,exist_ok=True);shutil.copytree(actors,root/'inputs')
    shutil.copyfile(source/'assistant-observers.json',root/'inputs/assistant-observers.json')
    write(root/'inputs/OBSERVER_SOURCE.json',seal({'manifest_sha256':sm['sha256'],'verification_sha256':sha(source/'VERIFICATION.json'),
         'assistant_sha256':sha(source/'assistant-observers.json'),'retained_actor_sha256':sha(actors/'private.json'),
         'retained_public_sha256':sha(actors/'public.json'),'selected_variant':'last_outcome','refitted':False}))
    snapshot(root);shutil.copyfile(HERE/'DESIGN.md',root/'DESIGN.md')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    manifest=seal({'version':VERSION,'engineering':engineering,'configuration':cfg,'implementation':implementation(),
                   'files_sha256':files,'design_sha256':sha(root/'DESIGN.md')})
    write(root/'manifest.json',manifest);status(root,manifest,'prepared');return manifest


def load(root):
    m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['implementation']==implementation(),'Changed code/packages/platform')
    require(m['configuration']['settings']==sessions.policy.SETTINGS and m['configuration']['tbs_settings']==sessions.policy.TBS_SETTINGS,'Changed support policy')
    require(sha(root/'DESIGN.md')==m['design_sha256']==sha(HERE/'DESIGN.md'),'Changed protocol')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Changed input/source '+name)
    return m


def inputs(root):
    data=parent.old.inputs(root)
    data['assistant']=checked(read(root/'inputs/assistant-observers.json'))
    data['references']=checked(read(root/'inputs/REFERENCES.json'))
    return data


def tasks(m):return [(who,r) for who in m['configuration']['ids'] for r in range(m['configuration']['repeats'])]


def status(root,m,state,verified=False):
    done=sum((root/'jobs'/f'{who}-r{r}.json.gz').exists() for who,r in tasks(m))
    write(root/'status.json',{'status':state,'verified':verified,'engineering':m['engineering'],
                            'completed_jobs':done,'total_jobs':len(tasks(m)),'synthetic_profiles_changed':False})


def worker(root,who,repeat,preflight=False,replay=False):
    root=Path(root);manifest=load(root)
    path=root/('preflight' if preflight else 'jobs')/f'{who}-r{repeat}.json.gz';path.parent.mkdir(exist_ok=True)
    with lease(path.with_suffix('.lock')):
        if not path.exists() or replay:
            start=time.monotonic()
            result=sessions.run_case(inputs(root),manifest['configuration'],who,repeat,check_parent=preflight)
            result['elapsed_seconds']=time.monotonic()-start
            if replay:
                saved=parent.old.read_job(path)
                require(saved['manifest_sha256']==manifest['sha256'],'Wrong replay scope')
                require({k:v for k,v in result.items() if k!='elapsed_seconds'}=={k:v for k,v in saved['result'].items() if k!='elapsed_seconds'},'Numerical replay differs')
            else:parent.old.write_job(path,{'manifest_sha256':manifest['sha256'],'result':result})
        saved=parent.old.read_job(path);require(saved['manifest_sha256']==manifest['sha256'],'Wrong checkpoint scope')
    return {'file':str(path.relative_to(root)),'sha256':sha(path),'seconds':saved['result']['elapsed_seconds']}


def run(root,workers,preflight=False,replay=False):
    manifest=load(root);todo=[(who,0) for who in manifest['configuration']['fixtures']] if preflight else tasks(manifest)
    hashes={}
    if not preflight:status(root,manifest,'verifying' if replay else 'running')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,str(root),who,r,preflight,replay):(who,r) for who,r in todo}
        for future in concurrent.futures.as_completed(futures):
            item=future.result();hashes[item['file']]=item['sha256']
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed',*futures[future],f"{item['seconds']:.1f}s",flush=True)
            if not preflight:status(root,manifest,'verifying' if replay else 'running')
    if preflight:write(root/'PREFLIGHT.json',seal({'manifest_sha256':manifest['sha256'],'ready':True,'jobs':4,'files_sha256':hashes,
                                               'checks':'All thirty sessions and retained-parent current A/C/D/E/F reproduced on four existing profile fixtures.'}))
    return hashes


def verify(root,workers):
    import policy_summary
    m=load(root);saved=checked(read(root/'summary.json'));hashes=run(root,workers,replay=True)
    require(saved==policy_summary.summarize(root,save=False),'Aggregate replay differs')
    p=checked(read(root/'PREFLIGHT.json'));require(p['ready'] and p['manifest_sha256']==m['sha256'],'Wrong preflight scope')
    for name,value in p['files_sha256'].items():require(sha(root/name)==value,'Changed preflight')
    hashes.update(p['files_sha256']);hashes.update(m['files_sha256'])
    for name in ('manifest.json','DESIGN.md','PREFLIGHT.json','summary.json','REPORT.txt'):hashes[name]=sha(root/name)
    provenance=checked(read(root/'inputs/OBSERVER_SOURCE.json'))
    require(sha(root/'inputs/private.json')==provenance['retained_actor_sha256'] and sha(root/'inputs/public.json')==provenance['retained_public_sha256'],'Participant inputs changed')
    write(root/'VERIFICATION.json',seal({'verified':True,'manifest_sha256':m['sha256'],'full_jobs_replayed':len(tasks(m)),
            'files_sha256':hashes,'actor_refitted':False,'assistant_refitted':False,
            'scope':'Every closed-loop trajectory, gate, prompt, evaluator-only audit, control and participant-first aggregate replayed.'}))
    status(root,m,'complete',verified=True)


def verified_reuse(root,m):
    v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Wrong verified scope')
    for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Changed verified result '+name)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--observer-source',type=Path,default=ROOT/'reports/tbs-observer-streak/run-20261204-v2')
    p.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','all'),default='all')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--engineering',action='store_true')
    args=p.parse_args();root=args.output_dir.resolve()
    require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count')
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.observer_source.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m=load(root);require(m['engineering']==args.engineering,'Engineering mode mismatch')
        if args.stage=='all' and read(root/'status.json').get('verified'):
            verified_reuse(root,m);print('Already complete and verified.',flush=True);return
        if args.stage in ('preflight','all'):run(root,args.workers,preflight=True)
        if args.stage in ('run','all'):
            ready=checked(read(root/'PREFLIGHT.json'));require(ready['ready'] and ready['manifest_sha256']==m['sha256'],'Complete preflight first')
            run(root,args.workers)
        if args.stage in ('summarize','verify','all'):
            require(all((root/'jobs'/f'{who}-r{r}.json.gz').exists() for who,r in tasks(m)),'Incomplete run')
        if args.stage in ('summarize','all'):
            import policy_summary
            policy_summary.summarize(root)
        if args.stage in ('verify','all'):verify(root,args.workers)


if __name__=='__main__':main()
