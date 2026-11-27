#!/usr/bin/env python3
"""Frozen TBS-only matched-content follow-up; never modifies its source study.

Rebuilds unassisted TBS anchors using the original calibrated context and seeds.
Independent single-prompt branches compare content at remaining=5,3,2,1.
"""
import argparse
import collections
import concurrent.futures
import copy
import gzip
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from statistics import mean

for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
os.environ.update(SOCRATIC_LLM='offline',SOCRATIC_LANGUAGE_MODE='bounded',SOCRATIC_INTERPRET_RESPONSES='0')
sys.dont_write_bytecode=True

VERSION='tbs-content-coverage-1.0'
REMAINING=(5,3,2,1)
VARIANTS=('task_aware','needs_focused','untargeted_focus')
PROCESSING=('shared_content','reference')
STYLES=('direct','socratic')
METRICS=('expected_immediate_gain','realized_gain','final_target_probability',
         'block_attained_after_single_prompt','block_score_after_single_prompt')
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
R=None
CP=None


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seal(value):return {**value,'sha256':fingerprint(value)}


def verify_seal(value):
    require(value['sha256']==fingerprint({k:v for k,v in value.items() if k!='sha256'}),'Broken result or manifest seal')
    return value


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def write_gz(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(value,separators=(',',':'),allow_nan=False).encode(),mtime=0));tmp.replace(path)


def read_gz(path):return json.loads(gzip.decompress(Path(path).read_bytes()))


def close(a,b,where='numeric record'):
    if isinstance(a,bool) or isinstance(b,bool):require(type(a) is type(b) and a==b,where)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        require(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),where)
    elif isinstance(a,dict) and isinstance(b,dict):
        require(a.keys()==b.keys(),where+' keys')
        for k in a:close(a[k],b[k],where+'.'+str(k))
    elif isinstance(a,list) and isinstance(b,list):
        require(len(a)==len(b),where+' length')
        for x,y in zip(a,b):close(x,y,where)
    else:require(a==b,where)


def runtime(path):
    global R,CP
    path=Path(path).resolve()
    if 'socratic_prototype' in sys.modules:
        require(Path(sys.modules['socratic_prototype'].__file__).resolve().is_relative_to(path),
                'A different prototype is already imported; run this follow-up in a fresh process')
    sys.path[:0]=[str(path/'scripts'),str(path)]
    R=importlib.import_module('needs_cohort_60_pilot');CP=importlib.import_module('socratic_prototype.content_probes')
    require(Path(R.__file__).resolve().is_relative_to(path),'Wrong historical runner imported')
    return R


def source_assistance(path):
    p=Path(path).resolve();return p/'assistance' if (p/'assistance/manifest.json').exists() else p


def common_snapshot(snapshot):
    """Probe slots replace the old periodic filter, never the graph warrant.

    Each row is a separate single-prompt counterfactual on an A state, so it has
    no preceding delivered probe and does not impose a sequential prompt dose.
    """
    result=copy.deepcopy(snapshot)
    result['delivery_context']['fixed_interval']=1
    require(result['delivery_context']['since_delivery'] is None and result['delivery_context']['delivered_count']==0,
            'Content follow-up requires an unassisted anchor')
    return result


def block_completion(ev,env,actor,history,first_choice,seed,style):
    """Evaluator-only: one prompt, then unaided choices to this block's end.

    Future offers/outcomes never enter focus selection or initial q. Branches
    share future random draws and never alter the anchor or its observer.
    """
    branch=copy.deepcopy(env);model=R.Participant(actor,'TBS','null');model.history=copy.deepcopy(history)
    event=copy.deepcopy(ev);choice=first_choice
    while True:
        feedback=branch.outcome(event,choice);model.observe(event,feedback)
        if event['remaining']==1:break
        event=branch.evaluation(ev['trial_id'].rsplit('_trial_',1)[0],event['index']+1)
        base,p,effect=model.distribution(event,None)
        choice=R.select(p,R.uniform(seed,'content-continuation-choice',event['index'],style))
        if R.uniform(seed,'content-continuation-omission',event['index'],style)<effect['omission_probability']:choice='NO_RESPONSE'
    block=branch.metrics()['blocks'][-1]
    return {'block_attained_after_single_prompt':float(block['attained']),
            'block_score_after_single_prompt':block['score']}


def evaluate(ev,base,omission,env,contents,seed,style,actor,history):
    before=copy.deepcopy(vars(env));before_history=copy.deepcopy(history)
    result=CP.evaluate(ev,base,omission,env,contents,seed,style)
    for processing in PROCESSING:
        for label in VARIANTS:
            value=result[processing][label]
            value.update(block_completion(ev,env,actor,history,value['choice'],seed,style))
    require(vars(env)==before and history==before_history,'Counterfactual mutated the anchor')
    for processing in PROCESSING:
        if processing=='reference' or style=='direct':
            close(result[processing]['task_aware'],result[processing]['needs_focused'],'Structural zero control')
            close(result[processing]['task_aware'],result[processing]['untargeted_focus'],'Untargeted zero control')
    return result


def probe(session,ev,snapshot,observer,prior,base,omission,env,actor,history):
    if ev['remaining'] not in REMAINING:return []
    from socratic_prototype import adaptive_support as support
    from socratic_prototype.intervention_policy import candidates
    profile=session['calibration_sources']['TBS']['profile'];native_snapshot=snapshot;snapshot=common_snapshot(snapshot)
    public_session={**session,'condition':'F','phase':'assisted','calibration_profile':profile,
                    'support_configuration':{'version':support.VERSION,'mode':'needs','prior':prior,'processing':'content'}}
    ctx={'environment':copy.deepcopy(snapshot['environment']),'participant':{
        'support_context':support.context(public_session,history),
        'online_task':{'prediction':observer.predict(ev),'choice_updates':observer.updates}}}
    rows=[]
    for style,condition in zip(STYLES,('C','D')):
        shared={**session,'condition':condition}
        choices=candidates(shared,ev,snapshot)
        c=next((c for c in choices if c['hypothesis'] is None and c['argument_evaluation']=='accepted' and c['timing']['eligible']),None)
        row={'version':VERSION,'index':ev['index'],'remaining':ev['remaining'],'block':ev['block'],'style':style,
             'evaluation':copy.deepcopy(ev),'public_context':ctx,'delivered':c is not None,
             'delivered_variants':{k:c is not None for k in VARIANTS},'contents':{},'effects':{},
             'common_delivery':{'remaining_choices':list(REMAINING),'periodic_filter_interval':1,
                 'independent_single_prompt_branches':True,'individualized_scheduling':False,'candidate':copy.deepcopy(c)},
             'graph':copy.deepcopy(snapshot['graph_argumentation']),
             'anchor_snapshot':copy.deepcopy(native_snapshot)}
        if c:
            args={a['id']:a for a in row['graph']['arguments']}
            require(row['graph']['status']=='complete' and all(args[x]['label']=='accepted' for x in c['supporting_arguments']),
                    'Delivered probe lacks accepted graph proofs')
            row['contents']=CP.content_set('TBS',style,c,ev,ctx,env.seed)
            row['effects']=evaluate(ev,base,omission,env,row['contents'],env.seed,style,actor,history)
        rows.append(row)
    return rows


def coverage(records):
    counts=collections.Counter();distributions=collections.Counter();strata=collections.Counter()
    for row in records:
        counts[f'opportunity|{row["style"]}|remaining_{row["remaining"]}']+=1
        require(row['delivered_variants']=={k:row['delivered'] for k in VARIANTS},'Content-dependent exposure')
        if not row['delivered']:continue
        for label in VARIANTS:counts[f'delivered|{row["style"]}|{label}|{row["contents"][label]["focus"]}|remaining_{row["remaining"]}']+=1
        strata[f'{row["style"]}|{row["contents"]["needs_focused"]["focus"]}']+=1
        effect=row['effects']['shared_content']
        if any(abs(effect['needs_focused']['probabilities'][a]-effect['task_aware']['probabilities'][a])>1e-12 for a in effect['task_aware']['probabilities']):
            distributions[row['style']+'|distinct_choice_distribution']+=1
    return {'counts':dict(counts),'needs_focus_counts':dict(strata),'processing_differences':dict(distributions)}


def ready(coverage_result):
    c=coverage_result['counts']
    for style in STYLES:
        for focus,remaining in (('expected_gain',5),('target_gap',3),('target_gap',2),('final_multiplier',1)):
            require(c.get(f'delivered|{style}|needs_focused|{focus}|remaining_{remaining}',0)>0,
                    f'Preflight coverage failed: no delivered {style} {focus} at remaining={remaining}')
    require(coverage_result['processing_differences'].get('socratic|distinct_choice_distribution',0)>0,
            'Focus names differ but the response distributions do not')
    return True


def prepare(root,source,runtime_root,binding_path):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);runtime(runtime_root)
    binding=read(binding_path);src=source_assistance(source)
    old=verify_seal(read(src/'manifest.json'));status=read(src/'status.json')
    require(old['sha256']==binding['source_manifest_sha256'] and status['status']=='complete' and not old['engineering'],
            'Use the completed scientific common-60 source study')
    impl=R.pilot.implementation()
    require(impl['files']==binding['runtime_files']==old['implementation']['files'],'The historical runtime source changed')
    for name,h in binding['coordinator_files'].items():require(sha(Path(runtime_root)/'scripts'/name)==h,'Historical coordinator changed')
    require(sha(src/'baseline_audit.json')==old['baseline_audit_sha256'],'Independent source A audit changed')
    actors=read(src/'participants.json');require(fingerprint(actors)==old['actors_sha256']==binding['actors_sha256'],'Original actors changed')
    require(len(actors)==60 and old['configuration']['repeats']==6 and old['configuration']['seed']==binding['seed'],'Wrong cohort or seeds')
    jobs=[];source_files={}
    for path in sorted((src/'jobs').glob('*/result.json')):
        job=verify_seal(read(path));require(job['manifest_sha256']==old['sha256'],'Source work-package scope')
        source_files[str(path.relative_to(src))]=sha(path);items={x['file']:x for x in job['checkpoints']}
        anchor='checkpoints/TBS-A.json.gz';cal={}
        require(anchor in items,'Missing source TBS A anchor')
        for task in ('MAB','TBS'):
            compact=f'checkpoints/calibration-{task}.json.gz';item=items[compact];p=path.parent/compact
            require(sha(p)==item['file_sha256'],'Source calibration checkpoint changed')
            rec=verify_seal(read_gz(p));native=path.parent/'checkpoints'/rec['native_file']
            require(sha(native)==rec['native_sha256'],'Source native calibration changed')
            cal[task]={'compact':str(p.relative_to(src)),'native':str(native.relative_to(src)),'digest':rec['sha256']}
            source_files[str(p.relative_to(src))]=sha(p);source_files[str(native.relative_to(src))]=sha(native)
        anchor_path=path.parent/anchor;require(sha(anchor_path)==items[anchor]['file_sha256'],'Source A changed')
        source_files[str(anchor_path.relative_to(src))]=sha(anchor_path)
        jobs.append({'id':job['job_id'],'participant':job['case']['participant'],'repeat':job['case']['repeat'],
                     'source_case':job['case'],'anchor':str(anchor_path.relative_to(src)),'calibrations':cal})
    require(len(jobs)==360 and len({(j['participant'],j['repeat']) for j in jobs})==360,'Incomplete source grid')
    fixtures=[next(j['id'] for j in jobs if j['repeat']==0 and j['participant']==next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development')) for p in PROFILES]
    value={'version':VERSION,'source_manifest_sha256':old['sha256'],'source_root':str(src),'source_files':source_files,
           'runtime_root':str(Path(runtime_root).resolve()),'implementation':impl,'runner_sha256':sha(Path(__file__)),
           'configuration':{'remaining_choices':list(REMAINING),'receptiveness':.6,'styles':list(STYLES),'variants':list(VARIANTS),
                'processing':list(PROCESSING),'metrics':list(METRICS),'repeats':6,'actors':60,'anchor_protocol':'full',
                'seed':old['configuration']['seed'],'opportunities_per_anchor_and_style':96,
                'single_prompt_continuation':'unaided remainder of current block; never feedback to anchor'},
           'actors_sha256':fingerprint(actors),'policy':old['policy'],'study':old['study'],
           'profile_registry':{a['id']:old['configuration']['profile_registry'][a['id']] for a in actors},
           'jobs':jobs,'preflight_jobs':fixtures,'source_configuration':old['configuration'],
           'outcome_limits':['One-step immediate gains and final-choice probabilities are separate from single-prompt block-completion rollouts.',
                'Block rollouts are conditional counterfactuals, not repeated-assistance full-task outcomes. Only A has a full-task score in this follow-up.',
                'Original actors and calibration remain fixed. Reused anchor states and repetitions are not new people or external human validation.']}
    path=root/'manifest.json'
    if path.exists():
        prior=verify_seal(read(path));require({k:v for k,v in prior.items() if k!='sha256'}==value,'Frozen follow-up inputs, runtime or code changed')
    else:
        require(not any(p.name!='.runner.lock' for p in root.iterdir()),'Prepare into an empty new directory')
        write(path,seal(value));write(root/'participants.json',actors)
    return verify_seal(read(path)),actors


def load(root):
    m=verify_seal(read(Path(root)/'manifest.json'));runtime(m['runtime_root'])
    require(m['version']==VERSION and m['runner_sha256']==sha(Path(__file__)),'Follow-up runner changed')
    require(m['implementation']==R.pilot.implementation(),'Frozen follow-up runtime/dependencies changed')
    require(tuple(m['configuration']['remaining_choices'])==REMAINING,'Probe schedule changed')
    actors=read(Path(root)/'participants.json');require(fingerprint(actors)==m['actors_sha256'],'Follow-up actors changed')
    return m,actors


def source_record(m,path):
    p=Path(m['source_root'])/path;require(sha(p)==m['source_files'][path],'A source file changed: '+path);return p


def worker(root,job_id,preflight=False):
    root=Path(root);load(root)
    folder=root/('preflight/jobs' if preflight else 'jobs')/job_id;folder.mkdir(parents=True,exist_ok=True)
    with R.parallel.lease(folder/'.job.lock'):
        return _worker(root,job_id,preflight)


def _worker(root,job_id,preflight=False):
    root=Path(root);m,actors=load(root);job=next(j for j in m['jobs'] if j['id']==job_id)
    output=root/('preflight/jobs' if preflight else 'jobs')/job_id/'result.json.gz'
    if output.exists():
        old=verify_seal(read_gz(output));require(old['manifest_sha256']==m['sha256'],'Checkpoint belongs to another follow-up')
        return old
    actor=next(a for a in actors if a['id']==job['participant']);anchor=verify_seal(read_gz(source_record(m,job['anchor'])))
    require(anchor['case']==job['source_case'] and anchor['run']['condition']=='A','Wrong source anchor')
    src_run=anchor['run'];calibrations={};cal_public={};start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='content-worker-',dir=output.parent.parent if output.parent.parent.exists() else root) as tmp:
        from socratic_prototype.store import Store
        store=Store(Path(tmp)/'transient.sqlite3');ids={}
        for task,paths in job['calibrations'].items():
            native=read_gz(source_record(m,paths['native']));rec=verify_seal(read_gz(source_record(m,paths['compact'])))
            require(rec['sha256']==paths['digest'] and R.calibrations_public(native)==rec['public'],'Calibration cache/public mismatch')
            require(native['completed'] and native['participant_id']==actor['id'],'Wrong reused calibration')
            store.save(native);ids[task]=native['id'];cal_public[task]=rec['public']
        session=store.create({'participant_id':actor['id'],'task':'TBS','condition':'A','phase':'assisted','protocol':'full',
                              'preference':'standard','calibration_ids':ids,'seed':hashlib.sha256(src_run['environment_seed'].encode()).hexdigest()},
                             study=m['study'],synthetic_run={'version':R.SIMULATION_VERSION,'agent_version':R.AGENT_VERSION,'response_version':R.RESPONSE_VERSION})
        env=R.Environment('TBS','full',src_run['environment_seed']);model=R.Participant(actor,'TBS','null')
        observer=R.get_task('TBS').participant_observer(session['calibration_sources']['TBS']['profile'])
        rows=[];trials=[];historical={(p['index'],p['style']):p for p in src_run['content_probes']};historical_checks=0
        for i,original in enumerate(src_run['trials'],1):
            ev=env.evaluation(session['id'],i);event=store.event(session['id'],ev)
            d=event['snapshot']['decision'];require(d['action']=='silence','Anchor received assistance')
            require(event['snapshot']['validation']['conforms'] and event['snapshot']['shacl']['conforms'] is True,'Native anchor validation unavailable or failed')
            store.event(session['id'],{'kind':'delivery','decision_id':d['id'],'index':i,'delivered':False,'generation_latency_ms':0,'reading_exposure_ms':0,'early_attempts':0})
            base,p,effect=model.distribution(ev,None);close(base,original['baseline_probabilities'],'Original A probabilities')
            choice=R.select(p,R.uniform(env.seed,'choice',i))
            if R.uniform(env.seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
            require(choice==original['choice'],'Anchor choice differs from original A')
            current=probe(session,ev,event['snapshot'],observer,m['profile_registry'][actor['id']],base,effect['omission_probability'],env,actor,model.history)
            for row in current:
                old=historical.get((row['index'],row['style']))
                if old is not None:
                    require(old['delivered']==row['delivered'],'Existing-position exposure changed')
                    if row['delivered']:
                        for processing in PROCESSING:
                            for label in VARIANTS:
                                expected=old['effects'][processing][label]
                                close(expected,{k:row['effects'][processing][label][k] for k in expected},'Historical-position content effects')
                    historical_checks+=1
            rows.extend(current)
            fb=env.outcome(ev,choice);require(fb['outcome']==original['outcome'],'Anchor outcome differs from original A')
            store.event(session['id'],fb);model.observe(ev,fb);observer.observe(ev,fb,True)
            trials.append({'evaluation':ev,'choice':choice,'outcome':fb['outcome'],'base':base,'omission_probability':effect['omission_probability']})
            if i in (64,128,192):print(('Preflight' if preflight else 'Scientific'),actor['id'],'repeat',job['repeat'],'anchor',i,'/ 192',flush=True)
        store.finish(session['id'],{'completed':True});close(env.metrics(),src_run['metrics'],'Original A metrics')
    require(len(rows)==192 and len(trials)==192,'Follow-up anchor or opportunity count differs')
    value={'version':VERSION,'manifest_sha256':m['sha256'],'job':job,'preflight':preflight,'profile':actor['original_profile'],
           'split':actor['provenance']['split'],'source_anchor_sha256':m['source_files'][job['anchor']],
           'calibration_public':cal_public,'anchor_trials':trials,'anchor_metrics':env.metrics(),'probes':rows,
           'environment_seed':env.seed,'session_id':session['id'],
           'coverage':coverage(rows),'historical_position_checks':historical_checks,'elapsed_seconds':time.monotonic()-start}
    value=seal(value);write_gz(output,value);return value


def summarize(root,m,results,preflight=False):
    totals=collections.Counter();diffs=collections.Counter();focus=collections.Counter();individual=[]
    for result in results:
        c=result['coverage'];totals.update(c['counts']);diffs.update(c['processing_differences']);focus.update(c['needs_focus_counts'])
    cov={'counts':dict(totals),'needs_focus_counts':dict(focus),'processing_differences':dict(diffs)}
    if preflight:
        complete=len(results)==len(m['preflight_jobs'])
        if complete:ready(cov)
        value=seal({'manifest_sha256':m['sha256'],'ready':complete,'coverage':cov,
                    'fixture_jobs':m['preflight_jobs'],'result_sha256':{r['job']['id']:r['sha256'] for r in results}})
        write(Path(root)/'preflight/coverage.json',value);return value
    by_actor=collections.defaultdict(list)
    for result in results:by_actor[result['job']['participant']].append(result)
    for person,jobs in sorted(by_actor.items()):
        if len(jobs)!=6:continue
        rows=[p for j in jobs for p in j['probes'] if p['delivered']]
        for style in STYLES:
            for processing in PROCESSING:
                for comparison in ('task_aware','untargeted_focus'):
                    for stratum in ('all_positions','remaining_5','remaining_3','remaining_2','remaining_1','target_gap_selected'):
                        selected=[p for p in rows if p['style']==style and (stratum=='all_positions' or stratum=='remaining_'+str(p['remaining']) or
                                  stratum=='target_gap_selected' and p['contents']['needs_focused']['focus']=='target_gap')]
                        for metric in METRICS:
                            pairs=[(p['effects'][processing]['needs_focused'][metric],p['effects'][processing][comparison][metric]) for p in selected]
                            pairs=[(x,y) for x,y in pairs if x is not None and y is not None]
                            if not pairs:continue
                            scale=100 if metric in ('final_target_probability','block_attained_after_single_prompt') else 1
                            values=[scale*(x-y) for x,y in pairs]
                            individual.append({'participant':person,'profile':jobs[0]['profile'],'split':jobs[0]['split'],'style':style,
                                'processing':processing,'contrast':'needs_focused-'+comparison,'stratum':stratum,'metric':metric,
                                'evaluated_states':len(values),'mean_effect':mean(values),'matched_prompt_count_difference':0,
                                'unit':'conditional percentage points' if scale==100 else 'points per single-prompt branch'})
    groups=[]
    keys=sorted({tuple(r[k] for k in ('style','processing','contrast','stratum','metric')) for r in individual})
    for profile in (*PROFILES,'all'):
        for key in keys:
            rows=[r for r in individual if tuple(r[k] for k in ('style','processing','contrast','stratum','metric'))==key and (profile=='all' or r['profile']==profile)]
            if rows:groups.append({'profile':profile,**dict(zip(('style','processing','contrast','stratum','metric'),key)),
                'actors':len(rows),'evaluated_states':sum(r['evaluated_states'] for r in rows),'mean_effect':mean(r['mean_effect'] for r in rows),
                'better':sum(r['mean_effect']>0 for r in rows),'same':sum(r['mean_effect']==0 for r in rows),'worse':sum(r['mean_effect']<0 for r in rows),'unit':rows[0]['unit']})
    value={'version':VERSION,'manifest_sha256':m['sha256'],'complete':len(results)==360,'completed_jobs':len(results),'total_jobs':360,
           'coverage':cov,'individual':individual,'groups':groups,'anchor_task_outcomes':[{'participant':j['job']['participant'],'repeat':j['job']['repeat'],**j['anchor_metrics']} for j in results],
           'limits':m['outcome_limits']}
    write(Path(root)/'analysis.json',value)
    write(Path(root)/'status.json',{'status':'complete' if value['complete'] else 'incomplete','completed_jobs':len(results),'total_jobs':360,'active_jobs':[]})
    return value


def execute(root,workers,preflight=False,max_jobs=None):
    from contextlib import nullcontext
    root=Path(root).resolve();m,actors=load(root)
    with R.parallel.lease(root/'.runner.lock'):
        if not preflight:
            gate=verify_seal(read(root/'preflight/coverage.json'));require(gate['ready'] and gate['manifest_sha256']==m['sha256'],'Pass this manifest\'s full-protocol coverage preflight first')
            ready(gate['coverage'])
            for job_id,digest in gate['result_sha256'].items():
                saved=verify_seal(read_gz(root/'preflight/jobs'/job_id/'result.json.gz'));require(saved['sha256']==digest,'Preflight result changed')
        jobs=m['preflight_jobs'] if preflight else [j['id'] for j in m['jobs']]
        done=[];pending=[]
        for job_id in jobs:
            path=root/('preflight/jobs' if preflight else 'jobs')/job_id/'result.json.gz'
            if path.exists():
                value=verify_seal(read_gz(path));require(value['manifest_sha256']==m['sha256'],'Wrong checkpoint');done.append(value)
            else:pending.append(job_id)
        if max_jobs:pending=pending[:max_jobs]
        summarize(root,m,done,preflight)
        try:
            write(root/('preflight/status.json' if preflight else 'status.json'),{'status':'running','workers':workers,'completed_jobs':len(done),'total_jobs':len(jobs),'pending_jobs':len(pending)})
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(worker,str(root),j,preflight):j for j in pending}
                for f in concurrent.futures.as_completed(futures):
                    done.append(f.result());summarize(root,m,done,preflight)
                    write(root/('preflight/status.json' if preflight else 'status.json'),{'status':'running','workers':workers,'completed_jobs':len(done),'total_jobs':len(jobs),'pending_jobs':len(pending)-(len(done)-sum((root/('preflight/jobs' if preflight else 'jobs')/j/'result.json.gz').exists() for j in jobs if j not in pending))})
                    print('Complete',len(done),'/',len(jobs),futures[f],flush=True)
        except BaseException as error:
            write(root/('preflight/status.json' if preflight else 'status.json'),{'status':'failed','completed_jobs':len(done),'total_jobs':len(jobs),'error':str(error)})
            raise
        if preflight:write(root/'preflight/status.json',{'status':'complete' if len(done)==len(jobs) else 'incomplete','completed_jobs':len(done),'total_jobs':len(jobs)})
        return summarize(root,m,done,preflight)


def export(root,output):
    root=Path(root).resolve();output=Path(output).resolve();m,_=load(root)
    require(not output.exists() and not Path(str(output)+'.sha256').exists(),'Use a fresh export filename')
    require(root not in output.parents,'Export outside the results tree')
    with R.parallel.lease(root/'.runner.lock'):
        results=[]
        for job in m['jobs']:
            value=verify_seal(read_gz(root/'jobs'/job['id']/'result.json.gz'))
            require(value['manifest_sha256']==m['sha256'] and not value['preflight'],'Invalid scientific checkpoint')
            results.append(value)
        analysis=summarize(root,m,results);require(analysis['complete'],'Scientific follow-up incomplete');ready(analysis['coverage'])
        with tempfile.TemporaryDirectory(prefix='coverage-export-') as tmp:
            stage=Path(tmp)/'tbs-content-coverage-results';stage.mkdir()
            for name in ('manifest.json','participants.json','analysis.json','status.json'):shutil.copy2(root/name,stage/name)
            shutil.copytree(root/'jobs',stage/'jobs',ignore=shutil.ignore_patterns('*.lock','*.tmp'));shutil.copytree(root/'preflight',stage/'preflight',ignore=shutil.ignore_patterns('*.lock','*.tmp'))
            shutil.copytree(m['runtime_root'],stage/'provenance/frozen_runtime',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            target=stage/'provenance'/Path(__file__).name;shutil.copy2(__file__,target)
            sums=''.join(sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in sorted(stage.rglob('*')) if p.is_file())
            (stage/'SHA256SUMS').write_text(sums)
            with tarfile.open(output,'w:gz') as tf:tf.add(stage,arcname=stage.name)
    Path(str(output)+'.sha256').write_text(sha(output)+'  '+output.name+'\n');return {'archive':str(output),'sha256':sha(output),'complete':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--source-study',type=Path);p.add_argument('--runtime-root',type=Path,default=Path(__file__).resolve().parents[1]/'frozen_runtime')
    p.add_argument('--binding',type=Path,default=Path(__file__).resolve().parents[1]/'deployment/tbs-content-coverage/runtime_binding.json')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--preflight',action='store_true');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-jobs',type=int);p.add_argument('--export',type=Path)
    args=p.parse_args();require(1<=args.workers<=min(64,os.cpu_count() or 1),'Invalid worker count')
    if args.source_study:prepare(args.output_dir,args.source_study,args.runtime_root,args.binding)
    require((args.output_dir/'manifest.json').exists(),'Prepare a new frozen run first with --source-study')
    if args.prepare_only:print('Prepared:',args.output_dir)
    elif args.export:print(json.dumps(export(args.output_dir,args.export),indent=2))
    else:
        result=execute(args.output_dir,args.workers,args.preflight,args.max_jobs)
        print(json.dumps({k:v for k,v in result.items() if k not in ('individual','groups','anchor_task_outcomes')},indent=2))
