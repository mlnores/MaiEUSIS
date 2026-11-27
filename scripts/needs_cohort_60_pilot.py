#!/usr/bin/env python3
"""Profile-prior and needs-focused pilot; isolated successor to the frozen original runner."""
import argparse
import copy
import gzip
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from collections import Counter,deque
from contextlib import ExitStack
from pathlib import Path
from statistics import mean,stdev

import pilot_parallel as parallel  # sets one numerical thread and offline mode before model imports
from socratic_prototype import pilot
from socratic_prototype.agents import Participant,VERSION as AGENT_VERSION
from socratic_prototype.assistance_response import VERSION as RESPONSE_VERSION
from socratic_prototype.simulation import Environment,select,uniform,VERSION as SIMULATION_VERSION
from socratic_prototype.records import require
from socratic_prototype.tasks import get_task
from socratic_prototype.study import validate_study
from socratic_prototype.content_probes import summarize as summarize_content_probes

VERSION='needs-cohort-common60-0.2'
TASKS=('MAB','TBS')
ARMS={'A':('A',None),'C':('C',None),'D':('D',None),'E':('E',None),'F':('F',None),
      'E_prior':('E','prior'),'F_prior':('F','prior'),'E_needs':('E','needs'),'F_needs':('F','needs')}
CONDITIONS=tuple(ARMS)
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
PROFILE_COUNTS={'MAB-specialised':20,'TBS-specialised':23,'Dual-regime':10,'Low-expression':7}
SPLIT_COUNTS={'development':16,'evaluation':44}
RESPONSE={'responsiveness':.6,'reactance':0,'distraction':0,'omission_probability':0}
CONTRASTS={c+'-A':{c:1,'A':-1} for c in CONDITIONS if c!='A'}
CONTRASTS.update({a+'-'+b:{a:1,b:-1} for a,b in [('E','C'),('F','D'),('E_prior','E'),('F_prior','F'),
    ('E_needs','E_prior'),('F_needs','F_prior'),('E_needs','C'),('F_needs','D'),('F_needs','E_needs')]})


def validate_config(value):
    value=copy.deepcopy(value)
    extra={k:value.pop(k) for k in ('profile_registry','support_processing','calibration_access')}
    require(extra['support_processing'] in {'content','reference'},'Unknown processing assumption')
    require(extra['calibration_access'] in {'shared','withheld'},'Unknown calibration access')
    config,study=pilot.validate_config(value)
    return {**config,**extra},study


def support_assignment(config,actor,arm):
    condition,mode=ARMS[arm]
    if mode is None:return None
    from socratic_prototype.adaptive_support import VERSION as SUPPORT_VERSION,configuration
    prior=config['profile_registry'][actor['id']]
    return configuration({'version':SUPPORT_VERSION,'mode':mode,'prior':prior,
        'processing':config['support_processing'],'withhold_calibration':config['calibration_access']=='withheld'})



def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity():return {p.name:sha(p) for p in (Path(__file__),Path(parallel.__file__))}


def sealed(data):return {**data,'sha256':pilot.fingerprint(data)}


def verify_seal(data):
    require(data['sha256']==pilot.fingerprint({k:v for k,v in data.items() if k!='sha256'}),'Checkpoint or manifest changed')
    return data


def write_gzip(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    raw=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    temporary.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0));temporary.replace(path)


def read_gzip(path):return json.loads(gzip.decompress(Path(path).read_bytes()))


def stream(config,actor,repeat,task,calibration=False):
    prefix=f'{config["seed"]}:rep:{repeat}:{actor["id"]}'
    return prefix+(':calibration:' if calibration else ':0:')+task


def baseline_rollout(actor,config,repeat,task,calibration=False):
    seed=stream(config,actor,repeat,task,calibration);env=Environment(task,config['study']['tasks'][task]['protocol'],seed)
    model=Participant(actor,task,'null');trials=[]
    for index in range(1,env.total+1):
        ev=env.evaluation('independent_audit',index);base,p,effect=model.distribution(ev,None)
        require(base==p,'Unassisted actor preferences changed')
        choice=select(p,uniform(seed,'choice',index))
        if uniform(seed,'omission',index)<effect['omission_probability']:choice='NO_RESPONSE'
        fb=env.outcome(ev,choice);model.observe(ev,fb)
        trials.append({'index':index,'choice':choice,'outcome':fb['outcome'],'assisted_probabilities':p})
    return {'environment_seed':seed,'trajectory_sha256':pilot.fingerprint([(t['index'],t['choice'],t['outcome']) for t in trials]),
            'distribution_sha256':pilot.fingerprint([t['assisted_probabilities'] for t in trials]),'metrics':env.metrics(),'trials':env.total,
            'omissions':sum(t['choice']=='NO_RESPONSE' for t in trials)}


def audit_baselines(actors,config):
    return [{'participant':a['id'],'repeat':r,'task':task,**baseline_rollout(a,config,r,task)}
            for a in actors for r in range(config['repeats']) for task in TASKS]


def validate_plan(config,actors,engineering=False):
    require(tuple(config['study']['tasks'])==TASKS,'Use MAB then TBS')
    require(tuple(config['study']['conditions'])==('A','C','D','E','F'),'Use the five native communication conditions')
    require(config['response_parameters']==RESPONSE,'This pilot fixes receptiveness at 0.6 with zero extra interference')
    require(not config.get('max_trials') and config['mechanisms']==['current'],'Capped protocols and retired mechanisms cannot enter this pilot')
    for task in TASKS:
        require(config['study']['tasks'][task]['calibration_tasks']==list(TASKS),'Both tasks share the same two-task calibration context')
        require(config['study']['tasks'][task]['protocol']==('short' if engineering else 'full'),'Wrong full/engineering protocol')
    blocks=get_task('TBS').PROTOCOLS[config['study']['tasks']['TBS']['protocol']]//8
    require(config['primary_outcomes']=={'MAB':{'metric':'score','divisor':1},'TBS':{'metric':'targets_attained','divisor':blocks}},'Keep primary task metrics in their own units')
    require(all(a.get('provenance',{}).get('parameter_role')=='full_data_reconstruction' for a in actors),'Use frozen full-data reconstruction actors, not training-only fits')
    if engineering:
        require(config['cohort_split']=='engineering' and config['repeats']==1 and len(actors)==1 and actors[0]['provenance']['split']=='development','Engineering smoke uses one development actor only')
    else:
        require(len(actors)==60 and config['expected_participants']==60 and config['cohort_split']=='all' and config['repeats']==6,'Use common 60 actors and six repetitions')
        require(dict(Counter(a['original_profile'] for a in actors))==PROFILE_COUNTS and
                dict(Counter(a['provenance']['split'] for a in actors))==SPLIT_COUNTS,'Profile or held-out split changed')
        require(all(sum(a['original_profile']==g and a['provenance']['split']=='development' for a in actors)==4 for g in PROFILES),'Development membership changed')


def load_plan(config_path,engineering=False):
    config_path=Path(config_path).resolve();config=pilot.read(config_path)
    actor_path=(config_path.parent/config['participants_file']).resolve();all_actors=pilot.read(actor_path)
    from socratic_prototype.research_cohort import select as select_cohort
    all_actors=select_cohort(all_actors,'common60')
    if isinstance(config['profile_registry'],str):
        registry=pilot.read((config_path.parent/config['profile_registry']).resolve())
        config['profile_registry']={r['id']:{'profile':r['original_profile'],
            'scores':{t:r['core_profile_scores'][t+'_CoreProfile_Z'] for t in TASKS},
            'source':'Historical cohort classification and continuous core scores; descriptive prior, not independent validation.',
            'status':'supplied-baseline'} for r in registry['people']}
    if engineering:
        actor=next(a for a in all_actors if a['provenance']['split']=='development')
        config.update(id=config['id']+'-engineering',expected_participants=1,cohort_split='engineering',repeats=1,
                      source_ids=[actor['provenance']['source_id']],expected_profiles={actor['original_profile']:1})
        for task in TASKS:config['study']['tasks'][task]['protocol']='short'
        config['primary_outcomes']['TBS']['divisor']=3
    config,study=validate_config(config);actors=pilot.select_actors(config,all_actors)
    return config,study,actors,actor_path


def prepare(root,config_path=None,engineering=None,verify_controls=False):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);path=root/'manifest.json'
    if not path.exists():
        require(config_path is not None,'A new pilot requires --config')
        require(not any(p.name!='.runner.lock' for p in root.iterdir()),'Use an empty output directory')
        config,study,actors,actor_path=load_plan(config_path,bool(engineering))
        validate_plan(config,actors,bool(engineering));runtime=pilot.implementation()
        policy=pilot.read(Path(pilot.__file__).parent/'policy.json');require(policy['version']=='policy-0.8','Freeze the underlying policy-0.8')
        audit=audit_baselines(actors,config);pilot.write(root/'baseline_audit.json',audit);pilot.write(root/'participants.json',actors)
        m={'version':VERSION,'created_at_utc':parallel.timestamp(),'engineering':bool(engineering),'configuration':config,'study':study,
           'actors_sha256':pilot.fingerprint(actors),'source_export':{'path':str(actor_path),'sha256':sha(actor_path)},
           'implementation':runtime,'coordinator':identity(),'policy':policy,'baseline_audit_sha256':sha(root/'baseline_audit.json'),
           'planned_jobs':len(actors)*config['repeats'],'primary_scope':'all-descriptive','main_receptiveness':.6,
           'arms':ARMS,'cohort_exclusions':['E002','E003'],'content_probe_protocol':'matched-state-content-0.1','assumptions':[
              'E002 and E003 excluded in both tasks; original labels/scores retained. Matched-state content probes run on unassisted A prefixes.',
              'Nine arms: native A/C/D/E/F, profile-prior E/F, and needs-focused E/F. Six matched repetitions.',
              'Original full-data actors remain unchanged. Baseline MAB diagnostics are a separate experiment.',
              'Only an explicit attributed baseline profile label and two continuous scores enter refined arms; fitted actor parameters and hidden states never enter the assistant.',
              'Profiles were constructed from historical cohort data. All splits are descriptive internal cohorts, not an untouched validation sample.',
              'A prior has at most eight equivalent observations; full calibration dominates it and online unaided choices reduce it further.',
              'Content-focused Socratic processing is a declared sensitivity assumption, not estimated human responsiveness. A reference-processing config is provided.',
              'Direct recommendation content retains the same option/criterion; wording alone cannot affect a direct actor under this response model.',
              'Content contrasts include any resulting scheduling differences; they are not frequency-matched content effects.',
              'Zero extra reactance/distraction/omission; interference means a negative paired realised outcome, not measured burden.',
              'Common keyed random streams exclude arm labels; all sessions reset actor history. Frozen calibration is shared or explicitly withheld by assignment.',
              'Complete session checkpoints, independent A replay and source-bound export; engineering work cannot count as scientific completion.']}

        pilot.write(path,sealed(m))
    m=verify_seal(pilot.read(path));require(m['version']==VERSION and m['coordinator']==identity(),'Coordinator changed; retain frozen source')
    require(m['implementation']==pilot.implementation(),'Runtime/dependencies changed; use the recorded environment')
    if engineering is not None:require(m['engineering']==bool(engineering),'Cannot reclassify an engineering run')
    actors=pilot.read(root/'participants.json');require(pilot.fingerprint(actors)==m['actors_sha256'],'Frozen actors changed')
    if config_path is not None:
        supplied,study,selected,actor_path=load_plan(config_path,m['engineering'])
        require(supplied==m['configuration'] and selected==actors and sha(actor_path)==m['source_export']['sha256'],'Supplied configuration/actors changed; use a new output directory')
    validate_plan(m['configuration'],actors,m['engineering']);require(sha(root/'baseline_audit.json')==m['baseline_audit_sha256'],'Baseline audit changed')
    audit=pilot.read(root/'baseline_audit.json')
    if verify_controls:require(audit==audit_baselines(actors,m['configuration']),'Independent baseline replay differs')
    return m,actors,audit


def calibrations_public(body):
    sid=body['id'];inputs=[]
    def normalise(value):
        if isinstance(value,dict):return {k:normalise(v) for k,v in value.items()}
        if isinstance(value,list):return [normalise(v) for v in value]
        if isinstance(value,str) and value.startswith(sid+'_trial_'):return int(value[len(sid+'_trial_'):])
        return value
    for record in body['events']:
        if record['input']['kind'] in {'evaluation','feedback'}:inputs.append(normalise(record['input']))
    return {'session_id':sid,'task':body['task'],'profile':normalise(body['profile']),'inputs':inputs,
            'inputs_sha256':pilot.fingerprint(inputs),'profile_sha256':pilot.fingerprint(normalise(body['profile'])),
            'event_digest':pilot.fingerprint(body['events'])}


def verify_run(run,actor,config,repeat,calibration=False):
    task=run['task'];protocol=config['study']['tasks'][task]['protocol'];seed=stream(config,actor,repeat,task,calibration)
    env=Environment(task,protocol,seed);model=Participant(actor,task,'null' if calibration else 'responsive')
    require(run['completed'] and len(run['trials'])==env.total and run['environment_seed']==seed,'Incomplete or unmatched session')
    for i,t in enumerate(run['trials'],1):
        require(t['index']==i,'Reordered trials');ev=env.evaluation(run['session_id'],i)
        base,p,effect=model.distribution(ev,t['intervention'])
        require(base==t['baseline_probabilities'] and p==t['assisted_probabilities'] and effect==t['effect'],'Numerical actor replay differs')
        choice=select(p,uniform(seed,'choice',i))
        if uniform(seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
        fb=env.outcome(ev,choice);model.observe(ev,fb)
        require(choice==t['choice'] and fb['outcome']==t['outcome'] and env.evaluator_state()==t['evaluator_state'],'Keyed choice/outcome/state replay differs')
    require(env.done and env.metrics()==run['metrics'],'Completed session metrics differ')
    if calibration or run['condition']=='A':require(all(t['intervention'] is None and t['baseline_probabilities']==t['assisted_probabilities'] and not t['effect']['applied'] for t in run['trials']),'Unassisted control changed')
    return len(run['trials'])


def run_session(store,actor,config,study,repeat,task,condition,calibration_ids=None):
    from socratic_prototype.store import digest
    calibration=calibration_ids is None;phase='calibration' if calibration else 'assisted';seed=stream(config,actor,repeat,task,calibration)
    arm=condition;condition=ARMS[arm][0]
    assignment=None if calibration else support_assignment(config,actor,arm)
    kwargs={'synthetic_profile':{'name':actor['id'],'version':SIMULATION_VERSION,'description':'Frozen-cohort synthetic unassisted calibration.','notice':'Actor truth is evaluator-only.'}} if calibration else {
            'synthetic_run':{'version':SIMULATION_VERSION,'agent_version':AGENT_VERSION,'response_version':RESPONSE_VERSION}}
    data={'participant_id':actor['id'],'task':task,'condition':condition,'phase':phase,'protocol':config['study']['tasks'][task]['protocol'],
          'preference':'standard','seed':hashlib.sha256(seed.encode()).hexdigest()}
    if not calibration:data['calibration_ids']=calibration_ids
    s=store.create(data,study=study,support_configuration=assignment,**kwargs);env=Environment(task,data['protocol'],seed);model=Participant(actor,task,'null' if calibration else 'responsive');trials=[];content_probes=[]
    observer=get_task(task).participant_observer(s['calibration_sources'][task]['profile']) if not calibration and arm=='A' else None
    for index in range(1,s['total_trials']+1):
        ev=env.evaluation(s['id'],index);record=store.event(s['id'],ev);d=record['snapshot']['decision'];active=d['action']!='silence'
        store.event(s['id'],{'kind':'delivery','decision_id':d['id'],'index':index,'delivered':active,'generation_latency_ms':0,
                            'reading_exposure_ms':7000 if active else 0,'early_attempts':0})
        base,p,effect=model.distribution(ev,d['intervention'] if active else None)
        if observer is not None:
            from socratic_prototype.content_probes import probe
            content_probes.extend(probe(s,ev,record['snapshot'],observer,model.history,config['profile_registry'][actor['id']],base,effect['omission_probability'],env))
        choice=select(p,uniform(seed,'choice',index))
        if uniform(seed,'omission',index)<effect['omission_probability']:choice='NO_RESPONSE'
        fb=env.outcome(ev,choice);store.event(s['id'],fb);model.observe(ev,fb)
        if observer is not None:observer.observe(ev,fb,True)
        trials.append({'index':index,'baseline_probabilities':base,'assisted_probabilities':p,'effect':effect,'choice':choice,'outcome':fb['outcome'],
                       'intervention':d['intervention'],'evaluator_state':env.evaluator_state(),'decision_id':d['id']})
    body=store.finish(s['id'],{'completed':True});require(env.done,'Full protocol did not finish')
    return body,{'participant':actor['id'],'repeat':repeat,'task':task,'condition':arm,'support_configuration':assignment,'session_id':s['id'],'completed':True,
                 'environment_seed':seed,'metrics':env.metrics(),'trials':trials,'content_probes':content_probes}


def compact_public(body):
    return {'session_id':body['id'],'configuration_digest':body['configuration_digest'],'policy':body['policy'],
            'calibration_sources':{k:{x:v[x] for x in ('session_id','digest')} for k,v in body['calibration_sources'].items()},
            'support_configuration':body.get('support_configuration'),'decisions':[{'evaluation':r['input'],'decision':r['snapshot']['decision'],'delivery_context':r['snapshot']['delivery_context'],
                          'record_validation':r['snapshot']['validation'],'shacl':r['snapshot']['shacl']} for r in body['events'] if r['input']['kind']=='evaluation'],
            'deliveries':[r['input'] for r in body['events'] if r['input']['kind']=='delivery']}


def summary(run,actor):
    task=run['task'];trials=run['trials'];metrics=run['metrics'];primary=metrics['score'] if task=='MAB' else metrics['targets_attained']
    require(primary==int(primary),'Primary totals must be integers')
    return {'participant':actor['id'],'profile':actor['original_profile'],'split':actor['provenance']['split'],'repeat':run['repeat'],
            'task':task,'condition':run['condition'],'trials':len(trials),'primary_total':int(primary),'score':metrics['score'],
            'targets_attained':metrics.get('targets_attained'),'blocks_completed':len(metrics.get('blocks',[])),
            'content_probe_summary':summarize_content_probes(run['content_probes']),
            'focus_counts':dict(Counter(t['intervention']['needs_support']['focus'] for t in trials if t['intervention'] and (t['intervention'].get('needs_support') or {}).get('focus'))),
            'interventions':sum(t['intervention'] is not None for t in trials),'omissions':sum(t['choice']=='NO_RESPONSE' for t in trials),
            'trajectory_sha256':pilot.fingerprint([(t['index'],t['choice'],t['outcome']) for t in trials]),
            'distribution_sha256':pilot.fingerprint([t['assisted_probabilities'] for t in trials])}


def validate_public(record,m):
    public=record['public'];run=record['run'];decisions=public['decisions'];acks=public['deliveries']
    require(public['policy']==m['policy'] and len(decisions)==len(acks)==len(run['trials']),'Policy or compact decision count differs')
    require(public['support_configuration']==run['support_configuration'],'Support assignment differs')
    env=Environment(run['task'],m['configuration']['study']['tasks'][run['task']]['protocol'],run['environment_seed'])
    for i,(p,ack,t) in enumerate(zip(decisions,acks,run['trials']),1):
        require(p['evaluation']==env.evaluation(run['session_id'],i),'Displayed task state differs from evaluator')
        env.outcome(p['evaluation'],t['choice'])
        d=p['decision'];active=d['action']!='silence'
        require(d['condition']==ARMS[run['condition']][0],'Wrong native communication condition')
        require(p['evaluation']['index']==t['index']==ack['index']==i and ack['decision_id']==d['id']==t['decision_id'] and
                ack['delivered']==active and d['intervention']==t['intervention'],'Public/evaluator delivery differs')
        require(p['record_validation']['conforms'] and p['shacl']['conforms'] is True,'Missing native record/SHACL validation')
        if active:
            c=next(c for c in d['candidates'] if c['id']==d['selected_candidate'])
            require(c['timing']['eligible'] and c['timing']['extra']==d['proactive_extra'] and d['argument_ids']==c['supporting_arguments'],'Selected proof or timing differs')
        else:require(not d['proactive_extra'],'Silent decision consumed an extra allowance')
    require(public['calibration_sources'].keys()==set(TASKS),'Missing common calibration context')


def check_record(path,m,case,actor):
    record=verify_seal(read_gzip(path));require(record['manifest_sha256']==m['sha256'] and record['case']==case,'Checkpoint belongs to another work package')
    calibration=record['kind']=='calibration';run=record['run']
    verify_run(run,actor,m['configuration'],case['repeat'],calibration)
    require(run['support_configuration']==(None if calibration else support_assignment(m['configuration'],actor,run['condition'])),'Checkpoint support differs from frozen assignment')
    if calibration:
        public=record['public'];require(public['inputs_sha256']==pilot.fingerprint(public['inputs']) and public['profile_sha256']==pilot.fingerprint(public['profile']),'Calibration digest differs')
        for kind in ('evaluation','feedback'):
            events=[v for v in public['inputs'] if v['kind']==kind];require([v['index'] for v in events]==list(range(1,len(run['trials'])+1)),'Calibration inputs incomplete')
        evaluations=[v for v in public['inputs'] if v['kind']=='evaluation'];feedbacks=[v for v in public['inputs'] if v['kind']=='feedback']
        require(len(public['inputs'])==2*len(run['trials']),'Unexpected calibration input kinds')
        env=Environment(run['task'],m['configuration']['study']['tasks'][run['task']]['protocol'],run['environment_seed']);history=[]
        for i,(ev,fb,t) in enumerate(zip(evaluations,feedbacks,run['trials']),1):
            expected=env.evaluation(run['session_id'],i);expected['trial_id']=i
            require(ev==expected,'Displayed calibration state differs')
            expected_fb=env.outcome(ev,t['choice']);expected_fb['trial_id']=i
            require(fb==expected_fb,'Calibration feedback differs from keyed execution')
            history.append({**fb,**get_task(run['task']).history_context(ev)})
        require(public['profile']==get_task(run['task']).calibrate(history),'Calibration posterior differs from public observations')

    else:
        require(record['summary']==summary(run,actor),'Session summary differs');validate_public(record,m)
        if run['condition']=='A':
            from socratic_prototype.content_probes import verify
            profile=read_gzip(Path(path).parent/('calibration-'+run['task']+'.native.json.gz'))['profile']
            verify(run['content_probes'],{**run,'_policy':m['policy']},actor,profile,m['configuration']['profile_registry'][actor['id']],Environment)
        else:require(not run['content_probes'],'Content probes require an unaided anchor')
    return record


def actor_spec(actor):
    actor=copy.deepcopy(actor);actor['response_parameters']={task:{style:dict(RESPONSE) for style in ('direct','socratic')} for task in TASKS};return actor


def checkpoint_paths(job):
    return [('calibration',task,'A',job/'checkpoints'/f'calibration-{task}.json.gz') for task in TASKS]+[
            ('comparison',task,c,job/'checkpoints'/f'{task}-{c}.json.gz') for task in TASKS for c in CONDITIONS]


def worker(root,job_id,attempt,lease_fd,session_limit=None):
    from socratic_prototype.store import Store,digest,configuration_fields
    root=Path(root).resolve();require(os.fstat(lease_fd).st_ino==(root/'.runner.lock').stat().st_ino,'Worker needs an inherited runner lease')
    m,actors,baseline=prepare(root);case,actor=next(x for x in pilot.jobs(m,actors) if x[0]['id']==job_id);actor=actor_spec(actor)
    require(session_limit is None or m['engineering'],'Session limits are engineering-only')
    job=root/'jobs'/job_id;require(attempt.parent==job/'attempts' and attempt.is_dir(),'Invalid attempt directory')
    store=Store(attempt/'transient.sqlite3');cal_ids={};cal_records={};records=[];started=time.monotonic();reused=0
    progress={'status':'running','pid':os.getpid(),'case':case,'started_at_utc':parallel.timestamp()}
    def publish(state,**extra):pilot.write(attempt/'progress.json',{**progress,'status':state,'sessions_completed':len(records),'sessions_reused':reused,'elapsed_seconds':time.monotonic()-started,**extra})
    publish('running')
    try:
        for kind,task,c,path in checkpoint_paths(job):
            if (root/'stop-after-session.json').exists() or (session_limit is not None and len(records)>=session_limit):
                publish('paused');(attempt/'transient.sqlite3').unlink(missing_ok=True);return False
            publish('running',current_session={'kind':kind,'task':task,'condition':c})
            if path.exists():
                record=check_record(path,m,case,actor);reused+=1
                if kind=='calibration':
                    native=job/'checkpoints'/record['native_file'];require(sha(native)==record['native_sha256'],'Native calibration cache changed')
                    body=read_gzip(native);require(body['configuration_digest']==digest({k:body[k] for k in configuration_fields(body)}) and body['completed'],'Native calibration configuration differs')
                    require(calibrations_public(body)==record['public'],'Native/public calibration differs');store.save(body)
            else:
                body,run=run_session(store,actor,m['configuration'],m['study'],case['repeat'],task,c,None if kind=='calibration' else cal_ids)
                replay=verify_run(run,actor,m['configuration'],case['repeat'],kind=='calibration')
                value={'kind':kind,'manifest_sha256':m['sha256'],'case':case,'run':run,'numerical_trials_verified':replay}
                if kind=='calibration':
                    native=path.parent/f'calibration-{task}.native.json.gz';write_gzip(native,body)
                    value.update(public=calibrations_public(body),native_file=native.name,native_sha256=sha(native))
                else:
                    value.update(public=compact_public(body),summary=summary(run,actor),calibration_checkpoint_digests={k:v['sha256'] for k,v in cal_records.items()})
                    validate_public(value,m)
                record=sealed(value);write_gzip(path,record)
            records.append({'file':str(path.relative_to(job)),'sha256':record['sha256'],'file_sha256':sha(path)})
            if kind=='calibration':cal_ids[task]=record['run']['session_id'];cal_records[task]=record
            else:
                require(record['calibration_checkpoint_digests']=={k:v['sha256'] for k,v in cal_records.items()},'Comparison inherited a different calibration')
                for k in TASKS:require(record['public']['calibration_sources'][k]=={'session_id':cal_ids[k],'digest':cal_records[k]['public']['event_digest']},'Comparison calibration source differs')
                if c=='A':
                    expected=next(x for x in baseline if (x['participant'],x['repeat'],x['task'])==(case['participant'],case['repeat'],task))
                    row=record['summary'];require(row['trajectory_sha256']==expected['trajectory_sha256'] and row['distribution_sha256']==expected['distribution_sha256'] and
                        record['run']['metrics']==expected['metrics'],'Fresh A differs from independent baseline')
                with store.connect() as connection:connection.execute('DELETE FROM sessions WHERE id=?',(record['run']['session_id'],))
            publish('running')
        rows=[check_record(job/x['file'],m,case,actor)['summary'] for x in records if not Path(x['file']).name.startswith('calibration-')]
        require(m['implementation']==pilot.implementation() and m['coordinator']==identity(),'Frozen source changed during work package')
        result=sealed({'manifest_sha256':m['sha256'],'case':case,'job_id':job_id,'checkpoints':records,'rows':rows,
                       'sessions_completed':len(records),'sessions_reused':reused,'elapsed_seconds':time.monotonic()-started,
                       'max_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)})
        pilot.write(job/'result.json',result);(attempt/'transient.sqlite3').unlink(missing_ok=True);publish('complete');return True
    except BaseException as error:
        publish('interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise


def results(root,m,actors,deep=False):
    expected={case['id']:(case,actor_spec(actor)) for case,actor in pilot.jobs(m,actors)};found=[]
    for path in sorted((root/'jobs').glob('*/result.json')):
        result=verify_seal(pilot.read(path));case,actor=expected[result['job_id']]
        require(result['manifest_sha256']==m['sha256'] and result['case']==case and result['sessions_completed']==2+2*len(CONDITIONS) and len(result['rows'])==2*len(CONDITIONS),'Incomplete or mismatched work package')
        paths=checkpoint_paths(path.parent);require([x['file'] for x in result['checkpoints']]==[str(p.relative_to(path.parent)) for _,_,_,p in paths],'Wrong checkpoint grid')
        require({(r['task'],r['condition']) for r in result['rows']}=={(t,c) for t in TASKS for c in CONDITIONS},'Missing task/condition')
        cal_records={}
        for row in result['rows']:
            require(row['participant']==case['participant'] and row['repeat']==case['repeat'] and row['profile']==actor['original_profile'] and row['split']==actor['provenance']['split'],'Row actor/profile/split differs')
            require(row['trials']==get_task(row['task']).PROTOCOLS[m['configuration']['study']['tasks'][row['task']]['protocol']],'Session row is capped')
        for item in result['checkpoints']:
            record_path=path.parent/item['file'];require(sha(record_path)==item['file_sha256'],'Committed checkpoint changed')
            if deep:
                record=check_record(record_path,m,case,actor);require(record['sha256']==item['sha256'],'Record digest differs')
                if record['kind']=='calibration':
                    require(sha(record_path.parent/record['native_file'])==record['native_sha256'],'Calibration cache changed')
                    require(calibrations_public(read_gzip(record_path.parent/record['native_file']))==record['public'],'Native/public calibration cache differs')
                    cal_records[record['run']['task']]=record
                else:
                    require(record['summary'] in result['rows'],'Committed rows differ from checkpoint')
                    require(record['calibration_checkpoint_digests']=={k:v['sha256'] for k,v in cal_records.items()},'Checkpoint uses different calibrations')
                    for k in TASKS:require(record['public']['calibration_sources'][k]=={'session_id':cal_records[k]['run']['session_id'],'digest':cal_records[k]['public']['event_digest']},'Checkpoint calibration source differs')
        found.append(result)
    return found


def probe_analysis(completed,actors,repeats):
    from socratic_prototype.content_probes import VARIANTS,PROCESSING
    individual=[];group=[]
    complete_jobs=Counter(r['case']['participant'] for r in completed)
    for actor in actors:
        if complete_jobs[actor['id']]!=repeats:continue
        available=[(row['task'],p) for result in completed if result['case']['participant']==actor['id'] for row in result['rows'] for p in row['content_probe_summary']]
        keys=sorted({(task,p['style'],p['processing'],p['contrast'],p['metric']) for task,p in available})
        for task,style,processing,contrast,metric in keys:
            selected=[p for t,p in available if (t,p['style'],p['processing'],p['contrast'],p['metric'])==(task,style,processing,contrast,metric)]
            count=sum(p['evaluated_states'] for p in selected)
            individual.append({'participant':actor['id'],'profile':actor['original_profile'],'split':actor['provenance']['split'],
                'task':task,'style':style,'processing':processing,'contrast':contrast,'metric':metric,
                'opportunities':sum(p['opportunities'] for p in selected),'matched_deliveries':sum(p['matched_deliveries'] for p in selected),
                'matched_prompt_count_difference':0,'evaluated_states':count,'mean_effect':sum(p['sum_effect'] for p in selected)/count})
    for scope in ('all','development','evaluation'):
        for profile in (*PROFILES,'all'):
            for task in TASKS:
                for style in ('direct','socratic'):
                    for processing in PROCESSING:
                        for baseline in ('task_aware','untargeted_focus'):
                            for metric in ('expected_immediate_gain','realized_gain','final_target_probability'):
                                rows=[r for r in individual if (scope=='all' or r['split']==scope) and (profile=='all' or r['profile']==profile) and
                                    r['task']==task and r['style']==style and r['processing']==processing and r['contrast']=='needs_focused-'+baseline and r['metric']==metric]
                                if rows:group.append({'scope':scope,'profile':profile,'task':task,'style':style,'processing':processing,
                                    'contrast':'needs_focused-'+baseline,'metric':metric,'actors':len(rows),'mean_effect':mean(r['mean_effect'] for r in rows),
                                    'better':sum(r['mean_effect']>0 for r in rows),'same':sum(r['mean_effect']==0 for r in rows),'worse':sum(r['mean_effect']<0 for r in rows),
                                    'matched_prompt_count_difference':0})
    return {'protocol':'matched-state-content-0.1','individual':individual,'groups':group,
        'limits':'One-step effects on identical unassisted states, not full-session score effects. Same opportunities, graph gate, delivered count, rho and processing map. Reference processing and direct advice have structurally zero content-only effects. Repetitions/states are not extra participants.'}


def analyse(root,m,actors,completed):
    index={(row['participant'],row['repeat'],row['task'],row['condition']):row for result in completed for row in result['rows']}
    require(len(index)==2*len(CONDITIONS)*len(completed),'Duplicate or missing session rows')
    repeats=m['configuration']['repeats'];individual=[];groups=[];macro=[]
    complete_people=[a for a in actors if all((a['id'],r,t,c) in index for r in range(repeats) for t in TASKS for c in CONDITIONS)]
    for actor in complete_people:
        for task in TASKS:
            scale=1 if task=='MAB' else 100/(get_task(task).PROTOCOLS[m['configuration']['study']['tasks'][task]['protocol']]//8)
            for contrast,weights in CONTRASTS.items():
                diffs=[sum(w*index[actor['id'],r,task,c]['primary_total'] for c,w in weights.items()) for r in range(repeats)]
                score=[sum(w*index[actor['id'],r,task,c]['score'] for c,w in weights.items()) for r in range(repeats)]
                prompts=[sum(w*index[actor['id'],r,task,c]['interventions'] for c,w in weights.items()) for r in range(repeats)]
                individual.append({'participant':actor['id'],'profile':actor['original_profile'],'split':actor['provenance']['split'],'task':task,'contrast':contrast,
                    'unit':'reward-points' if task=='MAB' else 'target-attainment-percentage-points','net_primary_total':sum(diffs),'repetitions':repeats,
                    'mean_effect':scale*sum(diffs)/repeats,'repetition_primary_differences':diffs,'mean_score_difference':mean(score),'mean_prompt_difference':mean(prompts),
                    'monte_carlo_se':stdev([scale*v for v in diffs])/repeats**.5 if repeats>1 else None})
    preservation=[]
    for actor in complete_people:
        scores=m['configuration']['profile_registry'][actor['id']]['scores']
        weaker='MAB' if scores['MAB']<scores['TBS'] else 'TBS' if scores['TBS']<scores['MAB'] else None
        for row in individual:
            if row['participant']==actor['id']:
                row['baseline_core_score']=scores[row['task']]
                row['relative_task_strength']='equal' if weaker is None else 'weaker' if row['task']==weaker else 'stronger'
        for contrast in CONTRASTS:
            pair={r['task']:r for r in individual if r['participant']==actor['id'] and r['contrast']==contrast}
            preservation.append({'participant':actor['id'],'profile':actor['original_profile'],'contrast':contrast,'weaker_task':weaker,
                'MAB_effect_points':pair['MAB']['mean_effect'],'TBS_effect_percentage_points':pair['TBS']['mean_effect'],
                'weaker_improved_stronger_preserved':weaker is not None and pair[weaker]['net_primary_total']>0 and pair['TBS' if weaker=='MAB' else 'MAB']['net_primary_total']>=0,
                'MAB_sign':(pair['MAB']['net_primary_total']>0)-(pair['MAB']['net_primary_total']<0),
                'TBS_sign':(pair['TBS']['net_primary_total']>0)-(pair['TBS']['net_primary_total']<0)})
    for scope in ('evaluation','development','all'):
        for profile in (*PROFILES,'all'):
            for task in TASKS:
                for contrast in CONTRASTS:
                    selected=[r for r in individual if (scope=='all' or r['split']==scope) and (profile=='all' or r['profile']==profile) and r['task']==task and r['contrast']==contrast]
                    if not selected:continue
                    groups.append({'scope':scope,'profile':profile,'task':task,'contrast':contrast,'participants':len(selected),'repetitions':repeats,'unit':selected[0]['unit'],
                        'mean_effect':mean(r['mean_effect'] for r in selected),'better':sum(r['net_primary_total']>0 for r in selected),'same':sum(r['net_primary_total']==0 for r in selected),
                        'worse':sum(r['net_primary_total']<0 for r in selected),'mean_score_difference':mean(r['mean_score_difference'] for r in selected),
                        'mean_prompt_difference':mean(r['mean_prompt_difference'] for r in selected)})
        for task in TASKS:
            for contrast in CONTRASTS:
                selected=[g for g in groups if g['scope']==scope and g['task']==task and g['contrast']==contrast and g['profile'] in PROFILES]
                if len(selected)==4:macro.append({'scope':scope,'task':task,'contrast':contrast,'weighting':'equal weight per original profile (1/4)',
                    'mean_effect':mean(g['mean_effect'] for g in selected),'unit':selected[0]['unit'],'profiles':4,'participants':sum(g['participants'] for g in selected)})
    all_done=len(completed)==m['planned_jobs'] and len(complete_people)==len(actors)
    report={'version':VERSION,'manifest_sha256':m['sha256'],'engineering':m['engineering'],'complete':all_done and not m['engineering'],'execution_complete':all_done,
        'updated_at_utc':parallel.timestamp(),'receptiveness':.6,'completed_jobs':len(completed),'total_jobs':m['planned_jobs'],
        'comparison_sessions':len(index),'calibration_sessions':2*len(completed),'independent_baseline_trajectories':2*m['planned_jobs'],
        'baseline_checks_passed':2*len(completed),'control_checks_passed':True,'content_probe_analysis':probe_analysis(completed,actors,repeats),'primary_scope':'all-descriptive',
        'preservation_results':preservation,'complete_participants':[a['id'] for a in complete_people],'individual_results':individual,'groups':groups,'profile_macro_averages':macro,
        'notice':'Exploratory conditional simulation using supplied historical profiles and fixed original actors. Common 60, development 16 and previously examined evaluation 44 are separate descriptive scopes. Six repetitions are averaged within actors. Benefits and interference remain task-specific. Content contrasts are not dose-matched. Processing and receptiveness are assumptions, not fitted human effects. Engineering data are excluded.'}
    pilot.write(root/'analysis.json',report)
    lines=['# Full-cohort MAB/TBS pilot at rho=0.6','',report['notice'],'',f'Work packages: {len(completed)}/{m["planned_jobs"]}; comparisons: {len(index)}; full matched actors: {len(complete_people)}.','',
           '| Scope | Profile | Task | Contrast | Actors | Effect (task-native units) | Better / same / worse |','| --- | --- | --- | --- | ---: | ---: | --- |']
    for r in groups:lines.append(f"| {r['scope']} | {r['profile']} | {r['task']} | {r['contrast']} | {r['participants']} | {r['mean_effect']:+.3f} {r['unit']} | {r['better']} / {r['same']} / {r['worse']} |")
    (root/'analysis.md').write_text('\n'.join(lines)+'\n');return report


def execute(root,config=None,workers=64,engineering=None,prepare_only=False,max_jobs=None,session_limit=None,poll=2):
    require(type(workers) is int and 1<=workers<=min(64,os.cpu_count() or 1),'Use 1 to 64 workers, no more than detected CPUs')
    require(max_jobs is None or type(max_jobs) is int and max_jobs>0,'Invalid job limit')
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    with parallel.lease(root/'.runner.lock') as fd:
        m,actors,baseline=prepare(root,config,engineering,verify_controls=True)
        require(session_limit is None or (m['engineering'] and type(session_limit) is int and session_limit>0),'Session caps are engineering-only')
        finished=results(root,m,actors);analysis=analyse(root,m,actors,finished)
        if prepare_only:return analysis
        complete={r['job_id'] for r in finished};pending=deque((case,actor) for case,actor in parallel.ordered_jobs(m,actors) if case['id'] not in complete)
        if max_jobs:pending=deque(list(pending)[:max_jobs])
        active={};failures=[];stopping=False;error=None;started=time.monotonic();launch={'pid':os.getpid(),'workers':workers,'started_at_utc':parallel.timestamp(),'manifest_sha256':m['sha256']}
        pilot.write(root/f'launch_{os.getpid()}.json',launch)
        def publish(state):
            entries=[]
            for job,info in active.items():
                path=info['attempt']/'progress.json';entries.append(pilot.read(path) if path.exists() else {'status':'starting','job_id':job})
            pilot.write(root/'status.json',{'status':state,'engineering':m['engineering'],'workers':workers,'active_jobs':entries,'completed_jobs':len(complete),'total_jobs':m['planned_jobs'],
                'comparison_sessions':analysis['comparison_sessions'],'calibration_sessions':analysis['calibration_sessions'],'control_checks_passed':not failures and error is None,
                'updated_at_utc':parallel.timestamp(),'elapsed_seconds':time.monotonic()-started,'failures':failures,'error':error})
        try:
            while pending or active:
                stopping=stopping or (root/'stop-after-jobs.json').exists() or (root/'stop-after-session.json').exists()
                while pending and len(active)<workers and not stopping:
                    require(identity()==m['coordinator'],'Coordinator changed')
                    case,_=pending.popleft();attempt=parallel.next_attempt(root,case)
                    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--output-dir',str(root),'--worker-job',case['id'],'--worker-attempt',str(attempt),'--lease-fd',str(fd)]
                    if session_limit is not None:command+=['--max-sessions-per-job',str(session_limit)]
                    with (attempt/'worker.log').open('ab',buffering=0) as log:process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
                    active[case['id']]={'process':process,'attempt':attempt};print(f'Start {case["participant"]} repeat={case["repeat"]} pid={process.pid}',flush=True)
                dirty=False
                for job,info in list(active.items()):
                    code=info['process'].poll()
                    if code is None:continue
                    del active[job]
                    if code==0 and (root/'jobs'/job/'result.json').exists():complete.add(job);dirty=True;print(f'Complete {len(complete)}/{m["planned_jobs"]}: {job}',flush=True)
                    elif code==0 and (info['attempt']/'progress.json').exists() and pilot.read(info['attempt']/'progress.json')['status']=='paused':stopping=True
                    else:failures.append({'job_id':job,'returncode':code,'attempt':str(info['attempt'].relative_to(root))});stopping=True
                if dirty:finished=results(root,m,actors);analysis=analyse(root,m,actors,finished)
                publish('stopping' if stopping else 'running')
                if stopping and not active:break
                if active:time.sleep(poll)
            require(not failures,'Worker failed; inspect worker.log before resuming')
            finished=results(root,m,actors);analysis=analyse(root,m,actors,finished);publish('complete' if analysis['complete'] else 'engineering-complete' if analysis['execution_complete'] else 'incomplete')
        except BaseException as exc:
            error=str(exc) or type(exc).__name__
            for info in active.values():
                if info['process'].poll() is None:info['process'].send_signal(signal.SIGINT)
            for info in active.values():info['process'].wait()
            active.clear();publish('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed');raise
        pilot.write(root/f'launch_{os.getpid()}.json',{**launch,'finished_at_utc':parallel.timestamp(),'elapsed_seconds':time.monotonic()-started})
        return analysis


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=min(64,os.cpu_count() or 1));p.add_argument('--prepare-only',action='store_true');p.add_argument('--engineering',action='store_true',default=None)
    p.add_argument('--max-jobs',type=int);p.add_argument('--max-sessions-per-job',type=int);p.add_argument('--worker-job');p.add_argument('--worker-attempt',type=Path);p.add_argument('--lease-fd',type=int)
    a=p.parse_args()
    if a.worker_job:worker(a.output_dir,a.worker_job,a.worker_attempt,a.lease_fd,a.max_sessions_per_job)
    else:execute(a.output_dir,a.config,a.workers,a.engineering,a.prepare_only,a.max_jobs,a.max_sessions_per_job)

if __name__=='__main__':main()
