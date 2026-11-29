#!/usr/bin/env python3
"""Frozen common-opportunity switching-content pilot, with one-cue continuations.

H/OH joint MAB actors and unchanged TBS actors. No historical run is resumed or
altered. Content selection sees human training summaries and current public
prefixes, never private actor coefficients or evaluator reward probabilities.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import copy
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
from statistics import mean
from datetime import datetime, timezone
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
os.environ.update(SOCRATIC_LLM='offline',SOCRATIC_LANGUAGE_MODE='bounded',SOCRATIC_INTERPRET_RESPONSES='0')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime' if (ROOT/'runtime').exists() else ROOT))
from socratic_prototype.reconstruction import switching_support as response
from socratic_prototype.records import require

VERSION='switching-content-pilot-1.0'
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
MAB_SLOTS=(40,80,120,160)
TBS_SLOTS=(30,63,96,126,159,192)  # blocks 4/8/12/16/20/24; remaining 3/2/1
STRENGTHS=(0.,.5,1.)
STYLES=('direct','socratic')
PACKAGES=('numpy','scipy','rdflib','pgmpy','pyshacl')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seal(o):return {**o,'sha256':digest(o)}
def checked(o):
    require(o['sha256']==digest({k:v for k,v in o.items() if k!='sha256'}),'Checkpoint seal differs');return o


def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    raw=json.dumps(o,separators=(',',':'),allow_nan=False).encode()
    t.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0) if p.suffix=='.gz' else raw+b'\n');t.replace(p)


def read_gz(p):return json.loads(gzip.decompress(Path(p).read_bytes()))


@contextlib.contextmanager
def lease(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as h:
        try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another coordinator/job owns '+str(p))
        try:yield
        finally:fcntl.flock(h,fcntl.LOCK_UN)


def implementation():
    source=Path(response.__file__).resolve().parents[1]
    files={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()
           and p.suffix in ('.py','.json','.ttl') and 'data' not in p.relative_to(source).parts}
    return {'runtime_files':files,'runner_sha256':sha(__file__),
            'packages':{p:importlib.metadata.version(p) for p in PACKAGES}}


def prepare(root,inputs,engineering=False):
    root=Path(root);inputs=Path(inputs)
    require(not root.exists() or not any(root.iterdir()),'Prepare a new empty output directory')
    actors=read(inputs/'participants.json');histories=read(inputs/'observations.json');binding=read(inputs/'PROVENANCE.json')
    require(len(actors)==60 and len({a['id'] for a in actors})==60,'Use the frozen common-60 input')
    require(not any(a['provenance']['source_id'] in ('E002','E003') for a in actors),'Excluded ID reappeared')
    fits={v:checked(read(inputs/f'MAB-{v}-full.json')) for v in ('H','OH')}
    require(set(histories)=={'MAB','TBS'} and all(set(histories[t])=={a['id'] for a in actors} for t in histories),'Observation cohort differs')
    require(all(len(h)==200 for h in histories['MAB'].values()) and all(len(h)==192 for h in histories['TBS'].values()),'Full task histories required')
    require(all(r['timed_out'] or r['choice'] in ('safe','risky') for h in histories['TBS'].values() for r in h),'Unknown TBS choice in retained cohort')
    for v,fit in fits.items():
        require(fit['variant']==v and fit['role']=='full' and fit['cutoff']==200,'Wrong reconstruction fit role')
        require(set(fit['actors'])=={a['id'] for a in actors},'Fit cohort differs')
        require(fit['manifest_sha256']==binding['dynamic_manifest_sha256'],'Wrong fitted source')
        require(all(r['converged'] for r in fit['actors'].values()),'Unconverged source actor')
    fixtures=[]
    for j,profile in enumerate(PROFILES):
        candidates=[a['id'] for a in actors if a['original_profile']==profile and a['provenance']['split']=='development']
        qualifying=[i for i in candidates if response.qualifies(response.summary(histories['MAB'][i][:150]))]
        # Cover positive and fallback selection using development prefixes only;
        # fixture choice never inspects a simulated assistance outcome.
        fixtures.append((qualifying if j%2 and qualifying else candidates)[0])
    if engineering:actors=[a for a in actors if a['id'] in fixtures]
    cfg={'actors':len(actors),'repeats':1 if engineering else 6,'variants':['H','OH'],
         'MAB_slots':list(MAB_SLOTS),'TBS_slots':list(TBS_SLOTS),'styles':list(STYLES),
         'contents':list(response.CONTENTS),'strengths':list(STRENGTHS),'receptiveness':.6,
         'seed':'switching-content-20261127-v1','single_prompt':True,'historical_cutoff':150,
         'selection_threshold':{'switch_rate':.75,'switch_after_gain_rate':.75,'pairs':12,'positive_pairs':4},
         'baseline_information':'First 150 historical MAB trials plus current unaided public observations; no fitted actor parameters.'}
    names=('participants.json','observations.json','MAB-H-full.json','MAB-OH-full.json','PROVENANCE.json')
    require(binding['inputs_sha256']=={n:sha(inputs/n) for n in names if n!='PROVENANCE.json'},'Bundle input binding changed')
    m=seal({'version':VERSION,'engineering':engineering,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'configuration':cfg,'fixtures':fixtures,'implementation':implementation(),'input_binding':binding,
            'input_files':{n:sha(inputs/n) for n in names},'actors_sha256':digest(actors),
            'limits':['Only one cue per counterfactual continuation; no repeated-support policy or cross-task learning transfer.',
                      'Direct content contrasts and TBS targeted-minus-generic are structural zeros; task-aware assistance versus A is still evaluated.',
                      'H/OH use point reconstruction fits and recorded-RT masks; parameter uncertainty is not propagated.',
                      'Cue response, attenuation strength and receptiveness are authored hypotheses, not fitted human assistance responses.',
                      'Full-data actors and previously examined people support descriptive simulation, not external validation.']})
    root.mkdir(parents=True,exist_ok=True)
    shutil.copytree(inputs,root/'inputs');write(root/'participants.json',actors);write(root/'manifest.json',m)
    write(root/'status.json',{'status':'prepared','engineering':engineering,'completed_jobs':0,'total_jobs':len(actors)*cfg['repeats']})
    return m


def load(root):
    root=Path(root);m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['implementation']==implementation(),'Frozen code or dependencies changed')
    for n,h in m['input_files'].items():require(sha(root/'inputs'/n)==h,'Frozen input changed: '+n)
    actors=read(root/'participants.json');require(digest(actors)==m['actors_sha256'],'Output cohort changed')
    return m,actors


def make_actor(root,m,actor,repeat,task,variant):
    seed=f'{m["configuration"]["seed"]}:{actor["id"]}:{repeat}:{task}'
    sid='switch_'+digest([actor['id'],repeat,task,variant])[:28]
    if task=='TBS':return response.TBSActor(actor,seed,sid)
    fit=checked(read(Path(root)/'inputs'/f'MAB-{variant}-full.json'))
    hist=read(Path(root)/'inputs/observations.json')['MAB'][actor['id']]
    return response.MABActor(variant,fit['actors'][actor['id']]['parameters'],fit['population'],seed,
                             [r.get('response_ms') is not None for r in hist],sid)


def public_session(actor,task,timestamp):
    """Native argument snapshots on a read-only unaided research prefix.

Non-anchor trials need only their public records; the native numerical models
and graph are built at selected preparation points. No actor object is passed.
"""
    from socratic_prototype.store import Store
    with tempfile.TemporaryDirectory(prefix='switching-public-') as d:
        store=Store(Path(d)/'public.sqlite3')
        s=store.create(dict(id=actor.session_id,participant_id='public_research_actor',task=task,
                           condition='A',phase='calibration',protocol='full',preference='standard',
                           seed=digest(actor.seed)))
    s['created_at']=timestamp
    for k,inp in enumerate(actor.events):
        s['events'].append({'id':s['id']+'_event_'+str(k),'timestamp':timestamp,'input':copy.deepcopy(inp)})
    ev=actor.evaluation();eid=s['id']+'_event_'+str(len(s['events']))
    s['events'].append({'id':eid,'timestamp':timestamp,'input':copy.deepcopy(ev)})
    from socratic_prototype.engine import make_snapshot
    snapshot=make_snapshot(s,ev,eid,timestamp)
    # All content variants use this same graph, public context and delivery gate.
    # This is an independent single-cue branch, not a sequential dose schedule.
    snapshot['delivery_context']['fixed_interval']=1
    from socratic_prototype.intervention_policy import candidates
    selected={}
    for style,c in zip(STYLES,('C','D')):
        opts=candidates({**s,'condition':c,'phase':'assisted'},ev,snapshot)
        selected[style]=next((x for x in opts if x['hypothesis'] is None and x['argument_evaluation']=='accepted' and x['timing']['eligible']),None)
    # The comparison of styles uses the intersection, never different exposure.
    permitted=all(x is not None for x in selected.values())
    if permitted:
        arguments={x['id']:x for x in snapshot['graph_argumentation']['arguments']}
        require(snapshot['graph_argumentation']['status']=='complete','Incomplete argumentation')
        require(all(arguments[i]['label']=='accepted' for c in selected.values() for i in c['supporting_arguments']),'Unaccepted common reason')
    return ev,snapshot,selected if permitted else {k:None for k in STYLES}


def signature(history):return digest([(r['index'],r['choice'],r['outcome'],r.get('response_ms')) for r in history])


def primary(task,metrics):
    return float(metrics['score']) if task=='MAB' else float(metrics['targets_attained'])/24


def task_metrics(task,actor):
    metrics=copy.deepcopy(actor.env.metrics())
    result={'primary':primary(task,metrics),'native':metrics,
            'omissions':sum(r['timed_out'] for r in actor.history)}
    if task=='MAB':
        from socratic_prototype.empirical.evaluation import metrics as behavior
        # Only direct behavioural quantities are used here, not an actor-specific
        # exploration diagnostic that could change its meaning across candidates.
        diagnostic=behavior('MAB',actor.history,{'alpha_plus':.4,'alpha_minus':.3,'beta':2})
        for k in ('MAB_SwitchRate_Overall','MAB_PostPositiveStayRate_Overall','MAB_PostNonPositiveSwitchRate_Overall'):
            result[k]=diagnostic[k]
        times=[r['response_ms'] for r in actor.history if r['response_ms'] is not None]
        result['mean_recorded_rt_ms']=sum(times)/len(times) if times else None
    return result


def worker(root,identity,repeat,preflight=False):
    root=Path(root);m,actors=load(root);spec=next(a for a in actors if a['id']==identity)
    key=identity+'-r'+str(repeat);path=root/('preflight/jobs' if preflight else 'jobs')/(key+'.json.gz')
    with lease(path.with_suffix('.lock')):
        if path.exists():
            saved=checked(read_gz(path));require(saved['manifest_sha256']==m['sha256'],'Wrong job scope');return saved
        out=run_case(root,m,spec,repeat)
        write(path,seal({'manifest_sha256':m['sha256'],'engineering':m['engineering'],
                         'participant':identity,'profile':spec['original_profile'],'split':spec['provenance']['split'],
                         'repeat':repeat,**out}))
        return checked(read_gz(path))


def run_case(root,m,spec,repeat):
    from socratic_prototype.recommendations import structured
    source=read(Path(root)/'inputs/observations.json')
    baseline=response.summary(source['MAB'][spec['id']][:150])
    anchors=[];baselines=[];coverage=collections.Counter();n_continuations=0
    for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
        actor=make_actor(root,m,spec,repeat,task,variant)
        initial=copy.deepcopy(actor)
        slots=MAB_SLOTS if task=='MAB' else TBS_SLOTS
        while not actor.env.done:
            ev=actor.evaluation();i=ev['index']
            if i in slots:
                original=digest({'events':actor.events,'metrics':actor.env.metrics()})
                ev,snapshot,cs=public_session(actor,task,m['created_at_utc'])
                foci,evidence=response.focus_set(task,baseline,actor.history,actor.seed,i)
                rows=[];branches={}
                anchor=dict(task=task,actor_variant=variant,index=i,remaining=ev.get('remaining'),
                            delivered=all(c is not None for c in cs.values()),focus_selection=evidence,
                            graph=snapshot['graph_argumentation'],evaluation=ev,common_candidates=cs,
                            public_participant=snapshot['participant'],effects=rows)
                coverage[f'{task}|{variant}|opportunities']+=1
                if anchor['delivered']:
                    coverage[f'{task}|{variant}|delivered']+=1
                    if task=='TBS':coverage[f'TBS|delivered|remaining_{ev["remaining"]}']+=1
                    for style,candidate in cs.items():
                        condition='C' if style=='direct' else 'D'
                        intervention=structured(task,condition,candidate)
                        for strength in STRENGTHS:
                            group=[]
                            for content,focus in foci.items():
                                if task=='MAB':
                                    probabilities,q=response.response_states(actor,intervention,focus,strength)
                                    baseline_p=actor.state.predict(i)['choices']
                                    baseline_expected=actor.expected_gain(baseline_p)
                                else:
                                    probabilities,q=response.tbs_response(actor,intervention,focus,strength)
                                    baseline_p=actor.baseline()[0];baseline_expected=actor.expected_gain(baseline_p)
                                expected=actor.expected_gain(probabilities)
                                # Identical first-choice distributions imply an
                                # identical branch on common draws. Cache by exact
                                # numeric values, not approximate rounded keys.
                                cache=digest(probabilities.tolist() if hasattr(probabilities,'tolist') else probabilities)
                                if cache not in branches:
                                    branch=copy.deepcopy(actor);first,_=response.finish(branch,probabilities)
                                    branches[cache]={'first':first,'metrics':task_metrics(task,branch),'trajectory_sha256':signature(branch.history),
                                                     'suffix':[[r['index'],r['choice'],r['outcome'],r.get('response_ms')] for r in branch.history[len(actor.history):]]}
                                    n_continuations+=1
                                b=branches[cache]
                                row=dict(style=style,strength=strength,content=content,focus=focus,branch_id=cache,
                                         probabilities=probabilities.tolist() if hasattr(probabilities,'tolist') else probabilities,
                                         processing_target=q.tolist() if hasattr(q,'tolist') else q,
                                         expected_immediate_gain=expected,expected_immediate_gain_minus_A=expected-baseline_expected,
                                         immediate_gain=b['first']['outcome'],immediate_choice=b['first']['choice'],
                                         final_primary=b['metrics']['primary'],final_omissions=b['metrics']['omissions'],
                                         trajectory_sha256=b['trajectory_sha256'],
                                         message=response.wording(task,style,focus,candidate['messages'][0]))
                                group.append(row);rows.append(row)
                                coverage[f'{task}|{variant}|{style}|{content}|{focus}']+=1
                            if style=='direct' or strength==0 or task=='TBS':
                                # TBS targeted=generic, while its untargeted cue
                                # can differ at strength>0 in Socratic mode.
                                controls=group if style=='direct' or strength==0 else group[:2]
                                require(len({x['trajectory_sha256'] for x in controls})==1,'Structural zero failed')
                            if len({digest(x['probabilities']) for x in group})>1:
                                coverage[f'{task}|{variant}|{style}|distinct_response']+=1
                            if digest(group[0]['probabilities'])!=digest(group[1]['probabilities']):
                                coverage[f'{task}|{variant}|{style}|targeted_response_differs']+=1
                anchor['branches']=branches
                anchors.append(anchor)
                require(original==digest({'events':actor.events,'metrics':actor.env.metrics()}),'Branch mutated anchor')
            actor.step()
        # Independent zero-cue baseline replay must agree exactly, including RT.
        while not initial.env.done:initial.step()
        require(signature(actor.history)==signature(initial.history),'Independent A control differs')
        baselines.append(dict(task=task,actor_variant=variant,metrics=task_metrics(task,actor),
                              trajectory_sha256=signature(actor.history),
                              trials=[[r['index'],r['choice'],r['outcome'],r.get('response_ms')] for r in actor.history]))
        print(spec['id'],repeat,task,variant,'anchors complete',flush=True)
    # Task-level differences retain distinct denominators and fixed A trajectory.
    reference={(b['task'],b['actor_variant']):b['metrics']['primary'] for b in baselines}
    for anchor in anchors:
        native=next(b for b in baselines if b['task']==anchor['task'] and b['actor_variant']==anchor['actor_variant'])
        anchor['A_immediate_gain']=next(t[2] for t in native['trials'] if t[0]==anchor['index'])
        anchor['A_final_primary']=reference[(anchor['task'],anchor['actor_variant'])]
        for row in anchor['effects']:
            row['final_primary_minus_A']=row['final_primary']-reference[(anchor['task'],anchor['actor_variant'])]
            row['immediate_gain_minus_A']=row['immediate_gain']-anchor['A_immediate_gain']
    return {'baseline_information':baseline,'baselines':baselines,'anchors':anchors,
            'coverage':dict(coverage),'unique_continuations':n_continuations,
            'scope':'Independent one-prompt continuations; anchors and repeated sessions are not independent people.'}


def coverage_gate(results):
    counts=collections.Counter()
    for r in results:counts.update(r['coverage'])
    for v in ('H','OH'):
        for focus in ('balanced_review','repetition_review'):
            require(counts[f'MAB|{v}|socratic|individual_targeted|{focus}']>0,'No covered targeted/fallback focus: '+v+' '+focus)
        require(counts[f'MAB|{v}|socratic|distinct_response']>0,'MAB focus changed names but not response')
        require(counts[f'MAB|{v}|socratic|targeted_response_differs']>0,'No active targeted-versus-generic MAB comparison')
    for remaining in (3,2,1):
        require(counts[f'TBS|delivered|remaining_{remaining}']>0,'Missing delivered TBS horizon stratum')
    require(counts['TBS|legacy|socratic|distinct_response']>0,'No active TBS untargeted comparison')
    return dict(counts)


def run_stage(root,workers,preflight=False,max_jobs=None):
    root=Path(root);m,actors=load(root)
    if preflight:
        jobs=[(i,0) for i in m['fixtures']]
    else:
        gate=checked(read(root/'PREFLIGHT.json'));require(gate['manifest_sha256']==m['sha256'] and gate['ready'],'Preflight required')
        jobs=[(a['id'],r) for a in actors for r in range(m['configuration']['repeats'])]
    folder=root/('preflight/jobs' if preflight else 'jobs');folder.mkdir(parents=True,exist_ok=True)
    existing={p.name for p in folder.glob('*.json.gz')}
    todo=[j for j in jobs if j[0]+'-r'+str(j[1])+'.json.gz' not in existing]
    if max_jobs is not None:todo=todo[:max_jobs]
    completed=len(jobs)-len([j for j in jobs if j[0]+'-r'+str(j[1])+'.json.gz' not in existing])
    def status():write(root/'status.json',{'status':'running','stage':'preflight' if preflight else 'run','engineering':m['engineering'],'workers':workers,'completed_jobs':completed,'total_jobs':len(jobs)})
    status()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(root),i,r,preflight) for i,r in todo]
        for f in concurrent.futures.as_completed(futures):
            f.result();completed+=1;status();print('Completed',completed,'/',len(jobs),flush=True)
    results=[checked(read_gz(folder/(i+'-r'+str(r)+'.json.gz'))) for i,r in jobs if (folder/(i+'-r'+str(r)+'.json.gz')).exists()]
    require(all(r['manifest_sha256']==m['sha256'] for r in results),'Mixed manifest jobs')
    if preflight:
        require(len(results)==4,'Complete four development preflight cases')
        counts=coverage_gate(results)
        write(root/'PREFLIGHT.json',seal({'manifest_sha256':m['sha256'],'ready':True,'coverage':counts,'cases':4}))
    write(root/'status.json',{'status':'preflight_complete' if preflight else 'complete' if len(results)==len(jobs) else 'incomplete',
                            'stage':'preflight' if preflight else 'run','engineering':m['engineering'],
                            'workers':workers,'completed_jobs':len(results),'total_jobs':len(jobs)})
    return {'completed':len(results),'total':len(jobs)}


def summarize(root,save=True):
    """Scheduled-slot means -> repetition means -> individual -> group means.

Omissions/invalid graph gates do not select people out. A skipped slot has zero
assistance effect. Task units and structural controls remain explicit.
"""
    root=Path(root);m,actors=load(root)
    contrasts=('individual_targeted-task_aware','individual_targeted-untargeted',
               'task_aware-A','individual_targeted-A','untargeted-A')
    values=collections.defaultdict(list);opportunities=collections.Counter();delivered=collections.Counter()
    metrics=('expected_immediate_gain','immediate_gain','final_primary')
    coverage=collections.Counter();jobs=0
    for actor in actors:
        for repeat in range(m['configuration']['repeats']):
            job=checked(read_gz(root/'jobs'/(actor['id']+'-r'+str(repeat)+'.json.gz')))
            require(job['manifest_sha256']==m['sha256'],'Mixed summary inputs');jobs+=1;coverage.update(job['coverage'])
            package=collections.defaultdict(list)
            for anchor in job['anchors']:
                task=anchor['task'];variant=anchor['actor_variant']
                for style in STYLES:
                    for strength in STRENGTHS:
                        by={r['content']:r for r in anchor['effects'] if r['style']==style and r['strength']==strength}
                        require(not anchor['delivered'] or set(by)==set(response.CONTENTS),'Missing content cell')
                        key=(actor['id'],task,variant,style,strength)
                        opportunities[key]+=1;delivered[key]+=int(anchor['delivered'])
                        for contrast in contrasts:
                            plus,minus=contrast.split('-')
                            for metric in metrics:
                                value=0.
                                if anchor['delivered']:
                                    value=by[plus][metric+'_minus_A'] if minus=='A' else by[plus][metric]-by[minus][metric]
                                package[(task,variant,style,strength,contrast,metric)].append(value)
            for key,rows in package.items():values[(actor['id'],*key)].append(mean(rows))
    individual=[];amap={a['id']:a for a in actors}
    for key,rows in sorted(values.items()):
        identity,task,variant,style,strength,contrast,metric=key
        require(len(rows)==m['configuration']['repeats'],'Missing repeated package')
        nkey=(identity,task,variant,style,strength)
        individual.append({'participant':identity,'profile':amap[identity]['original_profile'],'split':amap[identity]['provenance']['split'],
                           'task':task,'actor_variant':variant,'style':style,'strength':strength,'contrast':contrast,'metric':metric,
                           'mean_effect':mean(rows),'repeat_effects':rows,'repeats':len(rows),
                           'scheduled_slots':opportunities[nkey],'matched_deliveries':delivered[nkey],
                           'structural_control':(contrast.endswith('-task_aware') and task=='TBS') or
                             (style=='direct' and not contrast.endswith('-A')) or
                             (strength==0 and not contrast.endswith('-A'))})
    groups=[]
    grouped=collections.defaultdict(list)
    for r in individual:
        for profile in ('all',r['profile']):
            grouped[(profile,r['task'],r['actor_variant'],r['style'],r['strength'],r['contrast'],r['metric'])].append(r)
    for key,rows in sorted(grouped.items()):
        profile,task,variant,style,strength,contrast,metric=key;xs=[r['mean_effect'] for r in rows]
        groups.append(dict(profile=profile,task=task,actor_variant=variant,style=style,strength=strength,contrast=contrast,metric=metric,
                           actors=len(rows),mean_effect=mean(xs),better=sum(x>1e-10 for x in xs),same=sum(abs(x)<=1e-10 for x in xs),
                           worse=sum(x < -1e-10 for x in xs),structural_control=all(r['structural_control'] for r in rows)))
    idx={(r['participant'],r['task'],r['actor_variant'],r['style'],r['strength'],r['contrast']):r for r in individual if r['metric']=='final_primary'}
    preservation=[]
    for actor in actors:
        for v in ('H','OH'):
            for style in STYLES:
                for strength in STRENGTHS:
                    for contrast in contrasts:
                        mab=idx[(actor['id'],'MAB',v,style,strength,contrast)]['mean_effect']
                        tbs=idx[(actor['id'],'TBS','legacy',style,strength,contrast)]['mean_effect']
                        preservation.append(dict(participant=actor['id'],profile=actor['original_profile'],actor_variant=v,style=style,strength=strength,
                                                 contrast=contrast,MAB_effect_points=mab,TBS_effect_attainment_fraction=tbs,
                                                 MAB_gain_and_TBS_nonnegative=mab>1e-10 and tbs>=-1e-10,
                                                 any_interference=mab < -1e-10 or tbs < -1e-10,
                                                 TBS_incremental_structural_control=contrast=='individual_targeted-task_aware'))
    result=seal({'manifest_sha256':m['sha256'],'engineering':m['engineering'],'complete':True,'jobs':jobs,'coverage':dict(coverage),
                 'individual':individual,'groups':groups,'preservation':preservation,
                 'notice':'Average scheduled single-cue slots within repetition, then repetitions within person. H is primary, OH sensitivity; TBS is not duplicated for population inference. Structural equality is not independent evidence of preservation. Positive realised effects do not demonstrate human benefit.'})
    if save:write(root/'summary.json',result)
    return result


def verify_job(root,identity,repeat):
    root=Path(root);m,actors=load(root)
    p=root/'jobs'/(identity+'-r'+str(repeat)+'.json.gz');saved=checked(read_gz(p))
    expected=run_case(root,m,next(a for a in actors if a['id']==identity),repeat)
    actual={k:v for k,v in saved.items() if k not in ('sha256','manifest_sha256','engineering','participant','profile','split','repeat')}
    require(actual==expected,'Numerical/graph replay differs: '+identity+' '+str(repeat))
    return str(p.relative_to(root)),sha(p),expected['unique_continuations']


def verify(root,workers):
    root=Path(root);m,actors=load(root);jobs=[(a['id'],r) for a in actors for r in range(m['configuration']['repeats'])]
    counts=0;branches=0;digests={}
    write(root/'status.json',{'status':'running','stage':'verify','engineering':m['engineering'],'workers':workers,'completed_jobs':0,'total_jobs':len(jobs)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(verify_job,str(root),i,r) for i,r in jobs]
        for f in concurrent.futures.as_completed(futures):
            rel,h,n=f.result();counts+=1;branches+=n;digests[rel]=h
            write(root/'status.json',{'status':'running','stage':'verify','engineering':m['engineering'],'workers':workers,'completed_jobs':counts,'total_jobs':len(jobs)})
            print('Verified',counts,'/',len(jobs),flush=True)
    require(checked(read(root/'summary.json'))==summarize(root,False),'Summary replay differs')
    digests['summary.json']=sha(root/'summary.json')
    write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'jobs':counts,
                                      'unique_continuations':branches,'files_sha256':digests}))
    status=read(root/'status.json');status.update(status='complete',verified=True);write(root/'status.json',status)
    return {'verified':True,'jobs':counts}


def export(root,archive):
    root=Path(root);m,_=load(root);v=checked(read(root/'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256']==m['sha256'],'Complete replay verification first')
    for rel,h in v['files_sha256'].items():require(sha(root/rel)==h,'Verified result changed')
    archive=Path(archive).resolve();require(not archive.exists() and not Path(str(archive)+'.sha256').exists() and root.resolve() not in archive.parents,'Use a fresh archive outside the run')
    with tempfile.TemporaryDirectory(prefix='switching-export-') as d:
        stage=Path(d)/'switching-content-results'
        shutil.copytree(root,stage,ignore=shutil.ignore_patterns('*.lock','*.tmp'))
        runtime=Path(response.__file__).resolve().parents[1]
        for rel,h in m['implementation']['runtime_files'].items():
            p=stage/'provenance/runtime/socratic_prototype'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/rel,p)
        p=stage/'provenance/scripts';p.mkdir(parents=True);shutil.copy2(__file__,p/Path(__file__).name)
        files=sorted(p for p in stage.rglob('*') if p.is_file())
        (stage/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in files))
        with tarfile.open(archive,'w:gz') as tf:tf.add(stage,arcname=stage.name)
    Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    return {'archive':str(archive),'sha256':sha(archive)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','export'),required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    p.add_argument('--workers',type=int,default=64);p.add_argument('--max-jobs',type=int);p.add_argument('--engineering',action='store_true');p.add_argument('--archive',type=Path)
    args=p.parse_args();require(args.workers>0,'Positive workers required')
    require(args.max_jobs is None or args.max_jobs>0,'Positive max-jobs required')
    if args.stage=='prepare':result=prepare(args.output_dir,args.inputs,args.engineering)
    else:
        with lease(args.output_dir/'.runner.lock'):
            try:
                if args.stage in ('preflight','run'):result=run_stage(args.output_dir,args.workers,args.stage=='preflight',args.max_jobs)
                elif args.stage=='summarize':
                    r=summarize(args.output_dir);result={'complete':True,'individual_rows':len(r['individual']),'group_rows':len(r['groups'])}
                elif args.stage=='verify':result=verify(args.output_dir,args.workers)
                else:require(args.archive is not None,'Specify archive');result=export(args.output_dir,args.archive)
            except Exception as e:
                write(args.output_dir/'status.json',{'status':'failed','stage':args.stage,'error':str(e)});raise
    print(json.dumps({k:v for k,v in result.items() if k not in ('implementation','input_binding','input_files')},indent=2),flush=True)


if __name__=='__main__':main()
