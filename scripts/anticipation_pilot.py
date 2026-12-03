#!/usr/bin/env python3
"""Frozen direct/Socratic response and public-anticipation pilot for compute-01."""
import argparse
import collections
import concurrent.futures
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from statistics import mean

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'runtime' if (ROOT/'runtime').exists() else ROOT))
import numpy as np
import switching_content_pilot as base
from socratic_prototype import anticipation as policy
from socratic_prototype.anticipation_response import response_target

VERSION='anticipation-pilot-1.0'
GATES=('common','anticipation','yoked_count')
read,read_gz,write,seal,checked,sha,digest,require,lease=(getattr(base,n) for n in ('read','read_gz','write','seal','checked','sha','digest','require','lease'))


def implementation():
    r=base.implementation()
    return {**r,'runner_sha256':sha(__file__),'base_runner_sha256':sha(base.__file__)}


def prepare(root,inputs,engineering=False):
    root=Path(root)
    m=base.prepare(root,inputs,engineering)
    m.pop('sha256');m.update(version=VERSION,implementation=implementation())
    m['configuration']={k:m['configuration'][k] for k in ('actors','repeats','variants','MAB_slots','TBS_slots')}
    m['configuration'].update(seed='anticipation-20261129-v1',arms=list(policy.ARMS),scenarios=list(policy.SCENARIOS),gates=list(GATES),
        receptiveness=.6,processing_strength=.5,historical_cutoffs=policy.CUTOFF,recent_windows=policy.WINDOW,
        risk_thresholds=policy.THRESHOLD,interruption_costs=policy.COST,
        response='Bounded evidence/goal review reweights participant choice within the same accepted pair; direct point advice; ignored/misdirected controls.',
        source_history='One observed human session per participant. Only its first 150 MAB / 128 TBS trials enter the assistant. Multiple observed-session API is supported, but no additional human runs are invented.')
    m['limits']=[
        'Single cue at an unaided anchor, followed by unaided completion; not a repeated-support policy or persistent reflective-learning model.',
        'Anticipation is an additional gate inside the common native eligible opportunities, not a policy able to intervene at every task state.',
        'Yoked-count is an offline experimental exposure control, not a deployable policy: it uses only the total anticipated dose to select an outcome-independent subset.',
        'Forecaster is an independent smoothed frequency observer; chronological calibration is measured, not presumed.',
        'TBS public normative criterion integrates known uniform future offers and ideal future decisions; it never reads actual future offers/outcomes.',
        'Response scenarios, strength .5 and receptiveness .6 are hypotheses, not fitted human assistance responses. No reactance, reading cost or AI-induced omission model.',
        'Full-data point-fitted actors and already examined 60 people are not external validation. Profile labels do not select content or delivery.']
    m=seal(m);write(root/'manifest.json',m);return m


def load(root):
    root=Path(root);m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['implementation']==implementation(),'Frozen code or dependencies changed')
    for name,h in m['input_files'].items():require(sha(root/'inputs'/name)==h,'Frozen input changed: '+name)
    actors=read(root/'participants.json');require(digest(actors)==m['actors_sha256'],'Actor cohort changed')
    return m,actors


def probabilities(actor,task,decision,arm,scenario):
    """Execution boundary. Private participant distribution is not a policy input."""
    if task=='MAB':
        private=actor.state.predict(actor.state.index+1)['choices']
        if scenario=='ignored':return private.copy()
        out=[]
        for row in private:
            initial=dict(zip(policy.MAB,map(float,row)))
            q=response_target(initial,decision,arm,scenario)
            out.append([.4*initial[a]+.6*q[a] for a in policy.MAB])
        return np.asarray(out)
    initial,_=actor.baseline()
    if scenario=='ignored':return dict(initial)
    q=response_target(initial,decision,arm,scenario)
    return {a:.4*initial[a]+.6*q[a] for a in initial}


def serialize(p):return p.tolist() if hasattr(p,'tolist') else p


def public_feedback(task,ev,fb):
    r={**fb}
    if task=='TBS':r.update({k:ev[k] for k in ('target','multiplier','remaining','block')},points_before=ev['points'])
    return policy.rows([r])[0]


def apply_yoke(anchors,identity,repeat):
    for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
        rows=[a for a in anchors if a['task']==task and a['actor_variant']==variant]
        eligible=[a for a in rows if a['delivered']]
        count=sum(a['gates']['anticipation'] for a in rows)
        # Offline dose matching, never ranks observed treatment effects or future task values.
        selected={a['index'] for a in sorted(eligible,key=lambda a:digest([identity,repeat,task,variant,a['index'],'offline-yoke']))[:count]}
        for a in rows:a['gates']['yoked_count']=a['index'] in selected
        assert sum(a['gates']['yoked_count'] for a in rows)==count


def run_case(root,m,spec,repeat):
    source=read(Path(root)/'inputs/observations.json');anchors=[];baselines=[];coverage=collections.Counter();continuations=0
    for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
        actor=base.make_actor(root,m,spec,repeat,task,variant);initial=copy.deepcopy(actor);public=[]
        historical=[policy.rows(source[task][spec['id']][:policy.CUTOFF[task]])]
        slots=base.MAB_SLOTS if task=='MAB' else base.TBS_SLOTS
        while not actor.env.done:
            ev=actor.evaluation();index=ev['index'];anchor=None
            if index in slots:
                forecast={mode:policy.forecast(task,historical,public,ev,mode) for mode in ('hybrid','long_only','recent_only')}
                _,snapshot,candidates=base.public_session(actor,task,m['created_at_utc'])
                delivered=all(c is not None for c in candidates.values())
                decision=policy.decide(task,historical,public,ev,candidates['socratic']) if delivered else None
                anchor=dict(task=task,actor_variant=variant,index=index,remaining=ev.get('remaining'),evaluation=policy.evaluation(task,ev),
                    public_history_digest=policy.digest(public),forecast=forecast,decision=decision,delivered=delivered,
                    native_graph=snapshot['graph_argumentation'],native_candidates=candidates,effects=[],branches={},
                    gates=dict(common=delivered,anticipation=bool(decision and decision['anticipate'])))
                anchors.append(anchor);coverage[f'{task}|{variant}|scheduled']+=1
                if delivered:
                    coverage[f'{task}|{variant}|delivered']+=1
                    coverage[f'{task}|{variant}|focus|{decision["focus"]}']+=1
                    coverage[f'{task}|{variant}|anticipation|{decision["anticipate"]}']+=1
                    if task=='TBS':coverage[f'TBS|remaining|{ev["remaining"]}']+=1
                    before=digest({'history':actor.history,'state':actor.env.metrics()})
                    base_p=actor.state.predict(index)['choices'] if task=='MAB' else actor.baseline()[0]
                    expected_base=actor.expected_gain(base_p)
                    for scenario in policy.SCENARIOS:
                        group={}
                        for arm in policy.ARMS:
                            p=probabilities(actor,task,decision,arm,scenario);key=digest(serialize(p))
                            if key not in anchor['branches']:
                                branch=copy.deepcopy(actor);first,_=base.response.finish(branch,p)
                                anchor['branches'][key]=dict(first=first,metrics=base.task_metrics(task,branch),trajectory_sha256=base.signature(branch.history),
                                    suffix=[[r['index'],r['choice'],r['outcome'],r.get('response_ms')] for r in branch.history[index-1:]])
                                continuations+=1
                            b=anchor['branches'][key]
                            row=dict(arm=arm,scenario=scenario,branch_id=key,probabilities=serialize(p),message=policy.wording(decision,arm),
                                expected_immediate_gain=actor.expected_gain(p),expected_immediate_gain_minus_A=actor.expected_gain(p)-expected_base,
                                immediate_gain=b['first']['outcome'],immediate_choice=b['first']['choice'],final_primary=b['metrics']['primary'],
                                omissions=b['metrics']['omissions'],trajectory_sha256=b['trajectory_sha256'])
                            anchor['effects'].append(row);group[arm]=row
                        if scenario=='ignored':require(len({r['trajectory_sha256'] for r in group.values()})==1,'Ignored processing differs by arm')
                        if decision['focus']=='balanced_review':require(group['socratic_targeted']['trajectory_sha256']==group['socratic_generic']['trajectory_sha256'],'Fallback control differs')
                        require(group['socratic_generic']['trajectory_sha256']==group['socratic_focus_ignored']['trajectory_sha256'],'Focus-ignored control differs')
                        if scenario=='review' and group['socratic_targeted']['branch_id']!=group['socratic_generic']['branch_id']:coverage[f'{task}|{variant}|active_content']+=1
                    require(before==digest({'history':actor.history,'state':actor.env.metrics()}),'Counterfactual mutated A anchor')
            fb=actor.step();public.append(public_feedback(task,ev,fb))
            if anchor is not None:anchor['observed_A_choice']='NO_RESPONSE' if fb['timed_out'] else fb['choice']
        while not initial.env.done:initial.step()
        require(base.signature(initial.history)==base.signature(actor.history),'Independent unaided replay differs')
        reference=base.task_metrics(task,actor);trials=[[r['index'],r['choice'],r['outcome'],r.get('response_ms')] for r in actor.history]
        baselines.append(dict(task=task,actor_variant=variant,metrics=reference,trials=trials,trajectory_sha256=base.signature(actor.history)))
        for a in [a for a in anchors if a['task']==task and a['actor_variant']==variant]:
            a.update(A_final_primary=reference['primary'],A_immediate_gain=trials[a['index']-1][2])
            for e in a['effects']:
                e.update(final_primary_minus_A=e['final_primary']-reference['primary'],immediate_gain_minus_A=e['immediate_gain']-a['A_immediate_gain'])
                if e['scenario']=='ignored':require(e['trajectory_sha256']==base.signature(actor.history),'Ignored prompt changes A')
    apply_yoke(anchors,spec['id'],repeat)
    return dict(anchors=anchors,baselines=baselines,coverage=dict(coverage),unique_continuations=continuations,
                scope='Independent single-cue continuations. Yoked count is offline exposure matching. No access to actor internals by observer or selector.')


def worker(root,identity,repeat,preflight=False):
    root=Path(root);m,actors=load(root);path=root/('preflight/jobs' if preflight else 'jobs')/(identity+'-r'+str(repeat)+'.json.gz')
    with lease(path.with_suffix('.lock')):
        if path.exists():
            value=checked(read_gz(path));require(value['manifest_sha256']==m['sha256'],'Wrong job manifest');return value
        result=run_case(root,m,next(a for a in actors if a['id']==identity),repeat)
        value=seal(dict(manifest_sha256=m['sha256'],engineering=m['engineering'],participant=identity,repeat=repeat,**result))
        write(path,value);return value


def coverage_gate(results):
    counts=collections.Counter()
    for r in results:counts.update(r['coverage'])
    for v in ('H','OH'):
        require(counts[f'MAB|{v}|active_content']>0,'No active MAB content comparison: '+v)
        for state in ('True','False'):require(counts[f'MAB|{v}|anticipation|{state}']>0,'No MAB anticipation '+state+' coverage: '+v)
    require(counts['TBS|legacy|active_content']>0,'No active TBS content comparison')
    for horizon in (1,2,3):require(counts[f'TBS|remaining|{horizon}']>0,'Missing delivered TBS horizon')
    require(sum(counts[f'{t}|{v}|anticipation|True'] for t,v in (('MAB','H'),('MAB','OH'),('TBS','legacy')))>0,'Anticipation never delivers')
    require(sum(counts[f'{t}|{v}|anticipation|False'] for t,v in (('MAB','H'),('MAB','OH'),('TBS','legacy')))>0,'Anticipation never withholds')
    return dict(counts)


def run_stage(root,workers,preflight=False,max_jobs=None):
    root=Path(root);m,actors=load(root)
    pred=checked(read(root/'PREDICTION.json'))
    require(pred['manifest_sha256']==m['sha256'],'Matching prediction stage required before preflight/run')
    jobs=[(i,0) for i in m['fixtures']] if preflight else [(a['id'],r) for a in actors for r in range(m['configuration']['repeats'])]
    if not preflight:
        gate=checked(read(root/'PREFLIGHT.json'))
        require(gate['ready'] and gate['manifest_sha256']==m['sha256'],'Matching preflight must pass')
    folder=root/('preflight/jobs' if preflight else 'jobs');folder.mkdir(parents=True,exist_ok=True)
    todo=[j for j in jobs if not (folder/(j[0]+'-r'+str(j[1])+'.json.gz')).exists()]
    completed=len(jobs)-len(todo);todo=todo if max_jobs is None else todo[:max_jobs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(root),i,r,preflight) for i,r in todo]
        for f in concurrent.futures.as_completed(futures):
            f.result();completed+=1
            write(root/'status.json',dict(status='running',stage='preflight' if preflight else 'run',workers=workers,completed_jobs=completed,total_jobs=len(jobs)))
            print('Completed',completed,'/',len(jobs),flush=True)
    if preflight:
        results=[checked(read_gz(folder/(i+'-r'+str(r)+'.json.gz'))) for i,r in jobs]
        write(root/'PREFLIGHT.json',seal(dict(manifest_sha256=m['sha256'],ready=True,coverage=coverage_gate(results))))
    write(root/'status.json',dict(status='preflight_complete' if preflight else 'run_complete' if completed==len(jobs) else 'incomplete',
          engineering=m['engineering'],workers=workers,completed_jobs=completed,total_jobs=len(jobs),verified=False))
    return dict(completed_jobs=completed,total_jobs=len(jobs))


def score_forecasts(predictions,observed):
    return dict(log_loss=-math.log(max(1e-12,predictions[observed])),brier=sum((p-float(a==observed))**2 for a,p in predictions.items()),
                correct=int(max(predictions,key=predictions.get)==observed),confidence=max(predictions.values()))


def prediction(root,save=True):
    root=Path(root);m,actors=load(root);source=read(root/'inputs/observations.json');result=[]
    for actor in actors:
        for task in ('MAB','TBS'):
            h=policy.rows(source[task][actor['id']]);cut=policy.CUTOFF[task]
            for i in range(cut,len(h)):
                r=h[i]
                ev=dict(r,points=r.get('points_before',0),options=[dict(id=a,outcomes=[100,0,-100] if a.startswith('blue') else [200,0,-200]) for a in policy.MAB] if task=='MAB' else [dict(id='safe',amount=100,probability=.5),dict(id='risky',amount=200,probability=.5)])
                observed='NO_RESPONSE' if r.get('timed_out') else r['choice']
                # Displayed historical offers are absent; observer does not use them.
                for mode in ('hybrid','long_only','recent_only'):
                    p=policy.forecast(task,[h[:cut]],h[:i],ev,mode)['probabilities']
                    result.append(dict(participant=actor['id'],profile=actor['original_profile'],task=task,index=i+1,mode=mode,**score_forecasts(p,observed)))
    individual=[]
    for actor in actors:
        for task in ('MAB','TBS'):
            for mode in ('hybrid','long_only','recent_only'):
                rr=[r for r in result if r['participant']==actor['id'] and r['task']==task and r['mode']==mode]
                bins=[]
                for k in range(10):
                    bb=[r for r in rr if min(9,int(10*r['confidence']))==k]
                    if bb:bins.append(dict(bin=k,count=len(bb),confidence=mean(r['confidence'] for r in bb),accuracy=mean(r['correct'] for r in bb)))
                individual.append(dict(participant=actor['id'],task=task,mode=mode,observations=len(rr),
                    mean_log_loss=mean(r['log_loss'] for r in rr),mean_brier=mean(r['brier'] for r in rr),accuracy=mean(r['correct'] for r in rr),
                    ece=sum(b['count']*abs(b['confidence']-b['accuracy']) for b in bins)/len(rr),calibration_bins=bins))
    artifact=seal(dict(manifest_sha256=m['sha256'],rows=result,individual=individual,scope='Chronological human-prefix prediction, no assisted human outcomes. Calibration is descriptive; people were already examined.'))
    if not save:return artifact
    write(root/'PREDICTION.json',artifact)
    return dict(predictions=len(result))


def summarize(root,save=True):
    root=Path(root);m,actors=load(root);values=collections.defaultdict(list);exposure=collections.Counter();forecast_scores=[]
    for actor in actors:
        for repeat in range(m['configuration']['repeats']):
            path=root/'jobs'/(actor['id']+'-r'+str(repeat)+'.json.gz');job=checked(read_gz(path))
            require(job['manifest_sha256']==m['sha256'],'Mixed checkpoint manifests')
            grouped=collections.defaultdict(list)
            for a in job['anchors']:
                for mode,forecast in a['forecast'].items():forecast_scores.append(dict(participant=actor['id'],task=a['task'],actor_variant=a['actor_variant'],repeat=repeat,index=a['index'],mode=mode,**score_forecasts(forecast['probabilities'],a['observed_A_choice'])))
                rows={(r['arm'],r['scenario']):r for r in a['effects']}
                for gate in GATES:
                    active=a['gates'][gate]
                    exposure[f'{a["task"]}|{a["actor_variant"]}|{gate}|scheduled']+=1
                    exposure[f'{a["task"]}|{a["actor_variant"]}|{gate}|delivered']+=active
                    for scenario in policy.SCENARIOS:
                        for arm in policy.ARMS:
                            for metric in ('expected_immediate_gain','immediate_gain','final_primary'):
                                effect=rows[(arm,scenario)][metric+'_minus_A'] if active else 0.
                                grouped[(a['task'],a['actor_variant'],gate,scenario,arm,metric)].append(effect)
            for key,rows in grouped.items():values[(actor['id'],*key)].append(mean(rows))
    individual=[]
    labels={a['id']:a['original_profile'] for a in actors}
    for key,repeats in sorted(values.items()):
        require(len(repeats)==m['configuration']['repeats'],'Missing repetition')
        individual.append(dict(zip(('participant','task','actor_variant','gate','scenario','arm','metric'),key),profile=labels[key[0]],mean_effect=mean(repeats),repeat_effects=repeats))
    groups=[]
    for key in sorted({tuple(r[k] for k in ('task','actor_variant','gate','scenario','arm','metric')) for r in individual}):
        for profile in ('all',*base.PROFILES):
            rr=[r for r in individual if tuple(r[k] for k in ('task','actor_variant','gate','scenario','arm','metric'))==key and (profile=='all' or r['profile']==profile)]
            if rr:groups.append(dict(zip(('task','actor_variant','gate','scenario','arm','metric'),key),profile=profile,actors=len(rr),mean_effect=mean(r['mean_effect'] for r in rr)))
    # Explicit paired contrasts avoid inferring differences from two unpaired averages.
    contrasts=[]
    ix={(r['participant'],r['task'],r['actor_variant'],r['gate'],r['scenario'],r['arm'],r['metric']):r for r in individual}
    for key,r in ix.items():
        who,task,v,gate,scenario,arm,metric=key
        comparators=[]
        if arm=='socratic_targeted':comparators.extend([('targeted-generic',(*key[:5],'socratic_generic',metric)),('targeted-untargeted',(*key[:5],'socratic_untargeted',metric)),('targeted-focus_ignored',(*key[:5],'socratic_focus_ignored',metric)),('socratic-direct',(*key[:5],'direct',metric))])
        if gate=='anticipation':
            comparators.extend([('anticipation-common',(who,task,v,'common',scenario,arm,metric)),('anticipation-yoked_count',(who,task,v,'yoked_count',scenario,arm,metric))])
        for name,other in comparators:
            rr=ix[other];contrasts.append({**r,'contrast':name,'mean_effect':r['mean_effect']-rr['mean_effect'],
                'repeat_effects':[a-b for a,b in zip(r['repeat_effects'],rr['repeat_effects'])]})
    preservation=[]
    for actor in actors:
        for variant in ('H','OH'):
            for gate in GATES:
                for scenario in policy.SCENARIOS:
                    for arm in policy.ARMS:
                        mab=ix[(actor['id'],'MAB',variant,gate,scenario,arm,'final_primary')]['mean_effect']
                        tbs=ix[(actor['id'],'TBS','legacy',gate,scenario,arm,'final_primary')]['mean_effect']
                        preservation.append(dict(participant=actor['id'],profile=actor['original_profile'],actor_variant=variant,gate=gate,scenario=scenario,arm=arm,
                            MAB_points=mab,TBS_attainment_fraction=tbs,any_interference=mab < -1e-10 or tbs < -1e-10))
    out=seal(dict(manifest_sha256=m['sha256'],engineering=m['engineering'],complete=True,individual=individual,groups=groups,contrasts=contrasts,preservation=preservation,
        exposure=dict(exposure),forecast_scores=forecast_scores,
        scope='Scheduled anchors -> repeats -> people. MAB points and TBS attainment fractions separate. Single-cue outcomes; yoked control is offline. Direct/generic/focus-ignored/targeted/untargeted assumptions separate.'))
    if save:write(root/'summary.json',out)
    return out


def verify_job(root,identity,repeat):
    root=Path(root);m,actors=load(root);path=root/'jobs'/(identity+'-r'+str(repeat)+'.json.gz');saved=checked(read_gz(path))
    actual={k:v for k,v in saved.items() if k not in ('sha256','manifest_sha256','engineering','participant','repeat')}
    require(actual==run_case(root,m,next(a for a in actors if a['id']==identity),repeat),'Full numerical/graph replay differs')
    return str(path.relative_to(root)),sha(path),saved['unique_continuations']


def verify(root,workers):
    root=Path(root);m,actors=load(root);files={};count=0
    write(root/'status.json',dict(status='running',stage='verify',engineering=m['engineering'],verified=False,
        completed_jobs=0,total_jobs=len(actors)*m['configuration']['repeats']))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(verify_job,str(root),a['id'],r) for a in actors for r in range(m['configuration']['repeats'])]
        for f in concurrent.futures.as_completed(futures):
            name,h,n=f.result();files[name]=h;count+=n
            write(root/'status.json',dict(status='running',stage='verify',engineering=m['engineering'],verified=False,
                completed_jobs=len(files),total_jobs=len(actors)*m['configuration']['repeats']))
            print('Verified',len(files),'packages',flush=True)
    require(checked(read(root/'summary.json'))==summarize(root,False),'Summary replay differs')
    existing=checked(read(root/'PREDICTION.json'))
    require(existing['manifest_sha256']==m['sha256'],'Prediction stage missing/wrong scope')
    require(existing==prediction(root,False),'Prediction replay differs')
    files.update({n:sha(root/n) for n in ('summary.json','PREDICTION.json','PREFLIGHT.json')})
    write(root/'VERIFICATION.json',seal(dict(manifest_sha256=m['sha256'],verified=True,files_sha256=files,unique_continuations=count)))
    write(root/'status.json',dict(status='complete',verified=True,engineering=m['engineering'],completed_jobs=len(actors)*m['configuration']['repeats'],total_jobs=len(actors)*m['configuration']['repeats']))
    return dict(verified=True,unique_continuations=count)


def export(root,archive):
    root=Path(root);m,_=load(root);v=checked(read(root/'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256']==m['sha256'],'Complete verified run required')
    for n,h in v['files_sha256'].items():require(sha(root/n)==h,'Verified artifact changed')
    archive=Path(archive);require(not archive.exists() and root.resolve() not in archive.resolve().parents,'Use fresh external archive')
    with tempfile.TemporaryDirectory(prefix='anticipation-export-') as td:
        stage=Path(td)/'anticipation-results';shutil.copytree(root,stage,ignore=shutil.ignore_patterns('*.lock','*.tmp'))
        runtime=Path(base.response.__file__).resolve().parents[1]
        for name,h in m['implementation']['runtime_files'].items():
            require(sha(runtime/name)==h,'Runtime changed during export')
            target=stage/'provenance/runtime/socratic_prototype'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/name,target)
        for path in (Path(__file__),Path(base.__file__)):
            target=stage/'provenance/scripts'/path.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        files=sorted(p for p in stage.rglob('*') if p.is_file());(stage/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in files))
        with tarfile.open(archive,'w:gz') as tf:tf.add(stage,arcname='anticipation-results')
    Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n');return dict(archive=str(archive),sha256=sha(archive))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('prepare','prediction','preflight','run','summarize','verify','export'),required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--inputs',type=Path,default=ROOT/'inputs');p.add_argument('--engineering',action='store_true')
    p.add_argument('--workers',type=int,default=64);p.add_argument('--max-jobs',type=int);p.add_argument('--archive',type=Path);args=p.parse_args()
    require(args.workers>0 and (args.max_jobs is None or args.max_jobs>0),'Positive worker/job counts required')
    if args.stage=='prepare':out=prepare(args.output_dir,args.inputs,args.engineering)
    else:
        with lease(args.output_dir/'.coordinator.lock'):
            try:
                if args.stage=='prediction':out=prediction(args.output_dir)
                elif args.stage in ('preflight','run'):out=run_stage(args.output_dir,args.workers,args.stage=='preflight',args.max_jobs)
                elif args.stage=='summarize':
                    s=summarize(args.output_dir);out=dict(individual_rows=len(s['individual']),contrasts=len(s['contrasts']))
                elif args.stage=='verify':out=verify(args.output_dir,args.workers)
                else:require(args.archive is not None,'Specify archive');out=export(args.output_dir,args.archive)
            except Exception as e:
                write(args.output_dir/'status.json',dict(status='failed',stage=args.stage,error=str(e)));raise
    print(json.dumps({k:v for k,v in out.items() if k not in ('implementation','input_binding','input_files')},indent=2),flush=True)


if __name__=='__main__':main()
