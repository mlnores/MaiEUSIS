#!/usr/bin/env python3
"""Read-only audit and person-first analysis of the frozen switching experiment.

Replays every unaided trajectory, response distribution and unique continuation
using the exported runtime. No new experimental arms, fits or outcomes are run.
"""
import argparse
import collections
import concurrent.futures
import copy
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
CONTRASTS=('individual_targeted-task_aware','individual_targeted-untargeted','task_aware-A','individual_targeted-A','untargeted-A')
METRICS=('expected_immediate_gain','immediate_gain','final_primary')
P=None
SOURCE=None


def read(p):return json.loads(Path(p).read_text())
def read_gz(p):return json.loads(gzip.decompress(Path(p).read_bytes()))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def checked(o):
    assert o['sha256']==digest({k:v for k,v in o.items() if k!='sha256'}),'Broken seal'
    return o


def write(p,o):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')


def csv_write(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def interval(values,tag):
    x=np.asarray(values,dtype=float);rng=np.random.default_rng(int(digest(tag)[:12],16))
    b=x[rng.integers(len(x),size=(20000,len(x)))].mean(axis=1)
    lo,hi=np.quantile(b,[.025,.975])
    return {'mean':float(x.mean()),'lo':float(lo),'hi':float(hi),'n':len(x)}


def initialize(source):
    global P,SOURCE
    SOURCE=Path(source)
    sys.path.insert(0,str(SOURCE/'provenance/runtime'))
    spec=importlib.util.spec_from_file_location('frozen_switching_content',SOURCE/'provenance/scripts/switching_content_pilot.py')
    P=importlib.util.module_from_spec(spec);sys.modules[spec.name]=P;spec.loader.exec_module(P)


def replay_case(path):
    """All numeric replay, checked proofs and independent contrast arithmetic."""
    job=checked(read_gz(path));m=checked(read(SOURCE/'manifest.json'));actors=read(SOURCE/'participants.json')
    actor_spec=next(a for a in actors if a['id']==job['participant'])
    assert job['manifest_sha256']==m['sha256'] and not job['engineering']
    assert (job['profile'],job['split'])==(actor_spec['original_profile'],actor_spec['provenance']['split'])
    observations=read(SOURCE/'inputs/observations.json')
    historical=P.response.summary(observations['MAB'][job['participant']][:150])
    assert historical==job['baseline_information']
    maximum=0.;numbers=0;trials=0;branches=0;proof_links=0
    def close(x,y,label):
        nonlocal maximum,numbers
        if isinstance(x,dict):
            assert set(x)==set(y),(label,set(x)^set(y))
            for k in x:close(x[k],y[k],label+':'+k)
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y),label
            for a,b in zip(x,y):close(a,b,label)
        elif x is None or isinstance(x,(str,bool)):
            assert x==y,(label,x,y)
        else:
            error=abs(float(x)-float(y));maximum=max(maximum,error);numbers+=1
            assert math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-8),(label,x,y)
    anchors={(a['task'],a['actor_variant'],a['index']):a for a in job['anchors']}
    assert len(anchors)==len(job['anchors'])==14
    baselines={(r['task'],r['actor_variant']):r for r in job['baselines']}
    assert set(baselines)=={('MAB','H'),('MAB','OH'),('TBS','legacy')}
    slot_rows=[];mechanism_rows=[];baseline_rows=[];package=collections.defaultdict(list);diagnostics=[]
    from socratic_prototype.recommendations import structured
    for task,variant in baselines:
        actor=P.make_actor(SOURCE,m,actor_spec,job['repeat'],task,variant)
        original=baselines[(task,variant)]
        assert len(original['trials'])==(200 if task=='MAB' else 192)
        assert digest(original['trials'])==original['trajectory_sha256']
        slots=P.MAB_SLOTS if task=='MAB' else P.TBS_SLOTS
        for index in range(1,len(original['trials'])+1):
            ev=actor.evaluation()
            if index in slots:
                anchor=anchors[(task,variant,index)];close(ev,anchor['evaluation'],'Public evaluation')
                foci,evidence=P.response.focus_set(task,historical,actor.history,actor.seed,index)
                close(evidence,anchor['focus_selection'],'Public focus selector')
                graph=anchor['graph'];candidates=anchor['common_candidates']
                assert anchor['delivered']==all(c is not None for c in candidates.values())
                if anchor['delivered']:
                    assert graph['status']=='complete'
                    args={r['id']:r for r in graph['arguments']}
                    for c in candidates.values():
                        assert c['argument_evaluation']=='accepted' and c['timing']['eligible']
                        for identifier in c['supporting_arguments']:
                            assert args[identifier]['label']=='accepted';proof_links+=1
                else:assert not anchor['effects'] and not anchor['branches']
                previous=actor.state.previous if task=='MAB' else None
                previous_choice=P.response.ARMS[previous] if previous is not None else None
                pair=[c['option_id'] for c in candidates['socratic']['comparisons']] if anchor['delivered'] else []
                selected=task=='MAB' and evidence['applicable']
                slot_rows.append(dict(participant=job['participant'],profile=job['profile'],repeat=job['repeat'],task=task,actor_variant=variant,index=index,
                                      remaining=ev.get('remaining'),delivered=anchor['delivered'],targeted_requested=selected,
                                      historical_qualifies=P.response.qualifies(historical),previous_choice=previous_choice,
                                      comparison_pair=';'.join(pair),previous_in_pair=previous_choice in pair if task=='MAB' and anchor['delivered'] else None,
                                      targeted_focus=foci['individual_targeted']))
                row_index={(r['style'],r['strength'],r['content']):r for r in anchor['effects']}
                assert len(row_index)==len(anchor['effects'])==(18 if anchor['delivered'] else 0)
                visited=set()
                for style in P.STYLES:
                    for strength in P.STRENGTHS:
                        rows={label:row_index[(style,strength,label)] for label in P.response.CONTENTS} if anchor['delivered'] else {}
                        if rows:
                            candidate=candidates[style]
                            intervention=structured(task,'C' if style=='direct' else 'D',candidate)
                            for label,r in rows.items():
                                assert r['focus']==foci[label]
                                assert r['message']==P.response.wording(task,style,foci[label],candidate['messages'][0])
                                if task=='MAB':
                                    predicted,q=P.response.response_states(actor,intervention,foci[label],strength)
                                    p0=actor.state.predict(index)['choices']
                                else:predicted,q=P.response.tbs_response(actor,intervention,foci[label],strength);p0=actor.baseline()[0]
                                close(predicted.tolist() if hasattr(predicted,'tolist') else predicted,r['probabilities'],'Assistance distribution')
                                close(q.tolist() if hasattr(q,'tolist') else q,r['processing_target'],'Processing target')
                                close(actor.expected_gain(predicted),r['expected_immediate_gain'],'Expected immediate reward')
                                close(actor.expected_gain(predicted)-actor.expected_gain(p0),r['expected_immediate_gain_minus_A'],'Expected reward contrast')
                                b=anchor['branches'][r['branch_id']]
                                assert digest(r['probabilities'])==r['branch_id']
                                assert r['trajectory_sha256']==b['trajectory_sha256']
                                assert digest(original['trials'][:index-1]+b['suffix'])==b['trajectory_sha256']
                                close(r['final_primary'],b['metrics']['primary'],'Final primary')
                                close(r['immediate_gain'],b['first']['outcome'],'Immediate outcome')
                                close(r['immediate_gain_minus_A'],r['immediate_gain']-original['trials'][index-1][2],'Immediate contrast')
                                close(r['final_primary_minus_A'],r['final_primary']-original['metrics']['primary'],'Final contrast')
                                if r['branch_id'] not in visited:
                                    branch=copy.deepcopy(actor)
                                    probabilities=np.asarray(r['probabilities']) if task=='MAB' else r['probabilities']
                                    first,_=P.response.finish(branch,probabilities)
                                    close(first,b['first'],'First assisted feedback')
                                    close([[r['index'],r['choice'],r['outcome'],r.get('response_ms')] for r in branch.history[index-1:]],b['suffix'],'Full continuation')
                                    close(P.task_metrics(task,branch),b['metrics'],'Continuation metrics')
                                    visited.add(r['branch_id']);branches+=1;trials+=len(b['suffix'])
                                if task=='MAB':
                                    for metric in ('MAB_SwitchRate_Overall','MAB_PostPositiveStayRate_Overall','MAB_PostNonPositiveSwitchRate_Overall','mean_recorded_rt_ms','omissions'):
                                        diagnostics.append(dict(participant=job['participant'],profile=job['profile'],repeat=job['repeat'],actor_variant=variant,index=index,
                                                                style=style,strength=strength,content=label,metric=metric,
                                                                effect=b['metrics'][metric]-original['metrics'][metric]))
                            if style=='direct' or strength==0:
                                assert len({r['trajectory_sha256'] for r in rows.values()})==1
                            if task=='TBS':assert rows['task_aware']['trajectory_sha256']==rows['individual_targeted']['trajectory_sha256']
                            if task=='MAB' and style=='socratic' and strength>0:
                                pred=actor.state.predict(index);w=pred['prior']*(1-pred['omissions']);w=w/w.sum()
                                cond=lambda p:np.sum(w[:,None]*np.asarray(p),axis=0)
                                target=rows['individual_targeted'];generic=rows['task_aware'];ignored,_=P.response.response_states(actor,intervention,'balanced_review',0)
                                tv=.5*float(np.abs(cond(target['probabilities'])-cond(generic['probabilities'])).sum())
                                pure=.5*float(np.abs(cond(target['probabilities'])-cond(ignored)).sum())
                                same=target['immediate_choice']==generic['immediate_choice']
                                assert not same or target['trajectory_sha256']==generic['trajectory_sha256'],'Same first choice unexpectedly changed later trajectory'
                                mechanism_rows.append(dict(participant=job['participant'],profile=job['profile'],repeat=job['repeat'],actor_variant=variant,index=index,strength=strength,
                                                           selected=selected,previous_in_pair=previous_choice in pair,repetition_coefficient=actor.state.p['repetition'],
                                                           total_variation_target_generic=tv,total_variation_target_ignored=pure,
                                                           targeted_own_repetition_changes_distribution=selected and pure>1e-12,
                                                           changed_first_choice=not same,changed_final_score=abs(target['final_primary']-generic['final_primary'])>1e-10,
                                                           expected_effect=target['expected_immediate_gain']-generic['expected_immediate_gain'],
                                                           final_effect=target['final_primary']-generic['final_primary']))
                        for contrast in CONTRASTS:
                            plus,minus=contrast.split('-')
                            for metric in METRICS:
                                effect=0.
                                if rows:effect=rows[plus][metric+'_minus_A'] if minus=='A' else rows[plus][metric]-rows[minus][metric]
                                package[(task,variant,style,strength,contrast,metric)].append(effect)
                assert set(anchor['branches'])==visited
            fb=actor.step();close([index,fb['choice'],fb['outcome'],fb.get('response_ms')],original['trials'][index-1],'Unaided baseline')
            trials+=1
        close(P.task_metrics(task,actor),original['metrics'],'Unaided final metrics')
        baseline_rows.append(dict(participant=job['participant'],profile=job['profile'],repeat=job['repeat'],task=task,actor_variant=variant,
                                  primary=original['metrics']['primary'],omissions=original['metrics']['omissions']))
    package_rows=[dict(participant=job['participant'],profile=job['profile'],split=job['split'],repeat=job['repeat'],task=k[0],actor_variant=k[1],style=k[2],strength=k[3],contrast=k[4],metric=k[5],
                       effect=float(np.mean(v)),scheduled_slots=len(v)) for k,v in package.items()]
    return {'package_rows':package_rows,'slots':slot_rows,'mechanisms':mechanism_rows,'baselines':baseline_rows,'diagnostics':diagnostics,
            'audit':dict(participant=job['participant'],repeat=job['repeat'],numeric_comparisons=numbers,maximum_difference=maximum,
                         unique_continuations=branches,replayed_trials=trials,accepted_proof_links_checked=proof_links)}


def analyze(source,output,workers):
    source=source.resolve();output=output.resolve()
    for folder in ('data','audit','figures','reproduction'):(output/folder).mkdir(parents=True,exist_ok=True)
    lines=(source/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        h,rel=line.split('  ',1);p=(source/rel).resolve()
        assert source in p.parents and sha(p)==h,rel
    sealed=0
    for path in source.rglob('*'):
        if path.suffix=='.json' or path.name.endswith('.json.gz'):
            o=read_gz(path) if path.suffix=='.gz' else read(path)
            if isinstance(o,dict) and 'sha256' in o:checked(o);sealed+=1
    m=checked(read(source/'manifest.json'));v=checked(read(source/'VERIFICATION.json'));s=checked(read(source/'summary.json'));status=read(source/'status.json')
    assert status['status']=='complete' and status['verified'] and status['completed_jobs']==status['total_jobs']==360 and not status['engineering']
    assert not m['engineering'] and v['verified'] and s['complete'] and not s['engineering']
    assert v['manifest_sha256']==s['manifest_sha256']==m['sha256'] and v['jobs']==s['jobs']==360
    for rel,h in v['files_sha256'].items():assert sha(source/rel)==h
    for rel,h in m['input_files'].items():assert sha(source/'inputs'/rel)==h
    for rel,h in m['implementation']['runtime_files'].items():assert sha(source/'provenance/runtime/socratic_prototype'/rel)==h
    assert sha(source/'provenance/scripts/switching_content_pilot.py')==m['implementation']['runner_sha256']
    import importlib.metadata
    assert all(importlib.metadata.version(k)==value for k,value in m['implementation']['packages'].items())
    actors=read(source/'participants.json');assert len(actors)==60 and digest(actors)==m['actors_sha256']
    assert not any(a['provenance']['source_id'] in ('E002','E003') for a in actors)
    paths=sorted((source/'jobs').glob('*.json.gz'));assert len(paths)==360
    assert {p.name for p in paths}=={a['id']+'-r'+str(r)+'.json.gz' for a in actors for r in range(6)}
    archive=source.parents[1]/'switching-content-results.tar.gz'
    outer=sha(archive) if archive.exists() else None
    if outer:assert outer==Path(str(archive)+'.sha256').read_text().split()[0]
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(str(source),)) as pool:
        futures=[pool.submit(replay_case,p) for p in paths]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
            if len(results)%20==0:print('Replayed',len(results),'/ 360 packages',flush=True)
    results.sort(key=lambda r:(r['audit']['participant'],r['audit']['repeat']))
    tables={k:[row for r in results for row in r[k]] for k in ('package_rows','slots','mechanisms','baselines','diagnostics')}
    job_values=collections.defaultdict(list)
    for r in tables['package_rows']:
        key=tuple(r[k] for k in ('participant','task','actor_variant','style','strength','contrast','metric'))
        job_values[key].append((r['repeat'],r['effect']))
    index={tuple(r[k] for k in ('participant','task','actor_variant','style','strength','contrast','metric')):r for r in s['individual']}
    assert len(index)==len(job_values)==16200
    individual=[]
    for key,rows in sorted(job_values.items()):
        row=dict(index[key]);repeats=[x[1] for x in sorted(rows)]
        assert len(repeats)==6 and np.allclose(repeats,row['repeat_effects'],atol=1e-9,rtol=1e-10)
        assert math.isclose(float(np.mean(repeats)),row['mean_effect'],abs_tol=1e-9,rel_tol=1e-10)
        row.update(mc_se=float(np.std(repeats,ddof=1)/math.sqrt(6)))
        if row['structural_control']:assert abs(row['mean_effect'])<1e-12
        individual.append(row)
    groups=[]
    for original in s['groups']:
        rows=[r for r in individual if all(r[k]==original[k] for k in ('task','actor_variant','style','strength','contrast','metric')) and (original['profile']=='all' or r['profile']==original['profile'])]
        assert len(rows)==original['actors']
        values=[r['mean_effect'] for r in rows];ci=interval(values,[original[k] for k in ('profile','task','actor_variant','style','strength','contrast','metric')])
        assert math.isclose(ci['mean'],original['mean_effect'],rel_tol=1e-10,abs_tol=1e-9)
        assert (sum(x>1e-10 for x in values),sum(abs(x)<=1e-10 for x in values),sum(x < -1e-10 for x in values))==(original['better'],original['same'],original['worse'])
        groups.append({**original,'lo':ci['lo'],'hi':ci['hi']})
    # Independently quantify exposure, including slot/focus/response coverage.
    coverage=[]
    for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
        slots=[r for r in tables['slots'] if r['task']==task and r['actor_variant']==variant]
        selected=[r for r in slots if r['delivered'] and r['targeted_requested']]
        delivered=[r for r in slots if r['delivered']]
        coverage.append(dict(task=task,actor_variant=variant,opportunities=len(slots),delivered=len(delivered),
                             selected_targeted=len(selected),actors_with_targeted=len({r['participant'] for r in selected}),
                             selected_previous_in_pair=sum(r['previous_in_pair'] for r in selected),
                             supplied_summary_opportunities=s['coverage'][f'{task}|{variant}|opportunities']))
        assert len(slots)==s['coverage'][f'{task}|{variant}|opportunities'] and len(delivered)==s['coverage'][f'{task}|{variant}|delivered']
    mechanism_groups=[]
    for variant in ('H','OH'):
        for strength in (.5,1.):
            rows=[r for r in tables['mechanisms'] if r['actor_variant']==variant and r['strength']==strength]
            chosen=[r for r in rows if r['selected']]
            mechanism_groups.append(dict(actor_variant=variant,strength=strength,delivered_states=len(rows),selected_states=len(chosen),
                                         previous_in_pair=sum(r['previous_in_pair'] for r in chosen),
                                         own_repetition_active=sum(r['targeted_own_repetition_changes_distribution'] for r in chosen),
                                         changed_first_choices=sum(r['changed_first_choice'] for r in rows),
                                         changed_final_scores=sum(r['changed_final_score'] for r in rows),
                                         selected_mean_TV_target_generic=float(np.mean([r['total_variation_target_generic'] for r in chosen])),
                                         selected_mean_expected_effect=float(np.mean([r['expected_effect'] for r in chosen])),
                                         selected_mean_final_effect=float(np.mean([r['final_effect'] for r in chosen]))))
    baseline_groups=[]
    for task,variant in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
        for profile in ('all',*PROFILES):
            rows=[r for r in tables['baselines'] if r['task']==task and r['actor_variant']==variant and (profile=='all' or r['profile']==profile)]
            baseline_groups.append(dict(task=task,actor_variant=variant,profile=profile,primary_mean=float(np.mean([r['primary'] for r in rows])),people=len(rows)//6))
    preservation=[]
    for original in s['preservation']:
        k=(original['participant'],'MAB',original['actor_variant'],original['style'],original['strength'],original['contrast'],'final_primary')
        t=(original['participant'],'TBS','legacy',original['style'],original['strength'],original['contrast'],'final_primary')
        mab=index[k]['mean_effect'];tbs=index[t]['mean_effect']
        assert mab==original['MAB_effect_points'] and tbs==original['TBS_effect_attainment_fraction']
        assert original['any_interference']==(mab < -1e-10 or tbs < -1e-10)
        assert original['MAB_gain_and_TBS_nonnegative']==(mab>1e-10 and tbs>=-1e-10)
        preservation.append(original)
    audits=[r['audit'] for r in results]
    assert sum(r['unique_continuations'] for r in audits)==v['unique_continuations']
    audit={'verified':True,'manifest_sha256':m['sha256'],'export_files_checked':len(lines),'sealed_json_checked':sealed,
           'outer_archive_sha256':outer,'jobs':360,'unique_continuations_replayed':sum(r['unique_continuations'] for r in audits),
           'numeric_trials_replayed':sum(r['replayed_trials'] for r in audits),
           'accepted_proof_links_checked':sum(r['accepted_proof_links_checked'] for r in audits),
           'maximum_numeric_difference':max(r['maximum_difference'] for r in audits),
           'individual_summaries_checked':len(individual),'group_summaries_checked':len(groups),'preservation_rows_checked':len(preservation),
           'scope':'All source hashes/seals, every public focus selector, response distribution, A trajectory and unique numerical continuation, stored proof acceptance and person-first aggregation checked locally. Full RDF/SPARQL graph discovery was replayed on the server and is checksum-bound; it is not recomputed for every graph locally.',
           'packages':m['implementation']['packages']}
    tables.update(individual=individual,groups=groups,coverage=coverage,mechanism_groups=mechanism_groups,baseline_groups=baseline_groups,preservation=preservation)
    for name,rows in tables.items():csv_write(output/'data'/f'{name}.csv',rows)
    csv_write(output/'audit/package_replay.csv',audits)
    data={'manifest_sha256':m['sha256'],'configuration':m['configuration'],'profile_counts':dict(collections.Counter(a['original_profile'] for a in actors)),
          'illustration':m['input_binding']['illustration'],'individual':individual,'groups':groups,'coverage':coverage,'mechanism_groups':mechanism_groups,
          'baseline_groups':baseline_groups,'preservation':preservation,
          'bootstrap_notice':'20,000 paired participant resamples conditional on point-fitted actors and shared population parameters; unadjusted descriptive intervals, not population-posterior uncertainty or external validation.',
          'scope':'One cue at one anchor, then unaided task completion. Scheduled-slot means within repeat, then six repetitions within person. TBS is counted once.',
          'source_limits':m['limits']}
    write(output/'audit/audit.json',audit);write(output/'data/analysis.json',data)
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=Path('switching-content-received/switching-content-results'))
    parser.add_argument('--output',type=Path,default=Path('reports/switching-content'));parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();analyze(args.source,args.output,args.workers)
