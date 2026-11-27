#!/usr/bin/env python3
"""Stream and independently replay the frozen TBS follow-up for the report.

Reads both exports without modifying them. Uses their archived runtime; keeps
only per-package sufficient statistics in memory, rather than all graph frames.
"""
import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

P = None
MANIFEST = None
ACTORS = None
SOURCE = None
ERROR = 0.0
FLOATS = 0
STRATA = ('all_positions','remaining_5','remaining_3','remaining_2','remaining_1','target_gap_selected')


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def need(ok, message):
    if not ok: raise AssertionError(message)


def close(a,b,where='record'):
    global ERROR,FLOATS
    if isinstance(a,bool) or isinstance(b,bool): need(type(a) is type(b) and a==b,where)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        need(math.isfinite(a) and math.isfinite(b),where+' nonfinite')
        if isinstance(a,int) and isinstance(b,int): need(a==b,where+' integer')
        else:
            FLOATS+=1;ERROR=max(ERROR,abs(a-b))
            need(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),where+' numeric')
    elif isinstance(a,dict) and isinstance(b,dict):
        need(a.keys()==b.keys(),where+' keys')
        for k in a: close(a[k],b[k],where+'.'+str(k))
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        need(len(a)==len(b),where+' length')
        for x,y in zip(a,b): close(x,y,where)
    else: need(a==b,where)


def init(root,source):
    global P,MANIFEST,ACTORS,SOURCE
    root=Path(root);SOURCE=Path(source)
    sys.path.insert(0,str(root/'provenance'))
    import tbs_content_coverage_pilot as pilot
    P=pilot;P.close=close
    MANIFEST=P.verify_seal(read(root/'manifest.json'))
    need(sha(root/'provenance/tbs_content_coverage_pilot.py')==MANIFEST['runner_sha256'],'Frozen coordinator digest')
    P.runtime(root/'provenance/frozen_runtime')
    need(P.R.pilot.implementation()['files']==MANIFEST['implementation']['files'],'Frozen runtime source')
    ACTORS=read(root/'participants.json')
    need(P.fingerprint(ACTORS)==MANIFEST['actors_sha256'],'Actors digest')


def content_semantics(contents):
    """Fresh native sessions have different graph/trial identifiers."""
    result={}
    for label,value in contents.items():
        intervention=value['intervention']
        result[label]={'message':value['message'],'focus':value['focus'],
            'intervention':{k:intervention[k] for k in ('version','task','style','personalised','issue','focus','limits')},
            'recommendation':None if intervention['recommendation'] is None else {k:v for k,v in intervention['recommendation'].items() if k!='argument_id'},
            'needs_support':{k:v for k,v in intervention['needs_support'].items() if k!='evidence'}}
    return result


def audit_job(path):
    global ERROR,FLOATS
    ERROR=0.;FLOATS=0
    path=Path(path);r=P.verify_seal(P.read_gz(path));m=MANIFEST
    need(not r['preflight'] and r['manifest_sha256']==m['sha256'],'Scientific result scope')
    job=next(j for j in m['jobs'] if j['id']==path.parent.name)
    close(job,r['job'],'Bound job')
    actor=next(a for a in ACTORS if a['id']==job['participant'])
    need((actor['original_profile'],actor['provenance']['split'])==(r['profile'],r['split']),'Actor strata')
    source_path=SOURCE/job['anchor']
    need(sha(source_path)==r['source_anchor_sha256']==m['source_files'][job['anchor']],'Original A checkpoint identity')
    source=P.verify_seal(P.read_gz(source_path))['run']
    for task,paths in job['calibrations'].items():
        compact=SOURCE/paths['compact']
        need(sha(compact)==m['source_files'][paths['compact']],'Original calibration digest')
        rec=P.verify_seal(P.read_gz(compact))
        close(rec['public'],r['calibration_public'][task],'Original calibration public context')
    from socratic_prototype import adaptive_support as support
    from socratic_prototype.intervention_policy import candidates
    from socratic_prototype.argumentation.validation import validate_analysis
    env=P.R.Environment('TBS','full',r['environment_seed'])
    need(r['environment_seed']==source['environment_seed'],'Original A random streams')
    model=P.R.Participant(actor,'TBS','null');profile=r['calibration_public']['TBS']['profile']
    observer=P.R.get_task('TBS').participant_observer(profile)
    session={'task':'TBS','condition':'A','phase':'assisted','policy':m['policy'],
             'calibration_sources':{'TBS':{'profile':profile}},'calibration_profile':None,'support_configuration':None}
    index={(row['index'],row['style']):row for row in r['probes']}
    need(len(index)==len(r['probes'])==192 and len(r['anchor_trials'])==192,'Complete TBS anchor and opportunities')
    old={(row['index'],row['style']):row for row in source['content_probes']}
    accum=collections.defaultdict(list);coverage=collections.Counter();directions=collections.Counter()
    focus_rows=[];zero_pairs=0;old_checks=0;changed_q=0;delivered=0;gap_labels=0
    for t,original in zip(r['anchor_trials'],source['trials']):
        ev=env.evaluation(r['session_id'],t['evaluation']['index']);close(ev,t['evaluation'],'Anchor display')
        baseline,probs,effect=model.distribution(ev,None)
        close(baseline,t['base'],'Unaided distribution');close(baseline,original['baseline_probabilities'],'Original A distribution')
        close(effect['omission_probability'],t['omission_probability'],'Omission')
        choice=P.R.select(probs,P.R.uniform(env.seed,'choice',ev['index']))
        if P.R.uniform(env.seed,'omission',ev['index'])<effect['omission_probability']:choice='NO_RESPONSE'
        need(choice==t['choice']==original['choice'],'Original A choice')
        for style,condition in zip(P.STYLES,('C','D')):
            if ev['remaining'] not in P.REMAINING: continue
            row=index[(ev['index'],style)];snap=row['anchor_snapshot'];shared=P.common_snapshot(snap)
            close(row['graph'],snap['graph_argumentation'],'Graph projection')
            need(validate_analysis(row['graph'])['conforms'],'Graph label/proof validation')
            close(snap['environment'],P.R.get_task('TBS').environment(model.history,ev,m['policy'],{**ev,'remaining_decisions':193-ev['index']}),'Public task model')
            ctx={'environment':snap['environment'],'participant':{
                'support_context':support.context({**session,'condition':'F','calibration_profile':profile,
                    'support_configuration':{'version':support.VERSION,'mode':'needs','prior':m['profile_registry'][actor['id']],'processing':'content'}},model.history),
                'online_task':{'prediction':observer.predict(ev),'choice_updates':observer.updates}}}
            close(ctx,row['public_context'],'Public focus inputs')
            options=candidates({**session,'condition':condition},ev,shared)
            c=next((c for c in options if c['hypothesis'] is None and c['argument_evaluation']=='accepted' and c['timing']['eligible']),None)
            close(c,row['common_delivery']['candidate'],'Common candidate')
            need(row['delivered']==(c is not None) and row['delivered_variants']=={k:row['delivered'] for k in P.VARIANTS},'Matched exposure')
            need(row['common_delivery']['periodic_filter_interval']==1 and not row['common_delivery']['individualized_scheduling'],'Common schedule')
            if c:
                delivered+=1
                contents=P.CP.content_set('TBS',style,c,ev,ctx,env.seed);close(contents,row['contents'],'Selected content')
                effects=P.evaluate(ev,baseline,effect['omission_probability'],env,contents,env.seed,style,actor,model.history)
                close(effects,row['effects'],'Immediate and block-rollout replay')
                qdiff=any(abs(effects['shared_content']['needs_focused']['probabilities'][a]-effects['shared_content']['task_aware']['probabilities'][a])>1e-12 for a in baseline)
                changed_q+=bool(qdiff)
                gap=contents['needs_focused']['focus']=='target_gap';gap_labels+=gap
                focus_rows.append({'participant':actor['id'],'profile':r['profile'],'repeat':job['repeat'],'style':style,'remaining':ev['remaining'],
                                   'needs_focus':contents['needs_focused']['focus'],'task_aware_focus':contents['task_aware']['focus'],
                                   'untargeted_focus':contents['untargeted_focus']['focus'],'different_choice_distribution':qdiff})
                strata=['all_positions','remaining_'+str(ev['remaining'])]+(['target_gap_selected'] if gap else [])
                for processing in P.PROCESSING:
                    for comp in ('task_aware','untargeted_focus'):
                        if processing=='reference' or style=='direct':
                            close(effects[processing]['needs_focused'],effects[processing][comp],'Zero control');zero_pairs+=1
                        for metric in P.METRICS:
                            x,y=(effects[processing][label][metric] for label in ('needs_focused',comp))
                            need((x is None)==(y is None),'Outcome availability parity')
                            need((x is None)==(metric=='final_target_probability' and ev['remaining']!=1),'Final-only probability missingness')
                            if x is None: continue
                            scale=100 if metric in ('final_target_probability','block_attained_after_single_prompt') else 1
                            delta=scale*(x-y)
                            for stratum in strata:
                                key=(style,processing,'needs_focused-'+comp,stratum,metric)
                                accum[key].append(delta)
                                directions[key+('better' if delta>0 else 'worse' if delta<0 else 'same',)]+=1
            else:need(not row['contents'] and not row['effects'],'Skipped probe has no effects')
            if (ev['index'],style) in old:
                prior=old[(ev['index'],style)];need(prior['delivered']==row['delivered'],'Original-position exposure')
                if c:
                    close(content_semantics(prior['contents']),content_semantics(row['contents']),'Original-position semantic content')
                    for processing in P.PROCESSING:
                        for label in P.VARIANTS:
                            expected=prior['effects'][processing][label]
                            close(expected,{k:row['effects'][processing][label][k] for k in expected},'Original-position immediate effects')
                old_checks+=1
        fb=env.outcome(ev,choice);need(fb['outcome']==t['outcome']==original['outcome'],'Original A outcome')
        model.observe(ev,fb);observer.observe(ev,fb,True)
    need(env.done and old_checks==96,'Complete protocol / original-position checks')
    close(env.metrics(),r['anchor_metrics'],'A task score');close(env.metrics(),source['metrics'],'Original A task score')
    close(P.coverage(r['probes']),r['coverage'],'Coverage aggregate')
    rows=[]
    for key,values in accum.items():
        row=dict(zip(('style','processing','contrast','stratum','metric'),key))
        row.update(participant=actor['id'],profile=r['profile'],split=r['split'],repeat=job['repeat'],
                   evaluated_states=len(values),effect_sum=math.fsum(values),mean_effect=mean(values),
                   **{label:directions[key+(label,)] for label in ('better','same','worse')})
        rows.append(row)
    return {'job_id':job['id'],'participant':actor['id'],'profile':r['profile'],'repeat':job['repeat'],
            'coverage':r['coverage'],'aggregate_rows':rows,'focus_rows':focus_rows,
            'anchor_outcome':{'participant':actor['id'],'repeat':job['repeat'],**env.metrics()},
            'checks':{'anchor_trials':192,'probe_rows':192,'delivered':delivered,'zero_control_pairs':zero_pairs,
                      'original_position_checks':old_checks,'distinct_q':changed_q,'gap_selections':gap_labels,
                      'floating_comparisons':FLOATS,'max_numeric_error':ERROR}}


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--previous-source',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.source.resolve();previous=args.previous_source.resolve();out=args.report.resolve()
    start=time.monotonic();audit_dir=out/'audit';audit_dir.mkdir(exist_ok=True);data_dir=out/'data'
    checksums=(root/'SHA256SUMS').read_text().splitlines()
    expected_files=set()
    for line in checksums:
        h,name=line.split('  ',1);p=root/name
        need(p.resolve().is_relative_to(root) and p.is_file(),'Safe export file')
        need(sha(p)==h,'Export checksum: '+name);expected_files.add(name)
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS'}
    need(actual==expected_files,'Exact export file inventory')
    init(root,previous)
    old=read(previous/'manifest.json');need(MANIFEST['source_manifest_sha256']==old['sha256'],'Common-60 source binding')
    need(P.fingerprint(read(previous/'participants.json'))==MANIFEST['actors_sha256'],'Unchanged original actors')
    gate=P.verify_seal(read(root/'preflight/coverage.json'));need(gate['ready'] and gate['manifest_sha256']==MANIFEST['sha256'],'Prelaunch coverage gate')
    P.ready(gate['coverage'])
    for jid,digest in gate['result_sha256'].items():
        need(P.verify_seal(P.read_gz(root/'preflight/jobs'/jid/'result.json.gz'))['sha256']==digest,'Preflight seal')
    paths=sorted((root/'jobs').glob('*/result.json.gz'))
    need(len(paths)==360 and {p.parent.name for p in paths}=={j['id'] for j in MANIFEST['jobs']},'Full scientific job grid')
    print('Verified',len(checksums),'export files and frozen manifest; replaying 360 packages.',flush=True)
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(str(root),str(previous))) as pool:
        futures={pool.submit(audit_job,str(path)):path.parent.name for path in paths}
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
            if len(results)%10==0:print('Replayed',len(results),'/ 360',flush=True)
    # Same estimand as the frozen run: pool states within actor over six repeats,
    # then average actors equally. Missing strata are never imputed as zero.
    grouped=collections.defaultdict(list)
    for result in results:
        for row in result['aggregate_rows']:
            key=tuple(row[k] for k in ('participant','style','processing','contrast','stratum','metric'))
            grouped[key].append(row)
    individual=[]
    for key,rows in sorted(grouped.items()):
        n=sum(r['evaluated_states'] for r in rows);row=dict(zip(('participant','style','processing','contrast','stratum','metric'),key))
        row.update(profile=rows[0]['profile'],split=rows[0]['split'],evaluated_states=n,
                   mean_effect=math.fsum(r['effect_sum'] for r in rows)/n,
                   matched_prompt_count_difference=0,
                   unit='conditional percentage points' if row['metric'] in ('final_target_probability','block_attained_after_single_prompt') else 'points per single-prompt branch')
        individual.append(row)
    cached=read(root/'analysis.json');ci={tuple(r[k] for k in ('participant','style','processing','contrast','stratum','metric')):r for r in cached['individual']}
    need(len(individual)==len(ci),'Complete actor summary grid')
    for row in individual:
        key=tuple(row[k] for k in ('participant','style','processing','contrast','stratum','metric'))
        close(row,ci[key],'Recomputed frozen individual summary')
    groups=[]
    keys=sorted({tuple(r[k] for k in ('style','processing','contrast','stratum','metric')) for r in individual})
    for scope in ('all','development','evaluation'):
        for profile in (*P.PROFILES,'all'):
            for key in keys:
                rows=[r for r in individual if tuple(r[k] for k in ('style','processing','contrast','stratum','metric'))==key and (profile=='all' or r['profile']==profile) and (scope=='all' or r['split']==scope)]
                if not rows:continue
                values=sorted(r['mean_effect'] for r in rows)
                row={'scope':scope,'profile':profile,**dict(zip(('style','processing','contrast','stratum','metric'),key)),
                     'actors':len(rows),'evaluated_states':sum(r['evaluated_states'] for r in rows),'mean_effect':mean(values),
                     'better':sum(v>0 for v in values),'same':sum(v==0 for v in values),'worse':sum(v<0 for v in values),'unit':rows[0]['unit'],
                     'minimum_actor_effect':values[0],'maximum_actor_effect':values[-1]}
                groups.append(row)
    gi={tuple(r[k] for k in ('profile','style','processing','contrast','stratum','metric')):r for r in cached['groups']}
    for row in groups:
        if row['scope']!='all':continue
        key=tuple(row[k] for k in ('profile','style','processing','contrast','stratum','metric'))
        close({k:row[k] for k in gi[key]},gi[key],'Recomputed frozen group summary')
    counts=collections.Counter();focus=collections.Counter();diff=collections.Counter();totals=collections.Counter()
    for result in results:
        counts.update(result['coverage']['counts']);focus.update(result['coverage']['needs_focus_counts']);diff.update(result['coverage']['processing_differences'])
        totals.update({k:v for k,v in result['checks'].items() if k!='max_numeric_error'})
    cov={'counts':dict(counts),'needs_focus_counts':dict(focus),'processing_differences':dict(diff)}
    close(cov,cached['coverage'],'Frozen total coverage');P.ready(cov)
    audit={'verified':True,'manifest_sha256':MANIFEST['sha256'],'source_manifest_sha256':old['sha256'],
           'export_files_verified':len(checksums),'scientific_packages':360,'actors':60,'repetitions':6,
           'checks':dict(totals),'maximum_numeric_error':max(x['checks']['max_numeric_error'] for x in results),
           'all_original_A_anchors_reproduced':True,'all_original_position_contents_and_immediate_effects_reproduced':True,
           'all_new_distributions_and_single_prompt_rollouts_replayed':True,'all_frozen_actor_and_group_aggregates_recomputed':True,
           'prelaunch_gate_verified':True,'seconds':time.monotonic()-start,
           'limits':'Graph frames and labels validated against public state/candidate; full ontology reasoning is not regenerated. Reused A histories; sampled single-prompt block continuations, not assisted full-session outcomes or human effects.'}
    result={'manifest_sha256':MANIFEST['sha256'],'source_manifest_sha256':old['sha256'],'coverage':cov,
            'individual':individual,'groups':groups,'limits':MANIFEST['outcome_limits'],'audit':audit}
    (data_dir/'tbs_content_coverage.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('tbs_coverage_individual',individual),('tbs_coverage_groups',groups),
                      ('tbs_coverage_package_effects',[r for p in results for r in p['aggregate_rows']]),
                      ('tbs_coverage_focus_states',[r for p in results for r in p['focus_rows']])]:write_csv(data_dir/(name+'.csv'),rows)
    (audit_dir/'tbs_content_coverage_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
