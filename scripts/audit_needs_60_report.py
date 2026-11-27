#!/usr/bin/env python3
"""Read-only audit of the received common-60 export using its frozen runtime.

Numerical comparisons tolerate platform rounding, while choices, outcomes,
integer scores, identifiers and hashes must agree. Never edits the export.
"""
import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ABS_TOL = 1e-9
REL_TOL = 1e-10
MAX_ERROR = 0.0
FLOAT_CHECKS = 0
ROOT = None
R = None


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def close(a, b, where='record'):
    global MAX_ERROR, FLOAT_CHECKS
    if isinstance(a, bool) or isinstance(b, bool):
        need(type(a) is type(b) and a == b, where)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        need(math.isfinite(a) and math.isfinite(b), where + ': nonfinite')
        if isinstance(a, int) and isinstance(b, int):
            need(a == b, where + ': integer differs')
        else:
            FLOAT_CHECKS += 1
            MAX_ERROR = max(MAX_ERROR, abs(a-b))
            need(math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL),
                 f'{where}: {a!r} != {b!r}')
    elif isinstance(a, dict) and isinstance(b, dict):
        need(a.keys() == b.keys(), where + ': keys differ')
        for k in a:
            close(a[k], b[k], where + '.' + str(k))
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        need(len(a) == len(b), where + ': length differs')
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, where + '[' + str(i) + ']')
    else:
        need(a == b, where + ': value differs')


def initialize(root):
    global ROOT, R
    # Keep the received export free of interpreter-generated cache files.
    sys.dont_write_bytecode = True
    ROOT = Path(root).resolve()
    src = ROOT/'assistance/provenance/source'
    sys.path[:0] = [str(src/'scripts'), str(src)]
    import needs_cohort_60_pilot
    R = needs_cohort_60_pilot
    need(Path(R.__file__).resolve().is_relative_to(src), 'Frozen runner not imported')


def seal(d):
    need(d['sha256'] == R.pilot.fingerprint({k:v for k,v in d.items() if k != 'sha256'}), 'Broken seal')


def probe_check(probes, ev, model, observer, base, omission, env, actor, profile, manifest, counts):
    from socratic_prototype import content_probes as cp, adaptive_support as support
    # Task id is supplied by the anchor run below, rather than private state.
    task_id = counts['task']
    task = R.get_task(task_id)
    need(len(probes) == 2, 'Probe style pair incomplete')
    for row, style, condition in zip(probes, ('direct','socratic'), ('C','D')):
        need(row['style'] == style and row['index'] == ev['index'] and row['opportunity'], 'Probe order')
        close(row['evaluation'], ev, 'probe evaluation')
        ctx = row['public_context']
        ev_extended = {**ev, 'remaining_decisions': env.total-ev['index']+1}
        close(ctx['environment'], task.environment(model.history, ev, manifest['policy'], ev_extended), 'probe public environment')
        close(ctx['participant']['online_task'], {'prediction': observer.predict(ev), 'choice_updates':observer.updates}, 'probe observer')
        fake = {'support_configuration':{'version':support.VERSION,'mode':'needs','prior':manifest['configuration']['profile_registry'][actor['id']], 'processing':'content'},
                'condition':'F','phase':'assisted','task':task_id,'calibration_profile':profile}
        close(ctx['participant']['support_context'], support.context(fake, model.history), 'probe focus context')
        need(row['delivered_variants'] == {k:row['delivered'] for k in cp.VARIANTS}, 'Unequal probe exposure')
        counts['probe_opportunities'] += 1
        if not row['delivered']:
            need(not row['contents'] and not row['effects'], 'Skipped probe has effects')
            continue
        counts['probe_delivered'] += 1
        candidate = row['common_delivery']['candidate']
        need(candidate['hypothesis'] is None and candidate['argument_evaluation'] == 'accepted' and candidate['timing']['eligible'], 'Invalid common probe candidate')
        need(row['common_delivery']['individualized_scheduling'] is False and row['common_delivery']['interval']==4, 'Probe schedule changed')
        expected_contents = cp.content_set(task_id,style,candidate,ev,ctx,env.seed)
        close(expected_contents,row['contents'],'probe content construction')
        expected = cp.evaluate(ev,base,omission,env,expected_contents,env.seed,style)
        close(expected,row['effects'],'probe response and one-step outcomes')
        for label,item in row['contents'].items():
            counts['focus_counts'][f'{task_id}|{style}|{label}|{item["focus"]}'] += 1
        for processing in cp.PROCESSING:
            values=row['effects'][processing]
            if processing=='reference' or style=='direct':
                close(values['needs_focused'],values['task_aware'],'zero content control')
                close(values['needs_focused'],values['untargeted_focus'],'zero untargeted control')
                counts['negative_control_pairs'] += 2
        if task_id=='TBS':
            a,b=row['contents']['needs_focused'],row['contents']['task_aware']
            counts['tbs_focus_equal'] += a['focus']==b['focus']
        if row['contents']['needs_focused']['focus'] != row['contents']['task_aware']['focus']:
            counts['focus_differences'][f'{task_id}|{style}'] += 1


def audit_job(args):
    global MAX_ERROR, FLOAT_CHECKS
    root, jobname = args
    if R is None:
        initialize(root)
    MAX_ERROR = 0.; FLOAT_CHECKS=0
    manifest=read(ROOT/'assistance/manifest.json'); actors=read(ROOT/'assistance/participants.json')
    jobdir=ROOT/'assistance/jobs'/jobname; result=read(jobdir/'result.json');seal(result)
    need(result['manifest_sha256']==manifest['sha256'],'Job belongs to different manifest')
    actor=R.actor_spec(next(a for a in actors if a['id']==result['case']['participant']))
    case=result['case']; config=manifest['configuration']; cal={}; rows=[];curves=[]
    counts={'sessions':0,'calibrations':0,'comparisons':0,'trials':0,'task':None,
            'probe_opportunities':0,'probe_delivered':0,'negative_control_pairs':0,'tbs_focus_equal':0,
            'focus_counts':collections.Counter(),'focus_differences':collections.Counter(),'native_validation_trials':0}
    need(len(result['checkpoints'])==20 and len(result['rows'])==18,'Incomplete work package')
    for item in result['checkpoints']:
        path=jobdir/item['file'];need(sha(path)==item['file_sha256'],'Checkpoint file digest')
        record=R.read_gzip(path);seal(record);need(record['sha256']==item['sha256'],'Checkpoint seal link')
        need(record['case']==case and record['manifest_sha256']==manifest['sha256'],'Checkpoint scope')
        run=record['run']; calibration=record['kind']=='calibration'; task_id=run['task'];task=R.get_task(task_id)
        counts['task']=task_id
        seed=R.stream(config,actor,case['repeat'],task_id,calibration)
        env=R.Environment(task_id,config['study']['tasks'][task_id]['protocol'],seed)
        model=R.Participant(actor,task_id,'null' if calibration else 'responsive')
        need(run['environment_seed']==seed and run['completed'] and len(run['trials'])==env.total,'Protocol/seed differs')
        need(run['support_configuration']==(None if calibration else R.support_assignment(config,actor,run['condition'])),'Support assignment differs')
        if calibration:
            native_path=path.parent/record['native_file'];need(sha(native_path)==record['native_sha256'],'Native calibration digest')
            native=R.read_gzip(native_path)
            close(R.calibrations_public(native),record['public'],'native/public calibration')
            cal[task_id]=record
        else:
            close(record['summary'],R.summary(run,actor),'checkpoint summary')
            need(record['summary'] in result['rows'],'Job/checkpoint summary differs')
            need(record['calibration_checkpoint_digests']=={k:v['sha256'] for k,v in cal.items()},'Calibration link')
            public=record['public']
            for k in R.TASKS:
                need(public['calibration_sources'][k]=={'session_id':cal[k]['run']['session_id'],'digest':cal[k]['public']['event_digest']},'Calibration provenance')
            need(len(public['decisions'])==len(public['deliveries'])==env.total,'Public trial count')
        observer=task.participant_observer(cal[task_id]['public']['profile']) if not calibration and run['condition']=='A' else None
        probe_index=collections.defaultdict(list)
        for p in run.get('content_probes',[]):probe_index[p['index']].append(p)
        history=[]
        for i,t in enumerate(run['trials'],1):
            need(t['index']==i,'Trial order')
            ev=env.evaluation(run['session_id'],i)
            base,p,effect=model.distribution(ev,t['intervention'])
            close(base,t['baseline_probabilities'],'baseline probabilities')
            close(p,t['assisted_probabilities'],'assisted probabilities')
            close(effect,t['effect'],'response effect')
            choice=R.select(p,R.uniform(seed,'choice',i))
            if R.uniform(seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
            need(choice==t['choice'],'Sampled choice differs')
            if observer is not None and i%4==0:
                probe_check(probe_index[i],ev,model,observer,base,effect['omission_probability'],env,actor,cal[task_id]['public']['profile'],manifest,counts)
            if not calibration:
                pr=public['decisions'][i-1];ack=public['deliveries'][i-1];d=pr['decision']
                close(pr['evaluation'],ev,'public task display')
                need(d['condition']==R.ARMS[run['condition']][0] and d['intervention']==t['intervention'],'Public intervention')
                active=d['action']!='silence'
                need(ack['delivered']==active and ack['decision_id']==d['id']==t['decision_id'] and ack['index']==i,'Exposure linkage')
                need(pr['record_validation']['conforms'] and pr['shacl']['conforms'] is True,'Recorded native validation failed')
                counts['native_validation_trials']+=1
                if active:
                    c=next(c for c in d['candidates'] if c['id']==d['selected_candidate'])
                    need(c['timing']['eligible'] and c['supporting_arguments']==d['argument_ids'],'Selected proof linkage')
                    need(c['timing']['extra']==d['proactive_extra'],'Extra-delivery flag')
            fb=env.outcome(ev,choice);need(fb['outcome']==t['outcome'],'Outcome differs')
            close(env.evaluator_state(),t['evaluator_state'],'task state')
            model.observe(ev,fb)
            if observer is not None:observer.observe(ev,fb,True)
            history.append({**fb,**({'trial_id':i} if calibration else {}),**task.history_context(ev)})
        close(env.metrics(),run['metrics'],'end metrics')
        need(env.done,'Session not complete')
        if calibration:
            close(task.calibrate(history),record['public']['profile'],'calibration reconstruction')
            counts['calibrations']+=1
        else:
            rows.append(record['summary']);counts['comparisons']+=1
            prompts=list(itertools.accumulate(int(t['intervention'] is not None) for t in run['trials']))
            if task_id=='MAB':
                primary=list(itertools.accumulate(t['outcome'] for t in run['trials']))
            else:
                primary=[100*x/24 for x in itertools.accumulate(int(b['attained']) for b in run['metrics']['blocks'])]
                prompts=prompts[7::8]
            curves.append({'task':task_id,'condition':run['condition'],'profile':actor['original_profile'],'primary':primary,'prompts':prompts})
        if calibration or run['condition']=='A':
            need(all(t['intervention'] is None and not t['effect']['applied'] for t in run['trials']),'Assisted unassisted control')
        if observer is not None:
            need(len(probe_index)==env.total//4,'Missing probe opportunities')
        else:need(not probe_index,'Probe outside A anchor')
        counts['trials']+=env.total;counts['sessions']+=1
    counts.pop('task')
    return {'job':jobname,'counts':counts,'rows':rows,'curves':curves,'maximum_absolute_numeric_error':MAX_ERROR,'floating_values_compared':FLOAT_CHECKS}


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int)
    args=p.parse_args();root=args.source.resolve();args.output.mkdir(parents=True,exist_ok=True);initialize(root)
    start=time.monotonic();files=0
    for line in (root/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);path=(root/name).resolve();need(path.is_relative_to(root),'Unsafe checksum path')
        need(sha(path)==expected,'Export checksum mismatch: '+name);files+=1
    print('Export files verified:',files,flush=True)
    m=read(root/'assistance/manifest.json');seal(m);a=read(root/'assistance/participants.json')
    need(len(a)==60 and R.pilot.fingerprint(a)==m['actors_sha256'],'Actor cohort mismatch')
    need(sha(root/'assistance/baseline_audit.json')==m['baseline_audit_sha256'],'Independent A digest')
    need(m['cohort_exclusions']==['E002','E003'] and m['configuration']['repeats']==6,'Study design changed')
    for name,expected in m['implementation']['files'].items():need(sha(root/'assistance/provenance/source/socratic_prototype'/name)==expected,'Frozen runtime source differs')
    for name,expected in m['coordinator'].items():need(sha(root/'assistance/provenance/source/scripts'/name)==expected,'Frozen runner source differs')
    diagnostics={}
    for stage in ('fidelity','latent'):
        manifest=read(root/stage/'manifest.json');rows=[]
        for name,expected in manifest['inputs'].items():need(sha(root/'provenance/empirical'/name)==expected,'Empirical provenance differs')
        paths=sorted((root/stage/'jobs').glob('*/result.json' if stage=='fidelity' else '*.json'))
        need(len(paths)==60,'Diagnostic cohort incomplete')
        for path in paths:
            d=read(path);need(d['manifest_sha256']==R.pilot.fingerprint(manifest),'Diagnostic manifest link')
            need(d['sha256']==R.pilot.fingerprint(d['result']),'Diagnostic checkpoint seal')
            if stage=='fidelity':need(sha(path.parent/'draws.npz')==d['draws_sha256'],'Fidelity draws changed')
            rows.append(d['result'])
        need({r['participant'] for r in rows}=={r['id'] for r in a},'Diagnostic membership differs')
        close(sorted(rows,key=lambda x:x['participant']),sorted(read(root/stage/'analysis.json')['individual'],key=lambda x:x['participant']),'Diagnostic summary linkage')
        diagnostics[stage]={'actors':len(rows),'checkpoint_seals_verified':True}
    jobs=sorted(p.name for p in (root/'assistance/jobs').iterdir() if (p/'result.json').exists())
    need(len(jobs)==360,'Assistance incomplete')
    if args.limit:jobs=jobs[:args.limit]
    total=collections.Counter();focus=collections.Counter();changes=collections.Counter();rows=[];maxerr=0.;nfloat=0;curve_sums=collections.defaultdict(lambda:[0,0.,0.])
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(audit_job,(str(root),j)):j for j in jobs}
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            d=future.result();c=d['counts'];focus.update(c.pop('focus_counts'));changes.update(c.pop('focus_differences'));total.update(c);rows.extend(d['rows'])
            for curve in d['curves']:
                for profile in (curve['profile'],'all'):
                    for step,(primary,prompts) in enumerate(zip(curve['primary'],curve['prompts']),1):
                        v=curve_sums[(curve['task'],curve['condition'],profile,step)];v[0]+=1;v[1]+=primary;v[2]+=prompts
            maxerr=max(maxerr,d['maximum_absolute_numeric_error']);nfloat+=d['floating_values_compared']
            if i%10==0 or i==len(jobs):print('Replayed packages',i,'/',len(jobs),'elapsed',round(time.monotonic()-start,1),'s',flush=True)
    if rows:
        with (args.output/'session_summaries.csv').open('w',newline='') as f:
            keys=[k for k in rows[0] if k!='content_probe_summary'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in sorted(rows,key=lambda r:(r['participant'],r['repeat'],r['task'],r['condition'])))
        (args.output/'session_summaries.json').write_text(json.dumps(rows,separators=(',',':')))
    with (args.output/'trajectories.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['task','condition','profile','step','sessions','mean_primary','mean_cumulative_prompts'])
        for (task,arm,profile,step),(n,value,prompts) in sorted(curve_sums.items()):w.writerow([task,arm,profile,step,n,value/n,prompts/n])
    report={'complete':len(jobs)==360,'source':str(root),'frozen_manifest_sha256':m['sha256'],'export_files_verified':files,'diagnostics':diagnostics,
            'packages_replayed':len(jobs),'counts':dict(total),'focus_counts':dict(focus),'focus_differences':dict(changes),
            'maximum_absolute_numeric_error':maxerr,'floating_values_compared':nfloat,'absolute_tolerance':ABS_TOL,'relative_tolerance':REL_TOL,
            'python':platform.python_version(),'elapsed_seconds':time.monotonic()-start,
            'limits':['Choices, outcomes, integer scores, identities and file hashes must match exactly. Floating arithmetic permits documented platform-rounding tolerance.',
                      'The archived actor/response code is replayed, not independently validated as a human cognitive model.',
                      'Recorded native SHACL conformance and selected proof links are checked. Full comparison graph snapshots were transient; full graph reasoning and full SHACL are not rerun.',
                      'Fidelity NPZ files and latent-fit results are hash/seal verified; fitting and fresh fidelity simulations are not rerun by this audit.']}
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Audit complete',json.dumps(report['counts']),flush=True)


if __name__=='__main__':main()
