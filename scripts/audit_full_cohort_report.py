#!/usr/bin/env python3
"""Audit the full-cohort VM export with its frozen runtime; no source data mutation."""
import argparse
import copy
import gzip
import hashlib
import json
import platform
import sys
import tarfile
from collections import Counter
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from audit_tbs_vm_report import read,sha,fingerprint,check,write,numeric_match,FLOAT_CHECKS
from audit_tbs_proactive_report import public_update

TASKS=('MAB','TBS');CONDITIONS=('A','C','D','E','F')
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
SPLITS=('evaluation','development','all')
CONTRASTS={'C-A':{'C':1,'A':-1},'D-A':{'D':1,'A':-1},'E-A':{'E':1,'A':-1},'F-A':{'F':1,'A':-1},
           'E-C':{'E':1,'C':-1},'F-D':{'F':1,'D':-1},'D-C':{'D':1,'C':-1},'F-E':{'F':1,'E':-1},
           'interaction':{'F':1,'D':-1,'E':-1,'C':1}}


def gzread(path):return json.loads(gzip.decompress(Path(path).read_bytes()))


def seal(value):
    check(value['sha256']==fingerprint({k:v for k,v in value.items() if k!='sha256'}),'Checkpoint/manifest seal differs')
    return value


def adaptation(task,ev,d,ctx,observer,state,profile,policy):
    from socratic_prototype.learning import summary
    from socratic_prototype.recommendations import structured
    from socratic_prototype.proactive import assess as proactive_assess,candidate_timing
    config=policy['personalisation'];distributions=observer.distributions(ev) if observer else None;weights=list(observer.weights) if observer else None
    uptake=summary([i/20 for i in range(21)],state['weights']) if observer else None
    samples=(profile.get('samples',profile.get('policy',{}).get('samples',0)) if observer and observer.transferred else 0)+(observer.updates if observer else 0)
    for c in d['candidates']:
        a=c['personalisation'];pro=a['proactive']
        if observer:
            check(a['enabled'] and a['argument_ids'],'Missing personalised scheduling provenance')
            intervention=structured(task.ID,d['condition'],c);uniform={o['id']:1/len(ev['options']) for o in ev['options']}
            target=task.assistance_target(ev,uniform,intervention);check(target is not None,'Missing processing target')
            reference=.5*sum(abs(uniform[k]-target[k]) for k in uniform)
            targets=[task.assistance_target(ev,p,intervention) for p in distributions]
            movement=summary([.5*sum(abs(p[k]-q[k]) for k in p) for p,q in zip(distributions,targets)],weights)
            enough=samples>=config['min_task_choices'];identified=state['informative']>=config['min_informative_exposures']
            relevance=min(1.,movement['interval'][1]/reference) if enough and reference>1e-12 else 1.
            redundant=enough and movement['interval'][1]<=1-config['redundancy_probability']
            low=identified and uptake['interval'][1]<=config['low_uptake_upper']
            factor=1-config['uptake_discount_limit']*(1-min(1.,uptake['interval'][1]/.5)) if identified else 1.
            expected={'task_choice_samples':samples,'task_model_sufficient':enough,'response_distance':movement,'common_response_distance':reference,
                'uptake_sufficient':identified,'uptake_mean':uptake['mean'],'uptake_interval':uptake['interval'],'relevance_factor':relevance,
                'uptake_factor':factor,'redundant':redundant,'extra_cooldown':config['low_uptake_extra_cooldown'] if low else 0}
            numeric_match(expected,{k:a[k] for k in expected},'Public observer/uptake reconstruction')
            snap={'delivery_context':ctx,'participant':{'online_task':{'choice_hypotheses':[{'probabilities':p,'weight':w} for p,w in zip(distributions,weights)]},
                  'interaction':{'reported_burden':{'requests_for_fewer':0}},'delivery_settings':config}}
            expected_pro=proactive_assess(task.ID,ev,snap,intervention,enough,{**uptake,'informative':state['informative']})
            if redundant or low:expected_pro.update(qualified=False,available=False,priority_bonus=0.)
            numeric_match(expected_pro,pro,'Need/priority reconstruction')
        else:check(not a['enabled'] and not pro['available'] and not pro['qualified'] and pro['priority_bonus']==0 and a['relevance_factor']==a['uptake_factor']==1,'Generic control acquired personalisation')
        effective=round(c['usefulness']*a['relevance_factor']*a['uptake_factor'],6)
        check(effective==c['effective_usefulness'] and c['score']==round(effective+pro['priority_bonus']-c['interruption_cost'],6),'Rounded score differs')
        numeric_match(candidate_timing(c,ev,ctx),c['timing'],'Delivery timing reconstruction')
    return distributions,weights,uptake


def replay(frozen,record,actor,config,repeat,calibration=False,profile=None):
    run=record['run'];task=frozen.get_task(run['task']);protocol=config['study']['tasks'][task.ID]['protocol']
    seed=frozen.stream(config,actor,repeat,task.ID,calibration);env=frozen.Environment(task.ID,protocol,seed)
    model=frozen.Participant(actor,task.ID,'null' if calibration else 'responsive')
    check(run['completed'] and run['environment_seed']==seed and len(run['trials'])==env.total,'Incomplete/unmatched run')
    observer=task.participant_observer(profile) if not calibration and run['condition'] in {'E','F'} else None
    state={'weights':[1/21]*21,'informative':0};deliveries=[];extras=[];candidate_count=0;bonuses=qualified=0;caps=Counter()
    if calibration:
        public=record['public'];inputs=public['inputs'];history=[]
        check(len(inputs)==env.total*2 and fingerprint(inputs)==public['inputs_sha256'] and fingerprint(public['profile'])==public['profile_sha256'],'Calibration digest differs')
    else:
        public=record['public'];check(public['policy']==frozen.POLICY and len(public['decisions'])==len(public['deliveries'])==env.total,'Public policy or count differs')
    for i,t in enumerate(run['trials'],1):
        check(t['index']==i,'Reordered trials');ev=env.evaluation(run['session_id'],i)
        if calibration:
            norm={**ev,'trial_id':i};check(inputs[2*(i-1)]==norm,'Calibration display differs')
        else:
            p=public['decisions'][i-1];d=p['decision'];ack=public['deliveries'][i-1];ctx=p['delivery_context'];block=(i-1)//8
            numeric_match(ev,p['evaluation'],'Displayed evaluation')
            check(d['condition']==run['condition'] and d['task']==task.ID and d['intervention']==t['intervention'] and d['id']==t['decision_id'],'Public/evaluator decision differs')
            active=t['intervention'] is not None
            check(active==(d['action']!='silence')==ack['delivered'] and ack['index']==i and ack['decision_id']==d['id'] and
                  ack['reading_exposure_ms']==(7000 if active else 0),'Delivery acknowledgement differs')
            check(p['record_validation']['conforms'] and p['shacl']['conforms'] is True,'Missing recorded native record/SHACL validation')
            expected_ctx={'version':'bounded-delivery-0.1','configuration':frozen.POLICY['proactive'],'assignment':{'mode':'bounded'},
                'preference':'standard','base_cooldown':4,'threshold':.38,'fixed_interval':4,'since_delivery':i-deliveries[-1] if deliveries else None,
                'delivered_count':len(deliveries),'block_deliveries':sum((x-1)//8==block for x in deliveries),'block_extras':sum((x-1)//8==block for x in extras)}
            check(ctx==expected_ctx,'History-derived delivery context differs')
            distributions,weights,uptake=adaptation(task,ev,d,ctx,observer,state,profile,frozen.POLICY);candidate_count+=len(d['candidates'])
            qualified+=any(c['personalisation']['proactive']['qualified'] for c in d['candidates'])
            if active:
                selected=next(c for c in d['candidates'] if c['id']==d['selected_candidate'])
                check(selected['timing']['eligible'] and selected['timing']['extra']==d['proactive_extra'] and d['cooldown']==selected['timing']['cooldown'] and d['argument_ids']==selected['supporting_arguments'],'Active delivery bypassed selected timing/proof')
                bonuses+=selected['personalisation']['proactive']['priority_bonus']>0;deliveries.append(i);caps[block]+=1
                if d['proactive_extra']:
                    check(task.ID=='TBS' and run['condition'] in {'E','F'},'Unexpected proactive extra')
                    extras.append(i);check(sum((x-1)//8==block for x in extras)<=1,'Extra block cap exceeded')
            else:check(not d['proactive_extra'],'Silence consumed an extra allowance')
        base,p,effect=model.distribution(ev,t['intervention']);numeric_match(base,t['baseline_probabilities'],'Actor baseline probabilities');numeric_match(p,t['assisted_probabilities'],'Actor assisted probabilities');numeric_match(effect,t['effect'],'Actor processing effect')
        choice=frozen.select(p,frozen.uniform(seed,'choice',i))
        if frozen.uniform(seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
        fb=env.outcome(ev,choice);model.observe(ev,fb)
        check(choice==t['choice'] and fb['outcome']==t['outcome'],'Discrete choice/outcome differs');numeric_match(env.evaluator_state(),t['evaluator_state'],'Evaluator state')
        if calibration:
            check(inputs[2*(i-1)+1]=={**fb,'trial_id':i},'Calibration feedback differs');history.append({**inputs[2*(i-1)+1],**task.history_context(inputs[2*(i-1)])})
        else:public_update(task,observer,state,ev,fb,t['intervention'],distributions,weights)
    numeric_match(env.metrics(),run['metrics'],'Completed metrics');check(env.done,'Unfinished environment')
    if calibration:numeric_match(task.calibrate(history),public['profile'],'Calibration posterior from public observations')
    else:check(max(caps.values(),default=0)<=(3 if task.ID=='TBS' else 2),'Block prompt ceiling exceeded')
    if calibration or run['condition']=='A':check(all(t['intervention'] is None and t['baseline_probabilities']==t['assisted_probabilities'] and not t['effect']['applied'] for t in run['trials']),'Unassisted control changed')
    return {'trial_count':env.total,'candidate_checks':candidate_count,'extra_deliveries':len(extras),'bonused_deliveries':bonuses,'qualified_trials':qualified,'schedule':deliveries}


def audit(root,output,bundle):
    root=Path(root).resolve();output=Path(output).resolve();check(not output.is_relative_to(root),'Keep derived output outside frozen inputs')
    verified_files=0
    for line in (root/'EXPORT_SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);p=(root/name).resolve();check(p.is_relative_to(root) and sha(p)==expected,'Export file differs: '+name);verified_files+=1
    m=seal(read(root/'manifest.json'));a=read(root/'analysis.json');status=read(root/'status.json');export=read(root/'EXPORT.json');analysis_hash=sha(root/'analysis.json')
    check(a['complete'] and a['execution_complete'] and not a['engineering'] and a['control_checks_passed'],'Incomplete/engineering analysis')
    check(status['status']=='complete' and not status['active_jobs'] and not status['failures'] and status['error'] is None,'Unclean completion')
    check(export['complete'] and not export['engineering'] and export['jobs']==186 and export['comparisons']==1860 and export['calibrations']==372 and export['receptiveness']==.6,'Wrong export dimensions')
    check(a['manifest_sha256']==m['sha256']==export['manifest_sha256'],'Wrong experiment identity')
    source=root/'provenance/source';sys.path[:0]=[str(source),str(source/'scripts')]
    import full_cohort_pilot as frozen
    frozen.POLICY=read(source/'socratic_prototype/policy.json')
    actors=read(root/'participants.json');check(fingerprint(actors)==m['actors_sha256'],'Frozen actor digest differs');frozen.validate_plan(m['configuration'],actors)
    check(m['policy']==frozen.POLICY and m['policy']['version']=='policy-0.8','Policy differs')
    deployed_count=0
    with tarfile.open(bundle) as packaged:
        check(json.load(packaged.extractfile('socratic_prototype/data/empirical_20261105_v2/participants.all.json'))==actors,'Actors differ from deployed full cohort')
        for name,h in m['implementation']['files'].items():
            check(sha(source/'socratic_prototype'/name)==h and hashlib.sha256(packaged.extractfile('socratic_prototype/'+name).read()).hexdigest()==h,'Runtime source differs');deployed_count+=1
        for name,h in m['coordinator'].items():
            check(sha(source/'scripts'/name)==h and hashlib.sha256(packaged.extractfile('scripts/'+name).read()).hexdigest()==h,'Coordinator source differs');deployed_count+=1
    check(m['implementation']['files']==frozen.pilot.implementation()['files'],'Replay runtime is not frozen source')
    baseline=read(root/'baseline_audit.json');check(sha(root/'baseline_audit.json')==m['baseline_audit_sha256'],'Baseline audit changed')
    expected={(r['participant'],r['repeat'],r['task']):r for r in baseline};check(len(expected)==372,'Missing independent controls')
    float_hashes=0
    for actor in actors:
        for repeat in range(3):
            for task in TASKS:
                actual=frozen.baseline_rollout(actor,m['configuration'],repeat,task);saved=expected[actor['id'],repeat,task]
                for k in ('trajectory_sha256','environment_seed','trials','omissions'):check(actual[k]==saved[k],'Independent baseline differs')
                numeric_match(actual['metrics'],saved['metrics'],'Independent baseline metrics');float_hashes+=actual['distribution_sha256']!=saved['distribution_sha256']
    print(f'{verified_files} checksummed files and {deployed_count} deployed source files verified; 372 independent controls reproduced.',flush=True)
    rows=[];jobs=[];comparison_trials=calibration_trials=candidate_checks=0;calibration_signatures=[]
    expected_cases={case['id']:(case,actor) for case,actor in frozen.pilot.jobs(m,actors)};paths=sorted((root/'jobs').glob('*/result.json'))
    check(len(paths)==186 and {p.parent.name for p in paths}==set(expected_cases),'Wrong work-package grid')
    for path in paths:
        result=seal(read(path));case,actor=expected_cases[path.parent.name];spec=frozen.actor_spec(actor)
        check(result['manifest_sha256']==m['sha256'] and result['case']==case and result['sessions_completed']==12,'Wrong committed work package')
        check([r['file'] for r in result['checkpoints']]==[str(p.relative_to(path.parent)) for _,_,_,p in frozen.checkpoint_paths(path.parent)],'Wrong checkpoint grid')
        cals={};local=[]
        for item in result['checkpoints']:
            p=path.parent/item['file'];check(sha(p)==item['file_sha256'],'Checkpoint file digest differs');record=seal(gzread(p))
            check(record['sha256']==item['sha256'] and record['manifest_sha256']==m['sha256'] and record['case']==case,'Checkpoint identity differs')
            cal=record['kind']=='calibration';run=record['run'];task=run['task'];check(run['participant']==actor['id'] and run['repeat']==case['repeat'],'Actor/repeat differs')
            stats=replay(frozen,record,spec,m['configuration'],case['repeat'],cal,None if cal else cals[task]['public']['profile'])
            if cal:
                check(sha(p.parent/record['native_file'])==record['native_sha256'],'Native calibration gzip changed')
                cals[task]=record;calibration_trials+=stats['trial_count']
                calibration_signatures.append({'participant':actor['id'],'repeat':case['repeat'],'task':task,'inputs_sha256':record['public']['inputs_sha256'],'profile_sha256':record['public']['profile_sha256']})
            else:
                check(record['calibration_checkpoint_digests']=={t:r['sha256'] for t,r in cals.items()},'Calibration checkpoint lineage differs')
                for t,r in cals.items():check(record['public']['calibration_sources'][t]=={'session_id':r['run']['session_id'],'digest':r['public']['event_digest']},'Calibration source lineage differs')
                saved=frozen.summary(run,spec);check(saved==record['summary'],'Checkpoint summary differs');local.append(saved)
                if run['condition']=='A':
                    control=expected[actor['id'],case['repeat'],task];check(saved['trajectory_sha256']==control['trajectory_sha256'],'Fresh A trajectory differs');numeric_match(run['metrics'],control['metrics'],'Fresh A metric')
                row={**saved,'primary_value':saved['primary_total'] if task=='MAB' else 100*saved['primary_total']/24,
                     'extra_deliveries':stats['extra_deliveries'],'bonused_deliveries':stats['bonused_deliveries'],'qualified_trials':stats['qualified_trials'],'schedule':stats['schedule']}
                rows.append(row);comparison_trials+=stats['trial_count'];candidate_checks+=stats['candidate_checks']
        check(local==result['rows'],'Committed rows differ');jobs.append({k:result[k] for k in ('case','elapsed_seconds','max_rss_bytes','sessions_reused')})
        if len(jobs)%12==0:print(f'Execution and public-model replay: {len(jobs)}/186 packages; {comparison_trials} comparison trials.',flush=True)
    check(len(rows)==1860 and comparison_trials==364560 and calibration_trials==72912 and len(calibration_signatures)==372,'Incomplete numerical replay')
    index={(r['participant'],r['repeat'],r['task'],r['condition']):r for r in rows}
    check(len(index)==1860 and set(index)=={(p['id'],r,t,c) for p in actors for r in range(3) for t in TASKS for c in CONDITIONS},'Wrong matched grid')
    # Verify all original summaries without using their floating means for sign labels.
    derived=[]
    for actor in actors:
        for task in TASKS:
            for contrast,weights in CONTRASTS.items():
                diffs=[sum(w*index[actor['id'],r,task,c]['primary_total'] for c,w in weights.items()) for r in range(3)]
                net=sum(diffs);effect=net/3 if task=='MAB' else 100*net/72
                source_row=next(r for r in a['individual_results'] if (r['participant'],r['task'],r['contrast'])==(actor['id'],task,contrast))
                check(source_row['net_primary_total']==net and source_row['repetition_primary_differences']==diffs,'Integer individual differences differ');numeric_match(effect,source_row['mean_effect'],'Individual mean')
                derived.append({'participant':actor['id'],'profile':actor['original_profile'],'split':actor['provenance']['split'],'task':task,'contrast':contrast,
                    'net_primary_total':net,'mean_effect':effect,'repetition_primary_differences':diffs})
    for row in a['groups']:
        selected=[r for r in derived if r['task']==row['task'] and r['contrast']==row['contrast'] and (row['scope']=='all' or r['split']==row['scope']) and (row['profile']=='all' or r['profile']==row['profile'])]
        check(len(selected)==row['participants'] and row['better']==sum(r['net_primary_total']>0 for r in selected) and row['same']==sum(r['net_primary_total']==0 for r in selected) and row['worse']==sum(r['net_primary_total']<0 for r in selected),'Group count/sign differs')
        numeric_match(mean(r['mean_effect'] for r in selected),row['mean_effect'],'Group mean')
    check(len(derived)==1116 and len(a['groups'])==270 and len(a['profile_macro_averages'])==54,'Wrong summary dimensions')
    check(sha(root/'analysis.json')==analysis_hash,'Original analysis modified')
    output.mkdir(parents=True,exist_ok=True)
    launches=[read(p) for p in sorted(root.glob('launch_*.json'))]
    data={'complete':True,'manifest_sha256':m['sha256'],'receptiveness':.6,'actors':actors,'sessions':rows,'jobs':jobs,'status':status,'launches':launches,
          'individual_contrasts':derived,'source_analysis':a,'primary_scope':'evaluation','policy':m['policy'],'calibration_signatures':calibration_signatures}
    write(output/'report_data.json',data)
    audit_result={'verified':True,'verified_at_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':m['sha256'],'source_analysis_sha256':analysis_hash,
        'report_data_sha256':sha(output/'report_data.json'),'export_files_verified':verified_files,'deployed_source_files_verified':deployed_count,'deployment_bundle_sha256':sha(bundle),
        'actors':62,'evaluation_actors':46,'development_actors':16,'work_packages':186,'calibrations_verified':372,'native_calibration_cache_hashes_verified':372,
        'independent_A_controls':372,'comparison_sessions':1860,'comparison_trials_replayed':comparison_trials,'calibration_trials_replayed':calibration_trials,
        'candidate_model_and_timing_checks':candidate_checks,'individual_contrasts_verified':1116,'group_summaries_verified':270,'original_analysis_unchanged':True,
        'cross_platform_floating_checks':{**FLOAT_CHECKS,'absolute_tolerance':1e-12,'relative_tolerance':1e-12,'baseline_distribution_hashes_differing':float_hashes},
        'original_runtime':{k:m['implementation'][k] for k in ('python','packages')},'replay_runtime':{'python':platform.python_version(),'packages':{k:version(k) for k in m['implementation']['packages']}},
        'scope':'File/checkpoint integrity, deployed frozen source, complete cohort/protocols, all calibration/comparison numeric replay, independent public observer/uptake and candidate need/timing reconstruction. Native calibration gzip hashes are checked; the VM exporter verified their decoded equality. Recorded native record/SHACL results checked; full graph reasoning, full SHACL and language quality were not rerun locally.'}
    write(output/'report_audit.json',audit_result)
    for name in ('manifest.json','analysis.json','status.json','EXPORT.json'):(output/('source_'+name)).write_bytes((root/name).read_bytes())
    print(json.dumps(audit_result,indent=2),flush=True);return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    a=p.parse_args();audit(a.directory,a.output_dir,a.bundle)
