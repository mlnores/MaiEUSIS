#!/usr/bin/env python3
"""Audit immutable proactive-pilot exports and reconstruct report observations."""
import argparse
import copy
import json
import math
import platform
import sys
import tarfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean,stdev
from importlib.metadata import version
from audit_tbs_vm_report import read,sha,fingerprint,check,numeric_match,FLOAT_CHECKS,manifest,write

ARMS=('reference','bounded','dose_matched')
LEVELS=(.25,.5,.75)
CONDITIONS=('A','C','E','D','F')
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')


def verify_checksums(root):
    count=0
    for line in (root/'EXPORT_SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);path=(root/name).resolve()
        check(path.is_relative_to(root) and path.is_file() and sha(path)==expected,'Export checksum differs: '+name);count+=1
    return count


def previous_inputs(root):
    m=manifest(root/'manifest.json');rows={};cal={}
    for level,item in m['levels'].items():
        directory=root/item['directory']
        for path in (directory/'jobs').glob('*/result.json'):
            result=read(path);case=result['case'];person,repeat=case['participant'],case['repeat']
            for row in result['rows']:rows[person,repeat,float(level),row['condition']]=row
            if (person,repeat) not in cal:
                payload=read((directory/result['report_file']).parent/'calibration-inputs.json')
                check(fingerprint(payload['profile'])==result['calibration']['profile_sha256'] and
                      fingerprint(payload['inputs'])==result['calibration']['inputs_sha256'],'Historical calibration differs')
                cal[person,repeat]=payload
    return m,rows,cal


def adaptation_check(frozen,task_module,policy,condition,ev,decision,ctx,observer,state,calibration):
    """Rebuild the public observer and delivery numerics; does not rerun RDF inference."""
    from socratic_prototype.learning import summary
    from socratic_prototype.recommendations import structured
    from socratic_prototype.proactive import assess as proactive_assess,candidate_timing
    config=frozen.pilot.read(Path(task_module.__file__).parents[1]/'policy.json')['personalisation']
    distributions=observer.distributions(ev) if observer else None
    weights=list(observer.weights) if observer else None
    style='direct' if condition=='E' else 'socratic'
    uptake=summary(frozen_rho(),state['weights']) if observer else None
    informative=state['informative'] if observer else 0
    samples=(calibration['policy']['samples'] if observer and observer.transferred else 0)+(observer.updates if observer else 0)
    for c in decision['candidates']:
        a=c['personalisation'];pro=a['proactive']
        if observer:
            check(a['enabled'] and a['argument_ids'],'Personalised candidate lacks scheduling provenance')
            intervention=structured('TBS',condition,c)
            uniform={o['id']:.5 for o in ev['options']};uniform_target=task_module.assistance_target(ev,uniform,intervention)
            reference=.5*sum(abs(uniform[k]-uniform_target[k]) for k in uniform)
            targets=[task_module.assistance_target(ev,p,intervention) for p in distributions]
            movement=summary([.5*sum(abs(p[k]-q[k]) for k in p) for p,q in zip(distributions,targets)],weights)
            enough=samples>=config['min_task_choices'];identified=informative>=config['min_informative_exposures']
            relevance=min(1.,movement['interval'][1]/reference) if enough and reference>1e-12 else 1.
            redundant=enough and movement['interval'][1]<=1-config['redundancy_probability']
            factor=1-config['uptake_discount_limit']*(1-min(1.,uptake['interval'][1]/.5)) if identified else 1.
            low=identified and uptake['interval'][1]<=config['low_uptake_upper']
            expected={'task_choice_samples':samples,'task_model_sufficient':enough,'response_distance':movement,
                      'common_response_distance':reference,'uptake_sufficient':identified,'uptake_mean':uptake['mean'],
                      'uptake_interval':uptake['interval'],'relevance_factor':relevance,'uptake_factor':factor,
                      'redundant':redundant,'extra_cooldown':config['low_uptake_extra_cooldown'] if low else 0}
            numeric_match(expected,{k:a[k] for k in expected},'Public observer adaptation')
            snap={'delivery_context':ctx,'participant':{'online_task':{'choice_hypotheses':[
                {'probabilities':p,'weight':w} for p,w in zip(distributions,weights)]},
                'interaction':{'reported_burden':{'requests_for_fewer':0}},'delivery_settings':config}}
            expected_pro=proactive_assess('TBS',ev,snap,intervention,enough,{**uptake,'informative':informative})
            if redundant or low:expected_pro.update(qualified=False,available=False,priority_bonus=0.)
            numeric_match(expected_pro,pro,'Need, uptake and bounded qualification')
        else:
            check(not a['enabled'] and not pro['qualified'] and not pro['available'] and pro['priority_bonus']==0 and
                  a['relevance_factor']==a['uptake_factor']==1 and not a['redundant'] and a['extra_cooldown']==0,
                  'Common control acquired personalised scheduling')
        effective=round(c['usefulness']*a['relevance_factor']*a['uptake_factor'],6)
        check(c['effective_usefulness']==effective and c['score']==round(effective+pro['priority_bonus']-c['interruption_cost'],6),
              'Candidate score differs')
        numeric_match(candidate_timing(c,ev,ctx),c['timing'],'Delivery timing')
    return distributions,weights,uptake


def frozen_rho():return [i/20 for i in range(21)]


def public_update(task,observer,state,ev,fb,intervention,distributions,weights):
    if observer is None:return
    if intervention and not fb['timed_out']:
        from socratic_prototype.learning import condition
        base={a:sum(w*p[a] for w,p in zip(weights,distributions)) for a in distributions[0]}
        targets=[task.assistance_target(ev,p,intervention) for p in distributions]
        target={a:sum(w*q[a] for w,q in zip(weights,targets)) for a in base}
        if .5*sum(abs(base[a]-target[a]) for a in base)>=.05:
            choice=fb['choice'];state['weights']=condition(state['weights'],[(1-r)*base[choice]+r*target[choice] for r in frozen_rho()])
            state['informative']+=1
    observer.observe(ev,fb,not bool(intervention))


def audit(root,previous,output,bundle=None):
    root,previous,output=Path(root).resolve(),Path(previous).resolve(),Path(output).resolve()
    check(not output.is_relative_to(root) and not output.is_relative_to(previous),'Keep derived data outside frozen inputs')
    files=verify_checksums(root);old_files=verify_checksums(previous)
    m=manifest(root/'manifest.json');analysis_hash=sha(root/'analysis.json');a=read(root/'analysis.json')
    status=read(root/'status.json');export=read(root/'EXPORT.json')
    check(a['complete'] and a['execution_complete'] and a['control_checks_passed'] and export['complete'],'Incomplete analysis')
    check((a['completed_jobs'],a['total_jobs'],export['committed_jobs'])==(144,144,144),'Wrong job counts')
    check(status['status']=='complete' and not status['active_jobs'] and not status['failures'] and status['error'] is None,'Unclean finish')
    check(a['manifest_sha256']==export['manifest_sha256']==m['sha256'],'Wrong experiment identity')
    source=root/'provenance/source';sys.path[:0]=[str(source),str(source/'scripts')]
    import tbs_proactive_pilot as frozen
    from socratic_prototype.tasks import get_task
    from socratic_prototype.proactive import settings as proactive_settings,context as delivery_context
    task=get_task('TBS');old_m,old_rows,old_cal=previous_inputs(previous)
    levels={};actors=None;implementation=None
    for level,item in m['levels'].items():
        directory=root/item['directory'];lm=manifest(directory/'manifest.json');people=read(directory/'participants.json')
        check(lm['sha256']==item['manifest_sha256'] and fingerprint(people)==lm['actors_sha256'],'Level or actors differ')
        if actors is None:actors,implementation=people,lm['implementation']
        check(people==actors and lm['implementation']==implementation,'Unmatched actor/runtime inputs')
        levels[level]=(directory,lm)
    check(set(levels)=={'0.25','0.5','0.75'} and len(actors)==16 and
          Counter(p['original_profile'] for p in actors)=={g:4 for g in PROFILES},'Wrong complete cohort')
    for name,expected_hash in implementation['files'].items():check(sha(source/'socratic_prototype'/name)==expected_hash,'Frozen runtime differs')
    for name,expected_hash in m['implementation'].items():check(sha(source/'scripts'/name)==expected_hash,'Frozen coordinator differs')
    check(implementation['files']==frozen.pilot.implementation()['files'],'Unexpected replay source')
    bundle_files=0;bundle_sha=None
    if bundle is not None:
        bundle=Path(bundle).resolve();bundle_sha=sha(bundle)
        with tarfile.open(bundle) as packaged:
            for name,h in implementation['files'].items():
                import hashlib
                check(hashlib.sha256(packaged.extractfile('socratic_prototype/'+name).read()).hexdigest()==h,'Deployment bundle runtime differs');bundle_files+=1
            for name,h in m['implementation'].items():
                check(hashlib.sha256(packaged.extractfile('scripts/'+name).read()).hexdigest()==h,'Deployment bundle coordinator differs');bundle_files+=1

    source_config=levels['0.25'][1]['configuration'];baseline=read(root/'baseline_audit.json')
    check(sha(root/'baseline_audit.json')==m['baseline_audit_sha256'],'Baseline audit changed')
    expected={(r['participant'],r['repeat']):r for r in baseline['expected']};check(len(expected)==48,'Wrong baseline grid')
    baseline_float_hashes=0
    for actor in actors:
        for repeat in range(3):
            actual=frozen.baseline_rollout(actor,source_config['seed'],repeat,'full');saved=expected[actor['id'],repeat]
            for field in ('trajectory_sha256','primary_value','score','targets_attained','blocks_completed','trials','omissions','environment_seed'):
                check(actual[field]==saved[field],'Independent baseline differs: '+field)
            baseline_float_hashes+=actual['distribution_sha256']!=saved['distribution_sha256']
    print(f'{files} export files and {old_files} historical files verified; 48 independent baselines reproduced.',flush=True)
    membership={x['id']:x['original_profile'] for x in actors};actor_index={x['id']:x for x in actors}
    rows=[];jobs=[];extra_events=[];cal_index={};matching=[];historical=Counter();replayed=0;candidate_checks=0
    for level,(directory,lm) in levels.items():
        paths=sorted((directory/'jobs').glob('*/result.json'));check(len(paths)==48,'Missing jobs')
        for path in paths:
            result=read(path);case=result['case'];person,repeat=case['participant'],case['repeat'];key=person,repeat
            check(result['manifest_sha256']==lm['sha256'],'Wrong job manifest');frozen.verify_result(result,expected[key])
            combined=directory/result['report_file'];check(sha(combined)==result['report_sha256'] and read(combined)==result['arms'],'Combined arms differ')
            for control,value in result['controls']['dose_matching'].items():matching.append({'participant':person,'repeat':repeat,'receptiveness':float(level),'condition':control,**value})
            for arm,value in result['arms'].items():
                folder=combined.parent/arm;report=read(folder/'evaluator.json')
                check(read(folder/'arm-result.json')==value and report['delivery_experiments']==value['assignments'],'Arm metadata differs')
                spec=copy.deepcopy(actor_index[person]);spec['response_parameters']={'TBS':{s:dict(lm['configuration']['response_parameters']) for s in ('direct','socratic')}}
                check(report['participants']==[spec],'Actor specification differs')
                inputs=read(folder/'calibration-inputs.json');signature=value['calibration']
                check(fingerprint(inputs)==signature['inputs_sha256'],'Calibration input digest differs')
                for kind in ('evaluation','feedback'):
                    sub=[x for x in inputs if x['kind']==kind];check([x['index'] for x in sub]==list(range(1,193)) and all(x['trial_id']==x['index'] for x in sub),'Incomplete calibration')
                cal=old_cal[key]
                check(inputs==cal['inputs'] and signature==cal['signature'],'Fresh calibration differs from historical matched public observations')
                if key not in cal_index:
                    h=[];evs={}
                    for e in inputs:
                        if e['kind']=='evaluation':evs[e['trial_id']]=e
                        else:h.append({**e,**task.history_context(evs[e['trial_id']])})
                    reconstructed=task.calibrate(h);numeric_match(reconstructed,cal['profile'],'Reconstructed calibration posterior')
                    cal_index[key]=signature
                else:check(cal_index[key]==signature,'Cross-arm/level calibration differs')
                profile=cal['profile'];saved={r['condition']:r for r in value['rows']}
                for run in report['runs']:
                    c=run['condition'];check(run['completed'] and len(run['trials'])==192 and run['environment_seed']==expected[key]['environment_seed'],'Incomplete run')
                    compact=read(folder/(c+'.json'));policy=compact['policy'];check(policy==frozen.pilot.read(source/'socratic_prototype/policy.json'),'Policy drift')
                    check(compact['delivery_experiment']==value['assignments'][c],'Control assignment drift')
                    check(len(compact['decisions'])==len(compact['deliveries'])==192,'Incomplete compact decisions')
                    actor=frozen.Participant(spec,'TBS','responsive');env=frozen.Environment('TBS','full',run['environment_seed'])
                    observer=task.participant_observer(profile) if c in {'E','F'} else None
                    state={'weights':[1/21]*21,'informative':0};delivered=[];extras=[];qualified=available=bonused=0
                    causes=Counter();gates=Counter();seen_blocks=Counter();finals=0
                    for i,(trial,record,ack) in enumerate(zip(run['trials'],compact['decisions'],compact['deliveries']),1):
                        check(trial['index']==i,'Reordered trials');ev=env.evaluation(run['session_id'],i)
                        numeric_match(ev,record['evaluation'],'Public evaluation')
                        d=record['decision'];ctx=record['delivery_context'];active=trial['intervention'] is not None
                        check(d['intervention']==trial['intervention'] and (d['action']!='silence')==active,'Public/evaluator intervention differs')
                        check(ack['kind']=='delivery' and ack['index']==i and ack['decision_id']==d['id'] and ack['delivered']==active and
                              ack['reading_exposure_ms']==(7000 if active else 0),'Delivery acknowledgement differs')
                        block=(i-1)//8;expected_ctx={'version':'bounded-delivery-0.1','configuration':proactive_settings(policy['proactive']),
                            'assignment':value['assignments'][c],'preference':'standard','base_cooldown':4,'threshold':policy['threshold'],
                            'fixed_interval':4,'since_delivery':i-delivered[-1] if delivered else None,'delivered_count':len(delivered),
                            'block_deliveries':sum((v-1)//8==block for v in delivered),'block_extras':sum((v-1)//8==block for v in extras)}
                        check(ctx==expected_ctx,'Public context/counters differ')
                        distributions,weights,uptake=adaptation_check(frozen,task,policy,c,ev,d,ctx,observer,state,profile);candidate_checks+=len(d['candidates'])
                        q=any(x['personalisation']['proactive']['qualified'] for x in d['candidates']);qualified+=q
                        available+=any(x['personalisation']['proactive']['available'] for x in d['candidates'])
                        if observer and arm=='bounded':
                            gates['all_trials']+=1;gates['enough_style_evidence']+=state['informative']>=6
                            gates['supported_uptake']+=(state['informative']>=6 and uptake['interval'][0]>=.25)
                            gates['qualified_recorded_opportunity']+=q
                        if active:
                            selected=next(x for x in d['candidates'] if x['id']==d['selected_candidate'])
                            check(selected['timing']['eligible'] and d['proactive_extra']==selected['timing']['extra'] and d['cooldown']==selected['timing']['cooldown'],
                                  'Delivery bypassed gate, spacing or cap')
                            check(d['argument_ids']==selected['supporting_arguments'] and bool(d['argument_ids']),'Selected proof links differ')
                            bonused+=selected['personalisation']['proactive']['priority_bonus']>0
                            delivered.append(i);seen_blocks[block]+=1;finals+=ev['remaining']==1
                            if d['proactive_extra']:
                                check(arm in {'bounded','dose_matched'} and c in {'E','F'},'Generic/reference extra delivery')
                                extras.append(i);check(sum((v-1)//8==block for v in extras)<=1,'Extra cap exceeded')
                                flags={'off_periodic':selected['schedule']=='periodic' and i%4!=0,
                                       'shorter_cooldown':ctx['since_delivery'] is not None and ctx['since_delivery']<4+selected['personalisation']['extra_cooldown'],
                                       'threshold_crossing':round(selected['effective_usefulness']-selected['interruption_cost'],6)<policy['threshold']}
                                causes.update(k for k,v in flags.items() if v)
                                extra_events.append({'participant':person,'profile':membership[person],'repeat':repeat,'receptiveness':float(level),
                                    'arm':arm,'condition':c,'index':i,'block':ev['block'],'remaining':ev['remaining'],'issue':selected['name'],
                                    'uptake_lower':selected['personalisation']['uptake_interval'][0],
                                    'need_lower':selected['personalisation']['proactive']['need']['regret']['interval'][0],
                                    'improvement_lower':selected['personalisation']['proactive']['need']['processing_improvement']['interval'][0],**flags})
                        else:check(not d['proactive_extra'],'Silent decision consumed allowance')
                        base,p,effect=actor.distribution(ev,trial['intervention'])
                        numeric_match(base,trial['baseline_probabilities'],'Actor baseline');numeric_match(p,trial['assisted_probabilities'],'Actor response');numeric_match(effect,trial['effect'],'Response effect')
                        choice=frozen.select(p,frozen.uniform(env.seed,'choice',i))
                        if frozen.uniform(env.seed,'omission',i)<effect['omission_probability']:choice='NO_RESPONSE'
                        fb=env.outcome(ev,choice);actor.observe(ev,fb)
                        check(choice==trial['choice'] and fb['outcome']==trial['outcome'],'Discrete keyed execution differs')
                        public_update(task,observer,state,ev,fb,trial['intervention'],distributions,weights);replayed+=1
                    numeric_match(env.metrics(),run['metrics'],'Completed metrics');check(env.done,'Incomplete environment')
                    check(max(seen_blocks.values(),default=0)<=3,'Standard block prompt ceiling exceeded')
                    s=saved[c];trajectory=fingerprint([(t['index'],t['choice'],t['outcome']) for t in run['trials']]);dist=fingerprint([t['assisted_probabilities'] for t in run['trials']])
                    check(trajectory==s['trajectory_sha256'] and dist==s['distribution_sha256'],'Stored trajectory summary differs')
                    check(run['metrics']['targets_attained']==s['targets_attained'] and run['metrics']['score']==s['score'] and
                          len(delivered)==s['active_interventions'] and s['primary_value']==s['targets_attained']/24 and
                          s['blocks_completed']==24,'Stored session summary differs')
                    check(delivered==value['schedules'][c],'Schedule differs')
                    row={'participant':person,'profile':membership[person],'repeat':repeat,'receptiveness':float(level),'arm':arm,'condition':c,
                         'targets_attained':s['targets_attained'],'score':s['score'],'interventions':len(delivered),'omissions':s['omissions'],
                         'trajectory_sha256':trajectory,'distribution_sha256':dist,'extra_deliveries':len(extras),'qualified_trials':qualified,
                         'available_trials':available,'bonused_deliveries':bonused,'final_trial_deliveries':finals,'schedule':delivered,
                         'first_extra_trial':extras[0] if extras else None,'extra_causes':dict(causes),'gates':dict(gates)}
                    rows.append(row)
                    if arm=='reference':
                        old=old_rows[person,repeat,float(level),c]
                        for field in ('targets_attained','score','trajectory_sha256','distribution_sha256'):
                            check(row[field]==old[field],'Reference differs from completed historical pilot: '+field)
                        check(row['interventions']==old['active_interventions'],'Historical prompt count differs');historical['identical_reference_sessions']+=1
                # release the large decoded decision payload before next condition
                del compact
            jobs.append({'participant':person,'repeat':repeat,'receptiveness':float(level),'elapsed_seconds':result['elapsed_seconds'],'max_rss_bytes':result['max_rss_bytes']})
            if len(jobs)%12==0:print(f'Public-model and execution replay: {len(jobs)}/144 jobs; {replayed} trials.',flush=True)
    check(len(rows)==2160 and replayed==414720 and len(jobs)==144 and len(cal_index)==48,'Wrong completed grid')
    check(len(matching)==288 and all(x['exact'] and x['shortfall']==0 for x in matching),'Prompt-count matching incomplete')
    # Independently recompute the frozen summary arithmetic from integer target counts.
    index={(r['participant'],r['repeat'],r['receptiveness'],r['arm'],r['condition']):r for r in rows}
    individual=[]
    for person in membership:
        for rho in LEVELS:
            for arm in ARMS:
                for c in CONDITIONS[1:]:
                    chosen=[index[person,r,rho,arm,c] for r in range(3)];base=[index[person,r,rho,arm,'A'] for r in range(3)]
                    net=sum(x['targets_attained']-y['targets_attained'] for x,y in zip(chosen,base))
                    row={'participant':person,'profile':membership[person],'receptiveness':rho,'arm':arm,'condition':c,
                         'net_targets':net,'mean_delta_pp':100*net/72,'mean_target_rate':sum(x['targets_attained'] for x in chosen)/72,
                         'baseline':sum(x['targets_attained'] for x in base)/72,'mean_score_delta':mean(x['score']-y['score'] for x,y in zip(chosen,base)),
                         'mean_interventions':mean(x['interventions'] for x in chosen),'mean_extra_deliveries':mean(x['extra_deliveries'] for x in chosen),
                         'mean_bonused_deliveries':mean(x['bonused_deliveries'] for x in chosen),'mean_qualified_trials':mean(x['qualified_trials'] for x in chosen),
                         'repetition_target_differences':[x['targets_attained']-y['targets_attained'] for x,y in zip(chosen,base)],
                         'repetition_prompt_counts':[x['interventions'] for x in chosen]}
                    original=next(v for v in a['individual_results'] if all(v[k]==row[k] for k in ('participant','receptiveness','arm','condition')))
                    for k in ('net_targets','mean_delta_pp','mean_score_delta','mean_interventions'):numeric_match(row[k],original[k],'Integer-derived individual summary')
                    individual.append(row)
    check(sha(root/'analysis.json')==analysis_hash,'Frozen analysis changed')
    output.mkdir(parents=True,exist_ok=True)
    data={'complete':True,'manifest_sha256':m['sha256'],'status':status,'source_analysis':a,'actors':actors,'sessions':rows,'jobs':jobs,
          'individual_results':individual,'extra_events':extra_events,'matching':matching,'primary_unit':'percentage points of target attainment',
          'secondary_unit':'multiplied score points','historical_manifest_sha256':old_m['sha256']}
    write(output/'report_data.json',data)
    audit_result={'verified':True,'verified_at_utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':m['sha256'],
        'deployed_bundle_source_files_matched':bundle_files,'deployed_bundle_sha256':bundle_sha,
        'source_analysis_sha256':analysis_hash,'report_data_sha256':sha(output/'report_data.json'),'export_files_verified':files,
        'historical_export_files_verified':old_files,'independent_baselines_regenerated':48,'fresh_A_checks':432,
        'calibrations_verified':432,'cross_arm_and_level_calibration_checks':384,'comparison_sessions_verified':2160,
        'comparison_trials_replayed':replayed,'candidate_model_and_timing_checks':candidate_checks,'dose_matches_verified':len(matching),
        'historical_reference_sessions_identical':historical['identical_reference_sessions'],'original_analysis_unchanged':True,
        'cross_platform_floating_checks':{**FLOAT_CHECKS,'absolute_tolerance':1e-12,'relative_tolerance':1e-12,'baseline_probability_hashes_differing':baseline_float_hashes},
        'original_runtime':{'python':implementation['python'],'packages':implementation['packages']},
        'replay_runtime':{'python':platform.python_version(),'packages':{k:version(k) for k in implementation['packages']}},
        'scope':'Export integrity, integer outcomes, numerical actor replay, independent incremental public-observer/uptake reconstruction, candidate need/bonus/timing and delivered caps. RDF inference, full SHACL and language quality were not rerun; full graph/SQLite snapshots were intentionally transient.'}
    write(output/'report_audit.json',audit_result)
    for name in ('analysis.json','manifest.json','status.json','EXPORT.json'):(output/('source_'+name)).write_bytes((root/name).read_bytes())
    print(json.dumps(audit_result,indent=2),flush=True)
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--bundle',type=Path);args=p.parse_args();audit(args.directory,args.previous,args.output_dir,args.bundle)
