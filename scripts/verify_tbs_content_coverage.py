#!/usr/bin/env python3
"""Replay the frozen TBS follow-up without modifying results or the source study."""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tbs_content_coverage_pilot as p


def verify(root,preflight=False,runtime_override=None):
    root=Path(root).resolve();m=p.verify_seal(p.read(root/'manifest.json'))
    runtime_root=Path(runtime_override) if runtime_override else root/'provenance/frozen_runtime' if (root/'provenance/frozen_runtime').exists() else Path(m['runtime_root'])
    p.runtime(runtime_root)
    p.require(p.R.pilot.implementation()['files']==m['implementation']['files'],'Archived runtime source differs')
    actors=p.read(root/'participants.json');p.require(p.fingerprint(actors)==m['actors_sha256'],'Actor identity changed')
    from socratic_prototype import adaptive_support as support
    from socratic_prototype.intervention_policy import candidates
    from socratic_prototype.argumentation.validation import validate_analysis
    base=root/('preflight/jobs' if preflight else 'jobs');paths=sorted(base.glob('*/result.json.gz'))
    expected=set(m['preflight_jobs']) if preflight else {j['id'] for j in m['jobs']}
    p.require({x.parent.name for x in paths}==expected,'Incomplete or unexpected follow-up packages')
    records=[];trials_checked=probe_count=historical=0
    for path in paths:
        r=p.verify_seal(p.read_gz(path));p.require(r['manifest_sha256']==m['sha256'] and r['preflight']==preflight,'Result scope mismatch')
        actor=next(a for a in actors if a['id']==r['job']['participant']);env=p.R.Environment('TBS','full',r['environment_seed'])
        model=p.R.Participant(actor,'TBS','null');profile=r['calibration_public']['TBS']['profile']
        observer=p.R.get_task('TBS').participant_observer(profile)
        session={'task':'TBS','condition':'A','phase':'assisted','policy':m['policy'],'calibration_sources':{'TBS':{'profile':profile}},
                 'calibration_profile':None,'support_configuration':None}
        index={(row['index'],row['style']):row for row in r['probes']}
        p.require(len(index)==len(r['probes'])==192,'Duplicate or missing opportunities')
        for t in r['anchor_trials']:
            ev=env.evaluation(r['session_id'],t['evaluation']['index']);p.close(ev,t['evaluation'],'Anchor display')
            baseline,probs,effect=model.distribution(ev,None);p.close(baseline,t['base'],'Unaided actor probabilities')
            p.close(effect['omission_probability'],t['omission_probability'],'Omission probability')
            choice=p.R.select(probs,p.R.uniform(env.seed,'choice',ev['index']))
            if p.R.uniform(env.seed,'omission',ev['index'])<effect['omission_probability']:choice='NO_RESPONSE'
            p.require(choice==t['choice'],'Anchor choice changed')
            for style,condition in zip(p.STYLES,('C','D')):
                if ev['remaining'] not in p.REMAINING:continue
                row=index[(ev['index'],style)];snap=row['anchor_snapshot'];shared=p.common_snapshot(snap)
                p.close(row['graph'],snap['graph_argumentation'],'Graph projection')
                p.require(validate_analysis(row['graph'])['conforms'],'Argument graph validation failed')
                p.close(snap['environment'],p.R.get_task('TBS').environment(model.history,ev,m['policy'],{**ev,'remaining_decisions':193-ev['index']}),'Public task model')
                ctx={'environment':snap['environment'],'participant':{
                    'support_context':support.context({**session,'condition':'F','calibration_profile':profile,
                        'support_configuration':{'version':support.VERSION,'mode':'needs','prior':m['profile_registry'][actor['id']],'processing':'content'}},model.history),
                    'online_task':{'prediction':observer.predict(ev),'choice_updates':observer.updates}}}
                p.close(ctx,row['public_context'],'Public focus inputs')
                options=candidates({**session,'condition':condition},ev,shared)
                candidate=next((c for c in options if c['hypothesis'] is None and c['argument_evaluation']=='accepted' and c['timing']['eligible']),None)
                p.close(candidate,row['common_delivery']['candidate'],'Common graph candidate')
                p.require(row['delivered']==(candidate is not None) and row['delivered_variants']=={k:row['delivered'] for k in p.VARIANTS},'Unequal content exposure')
                if candidate:
                    contents=p.CP.content_set('TBS',style,candidate,ev,ctx,env.seed);p.close(contents,row['contents'],'Content selection')
                    effects=p.evaluate(ev,baseline,effect['omission_probability'],env,contents,env.seed,style,actor,model.history)
                    p.close(effects,row['effects'],'Immediate and block counterfactual replay')
                else:p.require(not row['contents'] and not row['effects'],'Undelivered probe has effects')
                probe_count+=1
            fb=env.outcome(ev,choice);p.require(fb['outcome']==t['outcome'],'Anchor outcome changed')
            model.observe(ev,fb);observer.observe(ev,fb,True);trials_checked+=1
        p.close(env.metrics(),r['anchor_metrics'],'Unassisted full-task outcome')
        p.require(env.done,'Capped anchor protocol')
        p.close(p.coverage(r['probes']),r['coverage'],'Coverage summary')
        p.require(r['historical_position_checks']==96,'Original-position regression check incomplete')
        historical+=r['historical_position_checks'];records.append(r)
        if len(records)%10==0 or len(records)==len(paths):print('Verified',len(records),'/',len(paths),flush=True)
    counts=collections.Counter();diffs=collections.Counter()
    for r in records:counts.update(r['coverage']['counts']);diffs.update(r['coverage']['processing_differences'])
    cov={'counts':dict(counts),'processing_differences':dict(diffs)};p.ready(cov)
    return {'verified':True,'version':p.VERSION,'manifest_sha256':m['sha256'],'preflight':preflight,'packages':len(records),
            'anchor_trials_replayed':trials_checked,'probe_rows_replayed':probe_count,'original_position_regression_checks':historical,
            'coverage':cov,'graph_candidate_and_label_checks':True,'negative_controls_replayed':True,
            'limits':'Single-prompt counterfactuals on reused A histories. No human-response or wording validation; no repeated-assistance task-level outcomes.'}


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--run',type=Path,required=True);a.add_argument('--preflight',action='store_true');a.add_argument('--runtime-root',type=Path);a.add_argument('--output',type=Path)
    args=a.parse_args();result=verify(args.run,args.preflight,args.runtime_root)
    if args.output:p.write(args.output,result)
    print(json.dumps(result,indent=2))
