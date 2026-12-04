"""Whole-session paired style/policy contrasts and evaluator-only gate audit."""
from collections import defaultdict
from statistics import mean
import tbs_style_study as study
import dual_participant_summary as statistics

PRIMARY = (('C','A'),('D','A'),('E','A'),('F','A'),('E','C'),('F','D'),('D','C'),('F','E'))
DIAGNOSTIC = (('E','C_yoke_E'),('F','D_yoke_F'),('F_yoke_E','E'),('F','E_yoke_F'),
              ('E','E_shuffled'),('F','F_shuffled'),('E','E_focus_ignored'),('F','F_focus_ignored'),
              ('C','C_share0'),('E','E_share0'),('C_share1','C'),('E_share1','E'))
TBS_DIAGNOSTIC = (('E','E_scheduled'), ('F','F_scheduled'))


def gate_metrics(rows):
    n = len(rows)
    counts = {'states': n, 'true_need': sum(r['true_need'] for r in rows),
              'risk_wants': sum(r['risk_gate'] for r in rows), 'delivered': sum(r['delivered'] for r in rows),
              'risk_true_positive': sum(r['risk_gate'] and r['true_need'] for r in rows),
              'risk_false_positive': sum(r['risk_gate'] and not r['true_need'] for r in rows),
              'risk_false_negative': sum(not r['risk_gate'] and r['true_need'] for r in rows),
              'delivered_true_need': sum(r['delivered'] and r['true_need'] for r in rows),
              'timing_withheld_need': sum(r['risk_gate'] and r['true_need'] and not r['eligible_gate'] for r in rows)}
    def ratio(a,b): return a/b if b else None
    counts.update(risk_precision=ratio(counts['risk_true_positive'],counts['risk_wants']),
                  risk_sensitivity=ratio(counts['risk_true_positive'],counts['true_need']),
                  delivered_need_fraction=ratio(counts['delivered_true_need'],counts['delivered']),
                  regret_MAE=mean(abs(r['predicted_regret']-r['true_silent_regret']) for r in rows),
                  option_value_MAE=mean(abs(a-b) for r in rows for a,b in zip(r['estimated_values'],r['true_values'])) if 'estimated_values' in rows[0] else None,
                  delivered_recommendation_regret=mean(r['recommendation_true_regret'] for r in rows if r['delivered']) if counts['delivered'] else None,
                  delivered_choice_benchmark_change=mean(r['current_choice_benchmark_change'] for r in rows if r['delivered']) if counts['delivered'] and 'quality' in rows[0] else None,
                  delivered_choice_tv=mean(r['choice_tv_from_new_prompt'] for r in rows if r['delivered']) if counts['delivered'] and 'quality' in rows[0] else None,
                  delivered_negative_change_fraction=mean(r['current_choice_benchmark_change'] < -1e-12 for r in rows if r['delivered']) if counts['delivered'] and 'quality' in rows[0] else None)
    return counts


def summarize(root,save=True):
    m=study.load(root);cfg=m['configuration'];people={p['id']:p for p in study.read(root/'inputs/participants.json')}
    values,process,baseline,gate=defaultdict(list),defaultdict(list),defaultdict(list),defaultdict(list)
    for who,repeat in study.tasks(m):
        saved=study.old.read_job(root/'jobs'/f'{who}-r{repeat}.json.gz');study.require(saved['manifest_sha256']==m['sha256'],'Wrong result scope')
        sessions=saved['result']['sessions'];lookup={(s['task'],s['case']['id']):s for s in sessions}
        for task,_,_ in study.TASKS:
            a=lookup[task,'A'];baseline[who,task].append(a['metrics']['primary'])
            for scenario in ('review','ignored','misdirected'):
                suffix='' if scenario=='review' else '_'+scenario
                for left,right in PRIMARY:
                    l=lookup[task,left+suffix];r=a if right=='A' else lookup[task,right+suffix]
                    for metric in (('primary','score') if task=='TBS' else ('primary',)):
                        values[who,task,'primary',scenario,left+'-'+right,metric].append(l['metrics'][metric]-r['metrics'][metric])
            for left,right in DIAGNOSTIC + (TBS_DIAGNOSTIC if task=='TBS' else ()):
                l,r=lookup[task,left],lookup[task,right]
                values[who,task,'diagnostic','review',left+'-'+right,'primary'].append(l['metrics']['primary']-r['metrics']['primary'])
        for s in sessions:
            key=(who,s['task'],s['case']['id']);p={**s['exposure'],
                'silent_nll':s['silent_prediction']['nll'],'raw_silent_nll':s['raw_silent_prediction']['nll']}
            process[key].append(p)
            gate[key].extend(s['evaluator_only_gate_audit'])
    individual=[]
    for (who,task,scope,scenario,contrast,metric),v in values.items():
        individual.append({'participant':who,'profile':people[who]['original_profile'],'task':task,'scope':scope,'scenario':scenario,'contrast':contrast,'metric':metric,'effect':mean(v),'per_repeat':v})
    groups=[]
    keys=sorted({tuple(r[k] for k in ('task','scope','scenario','contrast','metric')) for r in individual})
    for task,scope,scenario,contrast,metric in keys:
        for profile in ('all',*study.old.helper.PROFILES):
            rows=[r for r in individual if tuple(r[k] for k in ('task','scope','scenario','contrast','metric'))==(task,scope,scenario,contrast,metric) and (profile=='all' or r['profile']==profile)]
            if rows:groups.append({'task':task,'scope':scope,'scenario':scenario,'contrast':contrast,'metric':metric,'profile':profile,**statistics.effect([r['effect'] for r in rows])})
    process_people=[{'participant':who,'task':task,'case':case,**{k:mean(r[k] for r in rows if r[k] is not None) if any(r[k] is not None for r in rows) else None for k in rows[0]}} for (who,task,case),rows in process.items()]
    process_groups=[]
    for task,case in sorted({(r['task'],r['case']) for r in process_people}):
        rows=[r for r in process_people if (r['task'],r['case'])==(task,case)]
        process_groups.append({'task':task,'case':case,**{k:statistics.effect([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else None for k in ('prompts','focused_prompts','sum_strength','sum_tv','silent_nll','raw_silent_nll')}})
    gate_people=[{'participant':who,'task':task,'case':case,**gate_metrics(rows)} for (who,task,case),rows in gate.items()]
    gate_groups=[]
    for task,case in sorted({(r['task'],r['case']) for r in gate_people}):
        rows=[r for r in gate_people if (r['task'],r['case'])==(task,case)]
        gate_groups.append({'task':task,'case':case,**{k:statistics.effect([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else None for k in ('risk_precision','risk_sensitivity','delivered_need_fraction','timing_withheld_need','regret_MAE','option_value_MAE','delivered_recommendation_regret','delivered_choice_benchmark_change','delivered_choice_tv','delivered_negative_change_fraction')}})
    dual=[mean(v) for (who,task),v in baseline.items() if task=='MAB' and people[who]['original_profile']=='Dual-regime']
    low=[mean(v) for (who,task),v in baseline.items() if task=='MAB' and people[who]['original_profile']=='Low-expression']
    result=study.seal({'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(cfg['ids']),'repeats':cfg['repeats'],
        'groups':groups,'individual':individual,'process_groups':process_groups,'process_individual':process_people,
        'gate_groups':gate_groups,'gate_individual':gate_people,'unassisted_Dual_minus_Low':mean(dual)-mean(low),
        'limits':['Synthetic conditional pilot on already examined people; no estimated human comprehension, trust or intervention efficacy.',
                  'Primary E-C/F-D include content and endogenous timing/dose; F-E also includes changed adaptive schedules. Offline yokes are distinct diagnostic estimands.',
                  'Half-life20, uptake0.6, strength0.5 and direct instruction share0.5 are authored; direct share0/1 sensitivities are separate.',
                  'Discounted value uncertainty and behavioral probabilities are approximate, not calibrated safety or treatment-benefit guarantees.',
                  'Evaluator-only need uses actual no-new-advice choice probabilities. TBS values use public offer-law/ideal-continuation attainment, not predicted participant continuation or realised outcomes.',
                  'Forecast metrics use silent response trials only; full task score differences are not sums of isolated cue effects.',
                  'Intervals resample people after within-person repetition averaging, condition on fitted/response choices and are exploratory/unadjusted.',
                  'No reading/deadline cost or additional fatigue model. Native application ontology/delivery rules were not replaced.']})
    if save:
        study.write(root/'summary.json',result)
        lines=['PROACTIVE A/C/D/E/F FULL-TASK PILOT','',f"People {len(cfg['ids'])}; repeats {cfg['repeats']}; engineering={m['engineering']}.",
               'MAB: moderate score participant, combined prefix-fitted observer; E/F active risk gate.',
               'TBS: retained participant/contextual observer; E/F proactive, C/D scheduled. Paired old scheduled E/F retained as controls.',
               'Own evidence half-life20; uptake .6; strength .5; direct instruction share .5.','',
               'PRIMARY REVIEW: MAB points / TBS attainment percentage points']
        for g in groups:
            if g['profile']=='all' and g['scope']=='primary' and g['scenario']=='review' and g['metric']=='primary':
                scale=100 if g['task']=='TBS' else 1;lo,hi=g['ci95']
                lines.append(f"{g['task']} {g['contrast']}: {scale*g['mean']:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]; help/harm/tie {g['better']}/{g['worse']}/{g['tied']}")
        lines+=['','PRIMARY PROMPTS (person/repetition means)']
        for p in process_groups:
            if p['case'] in study.policy.CONDITIONS:lines.append(f"{p['task']}/{p['case']}: {p['prompts']['mean']:.3f}; summed strength {p['sum_strength']['mean']:.3f}")
        lines+=['','PAIRED TBS PROACTIVE MINUS SCHEDULED (attainment percentage points)']
        for g in groups:
            if g['profile']=='all' and g['task']=='TBS' and g['contrast'] in ('E-E_scheduled','F-F_scheduled'):
                lo,hi=g['ci95'];lines.append(f"{g['contrast']}: {100*g['mean']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]")
        lines+=['','GATE AUDIT (evaluator-only choice mix; TBS public normative values; defined ratios)']
        for g in gate_groups:
            if g['case'] in ('E','F'):
                display=lambda k:'NA' if g[k] is None else f"{g[k]['mean']:.3f}"
                lines.append(g['task']+'/'+g['case']+': risk precision '+display('risk_precision')+'; sensitivity '+display('risk_sensitivity')+'; recommendation benchmark regret '+display('delivered_recommendation_regret'))
                if g['task']=='TBS':lines.append('  Immediate choice-distribution benchmark change per prompt: '+display('delivered_choice_benchmark_change')+' probability units; negative-change fraction '+display('delivered_negative_change_fraction'))
        lines+=['',f"Unassisted MAB Dual-Low mean gap: {result['unassisted_Dual_minus_Low']:.3f} points; original pilot seeds reused.",'','LIMITS',*result['limits'],'',
                'summary.json includes all diagnostic/yoked contrasts, person-level help/harm, profiles, exposure and gate/forecast assessment.']
        (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return result
