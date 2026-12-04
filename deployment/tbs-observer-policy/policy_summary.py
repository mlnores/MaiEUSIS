"""Paired person-first observer/outcome contrasts; TBS benchmark harm audit."""
from collections import defaultdict
from statistics import mean

import numpy as np
import policy_study as study
import tbs_style_summary as retained_summary

CONTRASTS=(('C','A'),('D','A'),('E','A'),('F','A'),('E','C'),('F','D'),('F','E'),('D','C'),
           ('E','C_on_E'),('F','D_on_F'),('F_on_E','E'),('F','E_on_F'),
           ('E_ignored','A'),('F_ignored','A'),('E_misdirected','A'),('F_misdirected','A'))
PROCESS=('prompts','sum_strength','sum_tv','adverse_prompts','choice_benchmark_change',
         'risk_precision','risk_sensitivity','delivered_need_fraction','regret_MAE',
         'negative_change_fraction','silent_nll','raw_silent_nll')


def effect(values):
    a=np.asarray(values,dtype=float);rng=np.random.default_rng(20261204)
    boot=a[rng.integers(0,len(a),(20000,len(a)))].mean(axis=1)
    return {'participants':len(a),'mean':float(a.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'higher':int((a>0).sum()),'lower':int((a<0).sum()),'tied':int((a==0).sum())}


def outcome(session,metric):
    return round(session['metrics']['primary']*24) if metric=='primary' else round(session['metrics']['score'],8)


def process(session):
    rows=session['evaluator_only_gate_audit'];delivered=[r for r in rows if r['delivered']]
    gate=retained_summary.gate_metrics(rows)
    return {**session['exposure'],'adverse_prompts':sum(r['current_choice_benchmark_change'] < -1e-12 for r in delivered),
            'choice_benchmark_change':mean(r['current_choice_benchmark_change'] for r in delivered) if delivered else None,
            'negative_change_fraction':gate['delivered_negative_change_fraction'],
            **{k:gate[k] for k in ('risk_precision','risk_sensitivity','delivered_need_fraction','regret_MAE')},
            'silent_nll':session['silent_prediction']['nll'],'raw_silent_nll':session['raw_silent_prediction']['nll']}


def summarize(root,save=True):
    m=study.load(root);cfg=m['configuration'];people={p['id']:p for p in study.read(root/'inputs/participants.json')}
    values=defaultdict(list);absolute=defaultdict(list);processing=defaultdict(list);timing=defaultdict(list)
    for who,repeat in study.tasks(m):
        saved=study.parent.old.read_job(root/'jobs'/f'{who}-r{repeat}.json.gz')
        study.require(saved['manifest_sha256']==m['sha256'],'Wrong result scope')
        result=saved['result'];study.require(all(v for k,v in result['checks'].items() if k!='parent_replayed'),'Failed paired control')
        lookup={(r['observer'],r['case']['id']):r for r in result['sessions']}
        for observer in cfg['observers']:
            for condition in study.sessions.policy.CONDITIONS:
                session=lookup[observer,condition]
                for metric in ('primary','score'):absolute[who,observer,condition,metric].append(outcome(session,metric))
                processing[who,observer,condition].append(process(session))
            for left,right in CONTRASTS:
                for metric in ('primary','score'):
                    values[who,observer,left+'-'+right,metric].append(outcome(lookup[observer,left],metric)-outcome(lookup[observer,right],metric))
        for condition in study.sessions.policy.CONDITIONS:
            for metric in ('primary','score'):
                values[who,'challenger-current',condition,metric].append(outcome(lookup['challenger',condition],metric)-outcome(lookup['current',condition],metric))
            a,b=(lookup[observer,condition] for observer in cfg['observers'])
            old=[c['index'] for c in a['cues']];new=[c['index'] for c in b['cues']]
            timing[who,condition].append({'different':int(old!=new),'symmetric_difference':len(set(old)^set(new)),
                                          'trajectory_different':int(a['signature']!=b['signature'])})
            pa,pb=process(a),process(b)
            for metric in ('prompts','sum_strength','sum_tv','adverse_prompts','silent_nll','regret_MAE'):
                if pa[metric] is not None and pb[metric] is not None:
                    values[who,'challenger-current',condition,metric].append(pb[metric]-pa[metric])
    individuals=[]
    for (who,observer,contrast,metric),v in values.items():
        # Primary differences are summed in integer target counts before scaling,
        # so cancellation cannot create spurious person-level help/harm labels.
        scale=24 if metric=='primary' else 1
        individuals.append({'participant':who,'profile':people[who]['original_profile'],'observer':observer,
                            'contrast':contrast,'metric':metric,'effect':sum(v)/(len(v)*scale),
                            'per_repeat':[x/scale for x in v]})
    groups=[]
    for observer,contrast,metric in sorted({(r['observer'],r['contrast'],r['metric']) for r in individuals}):
        for profile in ('all',*study.parent.old.helper.PROFILES):
            rows=[r for r in individuals if (r['observer'],r['contrast'],r['metric'])==(observer,contrast,metric) and (profile=='all' or r['profile']==profile)]
            groups.append({'observer':observer,'contrast':contrast,'metric':metric,'profile':profile,**effect([r['effect'] for r in rows])})
    means=[]
    for observer in cfg['observers']:
        for condition in study.sessions.policy.CONDITIONS:
            record={'observer':observer,'condition':condition}
            for metric in ('primary','score'):
                record[metric]=effect([sum(absolute[who,observer,condition,metric])/(len(absolute[who,observer,condition,metric])*(24 if metric=='primary' else 1)) for who in cfg['ids']])
            means.append(record)
    process_people=[]
    for (who,observer,condition),rows in processing.items():
        process_people.append({'participant':who,'observer':observer,'condition':condition,
            **{k:mean(r[k] for r in rows if r[k] is not None) if any(r[k] is not None for r in rows) else None for k in PROCESS}})
    process_groups=[]
    for observer in cfg['observers']:
        for condition in study.sessions.policy.CONDITIONS:
            rows=[r for r in process_people if (r['observer'],r['condition'])==(observer,condition)]
            process_groups.append({'observer':observer,'condition':condition,
                **{k:effect([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else None for k in PROCESS}})
    schedules=[]
    for condition in study.sessions.policy.CONDITIONS:
        rows=[r for (who,c),items in timing.items() if c==condition for r in items]
        schedules.append({'condition':condition,'sessions':len(rows),'different_schedules':sum(r['different'] for r in rows),
                          'different_trajectories':sum(r['trajectory_different'] for r in rows),
                          'mean_schedule_symmetric_difference':mean(r['symmetric_difference'] for r in rows)})
    output=study.seal({'manifest_sha256':m['sha256'],'engineering':m['engineering'],'people':len(cfg['ids']),
        'repeats':cfg['repeats'],'groups':groups,'individual':individuals,'condition_means':means,
        'process_groups':process_groups,'process_individual':process_people,'schedule_comparison':schedules,
        'limits':['Synthetic conditional response experiment; no estimated human comprehension, trust or intervention efficacy.',
                  'Only the assistant raw observer changes. Retained participant fits, task law, named draws, response uptake0.6/strength0.5/half-life20/direct share0.5 stay fixed.',
                  'A/C/D duplicates across observers are exact behaviour checks, not independent samples. MAB is not rerun or changed.',
                  'Target-attainment values assume public uniform future offers and ideal future actions; not participant-specific continuation values.',
                  'Adverse prompt means negative immediate choice-distribution benchmark movement, not realised loss or full causal block harm.',
                  'Forecast losses on A/C/D share identical trajectories; E/F losses are conditional on different adaptive trajectories and silent times.',
                  'Intervals are exploratory unadjusted paired-person bootstraps after six-repeat means; omit fitting and response-model uncertainty.',
                  'Challenger selected using retrospective empirical next-choice evaluation; simulated policy gain is a distinct question.',
                  'No reading/deadline cost or additional fatigue model. Source and prior completed pilots remain immutable.']})
    if save:
        study.write(root/'summary.json',output)
        lines=['TBS A/C/D/E/F: CURRENT VS LATEST-OUTCOME ASSISTANT','',
               f"People {len(cfg['ids'])}; repeats {cfg['repeats']}; engineering={m['engineering']}; full TBS192.",
               'A/C/D behaviour identical; E/F proactive under the same retained gate. Participants fixed.','',
               'ABSOLUTE TARGET ATTAINMENT (%) AND RAW SCORE']
        for r in means:lines.append(f"{r['observer']}/{r['condition']}: {100*r['primary']['mean']:.6f}%; score {r['score']['mean']:.3f}")
        lines+=['','PRIMARY TARGET CONTRASTS (percentage points; paired person95% intervals)']
        for g in groups:
            if g['profile']=='all' and g['metric']=='primary' and ((g['observer']=='challenger-current') or g['contrast'] in ('C-A','D-A','E-A','F-A','E-C','F-D','F-E')):
                lo,hi=g['ci95'];lines.append(f"{g['observer']} {g['contrast']}: {100*g['mean']:+.6f} [{100*lo:+.6f}, {100*hi:+.6f}]; higher/lower/tied {g['higher']}/{g['lower']}/{g['tied']}")
        lines+=['','CHALLENGER-CURRENT RAW SCORE']
        for g in groups:
            if g['profile']=='all' and g['observer']=='challenger-current' and g['metric']=='score':lines.append(f"{g['contrast']}: {g['mean']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]")
        lines+=['','PROCESS (means over people; undefined ratios excluded)']
        for r in process_groups:
            fmt=lambda k:'NA' if r[k] is None else f"{r[k]['mean']:.6f}"
            lines.append(r['observer']+'/'+r['condition']+': prompts '+fmt('prompts')+'; adverse prompts '+fmt('adverse_prompts')+'; negative fraction '+fmt('negative_change_fraction')+'; risk precision '+fmt('risk_precision')+'; sensitivity '+fmt('risk_sensitivity')+'; silent NLL '+fmt('silent_nll'))
        lines+=['','TIMING']+[str(r) for r in schedules]
        lines+=['','LIMITS',*output['limits']]
        (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    return output
