"""Participant-first summaries, with choice, score and profile gaps separate."""
from statistics import mean
import numpy as np
import mab_belief_models as models
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

METRICS=('choice_loss','brier','rt_loss','omission_loss','value_bias','value_abs_error','responded_choice_component','omission_component')
PAIRS=(('arm_belief','H'),('colour_belief','H'),('colour_belief','arm_belief'))


def summarize(root,m,read_job):
    individual=[]
    for who in m['configuration']['ids']:
        value=read_job(root/'jobs'/(who+'.json.gz'))['result'];row={k:value[k] for k in ('participant','profile','fold','observed')};row.update(primary={},rolling={},fresh={})
        for variant,r in value['models'].items():
            row['primary'][variant]={k:r['primary'][k] for k in METRICS}
            row['rolling'][variant]={k:mean(s[k] for s in r['forecasts'] if s[k] is not None) if any(s[k] is not None for s in r['forecasts']) else None for k in METRICS}
            row['fresh'][variant]={k:{'mean':mean(d[k] for d in r['fresh'] if d[k] is not None) if any(d[k] is not None for d in r['fresh']) else None,
                'draws':[d[k] for d in r['fresh']] if k=='score' else None} for k in r['fresh'][0]}
        individual.append(row)
    groups={}
    for profile in ('all',*helper.PROFILES):
        rows=[r for r in individual if profile=='all' or r['profile']==profile];groups[profile]={}
        for scope in ('primary','rolling'):
            groups[profile][scope]={'models':{v:{k:confidence.effect([r[scope][v][k] for r in rows]) for k in METRICS} for v in models.VARIANTS},
                'paired':{a+' minus '+b:{k:confidence.effect([r[scope][a][k]-r[scope][b][k] for r in rows if r[scope][a][k] is not None and r[scope][b][k] is not None]) for k in METRICS} for a,b in PAIRS}}
    reconstruction={}
    for variant in models.VARIANTS:
        reconstruction[variant]={}
        for key in individual[0]['fresh'][variant]:
            rows=[r for r in individual if r['fresh'][variant][key]['mean'] is not None and r['observed'].get(key) is not None]
            reconstruction[variant][key]={'MAE':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key]) for r in rows]),
                'paired_MAE_vs_H':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key])-abs(r['fresh']['H'][key]['mean']-r['observed'][key]) for r in rows])}
    gaps={};dual=[r for r in individual if r['profile']=='Dual-regime'];low=[r for r in individual if r['profile']=='Low-expression']
    for variant in models.VARIANTS:
        draws=np.mean([r['fresh'][variant]['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh'][variant]['score']['draws'] for r in low],axis=0)
        gaps[variant]={'observed':mean(r['observed']['score'] for r in dual)-mean(r['observed']['score'] for r in low),'generated_mean':float(draws.mean()),
            'cohort_noise_interval95':np.quantile(draws,[.025,.975]).tolist(),'fraction_negative':float(np.mean(draws<0))}
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(individual),'fit_count':len(individual)*len(models.VARIANTS)*5,
        'groups':groups,'reconstruction':reconstruction,'Dual_minus_Low':gaps,'individual':individual,
        'uncertainty':'20000 paired participant bootstrap draws conditional on fixed fitted models; exploratory/unadjusted. Primary and rolling overlap; full-history reconstruction is separate.'}


def interval(d):return 'NA' if d['mean'] is None else f"{d['mean']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}]"


def report(root,s):
    lines=['MAB TASK-STRUCTURED BELIEF/LEARNING',f"Participants {s['participants']}; engineering {s['engineering']}; individual fits {s['fit_count']}",s['uncertainty'],
        'Learned first-50 payoff templates; known protocol phase/hazards are assumptions, not proof of participant knowledge. No realised hidden-state inputs.',
        'Shared-time omissions and target-fold-excluding population priors are controlled across conditions. No demographics or desired score ordering used.','']
    for scope in ('primary','rolling'):
        g=s['groups']['all'][scope];lines.extend([scope.upper(),'model | choice NLL | Brier | RT NLL | omission NLL | value bias | absolute value error'])
        for variant,d in g['models'].items():lines.append(variant+' | '+' | '.join('NA' if d[k]['mean'] is None else f"{d[k]['mean']:.6f}" for k in METRICS[:6]))
        for pair,d in g['paired'].items():lines.append(pair+': '+'; '.join(k+' '+interval(d[k]) for k in ('choice_loss','brier','rt_loss','value_abs_error')))
        lines.append('')
    lines.extend(['FULL TASK RECONSTRUCTION','model | score MAE | score MAE delta vs H'])
    for v,r in s['reconstruction'].items():lines.append(v+' | '+interval(r['score']['MAE'])+' | '+interval(r['score']['paired_MAE_vs_H']))
    lines.extend(['','DUAL-MINUS-LOW GAP'])
    for v,g in s['Dual_minus_Low'].items():lines.append(v+': '+str(g))
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
