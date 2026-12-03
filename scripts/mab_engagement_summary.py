"""Conditional stay measurements and participant-first prediction/fidelity."""
from statistics import mean
import numpy as np
import mab_engagement_models as models
import mab_set_summary as source_summary
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

METRICS=('choice_loss','brier','rt_loss','omission_loss','joint_loss','value_bias','value_abs_error')
PAIRS=tuple([('member','H'),*[(v,'member') for v in models.NEW_VARIANTS],*[(v,'status_timing') for v in models.ATTENTION],('random_time','random_constant'),('habit_time','habit_constant'),('habit_constant','random_constant'),('habit_time','random_time')])


def summarize(root,m,read_job):
    people=[]
    for who in m['configuration']['ids']:
        j=read_job(root/'jobs'/('evaluate-'+who+'.json.gz'))['result'];row={k:j[k] for k in ('participant','profile','fold','observed')};row.update(primary={},rolling={},fresh={})
        for v,r in j['models'].items():
            row['primary'][v]={k:r['primary'][k] for k in METRICS};row['rolling'][v]={k:mean(s[k] for s in r['forecasts'] if s[k] is not None) if any(s[k] is not None for s in r['forecasts']) else None for k in METRICS}
            row['fresh'][v]={k:{'mean':mean(d[k] for d in r['fresh'] if d[k] is not None) if any(d[k] is not None for d in r['fresh']) else None,
                'draws':[d[k] for d in r['fresh']] if k=='score' else None} for k in r['fresh'][0]}
        people.append(row)
    groups={}
    for profile in ('all',*helper.PROFILES):
        rows=[p for p in people if profile=='all' or p['profile']==profile];groups[profile]={}
        for scope in ('primary','rolling'):
            groups[profile][scope]={'models':{v:{k:confidence.effect([r[scope][v][k] for r in rows]) for k in METRICS} for v in models.VARIANTS},
                'paired':{a+' minus '+b:{k:confidence.effect([r[scope][a][k]-r[scope][b][k] for r in rows if r[scope][a][k] is not None and r[scope][b][k] is not None]) for k in METRICS} for a,b in PAIRS}}
    reconstruction={};gaps={};dual=[r for r in people if r['profile']=='Dual-regime'];low=[r for r in people if r['profile']=='Low-expression']
    for v in models.VARIANTS:
        reconstruction[v]={}
        for key in people[0]['fresh'][v]:
            rows=[r for r in people if r['fresh'][v][key]['mean'] is not None and r['observed'].get(key) is not None]
            reconstruction[v][key]={'MAE':confidence.effect([abs(r['fresh'][v][key]['mean']-r['observed'][key]) for r in rows]),
                'paired_MAE_vs_member':confidence.effect([abs(r['fresh'][v][key]['mean']-r['observed'][key])-abs(r['fresh']['member'][key]['mean']-r['observed'][key]) for r in rows]),'paired_MAE_vs_H':confidence.effect([abs(r['fresh'][v][key]['mean']-r['observed'][key])-abs(r['fresh']['H'][key]['mean']-r['observed'][key]) for r in rows])}
        if dual and low:
            samples=np.mean([r['fresh'][v]['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh'][v]['score']['draws'] for r in low],axis=0)
            gaps[v]={'observed':mean(r['observed']['score'] for r in dual)-mean(r['observed']['score'] for r in low),'generated_mean':float(samples.mean()),'cohort_noise_interval95':np.quantile(samples,[.025,.975]).tolist(),'fraction_negative':float(np.mean(samples<0))}
        else:gaps[v]={'observed':None,'generated_mean':None,'cohort_noise_interval95':None,'fraction_negative':None}
    gains={}
    for fold in m['configuration']['folds_to_run']:
        for cutoff in m['configuration']['cutoffs']:gains[f'{fold}-{cutoff}']=read_job(root/'jobs'/f'train-{fold}-{cutoff}.json.gz')['result']['models']
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(people),'groups':groups,'reconstruction':reconstruction,'Dual_minus_Low':gaps,
        'pooled_coefficients':gains,'individual':people,
        'fit_counts':{'training_member':len(gains)*48,'population_engagement':len(gains)*5,'individual_engagement':len(people)*len(m['configuration']['cutoffs'])*5},'limits':m['limits']}


def interval(d):return 'NA' if d['mean'] is None else f"{d['mean']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}]"


def report(root,s):
    lines=['MAB RECOVERABLE ENGAGEMENT',f"Participants {s['participants']}; engineering {s['engineering']}",'New engagement minus member, time minus constant, habit minus random and status/timing control are the main contrasts. Lower loss/error is better.','']
    for scope,g in s['groups']['all'].items():
        lines.extend([scope.upper(),'model | choice NLL | Brier | RT NLL | omission NLL | joint NLL | value bias'])
        for v,r in g['models'].items():lines.append(v+' | '+' | '.join('NA' if r[k]['mean'] is None else f"{r[k]['mean']:.6f}" for k in METRICS[:6]))
        for pair,r in g['paired'].items():lines.append(pair+': choice '+interval(r['choice_loss'])+'; Brier '+interval(r['brier'])+'; value absolute '+interval(r['value_abs_error']))
        lines.append('')
    lines.extend(['FULL TASK RECONSTRUCTION','model | score MAE | score MAE delta vs H | score MAE delta vs member'])
    for v,r in s['reconstruction'].items():lines.append(v+' | '+interval(r['score']['MAE'])+' | '+interval(r['score']['paired_MAE_vs_H'])+' | '+interval(r['score']['paired_MAE_vs_member']))
    lines.extend(['','DUAL-MINUS-LOW'])
    for v,r in s['Dual_minus_Low'].items():lines.append(v+': '+str(r))
    lines.extend(['','FIT COUNTS',str(s['fit_counts']),'','LIMITS',*s['limits']]);(root/'REPORT.txt').write_text('\n'.join(lines)+'\n')

