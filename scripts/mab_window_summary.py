"""Window-specific prospective accuracy and separate full-task fidelity."""
from statistics import mean
import numpy as np
import mab_window_observer as policy
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

SCOPES=('early','late','targeted','outside','late50')
METRICS=('choice_loss','brier','rt_loss','omission_loss','value_bias','value_abs_error','flag_rate','applied_rate')


def included(index,scope):
    if scope=='early':return 26<=index<=100
    if scope=='late':return 151<=index<=175
    if scope=='targeted':return 26<=index<=100 or 151<=index<=175
    if scope=='outside':return 101<=index<=150 or 176<=index<=200
    return 151<=index<=200


def stats(records,scope):
    rows=[r for r in records if included(r['index'],scope)];eligible=[r for r in rows if r['choice_nll'] is not None];timing=[r['rt_nll'] for r in rows if r['rt_nll'] is not None]
    value=sum(r['value_residual'] for r in rows)
    return {'choice_loss':mean(r['choice_nll'] for r in eligible) if eligible else None,'brier':mean(r['brier'] for r in eligible) if eligible else None,
        'rt_loss':mean(timing) if timing else None,'omission_loss':mean(r['omission_nll'] for r in rows) if rows else None,
        'value_bias':value if rows else None,'value_abs_error':abs(value) if rows else None,
        'flag_rate':mean(float(r['flagged']) for r in rows) if rows else None,'applied_rate':mean(float(r['applied']) for r in rows) if rows else None,'trials':len(rows)}


def summarize(root,m,read_job):
    people=[]
    for who in m['configuration']['ids']:
        j=read_job(root/'jobs'/('evaluate-'+who+'.json.gz'))['result'];row={k:j[k] for k in ('participant','profile','fold','observed')};row.update(forecasts={},fresh={})
        for variant,r in j['models'].items():
            row['forecasts'][variant]={scope:stats(r['forecasts'],scope) for scope in SCOPES}
            row['fresh'][variant]={k:{'mean':mean(d[k] for d in r['fresh'] if d[k] is not None) if any(d[k] is not None for d in r['fresh']) else None,
                'draws':[d[k] for d in r['fresh']] if k=='score' else None} for k in r['fresh'][0]}
        people.append(row)
    groups={};pairs=(('window_correction','baseline'),('always_correction','baseline'),('window_correction','always_correction'))
    for profile in ('all',*helper.PROFILES):
        rows=[r for r in people if profile=='all' or r['profile']==profile];groups[profile]={}
        for scope in SCOPES:
            groups[profile][scope]={'models':{v:{k:confidence.effect([r['forecasts'][v][scope][k] for r in rows]) for k in METRICS} for v in policy.VARIANTS},
                'paired':{a+' minus '+b:{k:confidence.effect([r['forecasts'][a][scope][k]-r['forecasts'][b][scope][k] for r in rows if r['forecasts'][a][scope][k] is not None and r['forecasts'][b][scope][k] is not None]) for k in METRICS} for a,b in pairs}}
    reconstruction={};gap={}
    for variant in policy.VARIANTS:
        reconstruction[variant]={}
        for key in people[0]['fresh'][variant]:
            rows=[r for r in people if r['observed'].get(key) is not None and r['fresh'][variant][key]['mean'] is not None]
            reconstruction[variant][key]={'MAE':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key]) for r in rows]),
                'paired_MAE_vs_baseline':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key])-abs(r['fresh']['baseline'][key]['mean']-r['observed'][key]) for r in rows]),
                'fresh_mean':confidence.effect([r['fresh'][variant][key]['mean'] for r in people])}
        dual=[r for r in people if r['profile']=='Dual-regime'];low=[r for r in people if r['profile']=='Low-expression']
        samples=np.mean([r['fresh'][variant]['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh'][variant]['score']['draws'] for r in low],axis=0)
        gap[variant]={'observed':mean(r['observed']['score'] for r in dual)-mean(r['observed']['score'] for r in low),'generated_mean':float(samples.mean()),
            'cohort_noise_interval95':np.quantile(samples,[.025,.975]).tolist(),'fraction_negative':float(np.mean(samples<0))}
    gains={};new_fits=0
    for fold in range(5):
        for cutoff in m['configuration']['cutoffs']:
            j=read_job(root/'jobs'/f'train-{fold}-{cutoff}.json.gz')['result'];gains[f'{fold}-{cutoff}']=j['correction']
            if j['new_population_fit']:new_fits+=sum(len(s['fits']) for s in j['cohort']['trace'])
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(people),'groups':groups,'reconstruction':reconstruction,'Dual_minus_Low':gap,
        'gains':gains,'individual':people,'new_fit_counts':{'population_H':new_fits,'early_target_H':len(people)*sum(c<100 for c in m['configuration']['cutoffs']),'shared_gain_fits':len(gains)},
        'limits':m['limits']}


def interval(d):return 'NA' if d['mean'] is None else f"{d['mean']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}]"


def report(root,s):
    lines=['MAB WINDOW OBSERVER AND BOUNDED CORRECTION',f"Participants {s['participants']}; engineering {s['engineering']}",'Lower choice loss and MAE are better; mismatch flags are heuristic, not diagnoses.','']
    for scope,g in s['groups']['all'].items():
        lines.extend([scope.upper(),'condition | choice NLL | Brier | RT NLL | flag rate | applied rate'])
        for v,r in g['models'].items():lines.append(v+' | '+' | '.join('NA' if r[k]['mean'] is None else f"{r[k]['mean']:.6f}" for k in ('choice_loss','brier','rt_loss','flag_rate','applied_rate')))
        for pair,r in g['paired'].items():lines.append(pair+': choice '+interval(r['choice_loss'])+'; value absolute error '+interval(r['value_abs_error']))
        lines.append('')
    lines.extend(['FULL TASK RECONSTRUCTION','condition | score MAE | score MAE delta vs baseline | mean applied rate'])
    for v,r in s['reconstruction'].items():lines.append(v+' | '+interval(r['score']['MAE'])+' | '+interval(r['score']['paired_MAE_vs_baseline'])+' | '+interval(r['applied_rate']['fresh_mean']))
    lines.extend(['','DUAL-MINUS-LOW'])
    for v,r in s['Dual_minus_Low'].items():lines.append(v+': '+str(r))
    lines.extend(['','NEW FIT COUNTS',str(s['new_fit_counts']),'','LIMITS',*s['limits']]);(root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
