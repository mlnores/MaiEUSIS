"""Conditional stay measurements and participant-first prediction/fidelity."""
from statistics import mean
import numpy as np
import mab_combined_models as models
import mab_set_summary as source_summary
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

METRICS=('choice_loss','brier','rt_loss','omission_loss','value_bias','value_abs_error')
PAIRS=tuple([('member','H'),*[(v,'member') for v in models.VARIANTS[2:]],('combined','demo_window'),('combined','belief_window'),('combined','demo_belief'),('combined_always','combined'),('combined_demo_head','combined')])


def cells(model,history,states,probabilities,first,last):
    count=np.zeros(18,dtype=int);stay=np.zeros(18,dtype=int);expected=np.zeros(18)
    for row,state,p in zip(history,states,probabilities):
        if not first<=row['index']<=last or row['timed_out'] or not row['choice_eligible']:continue
        a=model.ARMS.index(row['choice'])
        for k,(mask,run) in enumerate(zip(state['masks'],state['runs'])):
            if not mask or not run:continue
            j=k*6+abs(run)-1+(0 if run>0 else 3);count[j]+=1;stay[j]+=bool(mask&(1<<a));expected[j]+=sum(p[b] for b in range(6) if mask&(1<<b))
    return {'opportunities':count.tolist(),'stays':stay.tolist(),'predicted_mass_sum':expected.tolist()}


def age_cells(model,history,states,probabilities,first,last):
    count=np.zeros(18,dtype=int);stay=np.zeros(18,dtype=int);expected=np.zeros(18)
    for row,state,p in zip(history,states,probabilities):
        if not first<=row['index']<=last or row['timed_out'] or not row['choice_eligible']:continue
        action=model.ARMS.index(row['choice'])
        for k,(mask,age) in enumerate(zip(state['masks'],state['ages'])):
            if not mask:continue
            j=k*6+models.age_code(age);count[j]+=1;stay[j]+=bool(mask&(1<<action));expected[j]+=sum(p[a] for a in range(6) if mask&(1<<a))
    return {'opportunities':count.tolist(),'stays':stay.tolist(),'predicted_mass_sum':expected.tolist()}


def cell_summary(rows,role,age=False):
    idx=confidence.resamples(len(rows));result=[]
    field='age_cells' if age else 'cells'
    count=np.array([r[field][role]['H']['opportunities'] for r in rows]);stays=np.array([r[field][role]['H']['stays'] for r in rows])
    for j in range(18):
        n=int(count[:,j].sum());y=int(stays[:,j].sum());den=count[:,j][idx].sum(axis=1);num=stays[:,j][idx].sum(axis=1);available=den>0
        interval=np.quantile(num[available]/den[available],[.025,.975]).tolist() if np.any(available) else None
        result.append({'set_size':j//6+1,'event':(models.AGE_LABELS if age else models.EVENTS)[j%6],'opportunities':n,'stays':y,'participants_with_data':int(np.sum(count[:,j]>0)),
            'observed_probability':y/n if n else None,'participant_bootstrap_ci95':interval,'nonempty_bootstrap_draws':int(available.sum()),
            'predicted_probability':{v:sum(r[field][role][v]['predicted_mass_sum'][j] for r in rows)/n if n else None for v in models.VARIANTS}})
    return result


def summarize(root,m,read_job):
    people=[]
    for who in m['configuration']['ids']:
        j=read_job(root/'jobs'/('evaluate-'+who+'.json.gz'))['result'];row={k:j[k] for k in ('participant','profile','fold','observed','cells','age_cells')};row.update(primary={},rolling={},late={},outside={},fresh={},observer_rates={})
        for v,r in j['models'].items():
            row['primary'][v]={k:r['primary'][k] for k in METRICS};row['rolling'][v]={k:mean(s[k] for s in r['forecasts'] if s[k] is not None) if any(s[k] is not None for s in r['forecasts']) else None for k in METRICS}
            for scope in ('late','outside'):
                blocks=[s for s in r['forecasts'] if (s['cutoff']==150)==(scope=='late')]
                row[scope][v]={k:mean(s[k] for s in blocks if s[k] is not None) if any(s[k] is not None for s in blocks) else None for k in METRICS}
            row['observer_rates'][v]=r['observer_rates']
            row['fresh'][v]={k:{'mean':mean(d[k] for d in r['fresh'] if d[k] is not None) if any(d[k] is not None for d in r['fresh']) else None,
                'draws':[d[k] for d in r['fresh']] if k=='score' else None} for k in r['fresh'][0]}
        people.append(row)
    groups={}
    for profile in ('all',*helper.PROFILES):
        rows=[p for p in people if profile=='all' or p['profile']==profile];groups[profile]={}
        for scope in ('primary','rolling','late','outside'):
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
        'cells':{role:cell_summary(people,role) for role in ('full','primary')},'age_cells':{role:cell_summary(people,role,True) for role in ('full','primary')},'pooled_coefficients':gains,'individual':people,
        'observer_rates':{v:{k:confidence.effect([r['observer_rates'][v][k] for r in people]) for k in people[0]['observer_rates'][v]} for v in models.VARIANTS},
        'fit_counts':{'demographic_training_H':len(gains)*48,'pooled_coefficients':len(gains)*3,'training_person_coefficients':len(gains)*48*4,'observer_gains':len(gains)*4,'individual_coefficients':len(people)*len(m['configuration']['cutoffs'])*3},'limits':m['limits']}


def interval(d):return 'NA' if d['mean'] is None else f"{d['mean']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}]"


def report(root,s):
    lines=['MAB COMBINED ACTOR FACTORIAL',f"Participants {s['participants']}; engineering {s['engineering']}",'combined minus member and leave-one-component-out are the main contrasts. Lower loss/error is better.','']
    for scope,g in s['groups']['all'].items():
        lines.extend([scope.upper(),'model | choice NLL | Brier | RT NLL | omission NLL | value bias'])
        for v,r in g['models'].items():lines.append(v+' | '+' | '.join('NA' if r[k]['mean'] is None else f"{r[k]['mean']:.6f}" for k in METRICS[:5]))
        for pair,r in g['paired'].items():lines.append(pair+': choice '+interval(r['choice_loss'])+'; Brier '+interval(r['brier'])+'; value absolute '+interval(r['value_abs_error']))
        lines.append('')
    lines.extend(['FULL TASK RECONSTRUCTION','model | score MAE | score MAE delta vs H | score MAE delta vs member'])
    for v,r in s['reconstruction'].items():lines.append(v+' | '+interval(r['score']['MAE'])+' | '+interval(r['score']['paired_MAE_vs_H'])+' | '+interval(r['score']['paired_MAE_vs_member']))
    lines.extend(['','DUAL-MINUS-LOW'])
    for v,r in s['Dual_minus_Low'].items():lines.append(v+': '+str(r))
    for label,role,rows in [(label,role,rows) for label,key in (('OUTCOME','cells'),('DURATION','age_cells')) for role,rows in s[key].items()]:
        lines.extend(['',role.upper()+' '+label+' EMPIRICAL STAY CELLS','k | outcome run or age | opportunities | people | observed P(stay) | person-bootstrap95 | H predicted | combined predicted'])
        for r in rows:lines.append(' | '.join(str(x) for x in (r['set_size'],r['event'],r['opportunities'],r['participants_with_data'],r['observed_probability'],r['participant_bootstrap_ci95'],r['predicted_probability']['H'],r['predicted_probability']['combined'])))
    lines.extend(['','FIT COUNTS',str(s['fit_counts']),'','LIMITS',*s['limits']]);(root/'REPORT.txt').write_text('\n'.join(lines)+'\n')

