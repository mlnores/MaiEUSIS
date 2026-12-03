"""Participant-first summaries for the frozen MAB progress comparison."""
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np

import mab_trend_models as trend
import tbs_feature_ablation as helper

METRICS=('choice_loss','brier','rt_loss','joint_loss','value_bias','value_abs_error')
BEHAVIOUR=('score','omission_rate','switch_rate','post_gain_stay','red_rate','recorded_rt_mean')
PAIRS=tuple((v,'H') for v in trend.VARIANTS if v!='H')+(
    ('choice_trend','rt_trend'),('both_trends','choice_trend'),('both_trends','rt_trend'))


@lru_cache(maxsize=12)
def resamples(n):return np.random.default_rng(20261201).integers(0,n,(20000,n))


def effect(values):
    x=np.asarray([v for v in values if v is not None],dtype=float)
    if not len(x):return {'n':0,'mean':None,'ci95':None}
    return {'n':len(x),'mean':float(x.mean()),'ci95':np.quantile(x[resamples(len(x))].mean(axis=1),[.025,.975]).tolist()}


def describe(values):
    x=np.asarray(values,dtype=float)
    return {'n':len(x),'mean':float(x.mean()),'sd':float(x.std()),'range':[float(x.min()),float(x.max())]}


def paired(rows,scope,first,second,metric):
    return effect([r[scope][first][metric]-r[scope][second][metric] for r in rows
        if r[scope][first][metric] is not None and r[scope][second][metric] is not None])


def forecast_summary(rows):
    groups={}
    for profile in ('all',*helper.PROFILES):
        people=[r for r in rows if profile=='all' or r['profile']==profile]
        groups[profile]={'n':len(people)}
        for scope in ('primary','rolling'):
            groups[profile][scope]={'models':{v:{k:effect([p[scope][v][k] for p in people]) for k in METRICS} for v in trend.VARIANTS},
                'paired':{f'{v} minus {base}':{k:paired(people,scope,v,base,k) for k in METRICS} for v,base in PAIRS}}
    return groups


def reconstruction(rows):
    groups={}
    for profile in ('all',*helper.PROFILES):
        people=[r for r in rows if profile=='all' or r['profile']==profile]
        groups[profile]={}
        for v in trend.VARIANTS:
            measures={}
            for key in BEHAVIOUR:
                usable=[r for r in people if r['observed'][key] is not None and r['fresh'][v][key]['mean'] is not None]
                measures[key]={'mean_error':effect([r['fresh'][v][key]['mean']-r['observed'][key] for r in usable]),
                    'MAE':effect([abs(r['fresh'][v][key]['mean']-r['observed'][key]) for r in usable]),
                    'coverage95':effect([float(r['fresh'][v][key]['interval95'][0]<=r['observed'][key]<=r['fresh'][v][key]['interval95'][1]) for r in usable])}
            groups[profile][v]=measures
    score_gaps={}
    for v in trend.VARIANTS:
        dual=[r for r in rows if r['profile']=='Dual-regime'];low=[r for r in rows if r['profile']=='Low-expression']
        observed=mean(r['observed']['score'] for r in dual)-mean(r['observed']['score'] for r in low)
        draws=np.mean([r['fresh'][v]['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh'][v]['score']['draws'] for r in low],axis=0)
        score_gaps[v]={'observed_Dual_minus_Low':observed,'actor_mean_Dual_minus_Low':float(draws.mean()),
            'cohort_noise_interval95':np.quantile(draws,[.025,.975]).tolist(),'fraction_at_least_observed':float(np.mean(draws>=observed))}
    return {'groups':groups,'score_gaps':score_gaps,
        'paired_score_MAE_vs_H':{v:effect([abs(r['fresh'][v]['score']['mean']-r['observed']['score'])-abs(r['fresh']['H']['score']['mean']-r['observed']['score']) for r in rows]) for v in trend.VARIANTS if v!='H'}}


def parameter_recovery(rows,key):
    # Average repeat estimates WITHIN each person before any across-person statistic.
    people=defaultdict(list)
    for row in rows:people[row['participant']].append(row)
    actual=np.array([mean(r['true_'+key] for r in p) for p in people.values()])
    estimated=np.array([mean(r['estimated_'+key] for r in p) for p in people.values()])
    correlation=float(np.corrcoef(actual,estimated)[0,1]) if actual.std()>1e-12 and estimated.std()>1e-12 else None
    active=np.abs(actual)>1e-12
    return {'participants':len(people),'repeats_per_person':sorted({len(p) for p in people.values()}),
        'truth':describe(actual),'estimate':describe(estimated),'bias':float(np.mean(estimated-actual)),
        'RMSE':float(np.sqrt(np.mean((estimated-actual)**2))),'correlation':correlation,
        'sign_accuracy_when_nonzero':float(np.mean(np.sign(actual[active])==np.sign(estimated[active]))) if active.any() else None}


def recovery_summary(rows):
    result={}
    for level in sorted({r['level'] for r in rows}):
        result[level]={}
        for structure in trend.STRUCTURES:
            selected=[r for r in rows if r['level']==level and r['structure']==structure]
            confusion={}
            for metric in ('choice_loss','joint_loss'):
                winners=Counter(min(trend.VARIANTS,key=lambda v:r['scores'][v][metric]) for r in selected)
                families=Counter()
                for v,n in winners.items():families['H' if v=='weak_H' else v]+=n
                confusion[metric]={'model_counts':dict(winners),'family_counts':dict(families),'total':len(selected),
                    'correct_family_fraction':families[structure]/len(selected)}
            # Candidate forecast averages are participant-first, even with repeated datasets.
            perperson=defaultdict(list)
            for r in selected:perperson[r['participant']].append(r)
            result[level][structure]={'selection':confusion,
                'choice_progress':parameter_recovery(selected,'choice_progress'),
                'rt_progress':parameter_recovery(selected,'rt_progress'),
                'forecast':{v:{k:effect([mean(r['scores'][v][k] for r in person if r['scores'][v][k] is not None)
                    for person in perperson.values() if any(r['scores'][v][k] is not None for r in person)])
                    for k in ('choice_loss','joint_loss','rt_loss','policy_RMSE')} for v in trend.VARIANTS}}
    return result


def summarize(root,manifest,actors,read_job):
    rows=[];fit_summary={};all_fits=[];folds=defaultdict(lambda:defaultdict(list))
    for cutoff in manifest['configuration']['cutoffs']:
        result=read_job(root/'jobs'/f'fit-{cutoff}.json.gz')['result'];fit_summary[str(cutoff)]={}
        for v,cohort in result['models'].items():
            fits=[f for round_ in cohort['trace'] for f in round_['fits'].values()];all_fits.extend(fits)
            fit_summary[str(cutoff)][v]={'fits':len(fits),'numerical_rescues':sum(f['numerical_rescue'] for f in fits),
                'bound_counts':dict(Counter(k for f in fits for k in f['boundary_parameters'])),
                'final_prior':cohort['final_prior'],
                'trends':{k:describe([f['parameters'][k] for f in cohort['actors'].values()]) for k in trend.extras(v)}}
    for index,actor in enumerate(actors):
        job=read_job(root/'jobs'/f'evaluate-{index}.json.gz')['result'];primary={};rolling={};fresh={};windows={}
        for v,r in job['models'].items():
            primary[v]={k:r['primary'][k] for k in METRICS}
            rolling[v]={k:mean(s[k] for s in r['forecasts'] if s[k] is not None) if any(s[k] is not None for s in r['forecasts']) else None for k in METRICS}
            fresh[v]={}
            for key in BEHAVIOUR:
                draws=[s[key] for s in r['fresh'] if s[key] is not None]
                fresh[v][key]={'mean':mean(draws) if draws else None,'interval95':np.quantile(draws,[.025,.975]).tolist() if draws else None,
                    'draws':draws if key=='score' else None}
            windows[v]=[{'first':w['first'],'last':w['last'],'observed':w['observed'],
                'mean':{key:mean(d[key] for d in w['draws'] if d[key] is not None) if any(d[key] is not None for d in w['draws']) else None for key in BEHAVIOUR}}
                for w in r['windows']]
            for s in r['forecasts']:folds[str(s['cutoff'])][v].append({k:s[k] for k in METRICS})
        rows.append({'participant':job['participant'],'profile':job['profile'],'observed':job['observed'],
            'primary':primary,'rolling':rolling,'fresh':fresh,'windows':windows})
    recovered=[];recovery_fit_count=0;recovery_rescues=0;recovery_bounds=Counter()
    for level in manifest['configuration']['recovery_levels']:
        for structure in trend.STRUCTURES:
            for repeat in range(manifest['configuration']['recovery_repeats_per_level']):
                key=f'recovery-{level}-{structure}-{repeat}'
                job=read_job(root/'jobs'/(key+'.json.gz'))['result']
                recovered.extend({**r,'level':level,'structure':structure,'repeat':repeat} for r in job['individual'])
                for cohort in job['fits'].values():
                    for round_ in cohort['trace']:
                        for f in round_['fits'].values():
                            recovery_fit_count+=1;recovery_rescues+=f['numerical_rescue'];recovery_bounds.update(f['boundary_parameters'])
    return {'manifest_sha256':manifest['sha256'],'engineering':manifest['engineering'],'participants':len(actors),
        'units':{'choice_loss':'nats per eligible choice','rt_loss':'nats per recorded response','joint_loss':'nats per elapsed trial',
            'primary_value_bias':'points over trials 151-200','rolling_value_bias':'points per 25-trial block, averaged within person',
            'value_bias_sign':'human conditional expected value minus actor conditional expected value',
            'bootstrap':'20,000 paired participant resamples; seed 20261201; no selection/shared-prior uncertainty'},
        'forecast':forecast_summary(rows),'rolling_folds':{cutoff:{v:{k:effect([r[k] for r in people]) for k in METRICS} for v,people in byv.items()} for cutoff,byv in folds.items()},
        'reconstruction':reconstruction(rows),'fit_scopes':fit_summary,'recovery':recovery_summary(recovered),
        'numerics':{'empirical_unique_fits':len(all_fits),'empirical_rescues':sum(f['numerical_rescue'] for f in all_fits),
            'recovery_unique_fits':recovery_fit_count,'recovery_rescues':recovery_rescues,'recovery_bound_counts':dict(recovery_bounds),
            'maximum_scalar_probability_error':max(f['reference_check']['maximum_probability_error'] for f in all_fits),
            'maximum_scalar_RT_location_error':max(f['reference_check']['maximum_RT_location_error'] for f in all_fits)},
        'individual':rows}


def fmt(value):return 'NA' if value is None else f'{value:.5f}'
def ci(value):return fmt(value['mean'])+' ['+', '.join(fmt(x) for x in value['ci95'])+']' if value['mean'] is not None else 'NA'


def report(root,result,manifest):
    lines=['MAB FIVE-MODEL PROGRESS AND POOLING COMPARISON',
        f"Participants: {result['participants']}; engineering: {manifest['engineering']}",
        'Completion requires VERIFICATION.json and complete/verified status.json.',
        'All parameters/shared locations refit on prefixes only. No assistance or actor promotion.',
        'Primary: original train 1-150, conditional forecasts 151-200; rolling: four next-25 forecasts after 100/125/150/175.',
        'All forecast means weight people equally. Rolling folds are averaged within person before uncertainty.',
        'Primary and rolling evaluations overlap; they are not independent replications.',
        'Choice, RT and joint losses have different denominators. Lower is better for loss/absolute error; signed value bias is descriptive.',
        'Intervals: paired/participant bootstrap, 20,000 resamples; exploratory, unadjusted, excludes shared-fit uncertainty.','']
    for scope in ('primary','rolling'):
        lines.extend([scope.upper()+' FORECASTS (all participants)',
            'model | choice NLL | Brier | RT NLL | joint NLL | value bias | absolute value error'])
        for v,stats in result['forecast']['all'][scope]['models'].items():lines.append(v+' | '+' | '.join(fmt(stats[k]['mean']) for k in METRICS))
        lines.append('Paired differences: candidate minus comparator (mean [participant 95% CI])')
        for pair,stats in result['forecast']['all'][scope]['paired'].items():
            lines.append(pair+': '+ '; '.join(k+' '+ci(stats[k]) for k in ('choice_loss','rt_loss','value_bias','value_abs_error')))
        lines.append('')
    lines.extend(['FULL-HISTORY RECONSTRUCTION (separate descriptive evaluation)',
        'model | score MAE | switch MAE | red MAE | RT mean MAE (ms) | score interval coverage | Dual-Low actor mean'])
    for v,stats in result['reconstruction']['groups']['all'].items():
        lines.append(v+' | '+' | '.join(fmt(x) for x in (stats['score']['MAE']['mean'],stats['switch_rate']['MAE']['mean'],stats['red_rate']['MAE']['mean'],
            stats['recorded_rt_mean']['MAE']['mean'],stats['score']['coverage95']['mean'],result['reconstruction']['score_gaps'][v]['actor_mean_Dual_minus_Low'])))
    lines.extend(['No score/profile ordering was used for fitting or model selection.','', 'RECOVERY: fractions selecting the correct generating family',
        'Weak H counts as static H; it is a fitting procedure, not a distinct mechanism.',
        'level | truth | choice-loss selection | joint-loss selection | choice slope r / RMSE | RT slope r / RMSE'])
    for level,structures in result['recovery'].items():
        for structure,r in structures.items():
            lines.append(' | '.join((level,structure,fmt(r['selection']['choice_loss']['correct_family_fraction']),fmt(r['selection']['joint_loss']['correct_family_fraction']),
                fmt(r['choice_progress']['correlation'])+' / '+fmt(r['choice_progress']['RMSE']),fmt(r['rt_progress']['correlation'])+' / '+fmt(r['rt_progress']['RMSE']))))
    lines.extend(['Slopes assessed from both-trends fits, averaging repeat estimates within each participant before correlation/RMSE.',
        'Selection counts use participant datasets for descriptive confusion only; repeated datasets do not create independent people.',
        'Empirical recovery uses fitted full-history point estimates. Fixed-signal recovery uses balanced signed .75 slopes, independently assigned for choice and RT.',
        '', 'FITTING NUMERICS',str(result['numerics']),'','LIMITATIONS',*manifest['limits']])
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
