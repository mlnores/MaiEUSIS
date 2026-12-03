"""Participant-first empirical and whole-cohort omission-recovery summaries."""
from collections import Counter
from statistics import mean,stdev

import numpy as np
import mab_omission_model as head
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

METRICS=('omission_loss','omission_brier','expected_omissions','count_bias','value_bias','value_abs_error',
    'responded_choice_component','omission_component','omission_abs_component','choice_loss','brier','rt_loss','joint_loss')
PAIRS=(('constant','archived_H'),('shared_time','archived_H'),('shared_time','constant'))
BEHAVIOUR=('score','omission_rate','switch_rate','post_gain_stay','red_rate','recorded_rt_mean')


def empirical(rows):
    groups={}
    for profile in ('all',*helper.PROFILES):
        people=[p for p in rows if profile=='all' or p['profile']==profile];groups[profile]={'participants':len(people)}
        for scope in ('primary','rolling'):
            groups[profile][scope]={'models':{v:{k:confidence.effect([p[scope][v][k] for p in people]) for k in METRICS} for v in head.VARIANTS},
                'paired':{f'{v} minus {base}':{k:confidence.effect([p[scope][v][k]-p[scope][base][k] for p in people
                    if p[scope][v][k] is not None and p[scope][base][k] is not None]) for k in METRICS} for v,base in PAIRS}}
            groups[profile][scope]['total_expected_omissions']={v:sum(p[scope][v]['expected_omissions'] for p in people) for v in head.VARIANTS}
        groups[profile]['observed_primary_omissions']=sum(p['primary_observed_omissions'] for p in people)
    return groups


def reconstruction(rows):
    return {v:{key:{'mean_error':confidence.effect([p['fresh'][v][key]['mean']-p['observed'][key] for p in rows
            if p['observed'][key] is not None and p['fresh'][v][key]['mean'] is not None]),
        'MAE':confidence.effect([abs(p['fresh'][v][key]['mean']-p['observed'][key]) for p in rows
            if p['observed'][key] is not None and p['fresh'][v][key]['mean'] is not None])} for key in BEHAVIOUR} for v in head.VARIANTS}


def reference(values):
    a=np.asarray(values,dtype=float)
    return {'cohorts':len(a),'mean':float(a.mean()),'interval95':np.quantile(a,[.025,.975]).tolist(),
        'mean_MonteCarlo_SE':stdev(a)/len(a)**.5 if len(a)>1 else None}


def recovery_summary(cases):
    result={}
    for family in head.FAMILIES:
        selected=[c for c in cases if c['family']==family];truth=selected[0]['true_slope'];estimates=[c['estimated_slope'] for c in selected]
        deltas=[mean(p['scores']['shared_time']['omission_loss']-p['scores']['constant']['omission_loss'] for p in c['individual']) for c in selected]
        result[family]={'true_slope':truth,'estimated_slope':reference(estimates),
            'slope_bias':mean(e-truth for e in estimates),'slope_RMSE':float(np.sqrt(np.mean((np.array(estimates)-truth)**2))),
            'slope_sign_accuracy':mean(bool(np.sign(e)==np.sign(truth)) for e in estimates) if truth!=0 else None,
            'fraction_shared_time_wins_heldout_omission_loss':mean(d<0 for d in deltas),
            'paired_omission_loss_shared_minus_constant':reference(deltas),
            'models':{v:{k:reference([mean(p['scores'][v][k] for p in c['individual']) for c in selected])
                for k in ('omission_loss','omission_brier','count_bias','omission_component','probability_RMSE')} for v in ('constant','shared_time','known_process')}}
    return result


def summarize(root,m,actors,read_job):
    def job(key):return read_job(root/'jobs'/(key+'.json.gz'))['result']
    fits={};rounds=[];rows=[];folds={};cfg=m['configuration']
    for cutoff in cfg['cutoffs']:
        value=job(f'fit-{cutoff}');fits[str(cutoff)]=value['models']
        rounds.extend(r for f in value['models'].values() for r in f['trace'])
    for index,actor in enumerate(actors):
        value=job(f'evaluate-{index}');primary={};rolling={};fresh={};windows={}
        for variant,r in value['models'].items():
            primary[variant]={k:r['primary'][k] for k in METRICS}
            rolling[variant]={k:mean(s[k] for s in r['forecasts'] if s[k] is not None) if any(s[k] is not None for s in r['forecasts']) else None for k in METRICS}
            fresh[variant]={}
            for key in BEHAVIOUR:
                draws=[s[key] for s in r['fresh'] if s[key] is not None]
                fresh[variant][key]={'mean':mean(draws) if draws else None,'interval95':np.quantile(draws,[.025,.975]).tolist() if draws else None,
                    'draws':draws if key in ('score','omission_rate') else None}
            windows[variant]=[{'first':w['first'],'last':w['last'],'observed':w['observed'],
                'mean':{key:mean(d[key] for d in w['draws'] if d[key] is not None) if any(d[key] is not None for d in w['draws']) else None for key in BEHAVIOUR}}
                for w in r['windows']]
            for score in r['forecasts']:folds.setdefault(str(score['cutoff']),{}).setdefault(variant,[]).append({k:score[k] for k in METRICS})
        for scope in (primary,rolling):
            for variant in head.VARIANTS:
                for key in ('choice_loss','brier','rt_loss','responded_choice_component'):
                    helper.require(scope[variant][key]==scope['archived_H'][key],'Conditional choice/RT/value component changed')
        rows.append({'participant':value['participant'],'profile':value['profile'],'observed':value['observed'],
            'primary_observed_omissions':value['models']['archived_H']['primary']['observed_omissions'],
            'primary':primary,'rolling':rolling,'fresh':fresh,'windows':windows})
    cases=[]
    for family in head.FAMILIES:
        for repeat in range(cfg['recovery_cohorts_per_family']):
            value=job(f'recovery-{family}-{repeat}')
            retained=('omission_loss','omission_brier','count_bias','omission_component','probability_RMSE')
            cases.append({'family':family,'true_slope':value['true_slope'],'estimated_slope':value['estimated_slope'],
                'individual':[{'scores':{v:{k:score[k] for k in retained} for v,score in person['scores'].items()}} for person in value['individual']]})
            rounds.extend(r for fitted in value['fits'].values() for r in fitted['trace'])
    boot=[]
    for index in range(cfg['bootstrap_refits']):
        value=job(f'bootstrap-{index}');rounds.extend(value['fit']['trace'])
        boot.append({'index':index,'slope':value['fit']['slope'],'future_expected_omissions_in_resampled_cohort':value['future_expected_omissions_in_resampled_cohort']})
    slope=np.array([b['slope'] for b in boot]);count=np.array([b['future_expected_omissions_in_resampled_cohort'] for b in boot])
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(actors),'conditional_policy_RT_invariance_verified':True,
        'units':{'omission_loss':'nats per elapsed trial','omission_brier':'squared probability error per elapsed trial',
            'value_bias':'observed chosen expected value minus actor expected value, points; primary 50 trials, rolling mean per 25-trial block',
            'count_bias':'predicted minus observed omissions per person; primary 50 trials, rolling mean per 25-trial block',
            'fixed_head_intervals':'20,000 paired participant bootstrap resamples, seed 20261201, without shared-fit uncertainty',
            'refit_intervals':'Separate cluster bootstrap refits from first 150 trials only; frozen H choice/RT parameters; not independent validation'},
        'empirical':empirical(rows),'rolling_folds':{c:{v:{k:confidence.effect([p[k] for p in people]) for k in METRICS} for v,people in byv.items()} for c,byv in folds.items()},
        'fit_scopes':fits,'reconstruction':reconstruction(rows),
        'paired_fresh_score_MAE_vs_H':{v:confidence.effect([abs(r['fresh'][v]['score']['mean']-r['observed']['score'])-abs(r['fresh']['archived_H']['score']['mean']-r['observed']['score']) for r in rows]) for v in ('constant','shared_time')},
        'recovery':recovery_summary(cases),'cluster_bootstrap':{'refits':len(boot),'slope_mean':float(slope.mean()),'slope_interval95':np.quantile(slope,[.025,.975]).tolist(),
            'fraction_negative_slope':float(np.mean(slope<0)),'future_expected_omissions_resampled_cohort_interval95':np.quantile(count,[.025,.975]).tolist(),'individual':boot},
        'numerics':{'cohort_optimization_rounds':len(rounds),'intercept_solution_records':sum(len(r['intercepts']) for r in rounds),
            'maximum_KKT_projected_gradient':max(r['projected_gradient_max'] for r in rounds),
            'shared_slope_bound_contacts':sum(r['slope_at_bound'] for r in rounds),'intercept_bound_contacts':sum(len(r['intercept_bound_indices']) for r in rounds)},
        'individual':rows}


def number(x):return 'NA' if x is None else f'{x:.6f}'
def interval(d):return number(d['mean'])+' ['+', '.join(number(x) for x in d['ci95'])+']' if d['mean'] is not None else 'NA'


def report(root,s,m):
    lines=['MAB SHARED TIMEOUT PROBABILITY: CONTROLLED COMPARISON',
        f"Participants: {s['participants']}; engineering: {m['engineering']}",
        'Completion requires complete/verified status and VERIFICATION.json.',
        'H choice/recorded-RT parameters are fixed at matching source prefixes. Only omission heads are refitted.',
        'A shared slope in log odds is signed, prior mean zero/SD 2, bounds [-8,8]; individual intercept priors retain SD 1.',
        'Primary: train 1-150, forecast 151-200. Rolling: next 25 after 100/125/150/175, averaged within person.',
        'Primary and rolling data overlap. Bootstrap intervals on fixed heads exclude shared-fit uncertainty; the separate cluster bootstrap refits the head.',
        'Losses: lower is better. Value bias is signed/descriptive, with positive observed choice value above the actor forecast.','']
    for scope in ('primary','rolling'):
        group=s['empirical']['all'][scope]
        lines.extend([scope.upper(),'model | omission NLL | omission Brier | expected omissions (cohort) | count bias/person | value bias | omission component | absolute value error'])
        for v,r in group['models'].items():
            lines.append(v+' | '+' | '.join(number(x) for x in (r['omission_loss']['mean'],r['omission_brier']['mean'],group['total_expected_omissions'][v],
                r['count_bias']['mean'],r['value_bias']['mean'],r['omission_component']['mean'],r['value_abs_error']['mean'])))
        lines.append('Paired differences (candidate minus comparator), participant 95% bootstrap intervals:')
        for pair,r in group['paired'].items():lines.append(pair+': '+'; '.join(k+' '+interval(r[k]) for k in ('omission_loss','omission_brier','value_bias','omission_component','value_abs_error')))
        lines.append('')
    lines.extend([f"Observed final-50 omissions: {s['empirical']['all']['observed_primary_omissions']}",
        'Conditional choice/Brier/RT forecasts and responded-choice value components are exactly invariant across heads.',
        '', 'FITTED SHARED SLOPE BY PREFIX'])
    for cutoff,fits in s['fit_scopes'].items():lines.append(cutoff+': '+number(fits['shared_time']['slope']))
    boot=s['cluster_bootstrap'];lines.extend(['','PARTICIPANT CLUSTER BOOTSTRAP REFITS',
        f"Refits {boot['refits']}; shared-slope mean {number(boot['slope_mean'])}; 95% percentile interval {boot['slope_interval95']}; fraction negative {number(boot['fraction_negative_slope'])}.",
        'Bootstrap refits use prefixes only and keep H choice/RT parameters fixed. Intercepts/pooled location and shared slope are refitted for each resampled cohort.',
        '', 'SPARSE-EVENT SYNTHETIC RECOVERY (whole cohorts are the units)',
        'family | true slope | mean fitted slope | slope RMSE | sign accuracy | fraction shared wins future omission NLL | mean future NLL delta'])
    for family,r in s['recovery'].items():lines.append(' | '.join((family,number(r['true_slope']),number(r['estimated_slope']['mean']),number(r['slope_RMSE']),
        number(r['slope_sign_accuracy']),number(r['fraction_shared_time_wins_heldout_omission_loss']),number(r['paired_omission_loss_shared_minus_constant']['mean']))))
    lines.extend(['Known signed generators preserve each full-H actor\'s expected total full-task timeout count; only timing changes. Empirical generator uses the full fitted omission head.',
        'Each generating family uses matched noise and fixed H policy/RT point estimates. Known-process forecasts exist only in generated data.',
        'Recovery frequencies and cohort reference intervals are conditional descriptive checks, not new human evidence or formal p-values.',
        '', 'FULL-HISTORY RECONSTRUCTION', 'model | score MAE | omission-rate MAE | switch MAE | RT mean MAE (ms)'])
    for v,r in s['reconstruction'].items():lines.append(v+' | '+' | '.join(number(r[k]['MAE']['mean']) for k in ('score','omission_rate','switch_rate','recorded_rt_mean')))
    lines.extend(['Different sampled omissions change later learning/choices even though the choice-policy parameters are held fixed.',
        '', 'NUMERICAL CHECKS',str(s['numerics']),'','LIMITATIONS',*m['limits']])
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
