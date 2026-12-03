"""Score-target reconstruction and explicit behavioural/distributional costs."""
from functools import lru_cache
from statistics import mean
import numpy as np
from scipy.stats import wasserstein_distance
import mab_score_priority_models as models
import tbs_feature_ablation as helper

PAIRS=tuple([(v,'member') for v in models.VARIANTS[1:]]+[('moderate','mild'),('score_mean','moderate'),('score_run','score_mean')])


@lru_cache(maxsize=12)
def resamples(n):return np.random.default_rng(20261203).integers(0,n,(20000,n))


def effect(values):
    x=np.array([v for v in values if v is not None],dtype=float)
    return {'n':len(x),'mean':float(x.mean()),'ci95':np.quantile(x[resamples(len(x))].mean(axis=1),[.025,.975]).tolist()} if len(x) else {'n':0,'mean':None,'ci95':None}


def summarize(root,m,read_job):
    people=[];calibration_paths=0;candidate_counts=[]
    for who in m['configuration']['ids']:
        t=read_job(root/'jobs'/f'evaluate-{who}.json.gz')['result'];c=read_job(root/'jobs'/f'calibrate-{who}.json.gz')['result'];calibration_paths+=len(c['candidates'])*c['calibration_repeats'];candidate_counts.append(len(c['candidates']));row={k:t[k] for k in ('participant','profile','target_score','observed')};row.update(metrics={},score_draws={},fits=c['fits'])
        for variant,r in t['models'].items():
            draws=r['fresh'];scores=np.array([d['score'] for d in draws]);target=t['target_score'];metrics={'score_MAE':float(abs(scores.mean()-target)),'single_run_score_MAE':float(np.abs(scores-target).mean()),'score_SD':float(scores.std(ddof=1)),
                'within500':float(np.mean(np.abs(scores-target)<=500)),'within1000':float(np.mean(np.abs(scores-target)<=1000)),'historical_choice_loss':r['historical_choice_loss'],'historical_brier':r['historical_brier'],'historical_TV':r['historical_mean_total_variation'],'weight':r['fit']['weight']}
            for key in ('switch_rate','post_gain_stay','red_rate','omission_rate','recorded_rt_mean'):
                available=[d[key] for d in draws if d[key] is not None];metrics[key+'_MAE']=abs(mean(available)-t['observed'][key]) if available and t['observed'].get(key) is not None else None
            row['metrics'][variant]=metrics;row['score_draws'][variant]=scores.tolist()
        people.append(row)
    groups={}
    for profile in ('all',*helper.PROFILES):
        rows=[p for p in people if profile=='all' or p['profile']==profile];groups[profile]={'models':{v:{k:effect([p['metrics'][v][k] for p in rows]) for k in people[0]['metrics'][v]} for v in models.VARIANTS},
            'paired':{a+' minus '+b:{k:effect([p['metrics'][a][k]-p['metrics'][b][k] for p in rows if p['metrics'][a][k] is not None and p['metrics'][b][k] is not None]) for k in people[0]['metrics'][a]} for a,b in PAIRS}}
    gap={};distribution={};dual=[p for p in people if p['profile']=='Dual-regime'];low=[p for p in people if p['profile']=='Low-expression'];observed=np.array([p['target_score'] for p in people])
    for variant in models.VARIANTS:
        if dual and low:
            samples=np.mean([p['score_draws'][variant] for p in dual],axis=0)-np.mean([p['score_draws'][variant] for p in low],axis=0)
            gap[variant]={'observed':mean(p['target_score'] for p in dual)-mean(p['target_score'] for p in low),'generated_mean':float(samples.mean()),'cohort_noise_interval95':np.quantile(samples,[.025,.975]).tolist(),'fraction_negative':float(np.mean(samples<0))}
        else:gap[variant]={'observed':None,'generated_mean':None,'cohort_noise_interval95':None,'fraction_negative':None}
        pooled=np.concatenate([p['score_draws'][variant] for p in people]);means=np.mean([p['score_draws'][variant] for p in people],axis=1)
        distribution[variant]={'observed_score_SD':float(observed.std(ddof=1)),'pooled_generated_score_SD':float(pooled.std(ddof=1)),'generated_person_means_SD':float(means.std(ddof=1)),'empirical_vs_pooled_Wasserstein':float(wasserstein_distance(observed,pooled))}
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(people),'groups':groups,'Dual_minus_Low':gap,'cohort_distribution':distribution,'individual':people,
        'counts':{'calibration_jobs':len(people),'evaluation_jobs':len(people),'calibration_candidates':sum(candidate_counts),'calibration_candidate_count_range':[min(candidate_counts),max(candidate_counts)],'calibration_trajectories':calibration_paths,'evaluation_trajectories':len(people)*len(models.VARIANTS)*m['configuration']['evaluation_repeats']},'limits':m['limits']}


def interval(d):return 'NA' if d['mean'] is None else f"{d['mean']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}]"


def report(root,s):
    lines=['MAB SCORE-FIRST CONDITIONAL RECONSTRUCTION',f"Participants{s['participants']}; engineering{s['engineering']}",'Targets are known empirical totals; validation RNG is independent, not independent human outcomes.','',
        'model | mean-score MAE | per-run score MAE | historical choice NLL | switching MAE | mean weight']
    for v,r in s['groups']['all']['models'].items():lines.append(v+' | '+' | '.join(interval(r[k]) for k in ('score_MAE','single_run_score_MAE','historical_choice_loss','switch_rate_MAE','weight')))
    lines.extend(['','PAIRED DIFFERENCES'])
    for pair,r in s['groups']['all']['paired'].items():lines.append(pair+': mean-score MAE '+interval(r['score_MAE'])+'; per-run MAE '+interval(r['single_run_score_MAE'])+'; historical NLL '+interval(r['historical_choice_loss']))
    lines.extend(['','DUAL-MINUS-LOW',*[v+': '+str(r) for v,r in s['Dual_minus_Low'].items()],'','COHORT DISTRIBUTION',*[v+': '+str(r) for v,r in s['cohort_distribution'].items()],'','COUNTS',str(s['counts']),'','LIMITS',*s['limits']]);(root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
