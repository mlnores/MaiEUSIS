"""Participant-heldout prediction and full-task reconstruction summaries."""
from statistics import mean
import numpy as np
import demographic_profile_models as demo
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

METRICS=('choice_loss','brier','rt_loss','omission_loss','value_bias','value_abs_error','final_choice_loss','risk_calibration')


def summarize(root,m,actors,read_job):
    cfg=m['configuration'];individual=[];counts={'MAB_training_individual_fits':0,'MAB_test_individual_fits':0,'TBS_point_individual_fits':0,'TBS_test_individual_fits':0}
    for who in cfg['ids']:
        point=read_job(root/'jobs'/f'point-TBS-{who}.json.gz')['result'];counts['TBS_point_individual_fits']+=len(point['fits'])
    demographic_weights={}
    for task in ('MAB','TBS'):
        demographic_weights[task]={}
        for fold in range(cfg['folds']):
            for cutoff in cfg['cutoffs'][task]:
                train=read_job(root/'jobs'/f'train-{task}-{fold}-{cutoff}.json.gz')['result']
                if task=='MAB':counts['MAB_training_individual_fits']+=sum(len(s['fits']) for s in train['cohort_fit']['trace'])
                demographic_weights[task][f'{fold}-{cutoff}']={v:{'encoding':r['prior_regression']['encoding'],'weights':r['prior_regression']['weights'],
                    'omission_beta':r.get('omission',{}).get('beta')} for v,r in train['models'].items()}
        for who in cfg['ids']:
            value=read_job(root/'jobs'/f'evaluate-{task}-{who}.json.gz')['result'];primary={};rolling={};fresh={}
            for variant,r in value['models'].items():
                primary[variant]={k:r['primary'].get(k) for k in METRICS}
                rolling[variant]={k:mean(f[k] for f in r['forecasts'] if f.get(k) is not None) if any(f.get(k) is not None for f in r['forecasts']) else None for k in METRICS}
                fresh[variant]={}
                for key in r['fresh'][0]:
                    samples=[d[key] for d in r['fresh'] if d[key] is not None]
                    fresh[variant][key]={'mean':mean(samples) if samples else None,'draws':samples if key in ('score','attainment') else None}
                if variant!='reference':counts[f'{task}_test_individual_fits']+=len(r['fit_records'])
            individual.append({'task':task,'participant':who,'profile':value['profile'],'fold':value['fold'],'observed':value['observed'],
                'primary':primary,'rolling':rolling,'fresh':fresh})
    tasks={}
    for task in ('MAB','TBS'):
        rows=[r for r in individual if r['task']==task];groups={}
        for profile in ('all',*helper.PROFILES):
            people=[r for r in rows if profile=='all' or r['profile']==profile]
            groups[profile]={}
            for scope in ('primary','rolling'):
                groups[profile][scope]={'models':{v:{k:confidence.effect([p[scope][v][k] for p in people]) for k in METRICS} for v in demo.VARIANTS},
                    'paired_vs_pooled':{v:{k:confidence.effect([p[scope][v][k]-p[scope]['pooled'][k] for p in people
                        if p[scope][v][k] is not None and p[scope]['pooled'][k] is not None]) for k in METRICS} for v in demo.VARIANTS if v!='pooled'}}
        reconstruction={}
        for variant in demo.VARIANTS:
            reconstruction[variant]={}
            for key in rows[0]['fresh'][variant]:
                usable=[r for r in rows if r['observed'].get(key) is not None and r['fresh'][variant][key]['mean'] is not None]
                reconstruction[variant][key]={'MAE':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key]) for r in usable]),
                    'paired_MAE_vs_pooled':confidence.effect([abs(r['fresh'][variant][key]['mean']-r['observed'][key])-abs(r['fresh']['pooled'][key]['mean']-r['observed'][key]) for r in usable])}
        gaps={}
        if task=='MAB':
            dual=[r for r in rows if r['profile']=='Dual-regime'];low=[r for r in rows if r['profile']=='Low-expression']
            for variant in demo.VARIANTS:
                samples=np.mean([r['fresh'][variant]['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh'][variant]['score']['draws'] for r in low],axis=0)
                gaps[variant]={'observed':mean(r['observed']['score'] for r in dual)-mean(r['observed']['score'] for r in low),
                    'generated_mean':float(samples.mean()),'cohort_noise_interval95':np.quantile(samples,[.025,.975]).tolist(),'fraction_negative':float(np.mean(samples<0))}
        tasks[task]={'groups':groups,'reconstruction':reconstruction,'Dual_minus_Low':gaps}
    return {'manifest_sha256':m['sha256'],'engineering':m['engineering'],'participants':len(actors),'tasks':tasks,'fit_counts':counts,
        'demographic_weights':demographic_weights,'individual':individual,
        'intervals':'20,000 paired participant bootstrap resamples conditional on fitted cross-validation models; exploratory/unadjusted and not independent population/causal intervals.'}


def fmt(value):return 'NA' if value is None else f'{value:.6f}'
def interval(d):return fmt(d['mean'])+' ['+', '.join(fmt(v) for v in d['ci95'])+']' if d['mean'] is not None else 'NA'


def report(root,s,m):
    lines=['DEMOGRAPHIC-CONDITIONED SYNTHETIC PROFILES',f"Participants {s['participants']}; engineering {s['engineering']}; folds {m['configuration']['folds']}",
        'Population fits, demographic priors, centering and omission moderators exclude every person in the test fold.',
        'Each test person is adapted using their own prefix only. Full-history fits generate reconstruction tasks, not prospective forecasts.',
        'Primary comparisons are against pooled, using identical training people and budgets. Reference is the previous MAB pipeline or original TBS candidate.',
        'MAB reference population parameters use all-60 prefixes; it is descriptive, not the heldout-person comparison.',
        'Age is continuous per ten years; the source field is recorded Sex (f/m), not inferred gender identity. No score/profile ordering is optimized.',s['intervals'],'']
    for task,value in s['tasks'].items():
        for scope in ('primary','rolling'):
            r=value['groups']['all'][scope];lines.extend([task+' '+scope.upper(),'model | choice NLL | Brier | RT NLL | omission NLL | value bias | final-step NLL'])
            for variant,stats in r['models'].items():lines.append(variant+' | '+' | '.join(fmt(stats[k]['mean']) for k in ('choice_loss','brier','rt_loss','omission_loss','value_bias','final_choice_loss')))
            lines.append('Paired differences versus pooled (negative losses/absolute errors favor the candidate):')
            for variant,stats in r['paired_vs_pooled'].items():lines.append(variant+': '+'; '.join(k+' '+interval(stats[k]) for k in ('choice_loss','omission_loss','rt_loss','value_abs_error','final_choice_loss')))
            lines.append('')
        lines.extend([task+' FULL-TASK RECONSTRUCTION','model | score MAE | score MAE delta vs pooled | attainment MAE'])
        for variant,stats in value['reconstruction'].items():lines.append(variant+' | '+fmt(stats['score']['MAE']['mean'])+' | '+interval(stats['score']['paired_MAE_vs_pooled'])+' | '+fmt(stats.get('attainment',{}).get('MAE',{}).get('mean')))
        if task=='MAB':
            lines.append('Dual-minus-Low score gap (descriptive; observed +2070):')
            for variant,gap in value['Dual_minus_Low'].items():lines.append(variant+': '+str(gap))
        lines.append('')
    lines.extend(['FIT COUNTS',str(s['fit_counts']),'','LIMITATIONS',*m['limits']])
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
