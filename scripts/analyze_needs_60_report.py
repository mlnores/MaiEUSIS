#!/usr/bin/env python3
"""Recompute the common-60 report tables, preserving all received files."""
import argparse
import collections
import csv
import itertools
import json
import math
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
ARMS=('A','C','D','E','F','E_prior','F_prior','E_needs','F_needs')
METRICS=('score','switch_rate','post_positive_stay','post_nonpositive_switch','stable_exploration','volatile_exploration')
EMPIRICAL_KEYS=('MAB_FinalAccumulatedPoints','MAB_SwitchRate_Overall','MAB_PostPositiveStayRate_Overall','MAB_PostNonPositiveSwitchRate_Overall','MAB_ExplorationRate_Stable','MAB_ExplorationRate_Volatile')


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import audit_needs_60_report as audit
    audit.initialize(root);R=audit.R;read=audit.read;close=audit.close
    m=read(root/'assistance/manifest.json');actors=read(root/'assistance/participants.json');cached=read(root/'assistance/analysis.json')
    jobs=[read(p) for p in sorted((root/'assistance/jobs').glob('*/result.json'))]
    with tempfile.TemporaryDirectory(prefix='needs-summary-',dir=out) as tmp:
        computed=R.analyse(Path(tmp),m,actors,jobs)
    old={k:v for k,v in cached.items() if k!='updated_at_utc'};new={k:v for k,v in computed.items() if k!='updated_at_utc'}
    close(old,new,'recomputed assistance analysis')
    baseline={(x['participant'],x['repeat'],x['task']):x for x in read(root/'assistance/baseline_audit.json')}
    baseline_checks=0;coverage=collections.Counter()
    for path in sorted((root/'assistance/jobs').glob('*/result.json')):
        job=read(path)
        for item in job['checkpoints']:
            if not item['file'].endswith('-A.json.gz'):continue
            record=R.read_gzip(path.parent/item['file']);run=record['run'];ref=baseline[(run['participant'],run['repeat'],run['task'])]
            assert R.pilot.fingerprint([(t['index'],t['choice'],t['outcome']) for t in run['trials']])==ref['trajectory_sha256']
            assert R.pilot.fingerprint([t['assisted_probabilities'] for t in run['trials']])==ref['distribution_sha256']
            assert run['metrics']==ref['metrics'];baseline_checks+=1
            if run['task']=='TBS':
                for probe in run['content_probes']:coverage[str(probe['evaluation']['remaining'])+'|'+probe['style']+'|'+str(probe['delivered'])]+=1
    assert baseline_checks==720 and {int(k.split('|')[0]) for k in coverage}=={1,5}
    auditdir=out.parent/'audit';auditdir.mkdir(exist_ok=True)
    (auditdir/'baseline_and_probe_coverage.json').write_text(json.dumps({'independent_A_trajectories_verified':baseline_checks,'tbs_probe_remaining_choices':dict(coverage)},indent=2)+'\n')
    print('Recomputed all assistance contrasts, preservation and probe aggregates.',flush=True)
    sessions=[r for j in jobs for r in j['rows']]
    absolute=[]
    for a in actors:
        for task in R.TASKS:
            for arm in ARMS:
                rr=[r for r in sessions if (r['participant'],r['task'],r['condition'])==(a['id'],task,arm)]
                assert len(rr)==6
                values=[r['primary_total']*(1 if task=='MAB' else 100/24) for r in rr]
                absolute.append({'participant':a['id'],'profile':a['original_profile'],'split':a['provenance']['split'],'task':task,'condition':arm,
                                 'mean_primary':st.mean(values),'mcse':st.stdev(values)/math.sqrt(6),
                                 'mean_prompts':st.mean(r['interventions'] for r in rr),'primary_total':sum(r['primary_total'] for r in rr)})
    # Integer totals define exact ties after averaging repetitions.
    rankings=[];rank_counts=[]
    for task in R.TASKS:
        counts={a:[0.]*9 for a in ARMS};jointbest=collections.Counter();strictbest=collections.Counter()
        for actor in actors:
            rr=[r for r in absolute if r['participant']==actor['id'] and r['task']==task]
            levels=sorted({r['primary_total'] for r in rr},reverse=True);position=0
            for level in levels:
                tied=[r['condition'] for r in rr if r['primary_total']==level];ranks=list(range(position+1,position+len(tied)+1))
                for arm in tied:
                    for rank in ranks:counts[arm][rank-1]+=1/len(tied)
                    rankings.append({'participant':actor['id'],'profile':actor['original_profile'],'task':task,'condition':arm,
                                     'best_rank':ranks[0],'worst_rank':ranks[-1],'tied_conditions':len(tied),'mean_rank':st.mean(ranks)})
                    if position==0:jointbest[arm]+=1;strictbest[arm]+=len(tied)==1
                position+=len(tied)
        for arm in ARMS:
            rank_counts.append({'task':task,'condition':arm,'joint_best_actors':jointbest[arm],'sole_best_actors':strictbest[arm],
                                **{f'rank_{j+1}':v for j,v in enumerate(counts[arm])}})
            assert math.isclose(sum(counts[arm]),60)
        assert all(math.isclose(sum(counts[a][j] for a in ARMS),60) for j in range(9))
    # MAB diagnostic draws and original human records.
    f=read(root/'fidelity/analysis.json');fm=read(root/'fidelity/manifest.json');data=root/'provenance/empirical'
    observations=read(data/'observations.json');cohort=read(data/'cohort.json');source=read(data/'source_measures.json')
    train={a['id']:a for a in read(data/'participants.all.training.json')};cohortmap={a['id']:a for a in cohort['people']}
    from socratic_prototype.tasks import mab_empirical, tbs_latent
    from socratic_prototype.empirical.evaluation import predict
    draws={};diag=[]
    for row in f['individual']:
        identifier=row['participant'];actor=next(a for a in actors if a['id']==identifier);sid=actor['provenance']['source_id'];h=observations['MAB'][sid]
        pars=actor['task_models']['MAB'];nll,_=mab_empirical.nll_gradient([pars[k] for k in ('alpha_plus','alpha_minus','beta')],h)
        close(nll,row['full_fit_nll'],'MAB full likelihood');close(nll,cohortmap[identifier]['mab_fit_diagnostics']['NLL'],'MAB supplied fit')
        assert sum(v['outcome'] for v in h)==row['empirical_score']==source[sid]['MAB_FinalAccumulatedPoints']
        pred,_=predict('MAB',h,train[identifier]['task_models']['MAB'],150);close(pred,row['chronological_prediction'],'MAB chronological prediction')
        with np.load(root/'fidelity/jobs'/identifier/'draws.npz') as z:draws[identifier]={k:z[k].copy() for k in z.files}
        for s in row['sensitivities']:
            vals=draws[identifier][s['variant']][:,METRICS.index(s['metric'])];vals=vals[np.isfinite(vals)]
            expected={'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'monte_carlo_se':float(vals.std(ddof=1)/len(vals)**.5),
                      'predictive_025':float(np.quantile(vals,.025)),'predictive_975':float(np.quantile(vals,.975))}
            close(expected,{k:s[k] for k in expected},'MAB draw statistics')
        diag.append({'participant':identifier,'profile':row['profile'],'split':row['split'],'empirical_score':row['empirical_score'],
                     'simulation_score':float(draws[identifier]['original'][:,0].mean()),'boundary_fit':cohortmap[identifier]['mab_fit_diagnostics']['BoundaryFlag'],
                     'test_log_loss':pred['mean_log_loss'],'frequency_log_loss':pred['frequency_log_loss'],'uniform_log_loss':pred['uniform_log_loss']})
    for g in f['groups']:
        rr=[row for row in f['individual'] if (g['scope']=='all' or row['split']==g['scope']) and (g['profile']=='all' or row['profile']==g['profile'])]
        array=np.stack([draws[row['participant']][g['variant']] for row in rr]);v=array[:,:,0].mean(axis=0)
        close(g['simulation_score'],float(v.mean()),'MAB group score');close(g['group_mean_mcse'],float(v.std(ddof=1)/len(v)**.5),'MAB group MCSE')
        close(g['fresh_group_mean_025'],float(np.quantile(v,.025)),'MAB group predictive lower');close(g['fresh_group_mean_975'],float(np.quantile(v,.975)),'MAB group predictive upper')
        close(g['behaviour_means'],{met:float(np.nanmean(array[:,:,j])) for j,met in enumerate(METRICS)},'MAB group behavior')
    gap_stats=[]
    for c in f['dual_low_sensitivities']:
        means={profile:np.stack([draws[row['participant']][c['variant']][:,0] for row in f['individual'] if row['profile']==profile]).mean(axis=0)
               for profile in ('Dual-regime','Low-expression')}
        gap=means['Dual-regime']-means['Low-expression'];triple=gap.reshape(-1,3).mean(axis=1)
        close(c['mean_dual_minus_low'],float(gap.mean()),'MAB group gap');close(c['fraction_three_repeat_reversals'],float(np.mean(triple<0)),'MAB reversal frequency')
        close(c['fraction_three_repeat_gaps_at_least_original_reversal'],float(np.mean(triple<=-1143.333333333334)),'MAB large reversal frequency')
        gap_stats.append({**c,'group_gap_mcse':float(gap.std(ddof=1)/math.sqrt(len(gap))),
                          'three_repeat_gap_025':float(np.quantile(triple,.025)),'three_repeat_gap_975':float(np.quantile(triple,.975))})
    fidelity_metrics=[]
    for j,(met,key) in enumerate(zip(METRICS,EMPIRICAL_KEYS)):
        for profile in (*PROFILES,'all'):
            rr=[v for v in f['individual'] if profile=='all' or v['profile']==profile]
            empirical=np.array([v['empirical'][key] for v in rr]);sim=np.array([draws[v['participant']]['original'][:,j].mean() for v in rr])
            fidelity_metrics.append({'profile':profile,'metric':met,'actors':len(rr),'empirical_mean':float(empirical.mean()),'simulated_mean':float(sim.mean()),
                                     'mae':float(np.abs(empirical-sim).mean()),'pearson':float(pearsonr(empirical,sim).statistic),'spearman':float(spearmanr(empirical,sim).statistic)})
    print('Recomputed MAB diagnostics, draw summaries and chronological predictions.',flush=True)
    # Evaluate fitted parameters and predictions, without optimizing or altering them.
    l=read(root/'latent/analysis.json');latent_rows=[]
    for row in l['individual']:
        identifier=row['participant'];actor=next(a for a in actors if a['id']==identifier);h=observations['TBS'][actor['provenance']['source_id']]
        pred,trials=tbs_latent.predictive(h,row['training_parameters']);close(pred,row['prediction'],'latent choice prediction');close(trials,row['test_predictions'],'latent per-trial predictions')
        legacy,_=predict('TBS',h,train[identifier]['task_models']['TBS'],128);close(legacy,row['legacy_prediction'],'legacy TBS predictions')
        for history,pars,diagnostic in ((h,row['actor']['task_models']['TBS'],row['full_fit']),([v for v in h if v['block']<=16],row['training_parameters'],row['training_fit'])):
            x,y,gain,_=tbs_latent.design(history);z=np.concatenate([np.ones((*x.shape[:2],1)),(x-np.array(pars['means']))/np.array(pars['scales'])],axis=2)
            beta=np.array([pars['intercept'],*pars['coefficients']]);value,_=tbs_latent.objective(beta,z,y,gain,np.array([.001]+[1.]*10))
            close(value,diagnostic['penalized_joint_nll'],'latent fitted objective')
        close(pred,row['missing_choice_sensitivity_prediction'],'vacuous missing-action sensitivity')
        latent_rows.append({'participant':identifier,'profile':row['profile'],'split':row['split'],'eligible_choices':pred['eligible_choices'],
                            'legacy_log_loss':legacy['mean_log_loss'],'candidate_log_loss':pred['mean_choice_log_loss'],'difference':row['mean_choice_log_loss_change'],
                            'frequency_log_loss':legacy['frequency_log_loss'],'full_converged':row['full_fit']['converged'],'training_converged':row['training_fit']['converged']})
    latent_groups=[]
    for scope in ('all','development','evaluation'):
        for profile in (*PROFILES,'all'):
            rr=[r for r in latent_rows if (scope=='all' or r['split']==scope) and (profile=='all' or r['profile']==profile)]
            latent_groups.append({'scope':scope,'profile':profile,'actors':len(rr),'legacy_log_loss':st.mean(r['legacy_log_loss'] for r in rr),
                                  'candidate_log_loss':st.mean(r['candidate_log_loss'] for r in rr),'difference':st.mean(r['difference'] for r in rr),
                                  'better':sum(r['difference']<0 for r in rr),'worse':sum(r['difference']>0 for r in rr)})
    preservation=[]
    for contrast in R.CONTRASTS:
        for profile in (*PROFILES,'all'):
            rr=[r for r in computed['preservation_results'] if r['contrast']==contrast and (profile=='all' or r['profile']==profile)]
            preservation.append({'contrast':contrast,'profile':profile,'actors':len(rr),'weaker_improved_stronger_preserved':sum(r['weaker_improved_stronger_preserved'] for r in rr),
                                 'both_improve':sum(r['MAB_sign']>0 and r['TBS_sign']>0 for r in rr),'opposite_signs':sum(r['MAB_sign']*r['TBS_sign']<0 for r in rr),
                                 'any_task_harm':sum(r['MAB_sign']<0 or r['TBS_sign']<0 for r in rr)})
    result={'source':str(root),'assistance':computed,'absolute_individual':absolute,'rankings':rankings,'rank_counts':rank_counts,
            'mab_fidelity':f,'mab_individual':diag,'mab_behavior_fidelity':fidelity_metrics,'mab_gap_sensitivities':gap_stats,
            'tbs_latent_individual':latent_rows,'tbs_latent_groups':latent_groups,'preservation_summary':preservation,
            'validation':{'all_cached_assistance_aggregates_recomputed':True,'mab_draw_statistics_recomputed':True,'mab_recorded_scores_and_full_fit_likelihoods_verified':60,
                          'independent_A_trajectories_verified':baseline_checks,
                          'mab_chronological_predictions_recomputed':60,'tbs_chronological_predictions_and_joint_fit_objectives_recomputed':60,
                          'maximum_absolute_numeric_error':audit.MAX_ERROR,'floating_values_compared':audit.FLOAT_CHECKS,
                          'limits':'No new fitting or assistance simulation. Chronological checks use later real feedback sequentially; these are internal predictive checks, not new human validation.'}}
    (out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    tables={'condition_means_individual':absolute,'individual_effects':computed['individual_results'],'group_effects':computed['groups'],
            'profile_macro_averages':computed['profile_macro_averages'],'preservation':computed['preservation_results'],'preservation_summary':preservation,
            'rank_occupancy':rank_counts,'individual_ranks':rankings,'mab_fidelity_groups':f['groups'],'mab_behavior_fidelity':fidelity_metrics,
            'mab_individual':diag,'mab_gap_sensitivities':gap_stats,'tbs_latent_individual':latent_rows,'tbs_latent_groups':latent_groups,
            'content_probes_individual':computed['content_probe_analysis']['individual'],'content_probes_groups':computed['content_probe_analysis']['groups']}
    for name,rows in tables.items():write_csv(out/(name+'.csv'),rows)
    print('Report data prepared; validation',json.dumps(result['validation']),flush=True)


if __name__=='__main__':main()
