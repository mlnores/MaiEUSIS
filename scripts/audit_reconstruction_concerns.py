#!/usr/bin/env python3
"""Read-only audit of empirical/synthetic fidelity and inferred TBS option pairs."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype.empirical.xlsx import Workbook
from socratic_prototype.tasks.mab import ARMS
from socratic_prototype.tasks.mab_execution import INITIAL, Environment as MABEnvironment
from socratic_prototype.tasks import mab_empirical
from socratic_prototype.tasks.tbs import RULES

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,data):Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def check(ok,message):
    if not ok:raise ValueError(message)
def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def vector_mab(actors,repeats,seed,draws=None,verify=False):
    """Same finite protocol/RW distribution; independent PCG64 sensitivity runs."""
    n=len(actors);shape=(n,repeats);q=np.zeros((*shape,6));score=np.zeros(shape,dtype=np.int64)
    pars=[a['task_models']['MAB'] for a in actors]
    ap=np.array([p['alpha_plus'] for p in pars])[:,None];an=np.array([p['alpha_minus'] for p in pars])[:,None]
    beta=np.array([p['beta'] for p in pars])[:,None,None];omission=np.array([a['baseline_omission']['MAB'] for a in actors])[:,None]
    flipped=np.zeros((*shape,2),dtype=bool);rng=np.random.default_rng(seed)
    base=np.array(INITIAL);magnitude=np.array([100,100,100,200,200,200]);rr=np.arange(n)[:,None];cc=np.arange(repeats)[None,:]
    signatures=[]
    for t in range(1,201):
        u=draws[t-1] if draws is not None else rng.random((*shape,5))
        if t>50:flipped^=u[:,:,:2]<np.array([1/16,1/4])
        logits=beta*q;logits-=logits.max(axis=2,keepdims=True);p=np.exp(logits);p/=p.sum(axis=2,keepdims=True)
        choice=np.minimum((u[:,:,2,None]>=p.cumsum(axis=2)).sum(axis=2),5)
        flip=np.take_along_axis(flipped, (choice//3)[:,:,None],axis=2)[:,:,0]
        positive=np.where(flip,base[choice,1],base[choice,0]);neutral=np.where(flip,base[choice,0],base[choice,1])
        outcome=np.where(u[:,:,3]<positive,magnitude[choice],np.where(u[:,:,3]<positive+neutral,0,-magnitude[choice]))
        missed=u[:,:,4]<omission;outcome=np.where(missed,-200,outcome);score+=outcome
        current=q[rr,cc,choice];pe=outcome/100-current
        q[rr,cc,choice]=np.where(missed,current,current+np.where(pe>=0,ap,an)*pe)
        if verify:signatures.append((choice.copy(),outcome.copy(),p.copy(),q.copy()))
    return score,signatures


def verify_vector(actors):
    chosen=actors[:3];repeats=3;draws=np.random.default_rng(99101).random((200,len(chosen),repeats,5))
    scores,records=vector_mab(chosen,repeats,0,draws,True)
    max_difference=0
    for i,a in enumerate(chosen):
        for j in range(repeats):
            def random_source(seed,channel,index,*keys):
                slot=(0 if keys[0]=='blue' else 1) if channel=='jump' else 3
                return float(draws[index-1,i,j,slot])
            env=MABEnvironment('full','verification',random_source);q=dict.fromkeys(ARMS,0.);pars=a['task_models']['MAB']
            for t in range(1,201):
                ev=env.evaluation('verification',t);p=mab_empirical.probabilities(q,pars['beta'])
                actual=records[t-1];max_difference=max(max_difference,max(abs(p[arm]-actual[2][i,j,k]) for k,arm in enumerate(ARMS)))
                cumulative=0;selected=ARMS[-1]
                for arm,prob in p.items():
                    cumulative+=prob
                    if draws[t-1,i,j,2]<cumulative:selected=arm;break
                missed=draws[t-1,i,j,4]<a['baseline_omission']['MAB']
                fb=env.outcome(ev,'NO_RESPONSE' if missed else selected)
                mab_empirical.update(q,dict(choice=selected,outcome=fb['outcome'],timed_out=missed),pars['alpha_plus'],pars['alpha_minus'])
                check(ARMS[actual[0][i,j]]==selected and actual[1][i,j]==fb['outcome'],'Vector implementation discrete discrepancy')
                check(all(math.isclose(q[arm],actual[3][i,j,k],abs_tol=1e-12,rel_tol=1e-12) for k,arm in enumerate(ARMS)),'Vector RW update discrepancy')
            check(env.metrics()['score']==scores[i,j],'Vector final-score discrepancy')
    check(max_difference<1e-12,'Vector choice probability discrepancy')
    return dict(verified=True,sessions=9,trials=1800,max_probability_difference=max_difference,
                scope='Serial task Environment and empirical RW adapter versus vector sensitivity implementation under identical supplied uniforms.')


def workbook_audit(path,observations,source_path):
    source_hash=sha(path);issues=[];counts=Counter();max_error=0;max_sum_error=0
    with Workbook(path) as book:
        notes=list(book.rows('Notes'));summary=list(book.rows('Summary'));design=list(book.records('DesignPairs'));rows=list(book.records('TrialReconstruction'))
    design=[r for r in design if isinstance(r['PairID'],int)]
    check(len(design)==8,'Expected eight design pairs')
    for i,row in enumerate(design):
        expected=RULES['options'][i]
        check(row['PairID']==i+1 and row['Safe_Amount']==expected[0][0] and row['Risky_Amount']==expected[1][0]
              and abs(row['Safe_Prob']/100-expected[0][1])<1e-12 and abs(row['Risky_Prob']/100-expected[1][1])<1e-12,'Workbook/current-runtime design mismatch')
    historical={r['trial_id']:(p,r) for p,rs in observations['TBS'].items() for r in rs}
    with Workbook(source_path) as source:raw={r['ID_TrialKey']:r for r in source.records('TBS')}
    check(len(rows)==len(historical)==len(raw)==11904,'TBS row counts differ')
    keys=[r['ID_TrialKey'] for r in rows];check(len(set(keys))==11904 and set(keys)==set(historical)==set(raw),'TBS key coverage mismatch')
    details=[]
    def problem(row,kind,expected,actual):
        counts[kind]+=1
        if len(issues)<50:issues.append(dict(trial=row['ID_TrialKey'],kind=kind,expected=expected,actual=actual))
    for r in rows:
        key=r['ID_TrialKey'];person,old=historical[key];original=raw[key]
        for col in ('ID_Subject','BEH_Block','BEH_TrialWithinBlock','BEH_ChosenOption','BEH_OutcomeType','BEH_TrialPointsGained_PreMultiplier'):
            if r[col]!=original[col]:problem(r,'source_value_mismatch',original[col],r[col])
        if r['ID_Subject']!=person or r['BEH_Block']!=old['block']:problem(r,'canonical_join_mismatch',person,r['ID_Subject'])
        gain=old['outcome'];side=0 if old['choice']=='safe' else 1 if old['choice']=='risky' else None
        if old['timed_out']:status='Undetermined_NoResponse';candidates=list(range(1,9));likelihood=[1.]*8
        elif side is None:status='Undetermined_ChoiceUnknown';candidates=list(range(1,9));likelihood=[1.]*8
        elif gain>0:
            candidates=[i+1 for i,pair in enumerate(RULES['options']) if pair[side][0]==gain]
            status='Determined' if len(candidates)==1 else 'TwoCandidates' if len(candidates)==2 else 'Unexpected'
            likelihood=[pair[side][1] if i+1 in candidates else 0. for i,pair in enumerate(RULES['options'])]
        else:status='Undetermined_NoGain';candidates=list(range(1,9));likelihood=[1-pair[side][1] for pair in RULES['options']]
        if not sum(likelihood):problem(r,'no_compatible_pair',None,gain);continue
        posterior=[v/sum(likelihood) for v in likelihood]
        actual=[r['Post_Pair'+str(i)] for i in range(1,9)]
        max_error=max(max_error,max(abs(a-b) for a,b in zip(actual,posterior)));max_sum_error=max(max_sum_error,abs(sum(actual)-1))
        if max(abs(a-b) for a,b in zip(actual,posterior))>5.01e-7:problem(r,'outcome_only_weight_mismatch',posterior,actual)
        parsed=list(range(1,9)) if str(r['Recon_CandidatePairs']).startswith('any') else [int(v) for v in str(r['Recon_CandidatePairs']).split('|')]
        if parsed!=candidates:problem(r,'candidate_set_mismatch',candidates,parsed)
        if status!=r['Recon_Status']:problem(r,'status_mismatch',status,r['Recon_Status'])
        if status=='Determined':
            pair=RULES['options'][candidates[0]-1]
            for col,value in [('Recon_PairID',candidates[0]),('Recon_Chosen_Amount',pair[side][0]),('Recon_Chosen_Prob',100*pair[side][1]),('Recon_Unchosen_Amount',pair[1-side][0]),('Recon_Unchosen_Prob',100*pair[1-side][1])]:
                if not math.isclose(r[col],value,abs_tol=1e-10):problem(r,'identified_field_mismatch',value,r[col])
        elif any(r[c] is not None for c in ('Recon_PairID','Recon_Chosen_Amount','Recon_Chosen_Prob','Recon_Unchosen_Amount','Recon_Unchosen_Prob')):
            problem(r,'unexpected_unresolved_field',None,'nonempty')
        winners=[i+1 for i,v in enumerate(posterior) if abs(v-max(posterior))<1e-12]
        if r['Recon_PairID_MAP'] not in winners or abs(r['Recon_MAP_Posterior']-max(posterior))>5.01e-7:problem(r,'MAP_weight_mismatch',winners,r['Recon_PairID_MAP'])
        details.append(dict(participant=person,trial=key,status=status,choice=old['choice'],gain=gain,candidate_pairs=candidates,
            outcome_only_weights=posterior,workbook_row=len(details)+2))
    statuses=Counter(r['status'] for r in details)
    for row in summary:
        if row[0] in statuses:
            if row[1]!=statuses[row[0]]:counts['summary_count_mismatch']+=1
            if abs(row[2]-statuses[row[0]]/11904)>1e-12:counts['summary_share_mismatch']+=1
    known=[r for r in details if r['choice'] in ('safe','risky')];identified=[r for r in details if r['status']=='Determined']
    check(sha(path)==source_hash,'Source workbook was altered')
    return dict(verified=not counts,source_sha256=source_hash,rows=11904,unique_keys=11904,source_fields_checked=11904*6,
        design_pairs_matched_to_current_runtime=8,status_counts=dict(statuses),issues=dict(counts),issue_examples=issues,
        posterior_max_absolute_rounding_difference=max_error,posterior_max_normalisation_error=max_sum_error,
        safe_share_known_choices=sum(r['choice']=='safe' for r in known)/len(known),
        safe_share_identified_trials=sum(r['choice']=='safe' for r in identified)/len(identified),
        unknown_choice_positive_gains=sum(r['choice'] is None and r['gain']>0 for r in details),
        notes=[r[0] for r in notes],
        limits='Checks reproduce the workbook outcome-only weights, not a choice-policy posterior. Original PsychoPy source not present among supplied task files; independent/uniform pair draws remain to verify against original code. Exact outcome-only weights can be base weights in a log-mixture likelihood, but are not fixed complete-data posterior responsibilities or recovered MAP pair labels.'),details


def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None


def main(workbook,output,repeats):
    root=Path(__file__).resolve().parents[1];emp=root/'socratic_prototype/data/empirical_20261105_v2';report=root/'socratic_prototype/data/full_cohort_report_20261119'
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cohort=read(emp/'cohort.json');obs=read(emp/'observations.json');source=read(emp/'source_measures.json');actors=read(emp/'participants.all.json')
    run=read(report/'report_data.json');audit=read(report/'report_audit.json');manifest=read(emp/'bundle_manifest.json')
    check(sha(report/'report_data.json')==audit['report_data_sha256'],'Assisted-pilot audit binding differs')
    for name in ('cohort.json','observations.json','source_measures.json','participants.all.json','observed_metrics.json','import_audit.json','heldout_report.json'):
        check(sha(emp/name)==manifest['files'][name],'Frozen empirical input differs: '+name)
    people=sorted(cohort['people'],key=lambda a:(PROFILES.index(a['original_profile']),a['source_id']));amap={a['id']:a for a in actors};actors=[amap[p['id']] for p in people]
    for p,a in zip(people,actors):
        check(a['task_models']['MAB']==p['mab_supplied'],'MAB parameters differ from supplied fits')
        check(source[p['source_id']]['MAB_FinalAccumulatedPoints']==obs['MAB'][p['source_id']][-1]['score_after'],'Empirical score total differs')
    source_path=next((root/'git_Irena').glob('Chapter5_Step03_*.xlsx'))
    tbs,details=workbook_audit(Path(workbook),obs,source_path);write(output/'tbs_workbook_audit.json',tbs);csv_write(output/'tbs_trial_audit.csv',details)
    print('TBS workbook:',tbs['verified'],tbs['status_counts'],tbs['issues'],flush=True)
    verified=verify_vector(actors);print('Vector numerical checks:',verified,flush=True)
    scores,_=vector_mab(actors,repeats,20261122);np.savez_compressed(output/'mab_unassisted_mc_scores.npz',scores=scores,participants=np.array([a['id'] for a in actors]))
    observed=read(emp/'observed_metrics.json');legacy=read(emp/'unassisted_eta0.json');individual=[]
    for i,p in enumerate(people):
        arows=[r for r in run['sessions'] if r['participant']==p['id'] and r['task']=='MAB' and r['condition']=='A']
        check(len(arows)==3,'Expected three fresh pilot A repetitions')
        old=[r for r in legacy['comparisons'] if r['participant']==p['id'] and r['task']=='MAB' and r['metric']=='MAB_FinalAccumulatedPoints'][0]
        individual.append(dict(participant=p['id'],source_id=p['source_id'],profile=p['original_profile'],split=p['split'],
            empirical_score=source[p['source_id']]['MAB_FinalAccumulatedPoints'],pilot_A_mean=mean(r['score'] for r in arows),
            legacy_10_run_mean=old['simulation_mean'],mc_mean=float(scores[i].mean()),mc_sd=float(scores[i].std(ddof=1)),
            mc_025=float(np.quantile(scores[i],.025)),mc_975=float(np.quantile(scores[i],.975)),
            empirical_misses=sum(r['timed_out'] for r in obs['MAB'][p['source_id']]),pilot_mean_misses=mean(r['omissions'] for r in arows),
            **p['mab_supplied']))
    groups=[];behaviour=[]
    metrics=[k for k in observed[people[0]['source_id']]['MAB'] if k!='MAB_FinalAccumulatedPoints']
    for scope in ('all','development','evaluation'):
        for profile in (*PROFILES,'all'):
            selected=[i for i,p in enumerate(people) if (scope=='all' or p['split']==scope) and (profile=='all' or p['original_profile']==profile)]
            trials=scores[selected].mean(axis=0);rows=[individual[i] for i in selected]
            groups.append(dict(scope=scope,profile=profile,actors=len(selected),empirical_mean=mean(r['empirical_score'] for r in rows),
                pilot_A_mean=mean(r['pilot_A_mean'] for r in rows),legacy_10_run_mean=mean(r['legacy_10_run_mean'] for r in rows),
                mc_mean=float(trials.mean()),mc_mean_mcse=float(trials.std(ddof=1)/np.sqrt(repeats)),
                fresh_group_mean_025=float(np.quantile(trials,.025)),fresh_group_mean_975=float(np.quantile(trials,.975))))
            for metric in metrics:
                original=[observed[people[i]['source_id']]['MAB'].get(metric) for i in selected]
                fitted=[next(r['simulation_mean'] for r in legacy['comparisons'] if r['participant']==people[i]['id'] and r['task']=='MAB' and r['metric']==metric) for i in selected]
                available=[(a,b) for a,b in zip(original,fitted) if a is not None and b is not None]
                if available:behaviour.append(dict(scope=scope,profile=profile,metric=metric,actors=len(available),empirical_mean=mean(x[0] for x in available),legacy_10_run_mean=mean(x[1] for x in available),person_correlation=correlation(*zip(*available))))
    csv_write(output/'mab_individual_comparison.csv',individual);csv_write(output/'mab_group_comparison.csv',groups);csv_write(output/'mab_behaviour_comparison.csv',behaviour)
    low=scores[[i for i,p in enumerate(people) if p['original_profile']=='Low-expression']].mean(axis=0)
    dual=scores[[i for i,p in enumerate(people) if p['original_profile']=='Dual-regime']].mean(axis=0)
    triples=(low-dual)[:(repeats//3)*3].reshape(-1,3).mean(axis=1)
    summary=dict(verified=True,created_at_utc=datetime.now(timezone.utc).isoformat(),monte_carlo_repetitions_per_actor=repeats,
        monte_carlo_sessions=62*repeats,monte_carlo_seed=20261122,numpy=np.__version__,vector_verification=verified,
        scope='Unassisted numerical sensitivity only; no actor refit or assisted experiment; independent PCG64 uniforms with the current task generator and supplied point estimates. Exact pilot A values and frozen source files are separately verified.',
        group_comparisons=groups,individual_empirical_vs_pilot_correlation=correlation([r['empirical_score'] for r in individual],[r['pilot_A_mean'] for r in individual]),
        individual_empirical_vs_MC_correlation=correlation([r['empirical_score'] for r in individual],[r['mc_mean'] for r in individual]),
        fraction_fresh_group_means_low_above_dual=float(np.mean(low>dual)),
        mean_low_minus_dual=float((low-dual).mean()),group_low_minus_dual_predictive_025=float(np.quantile(low-dual,.025)),group_low_minus_dual_predictive_975=float(np.quantile(low-dual,.975)),
        independent_three_repeat_batches=len(triples),three_repeat_gap_025=float(np.quantile(triples,.025)),three_repeat_gap_975=float(np.quantile(triples,.975)),
        three_repeat_fraction_low_above_dual=float(np.mean(triples>0)),three_repeat_fraction_gap_at_least_pilot=float(np.mean(triples>=(8433.333333333334-7290))),
        empirical_low_minus_dual=6400-8470,
        historical_import_audit=read(emp/'import_audit.json')['tasks']['MAB'],
        files={str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha(p) for p in [Path(workbook).resolve(),emp/'cohort.json',emp/'observations.json',emp/'participants.all.json',emp/'unassisted_eta0.json',emp/'observed_metrics.json',emp/'heldout_report.json',source_path,report/'report_data.json',Path(__file__)]})
    write(output/'reconstruction_audit.json',summary)
    print(json.dumps(dict(groups=[r for r in groups if r['scope']=='all'],low_above_dual=summary['fraction_fresh_group_means_low_above_dual'],score_correlation=summary['individual_empirical_vs_MC_correlation']),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workbook',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--repeats',type=int,default=512);args=p.parse_args();main(args.workbook,args.output_dir,args.repeats)
