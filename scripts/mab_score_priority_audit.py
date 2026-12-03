#!/usr/bin/env python3
"""Independent finite-grid selection, disjoint role and complete-path score audit."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean
import numpy as np
import mab_set_audit as residual
import mab_duration_audit as episodes
import mab_score_priority_models as native
import mab_score_priority_simulation as vector
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

CAPS={'member':0.,'mild':.25,'moderate':.5,'score_mean':.99,'score_run':.99}
COARSE=(.05,.1,.15,.2,.25,.35,.5,.65,.8,.9,.95,.99)
near=residual.near;job=residual.job


def choose(candidates,draws,target,variant):
    loss=np.abs(draws-target).mean(axis=1) if variant=='score_run' else np.abs(draws.mean(axis=1)-target);eligible=[i for i,(a,w) in enumerate(candidates) if w<=CAPS[variant]+1e-12]
    return min(eligible,key=lambda j:(loss[j],candidates[j][1],candidates[j][0])),loss


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    source=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-set-duration-20261202';sv=helper.checked(helper.read(root/'provenance/source-verification.json'));histories=helper.read(root/'inputs/histories.json');model=source_helpers.frozen_model(root);counts={k:0 for k in ('calibration_jobs','finite_grid_selections','independent_selected_calibration_trajectories','historical_choice_records','validation_tasks','array_files','independent_validation_paths','aggregate_means')};points={}
    for who in cfg['ids']:
        r=helper.checked(helper.read(root/'inputs'/f'reference-{who}.json'));c=job(root/'jobs'/f'calibrate-{who}.json.gz');e=job(root/'jobs'/f'evaluate-{who}.json.gz');history=model.canonical(histories[who]);target=float(sum(row['outcome'] for row in history));assert target==c['target_score']==e['target_score']
        for field in ('source_job','source_input'):assert helper.sha(source/r[field])==r[field+'_sha256']==sv['files_sha256'][r[field]]
        old=job(source/r['source_job']);oldH=helper.checked(helper.read(source/r['source_input']));assert r['parameters']==oldH['parameters']['200'] and r['heads']==oldH['heads']['200'] and r['member_fit']==old['models']['duration_member']['fits']['200']
        p=r['parameters'];theta=r['member_fit']['coefficients'];a,b=r['heads'];mask=[row['response_ms'] is not None for row in history];draws=np.array(c['score_draws']);expected=[(0,0.)]+[(arm,w) for arm in range(6) for w in COARSE];initial=len(expected);extra=[]
        assert c['candidates'][:initial]==[[aa,w] for aa,w in expected]
        for variant in ('mild','moderate','score_mean','score_run'):
            index,_=choose(expected,draws[:initial],target,variant);anchor,weight=expected[index]
            for w in np.linspace(max(0.,weight-.05),min(CAPS[variant],weight+.05),9):
                candidate=(anchor,float(w))
                if candidate not in expected and candidate not in extra:extra.append(candidate)
        expected+=extra;assert c['candidates']==[[aa,w] for aa,w in expected];assert draws.shape==(len(expected),cfg['calibration_repeats']);counts['calibration_jobs']+=1
        calibration=vector.streams(model,cfg['calibration_seed']+':'+who,cfg['calibration_repeats']);validation=vector.streams(model,cfg['evaluation_seed']+':'+who,cfg['evaluation_repeats']);assert not set(calibration['seeds'])&set(validation['seeds']);env=native.environment(calibration,a,b);checked_candidates=set()
        base=residual.adjusted(residual.base_trace(model,history,p),episodes.tensor(episodes.independent_states(model,history),'duration_member'),theta);eligible=[j for j,row in enumerate(history) if not row['timed_out'] and row['choice_eligible']];baseline_misses=None;person={}
        for variant,record in e['models'].items():
            index,loss=choose(expected,draws,target,variant);fit=c['fits'][variant];assert record['fit']==fit and index==fit['candidate_index'];anchor,weight=expected[index];assert fit['anchor']==anchor and fit['weight']==weight and fit['cap']==CAPS[variant];near(float(loss[index]),fit['calibration_loss']);near(float(draws[index].mean()),fit['calibration_mean_score']);counts['finite_grid_selections']+=1
            key=(anchor,weight)
            if key not in checked_candidates:
                # Independent Python simulator checks every selected calibration
                # replicate, not only its aggregate score or a new seed sample.
                arr=vector.simulate(model,p,a,b,theta,anchor,weight,calibration,mask);native_scores,native_choices=native.scores(p,theta,calibration,env,[key],True);assert np.array_equal(arr['choices'],native_choices[0]);assert np.array_equal(arr['outcomes'].sum(axis=1),draws[index]);assert np.array_equal(native_scores[0],draws[index]);counts['independent_selected_calibration_trajectories']+=cfg['calibration_repeats'];checked_candidates.add(key)
            prob=(1-weight)*base.copy();prob[:,anchor]+=weight
            near(mean(-math.log(prob[j,model.ARMS.index(history[j]['choice'])]) for j in eligible),record['historical_choice_loss']);near(mean(float(np.sum((prob[j]-np.eye(6)[model.ARMS.index(history[j]['choice'])])**2)) for j in eligible),record['historical_brier']);assert np.max(np.abs(prob-record['historical_probabilities']))<1e-12;near(float(np.mean(.5*np.abs(prob-base).sum(axis=1))),record['historical_mean_total_variation']);assert record['historical_mean_total_variation']<=CAPS[variant]+1e-12;counts['historical_choice_records']+=1
            with np.load(root/record['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            assert arrays['choices'].shape==(cfg['evaluation_repeats'],200)
            if variant=='member':baseline_misses=arrays['choices']<0;assert fit['weight']==0
            else:assert np.array_equal(baseline_misses,arrays['choices']<0)
            for repeat,d in enumerate(record['fresh']):
                actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][repeat]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==record['trajectory_hashes'][repeat];near(float(arrays['outcomes'][repeat].sum()),d['score']);assert not np.any(arrays['rt_available'][repeat][arrays['choices'][repeat]<0]);counts['validation_tasks']+=1
            for repeat in sorted({0,cfg['evaluation_repeats']-1}):
                fresh=[{'index':j+1,'choice':'NO_RESPONSE' if act<0 else model.ARMS[int(act)],'timed_out':bool(act<0),'choice_eligible':bool(act>=0),'model_eligible':bool(act>=0),'outcome':float(arrays['outcomes'][repeat,j]),'response_ms':float(arrays['response_ms'][repeat,j]) if arrays['rt_available'][repeat,j] else None} for j,act in enumerate(arrays['choices'][repeat])]
                states=episodes.independent_states(model,fresh);basep=residual.adjusted(residual.base_trace(model,fresh,p),episodes.tensor(states,'duration_member'),theta);pp=(1-weight)*basep;pp[:,anchor]+=weight;selected=np.sum(validation['choice'][repeat,:,None]>=np.cumsum(pp,axis=1),axis=1).clip(0,5);q=1/(1+np.exp(-(a+b*(np.arange(200)/199-.5))));missed=validation['omission'][repeat]<q;assert np.array_equal(np.where(missed,-1,selected),arrays['choices'][repeat])
                from socratic_prototype.simulation import Environment
                environment=Environment('MAB','full',validation['seeds'][repeat])
                for j,row in enumerate(fresh):event=environment.evaluation('score_priority_audit',j+1);feedback=environment.outcome(event,row['choice']);assert feedback['outcome']==row['outcome']
                for field,key_name in (('masks','set_masks'),('runs','streaks'),('ages','episode_age'),('member_runs','member_runs')):assert np.array_equal([st[field] for st in states],arrays[key_name][repeat])
                mu=p['rt_location']+p['rt_conflict']*(-np.sum(pp*np.log(pp),axis=1)/math.log(6)-.5);timed=arrays['rt_available'][repeat];rt=1000*np.exp(mu[timed]+math.exp(p['log_rt_scale'])*validation['rt'][repeat,timed]);assert np.max(np.abs(rt-arrays['response_ms'][repeat,timed])/np.maximum(1.,np.abs(rt)))<1e-11;counts['independent_validation_paths']+=1
            scores=arrays['outcomes'].sum(axis=1).astype(float);person[variant]={'score_MAE':float(abs(scores.mean()-target)),'single_run_score_MAE':float(np.abs(scores-target).mean()),'score_SD':float(scores.std(ddof=1)),'within500':float(np.mean(np.abs(scores-target)<=500)),'within1000':float(np.mean(np.abs(scores-target)<=1000)),'historical_choice_loss':record['historical_choice_loss'],'historical_brier':record['historical_brier'],'historical_TV':record['historical_mean_total_variation'],'weight':weight};counts['array_files']+=1
        points[who]=person;print('Audited participant',who,flush=True)
    individual={p['participant']:p for p in s['individual']}
    for who,person in points.items():
        for variant,metrics in person.items():
            for metric,value in metrics.items():near(value,individual[who]['metrics'][variant][metric])
    for profile,g in s['groups'].items():
        selected=[p for p in s['individual'] if profile=='all' or p['profile']==profile]
        for variant,metrics in g['models'].items():
            for metric,d in metrics.items():
                vals=[p['metrics'][variant][metric] for p in selected if p['metrics'][variant][metric] is not None];assert d['n']==len(vals)
                if vals:near(mean(vals),d['mean']);counts['aggregate_means']+=1
        for pair,metrics in g['paired'].items():
            aa,bb=pair.split(' minus ')
            for metric,d in metrics.items():
                vals=[p['metrics'][aa][metric]-p['metrics'][bb][metric] for p in selected if p['metrics'][aa][metric] is not None and p['metrics'][bb][metric] is not None];assert d['n']==len(vals)
                if vals:near(mean(vals),d['mean']);counts['aggregate_means']+=1
    assert s['counts']['calibration_trajectories']==sum(len(job(root/'jobs'/f'calibrate-{who}.json.gz')['candidates'])*cfg['calibration_repeats'] for who in cfg['ids']);assert s['counts']['evaluation_trajectories']==counts['validation_tasks']
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,
        'scope':'Source target/parameter bindings, independent finite-grid/refinement/tie/cap/objective selection, disjoint RNG roles, every selected calibration replicate against native/Python choices and scores, all validation hashes/scores, independently rebuilt historical probabilities and sampled complete validation choices/task rewards/RT/episodes, aggregate means. No new parameter fitting or changed scientific outputs.'}));print('Independent score-priority audit passed:',counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-score-priority-20261203');audit(p.parse_args().output_dir.resolve())
