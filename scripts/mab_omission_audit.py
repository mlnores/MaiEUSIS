#!/usr/bin/env python3
"""Independent read-only audit; no imports of the new head/summary/simulator."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import tbs_feature_ablation as helper

VARIANTS=('archived_H','constant','shared_time')
FAMILIES=('constant','decrease','increase','empirical')


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)
def sigmoid(z):return 1/(1+np.exp(-z))


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'))
    v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];counts=Counter()
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    actors=helper.read(root/'inputs/participants.json');ids=[a['id'] for a in actors];histories=helper.read(root/'inputs/histories.json');n=len(ids)
    runtime=root/'provenance/runtime';sys.path.insert(0,str(runtime))
    model=importlib.import_module('socratic_prototype.reconstruction.mab_structure');task=importlib.import_module('socratic_prototype.tasks.mab_execution')
    assert Path(model.__file__).resolve().is_relative_to(runtime.resolve())
    states=((0,0),(0,1),(1,0),(1,1));initial=np.array(task.INITIAL)
    emissions=np.array([[row[[1,0,2]] if parity[int(arm>=3)] else row for arm,row in enumerate(initial)] for parity in states])
    amounts=np.array([[100,0,-100]]*3+[[200,0,-200]]*3);ev=np.sum(emissions*amounts[None,:,:],axis=2)
    transition=np.array([[math.prod(h if a!=b else 1-h for a,b,h in zip(first,last,(1/16,1/4))) for last in states] for first in states])

    def job(key):
        value=helper.checked(json.loads(gzip.decompress((root/'jobs'/(key+'.json.gz')).read_bytes())))
        assert value['manifest_sha256']==m['sha256'];return value['result']

    def check_cohort(fitted,missed,temporal):
        y=np.asarray(missed,dtype=float);people,t=y.shape;rate=(float(y.sum())+.5)/(y.size+1)
        base=float(np.clip(math.log(rate/(1-rate)),-10,-.05));assert fitted['base_prior']==base
        assert fitted['cutoff']==t and fitted['participants']==people and fitted['temporal']==temporal and len(fitted['trace'])==3
        x=(np.arange(1,t+1)-1)/199-.5
        for iteration,stage in enumerate(fitted['trace']):
            prior=base if iteration==0 else (sum(fitted['trace'][iteration-1]['intercepts'])+base)/(people+1)
            assert stage['prior']==prior;a=np.array(stage['intercepts']);b=stage['slope'];assert temporal or b==0
            z=a[:,None]+b*x;p=sigmoid(z)
            objective=float(np.sum(np.logaddexp(0,z)-y*z)+.5*np.sum((a-prior)**2)+b*b/8)
            near(objective,stage['objective']);near(float(np.sum(np.logaddexp(0,z)-y*z)),stage['omission_nll'])
            gradient=np.sum(p-y,axis=1)+a-prior;parameters=a.tolist();bounds=[(-10.,-.05)]*people
            if temporal:gradient=np.append(gradient,float(np.sum((p-y)*x)+b/4));parameters.append(b);bounds.append((-8.,8.))
            for i,(parameter,(lo,hi)) in enumerate(zip(parameters,bounds)):
                assert lo-1e-10<=parameter<=hi+1e-10
                if parameter<=lo+1e-8 and gradient[i]>0 or parameter>=hi-1e-8 and gradient[i]<0:gradient[i]=0.
            assert float(np.max(np.abs(gradient)))<1e-7
            counts['cohort_optimization_rounds']+=1;counts['intercept_solution_records']+=people
        assert fitted['final_prior']==fitted['trace'][-1]['prior'] and fitted['intercepts']==fitted['trace'][-1]['intercepts'] and fitted['slope']==fitted['trace'][-1]['slope']

    def values(history):
        posterior=np.array([1.,0.,0.,0.]);arms=[];chosen=[]
        for index,row in enumerate(history,1):
            prior=posterior@transition if index>50 else posterior.copy();current=prior@ev;arms.append(current)
            chosen.append(-200. if row['timed_out'] else float(current[model.ARMS.index(row['choice'])]))
            if row['timed_out']:posterior=prior
            else:
                arm=model.ARMS.index(row['choice']);category=list(amounts[arm]).index(row['outcome'])
                posterior=prior*emissions[:,arm,category];posterior/=posterior.sum()
        return np.array(arms),np.array(chosen)

    def check_score(score,history,a,b,arms,chosen,parameter):
        c,end=score['cutoff'],score['end'];x=(np.arange(c+1,end+1)-1)/199-.5;z=a+b*x;pom=sigmoid(z)
        miss=np.array([r['timed_out'] for r in history[c:end]],dtype=float);p=np.array(score['probabilities'])
        assert p.shape==(end-c,6) and np.max(np.abs(p.sum(axis=1)-1))<1e-12
        assert np.max(np.abs(pom-score['omission_probabilities']))<1e-12
        conditional=np.sum(p*arms[c:end],axis=1);choice=(1-miss)*(chosen[c:end]-conditional);om=(pom-miss)*(conditional+200)
        assert np.max(np.abs(conditional-score['conditional_choice_values']))<1e-9
        assert np.max(np.abs(chosen[c:end]-score['observed_choice_values']))<1e-9
        assert np.max(np.abs(choice+om-score['value_residuals']))<1e-9
        for key,actual in (('expected_omissions',float(pom.sum())),('observed_omissions',int(miss.sum())),('count_bias',float((pom-miss).sum())),
            ('value_bias',float((choice+om).sum())),('value_abs_error',abs(float((choice+om).sum()))),
            ('responded_choice_component',float(choice.sum())),('omission_component',float(om.sum())),('omission_abs_component',abs(float(om.sum()))),
            ('omission_nll',float(np.sum(np.logaddexp(0,z)-miss*z))),('omission_brier',float(np.mean((pom-miss)**2)))):near(actual,score[key])
        near(score['omission_nll']/(end-c),score['omission_loss'])
        losses=[];briers=[];timing=[];sigma=math.exp(parameter['log_rt_scale'])
        for i,row in enumerate(history[c:end]):
            if not row['timed_out'] and row.get('choice_eligible',True):
                selected=model.ARMS.index(row['choice']);losses.append(-math.log(p[i,selected]));target=np.zeros(6);target[selected]=1;briers.append(float(np.sum((p[i]-target)**2)))
            if not row['timed_out'] and row['response_ms'] is not None:
                rt=math.log(row['response_ms']/1000);timing.append(rt+math.log(sigma)+.5*math.log(2*math.pi)+.5*((rt-score['rt_locations'][i])/sigma)**2)
        near(mean(losses),score['choice_loss']);near(mean(briers),score['brier'])
        if timing:near(mean(timing),score['rt_loss'])
        else:assert score['rt_loss'] is None
        near((sum(losses)+sum(timing)+score['omission_nll'])/(end-c),score['joint_loss'])
        counts['forecast_records']+=1;counts['value_residuals']+=end-c

    fitted={};policy={}
    for cutoff in cfg['cutoffs']:
        value=job(f'fit-{cutoff}');fitted[cutoff]=value['models'];policy[cutoff]=helper.checked(helper.read(root/'inputs'/f'policy-{cutoff}.json'))['models']['H']['actors']
        y=[[r['timed_out'] for r in histories[who][:cutoff]] for who in ids]
        for variant,f in value['models'].items():check_cohort(f,y,variant=='shared_time')
    for index,actor in enumerate(actors):
        who=actor['id'];history=histories[who];arms,chosen=values(history);value=job(f'evaluate-{index}')
        for variant,data in value['models'].items():
            for score in [*data['forecasts'],data['primary']]:
                c=score['cutoff'];a,b=(policy[c][who]['omission_logit'],0.) if variant=='archived_H' else (fitted[c][variant]['intercepts'][index],fitted[c][variant]['slope'])
                check_score(score,history,a,b,arms,chosen,policy[c][who])
            baseline=value['models']['archived_H']
            for score,control in zip([data['primary'],*data['forecasts']],[baseline['primary'],*baseline['forecasts']]):
                for key in ('choice_loss','brier','rt_loss','probabilities','rt_locations','responded_choice_component'):assert score[key]==control[key]
            with np.load(root/data['fresh_array_file'],allow_pickle=False) as arrays:
                assert arrays['choices'].shape==(cfg['fresh_repeats'],200)
                assert np.array_equal(arrays['outcomes'].sum(axis=1),[d['score'] for d in data['fresh']])
                assert np.max(np.abs(np.mean(arrays['choices']<0,axis=1)-[d['omission_rate'] for d in data['fresh']]))<1e-14
                if variant=='archived_H':
                    with np.load(root/'inputs/source-fresh'/f'{who}.npz',allow_pickle=False) as source:
                        for k in arrays.files:assert np.array_equal(arrays[k],source[k][:cfg['fresh_repeats']])
                for r,expected in enumerate(data['fresh_trajectory_hashes']):
                    actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][r]).tobytes() for k in ('choices','outcomes','response_ms','rt_available'))).hexdigest();assert actual==expected
                counts['fresh_full_tasks']+=len(arrays['choices']);counts['fresh_array_files']+=1
        # Source scalar prediction projections for every actual forecasting scope.
        for cutoff in (100,125,150,175):
            state=model.Filter('H',policy[cutoff][who],model.GLOBAL_DEFAULT);p=[]
            for row in model.canonical(history):
                predicted=state.predict(row['index']);p.append(predicted['conditional_choices'].copy());state.observe(row)
            score=next(d for d in value['models']['archived_H']['forecasts'] if d['cutoff']==cutoff)
            assert np.max(np.abs(np.array(p[cutoff:cutoff+25])-score['probabilities']))<1e-12
        counts['participants']+=1
    recovery_cases=defaultdict(list)
    for family in FAMILIES:
        generated=job('generate-'+family);arrays={}
        for who,truth in generated['people'].items():
            with np.load(root/truth['array_file'],allow_pickle=False) as data:arrays[who]={k:data[k] for k in data.files}
            assert arrays[who]['choices'].shape==(cfg['recovery_cohorts_per_family'],200)
            counts['recovery_full_tasks']+=len(arrays[who]['choices']);counts['recovery_array_files']+=1
            if family in ('constant','decrease','increase'):
                assert truth['slope']==cfg['signal_slopes'][family]
                p=sigmoid(truth['intercept']+truth['slope']*((np.arange(1,201)-1)/199-.5))
                target=200/(1+math.exp(-policy[200][who]['omission_logit']));near(float(p.sum()),target,1e-9)
            else:
                near(truth['intercept'],fitted[200]['shared_time']['intercepts'][ids.index(who)]);near(truth['slope'],fitted[200]['shared_time']['slope'])
        for repeat in range(cfg['recovery_cohorts_per_family']):
            value=job(f'recovery-{family}-{repeat}');y=np.array([arrays[who]['choices'][repeat,:150]<0 for who in ids],dtype=float)
            for variant,f in value['fits'].items():check_cohort(f,y,variant=='shared_time')
            near(value['true_slope'],generated['people'][ids[0]]['slope']);near(value['estimated_slope'],value['fits']['shared_time']['slope'])
            for index,person in enumerate(value['individual']):
                who=person['participant'];data=arrays[who];history=[];total=0.
                for j in range(200):
                    action=int(data['choices'][repeat,j]);missed=action<0;gain=float(data['outcomes'][repeat,j]);total+=gain
                    history.append({'index':j+1,'choice':'NO_RESPONSE' if missed else model.ARMS[action],'timed_out':missed,'choice_eligible':not missed,'model_eligible':not missed,
                        'outcome':gain,'response_ms':float(data['response_ms'][repeat,j]) if data['rt_available'][repeat,j] else None,'score_after':total})
                assert helper.digest(history)==person['history_sha256'];arms,chosen=values(history);oracle=person['scores']['known_process']['omission_probabilities']
                for variant,score in person['scores'].items():
                    a,b=(generated['people'][who]['intercept'],generated['people'][who]['slope']) if variant=='known_process' else (value['fits'][variant]['intercepts'][index],value['fits'][variant]['slope'])
                    check_score(score,history,a,b,arms,chosen,policy[200][who]);near(float(np.sqrt(np.mean((np.array(score['omission_probabilities'])-oracle)**2))),score['probability_RMSE'])
            recovery_cases[family].append({'slope':value['estimated_slope'],'loss_delta':mean(p['scores']['shared_time']['omission_loss']-p['scores']['constant']['omission_loss'] for p in value['individual'])})
    for family,cases in recovery_cases.items():
        near(mean(c['slope'] for c in cases),s['recovery'][family]['estimated_slope']['mean'])
        near(mean(c['loss_delta']<0 for c in cases),s['recovery'][family]['fraction_shared_time_wins_heldout_omission_loss'])
    indices=helper.read(root/'inputs/bootstrap-indices.json');slopes=[]
    expected=np.random.default_rng(cfg['bootstrap_seed']).integers(0,n,(cfg['bootstrap_refits'],n)).tolist();assert indices==expected
    for index,selected in enumerate(indices):
        value=job(f'bootstrap-{index}');assert value['indices']==selected and value['source_people']==[ids[i] for i in selected] and value['no_future_observations_used']
        y=[[r['timed_out'] for r in histories[ids[i]][:150]] for i in selected];check_cohort(value['fit'],y,True);slopes.append(value['fit']['slope'])
        predicted=sum(float(np.sum(sigmoid(a+value['fit']['slope']*((np.arange(151,201)-1)/199-.5)))) for a in value['fit']['intercepts'])
        near(predicted,value['future_expected_omissions_in_resampled_cohort'])
    assert np.max(np.abs(np.quantile(slopes,[.025,.975])-s['cluster_bootstrap']['slope_interval95']))<1e-10
    counts['cluster_bootstrap_refits']=len(slopes)
    for scope in ('primary','rolling'):
        for profile in ('all',*helper.PROFILES):
            people=[r for r in s['individual'] if profile=='all' or r['profile']==profile]
            for variant in VARIANTS:
                for key,stat in s['empirical'][profile][scope]['models'][variant].items():
                    actual=[p[scope][variant][key] for p in people if p[scope][variant][key] is not None]
                    if actual:near(mean(actual),stat['mean'])
    assert counts['cohort_optimization_rounds']==s['numerics']['cohort_optimization_rounds']
    assert counts['intercept_solution_records']==s['numerics']['intercept_solution_records']
    helper.write(root/'AUDIT.json',helper.seal({'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'summary_file_sha256':helper.sha(root/'summary.json'),
        'counts':dict(counts),'scope':'All prefix priors/location updates, independently computed convex-head KKT/NLL, Bernoulli losses/counts, independent four-state value components, policy invariance/source scalar projections, full fresh hashes/archived arrays, synthetic datasets/refits, matched generator counts, cluster bootstrap membership/refits and aggregate means.'}))
    print('Independent omission audit passed:',dict(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-omission-calibration')
    audit(parser.parse_args().output_dir.resolve())
