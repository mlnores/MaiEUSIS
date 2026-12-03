#!/usr/bin/env python3
"""Independent prior, likelihood, value-statistic and saved-array audit.

Reads sealed outputs without fitting or simulating. Does not import the new
trend objective, summary or simulation implementations.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import importlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import tbs_feature_ablation as helper

VARIANTS=('H','weak_H','choice_trend','rt_trend','both_trends')
STRUCTURES=('H','choice_trend','rt_trend','both_trends')
EXTRAS={'H':(),'weak_H':(),'choice_trend':('choice_progress',),'rt_trend':('rt_progress',),'both_trends':('choice_progress','rt_progress')}


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'))
    v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration']
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,expected in v['files_sha256'].items():assert helper.sha(root/name)==expected,name
    runtime=root/'provenance/runtime';sys.path.insert(0,str(runtime))
    model=importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    task=importlib.import_module('socratic_prototype.tasks.mab_execution')
    assert Path(model.__file__).resolve().is_relative_to(runtime.resolve())
    actors=helper.read(root/'inputs/participants.json');ids=[a['id'] for a in actors]
    histories=helper.read(root/'inputs/histories.json');counts=Counter()
    states=((0,0),(0,1),(1,0),(1,1));initial=np.array(task.INITIAL)
    emissions=np.array([[row[[1,0,2]] if parity[int(arm>=3)] else row for arm,row in enumerate(initial)] for parity in states])
    amounts=np.array([[100,0,-100]]*3+[[200,0,-200]]*3)
    ev=np.sum(emissions*amounts[None,:,:],axis=2)
    transition=np.array([[math.prod(h if a!=b else 1-h for a,b,h in zip(first,last,(1/16,1/4))) for last in states] for first in states])

    def job(key):
        value=helper.checked(json.loads(gzip.decompress((root/'jobs'/(key+'.json.gz')).read_bytes())))
        assert value['manifest_sha256']==m['sha256'];return value['result']

    def check_cohort(cohort,history,cutoff,variant):
        base={**model.default_prior([model.canonical(history[who][:cutoff]) for who in ids]),'choice_progress':0.,'rt_progress':0.}
        assert cohort['base_prior']==base and cohort['cutoff']==cutoff
        assert len(cohort['trace'])==3
        keys=(*model.names('H'),*EXTRAS[variant])
        for iteration,stage in enumerate(cohort['trace']):
            expected=base if iteration==0 else {**base,**{k:(sum(cohort['trace'][iteration-1]['fits'][who]['parameters'][k] for who in ids)+base[k])/(len(ids)+1) for k in keys}}
            assert stage['prior']==expected and set(stage['fits'])==set(ids)
            for f in stage['fits'].values():
                assert f['converged'] and set(f['parameters'])==set(keys)
                assert f['reference_check']['maximum_probability_error']<1e-12
                assert f['reference_check']['maximum_RT_location_error']<1e-11
                assert f['reference_check']['trend_gradient_error']<1e-4
                counts['individual_fits']+=1;counts['rescues']+=f['numerical_rescue']
        assert cohort['final_prior']==cohort['trace'][-1]['prior'] and cohort['actors']==cohort['trace'][-1]['fits']

    def arm_values(history):
        posterior=np.array([1.,0.,0.,0.]);values=[];chosen=[]
        for index,row in enumerate(history,1):
            prior=posterior@transition if index>50 else posterior.copy();arm_ev=prior@ev;values.append(arm_ev)
            chosen.append(-200. if row['timed_out'] else float(arm_ev[model.ARMS.index(row['choice'])]))
            if row['timed_out']:posterior=prior
            else:
                arm=model.ARMS.index(row['choice']);category=list(amounts[arm]).index(row['outcome'])
                posterior=prior*emissions[:,arm,category];posterior/=posterior.sum()
        return np.array(values),np.array(chosen)

    def check_score(score,history,parameters,values,chosen):
        cutoff,end=score['cutoff'],score['end'];p=np.array(score['probabilities']);om=1/(1+math.exp(-parameters['omission_logit']))
        assert p.shape==(end-cutoff,6);assert np.max(np.abs(p.sum(axis=1)-1))<1e-12
        residual=chosen[cutoff:end]-((1-om)*np.sum(p*values[cutoff:end],axis=1)-200*om)
        assert np.max(np.abs(residual-score['value_residuals']))<1e-8
        near(float(residual.sum()),score['value_bias']);near(abs(float(residual.sum())),score['value_abs_error'])
        choice=[];brier=[];timing=[];omission=[]
        for i,row in enumerate(history[cutoff:end]):
            omission.append(-math.log(om if row['timed_out'] else 1-om))
            if not row['timed_out'] and row.get('choice_eligible',True):
                a=model.ARMS.index(row['choice']);choice.append(-math.log(p[i,a]));target=np.zeros(6);target[a]=1
                brier.append(float(np.sum((p[i]-target)**2)))
            if not row['timed_out'] and row['response_ms'] is not None:
                x=math.log(row['response_ms']/1000);sigma=math.exp(parameters['log_rt_scale'])
                timing.append(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-score['rt_locations'][i])/sigma)**2)
        near(mean(choice),score['choice_loss']);near(mean(brier),score['brier'])
        if timing:near(mean(timing),score['rt_loss'])
        else:assert score['rt_loss'] is None
        near((sum(choice)+sum(timing)+sum(omission))/(end-cutoff),score['joint_loss'])
        counts['value_residuals']+=end-cutoff;counts['forecast_scores']+=1

    fits={}
    for cutoff in cfg['cutoffs']:
        fitted=job(f'fit-{cutoff}');export=helper.checked(helper.read(root/'fits'/f'scope-{cutoff}-parameters.json'))
        fits[cutoff]=export['models']
        for variant,cohort in fitted['models'].items():
            check_cohort(cohort,histories,cutoff,variant)
            assert fits[cutoff][variant]['actors']=={who:f['parameters'] for who,f in cohort['actors'].items()}
    for index,actor in enumerate(actors):
        result=job(f'evaluate-{index}');who=actor['id'];history=histories[who];values,chosen=arm_values(history)
        row=s['individual'][index];assert row['participant']==who and result['participant']==who
        for variant,data in result['models'].items():
            for score in [*data['forecasts'],data['primary']]:check_score(score,history,fits[score['cutoff']][variant]['actors'][who],values,chosen)
            for metric in ('choice_loss','brier','rt_loss','joint_loss','value_bias','value_abs_error'):
                near(row['primary'][variant][metric],data['primary'][metric])
                near(row['rolling'][variant][metric],mean(f[metric] for f in data['forecasts'] if f[metric] is not None))
            with np.load(root/data['fresh_array_file'],allow_pickle=False) as arrays:
                assert arrays['choices'].shape==(cfg['fresh_repeats'],200)
                assert arrays['choices'].dtype==np.int8 and arrays['outcomes'].dtype==np.int16
                assert np.all(np.isfinite(arrays['response_ms'])) and np.all(arrays['response_ms'][~arrays['rt_available']]==0)
                assert np.all(arrays['choices'][arrays['rt_available']]>=0)
                assert np.array_equal(arrays['outcomes'].sum(axis=1),[r['score'] for r in data['fresh']])
                for window in data['windows']:
                    a,b=window['first']-1,window['last']
                    assert np.array_equal(arrays['outcomes'][:cfg['window_repeats'],a:b].sum(axis=1),[r['score'] for r in window['draws']])
                counts['fresh_full_tasks']+=len(arrays['choices']);counts['fresh_array_files']+=1
        counts['people']+=1
    recovered=defaultdict(list)
    for level in cfg['recovery_levels']:
        for structure in STRUCTURES:
            for repeat in range(cfg['recovery_repeats_per_level']):
                result=job(f'recovery-{level}-{structure}-{repeat}')
                assert set(result['histories'])==set(ids)
                for variant,cohort in result['fits'].items():check_cohort(cohort,result['histories'],150,variant)
                for person in result['individual']:
                    who=person['participant'];truth=result['truth'][who];history=result['histories'][who]
                    assert len(history)==200
                    if level=='empirical':assert truth==fits[200][structure]['actors'][who]
                    else:
                        assert {k:truth[k] for k in model.names('H')}==fits[200]['H']['actors'][who]
                        assert all(abs(truth[k])==.75 for k in EXTRAS[structure])
                    values,chosen=arm_values(history)
                    for variant,score in person['scores'].items():
                        check_score(score,history,result['fits'][variant]['actors'][who]['parameters'],values,chosen)
                    recovered[level,structure].append(person);counts['recovery_full_tasks']+=1
    for (level,structure),rows in recovered.items():
        target=s['recovery'][level][structure];people=defaultdict(list)
        for row in rows:people[row['participant']].append(row)
        for metric in ('choice_loss','joint_loss'):
            winners=Counter(min(VARIANTS,key=lambda name:r['scores'][name][metric]) for r in rows)
            assert dict(winners)==target['selection'][metric]['model_counts']
        for key in ('choice_progress','rt_progress'):
            actual=np.array([mean(r['true_'+key] for r in p) for p in people.values()])
            estimate=np.array([mean(r['estimated_'+key] for r in p) for p in people.values()])
            near(float(np.sqrt(np.mean((actual-estimate)**2))),target[key]['RMSE'])
            if actual.std()>1e-12 and estimate.std()>1e-12:near(float(np.corrcoef(actual,estimate)[0,1]),target[key]['correlation'])
    for scope in ('primary','rolling'):
        for profile in ('all',*helper.PROFILES):
            people=[r for r in s['individual'] if profile=='all' or r['profile']==profile]
            for variant in VARIANTS:
                for metric in ('choice_loss','brier','rt_loss','joint_loss','value_bias','value_abs_error'):
                    near(mean(r[scope][variant][metric] for r in people if r[scope][variant][metric] is not None),s['forecast'][profile][scope]['models'][variant][metric]['mean'])
    expected=5*len(VARIANTS)*3*len(ids)+len(cfg['recovery_levels'])*len(STRUCTURES)*cfg['recovery_repeats_per_level']*len(VARIANTS)*3*len(ids)
    assert counts['individual_fits']==expected and counts['people']==len(ids)
    helper.write(root/'AUDIT.json',helper.seal({'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'summary_file_sha256':helper.sha(root/'summary.json'),'counts':dict(counts),
        'scope':'All empirical/recovery prefix priors, shared-location updates, fit schemas, independent HMM value residuals, likelihood components, saved full-task arrays/window scores, repeat-within-person recovery and forecast aggregation.'}))
    print('Independent audit passed:',dict(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-progress-comparison')
    audit(parser.parse_args().output_dir.resolve())
