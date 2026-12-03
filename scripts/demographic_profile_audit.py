#!/usr/bin/env python3
"""Independent fold/prior/forecast/trajectory audit without fitting models."""
import argparse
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


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration']
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    metadata={p['participant_id']:p for p in helper.checked(helper.read(root/'inputs/demographics.json'))['participants']}
    ids=cfg['ids'];counts={'training_fits_checked':0,'population_priors_checked':0,'test_priors_checked':0,'forecast_records':0,'full_tasks':0,'array_files':0}
    histories={task:helper.read(root/'inputs'/f'{task}-histories.json') for task in ('MAB','TBS')}
    runtime=root/'provenance/runtime';sys.path.insert(0,str(runtime));mab=importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    assert Path(mab.__file__).resolve().is_relative_to(runtime.resolve())
    tbs=helper.frozen_model(root)
    def job(key):
        value=helper.checked(json.loads(gzip.decompress((root/'jobs'/(key+'.json.gz')).read_bytes())))
        assert value['manifest_sha256']==m['sha256'];return value['result']
    def meta(variant):return {i:metadata[cfg['shuffled_donor'][i]] for i in ids} if variant=='shuffled' else metadata
    def xmatrix(which,people,code):
        return np.array([[(which[i]['age_years']-code['age_mean'])/10 if k=='age' else float(which[i]['recorded_sex']=='f')-code['female_mean'] for k in code['features']] for i in people],dtype=float).reshape(len(people),len(code['features']))
    assert set(cfg['fold_assignment'])==set(ids)
    assert all(cfg['shuffled_donor'][i]!=i for i in ids) and set(cfg['shuffled_donor'].values())==set(ids)
    trains={}
    for task in ('MAB','TBS'):
        for fold in range(cfg['folds']):
            expected=[i for i in ids if cfg['fold_assignment'][i]!=fold]
            for cutoff in cfg['cutoffs'][task]:
                t=job(f'train-{task}-{fold}-{cutoff}');trains[task,fold,cutoff]=t;assert t['training_ids']==expected
                if task=='MAB':
                    base=mab.default_prior([mab.canonical(histories[task][i][:cutoff]) for i in expected]);cohort=t['cohort_fit'];assert cohort['base_prior']==base
                    for iteration,stage in enumerate(cohort['trace']):
                        if iteration==0:assert stage['prior']==base
                        else:
                            previous=cohort['trace'][iteration-1]['fits'];target=mab.pooled_prior([previous[i]['parameters'] for i in expected],base,'H')
                            assert stage['prior']==target
                        assert set(stage['fits'])==set(expected);counts['training_fits_checked']+=len(expected)
                    names=t['parameter_names'];targets=np.array([[cohort['actors'][i]['parameters'][k] for k in names] for i in expected])
                else:
                    targets=np.array([[p['intercept'],*p['coefficients']] for p in [job('point-TBS-'+i)['fits'][str(cutoff)]['parameters'] for i in expected]])
                for variant,f in t['models'].items():
                    r=f['prior_regression'];assert r['training_ids']==expected;which=meta(variant);code=r['encoding']
                    near(code['age_mean'],mean(which[i]['age_years'] for i in expected));near(code['female_mean'],mean(float(which[i]['recorded_sex']=='f') for i in expected))
                    x=xmatrix(which,expected,code);center=np.array(r['center']);width=np.array(r['widths']);y=(targets-center)/width
                    if task=='MAB':
                        assert np.max(np.abs(center-[cohort['final_prior'][k] for k in names]))<1e-12
                        assert np.max(np.abs(width-[mab.PRIOR_SCALES[k] for k in names]))<1e-12
                    else:
                        assert np.max(np.abs(center-targets.sum(axis=0)/(len(expected)+1)))<1e-12
                        penalties=np.array([.001]+[10. if k in ('pressure','final_required_gain','offer_goal_attainment_difference') else 1. for k in t['parameter_names'][1:]])
                        assert np.max(np.abs(width-1/np.sqrt(penalties)))<1e-12
                    target=np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@y) if x.shape[1] else np.zeros((0,len(center)))
                    assert np.max(np.abs(target-np.array(r['weights']).reshape(target.shape)),initial=0)<1e-10
                    counts['population_priors_checked']+=1
                    if task=='MAB':
                        fitted=f['omission'];assert fitted['training_ids']==expected;yy=np.array([[row['timed_out'] for row in histories[task][i][:cutoff]] for i in expected],dtype=float)
                        z=np.c_[np.ones(len(expected)),xmatrix(which,expected,fitted['encoding'])];progress=(np.arange(1,cutoff+1)-1)/199-.5
                        rate=(float(yy.sum())+.5)/(yy.size+1);base=float(np.clip(math.log(rate/(1-rate)),-10,-.05));near(base,fitted['base_prior'])
                        for iteration,stage in enumerate(fitted['trace']):
                            prior=base if iteration==0 else (sum(fitted['trace'][iteration-1]['intercepts'])+base)/(len(expected)+1);near(prior,stage['prior'])
                            beta=np.array(stage.get('beta',[stage.get('slope')]),dtype=float);a=np.array(stage['intercepts']);logits=a[:,None]+(z@beta)[:,None]*progress;p=1/(1+np.exp(-logits))
                            gradient=z.T@np.sum((p-yy)*progress,axis=1)+beta/np.array([4.]+[1.]*(len(beta)-1))
                            for j,(lo,hi) in enumerate([(-8,8)]+[(-4,4)]*(len(beta)-1)):
                                if beta[j]<=lo+1e-7 and gradient[j]>0 or beta[j]>=hi-1e-7 and gradient[j]<0:gradient[j]=0.
                            assert float(np.max(np.abs(gradient)))<2e-5
                            objective=float(np.sum(np.logaddexp(0,logits)-yy*logits)+.5*np.sum((a-prior)**2)+.5*np.sum(beta**2/np.array([4.]+[1.]*(len(beta)-1))))
                            near(objective,stage['objective'])
    for task in ('MAB','TBS'):
        for who in ids:
            value=job(f'evaluate-{task}-{who}');fold=cfg['fold_assignment'][who];assert value['fold']==fold
            for variant,r in value['models'].items():
                if variant!='reference':
                    for cutoff in cfg['cutoffs'][task]:
                        train=trains[task,fold,cutoff];assert who not in train['training_ids'];reg=train['models'][variant]['prior_regression'];x=xmatrix(meta(variant),[who],reg['encoding'])
                        weights=np.array(reg['weights']).reshape(x.shape[1],len(reg['center']));prior=np.array(reg['center'])+np.array(reg['widths'])*(x@weights)[0]
                        fit=r['fit_records'][str(cutoff)]
                        if task=='TBS':
                            assert np.max(np.abs(prior-fit['prior']))<1e-10
                            data=helper.matrix(tbs,histories[task][who][:cutoff],'goal_previous_gain');p=r['parameters'][str(cutoff)]
                            x=data['x'];means=x.mean(axis=(0,1));scales=x.reshape(-1,x.shape[-1]).std(axis=0,ddof=1);scales[scales<1e-12]=1.
                            assert np.max(np.abs(means-p['means']))<1e-12 and np.max(np.abs(scales-p['scales']))<1e-12
                            z=np.concatenate([np.ones((*x.shape[:2],1)),(x-means)/scales],axis=2);theta=np.array([p['intercept'],*p['coefficients']])
                            objective,_=tbs.latent.objective(theta,z,data['y'],data['gains'],np.zeros(len(theta)))
                            penalties=np.array([.001]+[10. if k in ('pressure','final_required_gain','offer_goal_attainment_difference') else 1. for k in data['names']])
                            near(objective+.5*float(np.sum(penalties*(theta-prior)**2)),fit['objective'],1e-7)
                        else:
                            names=train['parameter_names'];prior_dict=dict(train['cohort_fit']['final_prior']);prior_dict.update({k:float(np.clip(a,*mab.BOUNDS[k])) for k,a in zip(names,prior)})
                            parameter=fit['parameters'];likelihood=mab.likelihood(histories[task][who][:cutoff],'H',parameter,mab.GLOBAL_DEFAULT)['joint_nll']
                            penalty=.5*sum(((parameter[k]-prior_dict[k])/mab.PRIOR_SCALES[k])**2 for k in mab.names('H'));near(likelihood+penalty,fit['objective'],1e-7)
                        counts['test_priors_checked']+=1
                for score in [*r['forecasts'],r['primary']]:
                    c,end=score['cutoff'],score['end'];history=histories[task][who]
                    if task=='MAB':
                        p=np.array(score['probabilities']);selected=[(j,row) for j,row in enumerate(history[c:end]) if not row['timed_out'] and row['choice_eligible']]
                        near(mean(-math.log(p[j,mab.ARMS.index(row['choice'])]) for j,row in selected),score['choice_loss'])
                        near(mean(float(np.sum((p[j]-np.eye(6)[mab.ARMS.index(row['choice'])])**2)) for j,row in selected),score['brier'])
                        a,b=r['omission_heads'][str(c)];z=a+b*((np.arange(c+1,end+1)-1)/199-.5);miss=np.array([row['timed_out'] for row in history[c:end]],dtype=float)
                        near(float(np.mean(np.logaddexp(0,z)-miss*z)),score['omission_loss'])
                        choice=np.array(score['conditional_choice_values']);observed=np.array(score['observed_choice_values']);omission=1/(1+np.exp(-z))
                        residual=(1-miss)*(observed-choice)+(omission-miss)*(choice+200);near(float(residual.sum()),score['value_bias'])
                    else:
                        p=np.array([row['risky_probability'] for row in score['prediction']]);y=np.array([row['observed_risky'] for row in score['prediction']])
                        near(float(np.mean(-np.log(np.clip(np.where(y,p,1-p),1e-12,1)))),score['choice_loss']);near(float(np.mean((p-y)**2)),score['brier'])
                    counts['forecast_records']+=1
                with np.load(root/r['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
                assert arrays['choices'].shape==(cfg['fresh_repeats'],200 if task=='MAB' else 192)
                for repeat,expected in enumerate(r['trajectory_hashes']):
                    actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][repeat]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==expected
                    actual_score=float(arrays['outcomes'][repeat].sum()) if task=='MAB' else float(arrays['block_scores'][repeat].sum())
                    near(actual_score,r['fresh'][repeat]['score'])
                    if task=='TBS':near(float(np.mean(arrays['block_scores'][repeat]>=arrays['targets'][repeat])),r['fresh'][repeat]['attainment'])
                counts['full_tasks']+=len(r['fresh']);counts['array_files']+=1
    for task in ('MAB','TBS'):
        rows=[r for r in s['individual'] if r['task']==task]
        for scope in ('primary','rolling'):
            for variant,stats in s['tasks'][task]['groups']['all'][scope]['models'].items():
                for key,stat in stats.items():
                    x=[p[scope][variant][key] for p in rows if p[scope][variant][key] is not None]
                    if x:near(mean(x),stat['mean'])
    helper.write(root/'AUDIT.json',helper.seal({'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'summary_file_sha256':helper.sha(root/'summary.json'),
        'counts':counts,'scope':'Every heldout fold exclusion, prefix-only pooled prior, training-only demographic centering/ridge regression, omission KKT objective, individual test prior/objective, future losses/calibration, complete fresh hashes/scores and aggregate means. No new fits or simulations.'}))
    print('Independent demographic audit passed:',counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/demographic-profiles-20261202')
    audit(p.parse_args().output_dir.resolve())
