#!/usr/bin/env python3
"""Independent read-only priors, log-odds belief filter and output audit."""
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
from scipy.special import expit
import tbs_feature_ablation as helper


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)


def job(path):return helper.checked(json.loads(gzip.decompress(path.read_bytes())))['result']


def evidence(history,variant,arms):
    counts=np.ones((6,3));groups=np.arange(6) if variant=='arm_belief' else np.array([0,0,0,1,1,1]);h=np.array([1/16]*3+[1/4]*3) if variant=='arm_belief' else np.array([1/16,1/4])
    post=np.zeros(len(h));values=[]
    for row in history:
        prior=post if row['index']<=50 else post*(1-h)+(1-post)*h
        p=counts/counts.sum(axis=1)[:,None];dist=(1-prior[groups,None])*p+prior[groups,None]*p[:,[1,0,2]]
        values.append((dist[:,0]-dist[:,2])*[1,1,1,2,2,2]);post=prior.copy()
        if not row['timed_out'] and row['model_eligible'] and row['choice'] in arms:
            a=arms.index(row['choice']);k={1:0,0:1,-1:2}[int(np.sign(row['outcome']))]
            if row['index']<=50:counts[a,k]+=1
            else:
                g=groups[a];logodds=math.log(prior[g]/(1-prior[g]))+math.log(p[a,[1,0,2][k]]/p[a,k]);post[g]=expit(logodds)
    return np.array(values),counts


def trace(model,history,p,feature):
    base={k:p[k] for k in model.names('H')};state=model.Filter('H',base,model.GLOBAL_DEFAULT);prob=[];mu=[];choices=[];rt=[];om=[]
    for i,row in enumerate(history):
        pred=state.predict(i+1);weights=np.log(pred['choices'][0])+p.get('belief_weight',0.)*feature[i];weights-=weights.max();probs=np.exp(weights);probs/=probs.sum();prob.append(probs)
        location=p['rt_location']+p['rt_conflict']*(-float(probs@np.log(probs))/math.log(6)-.5);mu.append(location)
        choices.append(-math.log(probs[model.ARMS.index(row['choice'])]) if not row['timed_out'] and row['choice_eligible'] else 0.)
        x=math.log(row['response_ms']/1000) if not row['timed_out'] and row['response_ms'] is not None else None
        sigma=math.exp(p['log_rt_scale']);rt.append(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-location)/sigma)**2 if x is not None else 0.)
        z=p['omission_logit'];om.append(float(np.logaddexp(0,z)-row['timed_out']*z));state.observe(row)
    return np.array(prob),np.array(mu),np.array(choices),np.array(rt),np.array(om)


def audit(root,source):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration']
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    source_v=helper.checked(helper.read(root/'provenance/source-verification.json'));runtime=root/'provenance/runtime';sys.path.insert(0,str(runtime));model=importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    assert Path(model.__file__).resolve().is_relative_to(runtime.resolve());histories=helper.read(root/'inputs/histories.json');counts={'prefix_objectives':0,'population_priors':0,'forecast_records':0,'fresh_tasks':0,'array_files':0}
    priors={}
    for fold in range(5):
        expected={i for i,f in cfg['fold_assignment'].items() if f!=fold}
        for cutoff in cfg['cutoffs']:
            receipt=helper.checked(helper.read(root/'inputs'/f'prior-{fold}-{cutoff}.json'));name=f'jobs/train-MAB-{fold}-{cutoff}.json.gz'
            assert helper.sha(source/name)==source_v['files_sha256'][name];old=job(source/name)
            assert receipt['prior']==old['cohort_fit']['final_prior'] and set(receipt['training_ids'])==set(old['training_ids'])==expected
            priors[fold,cutoff]=receipt['prior'];counts['population_priors']+=1
    for who in cfg['ids']:
        value=job(root/'jobs'/(who+'.json.gz'));fold=value['fold'];reference=helper.checked(helper.read(root/'inputs'/f'reference-{who}.json'));name='jobs/evaluate-MAB-'+who+'.json.gz'
        assert helper.sha(source/name)==source_v['files_sha256'][name];old=job(source/name)
        assert reference['omission_heads']==old['models']['pooled']['omission_heads'] and reference['parameters']==old['models']['pooled']['parameters']
        assert fold==cfg['fold_assignment'][who]==reference['fold'];history=histories[who]
        baseline_missed=None
        for variant,r in value['models'].items():
            feature,learned=evidence(history,variant,model.ARMS)
            if variant=='H':feature[:]=0
            traces={}
            for cutoff in cfg['cutoffs']:
                fit=r['fits'][str(cutoff)];p=fit['parameters'];prob,mu,choice,rt,om=trace(model,history,p,feature);traces[cutoff]=(prob,mu,choice,rt)
                assert np.array_equal(fit['learned_counts'],learned)
                penalty=.5*sum(((p[k]-priors[fold,cutoff][k])/model.PRIOR_SCALES[k])**2 for k in model.names('H'))+.5*p.get('belief_weight',0.)**2
                near(float(np.sum(choice[:cutoff]+rt[:cutoff]+om[:cutoff]))+penalty,fit['objective'],1e-7);counts['prefix_objectives']+=1
            for record in [r['primary'],*r['forecasts']]:
                start,end=record['cutoff'],record['end'];prob,mu,choice,rt=traces[start];selected=[j for j in range(start,end) if not history[j]['timed_out'] and history[j]['choice_eligible']]
                near(float(np.mean(choice[selected])),record['choice_loss']);assert np.max(np.abs(prob[start:end]-record['probabilities']))<1e-12
                near(mean(float(np.sum((prob[j]-np.eye(6)[model.ARMS.index(history[j]['choice'])])**2)) for j in selected),record['brier'])
                available=[j for j in range(start,end) if not history[j]['timed_out'] and history[j]['response_ms'] is not None]
                if available:near(float(np.mean(rt[available])),record['rt_loss'])
                a,b=reference['omission_heads'][str(start)];z=a+b*((np.arange(start+1,end+1)-1)/199-.5);miss=np.array([h['timed_out'] for h in history[start:end]])
                near(float(np.mean(np.logaddexp(0,z)-miss*z)),record['omission_loss']);counts['forecast_records']+=1
            with np.load(root/r['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            if variant=='H':baseline_missed=arrays['choices']<0
            else:assert np.array_equal(baseline_missed,arrays['choices']<0)
            for repeat,d in enumerate(r['fresh']):
                actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][repeat]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==r['trajectory_hashes'][repeat]
                near(float(arrays['outcomes'][repeat].sum()),d['score']);missed=arrays['choices'][repeat]<0
                assert np.all(arrays['outcomes'][repeat][missed]==-200) and not np.any(arrays['rt_available'][repeat][missed])
                counts['fresh_tasks']+=1
            assert arrays['choices'].shape==(cfg['fresh_repeats'],200);counts['array_files']+=1
    for variant,stats in s['reconstruction'].items():
        for key,d in stats.items():
            errors=[abs(r['fresh'][variant][key]['mean']-r['observed'][key]) for r in s['individual'] if r['fresh'][variant][key]['mean'] is not None and r['observed'].get(key) is not None]
            if errors:near(mean(errors),d['MAE']['mean'])
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,
        'scope':'Source-bound whole-fold priors and identical omission heads, independently learned stable-phase templates and log-odds belief filters, scalar policy/RT prefix objectives and future choice/RT/omission losses, all fresh hashes/scores and reconstruction means. No new fits or simulations.'}))
    print('Independent belief audit passed:',counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);base=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2';p.add_argument('--output-dir',type=Path,default=base/'mab-belief-learning-20261202');p.add_argument('--source-dir',type=Path,default=base/'demographic-profiles-20261202')
    a=p.parse_args();audit(a.output_dir.resolve(),a.source_dir.resolve())
