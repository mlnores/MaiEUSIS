#!/usr/bin/env python3
"""Independent observer arithmetic, objectives, future losses and exact controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)
def job(path):return helper.checked(json.loads(gzip.decompress(path.read_bytes())))['result']


def independent(model,history,p):
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);past=[];records=[]
    for row in model.canonical(history):
        pred=state.predict(row['index']);base=pred['choices'][0];recent=past[-20:];valid=[r for r in recent if r['eligible']];den=math.sqrt(max(1,len(valid)))
        counts=np.bincount([r['action'] for r in valid],minlength=6);expected=sum((r['base'] for r in valid),np.zeros(6));choice=(counts-expected)/den
        reward=sum((r['reward'] for r in recent),np.zeros(6))/den;reward-=reward.mean();strength=float(np.linalg.norm(choice));flag=len(valid)>=8 and strength>=1.
        records.append({'features':np.stack([choice,reward],axis=1),'base':base.copy(),'strength':strength,'flagged':flag,'n':len(valid)})
        eligible=not row['timed_out'] and row['choice_eligible'] and row['choice'] in model.ARMS;delta=np.zeros(6);a=model.ARMS.index(row['choice']) if row['choice'] in model.ARMS else -1
        if not row['timed_out'] and row['model_eligible'] and a>=0:delta[a]=row['outcome']/100-state.q[a]
        past.append({'eligible':eligible,'action':a,'base':base.copy(),'reward':delta});state.observe(row)
    return records


def audit(root,source):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];source_v=helper.checked(helper.read(root/'provenance/source-verification.json'))
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    model=source_helpers.frozen_model(root);histories=helper.read(root/'inputs/histories.json');trains={};counts={'training_jobs':0,'new_population_H_objectives':0,'early_target_H_objectives':0,'gain_objectives':0,'forecast_rows':0,'reconstruction_rows':0,'fresh_tasks':0,'array_files':0}
    def objective(history,p,prior):return model.likelihood(history,'H',p,model.GLOBAL_DEFAULT)['joint_nll']+.5*sum(((p[k]-prior[k])/model.PRIOR_SCALES[k])**2 for k in model.names('H'))
    for fold in range(5):
        expected=[i for i in cfg['population_ids'] if cfg['fold_assignment'][i]!=fold]
        for cutoff in cfg['cutoffs']:
            t=job(root/'jobs'/f'train-{fold}-{cutoff}.json.gz');trains[fold,cutoff]=t;assert t['training_ids']==expected and set(t['cohort']['actors'])==set(expected)
            base=model.default_prior([histories[i][:cutoff] for i in expected]);assert t['cohort']['base_prior']==base
            for iteration,stage in enumerate(t['cohort']['trace']):
                prior=base if iteration==0 else {**base,**{k:(sum(t['cohort']['trace'][iteration-1]['fits'][i]['parameters'][k] for i in expected)+base[k])/(len(expected)+1) for k in model.names('H')}}
                assert stage['prior']==prior
                if cutoff<100:
                    for who,f in stage['fits'].items():near(objective(histories[who][:cutoff],f['parameters'],prior),f['objective'],1e-7);counts['new_population_H_objectives']+=1
            if cutoff>=100:
                name=f'jobs/train-MAB-{fold}-{cutoff}.json.gz';assert helper.sha(source/name)==source_v['files_sha256'][name];old=job(source/name)
                assert t['cohort']==old['cohort_fit'] and t['omission']==old['models']['pooled']['omission']
            gains=np.array(t['correction']['gains']);value=2*float(gains@gains);eligible_count=0;flagged_count=0
            for who in expected:
                rows=histories[who][:cutoff];p=t['cohort']['actors'][who]['parameters'];records=independent(model,rows,p)
                for row,r in zip(rows,records):
                    if row['timed_out'] or not row['choice_eligible']:continue
                    shift=np.tanh(r['features']@gains) if r['flagged'] else np.zeros(6);pp=r['base']*np.exp(shift);pp/=pp.sum();value-=math.log(pp[model.ARMS.index(row['choice'])]);eligible_count+=1;flagged_count+=r['flagged']
            near(value,t['correction']['objective'],1e-7);assert eligible_count==t['correction']['choices'] and flagged_count==t['correction']['flagged_choices'];assert np.max(np.abs(gains))<=2
            counts['gain_objectives']+=1;counts['training_jobs']+=1
    for who in cfg['ids']:
        t=job(root/'jobs'/('evaluate-'+who+'.json.gz'));fold=t['fold'];reference=helper.checked(helper.read(root/'inputs'/('reference-'+who+'.json')));assert cfg['fold_assignment'][who]==fold==reference['fold'];history=histories[who]
        source_name='jobs/evaluate-MAB-'+who+'.json.gz';assert helper.sha(source/source_name)==source_v['files_sha256'][source_name];source_target=job(source/source_name)
        assert reference['parameters']==source_target['models']['pooled']['parameters'] and reference['omission_heads']==source_target['models']['pooled']['omission_heads']
        cached={};belief=source_helpers.diagnostic.EnvironmentBelief();task_values=[];chosen_values=[]
        for row in history:
            vals=source_helpers.diagnostic.arm_values(belief.predict(row['index']));task_values.append(vals);chosen_values.append(-200. if row['timed_out'] else float(vals[model.ARMS.index(row['choice'])]));belief.observe(row)
        for cutoff in cfg['cutoffs']:
            train=trains[fold,cutoff];assert who not in train['training_ids'];assert t['gains'][str(cutoff)]==train['correction']['gains'];p=t['parameters'][str(cutoff)];a,b=t['heads'][str(cutoff)]
            if cutoff<100:
                near(objective(history[:cutoff],p,train['cohort']['final_prior']),t['early_fits'][str(cutoff)]['objective'],1e-7);counts['early_target_H_objectives']+=1
                near(b,train['omission']['slope']);z=a+b*((np.arange(cutoff))/199-.5);near(float(np.sum(1/(1+np.exp(-z))-[r['timed_out'] for r in history[:cutoff]]))+a-train['omission']['final_prior'],0.,1e-7)
            else:assert p==reference['parameters'][str(cutoff)] and [a,b]==reference['omission_heads'][str(cutoff)]
            cached[cutoff]=independent(model,history[:200 if cutoff==200 else cutoff+25],p)
        all_arrays={};baseline=None
        for variant,r in t['models'].items():
            blocks=[(record,200,False) for record in r['full_history_observations']]
            for record in r['forecasts']:
                cutoff=((record['index']-1)//25)*25;blocks.append((record,cutoff,True))
            for record,cutoff,forecast in blocks:
                i=record['index'];x=cached[cutoff][i-1];early=26<=i<=100;late=151<=i<=175;allowed=variant=='always_correction' or variant=='window_correction' and (early or late)
                assert record['flagged']==x['flagged'] and record['responses_in_buffer']==x['n'];near(record['strength'],x['strength'],1e-11)
                assert np.max(np.abs(np.array(record['features'])-x['features']))<1e-11
                shift=np.tanh(x['features']@np.array(t['gains'][str(cutoff)])) if x['flagged'] and allowed else np.zeros(6);prob=x['base']*np.exp(shift);prob/=prob.sum()
                assert np.max(np.abs(prob-record['probabilities']))<1e-12 and np.max(np.abs(shift-record['shift']))<1e-11;assert record['applied']==bool(np.any(shift!=0))
                row=history[i-1]
                p=t['parameters'][str(cutoff)];location=p['rt_location']+p['rt_conflict']*(-float(prob@np.log(prob))/math.log(6)-.5);near(location,record['rt_location'])
                if not row['timed_out'] and row['choice_eligible']:
                    near(-math.log(prob[model.ARMS.index(row['choice'])]),record['choice_nll']);near(float(np.sum((prob-np.eye(6)[model.ARMS.index(row['choice'])])**2)),record['brier'])
                if not row['timed_out'] and row['response_ms'] is not None:
                    x=math.log(row['response_ms']/1000);sigma=math.exp(p['log_rt_scale']);near(x+math.log(sigma)+.5*math.log(2*math.pi)+.5*((x-location)/sigma)**2,record['rt_nll'])
                a,b=t['heads'][str(cutoff)];z=a+b*((i-1)/199-.5);near(float(np.logaddexp(0,z)-row['timed_out']*z),record['omission_nll'])
                value=float(prob@task_values[i-1]);choice=(1-float(row['timed_out']))*(chosen_values[i-1]-value);om=(1/(1+math.exp(-z))-float(row['timed_out']))*(value+200)
                near(choice,record['responded_choice_component']);near(om,record['omission_component']);near(choice+om,record['value_residual'])
                counts['forecast_rows' if forecast else 'reconstruction_rows']+=1
            with np.load(root/r['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            all_arrays[variant]=arrays
            if variant=='baseline':
                baseline=arrays;source_file=source_target['models']['pooled']['array_file'];assert helper.sha(source/source_file)==source_v['files_sha256'][source_file]
                with np.load(source/source_file,allow_pickle=False) as old:
                    for key in old.files:assert np.array_equal(old[key][:cfg['fresh_repeats']],arrays[key])
            else:assert np.array_equal(arrays['choices']<0,baseline['choices']<0)
            if variant=='observe_only':
                assert r['forecasts']==t['models']['baseline']['forecasts'] and r['full_history_observations']==t['models']['baseline']['full_history_observations']
                for key in arrays:assert np.array_equal(arrays[key],baseline[key])
            if variant=='window_correction':
                assert not np.any(arrays['applied'][:,np.r_[0:25,100:150,175:200]])
                for key in ('choices','outcomes','response_ms','rt_available'):assert np.array_equal(arrays[key][:,:25],baseline[key][:,:25])
            assert np.max(arrays['maximum_shift'])<=1 and not np.any(arrays['applied']&~arrays['flagged'])
            for repeat,d in enumerate(r['fresh']):
                actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][repeat]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==r['trajectory_hashes'][repeat]
                near(float(arrays['outcomes'][repeat].sum()),d['score']);near(float(arrays['applied'][repeat].mean()),d['applied_rate']);counts['fresh_tasks']+=1
            counts['array_files']+=1
    for variant,stats in s['reconstruction'].items():
        for key,d in stats.items():
            errors=[abs(r['fresh'][variant][key]['mean']-r['observed'][key]) for r in s['individual'] if r['observed'].get(key) is not None and r['fresh'][variant][key]['mean'] is not None]
            if errors:near(mean(errors),d['MAE']['mean'])
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,
        'scope':'Source-bound fold exclusion and population priors, all new H and shared gain objectives, independent count-minus-expected lag arithmetic for empirical traces/forecasts, bounded correction probabilities and losses, exact observation/source/prewindow/omission controls and all fresh hashes/scores. No new fits or simulations.'}))
    print('Independent window-observer audit passed:',counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);base=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2';parser.add_argument('--output-dir',type=Path,default=base/'mab-window-observer-20261202');parser.add_argument('--source-dir',type=Path,default=base/'demographic-profiles-20261202')
    args=parser.parse_args();audit(args.output_dir.resolve(),args.source_dir.resolve())
