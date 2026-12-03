#!/usr/bin/env python3
"""Independent backward episode reconstruction and pooled/individual objective audit."""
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

VARIANTS=('H','set_only','last_outcome','streak')


def near(a,b,tol=1e-8):assert abs(a-b)<tol,(a,b)
def job(path):return helper.checked(json.loads(gzip.decompress(path.read_bytes())))['result']


def independent_states(model,history):
    formed=[]
    for stop in range(len(history)+1):
        recent=[]
        for row in reversed(history[max(0,stop-20):stop]):
            if row['timed_out'] or not row['choice_eligible'] or not row['model_eligible'] or row['choice'] not in model.ARMS:break
            a=model.ARMS.index(row['choice'])
            if a not in recent:recent.append(a)
        formed.append([frozenset(recent[:k]) if len(recent)>=k else frozenset() for k in (1,2,3)])
    result=[]
    for stop in range(len(history)):
        masks=[];runs=[]
        for k,current in enumerate(formed[stop]):
            masks.append(sum(1<<a for a in current));run=0
            if current and stop:
                sign=int(np.sign(history[stop-1]['outcome']))
                if sign:
                    for j in range(stop-1,max(-1,stop-4),-1):
                        if formed[j+1][k]!=current or history[j]['timed_out'] or not history[j]['choice_eligible'] or not history[j]['model_eligible'] or int(np.sign(history[j]['outcome']))!=sign:break
                        run+=sign
            runs.append(run)
        result.append({'masks':masks,'runs':runs})
    return result


def tensor(states,variant):
    width=0 if variant=='set_only' else 2 if variant=='last_outcome' else 6;d=0 if variant=='H' else 3+3*width;x=np.zeros((len(states),6,d))
    for t,state in enumerate(states):
        for k,(mask,run) in enumerate(zip(state['masks'],state['runs'])):
            for a in range(6):
                if variant=='H' or not mask&(1<<a):continue
                x[t,a,k]=1
                if width and run:x[t,a,3+k*width+((0 if run>0 else 1) if width==2 else abs(run)-1+(0 if run>0 else 3))]=1
    return x


def base_trace(model,history,p):
    state=model.Filter('H',p,model.GLOBAL_DEFAULT);probs=[]
    for row in history:probs.append(state.predict(row['index'])['choices'][0].copy());state.observe(row)
    return np.array(probs)


def adjusted(base,x,theta):
    theta=np.array(theta)
    if not len(theta) or not np.any(theta):return base.copy()
    z=np.log(base)+x@theta;z-=z.max(axis=1)[:,None];p=np.exp(z);return p/p.sum(axis=1)[:,None]


def objective(theta,x,base,history,prior,sd):
    p=adjusted(base,x,theta);loss=sum(-math.log(p[j,source_helpers.diagnostic.ARMS.index(r['choice'])]) for j,r in enumerate(history) if not r['timed_out'] and r['choice_eligible'])
    return loss+.5*float(np.sum(((np.array(theta)-np.array(prior))/sd)**2))


def gradient(theta,x,base,history,prior,sd):
    p=adjusted(base,x,theta);g=(np.array(theta)-np.array(prior))/sd**2
    for j,row in enumerate(history):
        if not row['timed_out'] and row['choice_eligible']:g+=p[j]@x[j]-x[j,source_helpers.diagnostic.ARMS.index(row['choice'])]
    return g


def kkt(theta,g):
    g=g.copy()
    for j,v in enumerate(theta):
        if v<=-3+1e-7 and g[j]>0 or v>=3-1e-7 and g[j]<0:g[j]=0.
    assert float(np.max(np.abs(g)))<=1.01e-5,float(np.max(np.abs(g)))


def audit(root,source):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];sv=helper.checked(helper.read(root/'provenance/source-verification.json'))
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    model=source_helpers.frozen_model(root);histories=helper.read(root/'inputs/histories.json');counts={'pooled_objectives':0,'individual_objectives':0,'forecast_records':0,'empirical_cell_records':0,'fresh_tasks':0,'array_files':0,'independent_fresh_state_paths':0};trains={}
    for fold in range(5):
        expected=[i for i in cfg['population_ids'] if cfg['fold_assignment'][i]!=fold]
        for cutoff in cfg['cutoffs']:
            receipt=helper.checked(helper.read(root/'inputs'/f'training-{fold}-{cutoff}.json'));assert receipt['training_ids']==expected
            name=receipt['source_job'];assert helper.sha(source/name)==receipt['source_job_sha256']==sv['files_sha256'][name];old=job(source/name)
            assert receipt['parameters']=={i:f['parameters'] for i,f in old['cohort']['actors'].items()}
            train=job(root/'jobs'/f'train-{fold}-{cutoff}.json.gz');assert train['training_ids']==expected;trains[fold,cutoff]=train;totals={variant:0. for variant in VARIANTS[1:]};gradients={variant:np.zeros(len(train['models'][variant]['coefficients'])) for variant in VARIANTS[1:]}
            for who in expected:
                history=model.canonical(histories[who][:cutoff]);states=independent_states(model,history);base=base_trace(model,history,receipt['parameters'][who])
                for variant in VARIANTS[1:]:
                    fit=train['models'][variant];theta=fit['coefficients'];totals[variant]+=objective(theta,tensor(states,variant),base,history,np.zeros(len(theta)),1e100)
                    gradients[variant]+=gradient(theta,tensor(states,variant),base,history,np.zeros(len(theta)),1e100)
            for variant in VARIANTS[1:]:
                fit=train['models'][variant];theta=np.array(fit['coefficients']);near(totals[variant]+.5*float(np.sum((theta/.5)**2)),fit['objective'],1e-7)
                assert fit['prior']==[0.]*len(theta) and fit['prior_SD']==.5 and fit['projected_gradient_max']<=1e-5;counts['pooled_objectives']+=1
                kkt(theta,gradients[variant]+theta/.5**2)
    for who in cfg['ids']:
        result=job(root/'jobs'/('evaluate-'+who+'.json.gz'));fold=result['fold'];reference=helper.checked(helper.read(root/'inputs'/('reference-'+who+'.json')));history=model.canonical(histories[who]);states=independent_states(model,history)
        assert fold==reference['fold']==cfg['fold_assignment'][who]
        name=reference['source_job'];assert helper.sha(source/name)==reference['source_job_sha256']==sv['files_sha256'][name];old=job(source/name);assert reference['parameters']==old['parameters'] and reference['heads']==old['heads']
        traces={c:base_trace(model,history,reference['parameters'][str(c)]) for c in cfg['cutoffs']};baseline=None
        for variant,r in result['models'].items():
            for cutoff in cfg['cutoffs']:
                fit=r['fits'][str(cutoff)];theta=fit['coefficients'];train=trains[fold,cutoff];assert who not in train['training_ids']
                if variant!='H':
                    prior=train['models'][variant]['coefficients'];assert fit['prior']==prior and fit['prior_SD']==.25
                    near(objective(theta,tensor(states[:cutoff],variant),traces[cutoff][:cutoff],history[:cutoff],prior,.25),fit['objective'],1e-7)
                    kkt(theta,gradient(theta,tensor(states[:cutoff],variant),traces[cutoff][:cutoff],history[:cutoff],prior,.25))
                    assert fit['projected_gradient_max']<=1e-5;counts['individual_objectives']+=1
            for score in [r['primary'],*r['forecasts']]:
                cutoff,end=score['cutoff'],score['end'];p=adjusted(traces[cutoff][:end],tensor(states[:end],variant),r['fits'][str(cutoff)]['coefficients']);chosen=[j for j in range(cutoff,end) if not history[j]['timed_out'] and history[j]['choice_eligible']]
                near(mean(-math.log(p[j,model.ARMS.index(history[j]['choice'])]) for j in chosen),score['choice_loss']);assert np.max(np.abs(p[cutoff:end]-score['probabilities']))<1e-12
                near(mean(float(np.sum((p[j]-np.eye(6)[model.ARMS.index(history[j]['choice'])])**2)) for j in chosen),score['brier']);counts['forecast_records']+=1
                ph=reference['parameters'][str(cutoff)];mu=ph['rt_location']+ph['rt_conflict']*(-np.sum(p*np.log(p),axis=1)/math.log(6)-.5);assert np.max(np.abs(mu[cutoff:end]-score['rt_locations']))<1e-12
                timing=[j for j in range(cutoff,end) if not history[j]['timed_out'] and history[j]['response_ms'] is not None];sigma=math.exp(ph['log_rt_scale'])
                if timing:near(mean(math.log(history[j]['response_ms']/1000)+math.log(sigma)+.5*math.log(2*math.pi)+.5*((math.log(history[j]['response_ms']/1000)-mu[j])/sigma)**2 for j in timing),score['rt_loss'])
                a,b=reference['heads'][str(cutoff)];z=a+b*(np.arange(cutoff,end)/199-.5);near(float(np.mean(np.logaddexp(0,z)-np.array([r['timed_out'] for r in history[cutoff:end]])*z)),score['omission_loss'])
            for role,cutoff,first in (('full',200,1),('primary',150,151)):
                p=adjusted(traces[cutoff],tensor(states,variant),r['fits'][str(cutoff)]['coefficients']);op=np.zeros(18,dtype=int);stay=np.zeros(18,dtype=int);mass=np.zeros(18)
                for j,(row,state) in enumerate(zip(history,states)):
                    if row['index']<first or row['timed_out'] or not row['choice_eligible']:continue
                    action=model.ARMS.index(row['choice'])
                    for k,(bits,run) in enumerate(zip(state['masks'],state['runs'])):
                        if not bits or not run:continue
                        cell=k*6+abs(run)-1+(0 if run>0 else 3);op[cell]+=1;stay[cell]+=bool(bits&(1<<action));mass[cell]+=sum(p[j,a] for a in range(6) if bits&(1<<a))
                record=result['cells'][role][variant];assert record['opportunities']==op.tolist() and record['stays']==stay.tolist();assert np.max(np.abs(mass-record['predicted_mass_sum']))<1e-8;counts['empirical_cell_records']+=1
            with np.load(root/r['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            if variant=='H':
                baseline=arrays;assert helper.sha(source/reference['source_array_file'])==sv['files_sha256'][reference['source_array_file']]
                with np.load(source/reference['source_array_file'],allow_pickle=False) as old_arrays:
                    for key in ('choices','outcomes','response_ms','rt_available'):assert np.array_equal(old_arrays[key][:cfg['fresh_repeats']],arrays[key])
            else:assert np.array_equal(arrays['choices']<0,baseline['choices']<0)
            for repeat,d in enumerate(r['fresh']):
                actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][repeat]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==r['trajectory_hashes'][repeat];near(float(arrays['outcomes'][repeat].sum()),d['score']);counts['fresh_tasks']+=1
            for repeat in sorted({0,min(1,cfg['fresh_repeats']-1),cfg['fresh_repeats']-1}):
                fresh=[{'index':j+1,'choice':'NO_RESPONSE' if a<0 else model.ARMS[int(a)],'timed_out':bool(a<0),'choice_eligible':bool(a>=0),'model_eligible':bool(a>=0),'outcome':float(arrays['outcomes'][repeat,j]),'response_ms':None} for j,a in enumerate(arrays['choices'][repeat])]
                state=independent_states(model,fresh);assert np.array_equal([x['masks'] for x in state],arrays['set_masks'][repeat]);assert np.array_equal([x['runs'] for x in state],arrays['streaks'][repeat]);counts['independent_fresh_state_paths']+=1
            counts['array_files']+=1
    for role,rows in s['cells'].items():
        for j,r in enumerate(rows):
            n=sum(p['cells'][role]['H']['opportunities'][j] for p in s['individual']);y=sum(p['cells'][role]['H']['stays'][j] for p in s['individual']);assert n==r['opportunities'] and y==r['stays']
            if n:near(y/n,r['observed_probability'])
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,
        'scope':'Source-bound whole-fold exclusion, independently backward-reconstructed sets and runs, all pooled/individual shrinkage objectives, future choice/Brier probabilities, empirical18-cell counts/model masses, source/omission controls, every fresh hash/score and sampled independent fresh state paths. No new fits or simulations.'}))
    print('Independent set-persistence audit passed:',counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);base=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2';parser.add_argument('--output-dir',type=Path,default=base/'mab-set-persistence-20261202');parser.add_argument('--source-dir',type=Path,default=base/'mab-window-observer-20261202')
    args=parser.parse_args();audit(args.output_dir.resolve(),args.source_dir.resolve())
