#!/usr/bin/env python3
"""Independent reconstruction, probability filtering and real-data directional audit."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean
import numpy as np
import mab_duration_audit as episodes
import mab_set_audit as residual
import mab_engagement_reference as reference
import mab_engagement_models as native
import mab_discrepancy_study as source_helpers
import mab_refit_metrics as values
import tbs_feature_ablation as helper

near=residual.near;job=residual.job
GM=np.array([math.log(.02/.98),math.log(.2/.8),0.,0.,0.,0.]);GS=np.array([1.,1.,.3,1.,.35,1.]);IS=np.array([1.,1.,.5])
GB=[(-8.,0.),(-5.,2.),(0.,.95),(0.,4.),(-1.5,1.5),(-4.,4.)]


def data_for(model,rows,p,theta,head):
    states=episodes.independent_states(model,rows);base=residual.base_trace(model,rows,p);prob=residual.adjusted(base,episodes.tensor(states,'duration_member') if len(theta) else np.zeros((len(rows),6,0)),theta)
    out=np.zeros((len(rows),20));out[:,:6]=prob;previous=None
    for j,r in enumerate(rows):
        out[j,6:12]=np.eye(6)[previous] if previous is not None else np.ones(6)/6;out[j,12]=head[0]+head[1]*(j/199-.5);out[j,13]=p['rt_location']+p['rt_conflict']*(-float(prob[j]@np.log(prob[j]))/math.log(6)-.5);out[j,14]=math.exp(p['log_rt_scale'])
        out[j,15]=model.ARMS.index(r['choice']) if r['choice'] in model.ARMS else 0;out[j,16]=not r['timed_out'] and r['choice_eligible'];out[j,17]=r['timed_out'];out[j,18]=not r['timed_out'] and r['response_ms'] is not None;out[j,19]=math.log(r['response_ms']/1000) if out[j,18] else 0.
        previous=int(out[j,15]) if out[j,16] else None
    return out,states


def kind(v):return 2 if v in ('H','member','status_timing') else 1 if v.startswith('habit') else 0


def limits(v,n,population):
    g=list(GB);local=[(-2.5,2.5)]*3
    if not v.endswith('_time'):g[5]=(0.,0.)
    if v=='status_timing':g=[GB[4] if j==4 else (float(x),float(x)) for j,x in enumerate(GM)];local=[(0.,0.),(0.,0.),(-2.5,2.5)]
    return np.array((g if population else [])+local*n).T


def check_fit(data,fit,v,population,seed):
    if data.ndim==2:data=data[None]
    g=np.array(fit['global']);eta=np.array(fit['individual']);theta=np.r_[g,eta.ravel()] if population else eta.ravel();n=len(data);low,high=limits(v,n,population)
    assert np.all(theta>=low-1e-10) and np.all(theta<=high+1e-10) and fit['converged']
    nll=sum(reference.trace(row,g,person,kind(v))[:,9:12].sum() for row,person in zip(data,eta));penalty=.5*float(np.sum((eta/IS)**2))
    if population:penalty+=.5*float(np.sum(((g-GM)/GS)**2))
    near(float(nll)+penalty,fit['objective'],1e-7)
    def raw(z):
        gg=z[:6] if population else g;ee=z[6:].reshape(n,3) if population else z.reshape(n,3);value,jac,_=native.evaluate(data,gg,ee,v);value+=.5*float(np.sum((ee/IS)**2));ig=jac[:,6:]+ee/IS**2
        if population:return value+.5*float(np.sum(((gg-GM)/GS)**2)),np.r_[jac[:,:6].sum(axis=0)+(gg-GM)/GS**2,ig.ravel()]
        return value,ig.ravel()
    value,gradient=raw(theta);projected=gradient.copy();projected[((theta<=low+1e-7)&(gradient>0))|((theta>=high-1e-7)&(gradient<0))]=0.;assert np.max(np.abs(projected))<=1.001e-4;near(float(np.max(np.abs(projected))),fit['projected_gradient_max'],1e-7)
    # Off-optimum directional finite differences detect derivative errors even
    # when the fitted optimum has near-zero gradient. Bounds respected exactly.
    rng=np.random.default_rng(seed);probe=theta.copy();free=high>low;probe[free]=np.clip(probe[free]+rng.normal(0,.02,free.sum()),low[free]+.001,high[free]-.001)
    for i in range(2):
        direction=rng.normal(size=len(theta));direction[~free]=0
        if population:direction[6:]=0 if i==0 else direction[6:];direction[:6]=direction[:6] if i==0 else 0
        norm=float(np.linalg.norm(direction))
        if norm==0:continue
        direction/=norm;h=1e-5;analytic=float(raw(probe)[1]@direction);numeric=(raw(probe+h*direction)[0]-raw(probe-h*direction)[0])/(2*h);near(analytic,numeric,2e-4)


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    base=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2';sources={'duration':base/'mab-set-duration-20261202','window':base/'mab-window-observer-20261202'};sv={k:helper.checked(helper.read(root/'provenance'/f'{k}-verification.json')) for k in sources}
    def bindings(r):
        for b in r['bindings']:assert helper.sha(sources[b['source']]/b['path'])==b['sha256']==sv[b['source']]['files_sha256'][b['path']]
    model=source_helpers.frozen_model(root);histories=helper.read(root/'inputs/histories.json');training={};counts={k:0 for k in ('member_calibration_objectives','population_engagement_objectives','target_engagement_objectives','forecast_records','full_filter_records','fresh_tasks','array_files','independent_fresh_paths','aggregate_means')}
    for fold in cfg['folds_to_run']:
        expected=[who for who in cfg['population_ids'] if cfg['fold_assignment'][who]!=fold]
        for c in cfg['cutoffs']:
            r=helper.checked(helper.read(root/'inputs'/f'training-{fold}-{c}.json'));bindings(r);t=job(root/'jobs'/f'train-{fold}-{c}.json.gz');training[fold,c]=t;assert r['training_ids']==t['training_ids']==expected
            w=job(sources['window']/r['bindings'][2]['path']);assert r['parameters']=={i:f['parameters'] for i,f in w['cohort']['actors'].items()};assert r['heads']=={i:[w['omission']['intercepts'][j],w['omission']['slope']] for j,i in enumerate(expected)}
            assert r['member_pooled']==job(sources['duration']/r['bindings'][1]['path'])['models']['duration_member'];dataset=[]
            for who in expected:
                rows=model.canonical(histories[who][:c]);states=episodes.independent_states(model,rows);basep=residual.base_trace(model,rows,r['parameters'][who]);fit=t['member_adapted'][who];theta=fit['coefficients'];prior=r['member_pooled']['coefficients'];x=episodes.tensor(states,'duration_member')
                assert fit['prior']==prior and fit['prior_SD']==.25;near(residual.objective(theta,x,basep,rows,prior,.25),fit['objective'],1e-7);residual.kkt(theta,residual.gradient(theta,x,basep,rows,prior,.25));counts['member_calibration_objectives']+=1
                data,_=data_for(model,rows,r['parameters'][who],theta,r['heads'][who]);dataset.append(data)
            dataset=np.stack(dataset)
            for j,(variant,fit) in enumerate(t['models'].items()):check_fit(dataset,fit,variant,True,20261202+c+fold*1000+j);counts['population_engagement_objectives']+=1
            print('Audited training',fold,c,flush=True)
    for who in cfg['ids']:
        result=job(root/'jobs'/f'evaluate-{who}.json.gz');r=helper.checked(helper.read(root/'inputs'/f'reference-{who}.json'));bindings(r);fold=r['fold'];assert fold==result['fold']==cfg['fold_assignment'][who];old=job(sources['duration']/r['bindings'][0]['path']);oldH=helper.checked(helper.read(sources['duration']/r['bindings'][1]['path']));assert r['parameters']==oldH['parameters'] and r['heads']==oldH['heads']
        history=model.canonical(histories[who]);task_values=values.task_values(model,history);cache={}
        for c in cfg['cutoffs']:
            for mode in ('H','member'):
                theta=[] if mode=='H' else old['models']['duration_member']['fits'][str(c)]['coefficients'];data,states=data_for(model,history,r['parameters'][str(c)],theta,r['heads'][str(c)]);cache[c,mode]=(data,states)
        for variant,record in result['models'].items():
            mode='H' if variant=='H' else 'member';traces={}
            for c in cfg['cutoffs']:
                fit=record['fits'][str(c)];data,states=cache[c,mode];g=np.array(fit['global']);eta=np.array(fit['individual'][0]);assert who not in training[fold,c]['training_ids']
                if variant in ('H','member'):assert fit['source_baseline'] and np.array_equal(g,GM) and np.array_equal(eta,np.zeros(3))
                else:
                    assert fit['global']==training[fold,c]['models'][variant]['global'];check_fit(data[:c],fit,variant,False,20261202+c);counts['target_engagement_objectives']+=1
                traces[c]=reference.trace(data,g,eta,kind(variant))
            for score in [record['primary'],*record['forecasts']]:
                c,end=score['cutoff'],score['end'];out=traces[c][c:end];data=cache[c,mode][0][c:end];eligible=data[:,16].astype(bool);timed=data[:,18].astype(bool);actions=data[:,15].astype(int);prob=out[:,3:9]
                near(float(out[eligible,10].mean()),score['choice_loss']);near(float(np.mean(np.sum((prob[eligible]-np.eye(6)[actions[eligible]])**2,axis=1))),score['brier']);near(float(out[:,9].mean()),score['omission_loss']);near(float(out[:,9:12].sum()/(end-c)),score['joint_loss']);assert np.max(np.abs(prob-score['probabilities']))<1e-12;assert np.max(np.abs(out[:,2]-score['omission_probabilities']))<1e-12
                if np.any(timed):near(float(out[timed,11].mean()),score['rt_loss'])
                mu=out[:,12] if variant in ('H','member') else out[:,12:14];assert np.max(np.abs(mu-score['rt_locations']))<1e-12
                conditional=np.sum(prob*np.array(task_values['arm_values'])[c:end],axis=1);chosen=np.array(task_values['chosen_expected_values'])[c:end];miss=data[:,17];value=(1-miss)*(chosen-conditional)+(out[:,2]-miss)*(conditional+200);near(float(value.sum()),score['value_bias']);counts['forecast_records']+=1
            assert np.max(np.abs(traces[200]-record['full_trace']))<1e-10;counts['full_filter_records']+=1
            with np.load(root/record['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            if variant in ('H','member'):
                source=old['models']['H' if variant=='H' else 'duration_member'];assert record['primary']==source['primary'];assert record['forecasts']==[f for f in source['forecasts'] if f['cutoff'] in cfg['cutoffs']]
                assert helper.sha(sources['duration']/source['array_file'])==sv['duration']['files_sha256'][source['array_file']]
                with np.load(sources['duration']/source['array_file'],allow_pickle=False) as previous:
                    for key in previous.files:assert np.array_equal(previous[key][:cfg['fresh_repeats']],arrays[key])
            for i,draw in enumerate(record['fresh']):
                actual=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][i]).tobytes() for k in sorted(arrays))).hexdigest();assert actual==record['trajectory_hashes'][i];near(float(arrays['outcomes'][i].sum()),draw['score']);assert not np.any(arrays['rt_available'][i][arrays['choices'][i]<0]);counts['fresh_tasks']+=1
            # Independently validate generated observable filters, exact episode
            # state and true-state transitions for two complete fixed paths.
            from socratic_prototype.simulation import uniform
            seed_tag=f"{cfg['seed']}:free:{who}"
            import mab_omission_simulation as streams
            random=streams.streams(model,seed_tag,cfg['fresh_repeats'])
            for i in sorted({0,cfg['fresh_repeats']-1}):
                fresh=[{'index':j+1,'choice':'NO_RESPONSE' if a<0 else model.ARMS[int(a)],'timed_out':bool(a<0),'choice_eligible':bool(a>=0),'model_eligible':bool(a>=0),'outcome':float(arrays['outcomes'][i,j]),'response_ms':float(arrays['response_ms'][i,j]) if arrays['rt_available'][i,j] else None} for j,a in enumerate(arrays['choices'][i])]
                theta=[] if variant=='H' else old['models']['duration_member']['fits']['200']['coefficients'];data,states=data_for(model,fresh,r['parameters']['200'],theta,r['heads']['200']);fit=record['fits']['200'];g=fit['global'];eta=fit['individual'][0];out=reference.trace(data,g,eta,kind(variant))
                for field,key in (('masks','set_masks'),('runs','streaks'),('ages','episode_age'),('member_runs','member_runs')):assert np.array_equal([st[field] for st in states],arrays[key][i])
                for col,key in ((0,'attention_prior'),(1,'attention_posterior'),(2,'omission_probabilities')):assert np.max(np.abs(out[:,col]-arrays[key][i]))<1e-10
                assert np.max(np.abs(out[:,3:9]-arrays['conditional_probabilities'][i]))<1e-10
                latent=0
                for j in range(200):
                    if kind(variant)!=2:latent=int(uniform(random['seeds'][i],'dynamic-attention-initial',1)<out[j,0]) if j==0 else int(uniform(random['seeds'][i],'dynamic-attention-transition',j+1)<(out[j,14] if latent==0 else 1-out[j,15]))
                    assert latent==arrays['attention_state'][i,j]
                counts['independent_fresh_paths']+=1
            counts['array_files']+=1
        print('Audited participant',who,flush=True)
    raw={who:job(root/'jobs'/f'evaluate-{who}.json.gz') for who in cfg['ids']}
    def scoped(row,variant,scope,metric):
        value=row['models'][variant]
        if scope=='primary':return value['primary'][metric]
        selected=[r[metric] for r in value['forecasts'] if r[metric] is not None];return mean(selected) if selected else None
    for profile,group in s['groups'].items():
        selected=[row for row in raw.values() if profile=='all' or row['profile']==profile]
        for scope,g in group.items():
            for variant,metrics in g['models'].items():
                for metric,d in metrics.items():
                    vals=[scoped(r,variant,scope,metric) for r in selected];vals=[v for v in vals if v is not None];assert d['n']==len(vals)
                    if vals:near(mean(vals),d['mean']);counts['aggregate_means']+=1
            for pair,metrics in g['paired'].items():
                a,b=pair.split(' minus ')
                for metric,d in metrics.items():
                    vals=[(scoped(r,a,scope,metric),scoped(r,b,scope,metric)) for r in selected];vals=[a-b for a,b in vals if a is not None and b is not None];assert d['n']==len(vals)
                    if vals:near(mean(vals),d['mean']);counts['aggregate_means']+=1
    for variant,metrics in s['reconstruction'].items():
        for key,d in metrics.items():
            errors=[abs(p['fresh'][variant][key]['mean']-p['observed'][key]) for p in s['individual'] if p['fresh'][variant][key]['mean'] is not None and p['observed'].get(key) is not None]
            if errors:near(mean(errors),d['MAE']['mean'])
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,
        'scope':'Source-bound whole-fold exclusion, independently backward-built member/learning features, all new MAP objectives and KKT plus off-optimum directional derivatives, independent two-state probability filters and future decomposed losses/value calibration, all saved hashes/scores/source controls and sampled complete fresh filters/true transitions, aggregate means. No new fits or simulations.'}));print('Independent engagement audit passed:',counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-engagement-20261202');audit(p.parse_args().output_dir.resolve())
