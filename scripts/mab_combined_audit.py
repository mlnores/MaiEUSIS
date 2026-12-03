#!/usr/bin/env python3
"""Independent backward episodes, log-odds beliefs and observer-buffer audit."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean
import numpy as np
import mab_duration_audit as episodes
import mab_belief_audit as beliefs
import mab_set_audit as residual
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

# Explicit condition definitions, separate from the actor implementation.
CONFIG={'H':(0,0,0),'member':(0,0,0),'demo':(1,0,0),'belief':(0,1,0),'window':(0,0,1),'demo_belief':(1,1,0),'demo_window':(1,0,1),'belief_window':(0,1,1),'combined':(1,1,1),'combined_always':(1,1,2),'combined_demo_head':(1,1,1)}
FAMILIES=('member','demo','belief','demo_belief')
near=residual.near;job=residual.job


def family(v):
    d,b,_=CONFIG[v];return 'demo_belief' if d and b else 'demo' if d else 'belief' if b else 'member'


def tensor(states,values,v):
    if v=='H':return np.zeros((len(states),6,0))
    x=episodes.tensor(states,'duration_member')
    return np.concatenate([x,values[:,:,None]*4/3],axis=2) if CONFIG[v][1] else x


def independent(model,history,p,states,values,v,theta,gains,base=None):
    base=residual.base_trace(model,history,p) if base is None else base;unc=residual.adjusted(base,tensor(states,values,v),theta);q=np.zeros(6);past=[];records=[]
    alpha=[1/(1+math.exp(-p[k])) for k in ('alpha_plus_logit','alpha_minus_logit')]
    for i,row in enumerate(history):
        recent=past[-20:];valid=[r for r in recent if r['eligible']];den=math.sqrt(max(1,len(valid)))
        choice=(np.bincount([r['action'] for r in valid],minlength=6)-sum((r['base'] for r in valid),np.zeros(6)))/den
        reward=sum((r['reward'] for r in recent),np.zeros(6))/den;reward-=reward.mean();x=np.stack([choice,reward],axis=1);strength=float(np.linalg.norm(choice));flag=len(valid)>=8 and strength>=1.
        inside=26<=row['index']<=100 or 151<=row['index']<=175;allowed=flag and (CONFIG[v][2]==2 or CONFIG[v][2]==1 and inside);shift=np.tanh(x@np.array(gains)) if allowed else np.zeros(6)
        prob=unc[i].copy()
        if np.any(shift):prob*=np.exp(shift);prob/=prob.sum()
        records.append({'features':x,'base':unc[i],'probabilities':prob,'flagged':flag,'strength':strength,'applied':bool(np.any(shift!=0)),'maximum_shift':float(np.max(np.abs(shift)))})
        eligible=not row['timed_out'] and row['choice_eligible'] and row['choice'] in model.ARMS;a=model.ARMS.index(row['choice']) if row['choice'] in model.ARMS else -1;delta=np.zeros(6)
        if not row['timed_out'] and row['model_eligible'] and a>=0:
            delta[a]=row['outcome']/100-q[a];q[a]+=alpha[0 if delta[a]>=0 else 1]*delta[a]
        past.append({'eligible':eligible,'action':a,'base':unc[i].copy(),'reward':delta})
    return records,base


def optimal(fit,x,base,rows,prior,sd):
    theta=fit['coefficients'];sd=np.array(sd);assert np.max(np.abs(np.array(fit['prior'])-prior))<1e-12 and np.array_equal(fit['prior_SD'],sd)
    near(residual.objective(theta,x,base,rows,prior,sd),fit['objective'],1e-7);g=residual.gradient(theta,x,base,rows,prior,sd);residual.kkt(theta,g);assert fit['projected_gradient_max']<=1e-5


def audit(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));cfg=m['configuration'];assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']==m['sha256']
    for name,value in v['files_sha256'].items():assert helper.sha(root/name)==value,name
    base=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2';sources={'duration':base/'mab-set-duration-20261202','demographic':base/'demographic-profiles-20261202'}
    sv={k:helper.checked(helper.read(root/'provenance'/f'{k}-verification.json')) for k in sources}
    def bindings(receipt):
        for b in receipt['bindings']:assert helper.sha(sources[b['source']]/b['path'])==b['sha256']==sv[b['source']]['files_sha256'][b['path']]
    model=source_helpers.frozen_model(root);histories=helper.read(root/'inputs/histories.json');metadata={p['participant_id']:p for p in helper.checked(helper.read(root/'inputs/demographics.json'))['participants']};trains={}
    counts={k:0 for k in ('demographic_H_objectives','new_pooled_objectives','training_residual_objectives','gain_objectives','target_residual_objectives','forecast_records','cell_records','fresh_tasks','array_files','independent_fresh_paths')}
    for fold in cfg['folds_to_run']:
        expected=[i for i in cfg['population_ids'] if cfg['fold_assignment'][i]!=fold]
        for c in cfg['cutoffs']:
            r=helper.checked(helper.read(root/'inputs'/f'training-{fold}-{c}.json'));bindings(r);t=job(root/'jobs'/f'train-{fold}-{c}.json.gz');trains[fold,c]=t;assert r['training_ids']==t['training_ids']==expected
            original=job(sources['demographic']/r['bindings'][0]['path']);assert r['parameters']=={i:f['parameters'] for i,f in original['cohort_fit']['actors'].items()};assert r['prior']==original['cohort_fit']['final_prior'] and r['regression']==original['models']['both']['prior_regression']
            old_member=job(sources['duration']/r['bindings'][1]['path'])['models']['duration_member'];assert r['member_pooled']==t['models']['member']['pooled']==old_member
            reg=r['regression'];age=mean(metadata[i]['age_years'] for i in expected);female=mean(metadata[i]['recorded_sex']=='f' for i in expected);near(reg['encoding']['age_mean'],age);near(reg['encoding']['female_mean'],female)
            x=np.array([[(metadata[i]['age_years']-age)/10,float(metadata[i]['recorded_sex']=='f')-female] for i in expected]);center=np.array([r['prior'][k] for k in r['parameter_names']]);widths=np.array([model.PRIOR_SCALES[k] for k in r['parameter_names']]);y=np.array([[r['parameters'][i][k] for k in r['parameter_names']] for i in expected]);weights=np.linalg.solve(x.T@x+10*np.eye(2),x.T@((y-center)/widths));assert np.max(np.abs(weights-reg['weights']))<1e-12
            prepared={};base_cache={}
            for i,who in enumerate(expected):
                rows=model.canonical(histories[who][:c]);states=episodes.independent_states(model,rows);values,_=beliefs.evidence(rows,'colour_belief',model.ARMS);prepared[who]=(rows,states,values)
                prior=dict(r['prior']);pred=center+widths*(x[i]@weights)
                for key,value in zip(r['parameter_names'],pred):prior[key]=float(np.clip(value,*model.BOUNDS[key]))
                fit=t['demographic_H'][who];assert max(abs(prior[k]-fit['prior'][k]) for k in prior)<1e-12 and fit['converged'];p=fit['parameters'];likelihood=model.likelihood(rows,'H',p,model.GLOBAL_DEFAULT)
                near(likelihood['joint_nll']+.5*sum(((p[k]-prior[k])/model.PRIOR_SCALES[k])**2 for k in model.names('H')),fit['objective'],1e-7);counts['demographic_H_objectives']+=1
                base_cache[who,False]=residual.base_trace(model,rows,r['parameters'][who]);base_cache[who,True]=residual.base_trace(model,rows,p)
            for f in FAMILIES:
                pooled=t['models'][f]['pooled'];theta=np.array(pooled['coefficients']);sd=np.array([.5]*36+([.75] if CONFIG[f][1] else []));total=.5*float(np.sum((theta/sd)**2));gradient=theta/sd**2;gain=t['models'][f]['observer'];g=np.array(gain['gains']);gain_value=2*float(g@g);gain_gradient=4*g;num=flagged=0
                for who in expected:
                    rows,states,values=prepared[who];p=t['demographic_H'][who]['parameters'] if CONFIG[f][0] else r['parameters'][who];features=tensor(states,values,f);basep=base_cache[who,bool(CONFIG[f][0])]
                    if f!='member':
                        total+=residual.objective(theta,features,basep,rows,np.zeros(len(theta)),np.full(len(theta),1e100));gradient+=residual.gradient(theta,features,basep,rows,np.zeros(len(theta)),np.full(len(theta),1e100))
                    fit=t['models'][f]['adapted'][who];prior=np.r_[theta[:36],*([0.] if CONFIG[f][1] else [])];sd_ind=np.array([.25]*36+([.75] if CONFIG[f][1] else []));optimal(fit,features,basep,rows,prior,sd_ind);counts['training_residual_objectives']+=1
                    records,_=independent(model,rows,p,states,values,f,fit['coefficients'],g,basep)
                    for row,record in zip(rows,records):
                        if row['timed_out'] or not row['choice_eligible']:continue
                        xx=record['features']*record['flagged'];shift=np.tanh(xx@g);prob=record['base']*np.exp(shift);prob/=prob.sum();action=model.ARMS.index(row['choice']);gain_value-=math.log(prob[action]);error=prob.copy();error[action]-=1;gain_gradient+=np.sum(error[:,None]*(1-shift**2)[:,None]*xx,axis=0);num+=1;flagged+=record['flagged']
                if f!='member':
                    near(total,pooled['objective'],1e-7);assert pooled['prior']==[0.]*len(theta) and np.array_equal(pooled['prior_SD'],sd);residual.kkt(theta,gradient);counts['new_pooled_objectives']+=1
                near(gain_value,gain['objective'],1e-7);near(float(np.max(np.abs(gain_gradient))),gain['gradient_max'],1e-7);assert np.max(np.abs(g))<=2 and num==gain['choices'] and flagged==gain['flagged_choices'];counts['gain_objectives']+=1
            print('Audited training',fold,c,flush=True)
    for who in cfg['ids']:
        t=job(root/'jobs'/f'evaluate-{who}.json.gz');r=helper.checked(helper.read(root/'inputs'/f'reference-{who}.json'));bindings(r);fold=r['fold'];assert fold==t['fold']==cfg['fold_assignment'][who]
        original=job(sources['duration']/r['bindings'][0]['path']);old_H=helper.checked(helper.read(sources['duration']/r['bindings'][1]['path']));old_D=job(sources['demographic']/r['bindings'][2]['path'])
        assert old_D['fold']==fold
        assert r['parameters']=={'pooled':old_H['parameters'],'demo':old_D['models']['both']['parameters']};assert r['heads']=={'common':old_H['heads'],'demo':old_D['models']['both']['omission_heads']}
        history=model.canonical(histories[who]);states=episodes.independent_states(model,history);values,_=beliefs.evidence(history,'colour_belief',model.ARMS);common=None
        base_cache={(c,mode):residual.base_trace(model,history,r['parameters'][mode][str(c)]) for c in cfg['cutoffs'] for mode in ('pooled','demo')}
        for variant,result in t['models'].items():
            f=family(variant);cache={};mode='demo' if CONFIG[variant][0] else 'pooled'
            if variant!='H':assert result['fits']==t['models'][f]['fits']
            if variant in ('H','member'):
                archived=original['models']['H' if variant=='H' else 'duration_member'];assert result['fits']=={str(c):archived['fits'][str(c)] for c in cfg['cutoffs']};assert result['primary']==archived['primary']
            for c in cfg['cutoffs']:
                training=trains[fold,c];assert who not in training['training_ids'];p=r['parameters'][mode][str(c)];fit=result['fits'][str(c)];theta=fit['coefficients'];records,basep=independent(model,history,p,states,values,variant,theta,training['models'][f]['observer']['gains'],base_cache[c,mode]);cache[c]=records
                if variant==f and variant not in ('H','member'):
                    pop=training['models'][f]['pooled']['coefficients'];prior=np.r_[pop[:36],*([0.] if CONFIG[f][1] else [])];sd=np.array([.25]*36+([.75] if CONFIG[f][1] else []));optimal(fit,tensor(states[:c],values[:c],variant),basep[:c],history[:c],prior,sd);counts['target_residual_objectives']+=1
            scores=[(score,score['cutoff']) for score in [result['primary'],*result['forecasts']]]+[(score,150) for score in result['periods'].values()]
            for score,c in scores:
                start,end=score['cutoff'],score['end'];records=cache[c];prob=np.array([x['probabilities'] for x in records]);chosen=[j for j in range(start,end) if not history[j]['timed_out'] and history[j]['choice_eligible']]
                near(mean(-math.log(prob[j,model.ARMS.index(history[j]['choice'])]) for j in chosen),score['choice_loss']);assert np.max(np.abs(prob[start:end]-score['probabilities']))<1e-12;near(mean(float(np.sum((prob[j]-np.eye(6)[model.ARMS.index(history[j]['choice'])])**2)) for j in chosen),score['brier'])
                p=r['parameters'][mode][str(c)];mu=p['rt_location']+p['rt_conflict']*(-np.sum(prob*np.log(prob),axis=1)/math.log(6)-.5);assert np.max(np.abs(mu[start:end]-score['rt_locations']))<1e-12
                timing=[j for j in range(start,end) if not history[j]['timed_out'] and history[j]['response_ms'] is not None];sigma=math.exp(p['log_rt_scale'])
                if timing:near(mean(math.log(history[j]['response_ms']/1000)+math.log(sigma)+.5*math.log(2*math.pi)+.5*((math.log(history[j]['response_ms']/1000)-mu[j])/sigma)**2 for j in timing),score['rt_loss'])
                a,b=r['heads']['demo' if variant=='combined_demo_head' else 'common'][str(c)];z=a+b*(np.arange(start,end)/199-.5);near(float(np.mean(np.logaddexp(0,z)-np.array([x['timed_out'] for x in history[start:end]])*z)),score['omission_loss']);counts['forecast_records']+=1
            for field in ('cells','age_cells'):
                for role,c,first in (('full',200,1),('primary',150,151)):
                    op=np.zeros(18,dtype=int);stay=np.zeros(18,dtype=int);mass=np.zeros(18)
                    for j,(row,state) in enumerate(zip(history,states)):
                        if row['index']<first or row['timed_out'] or not row['choice_eligible']:continue
                        action=model.ARMS.index(row['choice'])
                        for k,(bits,run) in enumerate(zip(state['masks'],state['runs'])):
                            if not bits or field=='cells' and not run:continue
                            event=abs(run)-1+(3 if run<0 else 0) if field=='cells' else sum(state['ages'][k]>=v for v in (2,3,4,8,16));cell=k*6+event;op[cell]+=1;stay[cell]+=bool(bits&(1<<action));mass[cell]+=sum(cache[c][j]['probabilities'][a] for a in range(6) if bits&(1<<a))
                    actual=t[field][role][variant];assert actual['opportunities']==op.tolist() and actual['stays']==stay.tolist();assert np.max(np.abs(mass-actual['predicted_mass_sum']))<1e-8;counts['cell_records']+=1
            with np.load(root/result['array_file'],allow_pickle=False) as compressed:arrays={k:compressed[k] for k in compressed.files}
            if variant=='H':common=arrays['choices']<0
            elif variant!='combined_demo_head':assert np.array_equal(common,arrays['choices']<0)
            if variant in ('H','member'):
                oldfile=original['models']['H' if variant=='H' else 'duration_member']['array_file'];assert helper.sha(sources['duration']/oldfile)==sv['duration']['files_sha256'][oldfile]
                with np.load(sources['duration']/oldfile,allow_pickle=False) as old:
                    for key in old.files:assert np.array_equal(old[key][:cfg['fresh_repeats']],arrays[key])
            for i,draw in enumerate(result['fresh']):
                h=hashlib.sha256(b''.join(np.ascontiguousarray(arrays[k][i]).tobytes() for k in sorted(arrays))).hexdigest();assert h==result['trajectory_hashes'][i];near(float(arrays['outcomes'][i].sum()),draw['score']);counts['fresh_tasks']+=1
            for i in sorted({0,cfg['fresh_repeats']-1}):
                fresh=[{'index':j+1,'choice':'NO_RESPONSE' if a<0 else model.ARMS[int(a)],'timed_out':bool(a<0),'choice_eligible':bool(a>=0),'model_eligible':bool(a>=0),'outcome':float(arrays['outcomes'][i,j]),'response_ms':None} for j,a in enumerate(arrays['choices'][i])]
                st=episodes.independent_states(model,fresh);vv,_=beliefs.evidence(fresh,'colour_belief',model.ARMS);records,_=independent(model,fresh,r['parameters'][mode]['200'],st,vv,variant,result['fits']['200']['coefficients'],trains[fold,200]['models'][f]['observer']['gains'])
                for field,key in (('masks','set_masks'),('runs','streaks'),('ages','episode_age'),('member_runs','member_runs')):assert np.array_equal([x[field] for x in st],arrays[key][i])
                assert np.max(np.abs(vv-arrays['belief_values'][i]))<1e-12
                for key in ('flagged','applied'):assert np.array_equal([x[key] for x in records],arrays[key][i])
                for key in ('strength','maximum_shift'):assert np.max(np.abs(np.array([x[key] for x in records])-arrays[key][i]))<1e-11
                counts['independent_fresh_paths']+=1
            counts['array_files']+=1
        print('Audited participant',who,flush=True)
    raw={who:job(root/'jobs'/f'evaluate-{who}.json.gz') for who in cfg['ids']}
    def scoped(row,variant,scope,metric):
        value=row['models'][variant]
        if scope=='primary':return value['primary'][metric]
        records=value['forecasts']
        if scope in ('late','outside'):records=[r for r in records if (r['cutoff']==150)==(scope=='late')]
        values=[r[metric] for r in records if r[metric] is not None]
        return mean(values) if values else None
    counts['aggregate_means']=0
    for profile,group in s['groups'].items():
        selected=[row for row in raw.values() if profile=='all' or row['profile']==profile]
        for scope,g in group.items():
            for variant,metrics in g['models'].items():
                for metric,d in metrics.items():
                    values=[scoped(r,variant,scope,metric) for r in selected];values=[v for v in values if v is not None];assert d['n']==len(values)
                    if values:near(mean(values),d['mean']);counts['aggregate_means']+=1
            for pair,metrics in g['paired'].items():
                a,b=pair.split(' minus ')
                for metric,d in metrics.items():
                    paired=[(scoped(r,a,scope,metric),scoped(r,b,scope,metric)) for r in selected];values=[x-y for x,y in paired if x is not None and y is not None];assert d['n']==len(values)
                    if values:near(mean(values),d['mean']);counts['aggregate_means']+=1
    for variant,metrics in s['reconstruction'].items():
        for key,d in metrics.items():
            errors=[abs(p['fresh'][variant][key]['mean']-p['observed'][key]) for p in s['individual'] if p['fresh'][variant][key]['mean'] is not None and p['observed'].get(key) is not None]
            if errors:near(mean(errors),d['MAE']['mean'])
    helper.write(root/'AUDIT.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'counts':counts,'scope':'Independent source bindings/whole-fold exclusion, demographic ridge priors/H objectives, all new residual objectives/KKT and observer gain objectives, backward episodes/log-odds beliefs/direct buffer residuals, future choice/Brier/RT/omission and cells, all hashes/scores/source controls and sampled complete fresh state paths. No new fits or simulations.'}));print('Independent combined audit passed:',counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-combined-20261202');audit(p.parse_args().output_dir.resolve())
