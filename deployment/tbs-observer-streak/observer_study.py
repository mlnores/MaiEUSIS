#!/usr/bin/env python3
"""Frozen empirical assistant-prediction comparison; never simulate/refit actors."""
import argparse
import concurrent.futures
import copy
import importlib
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'deployment/proactive-tbs-style'))
import tbs_style_study as parent
import streak_model as model
import numpy as np
read,write,sha,seal,checked,require,digest,lease=(getattr(parent,k) for k in ('read','write','sha','seal','checked','require','digest','lease'))
VERSION='tbs-assistant-streak-1.0.1'


def implementation():
    return {'parent':parent.implementation(),'study':{p.name:sha(p) for p in sorted(HERE.glob('*.py'))}}


def prepare(root,source):
    require(not root.exists() or not any(root.iterdir()),'Use a fresh output directory')
    sm,people,histories,_=parent.old.helper.validate_source(source)
    receipt=checked(read(source/'VERIFICATION.json'))
    original=read(ROOT/'deployment/proactive-tbs-style/inputs/public.json')
    observers=read(ROOT/'deployment/proactive-tbs-style/inputs/observers.json')
    ids=sorted(histories)
    require(ids==sorted(original)==sorted(observers),'Same common60 cohort required')
    fields=('index','choice','outcome','timed_out','block','remaining','target','multiplier','points_before')
    require(all(all(all(r[k]==original[who]['TBS'][i][k] for k in fields) for i,r in enumerate(histories[who][:128])) for who in ids),'Empirical prefix differs from retained profiles')
    require(all(len(h)==192 and [r['index'] for r in h]==list(range(1,193)) for h in histories.values()),'Full sequential histories required')
    require(all(r['choice'] in ('safe','risky') or r['timed_out'] for h in histories.values() for r in h),'Unresolved choices need a separate missing-data design')
    folds={who:observers[who]['combined_always']['fold'] for who in ids}
    require(set(folds.values())==set(range(5)),'Reuse existing five folds')
    require(all(set(observers[who]['combined_always']['training_ids'])=={p for p in ids if folds[p]!=folds[who]} for who in ids),'Fold leakage in supplied prior membership')
    root.mkdir(parents=True,exist_ok=True)
    compact=[{k:p[k] for k in ('id','original_profile','provenance')} for p in people]
    for name,value in (('histories',histories),('participants',compact),('folds',folds)):
        write(root/'inputs'/f'{name}.json',value)
    actor_path=ROOT/'deployment/proactive-tbs-style/inputs/private.json'
    write(root/'inputs/SOURCE.json',seal({'source_manifest_sha256':sm['sha256'],'source_histories_sha256':sha(source/'histories.json'),
        'verified_source_receipt_sha256':receipt['sha256'],'retained_actor_inputs_sha256':sha(actor_path),
        'retained_actor_path':str(actor_path.resolve()),
        'retained_public_prefixes_sha256':sha(ROOT/'deployment/proactive-tbs-style/inputs/public.json'),
        'source_name':source.name,'participants':60,'empirical_trials':11520,
        'actor_fits_copied_into_model_inputs':False,'known_historical_offers':False}))
    parent.snapshot(root)
    package=root/'provenance/package/deployment/tbs-observer-streak';package.mkdir(parents=True)
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in ('.py','.md','.sh'):
            shutil.copyfile(p,package/p.name)
    shutil.copyfile(HERE/'DESIGN.md',root/'DESIGN.md')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    m=seal({'version':VERSION,'configuration':copy.deepcopy(model.SETTINGS),'variants':list(model.VARIANTS),
            'ids':ids,'implementation':implementation(),'files_sha256':files,'design_sha256':sha(root/'DESIGN.md')})
    write(root/'manifest.json',m);write(root/'status.json',{'status':'prepared','verified':False,'completed_cutoffs':0,'total_cutoffs':3})
    return m


def load(root):
    m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['implementation']==implementation(),'Changed code/platform/packages')
    require(m['configuration']==model.SETTINGS and m['variants']==list(model.VARIANTS),'Changed model design')
    require(m['design_sha256']==sha(root/'DESIGN.md')==sha(HERE/'DESIGN.md'),'Changed protocol')
    for name,value in m['files_sha256'].items():require(sha(root/name)==value,'Changed source/input '+name)
    return m


def score_rows(history,cutoff,variant,coefficients):
    predictor=model.Forecast(history[:cutoff],variant,coefficients,continuation=True)
    result=[]
    for row in history[cutoff:cutoff+model.SETTINGS['horizon']]:
        event=model.public_event(row);state=predictor.state.view(event)
        probabilities=predictor.predict(event);p=probabilities['risky']
        if not row['timed_out'] and row['choice'] in ('safe','risky'):
            y=int(row['choice']=='risky');true_probability=p if y else 1-p
            result.append({'index':row['index'],'block':row['block'],'remaining':row['remaining'],
                           'duration':min(5,state['length']) if state else None,
                           'previous':state['previous'] if state else None,
                           'previous_success':state['success'] if state else None,
                           'outcome_run':min(4,state['outcome_length']) if state else None,
                           'observed_risky':y,'risky_probability':p,
                           'nll':-math.log(max(model.SETTINGS['probability_clip'],true_probability)),
                           'brier':(p-y)**2,'correct':int((p>=.5)==bool(y))})
        predictor.observe(row)
    return result


def run_cutoff(root,cutoff):
    started=time.monotonic();root=Path(root);manifest=load(root)
    histories=read(root/'inputs/histories.json');folds=read(root/'inputs/folds.json')
    designs={who:model.training_design(histories[who],cutoff) for who in manifest['ids']}
    priors={};people={}
    for variant in model.VARIANTS[1:]:
        for fold in sorted(set(folds.values())):
            donors=[who for who in manifest['ids'] if folds[who]!=fold]
            pieces=[model.select(designs[who],variant) for who in donors]
            x,y,offset=(np.concatenate([part[i] for part in pieces]) for i in range(3))
            beta,diagnostics=model.fit(x,y,offset,np.zeros(len(model.names(variant))),model.SETTINGS['population_ridge'])
            priors[variant+'|'+str(fold)]={'coefficients':beta.tolist(),'training_ids':donors,'diagnostics':diagnostics}
    for who in manifest['ids']:
        predictions={};fits={}
        for variant in model.VARIANTS:
            if variant=='contextual':coefficients=[]
            else:
                prior=priors[variant+'|'+str(folds[who])]
                x,y,offset=model.select(designs[who],variant)
                beta,diagnostics=model.fit(x,y,offset,np.array(prior['coefficients']),model.SETTINGS['individual_ridge'])
                coefficients=beta.tolist()
                fits[variant]={'features':list(model.names(variant)),'coefficients':coefficients,
                               'population_prior_key':variant+'|'+str(folds[who]),'diagnostics':diagnostics,
                               'training_transition_indices':designs[who]['indices']}
            predictions[variant]=score_rows(histories[who],cutoff,variant,coefficients)
        indices=[r['index'] for r in predictions['contextual']]
        require(all([r['index'] for r in rows]==indices for rows in predictions.values()),'Unpaired evaluation rows')
        people[who]={'fits':fits,'predictions':predictions}
    return {'cutoff':cutoff,'population_priors':priors,'people':people,'elapsed_seconds':time.monotonic()-started}


def worker(root,cutoff,replay=False):
    root=Path(root);manifest=load(root);path=root/'jobs'/f'cutoff-{cutoff}.json.gz'
    path.parent.mkdir(exist_ok=True)
    with lease(path.with_suffix('.lock')):
        if not path.exists() or replay:
            result=run_cutoff(root,cutoff)
            if replay:
                old=parent.old.read_job(path)
                require(old['manifest_sha256']==manifest['sha256'],'Wrong result scope')
                require({k:v for k,v in old['result'].items() if k!='elapsed_seconds'}=={k:v for k,v in result.items() if k!='elapsed_seconds'},'Numerical replay differs')
            else:parent.old.write_job(path,{'manifest_sha256':manifest['sha256'],'result':result})
        saved=parent.old.read_job(path)
        require(saved['manifest_sha256']==manifest['sha256'],'Wrong saved result scope')
    return {'cutoff':cutoff,'file':str(path.relative_to(root)),'sha256':sha(path),'seconds':saved['result']['elapsed_seconds']}


def effect(values):
    a=np.asarray(values,dtype=float);rng=np.random.default_rng(model.SETTINGS['bootstrap_seed'])
    boot=a[rng.integers(0,len(a),(model.SETTINGS['bootstrap_samples'],len(a)))].mean(axis=1)
    return {'mean':float(a.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'better':int((a<0).sum()),'worse':int((a>0).sum()),'tied':int((a==0).sum()),'participants':len(a)}


def metrics(rows):
    bins=[]
    for i in range(10):
        selected=[r for r in rows if min(9,int(r['risky_probability']*10))==i]
        bins.append({'n':len(selected),'predicted':mean(r['risky_probability'] for r in selected) if selected else None,
                     'observed':mean(r['observed_risky'] for r in selected) if selected else None})
    return {'n':len(rows),'nll':mean(r['nll'] for r in rows),'brier':mean(r['brier'] for r in rows),
            'accuracy':mean(r['correct'] for r in rows),
            'observed_risky':mean(r['observed_risky'] for r in rows),
            'predicted_risky':mean(r['risky_probability'] for r in rows),
            'pooled_ece':sum(b['n']*abs(b['predicted']-b['observed']) for b in bins if b['n'])/len(rows),'calibration_bins':bins}


def summarize(root,save=True):
    manifest=load(root);people_metadata={p['id']:p for p in read(root/'inputs/participants.json')}
    groups=[];individual=[];contrasts=[];strata=[]
    results={cut:parent.old.read_job(root/'jobs'/f'cutoff-{cut}.json.gz')['result'] for cut in model.SETTINGS['cutoffs']}
    for cutoff,result in results.items():
        for variant in model.VARIANTS:
            pooled=[]
            for who,person in result['people'].items():
                rows=person['predictions'][variant];pooled.extend(rows)
                individual.append({'cutoff':cutoff,'variant':variant,'participant':who,'profile':people_metadata[who]['original_profile'],**metrics(rows)})
            for profile in ('all',*parent.old.helper.PROFILES):
                selected=[r for r in individual if r['cutoff']==cutoff and r['variant']==variant and (profile=='all' or r['profile']==profile)]
                groups.append({'cutoff':cutoff,'variant':variant,'profile':profile,'participants':len(selected),
                               **{metric:mean(r[metric] for r in selected) for metric in ('nll','brier','accuracy','predicted_risky','observed_risky')},
                               'pooled_diagnostics':metrics(pooled) if profile=='all' else None})
            by_duration=[('no_previous',None),('1',1),('2',2),('3',3),('4',4),('5+',5)]
            for label,duration in by_duration:
                rows=[r for r in pooled if r['duration']==duration]
                if rows:strata.append({'cutoff':cutoff,'variant':variant,'stratum':'duration_'+label,**metrics(rows)})
        for left,right in [('context_calibrated','contextual'),('duration','contextual'),('last_outcome','contextual'),('outcome_streak','contextual'),
                           ('duration','context_calibrated'),('last_outcome','duration'),('outcome_streak','last_outcome')]:
            for metric in ('nll','brier'):
                for profile in ('all',*parent.old.helper.PROFILES):
                    ids=[who for who in manifest['ids'] if profile=='all' or people_metadata[who]['original_profile']==profile]
                    values=[mean(r[metric] for r in result['people'][who]['predictions'][left])-mean(r[metric] for r in result['people'][who]['predictions'][right]) for who in ids]
                    contrasts.append({'cutoff':cutoff,'left':left,'right':right,'metric':metric,'profile':profile,**effect(values)})
    primary=[r for r in groups if r['cutoff']==128 and r['profile']=='all']
    ranked=sorted(primary,key=lambda r:r['nll'])
    outcome=seal({'manifest_sha256':manifest['sha256'],'groups':groups,'individual':individual,'contrasts':contrasts,
                  'strata':strata,'primary_ranking':[r['variant'] for r in ranked],
                  'scope':'Assistant forecasts of recorded human choices only. No synthetic scores, actors, response parameters or delivery policies changed.',
                  'limits':['Retrospective comparison on a previously examined cohort, not new independent empirical validation.',
                            'Historical displayed offers are missing; no offer is inferred using the current outcome.',
                            'Primary training1-128/test129-192; secondary windows overlap and are not independent replications.',
                            'Intervals resample people, are exploratory/unadjusted and omit model-selection and fitting uncertainty.',
                            'Next-choice prediction improvements do not establish improved target attainment or intervention efficacy.']})
    if save:
        write(root/'summary.json',outcome)
        lines=['TBS ASSISTANT OBSERVER COMPARISON','','Primary: fit through128, forecast129-192 before observing each choice/outcome.',
               'Lower NLL/Brier is better; person means, 60 people. Binary risky-choice Brier. No participant refits.','',
               'MODEL | NLL | BRIER | ACCURACY | POOLED ECE']
        for r in ranked:lines.append(f"{r['variant']} | {r['nll']:.6f} | {r['brier']:.6f} | {r['accuracy']:.4f} | {r['pooled_diagnostics']['pooled_ece']:.4f}")
        lines+=['','PAIRED NLL DIFFERENCES (negative favours left)']
        for c in contrasts:
            if c['cutoff']==128 and c['profile']=='all' and c['metric']=='nll':lines.append(f"{c['left']}-{c['right']}: {c['mean']:+.6f} [{c['ci95'][0]:+.6f}, {c['ci95'][1]:+.6f}]; better/worse/tied {c['better']}/{c['worse']}/{c['tied']}")
        lines+=['','SECONDARY EARLIER WINDOWS (not independent)']
        for cutoff in (64,96):
            rows=sorted((r for r in groups if r['cutoff']==cutoff and r['profile']=='all'),key=lambda r:r['nll'])
            lines.append(str(cutoff)+': '+', '.join(r['variant']+' '+f"{r['nll']:.6f}" for r in rows))
        lines+=['','LIMITS',*outcome['limits']]
        (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
        primary_result=results[128]
        write(root/'assistant-observers.json',seal({'manifest_sha256':manifest['sha256'],'role':'assistant_prediction_only',
            'training_cutoff':128,'variants':list(model.VARIANTS),'primary_ranking':outcome['primary_ranking'],
            'population_priors':primary_result['population_priors'],
            'people':{who:person['fits'] for who,person in primary_result['people'].items()},
            'automatic_promotion':False,'actor_replacement':False}))
    return outcome


def run(root,workers,replay=False):
    manifest=load(root);hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(worker,str(root),cut,replay):cut for cut in model.SETTINGS['cutoffs']}
        for future in concurrent.futures.as_completed(futures):
            item=future.result();hashes[item['file']]=item['sha256']
            print('Replayed' if replay else 'Completed','cutoff',item['cutoff'],f"{item['seconds']:.1f}s",flush=True)
            done=sum((root/'jobs'/f'cutoff-{cut}.json.gz').exists() for cut in model.SETTINGS['cutoffs'])
            write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,'completed_cutoffs':done,'total_cutoffs':3})
    return hashes


def verify(root,workers):
    manifest=load(root);saved=checked(read(root/'summary.json'));hashes=run(root,workers,replay=True)
    require(saved==summarize(root,save=False),'Aggregate replay differs')
    check_actor_source(checked(read(root/'inputs/SOURCE.json')))
    hashes.update(manifest['files_sha256'])
    for name in ('manifest.json','DESIGN.md','summary.json','REPORT.txt','assistant-observers.json'):hashes[name]=sha(root/name)
    write(root/'VERIFICATION.json',seal({'verified':True,'manifest_sha256':manifest['sha256'],'files_sha256':hashes,
        'replayed_cutoffs':3,'participants_per_cutoff':60,'retained_actor_inputs_unchanged':True,
        'scope':'Every population/person fit, before-choice empirical forecast, metric and aggregate numerically replayed.'}))
    write(root/'status.json',{'status':'complete','verified':True,'completed_cutoffs':3,'total_cutoffs':3,'participants':60,'synthetic_profiles_changed':False})


def check_actor_source(receipt):
    # This is an external read-only before/after audit, not a numerical input.
    # ROOT can be an archived package; use the recorded original source path.
    actor=Path(receipt['retained_actor_path'])
    require(actor.is_absolute() and actor.is_file(),'Original retained actor file is required for the unchanged-profile audit')
    require(sha(actor)==receipt['retained_actor_inputs_sha256'],'Retained synthetic participant input changed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--source',type=Path,default=ROOT/'profile-fidelity-v2-received/fidelity-v2-tbs-results')
    p.add_argument('--stage',choices=('prepare','run','summarize','verify','all'),default='all');p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();root=args.output_dir.resolve()
    require(1<=args.workers<=min(3,os.cpu_count() or 1),'Use one to three workers')
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.source.resolve())
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        load(root)
        if args.stage=='all' and read(root/'status.json').get('verified'):
            v=checked(read(root/'VERIFICATION.json'))
            for name,value in v['files_sha256'].items():require(sha(root/name)==value,'Changed verified result '+name)
            print('Already complete and verified.',flush=True);return
        if args.stage in ('run','all'):run(root,args.workers)
        if args.stage in ('summarize','all'):summarize(root)
        if args.stage in ('verify','all'):verify(root,args.workers)


if __name__=='__main__':main()
