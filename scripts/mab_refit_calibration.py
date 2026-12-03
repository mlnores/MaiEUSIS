#!/usr/bin/env python3
"""Whole-cohort parametric refit calibration for stationary H actors.

Original volatile task, fixed individual generating parameters, all-ten-parameter
prefix refits and re-estimated shared priors. No actor promotion or assistance.
"""
import argparse
import concurrent.futures
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.stats import beta
import mab_joint_refit as fitting
import mab_refit_metrics as metrics
import mab_objective_fit as policy
import mab_discrepancy_study as old
import mab_discrepancy_diagnostics as environment
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'profile-fidelity-v2-received/fidelity-v2-mab-results'
PREVIOUS=ROOT/'reports/profile-fidelity-v2/mab-objective-comparison'
OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-refit-calibration'
VERSION='mab-whole-cohort-refit-calibration-1.0'
MODES=('pooled','fixed_base')
PROFILES=helper.PROFILES
read,write,seal,checked,sha,digest,require,lease=(getattr(helper,k) for k in ('read','write','seal','checked','sha','digest','require','lease'))


def implementation():
    files=(__file__,fitting.__file__,metrics.__file__,policy.__file__,old.__file__,environment.__file__,helper.__file__)
    return {'scripts':{Path(p).name:sha(p) for p in files},
        'packages':{k:importlib.metadata.version(k) for k in ('numpy','scipy')}}


def validate_source(root):
    m,v=checked(read(root/'manifest.json')),checked(read(root/'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256']==m['sha256'] and not m['engineering'],'Use verified scientific source')
    for name,expected in v['files_sha256'].items():require(sha(root/name)==expected,'Changed source artifact: '+name)
    return m,v


def prepare(root,source,previous,engineering):
    sm,sv=validate_source(source);pm,pv=validate_source(previous)
    require(pm['source_manifest_sha256']==sm['sha256'],'Source cohort mismatch')
    require(implementation()['packages']==sm['implementation']['packages'],'Use frozen NumPy/SciPy .venv')
    actors,histories=read(source/'participants.json'),read(source/'histories.json')
    require(len(actors)==60 and digest(actors)==sm['actor_sha256'] and digest(histories)==sm['histories_sha256'],'Changed common-60 inputs')
    require(all(a['provenance']['source_id'] not in ('E002','E003') for a in actors),'Excluded people reappeared')
    require(actors==read(previous/'inputs/participants.json'),'Reference cohort differs')
    require(not root.exists() or not any(root.iterdir()),'Use a new empty calibration directory')
    for path in (source,previous):require(not root.resolve().is_relative_to(path.resolve()) and not path.resolve().is_relative_to(root.resolve()),'Keep study separate')
    fixtures=[next(a['id'] for a in actors if a['original_profile']==p and a['provenance']['split']=='development') for p in PROFILES]
    selected=[a for a in actors if a['id'] in fixtures] if engineering else actors
    root.mkdir(parents=True,exist_ok=True)
    write(root/'inputs/participants.json',selected);write(root/'inputs/histories.json',histories)
    for role in ('train','full'):
        path=source/f'fits/{role}/H/model.json';fit=checked(read(path))
        require(fit['role']==role and fit['variant']=='H' and fit['manifest_sha256']==sm['sha256'],'Wrong H source fit')
        shutil.copyfile(path,root/f'inputs/H-{role}.json')
    for name,expected in sm['implementation']['runtime_files'].items():
        path=source/'provenance/runtime/socratic_prototype'/name
        require(sha(path)==expected,'Changed archived runtime: '+name)
        destination=root/'provenance/runtime/socratic_prototype'/name
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,destination)
    for name in implementation()['scripts']:
        destination=root/'provenance/scripts'/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(Path(__file__).parent/name,destination)
    for name,value in (('source-manifest.json',sm),('source-verification.json',sv),('previous-manifest.json',pm),('previous-verification.json',pv)):
        write(root/'provenance/evidence'/name,value)
    shutil.copyfile(ROOT/'deployment/mab-refit-calibration/DESIGN.txt',root/'provenance/DESIGN.txt')
    cfg={'cohorts':2 if engineering else 64,'actors':len(selected),'training_cutoff':150,
        'starts':sm['configuration']['starts'],'maxiter':sm['configuration']['maxiter'],'pooling_rounds':sm['configuration']['pooling_rounds'],
        'modes':list(MODES),'generation_seed':'mab-parametric-refit-20261130-v1',
        'optimizer_seed':'Original seed(identity, H, train), fixed across cohorts and procedures.',
        'generating_parameters':'Original full-history joint H point estimates; constant within each task, normal learning and volatile task retained.',
        'fixed_base_definition':'Same prefix-estimated base prior and three fitting rounds, but no iterative shared prior-location updates; still regularized.',
        'numerical_rescue':'Only when no start converges: rerun same starts with 4x maxiter and maxls60; retain and report every use.',
        'reference_fixtures':fixtures,'source_observed_comparison':'Original archived train-through-150 H; accelerated observed refit defines the matched empirical statistic.'}
    require(cfg['starts']==3 and cfg['maxiter']==500 and cfg['pooling_rounds']==2,'Unexpected original fitting budget')
    files={str(p.relative_to(root)):sha(p) for folder in ('inputs','provenance') for p in sorted((root/folder).rglob('*')) if p.is_file()}
    m=seal({'version':VERSION,'engineering':engineering,'source_manifest_sha256':sm['sha256'],'previous_manifest_sha256':pm['sha256'],
        'implementation':implementation(),'configuration':cfg,'files_sha256':files,
        'limits':['Conditional parametric refit calibration under fixed full-history generating point estimates, not posterior integration over true parameters or external human validation.',
            'Stationary refers to constant actor parameters, not constant choice probabilities or a stationary reward task. Learning and the original volatile environment remain active.',
            'Shared priors and all ten individual H parameters, including omission and RT nuisance parameters, are re-estimated using trials 1-150 only.',
            'Fixed-base sensitivity is regularized and still uses the training-prefix base initializer; it is not an unpooled maximum-likelihood fit.',
            'Known-generating-parameter forecasts are an oracle only for synthetic cohorts. No oracle is available for the observed human cohort.',
            'The value statistic uses the same past-only task-law environment filter for observed and synthetic data, not actual simulator probabilities or future reversals.',
            'Historical RT availability masks are conditioned on and reused; RT generation assumes the original lognormal recording model, not a physical deadline model.',
            'Null reference intervals and Monte Carlo tail fractions are model checks, not p-values establishing human stationarity or a cognitive mechanism.',
            '64 whole-cohort repetitions, not independent participant resampling. Monte Carlo uncertainty is reported; no cohort/participant is removed for an unfavourable statistic.',
            'The accelerated likelihood matches frozen probabilities/components/gradients. Matching optimizer rules need not produce bit-identical solutions at nonsmooth learning-rate boundaries; observed data are refitted with the same accelerated procedure.',
            'Numerical convergence flags do not establish a global optimum. Failures trigger only the declared numerical rescue; every use is retained.',
            'A discrepancy beyond this conditional reference can reflect policy, observation, prior or task-version misspecification; it does not uniquely identify time-varying behaviour.']})
    write(root/'manifest.json',m)
    write(root/'status.json',{'status':'prepared','verified':False,'completed_jobs':0,'total_jobs':cfg['cohorts']+1,'engineering':engineering})
    return m


def load(root):
    m=checked(read(root/'manifest.json'))
    require(m['version']==VERSION and m['implementation']==implementation(),'Frozen code/dependencies changed')
    for name,expected in m['files_sha256'].items():require(sha(root/name)==expected,'Frozen input/provenance changed: '+name)
    return m,read(root/'inputs/participants.json')


def optimizer_seed(who):return int(digest([who,'H','train'])[:16],16)%(2**32)


def reference_solver_checks(model,histories,identities,pooled,cfg):
    rows=[]
    for iteration in (0,cfg['pooling_rounds']):
        round_data=pooled['trace'][iteration]
        for who in cfg['reference_fixtures']:
            if who not in identities:continue
            initial=pooled['trace'][iteration-1]['fits'][who]['parameters'] if iteration else None
            reference=model.fit(histories[who][:150],'H',round_data['prior'],model.GLOBAL_DEFAULT,
                starts=cfg['starts'],maxiter=cfg['maxiter'],seed=optimizer_seed(who),initial=initial)
            require(reference['converged'],'Frozen reference solver failed: '+who)
            accelerated=round_data['fits'][who]
            a=model.likelihood(histories[who][:150],'H',accelerated['parameters'],trace=True)['predictions']
            b=model.likelihood(histories[who][:150],'H',reference['parameters'],trace=True)['predictions']
            rows.append({'participant':who,'round':iteration,'objective_difference':accelerated['objective']-reference['objective'],
                'maximum_probability_difference':max(abs(x['choices'][arm]-y['choices'][arm]) for x,y in zip(a,b) for arm in model.ARMS)})
    return rows


def run_case(root,m,key):
    started=time.monotonic();model=old.frozen_model(root)
    actors=read(root/'inputs/participants.json');identities=[a['id'] for a in actors];cfg=m['configuration']
    original=read(root/'inputs/histories.json');truth=checked(read(root/'inputs/H-full.json'))
    observed=key=='observed'
    if observed:
        histories={who:original[who] for who in identities}
    else:
        cohort=int(key.split('-')[1]);histories={}
        for who in identities:
            stream=f'{cfg["generation_seed"]}:{cohort}:{who}'
            generated,_=model.simulate('H',truth['actors'][who]['parameters'],truth['population'],stream,
                [r['response_ms'] is not None for r in original[who]])
            histories[who]=generated
    fits={}
    for mode in MODES:
        fits[mode]=fitting.cohort_fit(model,histories,identities,mode,optimizer_seed,rounds=cfg['pooling_rounds'],
            starts=cfg['starts'],maxiter=cfg['maxiter'],cutoff=150,
            first_round=fits['pooled']['trace'][0]['fits'] if mode=='fixed_base' else None)
    people=[]
    source_train=checked(read(root/'inputs/H-train.json')) if observed else None
    for actor in actors:
        who=actor['id'];history=histories[who]
        values=metrics.task_values(model,history)
        stats={mode:metrics.evaluate(model,history,fits[mode]['actors'][who]['parameters'],fits[mode]['population'],values) for mode in MODES}
        if not observed:
            stats['known_parameters']=metrics.evaluate(model,history,truth['actors'][who]['parameters'],truth['population'],values)
        else:
            stats['archived_joint']=metrics.evaluate(model,history,source_train['actors'][who]['parameters'],source_train['population'],values)
        people.append({'participant':who,'profile':actor['original_profile'],'metrics':stats,
            'full_score':float(sum(r['outcome'] for r in history)),'history_sha256':digest(history)})
    modes=(*MODES,'archived_joint') if observed else (*MODES,'known_parameters')
    groups=[r for mode in modes for r in metrics.groups(people,mode)]
    unique_rounds=[*fits['pooled']['trace'],*fits['fixed_base']['trace'][1:]]
    diagnostics={'unique_fits':sum(len(r['fits']) for r in unique_rounds),
        'numerical_rescues':sum(f['numerical_rescue'] for r in unique_rounds for f in r['fits'].values()),
        'max_projected_gradient':max(f['projected_gradient_max'] for r in unique_rounds for f in r['fits'].values()),
        'fits_with_boundary_parameters':sum(bool(f['boundary_parameters']) for r in unique_rounds for f in r['fits'].values())}
    return {'key':key,'observed':observed,'histories':histories,'fits':fits,'individual':people,'groups':groups,
        'fit_diagnostics':diagnostics,'reference_solver_checks':reference_solver_checks(model,histories,identities,fits['pooled'],cfg) if observed else [],
        'elapsed_seconds':time.monotonic()-started}


def worker(root,key,replay=False):
    root=Path(root);m,_=load(root);path=root/'jobs'/(key+'.json.gz')
    if path.exists() and not replay:
        saved=old.read_job(path);require(saved['manifest_sha256']==m['sha256'],'Wrong cohort scope')
        return key,sha(path),saved['result']['elapsed_seconds']
    result=run_case(root,m,key)
    if replay:
        saved=old.read_job(path);require(saved['manifest_sha256']==m['sha256'],'Wrong replay scope')
        require({k:v for k,v in saved['result'].items() if k!='elapsed_seconds'}==
                {k:v for k,v in result.items() if k!='elapsed_seconds'},'Full cohort refit replay differs: '+key)
    else:old.save_job(path,{'manifest_sha256':m['sha256'],'result':result})
    return key,sha(path),result['elapsed_seconds']


def run_stage(root,workers,preflight=False,replay=False):
    m,_=load(root);cfg=m['configuration']
    keys=['observed','cohort-0000'] if preflight else ['observed',*[f'cohort-{i:04d}' for i in range(cfg['cohorts'])]]
    if not preflight:write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,'completed_jobs':0,'total_jobs':len(keys),'engineering':m['engineering']})
    hashes={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,str(root),key,replay) for key in keys]
        for count,future in enumerate(concurrent.futures.as_completed(futures),1):
            key,h,elapsed=future.result();hashes[f'jobs/{key}.json.gz']=h
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed',key,f'{count}/{len(keys)}',f'{elapsed:.1f}s',flush=True)
            if not preflight:write(root/'status.json',{'status':'verifying' if replay else 'running','verified':False,'completed_jobs':count,'total_jobs':len(keys),'engineering':m['engineering']})
    if preflight:write(root/'PREFLIGHT.json',seal({'manifest_sha256':m['sha256'],'ready':True,'keys':keys,
        'checks':'Observed and one complete synthetic cohort refitted; all-ten-parameter projection/gradients, training-only hyperinitialization, original-solver spot checks and held-out predictions passed. Jobs reused unchanged.'}))
    return hashes


def calibration(draws,observed):
    values=np.asarray(draws,dtype=float);n=len(values);count=int(np.sum(values>=observed))
    lo=0. if count==0 else float(beta.ppf(.025,count,n-count+1))
    hi=1. if count==n else float(beta.ppf(.975,count+1,n-count))
    return {'observed':float(observed),'null_mean':float(values.mean()),'null_95_interval':np.quantile(values,[.025,.975]).tolist(),
        'observed_minus_null_mean':float(observed-values.mean()),'null_mean_monte_carlo_SE':float(values.std(ddof=1)/math.sqrt(n)),
        'cohorts_at_or_above_observed':count,'cohorts':n,'upper_tail_fraction':count/n,'tail_fraction_monte_carlo_95':[lo,hi],
        'reference_draws':values.tolist()}


def summarize(root,save=True):
    m,_=load(root);observed=old.read_job(root/'jobs/observed.json.gz')['result']
    replicas=[];diagnostics=[]
    for i in range(m['configuration']['cohorts']):
        j=old.read_job(root/'jobs'/f'cohort-{i:04d}.json.gz')
        require(j['manifest_sha256']==m['sha256'],'Wrong null cohort scope')
        result=j['result']
        replicas.append({'key':result['key'],'groups':result['groups'],
            'individual':[{k:v for k,v in p.items() if k not in ('metrics',)}|{'metrics':{mode:{k:v for k,v in row.items()
                if k not in ('heldout_probabilities','heldout_value_residuals')} for mode,row in p['metrics'].items()}} for p in result['individual']]})
        diagnostics.append(result['fit_diagnostics'])
    groups=[];components=[]
    for profile in ('all',*PROFILES):
        for mode in MODES:
            actual=next(r for r in observed['groups'] if r['profile']==profile and r['mode']==mode)
            values=[next(r for r in j['groups'] if r['profile']==profile and r['mode']==mode) for j in replicas]
            groups.append({'profile':profile,'mode':mode,'participants':actual['participants'],
                'metrics':{metric:calibration([r[metric] for r in values],actual[metric]) for metric in ('value_bias','choice_loss','value_abs_error','brier')}})
        for left,right,label in (('pooled','known_parameters','pooled_estimation'),('fixed_base','known_parameters','fixed_estimation'),('pooled','fixed_base','shared_prior_update_effect')):
            values=[]
            for cohort in replicas:
                a=next(r for r in cohort['groups'] if r['profile']==profile and r['mode']==left)
                b=next(r for r in cohort['groups'] if r['profile']==profile and r['mode']==right)
                values.append(a['value_bias']-b['value_bias'])
            components.append({'profile':profile,'component':label,'mean':mean(values),'null_95_interval':np.quantile(values,[.025,.975]).tolist(),'draws':values})
    oracle=[]
    for profile in ('all',*PROFILES):
        values=[next(r for r in j['groups'] if r['profile']==profile and r['mode']=='known_parameters')['value_bias'] for j in replicas]
        oracle.append({'profile':profile,'mean':mean(values),'null_95_interval':np.quantile(values,[.025,.975]).tolist(),'draws':values})
    result={'manifest_sha256':m['sha256'],'observed_groups':observed['groups'],'calibration_groups':groups,'estimation_components':components,
        'known_parameter_checks':oracle,'observed_reference_solver_checks':observed['reference_solver_checks'],
        'fit_diagnostics':{'synthetic_unique_fits':sum(r['unique_fits'] for r in diagnostics),
            'synthetic_numerical_rescues':sum(r['numerical_rescues'] for r in diagnostics),
            'synthetic_boundary_fits':sum(r['fits_with_boundary_parameters'] for r in diagnostics),
            'observed':observed['fit_diagnostics']},'cohorts':replicas,'limits':m['limits'],
        'aggregation':'Each of 64 null draws is an entire independently generated/refitted cohort. People equally within each draw; no trial-level pseudo-replication.'}
    if save:write(root/'summary.json',seal(result));report(root,result,m)
    return result


def report(root,s,m):
    lines=['MAB WHOLE-COHORT PARAMETRIC REFIT CALIBRATION','='*94,'',
        f"People/cohort: {m['configuration']['actors']}; synthetic cohorts: {m['configuration']['cohorts']}; engineering: {m['engineering']}.",
        'Constant generating H parameters, ordinary learning and original volatile task. All ten fitted parameters and shared priors re-estimated.',
        'Pooled is original iterative shared-prior procedure; fixed_base remains regularized but skips iterative location updates.',
        'Observed data refitted with the same accelerated likelihood. Known-parameter oracle exists ONLY for synthetic data.', '',
        'LATE-SESSION VALUE BIAS: OBSERVED VERSUS CONDITIONAL NULL',
        'Profile              Mode          Observed  Null mean     Null 95% reference        Tail count/fraction     Mean MC SE']
    for row in s['calibration_groups']:
        r=row['metrics']['value_bias'];lo,hi=r['null_95_interval']
        lines.append(f"{row['profile']:20s} {row['mode']:12s} {r['observed']:+9.2f} {r['null_mean']:+10.2f} [{lo:+9.2f}, {hi:+9.2f}] {r['cohorts_at_or_above_observed']:3d}/{r['cohorts']:<3d} {r['upper_tail_fraction']:8.4f} {r['null_mean_monte_carlo_SE']:12.3f}")
    lines+=['','KNOWN-PARAMETER SYNTHETIC CHECKS: ACTION-SAMPLING VARIATION WITHOUT REFITTING']
    for r in s['known_parameter_checks']:lines.append(r['profile']+': mean '+str(r['mean'])+'; 95% '+str(r['null_95_interval']))
    lines+=['','ESTIMATION AND SHARED-PRIOR COMPONENTS (POINTS; PAIRED SAME SYNTHETIC HISTORIES)']
    for r in s['estimation_components']:
        if r['profile']=='all':lines.append(r['component']+': mean '+str(r['mean'])+'; 95% '+str(r['null_95_interval']))
    lines+=['','OBSERVED ESTIMATOR VERSUS ARCHIVED REFERENCE']
    for r in s['observed_groups']:
        if r['profile']=='all':lines.append(r['mode']+': bias '+str(r['value_bias'])+'; choice loss '+str(r['choice_loss']))
    checks=s['observed_reference_solver_checks']
    lines+=['','ACCELERATED VERSUS ORIGINAL SOLVER SPOT CHECKS',
        f"Cases: {len(checks)}; max absolute objective difference: {max(abs(r['objective_difference']) for r in checks):.8g}; max probability difference: {max(r['maximum_probability_difference'] for r in checks):.8g}.",
        '', 'FITTING DIAGNOSTICS',str(s['fit_diagnostics']),'',
        'INTERPRETATION','Compare the observed statistic with the FULL refit reference, not oracle noise alone.',
        'Null frequencies are conditional model checks, not formal p-values. A zero exceedance count does not imply probability zero.',
        'summary.json reports Monte Carlo intervals, all profiles, predictive losses and per-person/cohort data.',
        'Any unexplained discrepancy can arise from policy, observation or task-model error; time variation is not uniquely identified.',
        '', 'LIMITS',*('- '+x for x in m['limits'])]
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')


def verify(root,workers):
    m,_=load(root);hashes=run_stage(root,workers,replay=True)
    require(checked(read(root/'summary.json'))==seal(summarize(root,False)),'Calibration aggregation replay differs')
    hashes.update(m['files_sha256'])
    for name in ('summary.json','REPORT.txt','PREFLIGHT.json'):hashes[name]=sha(root/name)
    write(root/'VERIFICATION.json',seal({'manifest_sha256':m['sha256'],'verified':True,'full_jobs_replayed':m['configuration']['cohorts']+1,
        'files_sha256':hashes,'scope':'Observed whole-cohort refit, all synthetic histories, all individual/nuisance/shared-prior fitting rounds, oracle/refit statistics, original-solver checks and aggregate calibration replayed exactly.'}))
    n=m['configuration']['cohorts']+1
    write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':n,'total_jobs':n,'engineering':m['engineering']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT);parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--previous',type=Path,default=PREVIOUS);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--engineering',action='store_true')
    parser.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','all'),default='all')
    args=parser.parse_args();require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count');root=args.output_dir.resolve()
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.source.resolve(),args.previous.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m,_=load(root);require(args.engineering==m['engineering'],'Engineering/scientific mode mismatch')
        status=read(root/'status.json')
        if args.stage=='all' and status['status']=='complete' and status['verified']:
            v=checked(read(root/'VERIFICATION.json'));require(v['verified'] and v['manifest_sha256']==m['sha256'],'Verification scope changed')
            for name,expected in v['files_sha256'].items():require(sha(root/name)==expected,'Verified artifact changed: '+name)
            print('Already complete and verified; matching results reused unchanged.',flush=True);return
        try:
            if args.stage in ('preflight','all'):run_stage(root,args.workers,preflight=True)
            if args.stage in ('run','all'):
                p=checked(read(root/'PREFLIGHT.json'));require(p['ready'] and p['manifest_sha256']==m['sha256'],'Complete preflight first')
                run_stage(root,args.workers)
            if args.stage in ('summarize','all'):summarize(root)
            if args.stage in ('verify','all'):verify(root,args.workers)
        except BaseException as error:
            status=read(root/'status.json');write(root/'status.json',{**status,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','verified':False,'error':str(error)})
            raise


if __name__=='__main__':main()
