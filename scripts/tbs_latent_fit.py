#!/usr/bin/env python3
"""Separate latent-offer reconstruction candidate; never overwrite original actors."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse
import copy
import hashlib
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype import pilot
from socratic_prototype.records import require
from socratic_prototype.tasks import tbs_latent as latent
from socratic_prototype.empirical.evaluation import predict
VERSION='latent-tbs-fit-0.1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def job(payload):
    actor,history,old_training=payload
    full,fd=latent.fit(history)
    train=[r for r in history if r['block']<=16]
    training,td=latent.fit(train)
    sensitivity,sd=latent.fit(history,'marginalize')
    sensitivity_training,std=latent.fit(train,'marginalize')
    newprediction,rows=latent.predictive(history,training)
    sensitivity_prediction,_=latent.predictive(history,sensitivity_training)
    oldprediction,_=predict('TBS',history,old_training['task_models']['TBS'],128)
    revised=copy.deepcopy(actor);revised['task_models']['TBS']=full
    revised['source']+='; candidate latent-pair TBS joint choice/gain reconstruction, primary unknown-choice exclusion'
    revised['provenance']['tbs_reconstruction']=latent.VERSION
    return {'participant':actor['id'],'profile':actor['original_profile'],'split':actor['provenance']['split'],'actor':revised,
        'full_fit':fd,'training_fit':td,'training_parameters':training,'missing_choice_sensitivity_fit':sd,
        'missing_choice_sensitivity_parameters':sensitivity,'missing_choice_training_sensitivity_fit':std,
        'prediction':newprediction,'missing_choice_sensitivity_prediction':sensitivity_prediction,'legacy_prediction':oldprediction,
        'mean_choice_log_loss_change':newprediction['mean_choice_log_loss']-oldprediction['mean_log_loss'],'test_predictions':rows}


def run(inputs,output,workers,max_jobs=None,cohort_selection="all"):
    from pilot_parallel import lease
    root=Path(output);root.mkdir(parents=True,exist_ok=True);inputs=Path(inputs)
    require(1<=workers<=min(64,os.cpu_count() or 1),'Invalid worker count')
    with lease(root/'.runner.lock'):
        files={name:sha(inputs/name) for name in ('participants.all.json','participants.all.training.json','observations.json','bundle_manifest.json')}
        m={'cohort_selection':cohort_selection,'version':VERSION,'inputs':files,'implementation':pilot.implementation(),'coordinator_sha256':sha(__file__),
           'primary_unknown_choice':'exclude likelihood, retain recorded history','sensitivity_unknown_choice':'sum both actions, missing-at-random assumption',
           'train_last_block':16,'ridge_slopes':1.,'ridge_intercept':.001,'fixed_starts':[0.,-1.,1.]}
        if (root/'manifest.json').exists():require(pilot.read(root/'manifest.json')==m,'Latent-fit inputs/runtime changed')
        else:
            require(not any(p.name!='.runner.lock' for p in root.iterdir()),'Use an empty fit directory')
            original=pilot.read(inputs/'bundle_manifest.json')
            for n in files:
                if n!='bundle_manifest.json':require(files[n]==original['files'][n],'Original empirical input changed: '+n)
            pilot.write(root/'manifest.json',m)
        actors=pilot.read(inputs/'participants.all.json');training={a['id']:a for a in pilot.read(inputs/'participants.all.training.json')}
        from socratic_prototype.research_cohort import select as select_cohort,evidence as cohort_evidence
        actors=select_cohort(actors,cohort_selection)
        all_observations=pilot.read(inputs/'observations.json')
        exclusion_audit=cohort_evidence(all_observations) if cohort_selection=='common60' else None
        histories=all_observations['TBS'];rows={};pending=[]
        for a in actors:
            path=root/'jobs'/(a['id']+'.json')
            if path.exists():
                saved=pilot.read(path);require(saved['manifest_sha256']==pilot.fingerprint(m) and saved['sha256']==pilot.fingerprint(saved['result']),'Latent checkpoint changed')
                rows[a['id']]=saved['result']
            else:pending.append((a,histories[a['provenance']['source_id']],training[a['id']]))
        if max_jobs:pending=pending[:max_jobs]
        (root/'jobs').mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(job,pending):
                identifier=result['participant'];rows[identifier]=result
                pilot.write(root/'jobs'/(identifier+'.json'),{'manifest_sha256':pilot.fingerprint(m),'sha256':pilot.fingerprint(result),'result':result})
                pilot.write(root/'status.json',{'status':'running','completed_jobs':len(rows),'total_jobs':len(actors)})
                print('Complete',len(rows),'/',len(actors),identifier,flush=True)
        complete=len(rows)==len(actors)
        report={'cohort_selection':cohort_selection,'exclusion_audit':exclusion_audit,'version':VERSION,'complete':complete,'actors':len(rows),'individual':list(rows.values()),
            'groups':[{'scope':scope,'actors':len(selected),'mean_choice_log_loss_change':mean(r['mean_choice_log_loss_change'] for r in selected),
                'better_prediction':sum(r['mean_choice_log_loss_change']<0 for r in selected)}
                for scope in ('all','development','evaluation') if (selected:=[r for r in rows.values() if scope=='all' or r['split']==scope])],
            'limits':['Candidate actor reconstruction, not automatically selected as a better human model.',
                'Held-out choice likelihood never conditions on the current gain. Joint gain likelihood is reported separately.',
                'All historical cohorts have been examined; temporal holdout is an internal check, not new external validation.',
                'Unknown-choice mechanism remains unresolved; no missing actions or original pairs are declared recovered.',
                'Original actors remain the primary assistance comparison; candidate-actor runs must be separately labelled.']}
        pilot.write(root/'analysis.json',report);pilot.write(root/'status.json',{'status':'complete' if complete else 'incomplete','completed_jobs':len(rows),'total_jobs':len(actors)})
        if complete:pilot.write(root/'participants.latent.json',[rows[a['id']]['actor'] for a in actors])
        return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,default=Path('socratic_prototype/data/empirical_20261105_v2'))
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=min(64,os.cpu_count() or 1));p.add_argument('--max-jobs',type=int)
    p.add_argument('--cohort',choices=('all','common60'),default='all')
    a=p.parse_args();run(a.inputs,a.output_dir,a.workers,a.max_jobs,a.cohort)
