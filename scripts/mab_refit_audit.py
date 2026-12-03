#!/usr/bin/env python3
"""Independent prefix/prior/statistic audit of the verified cohort calibration.

No optimizer or simulator calls. Rebuilds four-state task values independently.
"""
import argparse
import gzip
import importlib
import json
import math
from pathlib import Path
from statistics import mean,stdev
import sys

import numpy as np
import tbs_feature_ablation as helper

STATES=((0,0),(0,1),(1,0),(1,1))
MODES=('pooled','fixed_base')


def audit(root):
    manifest=helper.checked(helper.read(root/'manifest.json'))
    summary=helper.checked(helper.read(root/'summary.json'))
    verification=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert verification['verified'] and verification['manifest_sha256']==manifest['sha256']==summary['manifest_sha256']
    assert verification['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    runtime=root/'provenance/runtime';sys.path.insert(0,str(runtime))
    model=importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    task=importlib.import_module('socratic_prototype.tasks.mab_execution')
    assert Path(model.__file__).resolve().is_relative_to(runtime.resolve())
    actors=helper.read(root/'inputs/participants.json');identities=[a['id'] for a in actors]
    profiles={a['id']:a['original_profile'] for a in actors}
    initial=np.array(task.INITIAL)
    emissions=np.array([[row[[1,0,2]] if parity[int(arm>=3)] else row for arm,row in enumerate(initial)] for parity in STATES])
    amounts=np.array([[100,0,-100]]*3+[[200,0,-200]]*3)
    expected=np.sum(emissions*amounts[None,:,:],axis=2)
    transition=np.array([[math.prod(h if a!=b else 1-h for a,b,h in zip(s,t,(1/16,1/4))) for t in STATES] for s in STATES])
    cfg=manifest['configuration'];keys=['observed',*[f'cohort-{i:04d}' for i in range(cfg['cohorts'])]]
    counts={'cohorts':0,'people_histories':0,'unique_fits':0,'ten_parameter_checks':0,'value_residual_checks':0,'numerical_rescues':0}
    cohorts={};observed={}
    for key in keys:
        path=root/'jobs'/(key+'.json.gz')
        assert verification['files_sha256'][str(path.relative_to(root))]==helper.sha(path)
        envelope=helper.checked(json.loads(gzip.decompress(path.read_bytes())))
        assert envelope['manifest_sha256']==manifest['sha256']
        result=envelope['result'];histories=result['histories']
        assert set(histories)==set(identities)
        base=model.default_prior([model.canonical(histories[who][:150]) for who in identities])
        for mode in MODES:
            procedure=result['fits'][mode]
            assert procedure['base_prior']==base and procedure['cutoff']==150
            assert len(procedure['trace'])==3
            for iteration,stage in enumerate(procedure['trace']):
                assert set(stage['fits'])==set(identities)
                if iteration==0 or mode=='fixed_base':assert stage['prior']==base
                else:
                    previous=procedure['trace'][iteration-1]['fits']
                    target={**base,**{name:(sum(previous[who]['parameters'][name] for who in identities)+base[name])/(len(identities)+1)
                        for name in model.names('H')}}
                    assert all(abs(stage['prior'][name]-target[name])<1e-12 for name in target)
                for who,fitted in stage['fits'].items():
                    assert fitted['converged'] and set(fitted['parameters'])==set(model.names('H'))
                    assert fitted['reference_check']['maximum_probability_error']<1e-12
                    assert fitted['reference_check']['maximum_gradient_error']<1e-7
                    counts['ten_parameter_checks']+=1
                    if mode=='pooled' or iteration>0:
                        counts['unique_fits']+=1;counts['numerical_rescues']+=fitted['numerical_rescue']
            assert procedure['actors']==procedure['trace'][-1]['fits']
        assert result['fits']['pooled']['trace'][0]['fits']==result['fits']['fixed_base']['trace'][0]['fits']
        group_values={}
        for person in result['individual']:
            who=person['participant'];history=histories[who];assert len(history)==200 and person['profile']==profiles[who]
            assert person['history_sha256']==helper.digest(history)
            assert ('known_parameters' in person['metrics']) == (key!='observed')
            posterior=np.array([1.,0.,0.,0.]);recomputed={mode:[] for mode in person['metrics']}
            for index,row in enumerate(history,1):
                prior=posterior@transition if index>50 else posterior.copy()
                arm_values=prior@expected
                chosen=-200. if row['timed_out'] else float(arm_values[model.ARMS.index(row['choice'])])
                if index>150:
                    for mode,stat in person['metrics'].items():
                        probabilities=np.array(stat['heldout_probabilities'][index-151])
                        assert abs(float(probabilities.sum())-1)<1e-12
                        om=stat['omission_probability']
                        actor=(1-om)*float(probabilities@arm_values)-200*om
                        residual=chosen-actor
                        assert abs(residual-stat['heldout_value_residuals'][index-151])<1e-9
                        counts['value_residual_checks']+=1
                        recomputed[mode].append(residual)
                if row['timed_out']:posterior=prior
                else:
                    arm=model.ARMS.index(row['choice']);category=list(amounts[arm]).index(row['outcome'])
                    posterior=prior*emissions[:,arm,category];posterior/=posterior.sum()
            for mode,values in recomputed.items():
                bias=sum(values);assert abs(bias-person['metrics'][mode]['value_bias'])<1e-8
                for profile in ('all',profiles[who]):group_values.setdefault((profile,mode),[]).append(bias)
            counts['people_histories']+=1
        groups={k:mean(v) for k,v in group_values.items()}
        for row in result['groups']:assert abs(row['value_bias']-groups[row['profile'],row['mode']])<1e-8
        if key=='observed':observed=groups
        else:cohorts[key]=groups;counts['cohorts']+=1
    assert counts['cohorts']==64 and counts['people_histories']==3900 and counts['unique_fits']==19500
    for row in summary['calibration_groups']:
        group=(row['profile'],row['mode']);values=[cohorts[f'cohort-{i:04d}'][group] for i in range(64)]
        reference=row['metrics']['value_bias'];actual=observed[group]
        assert abs(actual-reference['observed'])<1e-8 and abs(mean(values)-reference['null_mean'])<1e-8
        assert np.max(np.abs(np.quantile(values,[.025,.975])-reference['null_95_interval']))<1e-8
        assert sum(v>=actual for v in values)==reference['cohorts_at_or_above_observed']
        assert abs(stdev(values)/8-reference['null_mean_monte_carlo_SE'])<1e-9
    helper.write(root/'AUDIT.json',helper.seal({'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'summary_file_sha256':helper.sha(root/'summary.json'),'counts':counts,
        'scope':'All training-prefix base priors and shared-location updates, full ten-parameter fit schemas/reference checks, independent four-state value residuals and whole-cohort calibration aggregation. No refits or simulations.'}))
    print('Independent cohort/prior/statistic audit passed:',counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-refit-calibration')
    audit(parser.parse_args().output_dir.resolve())
