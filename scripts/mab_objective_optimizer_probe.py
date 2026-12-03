#!/usr/bin/env python3
"""Read-only post hoc local probes for nonsmooth H optimization diagnostics."""
import argparse
import gzip
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import mab_objective_fit as fit
import tbs_feature_ablation as helper


def run(root):
    manifest=helper.checked(helper.read(root/'manifest.json'))
    verification=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert verification['verified'] and verification['manifest_sha256']==manifest['sha256']
    assert helper.sha(fit.__file__)==manifest['implementation']['scripts']['mab_objective_fit.py']
    runtime=root/'provenance/runtime'
    sys.path.insert(0,str(runtime))
    model=importlib.import_module('socratic_prototype.reconstruction.mab_structure')
    assert Path(model.__file__).resolve().is_relative_to(runtime.resolve())
    histories=helper.read(root/'inputs/histories.json')
    source={role:helper.checked(helper.read(root/f'inputs/H-{role}.json')) for role in ('train','full')}
    checks=[]
    for path in sorted((root/'jobs').glob('*.json.gz')):
        job=helper.checked(json.loads(gzip.decompress(path.read_bytes())))['result']
        who=job['participant']
        for condition in job['models']:
            if condition['condition']=='source_joint':continue
            for role,saved in condition['fits'].items():
                if saved['projected_gradient_max']<=.001:continue
                data=fit.design(model,histories[who],saved['cutoff'])
                theta=np.array([saved['parameters'][k] for k in fit.KEYS])
                fixed=source[role]['actors'][who]['parameters']
                means=np.array([source[role]['prior'][k] for k in fit.KEYS])
                scales=np.array([model.PRIOR_SCALES[k] for k in fit.KEYS])
                args=(data,fixed,means,scales,float(condition['condition']=='joint_refit'))
                value,gradient=fit.objective(theta,*args)
                rng=np.random.default_rng(20261130)
                directions=[*np.eye(6),*-np.eye(6),-gradient/max(1e-12,np.linalg.norm(gradient))]
                random=rng.normal(size=(64,6));random/=np.linalg.norm(random,axis=1)[:,None]
                directions.extend(random)
                best,best_step=value,0.
                for step in (1e-7,1e-6,1e-5,1e-4,1e-3,1e-2):
                    for direction in directions:
                        candidate=np.clip(theta+step*direction,[model.BOUNDS[k][0] for k in fit.KEYS],
                            [model.BOUNDS[k][1] for k in fit.KEYS])
                        trial=fit.objective(candidate,*args)[0]
                        if trial<best:best,best_step=trial,step
                q,dq=np.zeros(6),np.zeros((6,2))
                alpha=fit.expit(theta[:2]);margins=[]
                for i,action in enumerate(data['actions']):
                    if not data['updates'][i]:continue
                    delta=data['rewards'][i]-q[action]
                    if np.linalg.norm(dq[action])>1e-6:margins.append((abs(delta),i+1))
                    key=0 if delta>=0 else 1
                    dq[action]*=1-alpha[key]
                    dq[action,key]+=alpha[key]*(1-alpha[key])*delta
                    q[action]+=alpha[key]*delta
                margin,trial=min(margins)
                checks.append({'participant':who,'condition':condition['condition'],'role':role,
                    'gradient_max':saved['projected_gradient_max'],'maximum_probed_decrease':value-best,'best_step':best_step,
                    'minimum_active_prediction_error_magnitude':margin,'minimum_margin_trial':trial})
    result=helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),
        'method':'Read-only coordinate, negative-gradient and 64 fixed random-direction probes at steps 1e-7 through 1e-2, for fits with projected gradient above .001. No fits or scientific results changed.',
        'probe_seed':20261130,'checks':checks,
        'limitation':'Local finite probes do not prove a global optimum; H has derivative changes at zero prediction error.'})
    helper.write(root/'OPTIMIZER_PROBES.json',result)
    print('Probed',len(checks),'fits; maximum local objective decrease',max(r['maximum_probed_decrease'] for r in checks))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-objective-comparison')
    run(parser.parse_args().output_dir.resolve())
