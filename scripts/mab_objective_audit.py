#!/usr/bin/env python3
"""Independent aggregation and controlled-response audit of verified study jobs.

Reads artifacts only. Does not call the fitter, simulator or study summarizer.
"""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

import tbs_feature_ablation as helper

POLICY = {'alpha_plus_logit','alpha_minus_logit','log_beta','repetition','reward_repetition','exploration'}


def audit(root):
    manifest=helper.checked(helper.read(root/'manifest.json'))
    summary=helper.checked(helper.read(root/'summary.json'))
    verification=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert verification['verified'] and verification['manifest_sha256']==manifest['sha256']==summary['manifest_sha256']
    assert verification['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    sources={role:helper.checked(helper.read(root/f'inputs/H-{role}.json')) for role in ('train','full')}
    cfg=manifest['configuration']
    index={(r['participant'],r['condition']):r for r in summary['individual']}
    cases=[]
    activation=[]
    counts=dict(participants=0,new_refits=0,new_full_paths=0,new_continuation_paths=0,
                fresh_omission_comparisons=0,endpoint_omission_comparisons=0)
    max_gradient=0.
    boundaries={'train':{},'full':{}}
    for path in sorted((root/'jobs').glob('*.json.gz')):
        assert verification['files_sha256'][str(path.relative_to(root))]==helper.sha(path)
        envelope=helper.checked(json.loads(gzip.decompress(path.read_bytes())))
        assert envelope['manifest_sha256']==manifest['sha256']
        job=envelope['result'];who=job['participant']
        counts['participants']+=1
        models={m['condition']:m for m in job['models']}
        assert set(models)=={'source_joint','joint_refit','choice_only'}
        baseline=models['source_joint']
        activation.append(max(abs(x-y) for a,b in zip(models['choice_only']['local']['train'],models['joint_refit']['local']['train'])
            for x,y in zip(a['choice_probabilities'],b['choice_probabilities'])))
        for condition,model in models.items():
            holdout=[r for r in model['local']['train'] if r['index']>150]
            choices=[r['choice_loss'] for r in holdout if r['choice_loss'] is not None]
            assert len(holdout)==50
            assert abs(mean(choices)-index[who,condition]['heldout']['choice_loss'])<1e-12
            assert abs(sum(r['choice_value_residual'] for r in holdout)-index[who,condition]['heldout']['value_bias'])<1e-9
            assert model['prediction']['counts']==baseline['prediction']['counts']
            for role in ('train','full'):
                fit=model['fits'][role]
                source=sources[role]['actors'][who]['parameters']
                assert fit['cutoff']==(150 if role=='train' else 200)
                assert set(fit['parameters'])==set(source)
                assert all(fit['parameters'][k]==source[k] for k in source if k not in POLICY)
                if condition!='source_joint':
                    counts['new_refits']+=1
                    assert fit['converged'] and fit['converged_starts']>=1
                    assert fit['penalized_objective']<=fit['source_point_objective']+1e-7
                    max_gradient=max(max_gradient,fit['projected_gradient_max'])
                    boundaries[role][condition]=boundaries[role].get(condition,0)+bool(fit['boundary_parameters'])
            assert len(model['fresh_draws'])==cfg['fresh_repeats']
            if condition!='source_joint':
                counts['new_full_paths']+=len(model['fresh_trajectory_hashes'])
                counts['new_continuation_paths']+=sum(len(a['branch_trajectory_hashes']) for a in model['continuations'])
                for a,b in zip(model['fresh_draws'],baseline['fresh_draws']):
                    assert abs(a['omission_rate']-b['omission_rate'])<1e-12
                    counts['fresh_omission_comparisons']+=1
                for a,b in zip(model['continuations'],baseline['continuations']):
                    assert a['start_index']==b['start_index']
                    for x,y in zip(a['diagnostics'],b['diagnostics']):
                        assert x['horizon']==y['horizon']
                        for r,s in zip(x['endpoint_replicates'],y['endpoint_replicates']):
                            assert (r['realized_choice'] is None)==(s['realized_choice'] is None)
                            counts['endpoint_omission_comparisons']+=1
        cases.append({metric:index[who,'choice_only']['heldout'][metric]-index[who,'joint_refit']['heldout'][metric]
                      for metric in ('choice_loss','value_abs_error','value_bias')})
    assert counts['participants']==60 and counts['new_refits']==240
    assert counts['new_full_paths']==30720 and counts['new_continuation_paths']==46080
    assert counts['fresh_omission_comparisons']==30720 and counts['endpoint_omission_comparisons']==199680
    contrast=next(r for r in summary['heldout_comparisons'] if r['profile']=='all' and r['contrast']=='choice_only-joint_refit')
    influence={}
    for metric in cases[0]:
        values=[r[metric] for r in cases]
        assert abs(mean(values)-contrast['metrics'][metric]['mean'])<1e-12
        if metric!='value_bias':
            assert contrast['metrics'][metric]['improved']==sum(x<0 for x in values)
            assert contrast['metrics'][metric]['worse']==sum(x>0 for x in values)
        loo=[(sum(values)-x)/(len(values)-1) for x in values]
        influence[metric]={'mean':mean(values),'median':median(values),'leave_one_person_out_mean_range':[min(loo),max(loo)]}
    result=helper.seal({'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'summary_file_sha256':helper.sha(root/'summary.json'),'counts':counts,
        'maximum_projected_fit_gradient':max_gradient,'fits_with_boundary_parameters':boundaries,
        'policy_comparison_activation':{'people_with_probability_change_above_1e_8':sum(x>1e-8 for x in activation),
            'median_person_max_probability_change':median(activation),'maximum_probability_change':max(activation)},
        'primary_contrast_influence':influence,
        'checks':'Artifact integrity, independent person-first loss/value aggregation, fixed nuisance parameters, convergence, same omission draws and endpoint omission masks. No refitting or simulation performed.'})
    helper.write(root/'AUDIT.json',result)
    print('Independent audit passed:',counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-objective-comparison')
    audit(parser.parse_args().output_dir.resolve())
