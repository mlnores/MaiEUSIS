#!/usr/bin/env python3
"""Post-hoc algebraic split of already-fitted value residuals, with no refits."""
import argparse
import math
from pathlib import Path

import numpy as np
import mab_discrepancy_study as old
import mab_refit_metrics as metrics
import mab_trend_summary as summary
import tbs_feature_ablation as helper


def derive(root):
    m=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'))
    v=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    histories=helper.read(root/'inputs/histories.json');fits=helper.checked(helper.read(root/'fits/scope-150-parameters.json'))['models']
    model=old.frozen_model(root);people=[]
    for i,r in enumerate(s['individual']):
        who=r['participant'];history=histories[who];values=metrics.task_values(model,history)
        job=old.read_job(root/'jobs'/f'evaluate-{i}.json.gz')['result'];miss=np.array([row['timed_out'] for row in history[150:]],dtype=float);by={}
        for variant,f in fits.items():
            score=job['models'][variant]['primary'];p=np.array(score['probabilities'])
            om=1/(1+math.exp(-f['actors'][who]['omission_logit']))
            conditional=np.sum(p*np.asarray(values['arm_values'])[150:],axis=1);chosen=np.array(values['chosen_expected_values'])[150:]
            choice=float(np.sum((1-miss)*(chosen-conditional)));omission=float(np.sum((om-miss)*(conditional+200)))
            assert abs(choice+omission-score['value_bias'])<1e-8
            by[variant]={'responded_choice_component':choice,'omission_component':omission,
                'predicted_omission_rate':om,'observed_omission_rate':float(miss.mean())}
        people.append({'participant':who,'profile':r['profile'],'models':by})
    groups={variant:{key:summary.effect([p['models'][variant][key] for p in people]) for key in next(iter(people[0]['models'].values()))} for variant in fits}
    counts=[]
    for first,last in ((1,50),(51,100),(101,150),(151,200),(1,150)):
        total=len(people)*(last-first+1);missed=sum(r['timed_out'] for p in people for r in histories[p['participant']][first-1:last])
        counts.append({'first':first,'last':last,'missed':missed,'trials':total,'rate':missed/total})
    helper.write(root/'VALUE_COMPONENTS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),
        'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'manifest_sha256':m['sha256'],
        'formula':'residual = responded*(chosen_EV - conditional_actor_choice_EV) + (predicted_omission_probability - missed)*(conditional_actor_choice_EV + 200)',
        'scope':'Post-hoc descriptive algebraic decomposition of the already-fitted primary 151-200 statistic. No refit, new model, exclusions, or causal attribution. Same participant bootstrap as main report.',
        'observed_omission_counts':counts,'groups':groups,'individual':people}))
    print('Post-hoc value identities checked for',len(people)*len(fits),'participant/models; H components:',groups['H'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-progress-comparison')
    derive(parser.parse_args().output_dir.resolve())
