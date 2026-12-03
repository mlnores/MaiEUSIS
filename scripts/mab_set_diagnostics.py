#!/usr/bin/env python3
"""Secondary fresh conditional-stay fidelity from saved trajectories, no refits."""
import argparse
from pathlib import Path
import numpy as np
import mab_trend_summary as confidence
import tbs_feature_ablation as helper


def diagnose(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    variants=('H','set_only','last_outcome','streak');people=[];repeats=helper.checked(helper.read(root/'manifest.json'))['configuration']['fresh_repeats']
    for row in s['individual']:
        who=row['participant'];models={}
        for variant in variants:
            path=root/'fresh'/variant/(who+'.npz');assert helper.sha(path)==v['files_sha256'][str(path.relative_to(root))]
            with np.load(path,allow_pickle=False) as compressed:c=compressed['choices'];masks=compressed['set_masks'];runs=compressed['streaks']
            counts=[];stays=[]
            for k in range(3):
                for run in (1,2,3,-1,-2,-3):
                    available=(c>=0)&(masks[:,:,k]!=0)&(runs[:,:,k]==run);member=(masks[:,:,k]&(1<<np.maximum(c,0)))!=0
                    counts.append(int(available.sum()));stays.append(int((available&member).sum()))
            models[variant]={'opportunities':counts,'stays':stays,'probabilities':[a/b if b else None for a,b in zip(stays,counts)]}
        observed=row['cells']['full']['H'];people.append({'participant':who,'profile':row['profile'],'observed_probabilities':[a/b if b else None for a,b in zip(observed['stays'],observed['opportunities'])],
            'observed_opportunities':observed['opportunities'],'models':models})
    cells=[]
    for j in range(18):
        item={'set_size':j//6+1,'event':s['cells']['full'][j]['event'],'models':{}}
        for variant in variants:
            available=[r for r in people if r['observed_probabilities'][j] is not None and r['models'][variant]['probabilities'][j] is not None]
            paired=[r for r in available if r['models']['H']['probabilities'][j] is not None]
            errors=[abs(r['observed_probabilities'][j]-r['models'][variant]['probabilities'][j]) for r in available]
            delta=[abs(r['observed_probabilities'][j]-r['models'][variant]['probabilities'][j])-abs(r['observed_probabilities'][j]-r['models']['H']['probabilities'][j]) for r in paired]
            n=sum(r['models'][variant]['opportunities'][j] for r in people);y=sum(r['models'][variant]['stays'][j] for r in people)
            count_errors=[abs(r['observed_opportunities'][j]-r['models'][variant]['opportunities'][j]/repeats) for r in people]
            count_deltas=[abs(r['observed_opportunities'][j]-r['models'][variant]['opportunities'][j]/repeats)-abs(r['observed_opportunities'][j]-r['models']['H']['opportunities'][j]/repeats) for r in people]
            item['models'][variant]={'conditional_probability':y/n if n else None,'fresh_opportunities':n,'observed_people_without_fresh_opportunities':sum(r['observed_probabilities'][j] is not None and r['models'][variant]['probabilities'][j] is None for r in people),
                'expected_cohort_opportunities':n/repeats,'individual_opportunity_count_MAE':confidence.effect(count_errors),'paired_opportunity_MAE_vs_H':confidence.effect(count_deltas),
                'individual_probability_MAE':confidence.effect(errors),'paired_MAE_vs_H':confidence.effect(delta)}
        cells.append(item)
    helper.write(root/'FRESH_SET_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'cells':cells,'individual':people,
        'scope':'Secondary post-hoc conditional-stay fidelity calculated from the already saved full-history fresh tasks. Observed cells condition on adaptive set survival and can be rare; no causal reinforcement effect. Conditional person-bootstrap intervals omit parameter/model-selection uncertainty; absent opportunities stay unavailable. No new fits or simulations.'}))
    print('Saved secondary fresh conditional-stay diagnostics.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-set-persistence-20261202')
    diagnose(parser.parse_args().output_dir.resolve())
