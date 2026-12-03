#!/usr/bin/env python3
"""Post-hoc descriptive comparison with the previous pipeline, no new fitting."""
import argparse
from pathlib import Path
import numpy as np
import tbs_feature_ablation as helper
import mab_trend_summary as confidence


def compare(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    tasks={}
    for task in ('MAB','TBS'):
        rows=[p for p in s['individual'] if p['task']==task];tasks[task]={}
        for variant in ('age','sex','both','shuffled'):
            delta=[abs(p['fresh'][variant]['score']['mean']-p['observed']['score'])-abs(p['fresh']['reference']['score']['mean']-p['observed']['score']) for p in rows]
            tasks[task][variant]={'score_MAE_delta_vs_reference':confidence.effect(delta),
                'score_error_decreased_people':sum(d<0 for d in delta),'score_error_increased_people':sum(d>0 for d in delta),
                'median_individual_score_error_delta':float(np.median(delta)),
                'primary_choice_loss_delta_vs_reference':confidence.effect([p['primary'][variant]['choice_loss']-p['primary']['reference']['choice_loss'] for p in rows])}
    helper.write(root/'REFERENCE_COMPARISON.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),
        'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'tasks':tasks,
        'scope':'Post-hoc descriptive context against the previous pipeline. Main demographic test remains versus participant-heldout pooled priors. Previous MAB reference uses all-60-prefix priors; intervals are fixed-model participant bootstraps, exploratory/unadjusted. No new fits or simulations.'}))
    print('Saved descriptive comparison against previous references.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/demographic-profiles-20261202')
    compare(p.parse_args().output_dir.resolve())
