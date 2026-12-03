#!/usr/bin/env python3
"""Saved engagement-state diagnostics and paired behavioural fidelity."""
import argparse
import math
from pathlib import Path
from statistics import mean
import mab_trend_summary as confidence
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper

ATTENTION=('random_constant','random_time','habit_constant','habit_time')
PAIRS=(('random_constant','status_timing'),('random_time','status_timing'),('habit_constant','status_timing'),('habit_time','status_timing'),('random_time','random_constant'),('habit_time','habit_constant'),('habit_constant','random_constant'),('habit_time','random_time'))


def diagnose(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));m=helper.checked(helper.read(root/'manifest.json'));assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json');people=s['individual'];rows=[]
    for p in people:
        t=source_helpers.read_job(root/'jobs'/f"evaluate-{p['participant']}.json.gz")['result'];rows.append({'participant':p['participant'],'profile':p['profile'],'models':{variant:r['state_diagnostics'] for variant,r in t['models'].items()}})
    state={}
    for variant in ATTENTION:
        g=[s['pooled_coefficients'][f'{fold}-200'][variant]['global'] for fold in m['configuration']['folds_to_run']]
        state[variant]={'empirical_prior_by25':[confidence.effect([r['models'][variant]['observed_history_prior_by25'][j] for r in rows]) for j in range(8)],
            'fresh_true_lapse_rate':confidence.effect([r['models'][variant]['fresh_true_lapse_rate'] for r in rows]),'fresh_last_minus_first50':confidence.effect([r['models'][variant]['fresh_last50_lapse']-r['models'][variant]['fresh_first50_lapse'] for r in rows]),
            'shared_full_cutoff_globals':g,'shared_time_slope_mean':mean(x[5] for x in g),'shared_time_slope_range':[min(x[5] for x in g),max(x[5] for x in g)],'shared_lapse_strength_mean':mean(x[2] for x in g),'shared_RT_log_shift_mean':mean(x[4] for x in g),'shared_RT_multiplier_mean':mean(math.exp(x[4]) for x in g)}
    pairs={}
    for a,b in PAIRS:
        pairs[a+' minus '+b]={metric:confidence.effect([abs(p['fresh'][a][metric]['mean']-p['observed'][metric])-abs(p['fresh'][b][metric]['mean']-p['observed'][metric]) for p in people]) for metric in ('score','switch_rate','post_gain_stay','omission_rate','recorded_rt_mean')}
    helper.write(root/'ENGAGEMENT_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'state_summaries':state,'paired_fidelity':pairs,'individual':rows,
        'limits':'Secondary saved-output calculations, no new fits or simulations. Empirical-history priors are model-derived full-history fit diagnostics, not observed attention labels or future forecasts. Fresh true states belong to the simulator only. Fold-global ranges are descriptive across overlapping training folds. Person-bootstrap intervals condition on fits; no causal fatigue or human support-effect claim.'}));print('Saved engagement-state and paired fidelity diagnostics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-engagement-20261202');diagnose(p.parse_args().output_dir.resolve())
