#!/usr/bin/env python3
"""Saved-task paired score contrasts and factorial component summaries."""
import argparse
from pathlib import Path
import mab_trend_summary as confidence
import tbs_feature_ablation as helper

FACTORS={'demographic':(('demo','member'),('demo_belief','belief'),('demo_window','window'),('combined','belief_window')),
 'belief':(('belief','member'),('demo_belief','demo'),('belief_window','window'),('combined','demo_window')),
 'window':(('window','member'),('demo_window','demo'),('belief_window','belief'),('combined','demo_belief'))}


def diagnose(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json');people=s['individual']
    def error(p,variant,metric='score'):return abs(p['fresh'][variant][metric]['mean']-p['observed'][metric])
    pairs={}
    for first in ('demo','belief','window','demo_belief','demo_window','belief_window','combined','combined_always','combined_demo_head'):
        for second in ('member','combined'):
            if first==second:continue
            pairs[first+' minus '+second]={metric:confidence.effect([error(p,first,metric)-error(p,second,metric) for p in people]) for metric in ('score','switch_rate','post_gain_stay','omission_rate','recorded_rt_mean')}
    marginal={}
    for factor,contrasts in FACTORS.items():
        marginal[factor]={scope:{metric:confidence.effect([sum(p[scope][a][metric]-p[scope][b][metric] for a,b in contrasts)/4 for p in people]) for metric in ('choice_loss','brier')} for scope in ('primary','rolling','late','outside')}
        marginal[factor]['reconstruction']={metric:confidence.effect([sum(error(p,a,metric)-error(p,b,metric) for a,b in contrasts)/4 for p in people]) for metric in ('score','switch_rate')}
    means={}
    for profile in ('all',*helper.PROFILES):
        rows=[p for p in people if profile=='all' or p['profile']==profile]
        means[profile]={'observed':confidence.effect([p['observed']['score'] for p in rows]),'models':{variant:confidence.effect([p['fresh'][variant]['score']['mean'] for p in rows]) for variant in s['reconstruction']}}
    helper.write(root/'COMPOSITION_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'paired_fidelity':pairs,'factorial_average_effects':marginal,'score_means':means,'limits':'Secondary calculations from verified saved outputs, no fits or simulations. Factor effects average four prespecified actor contrasts; they are not causal human demographic/reinforcement effects. Intervals are participant bootstrap conditional on fits, unadjusted; scope overlaps and model uncertainty remain.'}))
    print('Saved paired fidelity and factorial component diagnostics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-combined-20261202');diagnose(p.parse_args().output_dir.resolve())
