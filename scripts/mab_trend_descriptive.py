#!/usr/bin/env python3
"""Post-hoc descriptive profile and boundary summaries; no new fitting."""
import argparse
from pathlib import Path
from statistics import mean,median,stdev

import numpy as np
import tbs_feature_ablation as helper

VARIANTS=('H','weak_H','choice_trend','rt_trend','both_trends')


def derive(root):
    manifest=helper.checked(helper.read(root/'manifest.json'));s=helper.checked(helper.read(root/'summary.json'))
    verification=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert verification['verified'] and verification['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    histories=helper.read(root/'inputs/histories.json');fits={}
    for cutoff in manifest['configuration']['cutoffs']:
        p=helper.checked(helper.read(root/'fits'/f'scope-{cutoff}-parameters.json'))['models']
        fits[str(cutoff)]={v:{who:r['rt_progress'] for who,r in p[v]['actors'].items() if abs(abs(r['rt_progress'])-2)<.0004} for v in ('rt_trend','both_trends')}
    timing={who:{f'{first}-{last}':median(r['response_ms'] for r in histories[who][first-1:last] if not r['timed_out'] and r['response_ms'] is not None)
        for first,last in ((1,25),(26,50),(151,175),(176,200))} for who in fits['200']['rt_trend']}
    helper.write(root/'BOUNDARY_DIAGNOSTIC.json',helper.seal({'manifest_sha256':manifest['sha256'],'summary_file_sha256':helper.sha(root/'summary.json'),
        'final_round_RT_trend_bound_contacts':fits,'full_fit_bound_contacts_observed_RT_window_medians_ms':timing,
        'interpretation':'Descriptive diagnostic. Bound contacts can reflect steep/nonlinear timing change, prior/bound choices or observation mismatch; they do not identify a cause. No refits, bound changes or exclusions.'}))
    groups={}
    for profile in helper.PROFILES:
        rows=[r for r in s['individual'] if r['profile']==profile]
        groups[profile]={'participants':len(rows),'observed_mean_score':mean(r['observed']['score'] for r in rows),
            'model_mean_score':{v:mean(r['fresh'][v]['score']['mean'] for r in rows) for v in VARIANTS}}
    comparisons={};a=[r for r in s['individual'] if r['profile']=='Low-expression'];b=[r for r in s['individual'] if r['profile']=='TBS-specialised']
    for v in VARIANTS:
        samples=np.mean([r['fresh'][v]['score']['draws'] for r in a],axis=0)-np.mean([r['fresh'][v]['score']['draws'] for r in b],axis=0)
        comparisons[v]={'observed_Low_minus_TBS':groups['Low-expression']['observed_mean_score']-groups['TBS-specialised']['observed_mean_score'],
            'actor_mean_Low_minus_TBS':float(samples.mean()),'conditional_actor_mean_MonteCarlo_SE':stdev(samples)/len(samples)**.5,
            'generated_cohort_interval95':np.quantile(samples,[.025,.975]).tolist(),'fraction_generated_TBS_above_Low':float(np.mean(samples<0))}
    helper.write(root/'PROFILE_MEANS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'profiles':groups,'Low_versus_TBS':comparisons,
        'limits':'Descriptive full-fit reconstruction on previously examined profile groups. Actor means have finite-draw Monte Carlo error. No ordering is imposed, fitted or promoted; cohort references omit true-parameter uncertainty.'}))
    print('Wrote descriptive boundary and profile checks without refitting.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-progress-comparison')
    derive(parser.parse_args().output_dir.resolve())
