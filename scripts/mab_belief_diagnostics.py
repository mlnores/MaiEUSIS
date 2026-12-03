#!/usr/bin/env python3
"""Post-hoc descriptive profile shifts and learned-template coverage, no refits."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
import mab_trend_summary as confidence
import mab_discrepancy_study as source_helpers
import tbs_feature_ablation as helper


def diagnose(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    profiles={};variants=('H','arm_belief','colour_belief');rows=s['individual']
    for profile in helper.PROFILES:
        people=[r for r in rows if r['profile']==profile];profiles[profile]={'n':len(people),'observed_mean_score':mean(r['observed']['score'] for r in people),'models':{}}
        for variant in variants:
            errors=[abs(r['fresh'][variant]['score']['mean']-r['observed']['score']) for r in people]
            changes=[abs(r['fresh'][variant]['score']['mean']-r['observed']['score'])-abs(r['fresh']['H']['score']['mean']-r['observed']['score']) for r in people]
            profiles[profile]['models'][variant]={'generated_mean_score':mean(r['fresh'][variant]['score']['mean'] for r in people),'individual_score_MAE':confidence.effect(errors),'paired_MAE_vs_H':confidence.effect(changes)}
    rng=np.random.default_rng(20261202);gaps={};dual=[r for r in rows if r['profile']=='Dual-regime'];low=[r for r in rows if r['profile']=='Low-expression']
    d_indices=rng.integers(0,len(dual),(20000,len(dual)));l_indices=rng.integers(0,len(low),(20000,len(low)))
    for variant in variants[1:]:
        d=np.array([r['fresh'][variant]['score']['mean']-r['fresh']['H']['score']['mean'] for r in dual]);l=np.array([r['fresh'][variant]['score']['mean']-r['fresh']['H']['score']['mean'] for r in low])
        gaps[variant]={'change_vs_H':float(d.mean()-l.mean()),'conditional_stratified_person_bootstrap_ci95':np.quantile(d[d_indices].mean(axis=1)-l[l_indices].mean(axis=1),[.025,.975]).tolist()}
    coefficients={};coverage=[];source_changes=[]
    for variant in variants[1:]:
        coefficients[variant]={}
        for cutoff in (100,125,150,175,200):
            values=[source_helpers.read_job(root/'jobs'/(r['participant']+'.json.gz'))['result']['models'][variant]['fits'][str(cutoff)]['parameters']['belief_weight'] for r in rows]
            coefficients[variant][str(cutoff)]={'mean':mean(values),'median':float(np.median(values)),'range':[min(values),max(values)],'negative':sum(x<0 for x in values)}
    for r in rows:
        j=source_helpers.read_job(root/'jobs'/(r['participant']+'.json.gz'))['result'];counts=np.array(j['models']['H']['fits']['200']['learned_counts']);coverage.extend((counts.sum(axis=1)-3).tolist())
        receipt=helper.checked(helper.read(root/'inputs'/('reference-'+r['participant']+'.json')));source_changes.append(r['fresh']['H']['score']['mean']-receipt['source_fresh_mean_score'])
    helper.write(root/'DESCRIPTIVE_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'profiles':profiles,'gap_change_vs_H':gaps,'belief_coefficients':coefficients,'stable_phase_feedback_per_arm':{'n':len(coverage),'mean':mean(coverage),'median':float(np.median(coverage)),
            'range':[min(coverage),max(coverage)],'zero_observation_arms':sum(x==0 for x in coverage)},'refitted_H_fresh_mean_score_shift_vs_source':confidence.effect(source_changes),
        'scope':'Post-hoc descriptive diagnostics only: small existing profile groups, conditional fixed-model bootstrap, no mechanism/causal or new-human evidence. Gap-change intervals resample paired model changes separately within the Dual/Low groups, seed20261202. No new fits or simulations.'}))
    print('Saved separate descriptive diagnostics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-belief-learning-20261202')
    diagnose(p.parse_args().output_dir.resolve())
