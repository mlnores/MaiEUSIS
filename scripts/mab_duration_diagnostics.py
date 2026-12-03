#!/usr/bin/env python3
"""Conditional stay and episode frequency checks from verified saved tasks."""
import argparse
from pathlib import Path
import numpy as np
import mab_trend_summary as confidence
import tbs_feature_ablation as helper


def diagnose(root):
    s=helper.checked(helper.read(root/'summary.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));m=helper.checked(helper.read(root/'manifest.json'))
    assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json')
    variants=m['configuration']['variants'];repeats=m['configuration']['fresh_repeats'];people=[]
    for row in s['individual']:
        models={};who=row['participant']
        for variant in variants:
            path=root/'fresh'/variant/(who+'.npz');assert helper.sha(path)==v['files_sha256'][str(path.relative_to(root))]
            with np.load(path,allow_pickle=False) as compressed:
                c=compressed['choices'];masks=compressed['set_masks'];runs=compressed['streaks'];ages=compressed['episode_age']
            codes=np.zeros_like(ages)
            for threshold in (2,3,4,8,16):codes+=(ages>=threshold)
            member=(masks&(1<<np.maximum(c,0))[:,:,None])!=0
            model={}
            for field in ('cells','age_cells'):
                counts=[];stays=[]
                for k in range(3):
                    for event in range(6):
                        matches=runs[:,:,k]==(1,2,3,-1,-2,-3)[event] if field=='cells' else codes[:,:,k]==event
                        available=(c>=0)&(masks[:,:,k]!=0)&matches
                        counts.append(int(available.sum()));stays.append(int((available&member[:,:,k]).sum()))
                model[field]={'opportunities':counts,'stays':stays,'probabilities':[a/b if b else None for a,b in zip(stays,counts)]}
            models[variant]=model
        observed={field:{**row[field]['full']['H'],'probabilities':[a/b if b else None for a,b in zip(row[field]['full']['H']['stays'],row[field]['full']['H']['opportunities'])]} for field in ('cells','age_cells')}
        people.append({'participant':who,'profile':row['profile'],'observed':observed,'models':models})
    result={}
    for field in ('cells','age_cells'):
        cells=[]
        for j in range(18):
            item={'set_size':j//6+1,'event':s[field]['full'][j]['event'],'models':{}}
            for variant in variants:
                available=[r for r in people if r['observed'][field]['probabilities'][j] is not None and r['models'][variant][field]['probabilities'][j] is not None]
                paired=[r for r in available if r['models']['H'][field]['probabilities'][j] is not None]
                errors=[abs(r['observed'][field]['probabilities'][j]-r['models'][variant][field]['probabilities'][j]) for r in available]
                delta=[abs(r['observed'][field]['probabilities'][j]-r['models'][variant][field]['probabilities'][j])-abs(r['observed'][field]['probabilities'][j]-r['models']['H'][field]['probabilities'][j]) for r in paired]
                n=sum(r['models'][variant][field]['opportunities'][j] for r in people);y=sum(r['models'][variant][field]['stays'][j] for r in people)
                count_errors=[abs(r['observed'][field]['opportunities'][j]-r['models'][variant][field]['opportunities'][j]/repeats) for r in people]
                count_deltas=[abs(r['observed'][field]['opportunities'][j]-r['models'][variant][field]['opportunities'][j]/repeats)-abs(r['observed'][field]['opportunities'][j]-r['models']['H'][field]['opportunities'][j]/repeats) for r in people]
                item['models'][variant]={'conditional_probability':y/n if n else None,'fresh_opportunities':n,'observed_people_without_fresh_opportunities':sum(r['observed'][field]['probabilities'][j] is not None and r['models'][variant][field]['probabilities'][j] is None for r in people),
                    'expected_cohort_opportunities':n/repeats,'individual_opportunity_count_MAE':confidence.effect(count_errors),'paired_opportunity_MAE_vs_H':confidence.effect(count_deltas),
                    'individual_probability_MAE':confidence.effect(errors),'paired_MAE_vs_H':confidence.effect(delta)}
            cells.append(item)
        result[field]=cells
    score_comparisons={}
    for candidate in variants[2:]:
        for reference in ('H','current_streak','duration','duration_streak'):
            if candidate==reference:continue
            score_comparisons[candidate+' minus '+reference]=confidence.effect([
                abs(r['fresh'][candidate]['score']['mean']-r['observed']['score'])-abs(r['fresh'][reference]['score']['mean']-r['observed']['score']) for r in s['individual']])
    helper.write(root/'FRESH_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),**result,'score_comparisons':score_comparisons,'individual':people,
        'scope':'Secondary full-history saved-task diagnostics, no refits or new simulations. Counts and conditional probabilities measure different aspects of episode fidelity. Survival selection is not causal reinforcement. Missing opportunities remain unavailable; participant bootstrap conditions on fits.'}))
    print('Saved outcome and duration fresh diagnostics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-set-duration-20261202')
    diagnose(p.parse_args().output_dir.resolve())
