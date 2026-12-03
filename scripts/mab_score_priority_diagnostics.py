#!/usr/bin/env python3
"""Saved score-target paths: temporal fidelity, fitted preferences and choice costs."""
import argparse
from pathlib import Path
import numpy as np
import mab_score_priority_summary as confidence
import mab_score_priority_models as models
import tbs_feature_ablation as helper


def diagnose(root):
    m=helper.checked(helper.read(root/'manifest.json'));v=helper.checked(helper.read(root/'VERIFICATION.json'));s=helper.checked(helper.read(root/'summary.json'));assert v['verified'] and v['files_sha256']['summary.json']==helper.sha(root/'summary.json');histories=helper.read(root/'inputs/histories.json');people=[]
    for p in s['individual']:
        who=p['participant'];observed=np.array([r['outcome'] for r in histories[who]]);row={'participant':who,'profile':p['profile'],'models':{}}
        for variant in m['configuration']['variants']:
            path=root/'fresh'/variant/(who+'.npz');assert helper.sha(path)==v['files_sha256'][str(path.relative_to(root))]
            with np.load(path,allow_pickle=False) as compressed:rewards=compressed['outcomes']
            cumulative=np.cumsum(rewards,axis=1).mean(axis=0);errors=np.abs(cumulative-np.cumsum(observed));quarters=[abs(float(rewards[:,j:j+50].sum(axis=1).mean())-float(observed[j:j+50].sum())) for j in range(0,200,50)]
            row['models'][variant]={'mean_cumulative_score':cumulative.tolist(),'cumulative_absolute_errors':errors.tolist(),'quarter_score_errors':quarters,'fit':p['fits'][variant]};assert abs(errors[-1]-p['metrics'][variant]['score_MAE'])<1e-8
        people.append(row)
    results={}
    for variant in m['configuration']['variants']:
        weights=[p['models'][variant]['fit']['weight'] for p in people];anchors=[p['models'][variant]['fit']['anchor'] for p in people]
        results[variant]={'quarter_score_MAE':[confidence.effect([p['models'][variant]['quarter_score_errors'][j] for p in people]) for j in range(4)],
            'cumulative_score_MAE_at50_100_150_200':[confidence.effect([p['models'][variant]['cumulative_absolute_errors'][j] for p in people]) for j in (49,99,149,199)],
            'mean_weight':float(np.mean(weights)),'weight_range':[min(weights),max(weights)],'cap_bindings':sum(abs(w-models.CAPS[variant])<1e-10 for w in weights),'positive_weight_anchors':{str(a):sum(aa==a and w>0 for aa,w in zip(anchors,weights)) for a in range(6)}}
    helper.write(root/'SCORE_DIAGNOSTICS.json',helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),'models':results,'individual':people,
        'limits':'Secondary saved-output calculations, no new fitting/simulation. Endpoints are calibrated to known human totals, not new human outcomes; quarter/cumulative errors are full-history conditional reconstruction, not prospective forecasts. Shared cohort gaps are not an independent reversal test. Bootstrap intervals condition on calibrated fits.'}));print('Saved preference and temporal-score fidelity diagnostics.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-score-priority-20261203');diagnose(p.parse_args().output_dir.resolve())
