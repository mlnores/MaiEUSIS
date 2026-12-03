#!/usr/bin/env python3
"""Read-only secondary score-gap and fitted-statistic influence descriptions."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean,stdev

import numpy as np
import tbs_feature_ablation as helper


def run(root):
    summary=helper.checked(helper.read(root/'summary.json'))
    verification=helper.checked(helper.read(root/'VERIFICATION.json'))
    assert verification['verified'] and verification['manifest_sha256']==summary['manifest_sha256']
    observed=helper.checked(json.loads(gzip.decompress((root/'jobs/observed.json.gz').read_bytes())))['result']
    def gap(rows):
        return mean(r['full_score'] for r in rows if r['profile']=='Dual-regime')-mean(r['full_score'] for r in rows if r['profile']=='Low-expression')
    actual=gap(observed['individual']);draws=[gap(r['individual']) for r in summary['cohorts']]
    values=[r['metrics']['pooled']['value_bias'] for r in observed['individual']]
    leave_out=[(sum(values)-x)/(len(values)-1) for x in values]
    result=helper.seal({'summary_file_sha256':helper.sha(root/'summary.json'),
        'verification_file_sha256':helper.sha(root/'VERIFICATION.json'),
        'scope':'Secondary descriptive checks from the same already generated cohorts; no new simulation/refitting or primary-statistic change.',
        'raw_Dual_minus_Low_score_gap':{'observed':actual,'generated_mean':mean(draws),
            'generated_mean_monte_carlo_SE':stdev(draws)/len(draws)**.5,
            'generated_95':np.quantile(draws,[.025,.975]).tolist(),'cohorts_at_or_above_observed':sum(x>=actual for x in draws),
            'cohorts':len(draws),'draws':draws},
        'observed_value_bias_leave_one_person_out_statistic_range':[min(leave_out),max(leave_out)],
        'influence_limit':'Only the fitted-statistic average is recomputed after leaving a person out; the shared-prior fitting procedure is not refitted.'})
    helper.write(root/'SECONDARY_CHECKS.json',result)
    print('Saved descriptive score-gap and fixed-fit influence checks.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-refit-calibration')
    run(parser.parse_args().output_dir.resolve())
