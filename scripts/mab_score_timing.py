#!/usr/bin/env python3
"""Read-only empirical score segments: part-whole association is not causal importance."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/profile-fidelity-v2/mab-engagement-20261202'
OUTPUT=ROOT/'reports/profile-fidelity-v2/mab-score-timing-20261203'


def corr(a,b):
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True);den=np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1));return np.divide(np.sum(a*b,axis=-1),den,out=np.full_like(den,np.nan),where=den>0)


def analyze(source,output):
    m=helper.checked(helper.read(source/'manifest.json'));v=helper.checked(helper.read(source/'VERIFICATION.json'));name='inputs/histories.json';assert v['verified'] and v['manifest_sha256']==m['sha256'] and v['files_sha256'][name]==helper.sha(source/name)
    histories=helper.read(source/name);ids=sorted(histories);rewards=np.array([[r['outcome'] for r in histories[i]] for i in ids],dtype=float);assert rewards.shape==(60,200);assert all([r['index'] for r in histories[i]]==list(range(1,201)) for i in ids)
    totals=rewards.sum(axis=1);idx=np.random.default_rng(20261203).integers(0,len(ids),(20000,len(ids)));records=[];variance=float(totals.var(ddof=1))
    def statistic(a,b):
        draws=corr(a[idx],b[idx]);finite=np.isfinite(draws);return {'pearson_r':float(corr(a,b)),'participant_bootstrap_ci95':np.quantile(draws[finite],[.025,.975]).tolist(),'spearman_r':float(corr(rankdata(a),rankdata(b))),'finite_draws':int(finite.sum())}
    for cutoff in (100,133,150):
        early=rewards[:,:cutoff].sum(axis=1);late=rewards[:,cutoff:].sum(axis=1);assert np.array_equal(early+late,totals)
        covariance_share=float(np.cov(late,totals,ddof=1)[0,1]/variance);difference=corr(early[idx],totals[idx])-corr(late[idx],totals[idx])
        records.append({'cutoff':cutoff,'remaining_trials':200-cutoff,'prefix_vs_final':statistic(early,totals),'suffix_vs_final':statistic(late,totals),'prefix_vs_suffix':statistic(early,late),
            'paired_correlation_difference_prefix_minus_suffix':{'point':float(corr(early,totals)-corr(late,totals)),'ci95':np.quantile(difference,[.025,.975]).tolist()},
            'mean_prefix_points':float(early.mean()),'mean_suffix_points':float(late.mean()),'suffix_share_of_cohort_mean_net_score':float(late.mean()/totals.mean()),
            'suffix_covariance_share_of_total_variance':covariance_share,'prefix_covariance_share_of_total_variance':1-covariance_share})
    quarters=[{'first':j+1,'last':j+50,'mean_net_points':float(rewards[:,j:j+50].sum(axis=1).mean()),'vs_final':statistic(rewards[:,j:j+50].sum(axis=1),totals)} for j in range(0,200,50)]
    result=helper.seal({'source_manifest_sha256':m['sha256'],'source_histories_sha256':helper.sha(source/name),'script_sha256':helper.sha(Path(__file__)),'participants':len(ids),'seed':20261203,'bootstrap_draws':20000,'mean_final_score':float(totals.mean()),'segments':records,'equal_length_quarters':quarters,
        'individual':[{'participant':i,'final':float(totals[k]),'quarters':[float(rewards[k,j:j+50].sum()) for j in range(0,200,50)]} for k,i in enumerate(ids)],
        'limits':['Observed common60 runs only, no synthetic trajectories or new fitted actors. Exploratory whole-person bootstrap, unadjusted; not independent-population validation.',
            'S200=prefix+suffix: component-total correlations contain mechanical overlap and cannot identify causal importance, policy quality or success of a final decision.',
            'Prefixes and suffixes have different lengths except halves; equal50-trial quarters are separately reported. Net score shares and covariance variance shares are different quantities.',
            'One realised reward path per person combines choice quality, reward luck, changing probabilities, omissions and between-person differences; their causes are not separated here.']})
    helper.write(output/'summary.json',result)
    lines=['MAB SCORE TIMING, 3 DECEMBER 2026','Observed common60; additive200-trial score, no terminal multiplier.','',f"Mean final score:{totals.mean():.3f}",'cutoff | prefix-final r [95%] | suffix-final r [95%] | prefix-suffix r | suffix share of mean net score']
    for r in records:lines.append(' | '.join(str(x) for x in (r['cutoff'],r['prefix_vs_final'],r['suffix_vs_final'],r['prefix_vs_suffix']['pearson_r'],r['suffix_share_of_cohort_mean_net_score'])))
    lines.extend(['','EQUAL50-TRIAL QUARTERS',*[str(r) for r in quarters],'','INTERPRETATION',
        'The data do not establish late-segment dominance. Accumulated points remain part of the final score one-for-one. Equal-length first/final quarters have similar total-score correlations at the point estimates.',
        'The first-half/final-half correlation difference is uncertain. Longer prefixes mechanically contribute more observations; do not turn higher prefix-total r into a causal claim about early decisions.',
        'Cumulative score is a noisy indicator of current policy quality. Recent choice quality and expected future return are separate assessment targets, not reasons to discount earned points.',
        '',*result['limits']]);(output/'FINDINGS.txt').write_text('\n'.join(lines)+'\n')
    print('Saved read-only empirical score timing analysis.')
    for r in records:print(r['cutoff'],r['prefix_vs_final']['pearson_r'],r['suffix_vs_final']['pearson_r'],r['paired_correlation_difference_prefix_minus_suffix'])
    print('Quarter correlations',[(r['first'],r['vs_final']['pearson_r'],r['vs_final']['participant_bootstrap_ci95']) for r in quarters])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-dir',type=Path,default=SOURCE);p.add_argument('--output-dir',type=Path,default=OUTPUT);a=p.parse_args();analyze(a.source_dir.resolve(),a.output_dir.resolve())
