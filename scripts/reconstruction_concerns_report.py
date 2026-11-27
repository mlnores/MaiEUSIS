#!/usr/bin/env python3
"""Render the read-only reconstruction review from audited numeric outputs."""
import argparse
import csv
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import mean

import numpy as np
import plotly.graph_objects as go

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
COLORS=('#0072B2','#D55E00','#009E73','#A34892')


def build(root):
    root=Path(root).resolve();data=json.loads((root/'reconstruction_audit.json').read_text());tbs=json.loads((root/'tbs_workbook_audit.json').read_text())
    source_path=root/'source_contract_audit.json';source=json.loads(source_path.read_text()) if source_path.exists() else None
    source_section=''
    source_status='Original PsychoPy source has not been located; original pair randomisation and the logging-bug mechanism still need direct confirmation.'
    prior_status='The design prior π is 1/8 only if independent uniform pair draws are confirmed.'
    next_source='verify original task source'
    if source:
        assert source['verified'] and source['source_was_not_imported_or_executed']
        assert hashlib.sha256((root/source['source_snapshot']).read_bytes()).hexdigest()==source['source_sha256']
        source_status='The supplied PsychoPy source now confirms uniform pair draws with replacement and all gain/multiplier rules. Its logger does not explain the 138 historical missing-choice records; the collection version or downstream raw-log/import provenance remains to resolve.'
        prior_status='The supplied source justifies π = 1/8 for its uniform, with-replacement pair draws.'
        next_source='resolve the historical missing-choice version/provenance discrepancy'
        source_section=f'''<h2>Original task-source check</h2><p>The source supplied on 22 November was parsed without importing or running the experiment. Literal constants and control flow were inspected, and restricted arithmetic expressions were compared with the current TBS environment in {source['tbs']['controlled_arithmetic_cases_passed']:,} controlled boundary cases. All numerical checks passed. Source SHA-256: <code>{source['source_sha256']}</code>.</p>
<p><strong>TBS sampling is confirmed.</strong> The source uses <code>random.choice(options)</code> on every trial without removing pairs, and selects each block target using <code>random.choice(targets)</code>. All eight pairs and four target/multiplier combinations match the simulator. Wins add the chosen amount. CSV cumulative points are written before the final-trial multiplier is applied, confirming the workbook's use of pre-multiplier gains. No explicit seed or RNG state is recorded; actual historical sequences cannot be regenerated from the source alone.</p>
<p><strong>The missing-choice mechanism is not confirmed.</strong> The supplied version assigns <code>safe</code> or <code>risky</code> before sampling the win, writes that choice on both wins and losses, and uses <code>no_response</code> for timeouts. It has no branch that writes the 138 observed N/A choices. The historical records remain genuine missing choices, all with recorded no gain and without timeout. An earlier collection version or downstream processing may explain the difference; this source alone cannot identify which. They must not be recoded as missed responses or filled with guessed choices.</p>
<p><strong>MAB numerical rules match.</strong> Initial arm probabilities/rewards, 50 stable plus 150 volatile trials, pre-choice blue/red change probabilities 1/16 and 1/4, positive/neutral swaps, and −200 timeout scoring agree. Keyboard mappings differ for three arms; synthetic actors and imported histories use arm IDs, so that presentation difference does not explain the numerical score discrepancy. Task-rule agreement does not establish autonomous actor fidelity.</p>
<p><a href="source_contract_audit.json">Source contract audit</a> · <a href="{source['source_snapshot']}">Preserved supplied source</a>. The earlier numerical workbook audit retains its pre-source context; this source check supersedes its pending pair-sampling check. Historical logging provenance remains unresolved. The supplied file has no collection-version identifier establishing that it generated every historical CSV.</p>'''
    rows=list(csv.DictReader((root/'mab_individual_comparison.csv').open()));groups=[r for r in data['group_comparisons'] if r['scope']=='all' and r['profile']!='all']
    packed=np.load(root/'mab_unassisted_mc_scores.npz');scores=packed['scores'];ids=list(packed['participants'])
    assert ids==[r['participant'] for r in rows] and scores.shape==(62,data['monte_carlo_repetitions_per_actor'])
    for i,row in enumerate(rows):assert abs(float(scores[i].mean())-float(row['mc_mean']))<1e-9
    for group in groups:
        chosen=[r for r in rows if r['profile']==group['profile']]
        for csv_key,json_key in [('empirical_score','empirical_mean'),('pilot_A_mean','pilot_A_mean'),('mc_mean','mc_mean')]:
            assert abs(mean(float(r[csv_key]) for r in chosen)-group[json_key])<1e-9
    fragments=[];specs={};first=True
    def chart(fig,identifier):
        nonlocal first
        fig.update_layout(template='plotly_white',font=dict(family='Arial',size=13),margin=dict(l=80,r=30,t=85,b=100))
        specs[identifier]=json.loads(fig.to_json());content=fig.to_html(full_html=False,include_plotlyjs=first,div_id=identifier,config=dict(displaylogo=False,responsive=True,toImageButtonOptions=dict(format='svg',filename=identifier)))
        first=False;return '<div class="chart">'+content+'</div>'
    fig=go.Figure()
    for label,key,color in [('Empirical participants','empirical_mean','#687782'),('Completed pilot A · 3 repetitions','pilot_A_mean','#D55E00'),(f'Fresh model sensitivity · {data["monte_carlo_repetitions_per_actor"]:,} repetitions','mc_mean','#0072B2')]:
        fig.add_trace(go.Bar(x=[r['profile'] for r in groups],y=[r[key] for r in groups],name=label,marker_color=color,hovertemplate='%{x}<br>%{y:,.2f} points<extra>%{fullData.name}</extra>'))
    fig.update_layout(title='MAB group means under empirical and fresh-run conditions',barmode='group',height=500,yaxis=dict(title='Total reward points over 200 trials',rangemode='tozero'),legend=dict(orientation='h',y=-.18))
    bars=chart(fig,'mab-groups')
    fig=go.Figure()
    for g,color in zip(PROFILES,COLORS):
        chosen=[r for r in rows if r['profile']==g]
        fig.add_trace(go.Scatter(x=[float(r['empirical_score']) for r in chosen],y=[float(r['mc_mean']) for r in chosen],mode='markers',name=g,
            marker=dict(color=color,size=9),text=[r['source_id'] for r in chosen],hovertemplate='%{text}<br>Observed: %{x:,.0f}<br>Fresh model mean: %{y:,.2f}<extra>%{fullData.name}</extra>'))
    lo=min(min(float(r['empirical_score']),float(r['mc_mean'])) for r in rows)-300;hi=max(max(float(r['empirical_score']),float(r['mc_mean'])) for r in rows)+300
    fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',line=dict(color='#687782',dash='dot'),name='Equal scores',hoverinfo='skip'))
    fig.update_layout(title='Individual MAB score fidelity',height=580,xaxis=dict(title='Empirical total reward',range=[lo,hi]),yaxis=dict(title='Fresh model mean reward',range=[lo,hi]),legend=dict(orientation='h',y=-.18))
    scatter=chart(fig,'mab-individuals')
    low=scores[[i for i,r in enumerate(rows) if r['profile']=='Low-expression']].mean(axis=0)
    dual=scores[[i for i,r in enumerate(rows) if r['profile']=='Dual-regime']].mean(axis=0)
    gaps=(low-dual).reshape(-1,3).mean(axis=1)
    assert len(gaps)==data['independent_three_repeat_batches'] and abs(gaps.mean()-data['mean_low_minus_dual'])<1e-9
    fig=go.Figure(go.Histogram(x=gaps.tolist(),nbinsx=35,marker_color='#0072B2',name='Fresh three-repetition batches'))
    for x,label,color,y in [(data['empirical_low_minus_dual'],'Empirical group difference','#009E73',1.12),(8433.333333333334-7290,'Completed pilot A difference','#D55E00',1.05),(data['mean_low_minus_dual'],'Long-run model difference','#555555',.98)]:
        fig.add_vline(x=x,line_color=color,line_dash='dash');fig.add_annotation(x=x,y=y,yref='paper',text=label,showarrow=False,font=dict(color=color,size=11))
    fig.update_layout(title='Variation in the Low-expression minus Dual-regime score gap',height=450,xaxis_title='Group mean reward difference (points; positive = Low-expression higher)',yaxis_title='Independent batches of three repetitions')
    histogram=chart(fig,'mab-gap')
    def table(headers,records):
        return '<div class="table"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in records)+'</tbody></table></div>'
    numeric=table(['Original profile','Actors','Empirical mean','Pilot A mean (3)','Fresh model mean ('+str(data['monte_carlo_repetitions_per_actor'])+')'],[[r['profile'],r['actors'],f"{r['empirical_mean']:,.2f}",f"{r['pilot_A_mean']:,.2f}",f"{r['mc_mean']:,.2f}"] for r in groups])
    statuses=table(['Workbook status','Trials','Share'],[[k,n,f'{100*n/11904:.2f}%'] for k,n in tbs['status_counts'].items()])
    mc=data['monte_carlo_repetitions_per_actor'];total=data['monte_carlo_sessions']
    text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Empirical reconstruction review · 22 November 2026</title><style>
body{{font:16px/1.55 Arial,sans-serif;color:#172d3b;max-width:1200px;margin:auto;padding:28px}}h1{{font-size:32px}}h2{{margin-top:40px}}.chart,.table{{overflow-x:auto}}.plotly-graph-div{{min-width:820px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #d9e2e8;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf3f6}}code{{white-space:pre-wrap}}a{{color:#145a86}}
</style><h1>Empirical reconstruction review</h1><p>22 November 2026. Read-only source review and new unassisted numerical sensitivity checks. Existing actors, workbook, completed pilots and assistance mechanisms are unchanged.</p>
<h2>MAB: what the discrepancy means</h2><p>The empirical and pilot figures use the same original profile memberships, raw total reward units and 200-trial task length. Both quoted empirical means reproduce from the supplied trial data. The pilot means average three fresh unassisted runs per actor; they do not replay the observed choices or realised environment. This is not a profile-label or score-unit mix-up.</p>{numeric}{bars}
<p>The supplied MAB dual-rate RW parameters, reward/100 scaling, initial values and update convention are retained. Previous import checks reproduce original fitted states and likelihoods. This verifies the fitted conditional choice calculation, not autonomous score fidelity. New feedback changes subsequent values and choices. Historical realised volatility states and counterfactual rewards are unavailable, so the exact contributions of the old environment, outcome luck and model misspecification cannot be decomposed from these files.</p>
<p>The new sensitivity calculation runs {mc:,} fresh 200-trial unassisted sessions per actor ({total:,} sessions total), using independent PCG64 draws and the current generator. The vector implementation matches the existing serial environment and empirical RW adapter on nine sessions / 1,800 trials under identical supplied uniforms. It does not refit actors or reproduce the pilot's keyed random streams. Monte Carlo uncertainty in an expected group mean is distinct from variation in a newly generated group sample; neither includes uncertainty in fitted parameters.</p>
<p>The empirical Low-expression minus Dual-regime difference is −2,070 points. Its long-run model expectation is {data['mean_low_minus_dual']:,.2f} points. The model thus attenuates the observed group separation substantially, while preserving the direction in expectation. Among {len(gaps)} independent three-repetition batches, {100*data['three_repeat_fraction_low_above_dual']:.1f}% reverse that direction; {100*data['three_repeat_fraction_gap_at_least_pilot']:.1f}% reach or exceed the completed pilot's positive gap. These are conditional simulation frequencies, not inferential p-values or evidence identifying the true historical process.</p>{histogram}
<p>Overall group agreement can hide individual and subgroup errors. The empirical-versus-model individual mean score correlation is {data['individual_empirical_vs_MC_correlation']:.3f}; correlation alone is not calibration or a validation pass. The accompanying behavioural table compares empirical measures with the existing ten-run baseline check. For example, empirical mean switch rates distinguish Dual-regime and Low-expression much more strongly than that simulation does. These diagnostics need to be treated as limits on compensation claims.</p>{scatter}
{source_section}
<h2>TBS: reconstruction audit</h2><p>All 11,904 distinct workbook trial keys join the original TBS records and canonical observations exactly. Six source fields per trial, all eight design pairs, candidate sets, identified amounts/probabilities, status counts, MAP summaries and outcome-only weights pass the independent checks. The eight pairs match the current runtime and the supplied thesis task table. {source_status}</p>{statuses}
<p>Positive observed gains constrain 7,428 trials (62.40%): 5,840 unique pairs and 1,588 two-pair cases. The source validates all 138 unknown-choice trials as observed no-gain outcomes; they are not missed responses. The 171 missed responses remain separate. Known-choice safe choices account for {100*tbs['safe_share_known_choices']:.2f}% of choices, but {100*tbs['safe_share_identified_trials']:.2f}% of uniquely identified trials: complete-case fitting would select a different subset.</p>
<p>Cached weights reproduce the stated outcome-only calculation within {tbs['posterior_max_absolute_rounding_difference']:.3g}; their sums differ from one by at most {tbs['posterior_max_normalisation_error']:.3g} because of six-decimal rounding. This is a presentation precision issue, not extra pair information. The MAP pair is not a recovered observation, especially on unresolved trials.</p>
<h2>How inferred pairs can improve the model</h2><p>A candidate model can keep pair identity latent and use gains as constraints. For observed choice a, gain g, public pre-trial state s and prior history H:</p>
<p><code>L_t(θ) = Σ_k π(k | H_t) P_θ(a_t | s_t, k, H_t) P(g_t | a_t, k)</code></p>
<p>{prior_status} Positive gains assign zero likelihood to incompatible pairs; zero gains retain all compatible failure possibilities. The pair posterior during fitting depends on the candidate choice policy as well as the observed gain. The workbook correctly states that its current weights omit this choice-policy factor. Do not fit on MAP-imputed pairs, duplicate trials as observations or restrict fitting to uniquely identified successes.</p>
<p>For known-choice trials, exact outcome-only weights w₀(k) proportional to π(k)P(g|a,k) can be reused as base weights inside log[Σₖ w₀(k)Pθ(a|s,k,H)], up to an evidence normaliser that is constant in θ. This is not Σₖ w₀(k)log[Pθ(a|s,k,H)]. Fitted pair responsibilities are proportional to w₀(k)Pθ(a|s,k,H), so they change with the choice model. Recompute exact weights from the design rather than the rounded cached columns, and retain the evidence normaliser when reporting absolute joint predictive probabilities.</p>
<p>For a known response with missing choice, sum over both actions as well as pairs if the missingness assumptions justify it. Omission trials need their own treatment; they are not safe/risky no-gain decisions. If past-choice features become latent, their uncertainty must also propagate or a simpler known-history specification must be used. For prospective held-out choice prediction, do not condition on that trial's later gain or an outcome-inferred pair. Joint choice/gain scoring can use both only when explicitly labelled as that different prediction target.</p>
<p>A first candidate could extend the state/feedback logistic model with pair-specific expected-gain contrasts and a final-trial attainment contrast, with regularisation or partial pooling. Compare a small prespecified model set against the current offer-marginal and frequency baselines, using training-only fits, chronological held-out prediction, probability calibration, parameter recovery and fresh behavioural checks. Missing-data marginalisation is a method, not a guarantee of identification or improvement. See <a href="https://mc-stan.org/docs/stan-users-guide/latent-discrete.html">Stan's primary documentation on marginalising discrete latent variables</a>.</p>
<h2>Implications for personalised assistance</h2><p>The previous assisted results remain valid conditional results for those frozen actors and response assumptions. They do not yet establish compensation for the empirical profiles' strengths and limitations. Preserve separate task-native outcomes, individual gains/losses, prompt counts and uncertainty. TBS generic direct support currently has higher attainment than personalised direct support; this motivates a controlled content/needs-targeting test, not a claim that additional prompts or a particular profile rule must help.</p>
<p>Next priorities: {next_source}; agree an individual/profile baseline-fidelity specification; fit and validate a small latent-pair TBS candidate; then freeze the revised actors before a fresh assistance comparison. Irena's proposed individual/profile comparisons, intervention hypotheses and evaluation criteria directly support that work. No existing actor should be tuned merely to force its group's thesis mean. Previously examined evaluation actors are not new independent confirmation of a revised policy.</p>
<h2>Files and reproducibility</h2><p><a href="reconstruction_audit.json">MAB audit and provenance</a> · <a href="tbs_workbook_audit.json">TBS workbook audit</a> · <a href="mab_individual_comparison.csv">Individual MAB comparison</a> · <a href="mab_group_comparison.csv">All cohort scopes</a> · <a href="mab_behaviour_comparison.csv">Behavioural checks</a> · <a href="tbs_trial_audit.csv">Per-trial TBS audit</a></p>
<p>Source workbook and imported datasets are read only. The source task descriptions and workbook notes are treated as data to assess, never executable instructions. Generated checks and sensitivity runs are separate from frozen inputs.</p></html>'''
    (root/'reconstruction_review.html').write_text(text)
    (root/'review_charts.json').write_text(json.dumps(specs,indent=2)+'\n')
    result=dict(verified=True,report_sha256=hashlib.sha256((root/'reconstruction_review.html').read_bytes()).hexdigest(),figures=3,individual_points=62,group_means_checked=12,three_repeat_batches_checked=len(gaps),
        supplied_psychopy_source_checked=bool(source),historical_missing_choice_logging_explained=False if source else None,
        scope='Plot source arrays and group means checked against audited CSVs and stored independent-run scores. No native browser visual/timing QA.')
    (root/'review_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);build(p.parse_args().directory)
