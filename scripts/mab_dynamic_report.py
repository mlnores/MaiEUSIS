#!/usr/bin/env python3
"""Render the audited MAB reconstruction analysis as offline HTML/vector PDF.

The existing report's plotting helper supplies matching Plotly/PGFPlots charts.
No received data or previous report is changed.
"""
import argparse
import collections
import hashlib
import html
import json
import math
import shutil
import statistics as st
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from needs_60_report import Figures, compile_report, latex_table, table, tex, num

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
COLORS=('#0072B2','#D55E00','#009E73','#A34892')
SHORT=('MAB spec.','TBS spec.','Dual-regime','Low expr.')
SCORE='MAB_FinalAccumulatedPoints'
SWITCH='MAB_SwitchRate_Overall'


class Charts(Figures):
    def ci(self,identifier,title,labels,rows,ylabel,reference=None):
        self.add(identifier,title,'Candidate model',ylabel,'scatter',series=[dict(name='Mean paired change' if reference is None else 'Fixed-cohort gap',x=list(range(len(rows))),y=[r['mean'] for r in rows],color='#0072B2',text=labels)],zero=True,
                 reference=reference,reference_label='Recorded gap +2,070' if reference is not None else '',pdf_height_cm=7.4)
        s=self.specs[identifier];s['category_labels']=labels;s['ci_rows']=rows
        fig=self.plots[identifier]
        fig.update_traces(error_y=dict(type='data',symmetric=False,array=[r['hi']-r['mean'] for r in rows],arrayminus=[r['mean']-r['lo'] for r in rows]))
        fig.update_xaxes(tickvals=list(range(len(rows))),ticktext=labels)
        if reference is not None:
            fig.update_yaxes(range=[min(0,min(r['lo'] for r in rows))-.05*reference,1.1*reference])

    def pgf(self,s):
        source=super().pgf(s)
        if 'ci_rows' in s:
            labels=s['category_labels']
            opts='xtick={'+','.join(map(str,range(len(labels))))+'},xticklabels={'+','.join('{'+tex(x)+'}' for x in labels)+'},'
            if s.get('reference') is not None:
                opts+='ymin=-100,ymax=2300,'
            source=source.replace(r'\begin{axis}[',r'\begin{axis}['+opts)
            coords=' '.join(f'({i},{r["mean"]:.12g}) += (0,{r["hi"]-r["mean"]:.12g}) -= (0,{r["mean"]-r["lo"]:.12g})' for i,r in enumerate(s['ci_rows']))
            errorplot=r'\addplot+[only marks,mark=*,mark size=1.8pt,color=c0,forget plot,error bars/.cd,y dir=both,y explicit] coordinates {'+coords+'};'
            source=source.replace(r'\end{axis}',errorplot+'\n'+r'\end{axis}')
        return source


def build(root):
    d=json.loads((root/'data/analysis.json').read_text());a=json.loads((root/'audit/audit.json').read_text())
    assert a['verified'] and d['manifest_sha256']==a['manifest_sha256']
    variants=d['configuration']['variants'];figs=Charts(root)
    def pg(v,metric='per_trial_joint_nll',profile='all',split='all'):
        return next(r for r in d['prediction_groups'] if (r['variant'],r['metric'],r['profile'],r['split'])==(v,metric,profile,split))
    def fi(v,metric=SCORE,profile='all'):
        return next(r for r in d['fidelity'] if (r['variant'],r['metric'],r['profile'])==(v,metric,profile))
    def si(v,metric):
        return [r for r in d['simulation_individual'] if r['variant']==v and r['metric']==metric]
    gaps={r['variant']:r for r in d['profile_gaps']}
    figs.ci('prediction-joint','Held-out joint prediction improves with H and O',variants,[pg(v) for v in variants],'NLL change from M0 per trial; lower is better')
    components=[]
    for key,label,color in [('choice_nll','Choice','#0072B2'),('rt_nll','Recorded response time','#009E73'),('omission_nll','Response status','#D55E00')]:
        vals=[]
        for v in variants:
            rows=[r for r in d['prediction_individual'] if r['variant']==v]
            base={r['participant']:r for r in d['prediction_individual'] if r['variant']=='M0'}
            vals.append(st.mean((r[key]-base[r['participant']][key])/r['counts']['trials'] for r in rows))
        components.append(dict(name=label,values=vals,color=color))
    figs.add('prediction-components','Decomposing the joint predictive change','Candidate model','Contribution to NLL change per trial','bar',labels=variants,series=components,zero=True,pdf_height_cm=7.0)
    figs.add('prediction-profiles','History terms help prediction across all four profiles','Candidate model','Historical profile','heatmap',labels=variants,rows=[p+' (n='+str(d['profile_counts'][p])+')' for p in PROFILES],
             z=[[-pg(v,profile=p)['mean'] for v in variants] for p in PROFILES],digits=3,unit='NLL improvement',pdf_height_cm=6.3)
    winners=collections.Counter()
    for r in d['winners']:
        if r['metric']=='per_trial_joint_nll':winners[r['winner']]+=r['weight']
    figs.add('prediction-winners','The lowest-loss model differs between individuals','Candidate model','People with best held-out joint prediction','bar',labels=variants,series=[dict(name='Best per-person model',values=[winners[v] for v in variants],color='#607D8B')],pdf_height_cm=6.5)
    figs.add('score-groups','Fresh unassisted scores still compress group differences','Recorded session / candidate model','Mean MAB reward points','bar',labels=['Human',*variants],
             series=[dict(name=p,color=c,values=[fi('M0',profile=p)['observed_mean']]+[fi(v,profile=p)['simulated_mean'] for v in variants]) for p,c in zip(PROFILES,COLORS)],pdf_height_cm=7.1)
    figs.ci('score-gap','The Dual-regime minus Low-expression gap is only partly restored',variants,[dict(mean=gaps[v]['gap'],lo=gaps[v]['mc_lo'],hi=gaps[v]['mc_hi']) for v in variants],'MAB score gap; bars show Monte Carlo error only',reference=2070)
    def scatter(identifier,variant,metric,title,xlabel,ylabel):
        series=[]
        for p,c in zip(PROFILES,COLORS):
            rows=[r for r in si(variant,metric) if r['profile']==p]
            series.append(dict(name=p,color=c,x=[r['observed'] for r in rows],y=[r['simulated'] for r in rows],text=[r['participant'].replace('reconstructed_','') for r in rows]))
        lower=min(x for s in series for x in s['x']+s['y']);upper=max(x for s in series for x in s['x']+s['y'])
        series.append(dict(name='Exact agreement',color='#697580',x=[lower,upper],y=[lower,upper],mode='lines',dash='dash'))
        figs.add(identifier,title,xlabel,ylabel,'scatter',series=series,pdf_height_cm=7.1)
    scatter('score-individual-M0','M0',SCORE,'M0: individual scores remain imperfectly reconstructed','Recorded human score','Mean fresh simulated score')
    scatter('score-individual-OH','OH',SCORE,'OH: improved prediction does not imply exact score reconstruction','Recorded human score','Mean fresh simulated score')
    scatter('switch-individual-M0','M0',SWITCH,'M0 compresses individual differences in switching','Recorded switch rate','Mean fresh simulated switch rate')
    scatter('switch-individual-H','H',SWITCH,'H closely reproduces individual switching tendencies','Recorded switch rate','Mean fresh simulated switch rate')
    bmetrics=[(SWITCH,'Switching'),('MAB_PostPositiveStayRate_Overall','Stay after positive outcome'),('MAB_PostNonPositiveSwitchRate_Overall','Switch after nonpositive outcome'),('mean_choice_run_length','Choice run length'),('MAB_ExplorationRate_Stable','RW exploration, trials 1-50'),('MAB_ExplorationRate_Volatile','RW exploration, trials 51-200')]
    figs.add('behaviour-error-reduction','History terms repair repetition and feedback-contingent behaviour','Candidate model','Diagnostic metric','heatmap',labels=variants,rows=[label for _,label in bmetrics],
             z=[[100*(1-fi(v,metric)['mae']/fi('M0',metric)['mae']) for v in variants] for metric,_ in bmetrics],digits=1,unit='MAE reduction (%)',pdf_height_cm=8.3)
    for name,field,title,ylabel in [('response-state','state1_prior','OH: lapse-prone state probability decreases through the task','Mean pre-choice state-1 probability'),('observed-rt','person_weighted_mean_rt_ms','Recorded response times also decrease through the task','Mean recorded RT in milliseconds')]:
        tabledata=d['response_state_blocks'] if name=='response-state' else d['observed_time_blocks']
        series=[]
        for p,c in zip(PROFILES,COLORS):
            rows=[r for r in tabledata if r['profile']==p and (name!='response-state' or r['variant']=='OH')]
            series.append(dict(name=p,color=c,x=[r['start']+24.5 for r in rows],y=[r[field] for r in rows],mode='lines+markers'))
        figs.add(name,title,'Midpoint of 50-trial window',ylabel,'scatter',series=series,pdf_height_cm=6.8)
    confusion=[[100*d['confusion'][g][v]/32 for v in variants] for g in variants]
    figs.add('recovery-confusion','Conditional recovery is weak at identifying the exact model','Selected lowest-loss model','Generating model','heatmap',labels=variants,rows=variants,z=confusion,diverging=False,zmin=0,zmax=100,digits=1,unit='% of 32 cases',pdf_height_cm=9.5)
    figs.add('recovery-mechanisms','Can a mechanism be distinguished from its absence?','Mechanism','Selected as present (%)','bar',labels=['S','O','H'],
             series=[dict(name=label,color=color,values=[100*next(r['selected_present_fraction'] for r in d['recovery_mechanisms'] if r['mechanism']==m and r['true_present']==present) for m in 'SOH']) for present,label,color in [(True,'When actually present','#0072B2'),(False,'When actually absent','#D55E00')]],pdf_height_cm=6.7)
    for key,label in [('adaptation_gain','S: adaptive-learning coefficient'),('repetition','H: reward-independent repetition coefficient')]:
        rows=[r for r in d['recovery_parameters'] if r['parameter']==key]
        ss=[]
        for identity,c in zip(d['configuration']['recovery_participants'],COLORS):
            rr=[r for r in rows if r['participant']==identity]
            ss.append(dict(name=identity.replace('reconstructed_',''),color=c,x=[r['true'] for r in rr],y=[r['recovered'] for r in rr],text=[r['generator']+' / repeat '+str(r['repeat']) for r in rr]))
        lower=min(x for s in ss for x in s['x']+s['y']);upper=max(x for s in ss for x in s['x']+s['y'])
        ss.append(dict(name='Exact recovery',color='#697580',x=[lower,upper],y=[lower,upper],mode='lines',dash='dash'))
        figs.add('parameter-'+key,label,'Generating fitted coefficient','Recovered coefficient','scatter',series=ss,pdf_height_cm=6.7)
    people=sorted({r['participant'] for r in d['prediction_individual']},key=lambda i:(PROFILES.index(next(r['profile'] for r in d['prediction_individual'] if r['participant']==i)),i))
    index={(r['participant'],r['variant']):r for r in d['prediction_individual']}
    figs.add('prediction-individual','Every participant: joint predictive improvement over M0','Candidate model','Participant and historical profile','heatmap',labels=variants,
             rows=[i.replace('reconstructed_','')+' / '+SHORT[PROFILES.index(index[(i,'M0')]['profile'])] for i in people],
             z=[[-index[(i,v)]['per_trial_joint_nll_minus_M0'] for v in variants] for i in people],cell_text=False,unit='NLL improvement',height=1600,pdf_height_cm=21)
    figs.save()
    sections=[]
    def section(identifier,title,paragraphs,figures=(),tables=(),notes=()):
        sections.append(dict(id=identifier,title=title,paragraphs=paragraphs,figures=list(figures),tables=list(tables),notes=list(notes)))
    leaderboard=[]
    for v in variants:
        leaderboard.append([v,num(pg(v)['absolute_mean'],3),num(pg(v,'mean_choice_nll')['absolute_mean'],3),num(100*fi(v,SWITCH)['mae'],2),num(fi(v)['mae'],0),num(gaps[v]['gap'],0)])
    section('findings','What this pilot establishes',[
        f'Choice history is the clearest useful addition. H separates reward-independent repetition, reward-modulated repetition and count-based exploration from learned reward value. Held-out choice loss falls from 1.577 to 1.431 nats per choice, and switching-rate error falls from {num(100*fi("M0",SWITCH)["mae"],2)} to {num(100*fi("H",SWITCH)["mae"],2)} percentage points. These are improvements in reconstructing recorded behaviour, not gains caused by AI assistance.',
        'OH has the lowest mean joint loss across all 60 people (2.173 versus 2.374 for M0), improving on M0 for 52 people. Most of its additional benefit over H comes from modelling response times, not better choice prediction. The complete SOH model is not a clear overall winner.',
        'The original score concern is only partly resolved. The recorded Dual-regime minus Low-expression gap is +2,070 points. New simulations yield +149 for M0, +637 for H and +467 for OH. All eight average gaps have the recorded direction, but retain only 7-31% of its magnitude. No mechanism or profile ranking was imposed as a fitting target.',
        'Exact model recovery succeeds in 66 of 256 synthetic cases (25.8%). S is especially hard to distinguish from its absence. The results support further work with H and a cautious OH sensitivity comparison; they do not justify interpreting every fitted coefficient as a recovered human strategy or promoting a new actor automatically.'
    ],tables=[(['Model','Joint NLL','Choice NLL','Switch MAE pp','Score MAE','Dual-Low gap'],leaderboard)],notes=['Lower NLL and MAE are better. Score MAE compares an actor\'s 256-run mean with one recorded session; it is not pure parameter error. Model names are reconstruction candidates, not assistance conditions A/C/D/E/F.'])
    modelrows=[['M0','Dual-rate reward learning; shared observation interface'],['S','Learning rates vary with persistent prediction errors'],['O','Persistent lapse-prone response state; coupled choices, omissions and RT'],['H','Repetition, reward-dependent repetition, count-based exploration'],['SO / SH / OH','Pairwise combinations'],['SOH','All three additions']]
    section('design','Design and information boundaries',[
        'The common cohort contains 60 people: 20 MAB-specialised, 23 TBS-specialised, 10 Dual-regime and seven Low-expression. E002 and E003 remain excluded. Each supplies 200 original MAB trials, giving 12,000 trials, 82 omissions and 11,196 recorded response times. Profile labels are used only for reporting, not for fitting, priors or the score objective.',
        'Training fits use trials 1-150. Chronological evaluation uses trials 151-200: 3,000 trials, 2,995 eligible choices, five omissions and 2,838 recorded response times. Earlier test feedback and recorded RT can update the next prediction; the current response time and future outcomes cannot enter a pre-choice prediction. Separate full-history fits support reconstruction and fresh simulations.',
        'All eight candidates use the same response-status, conditional-choice and recorded-RT observation interface, partially pooled MAP fitting, three starts and a frozen coordinate-update budget. M0 reduces to the earlier RW choice/value rule at identical parameters. It is newly fitted under a different joint objective and pooling scheme; it is not the unchanged legacy actor.',
        'Each candidate generates 256 fresh sessions per person (122,880 sessions and 24,576,000 trials in total) with common keyed random streams across models. Simulations condition on full-data point estimates and each person\'s recorded-RT availability mask. They do not propagate parameter uncertainty. No AI assistance or TBS model is tested in this run.',
        'The historical development/evaluation split is 16/44 people. Even evaluation participants contribute their first 150 trials and share prefix-estimated population parameters. Their final 50 trials are held out chronologically; this is not independent validation on unseen people. The cohort was already examined during earlier work.'
    ],tables=[(['Candidate','Meaning'],modelrows)],notes=['S is a persistent-surprise heuristic rather than a general strategy-switching model. O is a statistical lapse-prone state, not a diagnosis of attention. H represents behavioural influences, not verified subjective motives.'])
    section('prediction','Prediction on the final 50 trials',[
        'OH versus M0 changes joint loss by -0.2009 nats per trial (paired descriptive 95% bootstrap interval -0.2584 to -0.1456). H changes it by -0.1469 (-0.1980 to -0.0995). S alone gives +0.0017 (-0.0045 to +0.0084), providing no convincing mean predictive gain in this comparison.',
        'The joint loss is decomposed on the same per-trial denominator below. OH versus H adds -0.0541 joint NLL per trial, but only -0.0018 choice NLL per eligible choice (interval -0.0134 to +0.0098). The joint advantage therefore mainly concerns the timing/response observation model. Joint scores depend on the chosen RT likelihood and time units.'
    ],figures=['prediction-joint','prediction-components'],notes=['Error bars: 20,000 paired resamples of the 60 existing people, conditional on all fitted parameters. Population parameters are not refitted. Intervals are descriptive, unadjusted for multiple comparisons, and do not imply external generalisation. RT density uses seconds and can have negative NLL.'])
    section('heterogeneity','Predictive effects vary between people',[
        'H, OH and SOH improve mean joint prediction in every historical profile. The OH improvement over M0 is largest for MAB-specialised (-0.337 nats/trial), followed by TBS-specialised (-0.154), Dual-regime (-0.110) and Low-expression (-0.096). These uneven group effects do not establish four distinct cognitive mechanisms or a profile-based allocation rule.',
        'OH is the lowest-loss candidate for 22 people, SOH for 13, SH for eight, SO for seven, H for six, O for three and S for one. Post-hoc best-model counts are descriptive and optimistic. In the 44-person historical evaluation subset, SOH narrowly has the best mean joint loss (2.217 versus OH 2.219); the all-person ranking is not universal.'
    ],figures=['prediction-profiles','prediction-winners'],notes=['Positive heatmap values mean lower NLL than M0. Exact actor-level losses and development/evaluation summaries are supplied as CSV files.'])
    section('score-gap','The MAB score reversal: partial repair, not resolution',[
        'Observed mean scores are 8,985 for MAB-specialised, 7,143.48 for TBS-specialised, 8,470 for Dual-regime and 6,400 for Low-expression. The Dual-regime-above-Low-expression ordering is recovered in the fresh mean under every candidate, but Low-expression is still overestimated and the Dual-regime advantage is compressed. The complete four-group ordering is not reproduced by every model: H still places Low-expression slightly above TBS-specialised, whereas OH and SOH reproduce their observed order.',
        'H preserves 30.8% of the observed +2,070-point Dual-Low gap; OH preserves 22.6%, versus 7.2% for M0. The larger H gap comes partly from lowering the Low-expression mean (7,539 versus M0 7,967); it does not reproduce the observed Low-expression mean of 6,400. Matching the sign is weaker evidence than matching individuals and behaviour.',
        'These simulations contain no assistance. The baseline discrepancy therefore remains a reconstruction and fresh-outcome issue; it cannot be caused by different responses to AI support. Future assisted runs may legitimately reverse profile rankings, but their improvement and interference must be measured relative to credible, matched unassisted actors.'
    ],figures=['score-groups','score-gap'],notes=['Gap error bars quantify only finite Monte Carlo error in the fixed fitted cohort (256 repetitions; +/-1.96 MC standard errors). They do not quantify uncertainty in the empirical gap, the fitted parameters or a population effect. The empirical line is a descriptive reference, not a target enforced by fitting.'])
    section('score-individuals','Individual score reconstruction remains limited',[
        'For OH, the correlation between recorded and mean simulated individual scores is 0.593, versus 0.527 for M0. OH reduces score RMSE from 2,205 to 2,143 points but increases score MAE from 1,685 to 1,711. The complete SOH model has MAE 1,761. Better joint prediction does not yield a general improvement in score fidelity.',
        'The recorded scores fall inside their actor-specific 2.5-97.5% simulated score ranges for 58/60 people in both M0 and OH. Those ranges are broad conditional distributions of new sessions from full-data fits, not a held-out calibration test. High inclusion can coexist with badly compressed group differences and substantial individual errors.'
    ],figures=['score-individual-M0','score-individual-OH'],notes=['Each point is one person; dashed line denotes exact agreement. A recorded human score comes from one outcome sequence, whereas each plotted simulated score averages 256 fresh sequences. Discrepancy includes outcome variability as well as model mismatch.'])
    section('switching','The strongest improvement: repeating and switching',[
        f'M0 tends to compress differences between people\'s switch rates. H directly represents persistence or alternation independently of learned value, a modulation by the previous reward, and attraction to or avoidance of less-sampled options. Its mean absolute switching-rate error is {num(100*fi("H",SWITCH)["mae"],2)} percentage points, versus {num(100*fi("M0",SWITCH)["mae"],2)} for M0: a {num(100*(1-fi("H",SWITCH)["mae"]/fi("M0",SWITCH)["mae"]),1)}% reduction.',
        'This is more informative than repairing a score ranking alone: it reproduces an observed behavioural distinction across individuals. However, the full-data fits and behavioural checks reuse the same people. The supporting out-of-time choice prediction improvement matters; external validation remains outstanding. The coefficients do not tell us why a person chose to persist or switch.'
    ],figures=['switch-individual-M0','switch-individual-H'],notes=['Rates lie between zero and one. The switch-rate diagnostic requires adjacent valid trials; the feedback-contingency diagnostics on the next page follow the original retained-response convention, which may bridge omissions. No diagnostic definition was changed for a better result.'])
    brow=[]
    for v in variants:
        brow.append([v,num(100*fi(v,SWITCH)['mae'],2),num(100*fi(v,'MAB_PostPositiveStayRate_Overall')['mae'],2),num(100*fi(v,'MAB_PostNonPositiveSwitchRate_Overall')['mae'],2),num(fi(v,'mean_choice_run_length')['mae'],3)])
    section('behaviour','Behavioural fidelity beyond the final score',[
        f'H also reduces mean absolute error for staying after positive outcomes from {num(100*fi("M0","MAB_PostPositiveStayRate_Overall")["mae"],2)} to {num(100*fi("H","MAB_PostPositiveStayRate_Overall")["mae"],2)} percentage points, and for switching after nonpositive outcomes from {num(100*fi("M0","MAB_PostNonPositiveSwitchRate_Overall")["mae"],2)} to {num(100*fi("H","MAB_PostNonPositiveSwitchRate_Overall")["mae"],2)} points. Mean choice-run-length error falls from 0.677 to 0.101 trials. The combined OH model improves these over M0 too, but less than H.',
        'Improvements are smaller for the exploration diagnostics, and adding S does not consistently help. Exploration here means choosing below the maximum value reconstructed by the original RW diagnostic, using its supplied parameters for every candidate. It is a model-based descriptor, not a direct measure of the participant\'s intention or true uncertainty.'
    ],figures=['behaviour-error-reduction'],tables=[(['Model','Switch MAE pp','Stay+ MAE pp','Switch<=0 MAE pp','Run MAE'],brow)],notes=['Heatmap: percentage reduction in individual mean absolute error relative to M0; negative values indicate worse reconstruction. Rows have different original units, so absolute errors should be read from the downloadable tables.'])
    section('response-states','A time-varying state is not yet an attention explanation',[
        'O couples a persistent lapse-prone state to choices, omission probability and recorded RT. It improves joint prediction mostly through the observation model. In full OH fits the state\'s population RT shift is +0.790 log seconds, with about 49.5% uniform-choice mixing in state 1. The state-onset time coefficient is negative (-3.454), and the filtered pre-choice state-1 probability decreases across the session.',
        'The original data also show an early-to-late reduction in recorded RT (trial-weighted means 1,652 ms in trials 1-50 and 1,003 ms in trials 151-200) and omissions (54 versus five). This is compatible with several processes, including familiarisation, changing decision difficulty or engagement. It does not establish fatigue or an attention deficit; these observational alternatives are not separated by the current model.'
    ],figures=['response-state','observed-rt'],notes=['State curves use full-data fitted parameters and filtering of past observations, without future-state smoothing. They are retrospective reconstruction diagnostics, not held-out trajectories. RT plot weights each person equally within each 50-trial block; the quoted overall RT values weight recorded trials.'])
    recrows=[]
    for m in 'SOH':
        recrows.append([m,*[num(100*next(r['selected_present_fraction'] for r in d['recovery_mechanisms'] if r['mechanism']==m and r['true_present']==present),1)+'%' for present in (True,False)]])
    section('recovery','Conditional model recovery cautions against overinterpretation',[
        'For four development fixtures (one per profile), eight datasets per generating candidate were refitted with all eight candidates. Final-50-trial joint prediction selected the model. The correct exact candidate is selected in 66/256 cases (25.8%); each confusion row represents 32 generated datasets. Recovery is conditional on candidate-specific population parameters and priors fixed from the real training fits.',
        'S is selected almost equally often when present (50.8%) and absent (50.0%): the design does not reliably identify this addition. H is selected in 94.5% of H-generated cases, but also in 35.9% without H. O likewise has an 83.6% true-positive rate and a 43.8% false-positive rate. Useful predictive mechanisms are not necessarily cleanly identifiable cognitive explanations.'
    ],figures=['recovery-confusion'],tables=[(['Mechanism','Selected when present','Selected when absent'],recrows)],notes=['Exact recovery is 12.5% under a uniform eight-way selection rule, but that is not a formal significance test or an adequate scientific validation threshold. Four fixed people and conditional hyperparameters limit generalisation.'])
    section('parameters','Parameter recovery is also uneven',[
        'When refitting the known generating family, the reward-independent repetition coefficient is relatively well recovered (Pearson r=0.969; MAE 0.193), as is reward-modulated repetition (r=0.921; MAE 0.227). The adaptive-learning coefficient is weaker (r=0.523; MAE 0.716) and is biased downward on average by 0.679 coefficient units.',
        'The state recovery-transition parameter has r=0.068 and the onset parameter r=0.333. A synthetic state model may predict well while its transition parameters remain poorly recovered. The plots reuse four fixtures across candidate families and repetitions; their points are not independent human participants. Correlation is not unbiased calibration or proof of individual parameter identification.'
    ],figures=['parameter-adaptation_gain','parameter-repetition'],notes=['All parameter errors are on the stored transformed coefficient scales (logits, logs or additive logit terms). They should not be compared numerically as if their units were identical. Full per-parameter bias, MAE, RMSE and correlations are supplied in CSV.'])
    reversals=[[v,num(gaps[v]['gap'],1),str(gaps[v]['three_session_batch_reversal_count'])+'/85',num(100*gaps[v]['three_session_batch_reversal_count']/85,1)+'%'] for v in variants]
    section('reversal-interpretation','What remains of the original reversal concern?',[
        'A small positive expected gap still permits a reversed ranking in a short pilot. Grouping the first 255 fresh repetitions into 85 nonoverlapping batches of three sessions per person provides a descriptive check. These are conditional simulation frequencies; they are not p-values, parameter uncertainty or repeated empirical cohorts. The last repetition is unused for this batching calculation.',
        'The previous common-60 fidelity report found a legacy expected gap of about +136 points from 1,536 repetitions. The newly fitted M0 yields +149 from 256 repetitions, so the same compression remains under the new fitting interface. That cross-run context is not a matched mechanism comparison: objective, pooling, seeds and simulation counts differ.',
        'The new H terms make a partial behavioural and score-gap repair, but do not explain the entire empirical separation. A lower fresh-run mean than one recorded human score does not alone identify missing cognition: historical reward realisations, task assumptions, parameter estimation and incomplete behavioural mechanisms can all contribute. Forcing profile scores or excluding inconvenient participants would not resolve that uncertainty.'
    ],tables=[(['Model','Expected Dual-Low gap','Reversed three-session batches','Frequency'],reversals)],notes=['The earlier report and its frozen results remain unchanged. All within-run candidate comparisons use this new frozen run. A reversal after assistance can still be a legitimate treatment interaction, assessed separately in a future matched experiment.'])
    section('next','Recommended next steps and limits on assistance claims',[
        'Treat H as the primary candidate for the next integration study, with OH as a predeclared sensitivity actor when response timing and response-state structure matter. This recommendation follows the joint evidence of held-out choice prediction and switching fidelity, rather than its closer score ranking alone. Keep the existing actors and all frozen studies available for comparison. No actor has been changed by this report.',
        'Do not add S merely because it represents an attractive hypothesis. Its current persistent-surprise rule neither establishes general strategy switching nor improves mean prediction clearly, and its recovery is weak. Before adopting a richer switching account, compare explicit alternatives such as gradual practice effects, a few interpretable strategy states or change-sensitive learning, using chronological validation and recovery. Their complexity must be supported rather than selected to restore the desired profile order.',
        'Before a new assistance launch, implement and test the joint-sampling interface for state, response status, choice and recorded time. The old independent-omission/placeholder-RT actor interface is incompatible with these candidates. Preserve common task outcomes and random streams across assisted and unassisted conditions, matched content-delivery controls, focus-ignored controls and separate immediate versus task-level outcomes.',
        'Propagate fitted-parameter and population uncertainty in a follow-up reconstruction analysis. Examine additional task/environment discrepancies and early-session practice effects, and use richer independent data where possible. The fixed pooling scales, two-state form, limited coordinate budget, missing-RT mask and conditional deadline model remain assumptions. Optimizer success and numerical replay do not establish a unique or globally optimal cognitive account.',
        'Subsequent assistance results should report gains and interference separately by task and person, with profile groups as descriptive moderators. This MAB-only run says nothing new about TBS assistance, Socratic wording, receptiveness, human understanding or agency. Simulated guidance responses remain assumptions to test with people, not demonstrated human treatment effects.'
    ])
    auditrows=[['Export checksums',str(a['export_files_checked'])+' files matched'],['Sealed JSON records',str(a['sealed_json_checked'])+' matched'],['Local fitted-objective replay','960/960 matched'],['Local held-out prediction replay','480/480 matched'],['Local simulation aggregation','480 packages; 256 draws each'],['Local recovery aggregation','256 cases matched'],['Largest local numerical difference',format(a['maximum_reaggregation_or_replay_difference'],'.3g')],['Server synthetic replay','24,576,000 fresh trials; 2,048 recovery predictions'],['Source mutation','None; separate report directory']]
    section('audit','Verification and reproducibility',[
        'The local audit checked all exported checksums, checkpoint seals, manifest/input bindings and archived runtime hashes. With the frozen NumPy/SciPy versions, it replayed every prefix/full fitted likelihood and MAP objective and all chronological predictions. It recomputed empirical metrics, all stored simulation means, profile tables, model-confusion entries and stored recovery-parameter errors.',
        'The server verification additionally replayed every synthetic session and recovery prediction. That verification is checksum-bound in the export; this report does not claim to have regenerated all synthetic trajectories locally. Local replay and reaggregation differed by at most 4.55e-13. All 960 fitted actor models report three converged starts. Some bounded fits have large raw gradients at active constraints; the success flags do not establish unconstrained stationarity or a global optimum.',
        'The report includes offline interactive figures, vector figure PDFs and editable LaTeX sources, numeric CSV/JSON tables, the audit and the analysis/rendering scripts. The 20,000-resample bootstrap fixes fitted parameters and resamples existing people; Monte Carlo bars instead describe finite simulation error. These two uncertainty summaries answer different questions and are labelled separately.'
    ],tables=[(['Check','Result'],auditrows)],notes=['Frozen manifest SHA-256: '+d['manifest_sha256']])
    # Appendix: complete tabular prediction/parameter evidence and every actor.
    prows=[]
    for v in variants:
        r=pg(v);prows.append([v,num(r['mean'],4),num(r['lo'],4)+' to '+num(r['hi'],4),str(r['better'])+'/60',num(pg(v,'mean_choice_nll')['mean'],4),num(pg(v,split='evaluation')['mean'],4)])
    section('predictive-table','Appendix: complete predictive comparison',[
        'Paired changes below compare each candidate with M0. Negative changes indicate lower loss. The final column restricts the joint contrast to the 44 historical evaluation participants; their own prefixes still contribute to fitting. All model selection is descriptive, and no automatic promotion is performed.',
        'Simple choice-only references give mean loss 1.792 for uniform responding and 1.633 for a Laplace-smoothed per-person option-frequency model fitted on trials 1-150. M0 gives 1.577, H 1.431 and OH 1.429 on the same eligible test choices. The frequency reference is fixed over the test interval; it does not receive online feedback updates.'
    ],tables=[(['Model','Joint change','95% bootstrap interval','Better','Choice change','Eval joint change'],prows)],notes=[d['bootstrap_notice']])
    parrows=[[r['parameter'],num(r['mean_error'],3),num(r['mae'],3),num(r['rmse'],3),num(r['pearson'],3),r['n']] for r in d['recovery_parameter_summary']]
    section('parameter-table','Appendix: conditional parameter recovery',[
        'The generating parameters are the fitted training parameters of four development fixtures across model families. The table pools synthetic refits of the correct family, with population parameters fixed. The number of cases is 128 for optional-mechanism terms and 256 for shared terms; these are not counts of independent people.'
    ],tables=[(['Transformed parameter','Bias','MAE','RMSE','Pearson r','Cases'],parrows)])
    section('individuals','Appendix: every person and candidate',[
        'Each row is one of the 60 original participants, grouped by historical profile and then identifier. Positive values indicate better held-out joint prediction than M0; negative values indicate worse prediction. A separate CSV gives the choice, omission and RT components, counts and historical development/evaluation split.'
    ],figures=['prediction-individual'])
    write_reports(root,sections,figs)
    copy_reproduction(root)
    scriptdir=Path(__file__).resolve().parent
    (root/'report_metadata.json').write_text(json.dumps(dict(title='Dynamic MAB reconstruction: prediction, behaviour and profile fidelity',created_at_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=d['manifest_sha256'],figures=len(figs.specs),sections=len(sections),people=60,candidates=8,assistance=False,source_archive='mab-dynamic-results.tar.gz',generator_sha256={name:hashlib.sha256((scriptdir/name).read_bytes()).hexdigest() for name in ('analyze_mab_dynamic_report.py','mab_dynamic_report.py','needs_60_report.py')}),indent=2)+'\n')
    print('Created',len(sections),'report sections and',len(figs.specs),'scientific figures.',flush=True)


def copy_reproduction(root):
    scriptdir=Path(__file__).resolve().parent
    for name in ('analyze_mab_dynamic_report.py','mab_dynamic_report.py','needs_60_report.py'):
        shutil.copy2(scriptdir/name,root/'reproduction'/name)
    for name in ('DESIGN.md','RUNBOOK.md'):
        p=scriptdir.parent/'deployment/mab-dynamic'/name
        if p.exists():shutil.copy2(p,root/'reproduction'/name)
    (root/'reproduction/README.txt').write_text('REPRODUCTION\n\nRun from the repository root, keeping the received results read-only:\n\n.venv/bin/python -B scripts/analyze_mab_dynamic_report.py --source mab-dynamic-received/mab-dynamic-results --output reports/mab-dynamic\npython3 scripts/mab_dynamic_report.py --root reports/mab-dynamic --compile\n\nThe analysis uses the archived runtime and requires the frozen NumPy/SciPy versions. Rendering needs Plotly plus LaTeX/PGFPlots/latexmk. needs_60_report.py is included solely as the shared plotting/typesetting helper. The original results archive must remain available separately. No source data, models, assistance runtime or prior reports are modified. CSV files are numeric analysis exports; nested original prediction counts are also retained in analysis.json.\n')


def write_reports(root,sections,f):
    esc=html.escape
    css='''body{font:16px/1.6 system-ui,sans-serif;color:#233341;max-width:1200px;margin:40px auto;padding:0 28px}h1,h2{color:#17324d;line-height:1.2}h1{font-size:38px}h2{font-size:27px;margin-top:50px}a{color:#007c83}.meta,.note{color:#526573;font-size:14px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:24px 0}th,td{padding:9px 11px;border-bottom:1px solid #d5dfe5;text-align:right;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}th{background:#eef3f7}.chart{margin:25px 0}nav{padding:16px;background:#eef5f5}nav a{display:inline-block;margin:4px 15px 4px 0}.headline{border-left:5px solid #007c83;padding:15px 22px;background:#eef7f5;font-size:19px}.downloads a{display:inline-block;margin-right:18px}@media print{nav{display:none}section{break-before:page}.chart{break-inside:avoid}}'''
    header=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Dynamic MAB reconstruction analysis</title><style>'+css+'</style></head><body>',
            '<h1>Dynamic MAB reconstruction</h1><p class="meta">Frozen common-60 run · Eight candidates · MAB only · No AI assistance</p>',
            '<p class="headline">History-dependent choice improves reconstruction. The original profile score gap is only partly repaired, and mechanism identification remains limited.</p>',
            '<p class="downloads"><a href="report.pdf">Printable PDF</a><a href="data/analysis.json">Analysis data</a><a href="audit/audit.json">Audit</a></p>',
            '<nav>'+''.join('<a href="#'+s['id']+'">'+esc(s['title'])+'</a>' for s in sections)+'</nav>']
    first=True
    for s in sections:
        header.append('<section id="'+s['id']+'"><h2>'+esc(s['title'])+'</h2>')
        header.extend('<p>'+esc(p)+'</p>' for p in s['paragraphs'])
        for identifier in s['figures']:
            fig=f.plots[identifier]
            fragment=fig.to_html(full_html=False,include_plotlyjs=first,div_id=identifier,config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'svg','filename':identifier}})
            first=False;header.append('<div class="chart">'+fragment+'</div>')
        header.extend(table(*t) for t in s['tables'])
        header.extend('<p class="note">'+esc(n)+'</p>' for n in s['notes'])
        header.append('</section>')
    header.append('<h2>Numeric tables</h2><ul>'+''.join('<li><a href="data/'+p.name+'">'+esc(p.stem.replace('_',' '))+'</a></li>' for p in sorted((root/'data').glob('*.csv')))+'</ul>')
    header.append('<p class="note">Charts work offline; hover to identify people and values. SVG export is available in each chart. Repeated simulated sessions do not increase the number of empirical participants.</p></body></html>')
    (root/'report.html').write_text('\n'.join(header))
    (root/'data/report_sections.json').write_text(json.dumps(sections,indent=2)+'\n')
    pre=r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage[margin=18mm]{geometry}\usepackage{graphicx,booktabs,tabularx,array,xcolor,amsmath}
\usepackage{microtype,seqsplit}\usepackage[hidelinks]{hyperref}
\definecolor{Navy}{HTML}{17324D}\definecolor{Teal}{HTML}{007C83}
\hypersetup{pdftitle={Dynamic MAB reconstruction: prediction, behaviour and profile fidelity},pdfauthor={Research analysis}}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.18}
\newcommand{\heading}[1]{\section*{\color{Navy}#1}}
\newcommand{\chart}[2]{\par\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth,height=#2\textheight,keepaspectratio]{figures/#1.pdf}\end{minipage}\par}
\begin{document}
'''
    parts=[pre]
    for i,s in enumerate(sections):
        if i:parts.append(r'\clearpage')
        else:
            parts.extend([r'{\LARGE\bfseries\color{Navy} Dynamic MAB reconstruction\par}',r'{\small Frozen common-60 run. Eight candidates. No AI assistance.\par}'])
        parts.append(r'\heading{'+tex(s['title'])+'}')
        parts.extend(tex(p)+'\n' for p in s['paragraphs'])
        for identifier in s['figures']:
            height='.82' if identifier=='prediction-individual' else '.29' if s['id']=='score-gap' else '.35' if len(s['figures'])==2 else '.43'
            parts.append(r'{\small\bfseries '+tex(f.specs[identifier]['title'])+r'\par}')
            parts.append(r'\chart{'+identifier+'}{'+height+'}')
        for headers,rows in s['tables']:
            cols='p{34mm} X' if len(headers)==2 else 'X'+'r'*(len(headers)-1)
            if s['id']=='predictive-table':cols='l r X r r r'
            if s['id']=='findings':cols='l r r r r r'
            if s['id']=='parameter-table':cols='X r r r r r'
            parts.append(latex_table(headers,rows,cols,size=r'\footnotesize'))
        for note in s['notes']:
            if note.startswith('Frozen manifest SHA-256: '):parts.append(r'{\scriptsize Frozen manifest SHA-256: \texttt{\seqsplit{'+note.split(': ',1)[1]+r'}}\par}')
            else:parts.append(r'{\small\color{black!65} '+tex(note)+r'\par}')
    parts.append(r'\end{document}')
    (root/'report.tex').write_text('\n'.join(parts))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('reports/mab-dynamic'));parser.add_argument('--compile',action='store_true');args=parser.parse_args()
    build(args.root)
    if args.compile:compile_report(args.root)
