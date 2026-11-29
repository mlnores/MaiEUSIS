#!/usr/bin/env python3
"""Render the independently audited, frozen switching-content pilot.

No fitting, new experimental outcomes or changes to the received export.
Matching Plotly/PGFPlots charts support offline exploration and vector output.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import html
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

from needs_60_report import Figures, compile_report, latex_table, table, tex, num

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
SHORT=('MAB spec.','TBS spec.','Dual-regime','Low expr.')
COLORS=('#0072B2','#D55E00','#009E73','#A34892')
TG='individual_targeted-task_aware'
TU='individual_targeted-untargeted'
TA='individual_targeted-A'
GA='task_aware-A'


class Charts(Figures):
    def ci(self,identifier,title,labels,rows,ylabel,xlabel='Model / processing strength'):
        self.add(identifier,title,xlabel,ylabel,'scatter',
                 series=[dict(name='Paired mean and descriptive 95% interval',x=list(range(len(rows))),
                              y=[r['mean_effect'] for r in rows],color='#0072B2',text=labels)],zero=True,pdf_height_cm=7.1)
        self.specs[identifier].update(category_labels=labels,ci_rows=rows)
        fig=self.plots[identifier]
        fig.update_traces(error_y=dict(type='data',symmetric=False,
                                      array=[max(0,r['hi']-r['mean_effect']) for r in rows],
                                      arrayminus=[max(0,r['mean_effect']-r['lo']) for r in rows]))
        fig.update_xaxes(tickvals=list(range(len(rows))),ticktext=labels)
        if max(map(len,labels))>12:fig.update_xaxes(tickangle=-25)

    def pgf(self,s):
        source=super().pgf(s)
        if 'ci_rows' in s:
            rows=s['ci_rows'];labels=s['category_labels']
            low=min(0,min(r['lo'] for r in rows));high=max(0,max(r['hi'] for r in rows));span=high-low or 1
            opts='xtick={'+','.join(map(str,range(len(labels))))+'},xticklabels={'+','.join('{'+tex(x)+'}' for x in labels)+'},'
            opts+=r'y tick label style={/pgf/number format/fixed,/pgf/number format/precision=3},scaled y ticks=false,'
            if max(map(len,labels))>12:opts+=r'x tick label style={rotate=25,anchor=east,font=\footnotesize},'
            opts+=f'ymin={low-.12*span},ymax={high+.12*span},'
            source=source.replace(r'\begin{axis}[',r'\begin{axis}['+opts)
            coords=' '.join(f'({i},{r["mean_effect"]:.12g}) += (0,{max(0,r["hi"]-r["mean_effect"]):.12g}) -= (0,{max(0,r["mean_effect"]-r["lo"]):.12g})' for i,r in enumerate(rows))
            errorplot=r'\addplot+[only marks,mark=*,mark size=1.8pt,color=c0,forget plot,error bars/.cd,y dir=both,y explicit] coordinates {'+coords+'};'
            source=source.replace(r'\end{axis}',errorplot+'\n'+r'\end{axis}')
        return source


def read_csv(root,name):
    return list(csv.DictReader((root/'data'/(name+'.csv')).open()))


def supplementary_checks(root,d):
    """Validate exposure fields and structural labels independently of summary."""
    counts=collections.Counter();deliveries=collections.Counter()
    for row in read_csv(root,'slots'):
        key=(row['participant'],row['task'],row['actor_variant'])
        counts[key]+=1;deliveries[key]+=row['delivered']=='True'
    for row in d['individual']:
        key=tuple(row[k] for k in ('participant','task','actor_variant'))
        assert row['scheduled_slots']==counts[key]
        assert row['matched_deliveries']==deliveries[key]
        structural=(row['contrast']==TG and (row['style']=='direct' or row['task']=='TBS' or row['strength']==0)) or (row['contrast']==TU and (row['style']=='direct' or row['strength']==0))
        assert row['structural_control']==structural,(key,row['contrast'],row['strength'])
        if structural:assert row['mean_effect']==0
    result=dict(verified=True,individual_exposure_fields_checked=len(d['individual']),
                structural_labels_checked=len(d['individual']),scheduled_anchor_rows=sum(counts.values()))
    (root/'audit/supplementary.json').write_text(json.dumps(result,indent=2)+'\n')


def build(root,source):
    d=json.loads((root/'data/analysis.json').read_text());audit=json.loads((root/'audit/audit.json').read_text())
    assert audit['verified'] and d['manifest_sha256']==audit['manifest_sha256']
    supplementary_checks(root,d)
    idx={tuple(r[k] for k in ('task','actor_variant','style','strength','contrast','metric','profile')):r for r in d['groups']}
    def g(task='MAB',variant='H',style='socratic',strength=.5,contrast=TG,metric='final_primary',profile='all'):
        return idx[(task,variant,style,strength,contrast,metric,profile)]
    def person(identity,task='MAB',variant='H',strength=.5,contrast=TG,metric='final_primary',style='socratic'):
        return next(r for r in d['individual'] if (r['participant'],r['task'],r['actor_variant'],r['strength'],r['contrast'],r['metric'],r['style'])==
                    (identity,task,variant,strength,contrast,metric,style))
    def ci_text(row,digits=2,scale=1):
        return f"{num(row['mean_effect']*scale,digits,True)} [{num(row['lo']*scale,digits,True)}, {num(row['hi']*scale,digits,True)}]"
    f=Charts(root);labels=['H / 0.5','H / 1.0','OH / 0.5','OH / 1.0'];cells=[(v,s) for v in ('H','OH') for s in (.5,1.)]
    f.add('exposure','Common opportunities and selected switching focus','Gate / content stage','Number of unaided anchor states','bar',
          labels=['Scheduled','Delivered','Switching focus','Previous in pair'],series=[dict(name=v,color=c,values=[r['opportunities'],r['delivered'],r['selected_targeted'],r['selected_previous_in_pair']])
           for v,c in [('H','#0072B2'),('OH','#D55E00')] for r in d['coverage'] if r['actor_variant']==v],pdf_height_cm=6.8)
    slots=read_csv(root,'slots');tbs_counts=collections.Counter(int(r['remaining']) for r in slots if r['task']=='TBS' and r['delivered']=='True')
    f.add('tbs-exposure','TBS: common delivered opportunities cover all three horizons','Choices remaining in current block','States','bar',labels=['3','2','1'],
          series=[dict(name='Scheduled',color='#B3BCC5',values=[720]*3),dict(name='Delivered',color='#007C83',values=[tbs_counts[k] for k in (3,2,1)])],pdf_height_cm=6.5)
    f.add('first-stage','A selected cue rarely changes the sampled first choice','Stage, among 1,440 scheduled H anchors','States','bar',
          labels=['Focus selected','Repetition term active','First choice differs','Final score differs'],
          series=[dict(name='Strength '+str(r['strength']),color=c,values=[r['selected_states'],r['own_repetition_active'],r['changed_first_choices'],r['changed_final_scores']])
                  for r,c in zip([r for r in d['mechanism_groups'] if r['actor_variant']=='H'],('#0072B2','#009E73'))],pdf_height_cm=7)
    for name,title,metric,contrast,unit in [
        ('immediate','Extra immediate expected gain is small and model-sensitive','expected_immediate_gain',TG,'Targeted minus generic: expected reward points'),
        ('final','No consistent extra final-score benefit from targeting','final_primary',TG,'Targeted minus generic: final MAB reward points'),
        ('untargeted','Targeting does not consistently beat the untargeted cue','final_primary',TU,'Targeted minus untargeted: final MAB reward points')]:
        f.ci(name,title,labels,[g(variant=v,strength=s,metric=metric,contrast=contrast) for v,s in cells],unit)
    f.add('content-directions','Most people have identical final outcomes under the two contents','Model / processing strength','People after six-repetition averaging','stack',labels=labels,
          series=[dict(name=label,color=c,values=[g(variant=v,strength=s)[key] for v,s in cells])
                  for label,key,c in [('Better','better','#009E73'),('Same','same','#B3BCC5'),('Worse','worse','#D55E00')]],pdf_height_cm=6.8)
    f.add('profile-effects','Content effects by historical profile','Model / processing strength','Historical profile','heatmap',labels=labels,
          rows=[p+' (n='+str(d['profile_counts'][p])+')' for p in PROFILES],z=[[g(variant=v,strength=s,profile=p)['mean_effect'] for v,s in cells] for p in PROFILES],
          unit='MAB points',digits=2,pdf_height_cm=6.5)
    assist_labels=['Direct H','Generic Soc. H','Targeted Soc. H','Direct OH','Generic Soc. OH','Targeted Soc. OH']
    assist_rows=[g(variant=v,style=sty,contrast=co) for v in ('H','OH') for sty,co in [('direct',GA),('socratic',GA),('socratic',TA)]]
    f.ci('assistance','Assistance versus A is a different question from added content value',assist_labels,assist_rows,'Single-cue final MAB reward change versus A',xlabel='Style / reconstruction / content; strength 0.5')
    tbs_labels=['Direct generic','Socratic generic','Socratic targeted','Socratic untargeted']
    tbs_cells=[('direct',GA),('socratic',GA),('socratic',TA),('socratic','untargeted-A')]
    tbs_rows=[{k:(100*r[k] if k in ('mean_effect','lo','hi') else v) for k,v in r.items()} for sty,co in tbs_cells for r in [g(task='TBS',variant='legacy',style=sty,contrast=co)]]
    f.ci('tbs-final','TBS attainment: small single-cue help and interference',tbs_labels,tbs_rows,'Final attainment change versus A (percentage points)',xlabel='Style / content; strength 0.5')
    f.ci('tbs-immediate','Higher final attainment need not mean more immediate points',tbs_labels,
         [g(task='TBS',variant='legacy',style=sty,contrast=co,metric='expected_immediate_gain') for sty,co in tbs_cells],
         'Immediate expected reward change versus A (points)',xlabel='Style / content; strength 0.5')
    preserve=[r for r in d['preservation'] if r['actor_variant']=='H' and r['style']=='socratic' and r['strength']==.5 and r['contrast']==TA]
    f.add('cross-task','Task-specific help and interference under targeted Socratic support','Final MAB reward change versus A (points)','Final TBS attainment change versus A (pp)','scatter',
          series=[dict(name=p,color=c,x=[r['MAB_effect_points'] for r in preserve if r['profile']==p],
                       y=[100*r['TBS_effect_attainment_fraction'] for r in preserve if r['profile']==p],
                       text=[r['participant'].replace('reconstructed_','') for r in preserve if r['profile']==p]) for p,c in zip(PROFILES,COLORS)],zero=True,xzero=True,pdf_height_cm=8)
    people=sorted({r['participant'] for r in d['individual']},key=lambda x:(PROFILES.index(person(x)['profile']),x))
    f.add('individual-final','Every person: extra final-score effect of targeted content','Model / processing strength','Participant / historical profile','heatmap',labels=labels,
          rows=[i.replace('reconstructed_','')+' / '+SHORT[PROFILES.index(person(i)['profile'])] for i in people],
          z=[[person(i,variant=v,strength=s)['mean_effect'] for v,s in cells] for i in people],unit='MAB points',cell_text=False,height=1600,pdf_height_cm=21)
    f.save()

    sections=[]
    def section(identifier,title,paragraphs,figures=(),tables=(),notes=()):
        sections.append(dict(id=identifier,title=title,paragraphs=paragraphs,figures=list(figures),tables=list(tables),notes=list(notes)))
    primary=[[label,ci_text(g(variant=v,strength=s,metric='expected_immediate_gain'),3),ci_text(g(variant=v,strength=s))] for label,(v,s) in zip(labels,cells)]
    section('findings','The result: a working comparison, limited evidence for extra targeting',[
        'The complete run passed its export checks and independent numerical replay: 360 person/repetition packages, all 12,689 unique continuations and 1,398,866 trial steps. The common cohort contains 60 reconstructed people. The experimental opportunities, graph-supported alternatives and random streams are matched across content variants.',
        'The targeted switching cue does not show a consistent extra final MAB reward benefit over task-aware generic guidance. In the primary H model, the mean extra effect is -0.69 points at processing strength 0.5 and +0.83 at strength 1.0. The corresponding descriptive intervals both include zero. OH gives similarly small final effects, while its immediate expected reward effect is slightly negative.',
        'This is a limited test of the proposed mechanism. H selected the switching focus at 176 anchors, but the repetition component could change its intended comparison at only 76 of 1,440 scheduled anchors. At strength 0.5, targeted versus generic content changes ten sampled first choices. Most people have identical final scores under the two contents.',
        'The motivating E005 case gains no extra final reward from targeting, although one immediate choice changes. TBS targeted-versus-generic equality is imposed by the design, so it cannot establish preservation of a person\'s stronger task. Actual help and interference must be read from the separate task-aware-versus-unassisted comparisons.'
    ],tables=[(['Socratic contrast','Immediate expected points [95%]','Final MAB points [95%]'],primary)],notes=[
        'All effects above: targeted minus task-aware generic; scheduled-anchor mean within repetition, six repetitions within person, then equal-weight people. One cue per branch, followed by unaided completion. Processing strength is not receptiveness (fixed at 0.6).',
        'Intervals use 20,000 paired participant bootstrap resamples, conditional on fitted actors. They are descriptive, unadjusted for multiple comparisons and do not include parameter or human-response uncertainty.'
    ])
    section('design','What was compared, and what the outcome means',[
        'E002 and E003 remain excluded from both tasks. The 60-person cohort comprises 20 MAB-specialised, 23 TBS-specialised, ten Dual-regime and seven Low-expression people. All are already examined data: 16 historical development and 44 evaluation participants, rather than independent unseen validation cases.',
        'Frozen full-data H actors are the primary MAB reconstruction; OH adds a persistent lapse-prone response state as a sensitivity analysis. The unchanged legacy TBS actor is evaluated once, not twice under the MAB model labels. No model is refitted and no coefficient uncertainty is propagated.',
        'At each fixed unaided prefix, native ontology and argumentation snapshots must accept a common direct recommendation and Socratic comparison. Their eligible intersection supplies a shared gate. Each accepted anchor starts independent counterfactual branches: one prompt, followed by unaided completion. Earlier branch effects never alter later anchors.',
        'The MAB anchors are choices 40, 80, 120 and 160. TBS anchors 30, 63, 96, 126, 159 and 192 cover three, two and one choices remaining. A skipped anchor contributes zero. Final effects are differences in whole-task completion after that one cue, averaged across anchors; they are not accumulated effects of a four- or six-prompt policy.'
    ],tables=[(['Factor','Frozen settings'],[
        ['Content','Task-aware balanced review; individual-targeted review; independently selected untargeted review'],
        ['Style','Direct advice versus Socratic comparison of the same graph-supported alternatives'],
        ['Receptiveness','0.6 throughout; probability mixture of unaided and processing-target distributions'],
        ['Processing strength','0 = focus ignored; 0.5 = partial attenuation; 1 = full allocated attenuation'],
        ['Outcomes','Immediate expected points, immediate realised points and final task outcome, kept separate']
    ])],notes=['This design isolates a conditional single-cue content effect. It does not test changing prompt counts, repeated coaching, cross-task learning transfer, reading time, fatigue caused by prompts or human interpretation of wording.'])
    section('mechanism','How individual information changes the simulated guidance',[
        'The assistant sees the first 150 historical MAB trials and the current public prefix. It never sees fitted actor coefficients, hidden reward probabilities, latent states or the future. Both historical evidence and the latest 24 current trials must show at least 75% switching and 75% switching after gains, with at least 12 adjacent valid pairs and four positive-outcome pairs. Omissions are not bridged.',
        'When both windows qualify, the authored question asks what evidence justifies another switch compared with retaining the better-supported alternative. Otherwise the individual-targeted condition falls back to the generic balanced review. Profile labels organise the analysis; they do not select the cue.',
        'A Socratic cue redistributes an equal total coefficient-attenuation budget. Generic review spreads it equally over repetition, reward-modulated repetition and sampling history. A focused review applies all of it to one component. Either coefficient sign is attenuated; the model is allowed to improve or worsen. Both use the same accepted two-option comparison and the same receptiveness mixture.',
        'This processing rule is an explicit simulation hypothesis. It does not model comprehension of the displayed words, and equal attenuation budgets do not establish equal human effort. Direct advice keeps the same single-option response target, so all direct content contrasts are structurally zero. Strength zero is a focus-ignored negative control, not an absence-of-assistance baseline.'
    ],tables=[(['Control','What it identifies'],[
        ['Task-aware generic','Comparison against balanced task-level guidance at the same opportunities'],
        ['Untargeted focus','Whether matching the focus to the individual adds value beyond a focused cue'],
        ['Focus ignored (strength 0)','Content contrasts must vanish when the actor ignores the focus distinction'],
        ['Unassisted A','Whether any tested assistance helps or interferes, in each task separately'],
        ['TBS targeted = generic','The MAB switching tendency is not transferred into the TBS content rule']
    ])],notes=['Evaluator-only true reward probabilities calculate immediate expected gain after selection. They are not used to choose a recommendation, focus or intervention opportunity.'])
    section('coverage','Exposure is matched, but MAB delivery is sparse',[
        'H delivers at 538 of 1,440 scheduled states (37.4%); OH at 540 (37.5%). The individual-targeted focus is selected at 176 H and 178 OH states, reaching 25 people in each model. The other 35 people never receive a targeted switching focus and therefore contribute fallback comparisons.',
        'TBS delivers at 1,994 of 2,160 states (92.3%): all 720 states with three choices remaining, all 720 with two, and 554 with one. These counts are identical across styles and contents. TBS does not add a second cohort when OH is examined.'
    ],figures=['exposure','tbs-exposure'],notes=['Counts are unaided anchor states, not independent people or prompts accumulated in one session. A lower delivery rate dilutes scheduled-anchor means; conditional delivered-state effects answer a different question.'])
    section('first-stage','The intended repetition mechanism has limited H coverage',[
        'In H, a repetition-only attenuation changes the two-option reviewed distribution only when the previous choice is one of those alternatives. That holds at 76 of the 176 targeted states: 43.2% of selected states and 5.3% of all 1,440 scheduled states. The remaining selected cues cannot directly test this repetition mechanism within that pair.',
        'Targeted and generic distributions can still differ when the previous option is outside the pair: generic review also attenuates reward-history and sampling terms, whereas targeted review leaves those terms alone. Thus a selected focus, a different message or even a changed response distribution is not sufficient evidence that the intended repetition pathway was tested.',
        'Among selected H states, targeted-minus-generic total variation is 0.019 at strength 0.5 and 0.041 at strength 1.0. Only ten and 13 sampled first choices change, producing nine and 11 changed final scores. These are sparse realised differences, not a precise test that targeting has no value.',
        'OH differs mechanically. Its structured-choice distribution is mixed with a lapse component before restricting the comparison pair. Attenuating an outside-pair repetition term can alter that mixture indirectly. All 178 selected OH states change the reviewed distribution, although only 68 include the previous option. This indirect pathway should not be described as 178 direct in-pair repetition tests.'
    ],figures=['first-stage'],notes=['Total variation is half the sum of absolute probability differences, conditional on selected states. The main outcome estimand remains person-first and includes all scheduled states.'])
    section('immediate','Immediate effects are not final reward effects',[
        'In H, the targeted-minus-generic immediate expected point change is +0.0177 at strength 0.5 and +0.0150 at strength 1.0, with intervals spanning zero. In OH the effects are -0.0193 [-0.0402, -0.0016] and -0.0539 [-0.1043, -0.0123]. These small negative OH intervals should not be hidden by a claim that every contrast is indistinguishable from zero.',
        'Expected immediate gain integrates the next outcome distribution at the frozen state. Realised gain uses the sampled next outcome; final reward also includes later choices and learning. These are different quantities. A favourable sampled next gain can coexist with lower expected next reward or no final advantage.'
    ],figures=['immediate'],tables=[(['Model / strength','Expected immediate delta','Realised immediate delta','Final reward delta'],[
        [label,num(g(variant=v,strength=s,metric='expected_immediate_gain')['mean_effect'],4,True),
         num(g(variant=v,strength=s,metric='immediate_gain')['mean_effect'],3,True),num(g(variant=v,strength=s)['mean_effect'],3,True)] for label,(v,s) in zip(labels,cells)
    ])],notes=['All entries: Socratic targeted minus generic, points per scheduled anchor. Error bars are paired participant bootstrap intervals conditional on the fitted actors, not predictive intervals for a new human.'])
    section('final','No consistent final advantage over either content control',[
        'All four mean final targeted-minus-generic effects are below one reward point in magnitude, and all their descriptive intervals span zero. The targeted-minus-untargeted effects are also small and inconsistent: -1.25 and -1.81 points for H; +1.11 and +0.49 for OH, at strengths 0.5 and 1.0 respectively.',
        'The direct and focus-ignored content controls remain exactly zero, as required. Those zeros verify implementation constraints; they do not show that different direct explanations or ignored wording would have identical effects on real people.'
    ],figures=['final','untargeted'],notes=['Final outcome: whole-task MAB reward after a single cue and unaided continuation, averaged over scheduled anchors. Six simulation repetitions provide limited precision when only a few branch choices differ.'])
    section('profiles','Heterogeneity exists, but it does not establish a profile rule',[
        'At H strength 0.5, four people have higher final reward under targeted than generic content, 53 are unchanged and three are lower. At H strength 1.0 the counts are five, 52 and three. OH gives three better, 53 same and four worse at strength 0.5; at strength 1.0 the counts are six, 52 and two.',
        'The means below describe the original specialisation groups; these groups do not cause the content assignment. Small groups, sparse delivery and fallback can make a few changed branches dominate a group mean. No data-driven best-style assignment, subgroup significance claim or selective promotion of the targeted cue follows from this run.'
    ],figures=['content-directions','profile-effects'],notes=['Better/same/worse classifies the sign of a realised six-repeat mean, not statistical confidence or a verified human treatment response. Exact individual and profile values are supplied as CSV files.'])
    section('assistance','Assistance versus no assistance: keep the questions separate',[
        'A content comparison asks whether targeting adds value beyond generic guidance. Assistance versus A asks whether the entire one-cue intervention helps. Those effects can differ substantially. At strength 0.5, H direct advice adds +16.46 final points [3.12, 30.90] versus A; generic Socratic support adds +5.00 [-7.22, 17.29], and targeted Socratic support +4.31 [-7.50, 16.46].',
        'OH is sensitive to the reconstruction assumptions: direct +1.88 [-14.51, 18.47], generic Socratic +2.01 [-9.31, 13.75] and targeted Socratic +1.88 [-9.52, 13.82]. Direct advice is not content-personalised in this response model. A larger direct-versus-A mean does not answer whether individual targeting is useful.',
        'In H targeted Socratic support, 26 people improve relative to A, 26 worsen and eight are unchanged. Mean improvement can coexist with substantial interference. These are model-conditional responses to a single cue, not evidence of benefits for the corresponding human participants.'
    ],figures=['assistance'],notes=['Chart uses processing strength 0.5. Direct content variants and strengths share the same response target. Do not compare these single-cue mean gains as if they were the repeated-support gains in earlier pilots.'])
    section('tbs','TBS: structural equality is not a preservation result',[
        'The MAB switching cue is not used in TBS. Targeted and generic TBS support have identical content and responses by construction. Their exact zero contrast only confirms this boundary. It does not demonstrate that a personalised system protects a stronger task, and there is no cross-task transfer mechanism in this simulation.',
        'The actual TBS assistance-versus-A comparison is informative within the authored actor: direct guidance changes final attainment by +0.0965 percentage points [0.0675, 0.1273]. Generic and targeted Socratic support give -0.0116 pp, with an interval spanning zero. These are small changes in the fraction of 24 targets attained after one cue, averaged across six anchors.',
        'Socratic generic review reduces immediate expected points by about 0.487 versus A. This need not contradict an attainment-oriented criterion: immediate reward and probability of reaching the block target are different objectives. The untargeted expected-gain focus provides task-level sensitivity at nonfinal choices; it is not a personalised TBS test.'
    ],figures=['tbs-final','tbs-immediate'],notes=['TBS is counted once. Final fractions are multiplied by 100 only for display as percentage points. Legacy TBS timing is a placeholder and is not evidence of validated attention or reading-time effects.'])
    # Concrete realised case: one changed H choice, predeclared empirical illustration.
    episode=json.loads(gzip.decompress((source/'jobs/reconstructed_E005-r3.json.gz').read_bytes()))
    anchor=next(x for x in episode['anchors'] if (x['task'],x['actor_variant'],x['index'])==('MAB','H',120))
    efx={e['content']:e for e in anchor['effects'] if e['style']=='socratic' and e['strength']==.5}
    baseline_rows=read_csv(root,'baselines')
    e005_mab=sum(float(r['primary']) for r in baseline_rows if r['participant']=='reconstructed_E005' and r['actor_variant']=='H')/6
    e005_tbs=100*sum(float(r['primary']) for r in baseline_rows if r['participant']=='reconstructed_E005' and r['task']=='TBS')/6
    (root/'data/e005_episode.json').write_text(json.dumps(dict(participant='E005',repeat=3,choice_index=120,
        A_immediate_gain=anchor['A_immediate_gain'],A_final_primary=anchor['A_final_primary'],
        comparison_pair=anchor['common_candidates']['socratic']['comparisons'],effects=efx),indent=2)+'\n')
    section('example','E005: the message changes a choice, but not final reward',[
        'E005 was selected as an empirical illustration before this run: switching on 181/193 adjacent valid MAB transitions (93.8%), including 78/83 after a gain (94.0%), with 4,600 recorded points. Their TBS attainment was 19/24 (79.2%). This does not make all switching an error: E011 switched on 194/198 transitions yet earned 14,000 points.',
        'In the H simulation E005 has 24 scheduled MAB anchors over six repetitions. Ten deliver a targeted cue, four include the previous option in the comparison, and one first choice differs from generic guidance at strength 0.5. Mean extra final reward is exactly zero, while targeted-versus-A final reward is -12.5 points. TBS Socratic-versus-A realised final effect is zero for this actor; it is not a safety guarantee.',
        'At repetition index 3, choice 120, both contents compare RED3 and BLUE1. Generic review says: "Review recorded rewards together with repetition, previous feedback and sampling history." Targeted review asks: "What evidence justifies another switch here, compared with retaining the better-supported alternative?" The actor does not parse these words: its specified processing rule changes the probability mixture.',
        'Generic support produces RED2 with -200 realised points; targeted support produces RED3 with zero. RED2 can still occur because receptiveness 0.6 mixes the reviewed two-option distribution with the unaided six-option distribution. Despite this +200 realised next-gain contrast, expected next gain is 1.835 points lower under targeting and both branches finish on 3,400 points. Later outcomes erase the immediate realised difference.'
    ],tables=[(['Choice 120 branch','Expected next points','Realised next points','Final points'],[
        ['Unassisted A','--',str(anchor['A_immediate_gain']),num(anchor['A_final_primary'],0)],
        *[[label,num(efx[key]['expected_immediate_gain'],3),str(efx[key]['immediate_gain']),num(efx[key]['final_primary'],0)]
          for label,key in [('Generic','task_aware'),('Targeted','individual_targeted'),('Untargeted','untargeted')]]
    ])],notes=[f'The six fresh unaided E005 runs average {num(e005_mab,1)} H points and {num(e005_tbs,1)}% TBS attainment, versus the human\'s 4,600 points and 79.2%. Reconstructing switching does not guarantee score fidelity; these six runs do not validate the actor.',
        'One realised episode illustrates a divergence; it was not chosen to estimate an effect. All scheduled E005 results, including immediate expectations and Monte Carlo standard errors, are in individual.csv. Coefficients remain unchanged after the cue; subsequent learning follows the actual resulting history.'])
    n_preserve=sum(r['MAB_effect_points']>1e-10 and r['TBS_effect_attainment_fraction']>=-1e-10 for r in preserve)
    n_trade=sum(r['MAB_effect_points']>1e-10 and r['TBS_effect_attainment_fraction']< -1e-10 for r in preserve)
    section('cross-task','Improvement and interference must be reported in each task',[
        f'Under H targeted Socratic support at strength 0.5, {n_preserve} people gain in MAB with a nonnegative TBS change, while {n_trade} gain in MAB but lose in TBS. These are descriptive signs of matched single-cue outcomes, not confidence-based classifications or evidence that the assistant successfully identified a weaker task.',
        'The axes below retain their native units. Combining them into one score would hide the trade-off. The TBS points reflect ordinary task-aware assistance versus A; the targeting rule does not change TBS. Comparing targeted minus generic on this plane instead would force every TBS coordinate to zero by construction.',
        'The research question remains useful: can support address an observed weakness while preserving what works? This run demonstrates how to test the content contrast under matched opportunities, but it does not yet establish compensation, a successful cross-task allocation policy or human benefit.'
    ],figures=['cross-task'],notes=['Each point is one reconstructed person after averaging anchors and repetitions. Overlapping points can be identified in the offline interactive report. Zero means an identical realised mean, not demonstrated equivalence or absence of risk.'])
    section('next','Interpretation and next steps',[
        'First, strengthen the proposed behavioural need. High switching, even after gains, can reflect useful exploration in a changing environment. The selector should distinguish switching away from well-supported options from justified exploration, and condition on the available evidence, uncertainty and task phase. E011 warns against treating the observed frequency alone as a deficit.',
        'Second, repair opportunity-level coverage before spending more compute. For a repetition-focused two-option probe, require or stratify opportunities where the previous option is in the accepted comparison, if graph evidence supports it. Retain an outside-pair stratum to separate indirect effects. Freeze any changed gate and report the resulting population and estimand; do not silently replace the present run.',
        'Third, separate mechanistic contrasts. Compare repetition-only attenuation with an identical no-attenuation review of the same pair; retain balanced generic and untargeted controls. This distinguishes the intended repetition pathway from the effects of removing generic review of other components. H and OH must remain separate because their mixing pathways differ.',
        'Fourth, improve precision after establishing meaningful coverage. More keyed repetitions can reduce Monte Carlo noise, but cannot fix an inactive cue or validate a human-response assumption. Propagate fitted-parameter uncertainty and check baseline behavioural and outcome fidelity; six fresh baselines per person are not a new validation of reconstruction.',
        'Finally, use human evidence to test the authored response mechanism, message comprehension, interruption burden and retention. Repeated support and content-plus-online delivery need their own prospective design. Test task-specific help and interference separately, including no assistance, without inferring TBS preservation from an imposed content equality.'
    ],notes=['No actor, selector, threshold, opportunity gate or frozen experimental result was changed during this analysis. The limitations support a more diagnostic follow-up, not a post-hoc claim that more personalisation must improve outcomes.'])
    section('audit','Audit, uncertainty and reproducibility',[
        'All 467 listed export files match SHA-256 checksums; 370 sealed JSON objects pass their content seals. The complete 360-case participant/repetition grid, input and archived-runtime bindings, and package versions match the frozen manifest. The archive digest also matches its sidecar.',
        'Locally, every unaided trajectory, public focus selector, response distribution, expected immediate reward and unique numerical continuation was independently replayed from the exported runtime. All exact choices, outcomes and trajectory hashes agree; the largest numeric difference is 5.46e-11. The audit covers 12,689 unique continuations and 1,398,866 trial steps, 16,200 individual summaries, 1,350 group summaries and 3,600 cross-task rows.',
        'Stored accepted graph reasons and 19,873 proof links were checked locally. Full RDF/SPARQL discovery and graph reconstruction were replayed by the server verification stage and are bound to the export checksums. They were not rebuilt for every graph during the local numerical audit. This distinction is retained in audit/audit.json.',
        'The analysis averages scheduled anchors within each repetition, then six repetitions within each person, then people. Bootstrap intervals resample those 60 person-level paired contrasts 20,000 times. They condition on point-fitted actor and shared population parameters; there is no refitting, multiplicity adjustment or independent external validation. Profile subgroup estimates are especially imprecise.',
        'The report archive contains raw numeric tables, chart specifications, vector figures, editable LaTeX, both analysis/rendering scripts and the audit. The received archive remains unchanged and is required separately for full replay. report.html embeds its chart library and works offline.'
    ],tables=[(['Artifact','Purpose'],[
        ['audit/audit.json; package_replay.csv','Integrity and package-level numerical replay'],
        ['audit/supplementary.json','Independent individual exposure counts and structural labels'],
        ['data/individual.csv; groups.csv','Person-first effects, repeats, bootstrap intervals and controls'],
        ['data/slots.csv; mechanisms.csv','Matched exposure, focus selection and active response pathways'],
        ['data/diagnostics.csv; preservation.csv','Behavioural differences and separate cross-task outcomes'],
        ['reproduction/README.txt','Exact replay and rendering commands']
    ])],notes=['Frozen manifest SHA-256: '+d['manifest_sha256']])
    section('individuals','Appendix: every individual final content contrast',[],figures=['individual-final'],notes=[
        'Socratic targeted minus task-aware generic, final MAB points per scheduled anchor. People are ordered by historical profile. H is primary; OH is sensitivity. All TBS incremental entries would be structural zeros and are omitted. Read exact values, six-repeat effects and Monte Carlo standard errors in individual.csv.'
    ])
    write_reports(root,sections,f)
    reproduction=root/'reproduction';reproduction.mkdir(exist_ok=True)
    for name in ('analyze_switching_content_report.py','switching_content_report.py','needs_60_report.py'):
        shutil.copy2(Path(__file__).parent/name,reproduction/name)
    for name in ('DESIGN.md','RUNBOOK.md'):
        shutil.copy2(Path(__file__).parent.parent/'deployment/switching-content'/name,reproduction/name)
    (reproduction/'README.txt').write_text('REPRODUCTION\n\nFrom the repository root with the received export left read-only:\n\n.venv/bin/python -B -u scripts/analyze_switching_content_report.py --source switching-content-received/switching-content-results --output reports/switching-content\npython3 -B scripts/switching_content_report.py --root reports/switching-content --source switching-content-received/switching-content-results --compile\n\nNumerical analysis needs the frozen NumPy/SciPy and archived dependency versions listed in audit/audit.json and the received manifest. Use the venv interpreter path without resolving its symlink. The archived runtime is loaded from the received export; current actors are not refitted or modified. Rendering uses Plotly and the shared needs_60_report.py helper plus LaTeX/PGFPlots/latexmk. SVGs can be exported with pdftocairo -svg figures/NAME.pdf figures/NAME.svg. No browser/network connection is required to read report.html. Raw received data are not duplicated in this report archive.\n\nMetric definitions: all contrasts are scheduled-anchor means within repetition, then six repeats per person; group means weight people equally. One cue per continuation, followed by unaided completion. TBS final fractions are converted to percentage points only when displayed. Bootstrap intervals: 20,000 conditional participant paired resamples, unadjusted and without refitting shared parameters. No number of simulated anchors increases the empirical cohort beyond 60.\n')
    metadata=dict(title='Switching-focused support: matched-content pilot',created_at_utc=datetime.now(timezone.utc).isoformat(),
                  manifest_sha256=d['manifest_sha256'],source_archive_sha256=audit['outer_archive_sha256'],figures=len(f.specs),sections=len(sections),
                  cohort=60,repetitions=6,single_cue=True,source='switching-content-received/switching-content-results',
                  generator_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ('analyze_switching_content_report.py','switching_content_report.py','needs_60_report.py')})
    (root/'report_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Created',len(sections),'sections and',len(f.specs),'figures.',flush=True)


def write_reports(root,sections,f):
    esc=html.escape
    css='''body{font:16px/1.6 system-ui,sans-serif;color:#233341;max-width:1200px;margin:40px auto;padding:0 28px}h1,h2{color:#17324d;line-height:1.2}h1{font-size:38px}h2{font-size:27px;margin-top:50px}a{color:#007c83}.meta,.note{color:#526573;font-size:14px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:24px 0}th,td{padding:9px 11px;border-bottom:1px solid #d5dfe5;text-align:right;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}th{background:#eef3f7}.chart{margin:25px 0}nav{padding:16px;background:#eef5f5}nav a{display:inline-block;margin:4px 15px 4px 0}.headline{border-left:5px solid #007c83;padding:15px 22px;background:#eef7f5;font-size:19px}@media print{nav{display:none}section{break-before:page}.chart{break-inside:avoid}}'''
    out=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Switching-focused support pilot</title><style>'+css+'</style></head><body>',
         '<h1>Switching-focused support</h1><p class="meta">Frozen common-60 pilot · H primary / OH sensitivity · One cue per continuation · Receptiveness 0.6</p>',
         '<p class="headline">No consistent extra final-score benefit from targeted content. Sparse coverage limits the intended repetition test; TBS content equality is a built-in control.</p>',
         '<p><a href="report.pdf">Printable PDF</a> · <a href="data/analysis.json">Analysis data</a> · <a href="audit/audit.json">Audit</a></p>',
         '<nav>'+''.join('<a href="#'+s['id']+'">'+esc(s['title'])+'</a>' for s in sections)+'</nav>']
    first=True
    for s in sections:
        out.append('<section id="'+s['id']+'"><h2>'+esc(s['title'])+'</h2>')
        out.extend('<p>'+esc(p)+'</p>' for p in s['paragraphs'])
        for identifier in s['figures']:
            out.append('<div class="chart">'+f.plots[identifier].to_html(full_html=False,include_plotlyjs=first,div_id=identifier,
                config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'svg','filename':identifier}})+'</div>');first=False
        out.extend(table(*t) for t in s['tables']);out.extend('<p class="note">'+esc(n)+'</p>' for n in s['notes']);out.append('</section>')
    out.append('<h2>Numeric tables</h2><ul>'+''.join('<li><a href="data/'+p.name+'">'+esc(p.stem.replace('_',' '))+'</a></li>' for p in sorted((root/'data').glob('*.csv')))+'</ul>')
    out.append('<p class="note">Charts work offline. Hover identifies people and values; the camera tool exports SVG. Repeated simulated states do not increase the empirical cohort.</p></body></html>')
    (root/'report.html').write_text('\n'.join(out));(root/'data/report_sections.json').write_text(json.dumps(sections,indent=2)+'\n')
    pre=r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage[margin=18mm]{geometry}\usepackage{graphicx,booktabs,tabularx,array,xcolor,amsmath}
\usepackage{microtype,seqsplit}\usepackage[hidelinks]{hyperref}
\definecolor{Navy}{HTML}{17324D}\definecolor{Teal}{HTML}{007C83}
\hypersetup{pdftitle={Switching-focused support: matched-content pilot},pdfauthor={Research analysis}}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.18}
\newcommand{\heading}[1]{\section*{\color{Navy}#1}}
\newcommand{\chart}[2]{\par\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth,height=#2\textheight,keepaspectratio]{figures/#1.pdf}\end{minipage}\par}
\begin{document}
'''
    pdf=[pre]
    for i,s in enumerate(sections):
        if i:pdf.append(r'\clearpage')
        else:pdf.extend([r'{\LARGE\bfseries\color{Navy} Switching-focused support\par}',r'{\small Frozen common-60 pilot. H primary / OH sensitivity. Receptiveness 0.6.\par}'])
        pdf.append(r'\heading{'+tex(s['title'])+'}');pdf.extend(tex(p)+'\n' for p in s['paragraphs'])
        for identifier in s['figures']:
            height='.83' if s['id']=='individuals' else '.32' if len(s['figures'])==2 else '.42'
            if s['id']=='first-stage':height='.34'
            pdf.extend([r'{\small\bfseries '+tex(f.specs[identifier]['title'])+r'\par}',r'\chart{'+identifier+'}{'+height+'}'])
        for headers,rows in s['tables']:
            cols='p{36mm} X' if len(headers)==2 else 'X'+'r'*(len(headers)-1)
            pdf.append(latex_table(headers,rows,cols,size=r'\footnotesize'))
        for note in s['notes']:
            if note.startswith('Frozen manifest SHA-256: '):pdf.append(r'{\scriptsize Frozen manifest SHA-256: \texttt{\seqsplit{'+note.split(': ',1)[1]+r'}}\par}')
            else:pdf.append(r'{\small\color{black!65} '+tex(note)+r'\par}')
    pdf.append(r'\end{document}');(root/'report.tex').write_text('\n'.join(pdf))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('reports/switching-content'))
    parser.add_argument('--source',type=Path,default=Path('switching-content-received/switching-content-results'));parser.add_argument('--compile',action='store_true')
    args=parser.parse_args();build(args.root,args.source)
    if args.compile:compile_report(args.root)
