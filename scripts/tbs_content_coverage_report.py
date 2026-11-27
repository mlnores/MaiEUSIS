"""Shared figures and narrative for the repaired TBS content experiment."""
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
COLORS=('#0072B2','#D55E00','#009E73','#A34892')
SHORT=('MAB spec.','TBS spec.','Dual','Low expr.')
BASES=('task_aware','untargeted_focus')
BASE_LABELS=('Needs minus task-aware','Needs minus untargeted')


def group(d,metric,base='task_aware',stratum='all_positions',profile='all',style='socratic',processing='shared_content'):
    return next(r for r in d['groups'] if (r['scope'],r['profile'],r['style'],r['processing'],r['contrast'],r['stratum'],r['metric'])==
                ('all',profile,style,processing,'needs_focused-'+base,stratum,metric))


def fmt(x,n=3):return format(0 if abs(x)<1e-12 else x,'+.'+str(n)+'f')


def figures(f,d,old):
    counts=d['coverage']['counts'];remaining=(5,3,2,1);labels=[str(n)+' left' for n in remaining]
    f.add('coverage-opportunities','TBS: the repaired schedule reaches late states','Choices remaining, including the current choice','Socratic delivered style-states','bar',labels=labels,
          series=[{'name':'Original content test','values':[old.get(str(n)+'|socratic|True',0) for n in remaining],'color':'#8C969F'},
                  {'name':'Frozen follow-up','values':[counts['opportunity|socratic|remaining_'+str(n)] for n in remaining],'color':'#0072B2'}],pdf_height_cm=7.1)
    f.add('coverage-focus','TBS: needs focus is now selected at the intended states','Choices remaining','Socratic delivered style-states','stack',labels=labels,
          series=[{'name':title,'values':[counts.get('delivered|socratic|needs_focused|'+focus+'|remaining_'+str(n),0) for n in remaining],'color':color}
                  for focus,title,color in [('expected_gain','Expected gain','#0072B2'),('target_gap','Target gap','#D55E00'),('final_multiplier','Final multiplier','#009E73')]],pdf_height_cm=7.1)
    strata=('all_positions','remaining_5','remaining_3','remaining_2','remaining_1','target_gap_selected')
    slabels=['All slots','5 left','3 left','2 left','1 left','Gap selected']
    for metric,identifier,title,ylabel in [
        ('expected_immediate_gain','coverage-expected','TBS: immediate expected content effect','Expected immediate points per probe'),
        ('realized_gain','coverage-realized','TBS: immediate realized content effect','Realized immediate points per probe'),
        ('block_attained_after_single_prompt','coverage-block-attainment','TBS: block attainment after one prompt','Conditional block-attainment difference (pp)'),
        ('block_score_after_single_prompt','coverage-block-score','TBS: final block score after one prompt','Final block-score points per branch')]:
        f.add(identifier,title,'Opportunity stratum; gap selected is conditional',ylabel,'bar',labels=slabels,
              series=[{'name':label,'values':[group(d,metric,base,s)['mean_effect'] for s in strata],'color':color}
                      for base,label,color in zip(BASES,BASE_LABELS,('#0072B2','#D55E00'))],zero=True,pdf_height_cm=7.1)
    for metric,identifier,title,ylabel in [
        ('expected_immediate_gain','coverage-profile-expected','Target-gap states: immediate effects by profile','Expected immediate points per probe'),
        ('block_attained_after_single_prompt','coverage-profile-block','Target-gap states: block attainment by profile','Conditional block-attainment difference (pp)')]:
        f.add(identifier,title,'Historical profile',ylabel,'bar',labels=list(SHORT),
              series=[{'name':label,'values':[group(d,metric,base,'target_gap_selected',p)['mean_effect'] for p in PROFILES],'color':color}
                      for base,label,color in zip(BASES,BASE_LABELS,('#0072B2','#D55E00'))],zero=True,pdf_height_cm=7.1)
    for base,suffix in zip(BASES,('task-aware','untargeted')):
        series=[]
        for p,color in zip(PROFILES,COLORS):
            rows=[r for r in d['individual'] if r['style']=='socratic' and r['processing']=='shared_content' and r['contrast']=='needs_focused-'+base and r['stratum']=='target_gap_selected' and r['profile']==p]
            people=sorted({r['participant'] for r in rows});idx={(r['participant'],r['metric']):r for r in rows}
            series.append({'name':p,'color':color,'x':[idx[(person,'expected_immediate_gain')]['mean_effect'] for person in people],
                           'y':[idx[(person,'block_attained_after_single_prompt')]['mean_effect'] for person in people],
                           'text':[person.replace('reconstructed_','')+'; gap states='+str(idx[(person,'expected_immediate_gain')]['evaluated_states']) for person in people]})
        f.add('coverage-tradeoff-'+suffix,'Target-gap states: needs minus '+suffix,'Immediate expected-gain difference (points)',
              'Conditional block-attainment difference (pp)','scatter',series=series,zero=True,xzero=True,pdf_height_cm=7.1)
    metrics=('expected_immediate_gain','realized_gain','block_attained_after_single_prompt','block_score_after_single_prompt')
    f.add('coverage-directions','Needs minus task-aware: actor directions at target-gap states','Separate outcome measures','Actors after six-repetition averaging','stack',
          labels=['Expected gain','Realized gain','Block attained','Block score'],
          series=[{'name':title,'values':[group(d,metric,stratum='target_gap_selected')[label] for metric in metrics],'color':color}
                  for label,title,color in [('better','Higher','#009E73'),('same','Equal','#AEB7C0'),('worse','Lower','#D55E00')]],pdf_height_cm=7.1)
    people=sorted({r['participant'] for r in d['individual']},key=lambda person:(PROFILES.index(next(r['profile'] for r in d['individual'] if r['participant']==person)),person))
    idx={(r['participant'],r['contrast'],r['metric']):r for r in d['individual'] if r['style']=='socratic' and r['processing']=='shared_content' and r['stratum']=='target_gap_selected'}
    for metric,suffix,title,unit in [('expected_immediate_gain','expected','Expected immediate gain','points'),('block_attained_after_single_prompt','block','Block target attainment','pp')]:
        z=[[idx[(person,'needs_focused-'+base,metric)]['mean_effect'] for base in BASES] for person in people];limit=max(abs(v) for row in z for v in row) or 1
        f.add('coverage-individual-'+suffix,'Target-gap states: '+title,'Content comparison','Actor and historical profile','heatmap',
              labels=['Needs minus task-aware','Needs minus untargeted'],
              rows=[person.replace('reconstructed_','')+' / '+SHORT[PROFILES.index(idx[(person,'needs_focused-task_aware',metric)]['profile'])] for person in people],
              z=z,zmin=-limit,zmax=limit,cell_text=False,unit=unit,height=1500)


def sections(d):
    def s(identifier,title,paragraphs,figures=(),tab=None,notes=()):
        return {'id':identifier,'title':title,'paragraphs':paragraphs,'figures':list(figures),'table':tab,'notes':list(notes)}
    g=lambda metric,base='task_aware',stratum='all_positions':group(d,metric,base,stratum)
    headline=[]
    for base,label in zip(BASES,('Task-aware','Untargeted')):
        headline.append([label,fmt(g('expected_immediate_gain',base)['mean_effect']),fmt(g('realized_gain',base)['mean_effect']),
                         fmt(g('block_attained_after_single_prompt',base)['mean_effect'],4),fmt(g('block_score_after_single_prompt',base)['mean_effect'])])
    profile_rows=[]
    for p in PROFILES:
        x=group(d,'expected_immediate_gain',stratum='target_gap_selected',profile=p)
        y=group(d,'block_attained_after_single_prompt',stratum='target_gap_selected',profile=p)
        profile_rows.append([p,x['actors'],x['evaluated_states'],fmt(x['mean_effect']),fmt(y['mean_effect']),f"{y['better']}/{y['same']}/{y['worse']}"])
    return [
        s('coverage-design','TBS follow-up: coverage repair and matched design',[
            'A separate frozen TBS follow-up completed all 360 packages for the same 60 actors and six repetitions. Common opportunities now occur with five, three, two and one choices remaining. Calibration, actor parameters and original unassisted histories are unchanged. The earlier full-session results and their interpretation remain separate.',
            'The follow-up contains 69,120 scheduled style-states: 34,560 per style. Each content variant shares the same candidate, graph gate, exposure, alternatives, receptiveness 0.6 and random draws within style. The periodic filter is overridden only inside each independent content probe; it does not change the live policy or impose consecutive prompts on the anchor.',
            'Target-gap focus was selected 3,429 times at three choices remaining and 3,397 times at two, in each style: 6,826 per style. Expected gain accounts for 19,094 needs-focused states per style; final multiplier accounts for 6,684 direct and 8,640 Socratic states. All 34,560 Socratic opportunities and 32,604 direct opportunities are delivered. Content variants have identical exposure within each style.',
            'The prelaunch gate passed on four development fixtures and remains bound to this manifest. In the completed run, 6,780 of the 6,826 Socratic target-gap selections produce a different choice distribution from task-aware content. The other 46 are a genuine focus change without a distribution change; labels alone are not counted as a processing effect.',
            'Content is processed through the same authored response map for all three selection rules. Expected-gain focus assigns attention in proportion to displayed probability times gain. Target-gap focus weights that quantity by how closely the available gain matches the remaining gap divided by the remaining choices. This is a local heuristic, not an optimal future target-attainment policy. It does not interpret natural-language wording. The response map, receptiveness and selector thresholds were fixed before the follow-up.'
        ],['coverage-opportunities','coverage-focus']),
        s('coverage-immediate','TBS follow-up: immediate content effects',[
            'Across all delivered Socratic opportunities, needs-focused minus task-aware content gives +0.060 expected immediate points and +0.055 realized points per probe. Expected gain improves for 51/60 actors and declines for nine; realized gain is higher for 28, equal for one and lower for 31. These are descriptive effects under the frozen response model, not evidence of human benefit.',
            'At states where the public selector chooses target-gap review, the actor-weighted changes relative to task-aware content are +0.326 expected points and +0.385 realized points per probe. Relative to untargeted content they are +0.155 and +0.389. Conditioning on this prespecified selector stratum changes the estimand and the distribution of states; it does not describe every opportunity.',
            'Across all slots, needs-focused minus untargeted content instead gives -0.181 expected points and -0.203 realized points per probe. Untargeted focus sometimes chooses target-gap processing with five choices remaining, where needs-focused and task-aware content both select expected gain. Thus a local advantage in selected late states does not establish that this needs-selection rule is best overall. Immediate gain also omits the eventual target and final multiplier.'
        ],['coverage-expected','coverage-realized'],(['Needs minus control','Expected points','Realized points','Block attained pp','Block score'],headline)),
        s('coverage-block','TBS follow-up: block completion and final-choice outcomes',[
            'After each hypothetical current choice, the fitted actor continues without further assistance until that block ends. Content variants share future random draws. These sampled, single-prompt continuations are distinct from analytic expected immediate gain and from full-session repeated-assistance policies. Overlapping probes are never added into a task score.',
            'Across all Socratic slots, needs minus task-aware changes block attainment by -0.0087 percentage points and final block score by +0.006 points per branch. Against untargeted content the differences are +0.0116 pp and -0.682 points. These near-zero attainment contrasts provide no aggregate block-attainment advantage for needs targeting in this run.',
            'Within target-gap-selected states, needs minus task-aware changes block attainment by -0.047 pp and block score by -0.039 points. Attainment improves for 15 actors, ties for 26 and worsens for 19. Expected immediate gain can rise while eventual attainment stays unchanged or declines; horizon, available alternatives, subsequent choices and the final multiplier make the objectives different.',
            'Final-choice target probability is defined only when one choice remains. All content variants then use final-multiplier focus, so both content contrasts are exactly zero. Earlier positions are missing for this measure, not zero. Only the original A anchor has a full-task score in this follow-up; no assisted full-task score is estimated.'
        ],['coverage-block-attainment','coverage-block-score']),
        s('coverage-profiles','TBS follow-up: profile and individual heterogeneity',[
            'All four historical profiles have a positive mean immediate expected-gain contrast for needs versus task-aware content in target-gap-selected states. The corresponding block-attainment contrast is positive only for Dual-regime (+0.395 pp); the MAB-specialised, TBS-specialised and Low-expression means are negative. The profile sizes are 20, 23, 10 and seven, and the state denominators differ.',
            'The plots and table use equal actor weights after pooling each actor\'s eligible states over six repetitions. State counts are exposure denominators, not independent participants. Every actor has eligible target-gap states, but their frequency differs. Internal development/evaluation summaries are provided in the CSV data; neither subgroup is new external validation.',
            'Individual effects show improvement, equality and interference within the same profile. The scatterplots relate immediate expected-gain changes to conditional block-attainment changes without mixing their units. They support examining individual response rules, but they do not justify assigning a support style from a profile label or selecting an optimal policy after observing these outcomes.',
            'This is a test of the existing behavior-selected needs focus under matched opportunities. Historical profile information remains a weak prior; the run adds neither a new profile-specific response model nor wording adapted to each person. It therefore does not settle the broader question of what person-specific guidance humans would understand or benefit from.'
        ],['coverage-profile-expected','coverage-profile-block'],(['Profile','Actors','Gap states','Expected points','Block pp','Higher/equal/lower'],profile_rows)),
        s('coverage-tradeoffs','TBS follow-up: immediate gain and target attainment can diverge',[
            'Each point is one actor, averaged over its selected target-gap states across six repetitions. A point to the right of zero has higher expected immediate gain with needs-focused content; above zero means more target attainment in the sampled block continuations. Positive x with zero or negative y is not an error: the two outcomes answer different questions. No new human observations or independent participants are introduced.'
        ],['coverage-tradeoff-task-aware','coverage-tradeoff-untargeted']),
        s('coverage-controls','TBS follow-up: controls, verification and conclusion',[
            'All direct content contrasts remain exactly zero under both processing assumptions: the structured direct response still targets the same recommended option. All focus-ignored reference contrasts remain exactly zero in both styles. These controls include probabilities, choices, immediate outcomes and sampled block completion; they verify implementation consistency, not that wording cannot matter to humans.',
            'The local streaming audit verified all 463 inner export files, all result seals and the prelaunch gate. It replayed 69,120 A trials and 69,120 style-specific probes with the archived runtime, including public focus inputs, graph candidates, response distributions and single-prompt block continuations. All 360 anchors match the original source; 34,560 old-position content checks reproduce the earlier exposure and immediate effects. All actor/group aggregates were recomputed. Graph frames and labels were validated; the full ontology reasoning engine was not rerun.',
            'The repair resolves the earlier coverage problem: TBS now has a nontrivial matched content test. It shows small immediate-gain changes but no aggregate improvement in block target attainment, and no overall superiority over both content controls. A next full-session experiment should keep content and delivery as separate factors, make target-attainment-sensitive processing explicit, and assess improvement and interference separately. New response rules must be evaluated in another frozen run, not fitted to obtain a desired result here.'
        ],['coverage-directions'],notes=['Follow-up manifest SHA-256: '+d['manifest_sha256']]),
        s('coverage-individuals','TBS follow-up: individual effects appendix',[
            'Every actor is shown for both content controls within the prespecified target-gap-selected stratum. The expected-gain heatmap uses immediate points and the attainment heatmap uses conditional percentage points. Exact values, state denominators, profile and split summaries, and per-package effects are provided in the accompanying CSV tables.'
        ],['coverage-individual-expected','coverage-individual-block'])
    ]


def revise(previous,d):
    byid={s['id']:s for s in previous}
    byid['summary']['paragraphs'][0]='The original full-session study compares assistance mechanisms for 60 empirically reconstructed actors across MAB and TBS. All 360 original scientific packages completed: 6,480 comparison sessions and 720 calibrations. Each actor contributes six matched repetitions per task and condition. Repetitions are averaged within actors; the cohort contains 60 people, not 6,480 independent participants. The new TBS content follow-up reuses the same cohort.'
    byid['summary']['paragraphs'][2]='Reconstruction limitations remain: empirical MAB differences are only partly preserved, and the latent TBS candidate\'s small predictive improvement does not extend to the previously examined evaluation subgroup. The TBS follow-up now repairs the missing content coverage. Needs-focused Socratic content changes immediate expected gain by +0.060 points versus task-aware content, but block attainment by -0.0087 pp; this does not establish an aggregate targeting advantage.'
    byid['content']['notes']=['The original results above are retained unchanged. The separate frozen follow-up below now covers two and three choices remaining; it tests conditional single-prompt effects, not new full-session assisted outcomes.']
    byid['content']['title']='Original study: matched-state content effects and controls'
    byid['content']['paragraphs'][3]='In the original test, '+byid['content']['paragraphs'][3][0].lower()+byid['content']['paragraphs'][3][1:]
    byid['integrity']['title']='Original study: verification and reproducibility'
    byid['next']['paragraphs'][1]='The separate TBS coverage follow-up is complete. It reaches both target-gap states and reproduces the earlier positions. The result calls for better alignment between selected needs, modeled processing and the final target objective; merely reaching the previously missing focus does not produce an overall block-attainment advantage. Retain both content controls, matched exposure and focus-ignored processing when testing any revised mechanism.'
    added=sections(d);pos=previous.index(byid['content'])+1
    return previous[:pos]+added[:-1]+previous[pos:]+added[-1:]


def pdf_pages(d,paragraphs,latex_table,tex):
    pages=[]
    def page(title,identifier,indices,charts=(),table=None,note=None):
        pages.append(r'\clearpage\heading{'+title+'}')
        pages.append(paragraphs(identifier,indices))
        if table:pages.append(latex_table(*table))
        for name,caption in charts:pages.append(r'\chart{'+name+'}{'+caption+'}')
        if note:pages.append(r'{\small '+tex(note)+r'\par}')
    page('TBS follow-up: repaired content coverage','coverage-design',[0,2],
         [('coverage-opportunities','Original and repaired opportunities'),('coverage-focus','Actual selected focus at each remaining-choice count')],
         note='Preflight required both focus selection and a genuine Socratic response difference. Each probe is an independent branch on an unassisted history.')
    page('TBS follow-up: immediate content effects','coverage-immediate',[0,1],
         [('coverage-expected','Expected immediate gain: all slots and conditional strata'),('coverage-realized','Realized immediate gain under shared random draws')])
    page('TBS follow-up: sampled block outcomes','coverage-block',[0,1],
         [('coverage-block-attainment','Target attainment after one prompt and unaided continuation'),('coverage-block-score','Final block score, including the final multiplier')])
    page('TBS follow-up: profile differences','coverage-profiles',[0,1],
         [('coverage-profile-expected','Target-gap-selected states: immediate expected gain'),('coverage-profile-block','Target-gap-selected states: block target attainment')])
    page('TBS follow-up: profile contrasts and scope','coverage-profiles',[2,3],
         table=(sections(d)[3]['table'][0],sections(d)[3]['table'][1],None,r'\footnotesize'),
         note='The table compares needs-focused with task-aware content in target-gap-selected states. Higher/equal/lower counts refer to actor-level block attainment. State counts are not independent sample sizes.')
    page('TBS follow-up: individual trade-offs','coverage-tradeoffs',[0],
         [('coverage-tradeoff-task-aware','Needs minus task-aware: every actor'),('coverage-tradeoff-untargeted','Needs minus untargeted: every actor')])
    page('TBS follow-up: controls and interpretation','coverage-controls',[0],
         [('coverage-directions','Higher, equal and lower actor means by outcome')],
         note='Within target-gap-selected states, attainment is higher for 15 actors, equal for 26 and lower for 19 versus task-aware content. All final-choice probability contrasts are zero; earlier probabilities are missing, not zero.')
    pages.append(paragraphs('coverage-controls',[2]))
    pages.append(paragraphs('coverage-design',[4]))
    page('TBS follow-up: verification and numerical summary','coverage-controls',[1],
         table=(sections(d)[1]['table'][0],sections(d)[1]['table'][1],None,r'\footnotesize'),
         note='Summary rows above pool all Socratic slots within each actor, then weight the 60 actors equally. Block attainment is in percentage points; all other columns are points. These are not assisted full-task scores.')
    pages.append(paragraphs('coverage-block',[2,3]))
    pages.append(r'{\footnotesize Follow-up manifest: \texttt{\seqsplit{'+d['manifest_sha256']+r'}}\par}')
    return pages
