#!/usr/bin/env python3
"""A short, traceable case study of changed intervention content."""
import argparse
import html
import json
import shutil
from pathlib import Path

from needs_60_report import Figures, compile_report, latex_table, tex, num, table


def build(root):
    d=json.loads((root/'data/case.json').read_text());g=d['effects']['task_aware'];t=d['effects']['individual_targeted'];u=d['effects']['untargeted']
    assert d['verification']['native_graph_rebuilt'] and d['selection']['cases_meeting_all_illustration_criteria']==1
    f=Figures(root)
    f.add('choice-probabilities','The focus changes the modeled response','Available MAB option','Choice probability given a response (%)','bar',
          labels=[x.upper() for x in d['choices']],series=[dict(name=label,color=color,values=[100*x for x in values]) for label,color,values in [
              ('Generic','#0072B2',g['probabilities'][0]),('Personalised','#009E73',t['probabilities'][0])]],pdf_height_cm=6.1)
    def running(rows):
        values=[0]
        for row in rows:values.append(values[-1]+row[2])
        return values
    generic=running(d['trajectories']['task_aware']);targeted=running(d['trajectories']['individual_targeted'])
    delta=[b-a for a,b in zip(generic,targeted)]
    assert delta[:80]==[0]*80 and delta[80:]==[200]*121
    f.add('score-difference','One changed choice produces a 200-point final difference','Completed MAB choices','Personalised minus generic cumulative points','scatter',
          series=[dict(name='Personalised minus generic',color='#009E73',x=list(range(201)),y=delta,mode='lines')],zero=True,pdf_height_cm=5.4)
    f.save()
    h=d['human_summary_first150'];r=d['current_public_summary']
    evidence=[['Switching',f"{h['switches']}/{h['adjacent_pairs']} ({100*h['switch_rate']:.1f}%)",f"{r['switches']}/{r['adjacent_pairs']} (100%)"],
              ['Switching after a gain',f"{h['switches_after_gain']}/{h['positive_pairs']} ({100*h['switch_after_gain_rate']:.1f}%)",f"{r['switches_after_gain']}/{r['positive_pairs']} (100%)"]]
    outcomes=[['No assistance','RED1',num(d['baseline_expected_points'],3),'0','10,600'],
              *[[name,e['immediate_choice'].upper(),num(e['expected_immediate_gain'],3),num(e['immediate_gain'],0),num(e['final_primary'],0)]
                for name,e in [('Generic',g),('Personalised',t),('Untargeted',u)]]]
    context=d['individual_all_anchors_context']['mean_effect']
    # All published text and values also serve the offline HTML report.
    lead='Yes: a recorded human switching tendency changes the issue addressed by the assistant, at the same prompt opportunity. The personalised question asks for evidence before switching again; generic guidance reviews reward and decision history broadly.'
    question='Could we use one behaviour from the human data to show concretely how profile-informed support would change what the assistant addresses?'
    introduction=[
        'H is the history-enhanced model of the simulated participant in the multi-armed bandit (MAB) task, where the participant repeatedly chooses among six options with uncertain rewards. It is a model of the user, not an AI support style or a participant profile.',
        'Fitted to recorded human trials, H learns option values from rewards and adds three influences on choice: a tendency to repeat or switch independently of reward, how that tendency changes after feedback, and attraction to or avoidance of less-sampled options. These influences can have either sign. This makes H suitable for illustrating support focused on switching. The simulated response to AI guidance is a separate, explicitly assumed mechanism.'
    ]
    sections=[dict(title='The human behaviour becomes the focus of support',paragraphs=[lead,
        'The case is E011, historically classified as TBS-specialised. In the first 150 recorded human MAB trials, this person switched on 145 of 148 valid adjacent transitions, including 71 of 73 transitions after a gain. This is an observed individual tendency, rather than a four-profile script.',
        'Before choice 80 of the second simulated repetition, the reconstructed H actor again shows frequent switching: every valid transition in the latest 24 trials is a switch, including all ten following gains. Both evidence windows pass the frozen 75% thresholds and minimum-count requirements. The individual-targeted condition therefore selects repetition review rather than balanced review.',
        'At choice 79, RED3 returned +200 points. It is also first in the assistant\'s public estimated-reward ranking: 86.956 points versus RED1\'s 66.667. Their approximate uncertainty intervals overlap; this supports examining the evidence, not claiming RED3 is certainly superior.'
    ],tables=[(['Observed behaviour','Human trials 1-150','Current simulated trials 56-79'],evidence)],figures=[]),
    dict(title='What happened in this single matched run',paragraphs=[
        'One Socratic cue is delivered just before choice 80; there are no later prompts in either continuation. The shared score is 3,800 points. Both branches use the same accepted pair (RED3 and RED1), public evidence, random streams, receptiveness 0.6 and processing strength 0.5.',
        f"Personalisation raises the modeled probability of retaining RED3 from {100*g['probabilities'][0][5]:.2f}% to {100*t['probabilities'][0][5]:.2f}% and lowers RED1 from {100*g['probabilities'][0][3]:.2f}% to {100*t['probabilities'][0][3]:.2f}%. The same random draw then yields RED1 under generic guidance and RED3 under personalised guidance. Probabilities are conditional on responding; omissions use the unchanged response model."
    ],tables=[(['Branch','Choice 80','Expected next points','Realised next points','Final points'],outcomes)],figures=['choice-probabilities','score-difference']),
    dict(title='Why this answers the question, and what it establishes',paragraphs=[
        'The content difference is substantive: generic support addresses rewards, repetition, feedback and sampling together; personalised support concentrates on whether another switch is justified given this person\'s observed tendency. The opportunity and comparison options stay the same. An untargeted sampling-history cue chooses RED1 and also finishes on 10,600 points.',
        'The human data inform which issue to address. The current public behaviour determines whether that historical tendency is relevant now. The profile label is a reporting descriptor; it is not the rule that makes every TBS-specialised person receive the same question.',
        'The accepted comparison comes from the native ontology and argumentation graph. The switching-focused question is an additional authored content-selection layer, attached after the common graph and delivery gate. It is not a new graph proof that switching is harmful. The native candidate\'s personalisation flag remains off because the experiment holds its original delivery adaptation constant.',
        'The simulated response is also explicit. H includes learned values and separate repetition, reward-history and sampling terms. At strength 0.5, generic review attenuates each history term by one sixth; the personalised review attenuates the repetition term by one half. The reviewed distribution uses the same two options and is mixed with unaided choice at receptiveness 0.6. The actor does not interpret the wording, and no reward or learning parameter is changed.',
        'The immediate expected reward increases from 58.680 to 61.949 points (+3.269). The realised next reward increases from 0 to 200. Only choice 80 and its reward differ; all subsequent choices and rewards match. The +200 advantage therefore persists to the final score: 10,800 versus 10,600.',
        f'This is a post-hoc explanatory example, selected from existing outputs, not a new efficacy experiment. We searched the primary H / strength-0.5 records for a selected focus with the previous option in the accepted pair, generic switching versus personalised retention, and positive expected and final differences. One case met all these criteria. Across all 24 scheduled E011 anchors over six repetitions, the mean final personalised-minus-generic contrast is {context:+.2f} points; the wider pilot also does not establish a consistent extra benefit.',
        'The defensible conclusion is that a human-data-informed tendency can change what support addresses and, under the specified response model, change a choice and improve one continuation. It does not establish a diagnosed weakness or general remediation: E011 earned 14,000 points in the recorded human MAB session despite frequent switching. Nor does this case demonstrate preservation of TBS or any human response to AI wording.'
    ],tables=[],figures=[]),
    dict(title='Annex: current alternatives to the H participant model',paragraphs=[
        'The current MAB reconstruction family contains eight candidates. All learn option values from reward feedback, with separate learning rates for positive and negative prediction errors, and model choice probabilities, omissions and recorded response times. The letters identify optional additions to this shared foundation, not assistance conditions.',
        'S allows learning rates to change with persistent discrepancies between expected and observed rewards. It is a surprise-based adaptation rule, not direct evidence that a person consciously changed strategy. O adds a persistent lapse-prone response state affecting choices, omissions and response times; it is not a diagnosis of attention. H adds the three choice-history influences described at the start.'
    ],tables=[(['Model','Mechanisms beyond the shared reward-learning foundation'],[
        ['M0','None: reference model without S, O or H.'],
        ['S','Adaptive learning from persistent surprise.'],
        ['O','Persistent response state, including lapse-prone responding.'],
        ['H (used here)','Repetition/switching, feedback-modulated repetition and sampling history.'],
        ['SO','Adaptive learning plus the persistent response state.'],
        ['SH','Adaptive learning plus choice history.'],
        ['OH','Persistent response state plus choice history.'],
        ['SOH','All three additions.']
    ])],figures=[],after=[
        'In the switching-content pilot, H is the primary model and OH is the sensitivity alternative. Both provide an explicit history component on which the specified switching-focused response can act. M0, S, O, SO, SH and SOH were evaluated in the earlier reconstruction comparison; this case does not rerun the assistance comparison under them. More components do not automatically imply a better reconstruction.',
        'An older MAB model is also retained. At identical learning and choice-sensitivity parameters, M0 uses the same basic choice/value-learning rule, but its parameters were fitted anew under the shared joint observation objective and partial pooling. M0 is therefore not the unchanged legacy model. The TBS task has a separate participant model: this pilot retains its original actor, rather than treating it as another H alternative.',
        'These are candidate approximations of individual behaviour. Choosing H or OH does not change a person\'s empirical profile label, and fitting recorded choices does not validate the assumed response to AI guidance.'
    ])]
    root.mkdir(exist_ok=True)
    (root/'data/report_sections.json').write_text(json.dumps(sections,indent=2)+'\n')
    pre=r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage[margin=18mm]{geometry}\usepackage{graphicx,booktabs,tabularx,array,xcolor,microtype,seqsplit}
\usepackage[hidelinks]{hyperref}
\definecolor{Navy}{HTML}{17324D}\definecolor{Teal}{HTML}{007C83}
\definecolor{Generic}{HTML}{EDF4FA}\definecolor{Personal}{HTML}{EDF7F2}
\hypersetup{pdftitle={One human behaviour, one personalised intervention: E011},pdfauthor={Research analysis}}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.18}
\newcommand{\heading}[1]{\section*{\color{Navy}#1}}
\newcommand{\chart}[2]{\par\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth,height=#2\textheight,keepaspectratio]{figures/#1.pdf}\end{minipage}\par}
\begin{document}
{\LARGE\bfseries\color{Navy} One behaviour, one personalised intervention\par}
{\small E011 | MAB H | Second repetition (stored index 1) | Choice 80 | Socratic support\par}
\begin{quote}\itshape '''+tex(question)+r'''\end{quote}
'''
    # Define H before the motivating question and case description.
    pre=pre.replace(r'\begin{quote}',r'\textbf{What H means.} '+tex(introduction[0])+'\n\n'+tex(introduction[1])+'\n'+r'\begin{quote}',1)
    p=[pre,r'\heading{The human behaviour becomes the focus of support}']
    p.extend(tex(x)+'\n' for x in sections[0]['paragraphs'][:2]);p.append(latex_table(*sections[0]['tables'][0],cols='l X X'))
    p.extend(tex(x)+'\n' for x in sections[0]['paragraphs'][2:])
    p.append(r'\textbf{Same pair and one prompt in both branches. Different issue addressed:}\par')
    for color,title,message in [('Generic','Task-aware generic: balanced review',g['message']),('Personal','Personalised: examine the reason for switching',t['message'])]:
        p.append(r'\noindent\colorbox{'+color+r'}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{\textbf{'+tex(title)+r'}\par\medskip\itshape '+tex(message)+r'\par}}\par')
    p.append(r'\medskip{\large\bfseries\color{Teal} In this continuation: RED3 retained; +200 final points.\par}')
    p.append(r'{\small Personalised final reward 10,800; generic and unassisted 10,600. This is an illustrative single case, not an average treatment effect.\par}')
    p.extend([r'\clearpage',r'\heading{What happened in this single matched run}'])
    p.extend(tex(x)+'\n' for x in sections[1]['paragraphs']);p.append(latex_table(*sections[1]['tables'][0],cols='l l r r r',size=r'\footnotesize'))
    p.append(r'\chart{choice-probabilities}{.27}')
    p.append(tex('Expected gain is an evaluator calculation using the frozen state, not information supplied to the assistant. A +200 realised next reward is not the same quantity as a +3.269 expected next-reward difference.')+'\n')
    p.append(r'\chart{score-difference}{.25}')
    p.append(tex('Both histories are identical through choice 79. At choice 80 generic chooses RED1 (0 points), personalised chooses RED3 (+200). Choices and rewards from 81 through 200 are identical; the final difference remains +200.')+'\n')
    p.extend([r'\clearpage',r'\heading{Why this answers the question, and what it establishes}'])
    p.extend(tex(x)+'\n' for x in sections[2]['paragraphs'])
    p.append(r'\textbf{Traceability and checks.} '+tex('The existing package was numerically replayed, including all its continuations. For this selected state the complete native ontology/argumentation graph, public participant snapshot and common candidates were rebuilt and matched exactly. The historical and current switching summaries were independently recomputed. No new seed, intervention rule or frozen outcome was introduced.')+'\n')
    p.append(r'{\footnotesize Source: \texttt{jobs/reconstructed\_E011-r1.json.gz}; choice 80; H; Socratic; strength 0.5. Full evidence, probabilities, branch histories, selection inventory and checks are supplied beside this report.\par}')
    p.append(r'{\scriptsize Frozen manifest: \texttt{\seqsplit{'+d['manifest_sha256']+r'}}\par Source package SHA-256: \texttt{\seqsplit{'+d['source_package_sha256']+r'}}\par}')
    annex=sections[3]
    p.extend([r'\clearpage',r'\heading{'+tex(annex['title'])+'}'])
    p.extend(tex(x)+'\n' for x in annex['paragraphs'])
    p.append(latex_table(*annex['tables'][0],cols='p{25mm} X'))
    p.extend(tex(x)+'\n' for x in annex['after'])
    p.append(r'{\small Model definitions: \texttt{mab\_dynamic.py}. The reconstruction and switching-content protocols are included in \texttt{reproduction/}.\par}')
    p.append(r'\end{document}');(root/'report.tex').write_text('\n'.join(p))
    esc=html.escape
    h=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>One personalised intervention: E011</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#233341}h1,h2{color:#17324d}blockquote{background:#eef4f7;padding:15px 20px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ccd6dc;text-align:left}.generic,.personal{padding:16px;margin:14px 0}.generic{background:#edf4fa}.personal{background:#edf7f2}.note{font-size:14px;color:#526573}</style></head><body><h1>One behaviour, one personalised intervention</h1><p>E011 · MAB H · Second repetition · Choice 80 · Socratic support</p><blockquote>'+esc(question)+'</blockquote>']
    h[0]=h[0].replace('<blockquote>','<h2>What H means</h2>'+''.join('<p>'+esc(x)+'</p>' for x in introduction)+'<blockquote>',1)
    first=True
    for i,sec in enumerate(sections):
        h.append('<h2>'+esc(sec['title'])+'</h2>');h.extend('<p>'+esc(x)+'</p>' for x in sec['paragraphs'])
        h.extend(table(*t) for t in sec['tables'])
        h.extend('<p>'+esc(x)+'</p>' for x in sec.get('after',[]))
        if i==0:
            for cls,title,message in [('generic','Generic: balanced review',g['message']),('personal','Personalised: reason for switching',t['message'])]:h.append('<div class="'+cls+'"><strong>'+esc(title)+'</strong><p>'+esc(message)+'</p></div>')
        for name in sec['figures']:
            h.append(f.plots[name].to_html(full_html=False,include_plotlyjs=first,div_id=name,config={'displaylogo':False,'responsive':True}));first=False
    h.append('<p class="note">The selected state\'s full graph and numerical continuations were replayed. No frozen results were changed. See data/case.json, data/behavioural_evidence.json and data/search_inventory.csv.</p></body></html>')
    (root/'report.html').write_text('\n'.join(h))
    rep=root/'reproduction';rep.mkdir(exist_ok=True)
    for name in ('analyze_switching_single_case.py','switching_single_case_report.py','analyze_switching_content_report.py','needs_60_report.py'):
        shutil.copy2(Path(__file__).parent/name,rep/name)
    (rep/'README.txt').write_text('From the repository root with the received archive unchanged:\n\n.venv/bin/python -B scripts/analyze_switching_single_case.py\npython3 -B scripts/switching_single_case_report.py --compile\n\nExtraction uses the archived runtime and the frozen dependency versions. The selected native graph is rebuilt and all numerical continuations of the selected package replayed. Rendering needs Plotly plus LaTeX/PGFPlots/latexmk. No new scientific run or parameter change occurs. The selection is post-hoc, for illustration.\n')
    (root/'data/model_introduction.json').write_text(json.dumps(dict(introduction=introduction,annex=annex),indent=2)+'\n')
    for name,relative in [('mab-dynamic-DESIGN.md','deployment/mab-dynamic/DESIGN.md'),('switching-content-DESIGN.md','deployment/switching-content/DESIGN.md')]:
        shutil.copy2(Path(__file__).parent.parent/relative,rep/name)
    print('Created case report with model introduction, annex and two figures.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('reports/switching-single-case'));ap.add_argument('--compile',action='store_true');args=ap.parse_args()
    build(args.root)
    if args.compile:compile_report(args.root)
