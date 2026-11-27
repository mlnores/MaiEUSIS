#!/usr/bin/env python3
"""Offline scientific figures from the separate fidelity/latent/assistance outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from html import escape
import plotly.graph_objects as go

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
COLORS=('#0072B2','#D55E00','#009E73','#A34892')


def build(output,fidelity=None,latent=None,assistance=None):
    root=Path(output);root.mkdir(parents=True,exist_ok=True);fragments=[];charts={};inputs={};first=True
    def read(path):
        path=Path(path);inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return json.loads(path.read_text())
    def chart(fig,identifier):
        nonlocal first
        fig.update_layout(template='plotly_white',font=dict(family='Arial',size=13),margin=dict(l=80,r=30,t=80,b=110))
        charts[identifier]=json.loads(fig.to_json())
        result=fig.to_html(full_html=False,include_plotlyjs=first,div_id=identifier,
            config=dict(displaylogo=False,responsive=True,toImageButtonOptions=dict(format='svg',filename=identifier)))
        first=False;return '<div class="chart">'+result+'</div>'
    if fidelity:
        d=read(Path(fidelity)/'analysis.json')
        fragments.append('<h2>Unassisted MAB fidelity</h2><p>Completed actors: '+str(d['actors_completed'])+'/'+str(d['actors_expected'])+'. Fresh-run variability and model discrepancies are separate from assistance effects. Sensitivity substitutions do not select revised actors or cover fit uncertainty.</p>')
        rows=[r for r in d['groups'] if r['scope']=='all' and r['variant']=='original' and r['profile']!='all']
        if rows:
            fig=go.Figure()
            for name,key,color in [('Empirical','empirical_score','#687782'),('Fresh unassisted mean','simulation_score','#0072B2')]:
                fig.add_trace(go.Bar(x=[r['profile'] for r in rows],y=[r[key] for r in rows],name=name,marker_color=color))
            fig.update_layout(title='Original actors: empirical versus fresh unassisted MAB',yaxis_title='Total reward points / 200 trials')
            fragments.append(chart(fig,'mab-groups'))
        fig=go.Figure()
        for profile,color in zip(PROFILES,COLORS):
            rs=[r for r in d['individual'] if r['profile']==profile]
            if not rs:continue
            fig.add_trace(go.Scatter(x=[r['empirical_score'] for r in rs],y=[next(s['mean'] for s in r['sensitivities'] if s['variant']=='original' and s['metric']=='score') for r in rs],
                mode='markers',text=[r['participant'] for r in rs],name=profile,marker=dict(color=color)))
        fig.update_layout(title='Individual MAB reconstruction',xaxis_title='Empirical reward',yaxis_title='Mean fresh unassisted reward')
        fragments.append(chart(fig,'mab-individual'))
        if d['dual_low_sensitivities']:
            rs=d['dual_low_sensitivities'];fig=go.Figure(go.Bar(x=[r['variant'] for r in rs],y=[r['mean_dual_minus_low'] for r in rs]))
            fig.add_hline(y=2070,line_dash='dash',annotation_text='Empirical difference +2,070')
            fig.add_hline(y=0,line_color='#444');fig.update_layout(title='MAB mechanism sensitivities',yaxis_title='Dual-regime minus Low-expression reward')
            fragments.append(chart(fig,'mab-sensitivities'))
    if latent:
        d=read(Path(latent)/'analysis.json');rs=d['individual']
        fragments.append('<h2>TBS latent-pair candidate</h2><p>Candidate actor fits remain separate from original actors. Choice predictions marginalize pairs before seeing the current gain. Missing-choice marginalization is an explicit sensitivity, not a recovered action record. Completed: '+str(d['actors'])+'.</p>')
        fig=go.Figure()
        for profile,color in zip(PROFILES,COLORS):
            selected=[r for r in rs if r['profile']==profile]
            fig.add_trace(go.Scatter(x=[r['participant'] for r in selected],y=[r['mean_choice_log_loss_change'] for r in selected],mode='markers',name=profile,marker_color=color))
        fig.add_hline(y=0);fig.update_layout(title='Chronological TBS prediction: candidate minus legacy',yaxis_title='Mean choice log-loss difference (negative is better)',xaxis_title='Participant')
        fragments.append(chart(fig,'tbs-prediction'))
    if assistance:
        d=read(Path(assistance)/'analysis.json')
        fragments.append('<h2>Support comparisons</h2><p>'+escape(d['notice'])+'</p><p>Execution complete: '+str(d['execution_complete'])+'; engineering: '+str(d['engineering'])+'. Prompt differences are descriptive; content and timing are not experimentally isolated.</p>')
        for task in ('MAB','TBS'):
            rows=[r for r in d['groups'] if r['scope']=='all' and r['profile']=='all' and r['task']==task and r['contrast'].endswith('-A')]
            fig=go.Figure(go.Bar(x=[r['contrast'] for r in rows],y=[r['mean_effect'] for r in rows],marker_color=['#0072B2' if r['mean_effect']>=0 else '#D55E00' for r in rows]))
            fig.add_hline(y=0);fig.update_layout(title=task+': benefit or interference relative to A',yaxis_title='Reward points' if task=='MAB' else 'Target-attainment percentage points')
            fragments.append(chart(fig,task.lower()+'-benefit'))
            fig=go.Figure()
            for label,key,color in [('Better','better','#009E73'),('Same','same','#999999'),('Worse','worse','#D55E00')]:
                fig.add_trace(go.Bar(x=[r['contrast'] for r in rows],y=[r[key] for r in rows],name=label,marker_color=color))
            fig.update_layout(title=task+': individual direction of effect',barmode='stack',yaxis_title='Actors, after averaging repetitions')
            fragments.append(chart(fig,task.lower()+'-directions'))
            fig=go.Figure()
            for profile,color in zip(PROFILES,COLORS):
                rs=[r for r in d['individual_results'] if r['task']==task and r['profile']==profile and r['contrast'] in ('E_needs-C','F_needs-D')]
                fig.add_trace(go.Scatter(x=[r['mean_prompt_difference'] for r in rs],y=[r['mean_effect'] for r in rs],mode='markers',
                    text=[r['participant']+' '+r['contrast'] for r in rs],name=profile,marker_color=color))
            fig.add_hline(y=0);fig.add_vline(x=0);fig.update_layout(title=task+': needs-focused versus generic support',xaxis_title='Prompt-count difference',yaxis_title='Reward-point effect' if task=='MAB' else 'Target-attainment percentage-point effect')
            fragments.append(chart(fig,task.lower()+'-burden'))
        probes=d.get('content_probe_analysis')
        if probes:
            fragments.append('<h2>Matched-state content comparison</h2><p>'+escape(probes['limits'])+'</p><p>Generic, needs-focused and untargeted content share identical pre-choice state, alternatives, prompt opportunities, eligibility, delivered count and receptiveness. The same focus-to-response map applies to all labels. These are conditional one-step effects, separate from full-session effects above.</p>')
            for task,metric,scale,label in [('MAB','expected_immediate_gain',1,'Expected immediate reward points'),('TBS','expected_immediate_gain',1,'Expected immediate gain points'),('TBS','final_target_probability',100,'Final-trial target probability difference (percentage points)')]:
                fig=go.Figure()
                for baseline,color in [('task_aware','#0072B2'),('untargeted_focus','#D55E00')]:
                    rows=[r for r in probes['groups'] if r['scope']=='all' and r['profile']!='all' and r['task']==task and r['style']=='socratic' and r['processing']=='shared_content' and r['metric']==metric and r['contrast']=='needs_focused-'+baseline]
                    fig.add_trace(go.Bar(x=[r['profile']+' (n='+str(r['actors'])+')' for r in rows],y=[scale*r['mean_effect'] for r in rows],name='Needs minus '+baseline,marker_color=color))
                fig.add_hline(y=0);fig.update_layout(title=task+': matched Socratic content, '+metric,yaxis_title=label)
                fragments.append(chart(fig,task.lower()+'-matched-'+metric))
            fragments.append('<p>Direct wording-only contrasts and the reference-processing sensitivity have structurally zero content effects in this model. They are retained as negative controls. Actor denominators above include actors with eligible matched states; states are averaged within actor and are not independent participants.</p>')
        preservation=d.get('preservation_results',[])
        for contrast in ('E_needs-A','F_needs-A'):
            if not preservation:break
            fig=go.Figure()
            for profile,color in zip(PROFILES,COLORS):
                rows=[r for r in preservation if r['contrast']==contrast and r['profile']==profile]
                fig.add_trace(go.Scatter(x=[r['MAB_effect_points'] for r in rows],y=[r['TBS_effect_percentage_points'] for r in rows],mode='markers',name=profile,
                    text=[r['participant']+'; weaker task by baseline core z-score: '+str(r['weaker_task']) for r in rows],marker_color=color))
            fig.add_hline(y=0);fig.add_vline(x=0);fig.update_layout(title=contrast+': benefit and preservation across tasks',xaxis_title='MAB reward-point effect',yaxis_title='TBS target-attainment percentage-point effect')
            fragments.append(chart(fig,'preservation-'+contrast))
    if not inputs:raise ValueError('Supply at least one result directory')
    document='<!doctype html><html><head><meta charset="utf-8"><title>Fidelity and needs-focused support</title><style>body{max-width:1150px;margin:36px auto;font:16px/1.55 Arial;color:#203040;padding:0 18px}.chart{min-height:540px;margin:30px 0}h1,h2{line-height:1.2}p{max-width:1000px}</style></head><body><h1>Fidelity and needs-focused support pilot</h1><p>Separate analyses of unassisted reconstruction and assistance. Repetitions are Monte Carlo runs, not extra participants. Profiles and response assumptions do not establish human benefit. Partial or engineering outputs must not be interpreted as a completed scientific experiment.</p>'+''.join(fragments)+'</body></html>'
    (root/'report.html').write_text(document)
    (root/'chart_data.json').write_text(json.dumps(charts,allow_nan=False))
    (root/'report_audit.json').write_text(json.dumps({'inputs':inputs,'figures':len(charts),'report_sha256':hashlib.sha256(document.encode()).hexdigest(),
        'scope':'Numeric Plotly source specifications retained; no claim of native browser visual QA.'},indent=2)+'\n')
    return root/'report.html'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    for name in ('fidelity','latent','assistance'):p.add_argument('--'+name,type=Path)
    a=p.parse_args();print(build(a.output_dir,a.fidelity,a.latent,a.assistance))
