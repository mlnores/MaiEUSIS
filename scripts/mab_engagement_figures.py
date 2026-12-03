#!/usr/bin/env python3
"""Standalone scientific figures, without importing fitting code."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('H','member','status_timing','random_constant','random_time','habit_constant','habit_time')
LABELS=('H','Member','Status/RT','Random constant','Random time','Habit constant','Habit time')
COLORS=('#64748b','#2563eb','#94a3b8','#059669','#0d9488','#d97706','#db2777')


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());d=json.loads((root/'ENGAGEMENT_DIAGNOSTICS.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==hashlib.sha256((root/'summary.json').read_bytes()).hexdigest()
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.13,horizontal_spacing=.13,subplot_titles=('Future choice NLL:151–200','Future conditional RT NLL:151–200','Full-task individual score error','Full-task individual switching error','Model-implied latent occupancy on observed history','Fresh Dual-minus-Low gap'))
    def points(stats,labels,colors,row,col,title):
        fig.add_trace(go.Scatter(x=labels,y=[x['mean'] for x in stats],mode='markers',marker=dict(size=10,color=colors),showlegend=False,error_y=dict(type='data',array=[x['ci95'][1]-x['mean'] for x in stats],arrayminus=[x['mean']-x['ci95'][0] for x in stats])),row=row,col=col);fig.update_yaxes(title_text=title,row=row,col=col)
    for col,key in ((1,'choice_loss'),(2,'rt_loss')):points([s['groups']['all']['primary']['models'][v][key] for v in VARIANTS],LABELS,COLORS,1,col,'Nats; lower better')
    points([s['reconstruction'][v]['score']['MAE'] for v in VARIANTS],LABELS,COLORS,2,1,'Mean absolute individual score error');points([s['reconstruction'][v]['switch_rate']['MAE'] for v in VARIANTS],LABELS,COLORS,2,2,'Mean absolute individual switch-rate error')
    for variant in VARIANTS[3:]:
        data=d['state_summaries'][variant]['empirical_prior_by25'];fig.add_trace(go.Scatter(x=[f'{j+1}–{j+25}' for j in range(0,200,25)],y=[x['mean'] for x in data],mode='lines+markers',name=variant,line=dict(color=COLORS[VARIANTS.index(variant)]),error_y=dict(type='data',array=[x['ci95'][1]-x['mean'] for x in data],arrayminus=[x['mean']-x['ci95'][0] for x in data])),row=3,col=1)
    fig.update_yaxes(range=[0,1.05],title_text='Mean filtered prior P(lapse); full-history fit',row=3,col=1)
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];mid=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=mid,mode='markers',marker=dict(symbol='line-ew',size=8,color='#94a3b8'),showlegend=False,error_y=dict(type='data',array=[b-a for a,b in zip(mid,hi)],arrayminus=[a-b for a,b in zip(mid,lo)])),row=3,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=3,col=2);fig.add_hline(y=gaps['H']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=3,col=2);fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=2);fig.update_yaxes(title_text='Dual minus Low points',row=3,col=2)
    fig.update_xaxes(tickangle=-30);fig.update_layout(height=1510,width=1460,template='plotly_white',title=dict(text='Recoverable engagement on the retained MAB member actor<br><sup>60 participants; random versus habitual lapse emissions; constant versus signed time trend</sup>',x=.04),margin=dict(t=115,b=240),legend=dict(orientation='h',y=-.12))
    fig.add_annotation(text='Choice, RT and status are scored separately. All new conditions retain source H/member learning; source controls reproduce exactly.<br>Latent occupancy is a model-derived full-history diagnostic, not measured fatigue or independent forecast evidence. Trials index progress, not physical elapsed time.<br>Bootstrap bars condition on fits; gap bars show conditional task noise. Same-cohort exploratory comparisons; higher occupancy does not identify a psychological cause.',xref='paper',yref='paper',x=0,y=-.23,showarrow=False,xanchor='left',font=dict(size=11))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json');print('Wrote standalone engagement figures.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-engagement-20261202');render(p.parse_args().output_dir.resolve())
