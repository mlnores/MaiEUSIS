#!/usr/bin/env python3
"""Standalone figures from verified composition outputs, no fitting imports."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('H','member','demo','belief','window','demo_belief','demo_window','belief_window','combined','combined_always','combined_demo_head')
LABELS=('H','Member','+D','+B','+W','+D+B','+D+W','+B+W','+D+B+W','Always W','Demo head')
COLORS=('#64748b','#2563eb','#d97706','#059669','#0891b2','#8b5cf6','#a16207','#0f766e','#db2777','#475569','#7c3aed')
PAIRS=('combined minus member','combined minus belief_window','combined minus demo_window','combined minus demo_belief','combined_always minus combined','combined_demo_head minus combined')
PAIR_LABELS=('Full − member','Add D to B+W','Add B to D+W','Add W to D+B','Always − windows','Demo − common head')


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==hashlib.sha256((root/'summary.json').read_bytes()).hexdigest()
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.14,horizontal_spacing=.13,subplot_titles=('Primary future-choice loss:151–200','Rolling future-choice loss:101–200','Primary component contrasts','Full-task individual score error','Full-task switching error','Fresh Dual-minus-Low score gap'))
    def points(stats,labels,colors,row,col,title):
        fig.add_trace(go.Scatter(x=labels,y=[d['mean'] for d in stats],mode='markers',marker=dict(size=10,color=colors),showlegend=False,error_y=dict(type='data',array=[d['ci95'][1]-d['mean'] for d in stats],arrayminus=[d['mean']-d['ci95'][0] for d in stats])),row=row,col=col);fig.update_yaxes(title_text=title,row=row,col=col)
    for col,scope in enumerate(('primary','rolling'),1):points([s['groups']['all'][scope]['models'][v]['choice_loss'] for v in VARIANTS],LABELS,COLORS,1,col,'Nats / responded choice; lower better')
    points([s['groups']['all']['primary']['paired'][p]['choice_loss'] for p in PAIRS],PAIR_LABELS,['#db2777']*6,2,1,'Paired Δ NLL; negative favors first');fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=2,col=1)
    points([s['reconstruction'][v]['score']['MAE'] for v in VARIANTS],LABELS,COLORS,2,2,'Mean absolute individual score error')
    points([s['reconstruction'][v]['switch_rate']['MAE'] for v in VARIANTS],LABELS,COLORS,3,1,'Mean absolute switch-rate error')
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];mid=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=mid,mode='markers',marker=dict(symbol='line-ew',size=8,color='#94a3b8'),showlegend=False,error_y=dict(type='data',array=[b-a for a,b in zip(mid,hi)],arrayminus=[a-b for a,b in zip(mid,lo)])),row=3,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=3,col=2)
    fig.add_hline(y=gaps['H']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=3,col=2);fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=2);fig.update_yaxes(title_text='Dual minus Low points',row=3,col=2)
    fig.update_xaxes(tickangle=-35)
    fig.update_layout(height=1500,width=1500,template='plotly_white',title=dict(text='Combined MAB actors: component gains and tradeoffs<br><sup>60 participants; fixed whole-person folds; matched full-task draws</sup>',x=.04),margin=dict(t=115,b=170))
    fig.add_annotation(text='D: age/recorded-sex conditioned H policy/RT priors; B: learned colour-belief value; W: bounded correction in26–100/151–175.<br>All + conditions include member-specific duration/outcome persistence. Always W changes deployment timing; demo head adds demographic omission moderation.<br>Bootstrap bars condition on fits; gap bars show conditional task noise. Same-cohort exploratory comparisons; future forecasts and full-history reconstruction are distinct.',xref='paper',yref='paper',x=0,y=-.15,showarrow=False,xanchor='left',font=dict(size=11))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json');print('Wrote standalone combined-actor figures.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-combined-20261202');render(p.parse_args().output_dir.resolve())
