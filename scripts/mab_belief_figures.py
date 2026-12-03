#!/usr/bin/env python3
"""Standalone figures from verified belief-study summaries; no fitting imports."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('H','arm_belief','colour_belief')
LABELS=('H','Option beliefs','Colour beliefs')
COLORS=('#64748b','#d97706','#2563eb')
PAIRS=('arm_belief minus H','colour_belief minus H','colour_belief minus arm_belief')
PAIR_LABELS=('Option − H','Colour − H','Colour − option')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==sha(root/'summary.json')
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.13,horizontal_spacing=.13,subplot_titles=(
        'Future choice loss: trials 151–200','Rolling choice loss: trials 101–200',
        'Fresh full-task score fidelity','Fresh Dual-minus-Low score gap',
        'Responded-choice value mismatch: trials 151–200','Recorded-RT forecast loss: trials 151–200'))
    def points(stats,labels,colors,row,col,title):
        fig.add_trace(go.Scatter(x=labels,y=[d['mean'] for d in stats],mode='markers',marker=dict(size=10,color=colors),showlegend=False,
            error_y=dict(type='data',array=[d['ci95'][1]-d['mean'] for d in stats],arrayminus=[d['mean']-d['ci95'][0] for d in stats])),row=row,col=col)
        fig.update_yaxes(title_text=title,row=row,col=col)
    for col,scope in enumerate(('primary','rolling'),1):
        points([s['groups']['all'][scope]['paired'][p]['choice_loss'] for p in PAIRS],PAIR_LABELS,COLORS,1,col,'Δ nats / responded choice')
        fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=1,col=col)
    points([s['reconstruction'][v]['score']['MAE'] for v in VARIANTS],LABELS,COLORS,2,1,'Mean absolute score error')
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];center=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=center,mode='markers',marker=dict(symbol='line-ew',size=10,color='#94a3b8'),showlegend=False,
        error_y=dict(type='data',array=[b-a for a,b in zip(center,hi)],arrayminus=[a-b for a,b in zip(center,lo)])),row=2,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=2,col=2)
    fig.add_hline(y=gaps['H']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=2,col=2);fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=2,col=2)
    fig.update_yaxes(title_text='Dual minus Low score points',row=2,col=2)
    points([s['groups']['all']['primary']['models'][v]['responded_choice_component'] for v in VARIANTS],LABELS,COLORS,3,1,'Choice value component / 50 trials')
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=1)
    points([s['groups']['all']['primary']['paired'][p]['rt_loss'] for p in PAIRS],PAIR_LABELS,COLORS,3,2,'Δ nats / recorded response')
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=2)
    tag='ENGINEERING FIXTURES' if s['engineering'] else f"{s['participants']} participants; fixed target-fold-excluding population priors"
    fig.update_layout(height=1340,width=1250,template='plotly_white',title=dict(text='Task-structured MAB belief/learning test<br><sup>'+tag+'</sup>',x=.04),margin=dict(t=115,b=180))
    fig.add_annotation(text='Learned first-50 payoff templates; known phase and hazards are model assumptions. Shared-time omissions fixed across conditions.<br>'+
        'Negative loss differences favor the first model. Bootstrap bars condition on fitted models; primary and rolling scopes overlap.<br>'+
        'Full-task reconstruction uses full-history individual fits, with templates learned afresh within every simulated trajectory.<br>'+
        'Gap bars instead show conditional cohort simulation noise. Internal exploratory validation; no causal or assistance-response claims.',
        xref='paper',yref='paper',x=0,y=-.13,showarrow=False,xanchor='left',font=dict(size=12))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json');print('Wrote standalone figures:',root/'FIGURES.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-belief-learning-20261202')
    render(p.parse_args().output_dir.resolve())
