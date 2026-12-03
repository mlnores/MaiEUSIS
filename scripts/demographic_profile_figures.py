#!/usr/bin/env python3
"""Render standalone scientific figures from verified demographic results only."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('age','sex','both','shuffled')
LABELS=('Age','Recorded sex','Both','Shuffled both')
COLORS=('#2563eb','#d97706','#059669','#64748b')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text())
    assert v['verified'] and v['files_sha256']['summary.json']==sha(root/'summary.json')
    fig=make_subplots(rows=4,cols=2,vertical_spacing=.09,horizontal_spacing=.13,subplot_titles=(
        'MAB: future choice loss, 150 → 200','TBS: future choice loss, 128 → 192',
        'MAB: rolling next-25 choice loss','TBS: rolling next-32 choice loss',
        'MAB: full-task score fidelity','TBS: full-task score fidelity',
        'MAB: Dual-minus-Low score gap','TBS: full-task attainment fidelity'))
    def points(stats,row,col,axis_title):
        fig.add_trace(go.Scatter(x=LABELS,y=[a['mean'] for a in stats],mode='markers',
            marker=dict(size=10,color=COLORS),showlegend=False,
            error_y=dict(type='data',array=[a['ci95'][1]-a['mean'] for a in stats],
                         arrayminus=[a['mean']-a['ci95'][0] for a in stats])),row=row,col=col)
        fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=row,col=col)
        fig.update_yaxes(title_text=axis_title,row=row,col=col)
    for col,task in enumerate(('MAB','TBS'),1):
        t=s['tasks'][task]
        for row,scope in enumerate(('primary','rolling'),1):
            points([t['groups']['all'][scope]['paired_vs_pooled'][a]['choice_loss'] for a in VARIANTS],row,col,'Δ nats / responded choice')
        points([t['reconstruction'][a]['score']['paired_MAE_vs_pooled'] for a in VARIANTS],3,col,'Δ mean absolute score error')
    gap=s['tasks']['MAB']['Dual_minus_Low'];models=('reference','pooled',*VARIANTS)
    labels=('Previous model','Pooled',*LABELS);means=[gap[a]['generated_mean'] for a in models]
    # Show the conditional cohort noise distribution, whose center can differ from its mean.
    lo=[gap[a]['cohort_noise_interval95'][0] for a in models];hi=[gap[a]['cohort_noise_interval95'][1] for a in models]
    centers=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=labels,y=centers,mode='markers',marker=dict(symbol='line-ew',size=10,color='#94a3b8'),showlegend=False,
        error_y=dict(type='data',array=[b-a for a,b in zip(centers,hi)],arrayminus=[a-b for a,b in zip(centers,lo)])),row=4,col=1)
    fig.add_trace(go.Scatter(x=labels,y=means,mode='markers',marker=dict(size=9,color=('#a855f7','#111827',*COLORS)),showlegend=False),row=4,col=1)
    fig.add_hline(y=gap['pooled']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed +2070',row=4,col=1)
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=4,col=1)
    fig.update_yaxes(title_text='Dual minus Low score points',row=4,col=1)
    points([s['tasks']['TBS']['reconstruction'][a]['attainment']['paired_MAE_vs_pooled'] for a in VARIANTS],4,2,'Δ mean absolute attainment error')
    tag='ENGINEERING FIXTURES' if s['engineering'] else f"{s['participants']} participants; five heldout-person folds"
    fig.update_layout(height=1660,width=1250,template='plotly_white',title=dict(text='Do demographics improve synthetic fidelity?<br><sup>'+tag+
        '; age/sex variants compared with the same pooled baseline</sup>',x=.04),margin=dict(t=115,b=180))
    fig.add_annotation(text='Negative loss/error differences favor the demographic model. Bars: paired participant bootstrap, conditional on fitted fold models.<br>'+
        'Full-task reconstruction uses full-history individual fits, with target folds excluded from population priors; it is not future prediction.<br>'+
        'MAB gap bars instead show conditional cohort simulation noise (256 fresh cohorts). Primary and rolling forecasts overlap.<br>'+
        'Internal exploratory validation; no causal demographic interpretation or assistance-response validation.',
        xref='paper',yref='paper',x=0,y=-.09,showarrow=False,xanchor='left',font=dict(size=12))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json')
    print('Wrote standalone figures:',root/'FIGURES.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/demographic-profiles-20261202')
    render(p.parse_args().output_dir.resolve())
