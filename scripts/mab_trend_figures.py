#!/usr/bin/env python3
"""Standalone Plotly figures from the sealed, fully verified JSON summary.

This renderer never imports the actor or numerical fitting runtime.
"""
import argparse
import hashlib
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('H','weak_H','choice_trend','rt_trend','both_trends')
LABELS=('H','Weaker pooling','Choice trend','RT trend','Both trends')
STRUCTURES=('H','choice_trend','rt_trend','both_trends')
COLORS=('#64748b','#d97706','#2563eb','#059669','#9333ea')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root):
    summary=json.loads((root/'summary.json').read_text());verification=json.loads((root/'VERIFICATION.json').read_text())
    assert verification['verified'] and verification['files_sha256']['summary.json']==sha(root/'summary.json')
    fig=make_subplots(rows=4,cols=2,vertical_spacing=.09,horizontal_spacing=.13,subplot_titles=(
        'Original 150→200: change in choice NLL vs H','Original 150→200: change in recorded-RT NLL vs H',
        'Rolling next-25: choice NLL','Full-task reconstruction: participant score MAE',
        'Primary: signed conditional value residual','Full-fit trend coefficients (descriptive)',
        'Fixed-signal recovery: choice-loss selection','Fixed-signal recovery: joint-loss selection'))
    paired=summary['forecast']['all']['primary']['paired']
    for col,key in ((1,'choice_loss'),(2,'rt_loss')):
        stats=[paired[v+' minus H'][key] for v in VARIANTS[1:]]
        fig.add_trace(go.Scatter(x=LABELS[1:],y=[r['mean'] for r in stats],mode='markers',marker=dict(size=10,color=COLORS[1:]),
            error_y=dict(type='data',array=[r['ci95'][1]-r['mean'] for r in stats],arrayminus=[r['mean']-r['ci95'][0] for r in stats]),
            showlegend=False,hovertemplate='%{x}: %{y:.4f}<extra></extra>'),row=1,col=col)
        fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=1,col=col)
    for v,label,color in zip(VARIANTS,LABELS,COLORS):
        cuts=sorted(summary['rolling_folds'],key=int)
        fig.add_trace(go.Scatter(x=[int(c)+1 for c in cuts],y=[summary['rolling_folds'][c][v]['choice_loss']['mean'] for c in cuts],
            mode='lines+markers',name=label,line=dict(color=color),legendgroup=v),row=2,col=1)
        stat=summary['reconstruction']['groups']['all'][v]['score']['MAE']
        fig.add_trace(go.Scatter(x=[label],y=[stat['mean']],mode='markers',marker=dict(size=10,color=color),showlegend=False,
            error_y=dict(type='data',array=[stat['ci95'][1]-stat['mean']],arrayminus=[stat['mean']-stat['ci95'][0]])),row=2,col=2)
        stat=summary['forecast']['all']['primary']['models'][v]['value_bias']
        fig.add_trace(go.Scatter(x=[label],y=[stat['mean']],mode='markers',marker=dict(size=10,color=color),showlegend=False,
            error_y=dict(type='data',array=[stat['ci95'][1]-stat['mean']],arrayminus=[stat['mean']-stat['ci95'][0]])),row=3,col=1)
        for key in ('choice_progress','rt_progress'):
            stat=summary['fit_scopes']['200'][v]['trends'].get(key)
            if stat:
                fig.add_trace(go.Scatter(x=[label+(' γ' if key=='choice_progress' else ' η')],y=[stat['mean']],mode='markers',
                    marker=dict(size=10,color=color,symbol='circle' if key=='choice_progress' else 'diamond'),showlegend=False,
                    error_y=dict(type='data',array=[stat['range'][1]-stat['mean']],arrayminus=[stat['mean']-stat['range'][0]])),row=3,col=2)
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=1)
    for col,metric in ((1,'choice_loss'),(2,'joint_loss')):
        rows=[]
        for truth in STRUCTURES:
            counts=summary['recovery']['fixed_signal'][truth]['selection'][metric]
            rows.append([counts['family_counts'].get(chosen,0)/counts['total'] for chosen in STRUCTURES])
        fig.add_trace(go.Heatmap(z=rows,x=['Static H','Choice','RT','Both'],y=['Static H','Choice','RT','Both'],
            zmin=0,zmax=1,colorscale='Blues',showscale=col==2,colorbar=dict(title='Fraction',len=.18,y=.1),
            hovertemplate='Truth %{y}<br>Selected %{x}<br>%{z:.1%}<extra></extra>'),row=4,col=col)
        fig.update_xaxes(title_text='Selected family',row=4,col=col);fig.update_yaxes(title_text='Generating family',autorange='reversed',row=4,col=col)
    for row,col,title in ((1,1,'Δ nats / choice (lower is better)'),(1,2,'Δ nats / recorded RT'),(2,1,'Nats / choice'),
        (2,2,'Score points'),(3,1,'Human − actor expected-value points'),(3,2,'Coefficient; bars show individual range')):fig.update_yaxes(title_text=title,row=row,col=col)
    fig.update_xaxes(title_text='First forecast trial (25-trial blocks)',row=2,col=1)
    tag='ENGINEERING FIXTURES' if summary['engineering'] else 'Common 60 participants'
    fig.update_layout(height=1650,width=1250,template='plotly_white',title=dict(text='MAB: progress trends and pooling<br><sup>'+tag+
        '; internal exploratory comparison. Participant bootstrap intervals except coefficient ranges.</sup>',x=.04),
        margin=dict(t=115,b=130),legend=dict(orientation='h',y=1.045,x=0))
    fig.add_annotation(text='Rolling and original forecasts overlap; reconstruction uses full-history fits. Recovery uses fitted point estimates / signed .75 effects.<br>'+
        'Recovery confusion is descriptive; H and weaker H merge as static. Choice loss alone cannot identify RT-only change at a fixed policy.<br>'+
        'See REPORT.txt for empirical-effect recovery, uncertainty and limitations.',
        xref='paper',yref='paper',x=0,y=-.075,showarrow=False,xanchor='left',font=dict(size=12))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False})
    fig.write_json(root/'FIGURES.json')
    print('Wrote standalone figures:',root/'FIGURES.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-progress-comparison')
    render(parser.parse_args().output_dir.resolve())
