#!/usr/bin/env python3
"""Standalone score-versus-behaviour tradeoff figures; no fitting imports."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('member','mild','moderate','score_mean','score_run')
LABELS=('Member','Cap25%','Cap50%','Mean-score99%','Per-run99%')
COLORS=('#64748b','#059669','#d97706','#db2777','#7c3aed')


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==hashlib.sha256((root/'summary.json').read_bytes()).hexdigest()
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.13,horizontal_spacing=.13,subplot_titles=('Known-score reconstruction: individual mean error','Individual-run score error','Historical choice fidelity cost','Generated switching fidelity cost','Known observed totals versus generated person means','Reconstructed Dual-minus-Low gap'))
    def points(key,row,col,title):
        data=[s['groups']['all']['models'][v][key] for v in VARIANTS];fig.add_trace(go.Scatter(x=LABELS,y=[d['mean'] for d in data],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False,error_y=dict(type='data',array=[d['ci95'][1]-d['mean'] for d in data],arrayminus=[d['mean']-d['ci95'][0] for d in data])),row=row,col=col);fig.update_yaxes(title_text=title,row=row,col=col)
    points('score_MAE',1,1,'ABS(mean fresh score − known observed total)');points('single_run_score_MAE',1,2,'Mean ABS(fresh run score − known total)');points('historical_choice_loss',2,1,'Full-history choice NLL; NOT future prediction');points('switch_rate_MAE',2,2,'Mean absolute individual switch-rate error')
    targets=[p['target_score'] for p in s['individual']]
    for variant in ('member','score_mean'):
        values=[sum(p['score_draws'][variant])/len(p['score_draws'][variant]) for p in s['individual']];fig.add_trace(go.Scatter(x=targets,y=values,mode='markers',name=variant,marker=dict(color=COLORS[VARIANTS.index(variant)],opacity=.8,size=7),text=[p['participant'] for p in s['individual']]),row=3,col=1)
    bounds=[min(targets)-500,max(targets)+500];fig.add_trace(go.Scatter(x=bounds,y=bounds,mode='lines',line=dict(dash='dot',color='#94a3b8'),showlegend=False),row=3,col=1);fig.update_xaxes(title_text='Known observed target score',row=3,col=1);fig.update_yaxes(title_text='Mean on independent simulation seeds',row=3,col=1)
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];mid=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=mid,mode='markers',marker=dict(symbol='line-ew',size=8,color='#94a3b8'),showlegend=False,error_y=dict(type='data',array=[b-a for a,b in zip(mid,hi)],arrayminus=[a-b for a,b in zip(mid,lo)])),row=3,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=3,col=2);fig.add_hline(y=gaps['member']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=3,col=2);fig.update_yaxes(title_text='Dual minus Low points',row=3,col=2)
    fig.update_xaxes(tickangle=-25);fig.update_layout(height=1510,width=1470,template='plotly_white',title=dict(text='Score-first reconstruction: explicit fidelity tradeoffs<br><sup>60 known participants; target totals fitted on calibration seeds; all validation seeds retained</sup>',x=.04),margin=dict(t=115,b=245),legend=dict(orientation='h',y=-.12))
    fig.add_annotation(text='The target is each person’s already observed total. Independent simulation seeds test generator calibration, NOT prediction of unseen human scores.<br>Caps limit static mixture preference; the per-run variant optimizes a different score loss. Original task rewards and score accumulation are unchanged.<br>Bootstrap bars condition on calibrated fits; gap bars show task noise. Gap agreement after fitting individual totals is a calibration outcome, not a reversal-mechanism repair.',xref='paper',yref='paper',x=0,y=-.23,showarrow=False,xanchor='left',font=dict(size=11))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json');print('Wrote standalone score/behaviour tradeoff figures.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-score-priority-20261203');render(p.parse_args().output_dir.resolve())
