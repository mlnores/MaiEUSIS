#!/usr/bin/env python3
"""Standalone scientific Plotly figures; reads verified JSON, no fit runtime."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('archived_H','constant','shared_time')
LABELS=('Archived H','Constant refit','Shared time')
COLORS=('#64748b','#d97706','#2563eb')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text())
    assert v['verified'] and v['files_sha256']['summary.json']==sha(root/'summary.json')
    histories=json.loads((root/'inputs/histories.json').read_text());policies=json.loads((root/'inputs/policy-150.json').read_text())['models']['H']['actors']
    ids=[p['participant'] for p in s['individual']];n=len(ids);fits=s['fit_scopes']['150'];primary=s['empirical']['all']['primary']
    fig=make_subplots(rows=4,cols=2,vertical_spacing=.09,horizontal_spacing=.13,subplot_titles=(
        'Train through 150: fitted/forecast timeout rates','Trials 151–200: expected and observed timeout counts',
        'Original 150→200: change in omission NLL','Rolling next-25: change in omission NLL',
        'Trials 151–200: conditional value calibration','Shared time coefficient by fitting cutoff',
        'Sparse-event recovery: fitted slope distribution','Full-history reconstruction: score MAE'))
    for variant,label,color in zip(VARIANTS,LABELS,COLORS):
        intercepts=[policies[who]['omission_logit'] for who in ids] if variant=='archived_H' else fits[variant]['intercepts']
        slope=0. if variant=='archived_H' else fits[variant]['slope']
        rates=[100*mean(1/(1+math.exp(-(a+slope*((t-1)/199-.5)))) for a in intercepts) for t in range(1,201)]
        fig.add_trace(go.Scatter(x=list(range(1,201)),y=rates,mode='lines',name=label,line=dict(color=color),legendgroup=variant),row=1,col=1)
    observed=[]
    for first in range(1,201,25):observed.append(100*sum(r['timed_out'] for who in ids for r in histories[who][first-1:first+24])/(25*n))
    fig.add_trace(go.Scatter(x=[13+25*i for i in range(8)],y=observed,mode='markers',name='Observed / 25 trials',marker=dict(color='#111827',symbol='x',size=9)),row=1,col=1)
    fig.add_vline(x=150.5,line_dash='dot',line_color='#111827',row=1,col=1)
    fig.add_trace(go.Bar(x=LABELS,y=[primary['total_expected_omissions'][v] for v in VARIANTS],marker_color=COLORS,showlegend=False),row=1,col=2)
    fig.add_hline(y=s['empirical']['all']['observed_primary_omissions'],line_color='#dc2626',line_dash='dot',annotation_text='Observed',row=1,col=2)
    pairs=('constant minus archived_H','shared_time minus archived_H','shared_time minus constant')
    for col,scope in ((1,'primary'),(2,'rolling')):
        stats=[s['empirical']['all'][scope]['paired'][p]['omission_loss'] for p in pairs]
        fig.add_trace(go.Scatter(x=['Constant − H','Shared − H','Shared − constant'],y=[a['mean'] for a in stats],mode='markers',
            marker=dict(size=10,color=['#d97706','#2563eb','#059669']),showlegend=False,
            error_y=dict(type='data',array=[a['ci95'][1]-a['mean'] for a in stats],arrayminus=[a['mean']-a['ci95'][0] for a in stats])),row=2,col=col)
        fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=2,col=col)
    for metric,color,name in (('value_bias','#2563eb','Total value bias'),('omission_component','#d97706','Timeout component')):
        stats=[primary['models'][v][metric] for v in VARIANTS]
        fig.add_trace(go.Scatter(x=LABELS,y=[a['mean'] for a in stats],mode='markers',name=name,marker=dict(size=9,color=color),
            error_y=dict(type='data',array=[a['ci95'][1]-a['mean'] for a in stats],arrayminus=[a['mean']-a['ci95'][0] for a in stats])),row=3,col=1)
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=1)
    cutoffs=sorted(s['fit_scopes'],key=int)
    fig.add_trace(go.Scatter(x=[int(c) for c in cutoffs],y=[s['fit_scopes'][c]['shared_time']['slope'] for c in cutoffs],mode='lines+markers',
        line=dict(color='#2563eb'),showlegend=False),row=3,col=2)
    estimate=fits['shared_time']['slope'];lo,hi=s['cluster_bootstrap']['slope_interval95']
    # Percentile interval need not be centered on the original point estimate.
    center=(lo+hi)/2
    fig.add_trace(go.Scatter(x=[150],y=[center],mode='markers',marker=dict(symbol='line-ew',size=12,color='#111827'),showlegend=False,
        error_y=dict(type='data',array=[hi-center],arrayminus=[center-lo]),hovertemplate='Cluster refit interval [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>',customdata=[[lo,hi]]),row=3,col=2)
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=2)
    families=('constant','decrease','increase','empirical');labels=('Constant','Decrease','Increase','Empirical')
    stats=[s['recovery'][f]['estimated_slope'] for f in families]
    fig.add_trace(go.Scatter(x=labels,y=[a['mean'] for a in stats],mode='markers',marker=dict(size=10,color='#2563eb'),name='Recovery fitted mean / 95% reference',
        error_y=dict(type='data',array=[a['interval95'][1]-a['mean'] for a in stats],arrayminus=[a['mean']-a['interval95'][0] for a in stats])),row=4,col=1)
    fig.add_trace(go.Scatter(x=labels,y=[s['recovery'][f]['true_slope'] for f in families],mode='markers',marker=dict(size=10,color='#111827',symbol='x'),name='Known generating slope'),row=4,col=1)
    stats=[s['reconstruction'][v]['score']['MAE'] for v in VARIANTS]
    fig.add_trace(go.Scatter(x=LABELS,y=[a['mean'] for a in stats],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False,
        error_y=dict(type='data',array=[a['ci95'][1]-a['mean'] for a in stats],arrayminus=[a['mean']-a['ci95'][0] for a in stats])),row=4,col=2)
    for row,col,title in ((1,1,'Timeout probability (%)'),(1,2,'Timeout count'),(2,1,'Δ nats / elapsed trial'),(2,2,'Δ nats / elapsed trial'),
        (3,1,'Value points / participant / 50 trials'),(3,2,'Log-odds change over full task'),(4,1,'Shared slope'),(4,2,'Score points')):fig.update_yaxes(title_text=title,row=row,col=col)
    fig.update_xaxes(title_text='Trial (future begins at 151)',row=1,col=1);fig.update_xaxes(title_text='Fitting cutoff',row=3,col=2)
    tag='ENGINEERING FIXTURES' if s['engineering'] else f'Common {n} participants'
    fig.update_layout(height=1660,width=1250,template='plotly_white',title=dict(text='MAB: shared timeout calibration<br><sup>'+tag+
        '; internal exploratory follow-up. H choice and RT parameters are frozen at matching prefixes.</sup>',x=.04),
        margin=dict(t=115,b=210),legend=dict(orientation='h',y=-.045,yanchor='top',x=0,font=dict(size=10)))
    fig.add_annotation(text='Forecast comparisons overlap. Loss/value/score bars: fixed-head participant bootstrap. Slope at 150: separate cluster-refit interval.<br>'+
        'Recovery bars: conditional 95% distribution across synthetic cohorts. Fresh reconstruction uses full-history fits.<br>'+
        'This is a Bernoulli timeout model; EEG timing and a physical RT/deadline mechanism are not validated here.',
        xref='paper',yref='paper',x=0,y=-.11,showarrow=False,xanchor='left',font=dict(size=12))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json')
    print('Wrote standalone figures:',root/'FIGURES.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-omission-calibration')
    render(p.parse_args().output_dir.resolve())
