#!/usr/bin/env python3
"""Standalone scientific Plotly plots of verified whole-cohort refit calibration."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text())
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']
    assert v['files_sha256']['summary.json']==sha(root/'summary.json')
    rows=[next(r for r in s['calibration_groups'] if r['profile']=='all' and r['mode']==m) for m in ('pooled','fixed_base')]
    known=next(r for r in s['known_parameter_checks'] if r['profile']=='all')
    hist=make_subplots(rows=1,cols=2,subplot_titles=('Original pooled procedure','Fixed-base-prior sensitivity'))
    for col,row in enumerate(rows,1):
        value=row['metrics']['value_bias'];colour='#176B91' if col==1 else '#C36229'
        hist.add_trace(go.Histogram(x=known['draws'],name='Known generating parameters',marker_color='#AEB7C1',opacity=.6,
            showlegend=col==1,nbinsx=14,bingroup=f'panel-{col}'),row=1,col=col)
        hist.add_trace(go.Histogram(x=value['reference_draws'],name=row['mode']+' refits',marker_color=colour,opacity=.65,nbinsx=14,bingroup=f'panel-{col}'),row=1,col=col)
        hist.add_vline(x=value['observed'],line_color='#B32632',line_dash='dash',row=1,col=col)
        hist.add_annotation(x=value['observed'],y=1,xref='x' if col==1 else 'x2',yref='y domain' if col==1 else 'y2 domain',
            text=f"Observed refit: {value['observed']:+.1f}",showarrow=False,xanchor='left',yanchor='top')
        bounds=[*known['draws'],*value['reference_draws'],value['observed']]
        low,high=min(bounds),max(bounds);span=max(1.,high-low)
        hist.update_xaxes(title_text='Late-session value bias (points / final 50 trials)',range=[low-.06*span,high+.18*span],row=1,col=col)
        hist.update_yaxes(title_text='Synthetic whole cohorts (64)',row=1,col=col)
    hist.update_layout(template='plotly_white',barmode='overlay',height=500,margin=dict(t=70,b=110),
        legend=dict(orientation='h',y=-.25,x=.5,xanchor='center'),font=dict(family='Arial',size=13))
    profiles=('all','MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
    groups=[next(r for r in s['calibration_groups'] if r['mode']=='pooled' and r['profile']==p) for p in profiles]
    values=[r['metrics']['value_bias'] for r in groups]
    forest=go.Figure()
    bars_x=[];bars_y=[]
    for profile,value in zip(profiles,values):
        bars_x.extend([*value['null_95_interval'],None]);bars_y.extend([profile,profile,None])
    forest.add_trace(go.Scatter(x=bars_x,y=bars_y,mode='lines',line=dict(color='#176B91',width=2),showlegend=False,hoverinfo='skip'))
    forest.add_trace(go.Scatter(x=[r['null_mean'] for r in values],y=list(profiles),mode='markers',
        marker=dict(size=10,color='#176B91'),name='Refit-null mean and 95% reference',
        customdata=[[r['cohorts_at_or_above_observed'],r['cohorts'],r['null_mean_monte_carlo_SE']] for r in values],
        hovertemplate='%{y}<br>Null mean: %{x:.2f}<br>Exceedances: %{customdata[0]}/%{customdata[1]}<br>Mean MC SE: %{customdata[2]:.2f}<extra></extra>'))
    forest.add_trace(go.Scatter(x=[r['observed'] for r in values],y=list(profiles),mode='markers',
        marker=dict(size=11,color='#B32632',symbol='diamond'),name='Actual cohort refitted'))
    forest.add_vline(x=0,line_color='#777777',line_width=1)
    forest.update_layout(template='plotly_white',height=440,margin=dict(l=160,r=40,t=40,b=100),
        xaxis_title='Late-session value bias (points / final 50 trials)',yaxis=dict(autorange='reversed',categoryorder='array',categoryarray=list(profiles)),
        legend=dict(orientation='h',y=-.3,x=.5,xanchor='center'),font=dict(family='Arial',size=13))
    title='Stationary H actors: whole-cohort refit calibration'
    body=['<!doctype html><html lang="en"><meta charset="utf-8">',f'<title>{title}</title>',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<style>body{font:16px/1.55 Arial,sans-serif;color:#253342;max-width:1400px;margin:36px auto;padding:0 24px}h1{font-size:27px}h2{font-size:21px}p{max-width:1050px}.note{font-size:14px;color:#536273}</style>',
        f'<h1>{title}</h1>',
        '<p>64 independent cohorts, each containing all 60 participants. Actor parameters stay constant while ordinary learning and the original volatile reward task remain active. Every synthetic cohort and the actual data are refitted through trial 150, including all ten individual parameters and shared-prior estimation.</p>',
        '<h2>Can the full estimation procedure generate the observed bias?</h2>',
        '<p>Gray histograms use the known generating parameters on synthetic histories. Coloured histograms repeat parameter estimation. Dashed lines show the corresponding actual-cohort refit statistic. Fixed-base fits remain regularized but skip iterative shared-prior updates. A true-parameter oracle is available only for synthetic data.</p>',
        pio.to_html(hist,full_html=False,include_plotlyjs=True,div_id='refit-cohort-histograms'),
        '<h2>Pooled-procedure reference by original profile</h2>',
        '<p>Bars span the middle 95% of generated and refitted whole-cohort statistics. They are conditional reference intervals, not confidence intervals for human ability or the null mean. Participant labels enter reporting only.</p>',
        pio.to_html(forest,full_html=False,include_plotlyjs=False,div_id='refit-profile-references'),
        '<p class="note">All numerical jobs and the final aggregation passed exact replay. The reference conditions on generating point estimates and task/RT assumptions. Tail fractions have Monte Carlo uncertainty and are not formal stationarity p-values. A discrepancy does not uniquely identify a changing human policy. See FINDINGS.txt and REPORT.txt for conclusions, counts and limits.</p>',
        f'<p class="note">Summary SHA-256: {html.escape(sha(root/"summary.json"))}<br>Renderer SHA-256: {sha(__file__)}</p></html>']
    (root/'FIGURES.html').write_text('\n'.join(body))
    (root/'FIGURES.json').write_text(json.dumps({'summary_sha256':sha(root/'summary.json'),'renderer_sha256':sha(__file__),
        'figures':[json.loads(hist.to_json()),json.loads(forest.to_json())]},indent=2))
    assert len(hist.data)==4 and all(len(t.x)==64 for t in hist.data) and len(forest.data)==3
    print('Saved standalone scientific refit-calibration figures.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-refit-calibration')
    render(parser.parse_args().output_dir.resolve())
