#!/usr/bin/env python3
"""Standalone scientific figures from the verified H objective comparison.

Requires Plotly; does not import numerical fitting/simulation modules.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

PROFILES = ('all','MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
COLOURS = {'MAB-specialised':'#176B91','TBS-specialised':'#9C4175','Dual-regime':'#218A73','Low-expression':'#C36229'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text())
    v=json.loads((root/'VERIFICATION.json').read_text())
    assert v['verified'] and v['manifest_sha256']==s['manifest_sha256']
    assert v['files_sha256']['summary.json']==sha(root/'summary.json')
    comparisons=[next(r for r in s['heldout_comparisons'] if r['profile']==p and r['contrast']=='choice_only-joint_refit') for p in PROFILES]
    forest=make_subplots(rows=1,cols=2,subplot_titles=('Held-out choice log loss','Absolute late-session value-calibration error'))
    for col,metric in ((1,'choice_loss'),(2,'value_abs_error')):
        values=[r['metrics'][metric] for r in comparisons]
        forest.add_trace(go.Scatter(x=[r['mean'] for r in values],y=list(PROFILES),mode='markers',
            error_x=dict(type='data',symmetric=False,array=[r['participant_bootstrap_95'][1]-r['mean'] for r in values],
                arrayminus=[r['mean']-r['participant_bootstrap_95'][0] for r in values]),
            marker=dict(size=10,color='#176B91'),name=metric,showlegend=False,
            customdata=[[r['participants'],r['improved'],r['worse'],r['tied']] for r in values],
            hovertemplate='%{y}<br>Change: %{x:.5f}<br>Participants: %{customdata[0]}<br>Improved/worse/tied: %{customdata[1]}/%{customdata[2]}/%{customdata[3]}<extra></extra>'),row=1,col=col)
        forest.add_vline(x=0,line_color='#777777',line_dash='dash',row=1,col=col)
        forest.update_yaxes(autorange='reversed',row=1,col=col)
    forest.update_xaxes(title_text='Choice-only − joint refit (nats; negative improves)',row=1,col=1)
    forest.update_xaxes(title_text='Choice-only − joint refit (points; negative improves)',row=1,col=2)
    forest.update_layout(template='plotly_white',height=430,margin=dict(l=125,r=30,t=70,b=70),font=dict(family='Arial',size=13))
    paired=make_subplots(rows=1,cols=2,subplot_titles=('Individual absolute value-calibration errors','Cohort late-session signed value residual'))
    rows=s['individual']
    index={(r['participant'],r['condition']):r for r in rows}
    maximum=0.
    for profile in PROFILES[1:]:
        selected=[r for r in rows if r['condition']=='choice_only' and r['profile']==profile]
        xs=[index[r['participant'],'joint_refit']['heldout']['value_abs_error'] for r in selected]
        ys=[r['heldout']['value_abs_error'] for r in selected]
        maximum=max(maximum,*xs,*ys)
        paired.add_trace(go.Scatter(x=xs,y=ys,mode='markers',name=profile,marker=dict(color=COLOURS[profile],size=9,opacity=.85),
            text=[r['participant'] for r in selected],hovertemplate='%{text}<br>Joint: %{x:.1f}<br>Choice-only: %{y:.1f}<extra>%{fullData.name}</extra>'),row=1,col=1)
    paired.add_trace(go.Scatter(x=[0,maximum],y=[0,maximum],mode='lines',line=dict(color='#777777',dash='dash'),showlegend=False,hoverinfo='skip'),row=1,col=1)
    groups=[next(r for r in s['heldout_groups'] if r['profile']=='all' and r['condition']==c) for c in ('source_joint','joint_refit','choice_only')]
    values=[r['metrics']['value_bias'] for r in groups]
    paired.add_trace(go.Scatter(x=[r['condition'] for r in groups],y=[r['mean'] for r in values],mode='markers',
        error_y=dict(type='data',symmetric=False,array=[r['participant_bootstrap_95'][1]-r['mean'] for r in values],
            arrayminus=[r['mean']-r['participant_bootstrap_95'][0] for r in values]),
        marker=dict(size=11,color='#176B91'),showlegend=False),row=1,col=2)
    paired.add_hline(y=0,line_color='#777777',line_dash='dash',row=1,col=2)
    paired.update_xaxes(title_text='Joint-refit absolute error (points)',row=1,col=1)
    paired.update_yaxes(title_text='Choice-only absolute error (points)',row=1,col=1)
    paired.update_yaxes(title_text='Observed action value − forecast value (points / 50 trials)',row=1,col=2)
    paired.update_layout(template='plotly_white',height=520,margin=dict(l=90,r=25,t=70,b=95),
        legend=dict(orientation='h',y=-.25,x=.5,xanchor='center'),font=dict(family='Arial',size=13))
    title='H choice-only versus joint fitting: verified internal comparison'
    body=['<!doctype html><html lang="en"><meta charset="utf-8">',f'<title>{title}</title>',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<style>body{font:16px/1.55 Arial,sans-serif;color:#253342;max-width:1400px;margin:36px auto;padding:0 24px}h1{font-size:27px}h2{font-size:21px}p{max-width:1050px}.note{font-size:14px;color:#536273}</style>',
        f'<h1>{title}</h1>',
        '<p>60 participants. Both refits use the same six policy parameters, original joint-derived prior, and fixed omission/RT nuisance estimates. Only the weight on recorded-RT likelihood changes. Fits use trials 1–150; these plots evaluate 151–200.</p>',
        '<h2>Does choice-only fitting improve prediction and calibration?</h2>',
        '<p>Bars are exploratory paired participant-bootstrap 95% intervals. Each participant receives equal weight; prompts, trials and simulation replicas are not independent people.</p>',
        pio.to_html(forest,full_html=False,include_plotlyjs=True,div_id='h-objective-contrasts'),
        '<h2>Check individuals and signed bias together</h2>',
        '<p>Points below the diagonal have smaller individual absolute calibration errors with choice-only fitting. The right panel shows signed average residuals: values near zero indicate less average expected-value bias. An improved average can conceal individual harms.</p>',
        pio.to_html(paired,full_html=False,include_plotlyjs=False,div_id='h-objective-calibration'),
        '<p class="note">A value residual concerns expected reward on actual historical prefixes under the audited task law, not realised score or a causal benefit. Prior/nuisance estimates remain conditional on the source joint model. Fitting, shared-prior and model-selection uncertainty are omitted. This is internal evaluation on previously examined people.</p>',
        f'<p class="note">Summary SHA-256: {html.escape(sha(root/"summary.json"))}<br>Renderer SHA-256: {sha(__file__)}</p></html>']
    (root/'FIGURES.html').write_text('\n'.join(body))
    (root/'FIGURES.json').write_text(json.dumps({'summary_sha256':sha(root/'summary.json'),'renderer_sha256':sha(__file__),
        'figures':[json.loads(forest.to_json()),json.loads(paired.to_json())]},indent=2))
    assert len(forest.data)==2 and sum(len(t.x) for t in paired.data if t.mode=='markers' and t.name in COLOURS)==60
    print('Saved standalone scientific figures from verified objective comparison.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-objective-comparison')
    render(parser.parse_args().output_dir.resolve())
