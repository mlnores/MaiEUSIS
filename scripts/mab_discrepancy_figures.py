#!/usr/bin/env python3
"""Render standalone scientific Plotly figures from the verified study summary.

This renderer does not import the actor runtime, fit models or generate draws.
Use a Python environment with Plotly; numerical study execution uses .venv.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error(values):
    return dict(type='data', symmetric=False,
                array=[v['participant_bootstrap_95'][1] - v['mean'] for v in values],
                arrayminus=[v['mean'] - v['participant_bootstrap_95'][0] for v in values])


def render(root):
    summary = json.loads((root / 'summary.json').read_text())
    verification = json.loads((root / 'VERIFICATION.json').read_text())
    assert verification['verified'] and verification['manifest_sha256'] == summary['manifest_sha256']
    assert verification['files_sha256']['summary.json'] == sha(root / 'summary.json')
    colours = {'H': '#176B91', 'OH': '#C36229', 'Dual-regime': '#176B91', 'Low-expression': '#9C4175'}
    scores = make_subplots(rows=1, cols=2, subplot_titles=(
        'One-session Dual-minus-Low gap', 'H: observed minus simulated reward by window'))
    for row in summary['gap_groups']:
        scores.add_trace(go.Histogram(x=row['cohort_gap_replicates'], name=row['variant'], opacity=.55,
            marker_color=colours[row['variant']], xbins=dict(start=-5000, end=6000, size=400),
            hovertemplate='Gap bin: %{x} points<br>Generated cohorts: %{y}<extra>%{fullData.name}</extra>'), row=1, col=1)
    observed = summary['gap_groups'][0]['observed']
    scores.add_vline(x=observed, line_dash='dash', line_color='#252525', row=1, col=1)
    scores.add_annotation(x=observed, y=1, xref='x', yref='y domain', text=f'Observed: {observed:,.0f}',
                          showarrow=False, xanchor='left', yanchor='top')
    for profile in ('Dual-regime', 'Low-expression'):
        rows = [r for r in summary['window_groups'] if r['variant'] == 'H' and r['profile'] == profile]
        values = [r['metrics']['score']['observed_minus_generated'] for r in rows]
        scores.add_trace(go.Scatter(x=[(r['first'] + r['last']) / 2 for r in rows], y=[v['mean'] for v in values],
            error_y=error(values), mode='lines+markers', name=profile, line_color=colours[profile],
            customdata=[f"{r['first']}–{r['last']}" for r in rows],
            hovertemplate='Trials %{customdata}<br>Observed − generated: %{y:.1f} points<extra>%{fullData.name}</extra>'), row=1, col=2)
    scores.add_vline(x=50, line_dash='dot', line_color='#777777', row=1, col=2)
    scores.add_hline(y=0, line_color='#777777', line_width=1, row=1, col=2)
    scores.update_xaxes(title_text='Reward gap (points)', row=1, col=1)
    scores.update_yaxes(title_text='Generated cohorts (256)', row=1, col=1)
    scores.update_xaxes(title_text='Trial-window midpoint; volatility begins after 50', row=1, col=2)
    scores.update_yaxes(title_text='Observed − generated reward (points)', row=1, col=2)
    scores.update_layout(template='plotly_white', height=510, barmode='overlay', margin=dict(t=75, b=80),
        legend=dict(orientation='h', y=-.22, x=.5, xanchor='center'), font=dict(family='Arial', size=13))
    drift = make_subplots(rows=1, cols=2, subplot_titles=(
        'Held-out endpoint choice forecasts', 'Excess gap after synthetic calibration'))
    for variant in ('H', 'OH'):
        rows = [r for r in summary['continuation_groups'] if r['variant'] == variant and r['profile'] == 'all']
        horizons = [r['horizon'] for r in rows]
        for metric, label, dash in (('free_choice_loss', 'free', 'solid'), ('conditioned_choice_loss', 'conditioned', 'dash')):
            drift.add_trace(go.Scatter(x=horizons, y=[r['metrics'][metric]['mean'] for r in rows], mode='lines+markers',
                name=f'{variant} {label}', line=dict(color=colours[variant], dash=dash)), row=1, col=1)
        values = [r['metrics']['excess_information_gap'] for r in rows]
        # One-step discrepancies below 1e-12 are floating-point noise, displayed as zero.
        drift.add_trace(go.Scatter(x=horizons, y=[0. if abs(v['mean']) < 1e-12 else v['mean'] for v in values],
            error_y=error(values), mode='lines+markers', name=f'{variant} excess', line_color=colours[variant]), row=1, col=2)
    drift.add_hline(y=0, line_color='#777777', line_width=1, row=1, col=2)
    for col in (1, 2):
        drift.update_xaxes(title_text='Forecast horizon (trials)', tickvals=[1, 5, 10, 25, 50], row=1, col=col)
    drift.update_yaxes(title_text='Mean choice log loss (nats; lower is better)', row=1, col=1)
    drift.update_yaxes(title_text='Observed gap − model-expected gap (nats)', row=1, col=2)
    drift.update_layout(template='plotly_white', height=500, margin=dict(t=75, b=80),
        legend=dict(orientation='h', y=-.22, x=.5, xanchor='center'), font=dict(family='Arial', size=13))
    title = 'MAB discrepancy and drift: verified fixed-actor diagnostic'
    body = [f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<style>body{font:16px/1.55 Arial,sans-serif;color:#253342;max-width:1400px;margin:36px auto;padding:0 24px}h1{font-size:27px}h2{font-size:21px}p{max-width:1000px}.note{color:#536273;font-size:14px}</style>',
        f'<h1>{title}</h1>',
        '<p>60 participants; H primary, OH sensitivity. Models and task law stay fixed. All numerical study jobs and the aggregate summary passed exact replay.</p>',
        '<h2>Observed scores and generated variability</h2>',
        '<p>The histogram uses 256 generated cohorts, each with one session per participant. Window errors use 64 full-session replays per person. Window bars resample participants; neither plot includes fitted-parameter uncertainty.</p>',
        pio.to_html(scores, full_html=False, include_plotlyjs=True, div_id='mab-score-checks'),
        '<h2>Does free-running behaviour drift beyond the information advantage?</h2>',
        '<p>Train-through-150 actors forecast from observed prefixes at trials 151, 161 and 176. Free branches receive generated feedback; conditioned forecasts receive actual intermediate feedback. The right panel subtracts the legitimate model-expected advantage estimated using leave-one-out synthetic forecasts. Bars are exploratory participant-bootstrap 95% intervals.</p>',
        pio.to_html(drift, full_html=False, include_plotlyjs=False, div_id='mab-drift-checks'),
        '<p class="note">These are internal, conditional model diagnostics. Simulation frequencies are not p-values. Environment filtering infers four-state probability distributions, not historical seeds or actual swap sequences. See REPORT.txt and FINDINGS.txt for interpretation and limits.</p>',
        f'<p class="note">Summary SHA-256: {html.escape(sha(root / "summary.json"))}<br>Renderer SHA-256: {sha(__file__)}</p></html>']
    (root / 'FIGURES.html').write_text('\n'.join(body))
    (root / 'FIGURES.json').write_text(json.dumps({'summary_sha256': sha(root / 'summary.json'),
        'renderer_sha256': sha(__file__), 'figures': [json.loads(scores.to_json()), json.loads(drift.to_json())]}, indent=2))
    assert len(scores.data) == 4 and len(drift.data) == 6
    print('Saved standalone FIGURES.html and FIGURES.json from verified summary.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'reports/profile-fidelity-v2/mab-discrepancy-drift')
    render(parser.parse_args().output_dir.resolve())
