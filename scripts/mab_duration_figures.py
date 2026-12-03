#!/usr/bin/env python3
"""Standalone scientific figures and all18 conditional-stay cells."""
import argparse
import hashlib
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('H','current_streak','duration','duration_streak','duration_member')
LABELS=('H','Current streak','Duration','Duration + streak','Duration + member')
COLORS=('#64748b','#2563eb','#d97706','#059669','#9333ea')
PAIRS=('duration minus current_streak','duration_streak minus duration','duration_streak minus current_streak','duration_member minus duration_streak','duration_member minus current_streak')
PAIR_LABELS=('Duration − current','+Streak − duration','+Streak − current','Member − set streak','Member − current')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def percent(x):return 'NA' if x is None else f'{100*x:.1f}%'


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==sha(root/'summary.json')
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.12,horizontal_spacing=.13,subplot_titles=(
        'Future choice loss: trials151–200','Rolling choice loss: trials26–200',
        'Fresh individual score fidelity','Fresh Dual-minus-Low gap',
        'Heldout persistence by episode duration','Heldout duration-cell opportunities'))
    def points(stats,labels,colors,row,col,title):
        fig.add_trace(go.Scatter(x=labels,y=[d['mean'] for d in stats],mode='markers',marker=dict(size=10,color=colors),showlegend=False,
            error_y=dict(type='data',array=[d['ci95'][1]-d['mean'] for d in stats],arrayminus=[d['mean']-d['ci95'][0] for d in stats])),row=row,col=col)
        fig.update_yaxes(title_text=title,row=row,col=col)
    for col,scope in enumerate(('primary','rolling'),1):
        points([s['groups']['all'][scope]['paired'][p]['choice_loss'] for p in PAIRS],PAIR_LABELS,['#d97706','#059669','#059669','#9333ea','#9333ea'],1,col,'Δ nats / responded choice');fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=1,col=col)
    points([s['reconstruction'][v]['score']['MAE'] for v in VARIANTS],LABELS,COLORS,2,1,'Mean absolute individual score error')
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];mid=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=mid,mode='markers',marker=dict(symbol='line-ew',size=10,color='#94a3b8'),showlegend=False,error_y=dict(type='data',array=[b-a for a,b in zip(mid,hi)],arrayminus=[a-b for a,b in zip(mid,lo)])),row=2,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=2,col=2)
    fig.add_hline(y=gaps['H']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=2,col=2);fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=2,col=2);fig.update_yaxes(title_text='Dual minus Low points',row=2,col=2)
    events=('1','2','3','4–7','8–15','16+')
    for k,color in enumerate(('#2563eb','#059669','#d97706')):
        rows=s['age_cells']['primary'][6*k:6*k+6];fig.add_trace(go.Scatter(x=events,y=[r['observed_probability'] for r in rows],mode='lines+markers',name=f'Observed set{k+1}',line=dict(color=color),
            customdata=[[r['opportunities'],r['participants_with_data']] for r in rows],hovertemplate='%{x}: %{y:.3f}<br>Opportunities %{customdata[0]}; people %{customdata[1]}<extra>%{fullData.name}</extra>'),row=3,col=1)
        fig.add_trace(go.Scatter(x=events,y=[r['predicted_probability']['duration_member'] for r in rows],mode='lines',name=f'Member set{k+1}',line=dict(color=color,dash='dot')),row=3,col=1)
        fig.add_trace(go.Bar(x=events,y=[r['opportunities'] for r in rows],name=f'Opportunities set{k+1}',marker_color=color,showlegend=False),row=3,col=2)
    fig.update_yaxes(range=[0,1.05],title_text='Conditional P(stay)',row=3,col=1);fig.update_yaxes(type='log',title_text='Eligible opportunities (log scale)',row=3,col=2)
    tag='ENGINEERING FIXTURES' if s['engineering'] else f"{s['participants']} participants; fixed H and fold-heldout coefficient pooling"
    fig.update_layout(height=1390,width=1250,template='plotly_white',title=dict(text='MAB set duration and member-specific reinforcement<br><sup>'+tag+'</sup>',x=.04),margin=dict(t=115,b=235),legend=dict(orientation='h',y=-.12,font=dict(size=10)))
    fig.add_annotation(text='Negative choice-loss changes favor the first model. Bootstrap bars condition on fits; primary and rolling overlap. Gap bars show conditional simulation noise.<br>'+
        'Sets are frozen before the next choice; zero resets runs, timeouts clear episodes, and3+ means three or more. Larger sets have higher base mass.<br>'+
        'The cell plot is observational: long-run survival can select persistent episodes. Ages count choices while exact membership is unchanged. Full outcome and age cells with intervals are in STAY_CELLS.html.',
        xref='paper',yref='paper',x=0,y=-.23,showarrow=False,xanchor='left',font=dict(size=11))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json')
    table=make_subplots(rows=4,cols=1,specs=[[{'type':'table'}]]*4,vertical_spacing=.045,subplot_titles=(
        'Full-history outcome cells','Heldout151–200 outcome cells','Full-history duration cells','Heldout151–200 duration cells'))
    for row,(field,role) in enumerate(((field,role) for field in ('cells','age_cells') for role in ('full','primary')),1):
        records=s[field][role];columns=[[r['set_size'] for r in records],[r['event'] for r in records],[r['opportunities'] for r in records],[r['participants_with_data'] for r in records],
            [percent(r['observed_probability']) for r in records],['NA' if r['participant_bootstrap_ci95'] is None else percent(r['participant_bootstrap_ci95'][0])+'–'+percent(r['participant_bootstrap_ci95'][1]) for r in records],
            *[[percent(r['predicted_probability'][v]) for r in records] for v in VARIANTS]]
        table.add_trace(go.Table(header=dict(values=['Set size','Prior run / age','Opportunities','People','Observed stay','Person bootstrap95%',*LABELS],fill_color='#dbeafe',align='left',height=40),
            cells=dict(values=columns,align='left',height=25),columnwidth=[55,120,85,55,85,130,70,100,90,110,110]),row=row,col=1)
    table.update_layout(height=2500,width=1600,title=dict(text='Observed and forecast conditional persistence<br><sup>Recent sets of1/2/3 options; episode duration and outcome runs; no causal reinforcement interpretation</sup>',x=.025),margin=dict(t=110,b=70))
    table.write_html(root/'STAY_CELLS.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});table.write_json(root/'STAY_CELLS.json');print('Wrote aggregate figures and outcome/duration-cell tables.')



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-set-duration-20261202')
    render(parser.parse_args().output_dir.resolve())
