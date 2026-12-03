#!/usr/bin/env python3
"""Verified aggregate figures and participant-level chronological observer view."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VARIANTS=('baseline','window_correction','always_correction')
LABELS=('H baseline','Window correction','Always correction')
COLORS=('#64748b','#2563eb','#d97706')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root):
    s=json.loads((root/'summary.json').read_text());v=json.loads((root/'VERIFICATION.json').read_text());assert v['verified'] and v['files_sha256']['summary.json']==sha(root/'summary.json')
    fig=make_subplots(rows=3,cols=2,vertical_spacing=.13,horizontal_spacing=.13,subplot_titles=(
        'Window correction: future choice loss change','Always correction: future choice loss change',
        'Fresh full-task score fidelity','Fresh Dual-minus-Low score gap',
        'Observed-history flags and actions','Learned gains by training cutoff'))
    def points(stats,labels,colors,row,col,title):
        selected=[(d,l,c) for d,l,c in zip(stats,labels,colors) if d['mean'] is not None]
        if selected:
            d,labels,colors=zip(*selected);fig.add_trace(go.Scatter(x=labels,y=[x['mean'] for x in d],mode='markers',marker=dict(size=10,color=colors),showlegend=False,
                error_y=dict(type='data',array=[x['ci95'][1]-x['mean'] for x in d],arrayminus=[x['mean']-x['ci95'][0] for x in d])),row=row,col=col)
        fig.update_yaxes(title_text=title,row=row,col=col)
    scopes=('early','late','targeted','outside')
    for col,variant in enumerate(VARIANTS[1:],1):
        points([s['groups']['all'][q]['paired'][variant+' minus baseline']['choice_loss'] for q in scopes],('26–100','151–175','Both windows','Other forecast trials'),[COLORS[col]]*4,1,col,'Δ nats / responded choice')
        fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=1,col=col)
    points([s['reconstruction'][v]['score']['MAE'] for v in VARIANTS],LABELS,COLORS,2,1,'Mean absolute individual score error')
    gaps=s['Dual_minus_Low'];lo=[gaps[v]['cohort_noise_interval95'][0] for v in VARIANTS];hi=[gaps[v]['cohort_noise_interval95'][1] for v in VARIANTS];mid=[(a+b)/2 for a,b in zip(lo,hi)]
    fig.add_trace(go.Scatter(x=LABELS,y=mid,mode='markers',marker=dict(symbol='line-ew',size=10,color='#94a3b8'),showlegend=False,
        error_y=dict(type='data',array=[b-a for a,b in zip(mid,hi)],arrayminus=[a-b for a,b in zip(mid,lo)])),row=2,col=2)
    fig.add_trace(go.Scatter(x=LABELS,y=[gaps[v]['generated_mean'] for v in VARIANTS],mode='markers',marker=dict(size=10,color=COLORS),showlegend=False),row=2,col=2)
    fig.add_hline(y=gaps['baseline']['observed'],line_dash='dash',line_color='#dc2626',annotation_text='Observed gap',row=2,col=2);fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=2,col=2)
    fig.update_yaxes(title_text='Dual minus Low score points',row=2,col=2)
    for variant,key,color,name in (('baseline','flag_rate','#64748b','Mismatch flagged'),('window_correction','applied_rate','#2563eb','Window action'),('always_correction','applied_rate','#d97706','Always action')):
        fig.add_trace(go.Bar(x=['26–100','151–175','Other'],y=[s['groups']['all'][q]['models'][variant][key]['mean'] for q in ('early','late','outside')],name=name,marker_color=color),row=3,col=1)
    fig.update_yaxes(title_text='Fraction of forecast trials',range=[0,1],row=3,col=1)
    cutoffs=sorted({int(k.split('-')[1]) for k in s['gains']})
    for j,(color,name) in enumerate((('#2563eb','Choice residual gain'),('#d97706','Reward residual gain'))):
        fig.add_trace(go.Scatter(x=cutoffs,y=[mean(s['gains'][f'{f}-{c}']['gains'][j] for f in range(5)) for c in cutoffs],mode='lines+markers',name=name,line=dict(color=color)),row=3,col=2)
    fig.add_hline(y=0,line_dash='dot',line_color='#64748b',row=3,col=2);fig.update_xaxes(title_text='Training cutoff',row=3,col=2)
    fig.update_layout(height=1350,width=1250,template='plotly_white',title=dict(text='MAB window observer and bounded correction<br><sup>'+('ENGINEERING FIXTURES' if s['engineering'] else 'Common 60 participants; target-fold-excluding gains and past-only triggers')+'</sup>',x=.04),
        margin=dict(t=115,b=210),legend=dict(orientation='h',y=-.12,yanchor='top',font=dict(size=10)))
    fig.add_annotation(text='Negative choice-loss changes favor correction. Bootstrap bars condition on fitted models. Gap bars instead show conditional cohort simulation noise.<br>'+
        'Window and always forecasts are identical inside windows on the same recorded history; fresh trajectories can differ through earlier feedback.<br>'+
        'Mismatch flags are heuristics, not diagnoses. Windows were selected from this same cohort. No actor promotion or human assistance claim.',
        xref='paper',yref='paper',x=0,y=-.21,showarrow=False,xanchor='left',font=dict(size=11))
    fig.write_html(root/'FIGURES.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});fig.write_json(root/'FIGURES.json')
    view=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.08,subplot_titles=(
        'Choice forecast loss scored after the actual response','Mismatch strength before the current choice','Maximum bounded logit change before choice','Forecast probability of choosing a red option'))
    width=7;buttons=[];index=[]
    for number,p in enumerate(s['individual']):
        who=p['participant'];name='jobs/evaluate-'+who+'.json.gz';assert sha(root/name)==v['files_sha256'][name];j=json.loads(gzip.decompress((root/name).read_bytes()))['result'];base=j['models']['baseline']['forecasts'];corr=j['models']['window_correction']['forecasts'];t=[r['index'] for r in base];visible=number==0
        data=((1,[r['choice_nll'] for r in base],'Baseline NLL','#64748b'),(1,[r['choice_nll'] for r in corr],'Corrected NLL','#2563eb'),
            (2,[r['strength'] for r in base],'Choice residual strength','#64748b'),(2,[r['strength'] if r['applied'] else None for r in corr],'Correction triggered','#2563eb'),
            (3,[max(abs(z) for z in r['shift']) for r in corr],'Maximum logit change','#2563eb'),
            (4,[sum(r['probabilities'][3:]) for r in base],'Baseline P(red)','#64748b'),(4,[sum(r['probabilities'][3:]) for r in corr],'Corrected P(red)','#2563eb'))
        for row,y,label,color in data:view.add_trace(go.Scatter(x=t,y=y,mode='markers' if label=='Correction triggered' else 'lines',name=label,line=dict(color=color),marker=dict(color=color,size=6),visible=visible,
            customdata=[[r['observed_choice'],r['observed_reward'],r['responses_in_buffer']] for r in base],hovertemplate='Trial %{x}: %{y:.4f}<br>Choice observed afterward: %{customdata[0]}<br>Reward afterward: %{customdata[1]}<br>Past responses: %{customdata[2]}<extra>%{fullData.name}</extra>'),row=row,col=1)
        buttons.append(dict(label=who.replace('reconstructed_','')+' · '+p['profile'],method='update',args=[{'visible':[i//width==number for i in range(len(s['individual'])*width)]},{'title.text':'MAB observed-history observer: '+who+'<br><sup>Sequential next-25 forecasts; '+p['profile']+' is reporting metadata only</sup>'}]))
        index.append({'participant':who,'profile':p['profile'],'job_file':name,'forecast_field':'result.models.window_correction.forecasts','reconstruction_field':'result.models.window_correction.full_history_observations'})
    for row in range(1,5):
        for start,end in ((25.5,100.5),(150.5,175.5)):view.add_vrect(x0=start,x1=end,fillcolor='#dbeafe',opacity=.25,line_width=0,row=row,col=1)
    view.add_hline(y=1,line_dash='dot',line_color='#dc2626',row=2,col=1);view.update_yaxes(range=[0,1.05],row=3,col=1);view.update_yaxes(range=[0,1],row=4,col=1);view.update_xaxes(title_text='Trial',row=4,col=1)
    view.update_layout(height=1250,width=1250,template='plotly_white',title=dict(text='MAB observed-history observer<br><sup>Select a participant; shaded periods permit correction, subject to past evidence</sup>',x=.04),
        updatemenus=[dict(buttons=buttons,direction='down',x=0,y=1.09,xanchor='left')],margin=dict(t=160,b=160),legend=dict(orientation='h',y=-.08,font=dict(size=10)))
    view.add_annotation(text='The trigger uses the previous 20 trial positions and at least eight responses; current choice/reward appear afterward for evaluation only.<br>'+
        'Forecast fits refresh at 25-trial boundaries. Curves share actual recorded feedback; they do not represent counterfactual human intervention outcomes.<br>'+
        'Full-history reconstruction records are retained separately in each compressed job. Flags are heuristic and windows were selected post hoc.',
        xref='paper',yref='paper',x=0,y=-.15,showarrow=False,xanchor='left',font=dict(size=11))
    view.write_html(root/'OBSERVER.html',include_plotlyjs=True,full_html=True,config={'displaylogo':False});view.write_json(root/'OBSERVER.json')
    (root/'OBSERVER_INDEX.json').write_text(json.dumps({'verification_file_sha256':sha(root/'VERIFICATION.json'),'participants':index,'scope':'Chronological forecast viewer; separate full-history field is reconstruction only.'},indent=2)+'\n')
    print('Wrote aggregate figures and participant observer viewer.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'reports/profile-fidelity-v2/mab-window-observer-20261202')
    render(parser.parse_args().output_dir.resolve())
