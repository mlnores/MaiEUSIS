#!/usr/bin/env python3
"""Create offline interactive and printable scientific reports from audited data.

Plotly supplies interactive charts. PGFPlots supplies editable vector figures
for the PDF; both are generated from the same numeric chart specifications.
"""
import argparse
import collections
import csv
import hashlib
import html
import json
import math
import statistics as st
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
PCOLORS=('#0072B2','#D55E00','#009E73','#A34892')
SHORT=('MAB spec.','TBS spec.','Dual','Low expr.')
ARMS=('A','C','D','E','F','E_prior','F_prior','E_needs','F_needs')
ASSISTED=ARMS[1:]
LABELS={'A':'No assistance','C':'Generic direct','D':'Generic Socratic','E':'Personalized direct','F':'Personalized Socratic',
        'E_prior':'Direct plus profile prior','F_prior':'Socratic plus profile prior',
        'E_needs':'Direct plus needs focus','F_needs':'Socratic plus needs focus'}
ARM_COLORS={a:('#0072B2' if a.startswith(('C','E')) else '#A34892') for a in ARMS}
ARM_COLORS['A']='#6C7680'


def num(v,d=2,signed=False):return format(0 if abs(v)<1e-10 else v,('+' if signed else '')+',.'+str(d)+'f')


def tex(v):
    result=str(v)
    for a,b in [('\\',r'\textbackslash{}'),('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#'),('$',r'\$')]:result=result.replace(a,b)
    return result.replace('−','-').replace('–','-').replace('—','--').replace('→','to').replace('×',r'$\times$').replace('ρ',r'$\rho$')


def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def latex_table(headers,rows,cols=None,size=r'\small'):
    cols=cols or 'X'+'r'*(len(headers)-1)
    return size+'\n'+r'\begin{tabularx}{\linewidth}{@{}'+cols+r'@{}}\toprule'+'\n'+' & '.join(r'\textbf{'+tex(x)+'}' for x in headers)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(tex(v) for v in row)+r'\\' for row in rows)+r'\bottomrule\end{tabularx}\normalsize'+'\n'


class Figures:
    def __init__(self,root):self.root=root;self.specs={};self.plots={};self.first=True;self.fragments={}

    def add(self,identifier,title,xlabel,ylabel,kind,**data):
        spec={'id':identifier,'title':title,'xlabel':xlabel,'ylabel':ylabel,'kind':kind,**data};self.specs[identifier]=spec
        fig=go.Figure()
        if kind=='bar':
            for series in data['series']:
                fig.add_trace(go.Bar(x=data['labels'],y=series['values'],name=series['name'],marker_color=series.get('color','#0072B2')))
            fig.update_layout(barmode='group',xaxis_tickangle=-30)
        elif kind=='scatter':
            for series in data['series']:
                fig.add_trace(go.Scatter(x=series['x'],y=series['y'],name=series['name'],text=series.get('text'),mode=series.get('mode','markers'),
                    marker=dict(size=8,color=series.get('color','#0072B2')),line=dict(color=series.get('color','#0072B2'),dash=series.get('dash','solid')),
                    hovertemplate='%{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra>%{fullData.name}</extra>'))
                if identifier.startswith('movement-'):
                    fig.add_annotation(x=series['x'][-1],y=series['y'][-1],ax=series['x'][0],ay=series['y'][0],
                        xref='x',yref='y',axref='x',ayref='y',text='',showarrow=True,arrowhead=2,arrowwidth=1.5,arrowcolor=series['color'])
        elif kind=='heatmap':
            fig.add_trace(go.Heatmap(z=data['z'],x=data['labels'],y=data['rows'],colorscale='RdBu' if data.get('diverging',True) else 'Blues',
                zmid=0 if data.get('diverging',True) else None,zmin=data.get('zmin'),zmax=data.get('zmax'),
                text=[[num(v,data.get('digits',1),data.get('diverging',True)) for v in row] for row in data['z']],
                texttemplate='%{text}' if data.get('cell_text',True) else None,colorbar=dict(title=data.get('unit','')),
                hovertemplate='%{y}<br>%{x}<br>%{z:.4f}<extra></extra>'))
            fig.update_yaxes(autorange='reversed')
        elif kind=='stack':
            for series in data['series']:fig.add_trace(go.Bar(x=data['labels'],y=series['values'],name=series['name'],marker_color=series['color']))
            fig.update_layout(barmode='stack',xaxis_tickangle=-30)
        fig.update_layout(template='plotly_white',title=dict(text=title,font=dict(size=20)),font=dict(family='Arial, sans-serif',size=13),
                          xaxis_title=xlabel,yaxis_title=ylabel,height=data.get('height',470),margin=dict(l=90,r=30,t=90,b=100),legend=dict(orientation='h',y=-.28))
        if data.get('zero',False):fig.add_hline(y=0,line_color='#606A74',line_width=1)
        if data.get('xzero',False):fig.add_vline(x=0,line_color='#606A74',line_width=1)
        if data.get('reference') is not None:fig.add_hline(y=data['reference'],line_dash='dash',line_color='#A34B25',annotation_text=data.get('reference_label','Reference'))
        self.plots[identifier]=fig
        self.fragments[identifier]=fig.to_html(full_html=False,include_plotlyjs=self.first,div_id=identifier,config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'svg','filename':identifier}})
        self.first=False
        return identifier

    def pgf(self,s):
        width=s.get('width_cm',16.6);height=s.get('pdf_height_cm',7.7)
        if s['kind']=='heatmap' and len(s['rows'])>20:height=21.0
        legend_y=-.62 if s['kind']=='bar' and max(map(len,s['labels']))>12 else -.33
        opts=[f'width={width}cm',f'height={height}cm','scale only axis=false',
              'axis line style={draw=black!35}','tick style={draw=black!35}','ymajorgrids=true','grid style={black!10}',
              r'font=\small',r'legend style={draw=none,font=\footnotesize,at={(0.5,'+str(legend_y)+r')},anchor=north,legend columns=2}',
              'xlabel={'+tex(s['xlabel'])+'}','ylabel={'+tex(s['ylabel'])+'}',
              r'xlabel style={font=\small}',r'ylabel style={font=\small}']
        body=[]
        if s['kind'] in ('bar','stack'):
            n=len(s['labels']);opts+=['xtick={'+','.join(map(str,range(n)))+'}','xticklabels={'+','.join('{'+tex(x)+'}' for x in s['labels'])+'}',
                'x tick label style={rotate=35,anchor=east,font=\\footnotesize}','xmin=-0.6',f'xmax={n-.4}']
            values=[v for ser in s['series'] for v in ser['values']]
            if s['kind']=='stack':values += [sum(ser['values'][i] for ser in s['series']) for i in range(n)]
            values += [0,s.get('reference') or 0];lo=min(values);hi=max(values);span=hi-lo or 1
            opts+=['ymin='+str(lo-.08*span if lo<0 else 0),'ymax='+str(hi+.10*span),'enlarge y limits=false']
            opts+=['ybar stacked' if s['kind']=='stack' else 'ybar','bar width='+('9pt' if len(s['series'])<3 else '6pt')]
            for j,series in enumerate(s['series']):
                body.append(r'\addplot+[color=c'+str(j)+r',fill=c'+str(j)+r',draw=none,area legend] coordinates {'+' '.join(f'({i},{v:.12g})' for i,v in enumerate(series['values']))+'};')
                body.append(r'\addlegendentry{'+tex(series['name'])+'}')
        elif s['kind']=='scatter':
            opts+=['enlarge x limits=0.08','enlarge y limits=0.10']
            for j,series in enumerate(s['series']):
                mode=series.get('mode','markers');sty='only marks,mark=*,mark size=1.8pt' if mode=='markers' else 'thick,mark=*' if 'markers' in mode else 'no marks,thick'
                if series.get('dash')=='dash':sty+=',dashed'
                body.append(r'\addplot+['+sty+',color=c'+str(j)+'] coordinates {'+' '.join(f'({x:.12g},{y:.12g})' for x,y in zip(series['x'],series['y']))+'};')
                body.append(r'\addlegendentry{'+tex(series['name'])+'}')
                if s['id'].startswith('movement-'):
                    body.append(r'\draw[->,thick,color=c'+str(j)+'] (axis cs:'+f'{series["x"][0]},{series["y"][0]}) -- (axis cs:{series["x"][-1]},{series["y"][-1]});')
        elif s['kind']=='heatmap':
            n=len(s['labels']);nr=len(s['rows']);opts+=['view={0}{90}','y dir=reverse','ymajorgrids=false',f'xmin=-0.5,xmax={n-.5},ymin=-0.5,ymax={nr-.5}',
                'xtick={'+','.join(map(str,range(n)))+'}','xticklabels={'+','.join('{'+tex(x)+'}' for x in s['labels'])+'}',
                r'x tick label style={rotate=35,anchor=east,font=\scriptsize}',
                'ytick={'+','.join(map(str,range(nr)))+'}','yticklabels={'+','.join('{'+tex(x)+'}' for x in s['rows'])+'}',
                r'y tick label style={font=\scriptsize}', 'colorbar',r'colorbar style={yticklabel style={font=\scriptsize},title={'+tex(s.get('unit',''))+r'},title style={font=\scriptsize}}']
            values=np.array(s['z']);limit=float(np.abs(values).max()) or 1
            lo=s.get('zmin',-limit if s.get('diverging',True) else 0);hi=s.get('zmax',limit if s.get('diverging',True) else float(values.max()) or 1)
            opts+=['point meta min='+str(lo),'point meta max='+str(hi),'colormap name='+('diverge' if s.get('diverging',True) else 'sequential')]
            points=['x y meta']+[f'{x} {y} {z:.12g}' for y,row in enumerate(s['z']) for x,z in enumerate(row)]
            body.append(r'\addplot[matrix plot*,mesh/cols='+str(n)+r',point meta=explicit] table[meta=meta] {'+'\n'+'\n'.join(points)+'\n};')
            if s.get('cell_text',True) and nr<=12:
                for y,row in enumerate(s['z']):
                    for x,z in enumerate(row):body.append(r'\node[font=\scriptsize,fill=white,fill opacity=.7,text opacity=1,inner sep=0.7pt] at (axis cs:'+f'{x},{y}'+'){'+tex(num(z,s.get('digits',1),s.get('diverging',True)))+'};')
        if s.get('zero',False):
            xmin=-.5 if s['kind'] in ('bar','stack') else min(x for ser in s['series'] for x in ser['x'])
            xmax=len(s['labels'])-.5 if s['kind'] in ('bar','stack') else max(x for ser in s['series'] for x in ser['x'])
            body.append(r'\draw[black!65] (axis cs:'+f'{xmin},0) -- (axis cs:{xmax},0);')
        if s.get('xzero',False):
            ymin=min(y for ser in s['series'] for y in ser['y']);ymax=max(y for ser in s['series'] for y in ser['y'])
            body.append(r'\draw[black!65] (axis cs:'+f'0,{ymin}) -- (axis cs:0,{ymax});')
        if s.get('reference') is not None:
            # A separate plot with domain from current x bounds avoids changing bar positions.
            xmin=-.5 if s['kind'] in ('bar','stack') else min(x for ser in s['series'] for x in ser['x'])
            xmax=len(s['labels'])-.5 if s['kind'] in ('bar','stack') else max(x for ser in s['series'] for x in ser['x'])
            body.append(r'\draw[dashed,thick,color=reference] (axis cs:'+f'{xmin},{s["reference"]}) -- (axis cs:{xmax},{s["reference"]});')
        defs=[]
        for j,series in enumerate(s.get('series',[])):defs.append(r'\definecolor{c'+str(j)+'}{HTML}{'+series.get('color','#0072B2').lstrip('#')+'}')
        return '\n'.join([r'\documentclass[tikz,border=3pt]{standalone}',r'\usepackage[T1]{fontenc}',r'\usepackage{lmodern}',r'\usepackage{pgfplots}',
            r'\pgfplotsset{compat=1.16}',r'\usetikzlibrary{calc}',r'\definecolor{reference}{HTML}{A34B25}',*defs,
            r'\pgfplotsset{colormap={diverge}{rgb255(0cm)=(178,24,43);rgb255(1cm)=(247,247,247);rgb255(2cm)=(33,102,172)},colormap={sequential}{rgb255(0cm)=(247,251,255);rgb255(1cm)=(8,81,156)}}',
            r'\begin{document}\begin{tikzpicture}\begin{axis}['+','.join(opts)+']',*body,r'\end{axis}\end{tikzpicture}\end{document}'])

    def save(self):
        folder=self.root/'figures';folder.mkdir(exist_ok=True)
        for identifier,s in self.specs.items():(folder/(identifier+'.tex')).write_text(self.pgf(s))
        (self.root/'data/chart_specs.json').write_text(json.dumps(self.specs,indent=2))
        (self.root/'data/plotly_figures.json').write_text(json.dumps({k:json.loads(v.to_json()) for k,v in self.plots.items()}))


def build(root):
    d=json.loads((root/'data/analysis.json').read_text());audit=json.loads((root/'audit/audit.json').read_text());a=d['assistance']
    follow_path=root/'data/tbs_content_coverage.json'
    follow=json.loads(follow_path.read_text()) if follow_path.exists() else None
    if follow:
        import tbs_content_coverage_report as coverage_report
        assert follow['audit']['verified'] and follow['source_manifest_sha256']==audit['frozen_manifest_sha256']
    assert audit['complete'] and a['complete'] and not a['engineering']
    absolute=d['absolute_individual'];gi={(r['scope'],r['profile'],r['task'],r['contrast']):r for r in a['groups']}
    g=lambda task,c,profile='all',scope='all':gi[(scope,profile,task,c)]
    people=sorted({r['participant'] for r in absolute},key=lambda p:(PROFILES.index(next(x['profile'] for x in absolute if x['participant']==p)),p))
    f=Figures(root)
    # Empirical reconstruction and prediction.
    fg={r['profile']:r for r in d['mab_fidelity']['groups'] if r['scope']=='all' and r['variant']=='original'}
    f.add('mab-fidelity-groups','Empirical and fresh unassisted MAB group means','Historical profile','MAB reward points','bar',labels=list(SHORT),
          series=[{'name':'Recorded human score','values':[fg[p]['empirical_score'] for p in PROFILES],'color':'#6C7680'},
                  {'name':'Fresh original actor mean','values':[fg[p]['simulation_score'] for p in PROFILES],'color':'#0072B2'}])
    series=[]
    for profile,color in zip(PROFILES,PCOLORS):
        rr=[r for r in d['mab_individual'] if r['profile']==profile];series.append({'name':profile,'color':color,'x':[r['empirical_score'] for r in rr], 'y':[r['simulation_score'] for r in rr],'text':[r['participant'].replace('reconstructed_','') for r in rr]})
    bounds=[0,max(max(s['x']+s['y']) for s in series)*1.04];series.append({'name':'Exact agreement','x':bounds,'y':bounds,'mode':'lines','color':'#808080','dash':'dash'})
    f.add('mab-fidelity-individual','Individual empirical and simulated MAB scores','Recorded human reward','Fresh original actor mean reward','scatter',series=series)
    sens=d['mab_gap_sensitivities'];slabels=['Original','Pool positive learning','Pool negative learning','Pool choice sensitivity','Remove omissions','Training-only fit']
    f.add('mab-gap-sensitivities','Dual-regime minus Low-expression MAB gap','Diagnostic substitution','MAB reward-point difference','bar',labels=slabels,
          series=[{'name':'Fresh group gap','values':[x['mean_dual_minus_low'] for x in sens],'color':'#0072B2'}],zero=True,reference=2070,reference_label='Empirical +2,070',pdf_height_cm=8.5)
    series=[]
    for profile,color in zip(PROFILES,PCOLORS):
        rr=[r for r in d['tbs_latent_individual'] if r['profile']==profile];series.append({'name':profile,'color':color,'x':[people.index(r['participant']) for r in rr],'y':[r['difference'] for r in rr], 'text':[r['participant'].replace('reconstructed_','')+' · '+r['split'] for r in rr]})
    f.add('tbs-latent-prediction','TBS candidate minus legacy predictive log loss','Actor index, ordered by profile','Mean choice log-loss change; lower is better','scatter',series=series,zero=True)
    # Outcomes, exposure, heterogeneity and rankings.
    for task in ('MAB','TBS'):
        unit='MAB reward points' if task=='MAB' else 'TBS target-attainment percentage points'
        f.add(task.lower()+'-effects',task+': mean improvement or interference relative to A','Assistance condition',unit,'bar',labels=list(ASSISTED),
              series=[{'name':'Mean paired effect','values':[g(task,c+'-A')['mean_effect'] for c in ASSISTED],'color':'#0072B2'}],zero=True)
        f.add(task.lower()+'-prompts',task+': delivered prompt counts','Condition','Mean prompts per full session','bar',labels=list(ARMS),
              series=[{'name':'Delivered prompts','values':[st.mean(r['mean_prompts'] for r in absolute if r['task']==task and r['condition']==c) for c in ARMS],'color':'#607D8B'}])
        z=[[g(task,c+'-A',p)['mean_effect'] for c in ASSISTED] for p in PROFILES];limit=max(abs(v) for row in z for v in row) or 1
        f.add(task.lower()+'-profile-effects',task+': effects by historical profile','Condition','Profile','heatmap',labels=list(ASSISTED),rows=[p+' (n='+str(fg[p]['actors'])+')' for p in PROFILES],z=z,zmin=-limit,zmax=limit,unit='points' if task=='MAB' else 'pp',digits=1,pdf_height_cm=6.1)
        f.add(task.lower()+'-directions',task+': improved, unchanged or worse than A','Condition','Actors after six-repetition averaging','stack',labels=list(ASSISTED),
              series=[{'name':label,'values':[g(task,c+'-A')[key] for c in ASSISTED],'color':color} for label,key,color in [('Improved','better','#009E73'),('Unchanged','same','#B3BCC5'),('Worse','worse','#D55E00')]])
        ii={(r['participant'],r['contrast']):r for r in a['individual_results'] if r['task']==task};z=[[ii[(p,c+'-A')]['mean_effect'] for c in ASSISTED] for p in people];limit=max(abs(v) for row in z for v in row) or 1
        rows=[p.replace('reconstructed_','')+' · '+SHORT[PROFILES.index(ii[(p,'C-A')]['profile'])] for p in people]
        f.add(task.lower()+'-individual-effects',task+': every actor and assistance condition','Condition','Actor and profile','heatmap',labels=list(ASSISTED),rows=rows,z=z,zmin=-limit,zmax=limit,cell_text=False,unit='points' if task=='MAB' else 'pp',height=1500)
        ranks=[next(r for r in d['rank_counts'] if r['task']==task and r['condition']==arm) for arm in ARMS]
        f.add(task.lower()+'-rank-occupancy',task+': rank occupancy with ties shared','Rank; 1 is highest performance','Condition','heatmap',labels=[str(i) for i in range(1,10)],rows=list(ARMS),
              z=[[r['rank_'+str(i)] for i in range(1,10)] for r in ranks],diverging=False,unit='Actor equivalents',digits=1,pdf_height_cm=8.0)
    # Cross-task preservation: task axes always retain their own units.
    for contrast,identifier,title in [('C-A','generic-direct-paired','Generic direct versus no assistance'),('D-A','generic-socratic-paired','Generic Socratic versus no assistance'),
        ('E_needs-C','needs-direct-paired','Needs-focused direct versus generic direct'),('F_needs-D','needs-socratic-paired','Needs-focused Socratic versus generic Socratic')]:
        series=[]
        for p,color in zip(PROFILES,PCOLORS):
            rr=[r for r in a['preservation_results'] if r['profile']==p and r['contrast']==contrast]
            series.append({'name':p,'color':color,'x':[r['MAB_effect_points'] for r in rr],'y':[r['TBS_effect_percentage_points'] for r in rr],
                           'text':[r['participant'].replace('reconstructed_','')+' · weaker='+str(r['weaker_task']) for r in rr]})
        f.add(identifier,title,'MAB effect in reward points','TBS effect in target-attainment pp','scatter',series=series,zero=True,xzero=True)
    # Local probe effects, separated from full-session gains.
    pg=a['content_probe_analysis']['groups']
    for task in ('MAB','TBS'):
        labels=['Needs − task-aware','Needs − untargeted']
        series=[]
        for metric,label,color in [('expected_immediate_gain','Expected gain','#0072B2'),('realized_gain','Realized gain','#D55E00')]:
            values=[next(r['mean_effect'] for r in pg if r['scope']==r['profile']=='all' and r['task']==task and r['style']=='socratic' and r['processing']=='shared_content' and r['contrast']=='needs_focused-'+base and r['metric']==metric) for base in ('task_aware','untargeted_focus')]
            series.append({'name':label,'values':values,'color':color})
        f.add(task.lower()+'-content-probes',task+': local Socratic content effects','Matched content comparison','Immediate points per eligible probe','bar',labels=labels,series=series,zero=True,pdf_height_cm=7.0)
    # Evolution within each task, using audited accumulated outcomes.
    trajectories=list(csv.DictReader((root/'audit/trajectories.csv').open()))
    for task in ('MAB','TBS'):
        index={(r['condition'],int(r['step'])):float(r['mean_primary']) for r in trajectories if r['task']==task and r['profile']=='all'}
        steps=range(1,201 if task=='MAB' else 25);series=[]
        for arm,color in zip(('C','D','E_needs','F_needs'),('#0072B2','#A34892','#009E73','#D55E00')):
            series.append({'name':arm,'color':color,'x':list(steps),'y':[index[(arm,i)]-index[('A',i)] for i in steps],'mode':'lines'})
        f.add(task.lower()+'-progress',task+': accumulated difference as the task advances','Choice number' if task=='MAB' else 'Completed block',
              'Cumulative MAB reward difference' if task=='MAB' else 'Cumulative attained blocks as pp of all 24 blocks','scatter',series=series,zero=True,pdf_height_cm=7.0)
    # Per-profile movement in the absolute MAB/TBS plane for four central arms.
    for arm in ('C','D','E_needs','F_needs'):
        series=[]
        for p,color in zip(PROFILES,PCOLORS):
            vals=[]
            for c in ('A',arm):vals.append([st.mean(r['mean_primary'] for r in absolute if r['profile']==p and r['condition']==c and r['task']==task) for task in ('MAB','TBS')])
            series.append({'name':p+' A → '+arm,'color':color,'x':[v[0] for v in vals],'y':[v[1] for v in vals],'mode':'lines+markers','text':['A',arm]})
        f.add('movement-'+arm,'Profile means: A to '+arm,'Mean MAB reward points','Mean TBS target attainment (%)','scatter',series=series,pdf_height_cm=7.0)
    if follow:
        old_coverage=json.loads((root/'audit/baseline_and_probe_coverage.json').read_text())['tbs_probe_remaining_choices']
        coverage_report.figures(f,follow,old_coverage)
    f.save()
    # An interactive per-actor movement view covers all eight assisted settings.
    move=go.Figure();vis=[]
    for ia,arm in enumerate(ASSISTED):
        for p,color in zip(PROFILES,PCOLORS):
            ps=[person for person in people if next(r['profile'] for r in absolute if r['participant']==person)==p];x=[];y=[];texts=[]
            for person in ps:
                for c in ('A',arm):
                    x.append(next(r['mean_primary'] for r in absolute if (r['participant'],r['condition'],r['task'])==(person,c,'MAB')))
                    y.append(next(r['mean_primary'] for r in absolute if (r['participant'],r['condition'],r['task'])==(person,c,'TBS')))
                    texts.append(person.replace('reconstructed_','')+' · '+c)
                x.append(None);y.append(None);texts.append('')
            move.add_trace(go.Scatter(x=x,y=y,mode='lines+markers',name=p,line=dict(color=color,width=1),marker=dict(color=color,size=5),text=texts,visible=ia==0,
                                     hovertemplate='%{text}<br>MAB=%{x:.1f}<br>TBS=%{y:.2f}%<extra></extra>'))
    buttons=[dict(label=arm,method='update',args=[{'visible':[k//4==i for k in range(32)]},{'title':'Individual movement from A to '+arm}]) for i,arm in enumerate(ASSISTED)]
    move.update_layout(template='plotly_white',title='Individual movement from A to C',xaxis_title='Mean MAB reward points',yaxis_title='Mean TBS target attainment (%)',height=650,
                       updatemenus=[dict(buttons=buttons,x=1,y=1.18)],legend=dict(orientation='h'))
    movement_html=move.to_html(full_html=False,include_plotlyjs=False,div_id='movement-individual',config={'displaylogo':False,'responsive':True,'toImageButtonOptions':{'format':'svg'}})
    (root/'data/movement_figure.json').write_text(move.to_json())
    # Narrative sections are shared by HTML and PDF.
    effectrows=[]
    for arm in ASSISTED:
        effectrows.append([arm,num(g('MAB',arm+'-A')['mean_effect'],2,True),num(g('TBS',arm+'-A')['mean_effect'],3,True),
                           num(st.mean(r['mean_prompts'] for r in absolute if r['task']=='MAB' and r['condition']==arm)),
                           num(st.mean(r['mean_prompts'] for r in absolute if r['task']=='TBS' and r['condition']==arm))])
    designrows=[['A','No assistance','No prompts'],['C / D','Task-aware generic support','Direct / Socratic'],['E / F','Existing personalization','Calibration and online delivery; some behavioral content'],
                ['E_prior / F_prior','Profile-prior extension','Weak historical prior added to personalized support'],['E_needs / F_needs','Needs-focused extension','Public behavior selects focus; scheduling can also change']]
    behaviorrows=[[r['metric'].replace('_',' '),num(r['pearson'],3),num(r['spearman'],3),num(r['mae'],3)] for r in d['mab_behavior_fidelity'] if r['profile']=='all']
    latentrows=[[r['scope'],r['actors'],num(r['legacy_log_loss'],5),num(r['candidate_log_loss'],5),num(r['difference'],5,True),str(r['better'])+'/'+str(r['actors'])] for r in d['tbs_latent_groups'] if r['profile']=='all']
    preservationrows=[]
    for contrast in ('C-A','D-A','E-A','F-A','E_needs-A','F_needs-A','E_needs-C','F_needs-D'):
        rr=next(r for r in d['preservation_summary'] if r['contrast']==contrast and r['profile']=='all');preservationrows.append([contrast,rr['weaker_improved_stronger_preserved'],rr['opposite_signs'],rr['any_task_harm']])
    selectedcontrasts=('E-C','F-D','E_prior-E','F_prior-F','E_needs-E_prior','F_needs-F_prior','E_needs-C','F_needs-D')
    contrastrows=[[c,num(g('MAB',c)['mean_effect'],2,True),num(g('TBS',c)['mean_effect'],3,True),str(g('MAB',c)['better'])+'/'+str(g('MAB',c)['same'])+'/'+str(g('MAB',c)['worse']),
                   str(g('TBS',c)['better'])+'/'+str(g('TBS',c)['same'])+'/'+str(g('TBS',c)['worse'])] for c in selectedcontrasts]
    gaprows=[[slabels[i],num(r['mean_dual_minus_low'],1,True),num(100*r['fraction_three_repeat_reversals'],1)+'%',num(100*r['fraction_three_repeat_gaps_at_least_original_reversal'],1)+'%'] for i,r in enumerate(sens)]
    checks=[['Export file digests',f'{audit["export_files_verified"]:,} verified'],['Replayed sessions / trials',f'{audit["counts"]["sessions"]:,} / {audit["counts"]["trials"]:,}'],
            ['Independent A trajectory digests','720 verified'],
            ['Native validation records checked',f'{audit["counts"]["native_validation_trials"]:,} comparison trials'],['Largest numerical replay difference',f'{audit["maximum_absolute_numeric_error"]:.3g}'],
            ['Matched probe opportunities / deliveries',f'{audit["counts"]["probe_opportunities"]:,} / {audit["counts"]["probe_delivered"]:,} style-specific'],
            ['Structural zero-control pairs checked',f'{audit["counts"]["negative_control_pairs"]:,}'],['MAB score and fitted-likelihood checks','60 actors'],['TBS chronological prediction and fitted objectives','60 actors']]
    sections=[]
    def section(identifier,title,paragraphs=(),figures=(),tab=None,notes=()):sections.append({'id':identifier,'title':title,'paragraphs':list(paragraphs),'figures':list(figures),'table':tab,'notes':list(notes)})
    section('summary','Main findings',[
        'This proof-of-concept study compares assistance mechanisms for 60 empirically reconstructed actors across MAB and TBS. All 360 scientific packages completed: 6,480 comparison sessions and 720 calibrations. Each actor contributes six matched repetitions per task and condition. Repetitions are averaged within actors; the cohort contains 60 people, not 6,480 independent participants.',
        'Generic direct support C improves mean MAB reward by 706.94 points and TBS target attainment by 4.086 percentage points relative to A. Needs-focused direct support E_needs differs from C by +7.50 MAB points and −2.384 TBS percentage points. Needs-focused Socratic support F_needs differs from generic Socratic D by +3.61 MAB points and −0.243 TBS percentage points. These small or negative increments do not establish an overall personalization advantage.',
        'Three qualifications shape interpretation. The unassisted actors only partly preserve empirical differences. The new TBS latent-pair model has a small aggregate predictive improvement that does not extend to the previously examined evaluation subgroup. The matched TBS content test misses the decision positions where the needs selector would choose target-gap review.',
        'The results identify promising comparisons and implementation limits for a human study. They do not validate the assumed assistance-response mechanisms, actual recommendation wording, human understanding or human benefit.'
    ],tab=(['Arm','MAB effect vs A','TBS effect vs A pp','MAB prompts','TBS prompts'],effectrows))
    section('design','Study design and interpretation',[
        'The common cohort excludes E002 and E003 from both tasks because all 138 historically unknown TBS choices occur in those two participants. The retained cohort contains 20 MAB-specialised, 23 TBS-specialised, 10 Dual-regime and 7 Low-expression participants. Original profile labels and continuous core scores remain fixed. Low-expression describes weaker expression of the empirical patterns; it is not a diagnosis of low competence.',
        'MAB consists of 200 choices, the first 50 stable and the remaining 150 volatile. Its primary outcome is total reward points. TBS consists of 24 blocks of eight choices; its primary outcome is the fraction of targets attained, reported here in percentage points. A final-trial win multiplies the whole accumulated block score. Immediate expected gain, final score and eventual target attainment are different quantities.',
        'All assisted arms use receptiveness 0.6, with no added reactance or distraction. Original actor parameters are unchanged and private actor information never enters the assistant. Six repetitions share keyed environment, choice, omission and outcome streams across arms; different choices can still lead to different outcomes. Calibration is shared in the main comparison.',
        'These nine arms are not the full two-content by two-delivery by two-style factorial proposed in the email. E/F already combine several functions; the prior and needs extensions also retain online delivery. Full-session contrasts therefore combine content, scheduling and subsequent trajectory changes. The matched-state probes isolate local content effects under their stated processing assumptions.',
        'The 16 development and 44 previously examined evaluation participants are internal descriptive subsets. The historical full-data actor fits and profiles are not an untouched external validation sample. Results below emphasize all 60 actors, with subgroup tables provided in the data files.'
    ],tab=(['Arms','Support','Distinction'],designrows))
    section('fidelity','Unassisted MAB reconstruction',[
        'The dedicated fidelity experiment uses 1,536 fresh realizations per actor and six diagnostic variants. Original-actor means are 8,428.08 for MAB-specialised, 7,361.98 for TBS-specialised, 7,896.73 for Dual-regime and 7,760.93 for Low-expression. The empirical means are 8,985.00, 7,143.48, 8,470.00 and 6,400.00 respectively.',
        'The Dual-regime minus Low-expression gap is +135.80 points, compared with +2,070 empirically. Averaging many fresh runs removes the earlier reversal in the mean, but preserves only about 6.6% of the empirical separation. Excluding E002/E003 leaves both of these groups unchanged. The original unassisted discrepancy cannot be caused by AI assistance because neither the empirical baseline nor these fresh A actors receives assistance.',
        'Individual score agreement is moderate: Pearson r=0.534 and Spearman r=0.571 across the 60 actor means. Mean absolute score discrepancy is about 1,700 points. Exact source-score and fitted-likelihood reproduction establishes that records and parameters were imported consistently; it does not establish autonomous behavioral fidelity.'
    ],figures=['mab-fidelity-groups','mab-fidelity-individual'],notes=['Fresh means average 1,536 runs for each actor. Predictive variability and uncertainty in the actor model are distinct; fitted-parameter uncertainty is not included.'])
    section('reversal','Why the unassisted MAB ordering can reverse',[
        'In 512 independent batches of three repetitions from the original-actor diagnostic runs, Dual-regime scores below Low-expression in 40.8% of batches. A gap at least as negative as the earlier −1,143.33-point reversal occurs in 2.9% of batches. Thus a reversal is plausible under the declared generator even though the 1,536-run mean estimate is slightly positive; the earlier large reversal is relatively unusual in this diagnostic distribution.',
        'Pooling choice sensitivity changes the mean gap to +1,029.93; pooling negative-outcome learning changes it to +627.91. Pooling positive-outcome learning produces −339.01; removing omissions produces −153.03. These are one-component sensitivity substitutions, not selected improved actors or causal explanations of the empirical group difference.',
        'Behavioral preservation varies by metric. Exploration measures retain stronger individual ordering than scores or switching after non-positive outcomes. Twenty-one of the supplied full-data MAB fits carry a boundary flag. Stronger cognitive-model and parameter-uncertainty checks remain necessary. Historical schedules and RNG state are unavailable, so fresh-environment variation and model misspecification cannot be cleanly separated.'
    ],figures=['mab-gap-sensitivities'],tab=(['Metric','Pearson r','Spearman r','Mean abs. error'],behaviorrows),notes=['Rate errors are on a 0 to 1 scale; score error is in reward points. These are descriptive correlations across original actor means.'])
    section('latent','TBS reconstruction with latent displayed pairs',[
        'The candidate model sums over the eight possible displayed option pairs inside a joint choice/gain likelihood. Observed choices and gains constrain the possible pairs; inferred pairs are not treated as original recovered records. The source-confirmed sampling prior is uniform with replacement. Timeouts remain separately recorded.',
        'Models are fit on blocks 1–16 for chronological prediction on blocks 17–24. Choice probabilities marginalize the missing pair before the current gain is seen. Earlier observed test feedback can inform the next prediction. Full-data fits are separately retained as candidate actors, and are not substituted into the assistance experiment.',
        'Mean choice log loss changes from 0.59638 to 0.59382 across actors, an improvement of 0.00256; 34 of 60 actors improve and 26 worsen. Development actors improve by 0.01103 on average (13/16), whereas the previously examined evaluation actors worsen by 0.00052 (21/44 improve). The candidate therefore has no demonstrated broad predictive advantage in the evaluation complement.',
        'All 60 full-data and training fits report convergence. That is an optimization check, not evidence of cognitive validity. Excluding E002/E003 leaves no unknown non-timeout choices; the missing-choice sensitivity is consequently identical in this cohort. Uncertainty about displayed pairs remains.'
    ],figures=['tbs-latent-prediction'],tab=(['Scope','Actors','Legacy loss','Candidate loss','Change','Improved'],latentrows))
    section('outcomes','Full-session assistance effects',[
        'C produces the largest mean TBS improvement (+4.086 pp) and a substantial MAB improvement (+706.94 points). E_needs has the largest mean MAB improvement (+714.44), only 7.50 points above C. This descriptive difference across six repetitions does not establish a reliable superiority of E_needs.',
        'D improves mean MAB reward by 398.89 points and TBS attainment by 0.556 pp. E/F and their extensions usually deliver fewer prompts than C/D. F has a slightly negative mean TBS effect (−0.035 pp); F_needs reaches +0.313 pp. Fewer prompts are an exposure difference, not a measured reduction in human burden or evidence of better support.',
        'In TBS, E, E_prior and E_needs have identical primary outcomes for every actor after averaging repetitions, despite very small prompt-count differences. Additional direct wording cannot alter this simulator when the recommended option and delivery are otherwise identical. All effects remain conditional on the specified receptiveness and response rules.'
    ],figures=['mab-effects','tbs-effects','mab-prompts','tbs-prompts'])
    section('profiles','Effects differ across profiles and individuals',[
        'C improves MAB outcomes for 55 actors and worsens them for five; it improves TBS outcomes for 58 and worsens them for two. D improves MAB for 50 and worsens it for ten; its TBS outcomes improve for 33, tie for three and worsen for 24. Aggregate improvement therefore coexists with individual interference.',
        'Generic Socratic D has negative mean TBS effects for TBS-specialised (−0.302 pp) and Dual-regime (−0.764 pp), while Low-expression improves by +4.563 pp. Relative to D, F_needs improves the Dual-regime mean by +1.181 pp but reduces the Low-expression mean by −2.282 pp. In MAB, F_needs versus D is +295.24 for Low-expression and −135.00 for Dual-regime. These task-specific trade-offs are relevant to the research question; they do not support four fixed profile scripts.',
        'The profile heatmaps use equal weight for each actor within its group. Overall means weight actors equally, so profile sizes differ. Equal-profile macro averages and development/evaluation scopes are supplied separately. Groups of seven or ten actors warrant particular caution; no population-level significance or human-treatment claim is made.'
    ],figures=['mab-profile-effects','tbs-profile-effects','mab-directions','tbs-directions'])
    section('increments','Additional contribution of personalization',[
        'Existing personalization E−C is −31.94 MAB points and −2.384 TBS pp; F−D is −25.83 MAB points and −0.590 TBS pp. Adding the historical prior alone changes very little with full calibration: E_prior−E is −7.78 MAB points and zero TBS pp; F_prior−F is −8.33 MAB points and zero TBS pp.',
        'Needs-focused support improves the mean relative to the prior-only extension: E_needs−E_prior is +47.22 MAB points, and F_needs−F_prior is +37.78 points and +0.347 TBS pp. Against the stronger generic comparators, however, net changes are +7.50 points/−2.384 pp for direct support and +3.61 points/−0.243 pp for Socratic support.',
        'These full-session comparisons do not isolate what guidance addresses from when it is delivered. In particular, the named needs selector uses public behavior and current task state; historical profile scores provide weak scheduling priors. The study does not yet show that profile-informed content itself adds value beyond task-aware generic content.'
    ],tab=(['Contrast','MAB points','TBS pp','MAB better/same/worse','TBS better/same/worse'],contrastrows),figures=['needs-direct-paired','needs-socratic-paired'])
    section('preservation','Helping the weaker task while preserving the stronger',[
        'For this descriptive analysis, the relatively weaker task is the one with the lower supplied core-profile z-score for that individual. It is not whichever task has the lower raw score, nor an independent diagnosis of competence. A successful preservation case requires a strictly positive paired effect in that task and a non-negative effect in the other.',
        'C−A meets this criterion for 53/60 actors. The corresponding counts are 29 for D, 45 for E, 33 for F, 44 for E_needs and 30 for F_needs. Against generic support rather than A, E_needs−C qualifies for only 2/60 actors and F_needs−D for 9/60. Opposite-sign task effects remain common in the incremental comparisons.',
        'Assisted changes in profile ordering can be a meaningful compensation pattern. They must be distinguished from unassisted reconstruction discrepancies, which this study also finds. The two-dimensional plots retain the separate MAB and TBS units; no mixed-unit global score is constructed.'
    ],tab=(['Contrast','Weaker improves stronger preserved','Opposite signs','Any task harmed'],preservationrows),figures=['generic-direct-paired','generic-socratic-paired'])
    section('content','Matched-state content effects and controls',[
        'The local probes compare task-aware, needs-focused and untargeted focus at identical unassisted states, using the same delivery, alternatives, receptiveness and random draws. They evaluate one counterfactual choice and never feed it back into the anchor session. The audit verifies 70,560 style-specific probe opportunities, 44,774 delivered probes and 132,366 structural zero-control pairs. These state counts are not additional independent participants.',
        'For Socratic MAB, needs-focused minus task-aware content changes expected immediate gain by +0.633 points per delivered probe, but realized gain by −0.354. Against untargeted focus the changes are +0.388 and −0.125 respectively. Expected gain is evaluator-scored under the declared environment; hidden probabilities do not select the cue. The disagreement between expected and realized contrasts reflects the sampled outcomes and limits a simple benefit claim.',
        'All direct content-only contrasts are zero by construction: the response rule still targets the same recommended option. All reference-processing contrasts are also zero, as required when focus is ignored. Those are negative controls, not evidence that personalized wording has no effect on real people.',
        'For TBS, needs-focused and task-aware content have the same selected focus in every delivered probe: 8,640 expected-gain probes in each style, plus 6,684 final-choice direct and 8,640 final-choice Socratic probes. No needs-focused target-gap probe occurs. Every-fourth-choice sampling in an eight-choice block reaches only five choices remaining and the final choice; the target-gap selector requires two or three choices remaining. The zero TBS difference therefore does not test that intended contrast.',
        'Against untargeted TBS focus, needs-focused Socratic support gives −0.390 expected immediate points and −0.691 realized points per probe. Untargeted focus sometimes selects target-gap review at the earlier sampled state. Final-choice target-attainment contrasts remain zero. These local immediate-gain contrasts cannot be converted into full-session target-attainment effects.'
    ],figures=['mab-content-probes','tbs-content-probes'],notes=['Future probe schedules should cover remaining-choice counts two and three under the same delivery opportunities across content variants. That is a new experiment, not a modification to these completed results.'])
    section('progress','Effects as tasks advance',[
        'These curves show accumulated differences from the matched A trajectory, averaged across all 60 actors and six repetitions. MAB uses cumulative reward points. TBS uses cumulative targets attained divided by the fixed total of 24 blocks, so the final difference equals the reported attainment effect.',
        'The curves describe when gains or losses accumulated under each policy. They do not isolate a causal effect of online adaptation: earlier interventions alter later choices and histories. Likewise, the current experiment compares fixed direct and Socratic style assignments; it does not establish when an assistant should switch styles.'
    ],figures=['mab-progress','tbs-progress'])
    section('movement','Movement from the unassisted baseline',[
        'Each profile segment connects its mean A outcome to its mean assisted outcome in the MAB/TBS plane. Axes retain their native units. The interactive individual view provides all 60 actors and all eight assisted conditions; hover to identify A and assisted endpoints. Mean movements can conceal people who deteriorate, so the individual heatmaps and harm counts remain essential.'
    ],figures=['movement-C','movement-D','movement-E_needs','movement-F_needs'])
    section('ranks','Rankings are descriptive and account for ties',[
        'Rankings use each actor’s mean primary outcome across its six repetitions. Rank 1 is best among all nine conditions, including A. Exact integer totals define ties. A tie spanning several positions contributes equal fractions to each occupied rank; every condition and every rank therefore sums to 60 actor equivalents. Tied-best counts can exceed 60 when summed across conditions.',
        'C is jointly best for 28 MAB actors (14 solely best) and 48 TBS actors (42 solely best). E_needs is jointly best for 22 MAB actors (eight solely best). A is solely best for two TBS actors and none in MAB. Selecting a best condition after observing outcomes is optimistic; these rankings are not a validated personalized allocation rule.'
    ],figures=['mab-rank-occupancy','tbs-rank-occupancy'])
    section('next','Implications for the next experiments',[
        'Preserve the distinction between reconstruction and assistance. The MAB ordering issue is partly explained by fresh-run variability, but empirical group separation is strongly attenuated. Validate richer unassisted models and fitted-parameter uncertainty without forcing a desired profile ranking. The latent TBS candidate needs stronger evaluation before replacing the original assistance actors.',
        'Repair the TBS content-test coverage in a new frozen run. Use common opportunities that include states with two and three choices remaining, and verify before launch that both expected-gain and target-gap focuses are selected. Retain task-aware and untargeted content controls, the focus-ignored negative control, and separate immediate from final/task-level outcomes.',
        'Separate content from delivery in the next full-session design. Compare generic and individually targeted focus under common delivery rules, then add online delivery as a distinct factor. Keep direct and Socratic styles as another factor, with A as baseline. Specify the actor’s response to content in advance; changing direct wording alone still cannot test its value in the current model.',
        'Use these findings to motivate a human experiment rather than assume transfer. Measure task performance and interference separately, along with understanding, perceived usefulness, interruption burden, decision time and agency. A human content comparison can test whether an individual explanation matters even when the recommended option and delivery are held constant. Actual wording and optional wording adaptation need their own controlled treatment.',
        'Move progressively to richer decision environments after the basic mechanisms are evaluated. These tasks cover noisy rewards, changing contingencies, uncertain estimates and goal/horizon trade-offs. Missing or conflicting evidence, revisable assumptions, and contextual or interpretive uncertainty require additional tasks and validation.'
    ])
    section('integrity','Verification scope and reproducibility',[
        'The received source files and results were treated as read-only. The local audit verified every inner export checksum, checkpoint seals, source bindings and calibration links. It replayed numerical actor choices, response distributions, outcomes and task metrics for all calibration and comparison sessions using the archived runtime. All choices and outcomes matched. Floating comparisons permit absolute tolerance 1e−9 and relative tolerance 1e−10; the largest replay difference was 2.84e−14.',
        'All assistance aggregate contrasts, profile groups, preservation counts and matched-probe summaries were recomputed. MAB diagnostic NPZ summaries, empirical score sums, supplied full-fit likelihoods and chronological predictions were recomputed. TBS chronological choice predictions and stored joint-fit objectives were recomputed without refitting.',
        'Recorded native validation results and selected proof links were checked. Full comparison argument graphs were transient, so full graph reasoning and full SHACL validation were not rerun locally. Numerical replay validates software consistency under the recorded models; it does not validate the models as accounts of human cognition. No new human data or population-level inference is implied.',
        'The data directory includes actor-level condition means and effects, all profile/split summaries, exact rank occupancy, preservation classifications, reconstruction diagnostics and content-probe tables. The audit directory includes replay details, session summaries and accumulated trajectories. Generator scripts and source hashes support reproduction; the original received archive remains unchanged.'
    ],tab=(['Check','Result'],checks),notes=['Frozen assistance manifest SHA-256: '+audit['frozen_manifest_sha256']])
    if follow:sections=coverage_report.revise(sections,follow)
    # HTML report.
    style='''body{font:16px/1.55 system-ui,sans-serif;color:#223348;margin:36px auto;max-width:1280px;padding:0 26px}h1{font-size:34px;line-height:1.2;color:#17324d}h2{font-size:25px;margin:44px 0 15px;color:#17324d}p{max-width:1120px}nav{padding:16px 0}nav a{display:inline-block;margin:3px 16px 3px 0;color:#007780}a{color:#006d91}.meta,.note{color:#526573;font-size:14px}.chart{margin:26px 0 40px;break-inside:avoid}.table-wrap{overflow-x:auto}table{border-collapse:collapse;font-size:14px;margin:20px 0;width:100%}td,th{padding:10px 12px;border-bottom:1px solid #d6dfe6;text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}th{background:#f3f6f8}details{margin:24px 0}summary{font-weight:650;cursor:pointer}.chart-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,550px),1fr));gap:22px}.footer{margin-top:45px;font-size:14px;color:#526573}@media print{nav{display:none}section{break-before:page}body{max-width:none;margin:0}.plotly-graph-div{max-width:100%}}'''
    parts=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Common 60 MAB and TBS pilot analysis</title><style>'+style+'</style></head><body>',
           '<h1>Common 60 MAB and TBS pilot analysis</h1><p class="meta">Completed 26 November 2026 · Fixed receptiveness 0.6 · Empirical reconstruction and conditional assistance simulation</p>',
           '<p><a href="report.pdf">Printable report</a> · <a href="data/analysis.json">Analysis data</a> · <a href="audit/audit.json">Replay audit</a></p>',
           '<nav>'+''.join('<a href="#'+s['id']+'">'+html.escape(s['title'])+'</a>' for s in sections)+'</nav>']
    if follow:
        parts=[p.replace('Completed 26 November 2026 ·','Updated 27 November 2026 with the frozen TBS follow-up ·') for p in parts]
        parts.insert(4,'<p><a href="#coverage-design">New: repaired TBS content comparison</a> · <a href="data/tbs_content_coverage.json">Follow-up analysis</a> · <a href="audit/tbs_content_coverage_audit.json">Follow-up replay audit</a></p>')
    for s in sections:
        parts+=['<section id="'+s['id']+'"><h2>'+html.escape(s['title'])+'</h2>']
        parts+=['<p>'+html.escape(p)+'</p>' for p in s['paragraphs']]
        if s['table']:parts.append(table(*s['table']))
        parts+=['<div class="chart">'+f.fragments[i]+'</div>' for i in s['figures']]
        if s['id']=='movement':parts.append('<div class="chart">'+movement_html+'</div>')
        parts+=['<p class="note">'+html.escape(n)+'</p>' for n in s['notes']];parts.append('</section>')
    parts.append('<section id="individuals"><h2>Individual results appendix</h2><p>Actors are ordered by profile and identifier. Hover for exact values; blue indicates improvement and red indicates deterioration. Scales differ between tasks.</p>')
    for task in ('mab','tbs'):parts.append('<div class="chart">'+f.fragments[task+'-individual-effects']+'</div>')
    parts.append('<h2>Downloadable tables</h2><ul>'+''.join('<li><a href="data/'+p.name+'">'+p.stem.replace('_',' ')+'</a></li>' for p in sorted((root/'data').glob('*.csv')))+'</ul></section>')
    parts.append('<p class="footer">Interactive charts work offline. SVG export is available from each chart. Six repetitions and many probe states do not increase the number of empirical participants. This report contains no claims about human assistance effectiveness.</p></body></html>')
    (root/'report.html').write_text('\n'.join(parts))
    (root/'data/report_sections.json').write_text(json.dumps(sections,indent=2))
    # Printable report: explicit page breaks keep each argument and its figure together.
    preamble=r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage[margin=19mm]{geometry}\usepackage{graphicx,booktabs,tabularx,array,xcolor,amsmath}
\usepackage{microtype}\usepackage[hidelinks]{hyperref}\usepackage{enumitem}
\hypersetup{pdftitle={Common 60 MAB and TBS pilot analysis},pdfsubject={Empirical reconstruction and conditional assistance effects with matched content controls}}
\definecolor{Navy}{HTML}{17324D}\definecolor{Teal}{HTML}{007C83}
\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.17}
\newcommand{\heading}[1]{\section*{\color{Navy}#1}}
\newcommand{\chart}[2]{\par\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth,height=0.29\textheight,keepaspectratio]{figures/#1.pdf}\par{\small\textbf{#2}\par}\end{minipage}\par\vspace{3pt}}
\begin{document}
{\LARGE\bfseries Common 60 MAB and TBS pilot analysis\par}
{\small Completed 26 November 2026. Receptiveness 0.6. Conditional simulation.\par}
'''
    if follow:preamble=preamble.replace('Completed 26 November 2026.','Updated 27 November 2026 with the frozen TBS follow-up.')
    pdf=[preamble]
    # First two pages: executive findings and study design.
    def paragraphs(identifier,indices=None):
        ss=next(s for s in sections if s['id']==identifier)
        return '\n\n'.join(tex(p) for i,p in enumerate(ss['paragraphs']) if indices is None or i in indices)+'\n'
    pdf += [r'\heading{Main findings}',paragraphs('summary',[0,1,2,3]),latex_table(['Arm','MAB points','TBS pp','MAB prompts','TBS prompts'],effectrows)]
    pdf += [r'\clearpage\heading{Study design and interpretation}',paragraphs('design',[0,1,2]),latex_table(['Arms','Support','Distinction'],designrows,'l p{45mm} X',r'\footnotesize'),paragraphs('design',[3,4])]
    # Two figures per page; paragraphs are deliberately selected to avoid crowding.
    pdf += [r'\clearpage\heading{Unassisted MAB reconstruction}',paragraphs('fidelity',[0,1]),r'\chart{mab-fidelity-groups}{Empirical and fresh unassisted group means}',r'\chart{mab-fidelity-individual}{Individual reconstruction and line of exact agreement}']
    pdf += [r'\clearpage\heading{MAB reversal and mechanism diagnostics}',paragraphs('reversal',[0,1]),r'\chart{mab-gap-sensitivities}{Diagnostic group gaps; dashed line is the empirical +2,070}',paragraphs('reversal',[2]),latex_table(['Metric','Pearson','Spearman','MAE'],behaviorrows),r'{\small Score error is in reward points; rate errors use a 0 to 1 scale.\par}']
    pdf += [r'\clearpage\heading{TBS latent pair reconstruction}',paragraphs('latent',[0,1,2]),latex_table(['Scope','Actors','Legacy','Candidate','Change','Better'],latentrows),r'\chart{tbs-latent-prediction}{Chronological prediction changes by actor}',paragraphs('latent',[3])]
    pdf += [r'\clearpage\heading{Full session assistance effects}',paragraphs('outcomes',[0,1]),r'\chart{mab-effects}{MAB reward differences from A}',r'\chart{tbs-effects}{TBS target attainment differences from A}']
    pdf += [r'\clearpage\heading{Prompt exposure and task progress}',paragraphs('outcomes',[2]),r'\chart{mab-prompts}{MAB delivered prompts}',r'\chart{tbs-prompts}{TBS delivered prompts}',r'{\small Prompt count is exposure, not measured human burden.\par}']
    pdf += [r'\clearpage\heading{Profile differences}',paragraphs('profiles',[1,2]),r'\chart{mab-profile-effects}{MAB mean effects by profile}',r'\chart{tbs-profile-effects}{TBS mean effects by profile}']
    pdf += [r'\clearpage\heading{Individual benefit and interference}',paragraphs('profiles',[0]),r'\chart{mab-directions}{MAB actor directions of effect}',r'\chart{tbs-directions}{TBS actor directions of effect}']
    pdf += [r'\clearpage\heading{Incremental personalization effects}',paragraphs('increments'),latex_table(['Contrast','MAB','TBS pp','MAB B/S/W','TBS B/S/W'],contrastrows),r'{\small B/S/W counts actors with better, same or worse primary outcomes after six repetitions.\par}']
    pdf += [r'\clearpage\heading{Cross task effects of targeting}',r'\chart{needs-direct-paired}{Needs focused direct versus generic direct}',r'\chart{needs-socratic-paired}{Needs focused Socratic versus generic Socratic}',r'{\small Each point is one actor. Upper right indicates improvement in both tasks; opposite quadrants indicate trade-offs. Units remain separate.\par}']
    pdf += [r'\clearpage\heading{Preservation of the stronger task}',paragraphs('preservation'),latex_table(['Contrast','Preserved weaker gain','Trade-offs','Any harm'],preservationrows)]
    pdf += [r'\clearpage\heading{Matched state content comparisons}',paragraphs('content',[0,1,2]),r'\chart{mab-content-probes}{MAB expected and realized immediate effects}',r'{\small Expected gains use evaluator probabilities only for scoring. They are not hidden inputs to the assistant.\par}']
    pdf += [r'\clearpage\heading{'+('Original TBS content coverage limit' if follow else 'TBS content test coverage limit')+'}',paragraphs('content',[3,4]),r'\chart{tbs-content-probes}{TBS local expected and realized immediate effects}',tex(sections[[s['id'] for s in sections].index('content')]['notes'][0])]
    if follow:pdf+=coverage_report.pdf_pages(follow,paragraphs,latex_table,tex)
    pdf += [r'\clearpage\heading{Effects as the tasks advance}',paragraphs('progress'),r'\chart{mab-progress}{Accumulated MAB reward effect}',r'\chart{tbs-progress}{Accumulated TBS target effect}']
    pdf += [r'\clearpage\heading{Profile movements in both tasks}',paragraphs('movement'),r'\chart{movement-C}{A to generic direct C}',r'\chart{movement-D}{A to generic Socratic D}']
    pdf += [r'\clearpage\heading{Profile movements with needs focused support}',r'\chart{movement-E_needs}{A to needs focused direct support}',r'\chart{movement-F_needs}{A to needs focused Socratic support}',r'{\small Segments begin at A and end at the assisted mean. See the interactive report for all individual movements and all eight assisted settings.\par}']
    pdf += [r'\clearpage\heading{Performance ranks and ties}',paragraphs('ranks'),r'\chart{mab-rank-occupancy}{MAB rank occupancy}',r'\chart{tbs-rank-occupancy}{TBS rank occupancy}']
    pdf += [r'\clearpage\heading{Implications for subsequent experiments}',paragraphs('next')]
    pdf += [r'\clearpage\heading{'+('Original study: verification and reproducibility' if follow else 'Verification and reproducibility')+'}',paragraphs('integrity',[0,1,2]),latex_table(['Check','Result'],checks,'p{78mm} X',r'\footnotesize'),paragraphs('integrity',[3]),r'{\footnotesize Frozen manifest: \texttt{\seqsplit{'+audit['frozen_manifest_sha256']+r'}}\par}']
    for task in ('mab','tbs'):
        pdf += [r'\clearpage\heading{'+task.upper()+r' individual effects appendix}',r'{\small Every actor and assisted condition, relative to A. Color scales are task-specific. Exact values and all paired contrasts are available in the CSV data.\par}',
                r'\begin{center}\includegraphics[width=\linewidth,height=0.86\textheight,keepaspectratio]{figures/'+task+r'-individual-effects.pdf}\end{center}']
    if follow:
        for suffix,title in [('expected','Immediate expected-gain effects'),('block','Block target-attainment effects')]:
            pdf += [r'\clearpage\heading{TBS follow-up: '+title+'}',paragraphs('coverage-individuals'),
                    r'\begin{center}\includegraphics[width=\linewidth,height=0.84\textheight,keepaspectratio]{figures/coverage-individual-'+suffix+r'.pdf}\end{center}']
    pdf.append(r'\end{document}')
    source='\n'.join(pdf).replace(r'\usepackage{microtype}',r'\usepackage{microtype,seqsplit}')
    (root/'report.tex').write_text(source)
    metadata={'title':'Common 60 MAB and TBS pilot analysis','created_at_utc':datetime.now(timezone.utc).isoformat(),'source_manifest_sha256':audit['frozen_manifest_sha256'],
              'figures':len(f.specs),'actors':60,'comparison_sessions':6480,'calibrations':720,'repetitions':6,
              'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'analysis_generator_sha256':hashlib.sha256(Path(__file__).with_name('analyze_needs_60_report.py').read_bytes()).hexdigest(),
              'audit_generator_sha256':hashlib.sha256(Path(__file__).with_name('audit_needs_60_report.py').read_bytes()).hexdigest()}
    if follow:
        metadata.update(followup_manifest_sha256=follow['manifest_sha256'],followup_scientific_packages=360,
                        followup_probe_opportunities=69120,followup_outcome_scope='Independent single-prompt blocks on reused A histories; no new assisted full-task scores',
                        followup_analysis_generator_sha256=hashlib.sha256(Path(__file__).with_name('analyze_tbs_content_coverage_report.py').read_bytes()).hexdigest(),
                        followup_report_generator_sha256=hashlib.sha256(Path(__file__).with_name('tbs_content_coverage_report.py').read_bytes()).hexdigest())
    (root/'report_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Created HTML, editable PDF source and',len(f.specs),'figure sources.',flush=True)


def compile_report(root):
    folder=root/'figures'
    def render(path):
        log=path.with_suffix('.build.log')
        with log.open('w') as f:
            result=subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',path.name],cwd=folder,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Figure failed: '+str(path)+'; '+str(log))
        return path.stem
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(render,sorted(folder.glob('*.tex'))):print('Rendered',name,flush=True)
    with (root/'report.build.log').open('w') as f:
        result=subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','report.tex'],cwd=root,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('PDF compilation failed; see '+str(root/'report.build.log'))
    print('Compiled',root/'report.pdf',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--compile',action='store_true')
    args=p.parse_args();build(args.output.resolve())
    if args.compile:compile_report(args.output.resolve())
