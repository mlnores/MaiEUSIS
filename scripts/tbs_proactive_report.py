#!/usr/bin/env python3
"""Offline visual report for the audited bounded proactive TBS pilot."""
import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo
from audit_tbs_proactive_report import ARMS,LEVELS,CONDITIONS,PROFILES
from audit_tbs_vm_report import read,sha,check,write,numeric_match

NAMES={'E':'Personalised direct','F':'Personalised Socratic','C':'Generic direct','D':'Generic Socratic'}
ARM_NAMES={'reference':'Reference','bounded':'Bounded proactive','dose_matched':'Count-matched control'}
CONTRASTS=(('increase_E','Direct: bounded − reference',('bounded','E'),('reference','E')),
           ('increase_F','Socratic: bounded − reference',('bounded','F'),('reference','F')),
           ('dose_E','Direct: personalised − count-matched generic',('bounded','E'),('dose_matched','C')),
           ('dose_F','Socratic: personalised − count-matched generic',('bounded','F'),('dose_matched','D')))
COLORS={'E':'#0072B2','F':'#A34892','C':'#009E73','D':'#D55E00'}


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def signs(values):return {'better':sum(v>0 for v in values),'same':sum(v==0 for v in values),'worse':sum(v<0 for v in values)}


def derive(data):
    index={(r['participant'],r['repeat'],r['receptiveness'],r['arm'],r['condition']):r for r in data['sessions']}
    people={g:[a['id'] for a in data['actors'] if a['original_profile']==g] for g in PROFILES};people['all']=[a['id'] for a in data['actors']]
    membership={a['id']:a['original_profile'] for a in data['actors']}
    individual=[]
    for p in people['all']:
        for rho in LEVELS:
            for key,label,left,right in CONTRASTS:
                x=[index[p,r,rho,*left] for r in range(3)];y=[index[p,r,rho,*right] for r in range(3)]
                differences=[a['targets_attained']-b['targets_attained'] for a,b in zip(x,y)];net=sum(differences)
                individual.append({'participant':p,'profile':membership[p],'receptiveness':rho,'contrast':key,'label':label,
                    'net_targets':net,'mean_delta_pp':100*net/72,'mean_score_delta':mean(a['score']-b['score'] for a,b in zip(x,y)),
                    'mean_prompt_delta':mean(a['interventions']-b['interventions'] for a,b in zip(x,y)),
                    'mean_left_prompts':mean(a['interventions'] for a in x),'mean_right_prompts':mean(a['interventions'] for a in y),
                    'mean_actual_overrides':mean(a['extra_deliveries'] for a in x),'repetition_target_differences':differences})
    groups=[];outcomes=[];gates=[]
    for g in (*PROFILES,'all'):
        for rho in LEVELS:
            for key,label,left,right in CONTRASTS:
                selected=[r for r in individual if r['participant'] in people[g] and r['receptiveness']==rho and r['contrast']==key]
                net=sum(r['net_targets'] for r in selected)
                row={'profile':g,'receptiveness':rho,'contrast':key,'label':label,'participants':len(selected),'net_targets':net,
                     'mean_delta_pp':100*net/(72*len(selected)),**signs([r['net_targets'] for r in selected])}
                for field in ('mean_score_delta','mean_prompt_delta','mean_left_prompts','mean_right_prompts','mean_actual_overrides'):row[field]=mean(r[field] for r in selected)
                groups.append(row)
            for arm in ARMS:
                for c in CONDITIONS[1:]:
                    chosen=[index[p,r,rho,arm,c] for p in people[g] for r in range(3)];base=[index[p,r,rho,arm,'A'] for p in people[g] for r in range(3)]
                    net=sum(x['targets_attained']-y['targets_attained'] for x,y in zip(chosen,base))
                    outcomes.append({'profile':g,'receptiveness':rho,'arm':arm,'condition':c,'participants':len(people[g]),'net_targets':net,
                        'mean_delta_pp':100*net/(24*len(chosen)),'mean_target_rate':sum(x['targets_attained'] for x in chosen)/(24*len(chosen)),
                        'baseline':sum(x['targets_attained'] for x in base)/(24*len(base)),
                        'mean_interventions':mean(x['interventions'] for x in chosen),
                        'mean_extra_deliveries':mean(x['extra_deliveries'] for x in chosen),
                        'mean_score_delta':mean(x['score']-y['score'] for x,y in zip(chosen,base))})
    for rho in LEVELS:
        for c in ('E','F'):
            selected=[r for r in data['sessions'] if r['arm']=='bounded' and r['condition']==c and r['receptiveness']==rho]
            totals=sum((Counter(r['gates']) for r in selected),Counter())
            gates.append({'receptiveness':rho,'condition':c,'trials':totals['all_trials'],'enough_exposures':totals['enough_style_evidence'],
                'supported_uptake':totals['supported_uptake'],'qualified_trials':totals['qualified_recorded_opportunity'],
                'available_trials':sum(r['available_trials'] for r in selected),'bonused_deliveries':sum(r['bonused_deliveries'] for r in selected),
                'extra_deliveries':sum(r['extra_deliveries'] for r in selected),'sessions_with_overrides':sum(r['extra_deliveries']>0 for r in selected),
                'net_prompt_change':sum(index[r['participant'],r['repeat'],rho,'bounded',c]['interventions']-index[r['participant'],r['repeat'],rho,'reference',c]['interventions'] for r in selected)})
    source=data['source_analysis']
    mapping={'increase_E':'bounded_vs_reference_E','increase_F':'bounded_vs_reference_F','dose_E':'personalised_vs_dose_matched_direct','dose_F':'personalised_vs_dose_matched_socratic'}
    for row in groups:
        saved=next(x for x in source['contrasts'] if (x['profile'],x['receptiveness'],x['contrast'])==(row['profile'],row['receptiveness'],mapping[row['contrast']]))
        for k in ('mean_delta_pp','mean_score_delta','better','same','worse','participants'):numeric_match(row[k],saved[k],'Independent group contrast')
    return {'individual_contrasts':individual,'group_contrasts':groups,'condition_groups':outcomes,'activation':gates,'people':people}


def build(root):
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    from plotly.subplots import make_subplots
    root=Path(root).resolve();data=read(root/'report_data.json');audit=read(root/'report_audit.json')
    check(audit['verified'] and data['complete'] and sha(root/'report_data.json')==audit['report_data_sha256'],'Audited data required')
    derived=derive(data);write(root/'report_derived.json',derived)
    group={(r['profile'],r['receptiveness'],r['contrast']):r for r in derived['group_contrasts']}
    outcomes={(r['profile'],r['receptiveness'],r['arm'],r['condition']):r for r in derived['condition_groups']}
    people=derived['people'];ordered=[p for g in PROFILES for p in people[g]]
    personal={(r['participant'],r['receptiveness'],r['contrast']):r for r in derived['individual_contrasts']}
    figures=[];specs={};first=True
    def chart(fig,identifier,kind,**meta):
        nonlocal first
        fig.update_layout(template='plotly_white',font=dict(family='Arial',size=12),paper_bgcolor='white',plot_bgcolor='white')
        figures.append({'id':identifier,'kind':kind,**meta});specs[identifier]=json.loads(fig.to_json())
        html=fig.to_html(full_html=False,include_plotlyjs=first,div_id=identifier,
            config={'responsive':True,'displaylogo':False,'toImageButtonOptions':{'format':'svg','filename':identifier}})
        first=False;return '<div class="chart">'+html+'</div>'
    def bound(values,step=1):return max(step,math.ceil(max((abs(x) for x in values),default=0)/step)*step)
    inc_bound=bound([r['mean_delta_pp'] for r in derived['group_contrasts'] if r['contrast'].startswith('increase')])
    dose_bound=bound([r['mean_delta_pp'] for r in derived['group_contrasts'] if r['contrast'].startswith('dose')])
    individual_bound=bound([r['mean_delta_pp'] for r in derived['individual_contrasts']])
    baseline_bound=bound([r['mean_delta_pp'] for r in derived['condition_groups']],2.5)
    score_bound=bound([r['mean_score_delta'] for r in derived['group_contrasts']],500)
    def ink(value,limit):
        rgb=sample_colorscale('RdBu',[(value+limit)/(2*limit)])[0];channels=[float(v)/255 for v in rgb[rgb.index('(')+1:rgb.index(')')].split(',')]
        luminance=sum((c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4)*w for c,w in zip(channels,(.2126,.7152,.0722)))
        return '#ffffff' if 1.05/(luminance+.05)>=(luminance+.05)/.05 else '#111111'
    def heat(values,columns,labels,details,title,limit,unit='Target change (pp)',height=430):
        fig=go.Figure(go.Heatmap(z=values,x=columns,y=labels,zmin=-limit,zmax=limit,zmid=0,colorscale='RdBu',
            customdata=details,colorbar=dict(title=unit),hovertemplate='%{y}<br>%{x}<br>%{customdata}<extra></extra>'))
        for row,y in zip(values,labels):
            for value,x in zip(row,columns):fig.add_annotation(x=x,y=y,text=f'{value:+.2f}',showarrow=False,font=dict(color=ink(value,limit),size=12))
        fig.update_layout(title=title,height=height,margin=dict(l=170,r=105,t=80,b=100),yaxis=dict(autorange='reversed'),xaxis=dict(tickangle=0))
        return fig
    def contrast_heat(prefix,profiles,identifier,title,limit,metric='mean_delta_pp',actor=False):
        cols=[f'{NAMES[c]}<br>ρ={rho:g}' for c in ('E','F') for rho in LEVELS]
        lookup=personal if actor else group;values=[];details=[]
        for p in profiles:
            chosen=[lookup[p,rho,prefix+'_'+c] for c in ('E','F') for rho in LEVELS]
            values.append([r[metric] for r in chosen]);details.append([
                f"Δ targets: {r['mean_delta_pp']:+.3f} pp; net {r['net_targets']:+d} / {72 if actor else 72*r['participants']} blocks"
                f"<br>Δ score: {r['mean_score_delta']:+.2f} points<br>Δ prompts/run: {r['mean_prompt_delta']:+.3f}"+
                (f"<br>Paired repeat target differences: {r['repetition_target_differences']}" if actor else f"<br>Actors better / same / worse: {r['better']} / {r['same']} / {r['worse']}") for r in chosen])
        labels=[p.rsplit('_',1)[-1]+' · '+next(a['original_profile'] for a in data['actors'] if a['id']==p) for p in profiles] if actor else [p+' (n=4)' for p in profiles]
        return chart(heat(values,cols,labels,details,title,limit,'Multiplied score points' if metric=='mean_score_delta' else 'Target change (pp)',height=790 if actor else 430),
                     identifier,'contrast-heat',prefix=prefix,profiles=profiles,metric=metric,actor=actor)
    # Overall incremental and count-matched effects, on the same axis.
    overall=go.Figure()
    for key,label,_,_ in CONTRASTS:
        selected=[group['all',rho,key] for rho in LEVELS];c=key[-1]
        overall.add_trace(go.Scatter(x=list(LEVELS),y=[r['mean_delta_pp'] for r in selected],name=label,mode='lines+markers',
            line=dict(color=COLORS[c],dash='solid' if key.startswith('increase') else 'dash',width=3),marker=dict(size=10),
            customdata=[[r['net_targets'],r['better'],r['same'],r['worse'],r['mean_prompt_delta']] for r in selected],
            hovertemplate='%{fullData.name}<br>ρ=%{x}<br>Δ target rate %{y:+.3f} pp<br>Net targets / 1,152 blocks: %{customdata[0]}'
            '<br>Actors better / same / worse: %{customdata[1]} / %{customdata[2]} / %{customdata[3]}<br>Δ prompts/run: %{customdata[4]:+.3f}<extra></extra>'))
    overall_bound=bound([group['all',rho,key]['mean_delta_pp'] for rho in LEVELS for key,_,_,_ in CONTRASTS],.25)
    overall.update_layout(title='All 16 actors · paired target-attainment effects',height=490,margin=dict(l=85,r=30,t=70,b=155),
        xaxis=dict(title='Configured receptiveness ρ',tickvals=list(LEVELS)),yaxis=dict(title='Target-attainment change (percentage points)',zeroline=True,zerolinecolor='#334155',range=[-overall_bound*1.1,overall_bound*1.1]),
        legend=dict(orientation='h',y=-.25,x=0))
    hero=chart(overall,'overall-effects','overall')
    inc_heat=contrast_heat('increase',list(PROFILES),'profile-increases','Bounded minus reference · profile means',inc_bound)
    dose_heat=contrast_heat('dose',list(PROFILES),'profile-dose','Personalised minus count-matched generic · profile means',dose_bound)
    individual_inc=contrast_heat('increase',ordered,'individual-increases','Each actor · bounded minus reference',individual_bound,actor=True)
    individual_dose=contrast_heat('dose',ordered,'individual-dose','Each actor · personalised minus count-matched generic',individual_bound,actor=True)
    # Condition-vs-A context: all nine panels share one scale.
    context=[]
    for arm in ARMS:
        for rho in LEVELS:
            selected=[[outcomes[g,rho,arm,c] for c in ('C','E','D','F')] for g in PROFILES]
            details=[[f"Target attainment {100*r['mean_target_rate']:.2f}%; matched A {100*r['baseline']:.2f}%"
                      f"<br>Prompts/run {r['mean_interventions']:.3f}<br>Net target difference {r['net_targets']:+d} / 288 blocks" for r in row] for row in selected]
            context.append(chart(heat([[r['mean_delta_pp'] for r in row] for row in selected],
                [f'{c} · {NAMES[c]}' for c in ('C','E','D','F')],[g+' (n=4)' for g in PROFILES],details,
                f'{ARM_NAMES[arm]} · ρ={rho:g} · change from matched A',baseline_bound),f'context-{arm}-{str(rho).replace(".","")}',
                'context-heat',arm=arm,rho=rho))
    prompt_charts=[];funnel_charts=[]
    for c,generic in (('E','C'),('F','D')):
        fig=go.Figure()
        for arm,condition,label,dash in [('reference',generic,'Original generic','dot'),('reference',c,'Reference personalised','dash'),
                                        ('bounded',c,'Bounded personalised','solid'),('dose_matched',generic,'Count-matched generic','dashdot')]:
            selected=[outcomes['all',rho,arm,condition] for rho in LEVELS]
            fig.add_trace(go.Scatter(x=list(LEVELS),y=[r['mean_interventions'] for r in selected],name=label,mode='lines+markers',
                line=dict(dash=dash,width=2.5),marker=dict(size=9),hovertemplate='%{fullData.name}<br>ρ=%{x}<br>Prompts/run %{y:.3f}<extra></extra>'))
        fig.update_layout(title=NAMES[c]+' · delivered prompt counts',height=450,margin=dict(l=80,r=30,t=70,b=120),xaxis=dict(title='Configured ρ',tickvals=list(LEVELS)),
            yaxis=dict(title='Mean prompts per 192-trial run',range=[0,52]),legend=dict(orientation='h',y=-.22))
        prompt_charts.append(chart(fig,'prompts-'+c,'prompts',condition=c))
        fig=go.Figure()
        stages=[('trials','All trials'),('enough_exposures','≥6 informative exposures'),('supported_uptake','Uptake lower bound ≥.25'),
                ('qualified_trials','Qualified recorded opportunity'),('available_trials','Within extra cap'),('bonused_deliveries','Delivered with bonus'),('extra_deliveries','Delivered override')]
        for rho,color in zip(LEVELS,('#56B4E9','#0072B2','#172C51')):
            r=next(x for x in derived['activation'] if x['condition']==c and x['receptiveness']==rho)
            fig.add_trace(go.Bar(y=[label for _,label in stages],x=[r[k] for k,_ in stages],name=f'ρ={rho:g}',orientation='h',marker_color=color,
                text=[str(r[k]) for k,_ in stages],textposition='auto',hovertemplate='%{y}<br>Count %{x}<extra>%{fullData.name}</extra>'))
        fig.update_layout(title=NAMES[c]+' · activation screening',height=510,barmode='group',margin=dict(l=215,r=30,t=75,b=65),
            xaxis=dict(title='Trials or delivered prompts · 48 sessions per scenario'),yaxis=dict(autorange='reversed'),legend=dict(orientation='h',y=-.18))
        funnel_charts.append(chart(fig,'activation-'+c,'activation',condition=c))
    # Actual overrides and net frequency differences are different quantities.
    cadence=go.Figure()
    for c in ('E','F'):
        activation=[next(r for r in derived['activation'] if r['condition']==c and r['receptiveness']==rho) for rho in LEVELS]
        for metric,label,pattern in [('extra_deliveries','Delivered overrides',''),('net_prompt_change','Net additional prompts vs reference','/')]:
            cadence.add_trace(go.Bar(x=[f'ρ={rho:g}' for rho in LEVELS],y=[r[metric]/48 for r in activation],name=NAMES[c]+' · '+label,
                marker=dict(color=COLORS[c],pattern_shape=pattern),hovertemplate='%{fullData.name}<br>%{x}<br>Mean/run %{y:.3f}<extra></extra>'))
    cadence.update_layout(title='Delivery overrides versus net additional prompts',height=460,barmode='group',margin=dict(l=75,r=25,t=75,b=140),
        yaxis=dict(title='Mean per 192-trial run'),legend=dict(orientation='h',y=-.25))
    cadence_html=chart(cadence,'override-vs-net','cadence')
    timing=go.Figure()
    for c in ('E','F'):
        for rho,dash in zip(LEVELS,('dot','dash','solid')):
            events=[e['index'] for e in data['extra_events'] if e['arm']=='bounded' and e['condition']==c and e['receptiveness']==rho]
            counts=Counter(events);acc=0;ys=[]
            for i in range(1,193):acc+=counts[i];ys.append(acc/48)
            timing.add_trace(go.Scatter(x=list(range(1,193)),y=ys,mode='lines',name=NAMES[c]+f' · ρ={rho:g}',
                line=dict(color=COLORS[c],dash=dash,width=2.5),hovertemplate='%{fullData.name}<br>Trial %{x}<br>Cumulative overrides/run %{y:.3f}<extra></extra>'))
    timing.update_layout(title='When delivery overrides accumulated',height=430,margin=dict(l=85,r=25,t=70,b=120),
        xaxis=dict(title='Trial position in the 192-trial session',range=[1,192]),yaxis=dict(title='Mean cumulative overrides per run'),legend=dict(orientation='h',y=-.22))
    timing_html=chart(timing,'override-timing','override-timing')
    # Descriptive burden/outcome association; each marker is one actor/scenario.
    scatter=make_subplots(rows=1,cols=3,subplot_titles=[f'ρ={rho:g}' for rho in LEVELS])
    for col,rho in enumerate(LEVELS,1):
        for c in ('E','F'):
            selected=[r for r in derived['individual_contrasts'] if r['contrast']=='increase_'+c and r['receptiveness']==rho]
            scatter.add_trace(go.Scatter(x=[r['mean_prompt_delta'] for r in selected],y=[r['mean_delta_pp'] for r in selected],mode='markers',
                name=NAMES[c],legendgroup=c,showlegend=col==1,marker=dict(color=COLORS[c],size=10,symbol='circle' if c=='E' else 'diamond',opacity=.7),
                customdata=[[r['participant'],r['profile'],r['net_targets'],r['mean_actual_overrides']] for r in selected],
                hovertemplate='%{customdata[0]} · %{customdata[1]}<br>Δ prompts/run %{x:+.3f}<br>Δ targets %{y:+.3f} pp'
                    '<br>Net targets/72 %{customdata[2]}<br>Overrides/run %{customdata[3]:.3f}<extra>%{fullData.name}</extra>'),row=1,col=col)
        scatter.update_xaxes(title_text='Δ prompts/run',zeroline=True,zerolinecolor='#8996a5',row=1,col=col)
        scatter.update_yaxes(title_text='Δ target rate (pp)' if col==1 else None,range=[-individual_bound*1.1,individual_bound*1.1],zeroline=True,zerolinecolor='#8996a5',row=1,col=col)
    scatter.update_layout(title='Extra frequency and target attainment · actor means over three repetitions',height=450,margin=dict(l=80,r=25,t=80,b=80),legend=dict(orientation='h',y=-.22))
    burden_html=chart(scatter,'burden-outcome','burden-outcome')
    score_heats=[contrast_heat('increase',list(PROFILES),'score-increase','Secondary outcome · bounded minus reference',score_bound,metric='mean_score_delta'),
                 contrast_heat('dose',list(PROFILES),'score-dose','Secondary outcome · personalised minus count-matched generic',score_bound,metric='mean_score_delta')]
    actor_cards=[]
    for g in PROFILES:
        cards=[]
        for p in people[g]:
            fig=go.Figure()
            for key,label,_,_ in CONTRASTS:
                selected=[personal[p,rho,key] for rho in LEVELS]
                fig.add_trace(go.Scatter(x=list(LEVELS),y=[r['mean_delta_pp'] for r in selected],name=label,mode='lines+markers',
                    line=dict(color=COLORS[key[-1]],dash='solid' if key.startswith('increase') else 'dash',width=2.5),marker=dict(size=8),
                    customdata=[[r['net_targets'],str(r['repetition_target_differences']),r['mean_prompt_delta']] for r in selected],
                    hovertemplate='%{fullData.name}<br>ρ=%{x}<br>Δ target rate %{y:+.3f} pp<br>Net targets/72 %{customdata[0]}'
                        '<br>Three repeat differences %{customdata[1]}<br>Δ prompts/run %{customdata[2]:+.3f}<extra></extra>'))
            fig.update_layout(title=p+' · '+g,height=470,margin=dict(l=75,r=25,t=80,b=150),xaxis=dict(title='Configured ρ',tickvals=list(LEVELS)),
                yaxis=dict(title='Paired target-attainment change (pp)',range=[-individual_bound*1.1,individual_bound*1.1],zeroline=True,zerolinecolor='#334155'),legend=dict(orientation='h',y=-.25,font=dict(size=10)))
            cards.append('<article class="actor-card" id="card-'+p+'"><h3>'+escape(p)+'</h3>'+chart(fig,'actor-'+p,'individual-trend',participant=p,profile=g)+'</article>')
        actor_cards.append('<details><summary>'+escape(g)+' · four actors</summary><div class="trends">'+''.join(cards)+'</div></details>')
    # Runtime histogram is descriptive, not evidence of a CPU or I/O bottleneck.
    runtime=go.Figure(go.Histogram(x=[r['elapsed_seconds']/3600 for r in data['jobs']],nbinsx=16,marker_color='#0072B2',hovertemplate='Worker wall time %{x:.2f} h<br>Jobs %{y}<extra></extra>'))
    runtime.update_layout(title='Job wall times · each job runs three arms',height=370,margin=dict(l=70,r=25,t=70,b=70),xaxis=dict(title='Hours per job under the 64-worker run'),yaxis=dict(title='Jobs'))
    runtime_html=chart(runtime,'runtime','runtime')
    # Human-readable tables, stored independently from charts.
    def table(rows,fields,caption,identifier):
        head=''.join('<th>'+escape(label)+'</th>' for _,label in fields)
        body=''
        for row in rows:
            body+='<tr>'+''.join('<td>'+escape(f'{row[k]:+.3f}' if isinstance(row[k],(int,float)) and k.startswith('mean_') else str(row[k]))+'</td>' for k,_ in fields)+'</tr>'
        return '<div class="tables"><table id="'+identifier+'"><caption>'+escape(caption)+'</caption><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    overall_rows=[r for r in derived['group_contrasts'] if r['profile']=='all']
    overall_table=table(overall_rows,[('receptiveness','ρ'),('label','Paired contrast'),('net_targets','Net targets / 1,152'),('mean_delta_pp','Target change (pp)'),
        ('better','Better'),('same','Same'),('worse','Worse'),('mean_prompt_delta','Δ prompts/run')],'Overall paired results · 16 actors, three repetitions','overall-table')
    activation_table=table(derived['activation'],[('receptiveness','ρ'),('condition','Style'),('qualified_trials','Qualified trials'),('bonused_deliveries','Bonused deliveries'),
        ('extra_deliveries','Delivered overrides'),('net_prompt_change','Net additional prompts'),('sessions_with_overrides','Sessions with overrides /48')],'Activation counts · bounded arm only','activation-table')
    finished=datetime.fromisoformat(data['status']['updated_at_utc']).astimezone(ZoneInfo('Europe/Madrid')).strftime('%d %B %Y, %H:%M %Z')
    elapsed=data['status']['elapsed_seconds'];duration=f'{int(elapsed//3600)} h {int(elapsed%3600//60):02d} min'
    highE=group['all',.75,'increase_E'];highF=group['all',.75,'increase_F'];doseE=group['all',.75,'dose_E'];doseF=group['all',.75,'dose_F']
    activation_lookup={(r['receptiveness'],r['condition']):r for r in derived['activation']}
    high_act_E=activation_lookup[.75,'E'];high_act_F=activation_lookup[.75,'F']
    findings=[f"At ρ=.75, bounded direct support changes target attainment by {highE['mean_delta_pp']:+.3f} pp ({highE['net_targets']:+d} targets / 1,152 blocks); bounded Socratic support changes it by {highF['mean_delta_pp']:+.3f} pp ({highF['net_targets']:+d} targets).",
        f"The increase is active but modest in net dose: at ρ=.75 direct prompts rise by {highE['mean_prompt_delta']:.3f}/run and Socratic prompts by {highF['mean_prompt_delta']:.3f}/run. There are {high_act_E['extra_deliveries']} direct and {high_act_F['extra_deliveries']} Socratic delivered overrides across 48 sessions each.",
        f"At matched prompt counts, personalised direct support has {doseE['mean_delta_pp']:+.3f} pp relative to regularly paced generic support at ρ=.75; the Socratic contrast is exactly {doseF['mean_delta_pp']:.3f} pp. Actor gains and losses coexist.",
        f"At ρ=.75, the small direct target gain coexists with a mean multiplied-score change of {highE['mean_score_delta']:+.2f} points; the Socratic score change is {highF['mean_score_delta']:+.2f} points.",
        'The new rule does not show a consistent improvement over reference across the three tested scenarios. These are descriptive synthetic results, not measured human effects.']
    css='''body{font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:#233348;background:#fff;max-width:1500px;margin:28px auto;padding:0 24px}h1{font-size:36px;line-height:1.15;letter-spacing:-.03em}h2{margin:38px 0 12px}h3{margin:18px 15px 0}p{max-width:1250px}a{color:#005a93}nav{display:flex;gap:16px;flex-wrap:wrap;margin:22px 0}.note{padding:15px 20px;border-left:4px solid #0072B2;background:#eff5fb;border-radius:5px}.secondary{border-color:#b66b00;background:#fff6e9}.status{border-color:#009E73;background:#edf8f3}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:24px 0}.card{border:1px solid #dce4ed;border-radius:8px;padding:14px}.card strong{display:block;font-size:24px}.small{font-size:13px;color:#52657a}.chart{overflow-x:auto;border:1px solid #dce4ed;border-radius:7px;margin:15px 0}.plotly-graph-div{min-width:700px}.trends{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,620px),1fr));gap:14px}.actor-card{min-width:0;scroll-margin-top:20px}.actor-card .plotly-graph-div{min-width:570px}.tables{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;margin:20px 0}caption{text-align:left;font-weight:650;margin-bottom:10px}td,th{padding:9px 11px;text-align:right;border-bottom:1px solid #dce4ed}td:nth-child(2),th:nth-child(2){text-align:left}thead{background:#eff3f7}summary{cursor:pointer;font-weight:650;padding:16px 0}details{border-top:1px solid #dce4ed}code{font-size:12px;overflow-wrap:anywhere}select{padding:7px}footer{margin-top:32px;font-size:13px;color:#52657a}@media(max-width:700px){body{padding:0 12px}h1{font-size:28px}}'''
    controls='''document.querySelectorAll('details').forEach(function(section){section.addEventListener('toggle',function(){if(section.open){requestAnimationFrame(function(){section.querySelectorAll('.plotly-graph-div').forEach(function(plot){if(plot._fullLayout){Plotly.Plots.resize(plot);}});});}});});
document.getElementById('actor-jump').addEventListener('change',function(){var card=document.getElementById('card-'+this.value);var group=card.closest('details');group.open=true;requestAnimationFrame(function(){card.querySelectorAll('.plotly-graph-div').forEach(function(plot){if(plot._fullLayout){Plotly.Plots.resize(plot);}});card.scrollIntoView({behavior:'smooth',block:'start'});});});'''
    html=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bounded proactive TBS pilot</title><style>'+css+'</style></head><body>',
        '<h1>Bounded proactive TBS pilot</h1><p>Fresh reference, evidence-gated increases and count-matched generic controls. Completed '+finished+'.</p>',
        '<div class="note status"><strong>Audit passed.</strong> 144 jobs · 2,160 comparisons · 432 calibrations · 414,720 comparison trials replayed. All 288 count matches held. All 720 fresh reference sessions exactly reproduce the preceding pilot.</div>',
        '<div class="cards"><div class="card"><strong>16 actors</strong>four development profiles × four actors</div><div class="card"><strong>3 repetitions</strong>averaged within each actor</div><div class="card"><strong>192 trials/run</strong>24 target blocks</div><div class="card"><strong>'+duration+'</strong>64-worker execution</div></div>',
        '<nav><a href="#effects">Paired effects</a><a href="#activation">Activation</a><a href="#context">Full conditions</a><a href="#individuals">Individuals</a><a href="#secondary">Score</a><a href="#methods">Methods and audit</a></nav>',
        '<div class="note"><strong>Main findings</strong><ul>'+''.join('<li>'+escape(t)+'</li>' for t in findings)+'</ul></div>',
        '<section id="effects"><h2>Paired effects on target attainment</h2><p>Solid lines compare the new rule with reference. Dashed lines compare bounded personalisation with a generic control having the same delivered prompt count but regular pacing. Positive values favour bounded personalisation.</p>',hero,overall_table,
        '<p>Better/same/worse counts use each actor’s integer target difference summed over three repetitions. One target across all 16 actors and 72 blocks per actor is 0.0868 percentage points.</p>',inc_heat,dose_heat,
        '<p class="small">Each profile has four actors. The two heatmaps use separate, explicitly labelled symmetric scales; read the numeric labels rather than comparing colour strength between panels.</p></section>',
        '<section id="activation"><h2>How often the increase was used</h2><p>The rule requires observed task evidence, at least six informative exposures of the same style, a conditional uptake lower bound ≥.25, a regret lower bound ≥.10 and a processing-improvement lower bound ≥.025. It can add .08 priority, shorten standard cooldown from four trials to three, and open an otherwise periodic opportunity.</p>',
        '<div class="trends">'+''.join(prompt_charts)+'</div>',
        '<p class="small">Bounded personalised and count-matched generic prompt curves overlap because their delivered counts match exactly. Click a legend label to toggle a trace.</p>',cadence_html,
        '<p><strong>A delivered override is not a net extra prompt versus a separate reference run.</strong> Earlier prompts change later schedules and trajectories. A bonused delivery can also occur at an opportunity that reference would already permit. The one-per-block cap applies to actual delivered overrides on the current trajectory; the total standard-frequency ceiling is three prompts per block.</p>',
        '<div class="trends">'+''.join(funnel_charts)+'</div>',activation_table,timing_html,
        '<p class="small">The first delivered override occurred at trial 31. These curves count overrides on the current trajectory, not net additional prompts versus reference.</p>',burden_html,
        '<p class="small">Funnel counts mix trial opportunities and deliveries, as labelled. Qualification counts require a candidate recorded by the graph-backed scheduler; unrecorded rejected/filtered candidates cannot be audited from the compact export. Scatter markers are actor means, may overlap, and do not establish that extra prompts cause improvement. Full actor values are in the tables/CSVs.</p></section>',
        '<section id="context"><h2>All conditions relative to unassisted A</h2><p>C = generic direct; E = personalised direct; D = generic Socratic; F = personalised Socratic. All nine panels share one colour scale. Reference uses the previous suppression-only delivery policy; bounded enables increases in E/F. In the dose-matched arm, C/D are the controls and E/F repeat bounded personalisation.</p>',
        '<details><summary>Reference · three receptiveness scenarios</summary>'+''.join(context[:3])+'</details>',
        '<details open><summary>Bounded proactive · three receptiveness scenarios</summary>'+''.join(context[3:6])+'</details>',
        '<details><summary>Count-matched arm · three receptiveness scenarios</summary>'+''.join(context[6:])+'</details></section>',
        '<section id="individuals"><h2>Individual actors and profile variation</h2><p>Rows are grouped by original profile. Both individual heatmaps use the same scale. Actor traces show all four paired contrasts; hover to inspect the three repetition differences.</p>',individual_inc,individual_dose,
        '<p><label for="actor-jump">Jump to actor: </label><select id="actor-jump">'+''.join('<option value="'+p+'">'+p+'</option>' for p in ordered)+'</select></p>',''.join(actor_cards),'</section>',
        '<section id="secondary"><h2>Secondary outcome: multiplied score</h2><div class="note secondary">Score points and target-attainment percentage points are different outcomes. A score increase can coexist with fewer attained targets. Both panels below share a separate score scale.</div>',''.join(score_heats),'</section>',
        '<section id="methods"><h2>Design, verification and limits</h2><ul><li>The same 16 development actors, original fitted point estimates, three matched repetitions, and ρ=.25/.50/.75. These repetitions and scenarios are not extra participants.</li>',
        '<li>Configured ρ is a synthetic response-mixture coefficient, identical across styles; it is not observed human receptiveness. Assistant-side uptake is separately estimated from public events.</li>',
        '<li>Primary outcome: targets attained out of 24 blocks. Repetition means are calculated within each actor, then actor means within profiles. Score is secondary. No significance or population-level confidence claim is made from these small, selected groups.</li>',
        '<li>Count controls receive the paired bounded total prompt count. Nominal slots are regular; invalid opportunities are deferred with at least three trials of spacing and no budget overshoot. All 288 session-level matches held, so no matched cases were excluded. This compares scheduling and issue selection together; it does not identify their separate causal effects.</li>',
        '<li>Task-observer and processing assumptions are coarse and can be misspecified. Before the final trial, need uses normalised immediate expected gain, not eventual success probability. On the final trial it uses target-attainment probability. Conditional uptake is not trust, comprehension or proven benefit.</li>',
        '<li>No explicit helpfulness or burden reports, human language comprehension, or extra reactance/distraction costs were simulated. Prompt counts measure delivery frequency, not subjective burden.</li>',
        '<li>Files and frozen source were checked; all 48 independent baselines were reproduced; 432 calibrations and 384 cross-arm/level matches were checked; all actor choices/outcomes and all 380,309 recorded candidate model/timing assessments were reconstructed. Graph inference, full SHACL, and language quality were not rerun because full graph/SQLite traces were intentionally transient.</li>',
        '<li>Linux/macOS numeric replay uses an explicit 1e-12 tolerance. The largest floating difference was '+str(audit['cross_platform_floating_checks']['max_absolute_difference'])+'; all discrete choices, gains and targets match exactly. The original analysis remains unchanged; this report uses exact integer totals for tie labels and displays exact mathematical zero as zero.</li></ul>',runtime_html,
        '<p>Maximum single-worker RSS was '+f"{max(r['max_rss_bytes'] for r in data['jobs'])/2**20:.1f}"+' MiB. This is not total concurrent memory or a measurement of CPU/I/O bottlenecks. The run lasted '+duration+'; the guest’s idle readings after completion do not describe its peak load.</p>',
        '<p><a href="summary.md">Written summary</a> · <a href="group_contrasts.csv">Profile contrasts CSV</a> · <a href="individual_contrasts.csv">Individual contrasts CSV</a> · <a href="session_results.csv">All 2,160 sessions CSV</a> · <a href="activation.csv">Activation CSV</a> · <a href="report_audit.json">Audit record</a></p></section>',
        '<footer>Manifest: <code>'+escape(data['manifest_sha256'])+'</code><br>Historical reference manifest: <code>'+escape(data['historical_manifest_sha256'])+'</code><br>Self-contained Plotly figures; no external scripts or fonts. Download chart images as SVG from each chart toolbar. Raw exports and historical reports are preserved separately.</footer><script>'+controls+'</script></body></html>']
    html_text=''.join(html)
    figures.sort(key=lambda r:html_text.index('id="'+r['id']+'"'))
    (root/'proactive_report.html').write_text(html_text);write(root/'report_charts.json',specs);write(root/'report_figures.json',{'figures':figures})
    for name,rows in [('group_contrasts',derived['group_contrasts']),('individual_contrasts',derived['individual_contrasts']),('condition_groups',derived['condition_groups']),
                      ('activation',derived['activation']),('session_results',data['sessions']),('delivered_overrides',[r for r in data['extra_events'] if r['arm']=='bounded']),('jobs',data['jobs'])]:
        if rows:csv_write(root/(name+'.csv'),rows)
    lines=['# Bounded proactive TBS pilot','',f'Completed {finished}; execution {duration}, 64 workers.','',*findings,'',
        '| ρ | Contrast | Net targets / 1,152 | Target change (pp) | Actors better / same / worse | Δ prompts/run |',
        '| --- | --- | ---: | ---: | --- | ---: |']
    for r in overall_rows:lines.append(f"| {r['receptiveness']} | {r['label']} | {r['net_targets']:+d} | {r['mean_delta_pp']:+.3f} | {r['better']} / {r['same']} / {r['worse']} | {r['mean_prompt_delta']:+.3f} |")
    lines+=['','All 288 count matches held. All 720 fresh reference sessions exactly reproduce the historical pilot. All 414,720 comparison trials and 380,309 recorded candidate model/timing assessments passed reconstruction. The original analysis was preserved.','',
        'The bounded policy produced small, mixed changes: there is no consistent improvement over the reference policy across the tested scenarios. Count-matched direct contrasts are positive at all three configured receptiveness values, but involve actor-level gains and losses and do not demonstrate general human benefit. Socratic contrasts show no consistent advantage.','',
        'Prompt-count overrides, net additional prompts, and delivered priority bonuses are distinct measures. Need uses local immediate EV before the final trial, so it need not improve final target attainment. The observer and synthetic processing models remain provisional; no subjective burden or language-comprehension effects were measured.','',
        'Interactive report: [proactive_report.html](proactive_report.html). All CSVs and audit records are beside it.']
    (root/'summary.md').write_text('\n'.join(lines)+'\n');print(f'Saved {len(figures)} figures: {root / "proactive_report.html"}',flush=True)
    return root/'proactive_report.html'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);build(p.parse_args().directory)
