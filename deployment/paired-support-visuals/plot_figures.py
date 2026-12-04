"""Plotly figures only; all statistics come from fixed-environment artifacts."""
import copy
import math
from plotly import graph_objects as go
from plotly.colors import sample_colorscale

CONDITIONS=('A','C','D','E','F')
COLORS={'A':'#687782','C':'#0072B2','D':'#D55E00','E':'#009E73','F':'#A34892'}
LABELS={'A':'A · Unassisted','C':'C · Generic direct','D':'D · Generic Socratic',
        'E':'E · Personalised direct','F':'F · Personalised Socratic'}
MODES={'baseline':['C-A','D-A','E-A','F-A'],'personal':['E-C','F-D'],'style':['C-D','E-F'],
       'all':['C-A','D-A','E-A','F-A','E-C','F-D','C-D','E-F','E-D','F-C']}
UNITS={'MAB':'Reward points','TBS':'Attainment percentage points','TBS_score':'Raw score points · secondary'}


def base(fig,title,height=440):
    fig.update_layout(template='plotly_white',title=dict(text=title,x=.025,font=dict(size=16)),height=height,
        font=dict(family='Arial, sans-serif',size=12,color='#183047'),margin=dict(l=78,r=38,t=68,b=82),
        paper_bgcolor='white',plot_bgcolor='white',legend=dict(orientation='h',x=0,y=-.22,groupclick='togglegroup'))
    return fig


def spec(fig):return fig.to_plotly_json()


def rgba(color,alpha):return 'rgba('+','.join(str(int(color[i:i+2],16)) for i in (1,3,5))+','+str(alpha)+')'


def ink(value,limit,colorscale='RdBu',symmetric=True):
    where=(value+limit)/(2*limit) if symmetric else value/limit
    color=sample_colorscale(colorscale,[min(1,max(0,where))])[0]
    rgb=[float(x)/255 for x in color[color.index('(')+1:color.index(')')].split(',')]
    linear=[x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in rgb]
    light=sum(x*w for x,w in zip(linear,(.2126,.7152,.0722)))
    return '#ffffff' if 1.05/(light+.05) > (light+.05)/.05 else '#152d3c'


def line_figure(visual,profile,metric,mode,n):
    fig=go.Figure();x=list(range(1,25)) if metric=='TBS' else list(range(201 if metric=='MAB' else 25))
    decimals=3 if metric=='TBS' else 1
    for c in CONDITIONS if mode=='absolute' else CONDITIONS[1:]:
        r=visual['series'][profile][metric][c][mode];color=COLORS[c]
        fig.add_trace(go.Scatter(x=x,y=r['high'],mode='lines',line=dict(width=0),hoverinfo='skip',
                                 showlegend=False,legendgroup=c,name=c+' upper'))
        fig.add_trace(go.Scatter(x=x,y=r['low'],mode='lines',line=dict(width=0),fill='tonexty',
                                 fillcolor=rgba(color,.12),hoverinfo='skip',showlegend=False,legendgroup=c,name=c+' lower'))
        fig.add_trace(go.Scatter(x=x,y=r['mean'],name=LABELS[c],legendgroup=c,
            mode='lines+markers' if metric!='MAB' else 'lines',line=dict(color=color,width=2.6),marker=dict(size=4),
            customdata=list(zip(r['low'],r['high'])),
            hovertemplate=LABELS[c]+'<br>Progress %{x}<br>Mean %{y:.'+str(decimals)+'f}<br>Pointwise 95% [%{customdata[0]:.'+str(decimals)+'f}, %{customdata[1]:.'+str(decimals)+'f}]<extra></extra>'))
    name='All profiles' if profile=='all' else profile
    title=('MAB' if metric=='MAB' else 'TBS')+(' paired gain over A' if mode=='delta' else ' recorded outcome progress')
    base(fig,title+' · '+name+f' (n={n})',470)
    ytitle=('Reward points' if metric=='MAB' else 'Attained targets (%)' if metric=='TBS' else 'Cumulative raw score points · secondary')
    if mode=='delta':ytitle=UNITS[metric]+' above A'
    fig.update_layout(hovermode='x unified',xaxis=dict(title='Trial' if metric=='MAB' else 'Completed block',range=[x[0],x[-1]],nticks=8),
                      yaxis=dict(title=ytitle,zeroline=True,zerolinecolor='#a1adb5'))
    if mode=='delta':fig.add_hline(y=0,line=dict(color='#687782',width=1,dash='dash'))
    return fig


def group_heatmap(report,task,mode,limit):
    groups=list(report['cohort_sizes']);contrasts=MODES[mode];lookup={(r['profile'],r['contrast']):r for r in report['effects'] if r['metric']==task}
    z=[[lookup[g,c]['mean'] for c in contrasts] for g in groups]
    detail=[[f"Mean {lookup[g,c]['mean']:+.3f}<br>95% [{lookup[g,c]['ci95'][0]:+.3f}, {lookup[g,c]['ci95'][1]:+.3f}]<br>Improved / worsened / tied: {lookup[g,c]['improved']} / {lookup[g,c]['worsened']} / {lookup[g,c]['tied']}<br>n={report['cohort_sizes'][g]}" for c in contrasts] for g in groups]
    y=[('All profiles' if g=='all' else g)+f" · n={report['cohort_sizes'][g]}" for g in groups]
    fig=go.Figure(go.Heatmap(z=z,x=contrasts,y=y,zmin=-limit,zmax=limit,zmid=0,colorscale='RdBu',
        colorbar=dict(title=dict(text=UNITS[task],side='right')),customdata=detail,
        hovertemplate='%{y}<br>%{x}<br>%{customdata}<extra></extra>'))
    for i,row in enumerate(z):
        for j,value in enumerate(row):fig.add_annotation(x=contrasts[j],y=y[i],text=f'{value:+.3f}' if task=='TBS' else f'{value:+.1f}',
            showarrow=False,font=dict(size=11,color=ink(value,limit)))
    base(fig,task+' paired effects by profile',470)
    fig.update_layout(margin=dict(l=178,r=85,t=70,b=80),yaxis=dict(autorange='reversed'),xaxis=dict(title='Left condition minus right condition',tickangle=-30 if len(contrasts)>4 else 0))
    return fig


def individual_heatmap(report,profile,task,mode,limit):
    contrasts=MODES[mode]
    people=sorted((p for p in report['participants'] if profile=='all' or p['profile']==profile),
                  key=lambda p:(list(report['cohort_sizes']).index(p['profile']),p['source_id']))
    lookup={(r['participant'],r['contrast']):r for r in report['individual'] if r['metric']==task}
    z=[[lookup[p['id'],c]['effect'] for c in contrasts] for p in people]
    details=[[f"{p['source_id']} · {p['profile']}<br>Six-run mean {lookup[p['id'],c]['effect']:+.3f}<br>Paired endpoint difference; no individual efficacy interval" for c in contrasts] for p in people]
    y=[p['source_id'] for p in people]
    fig=go.Figure(go.Heatmap(z=z,x=contrasts,y=y,zmin=-limit,zmax=limit,zmid=0,colorscale='RdBu',
        customdata=details,colorbar=dict(title=dict(text=UNITS[task],side='right')),
        hovertemplate='%{customdata}<br>%{x}<extra></extra>'))
    base(fig,task+' individual paired effects',max(420,len(people)*15+155))
    fig.update_layout(margin=dict(l=70,r=85,t=68,b=75),yaxis=dict(autorange='reversed',dtick=1,tickfont=dict(size=10)),xaxis=dict(tickangle=-30 if len(contrasts)>4 else 0))
    for i in range(1,len(people)):
        if people[i]['profile']!=people[i-1]['profile']:
            fig.add_shape(type='line',xref='paper',x0=0,x1=1,y0=i-.5,y1=i-.5,line=dict(color='#4f6270',width=1.5))
    return fig


def forest(report,profile,task,mode,limits):
    lookup={r['contrast']:r for r in report['effects'] if r['profile']==profile and r['metric']==task}
    rows=[lookup[c] for c in MODES[mode]]
    fig=go.Figure(go.Scatter(x=[r['mean'] for r in rows],y=[r['contrast'] for r in rows],mode='markers',
        marker=dict(size=10,color=['#176c53' if r['ci95'][0]>0 else '#ae3d35' if r['ci95'][1]<0 else '#617787' for r in rows]),
        error_x=dict(type='data',symmetric=False,array=[r['ci95'][1]-r['mean'] for r in rows],arrayminus=[r['mean']-r['ci95'][0] for r in rows],color='#78909f',thickness=1.6,width=5),
        customdata=[[r['ci95'][0],r['ci95'][1],r['improved'],r['worsened'],r['tied']] for r in rows],
        hovertemplate='%{y}<br>Mean %{x:+.3f}<br>95% [%{customdata[0]:+.3f}, %{customdata[1]:+.3f}]<br>Improved / worsened / tied %{customdata[2]} / %{customdata[3]} / %{customdata[4]}<extra></extra>'))
    base(fig,task+' paired mean and 95% interval',max(355,len(rows)*31+150))
    fig.update_layout(showlegend=False,xaxis=dict(title=UNITS[task],range=limits,zeroline=True,zerolinecolor='#657580'),yaxis=dict(autorange='reversed'))
    return fig


def help_harm(report,profile,task,mode):
    rows=[next(r for r in report['effects'] if r['profile']==profile and r['metric']==task and r['contrast']==c) for c in MODES[mode]]
    fig=go.Figure()
    for field,name,color in (('improved','Improved','#319a77'),('tied','Tied','#c3cdd5'),('worsened','Worsened','#cb6660')):
        fig.add_trace(go.Bar(x=[100*r[field]/r['n'] for r in rows],y=[r['contrast'] for r in rows],orientation='h',
            name=name,marker_color=color,customdata=[[r[field],r['n']] for r in rows],
            hovertemplate=name+' %{customdata[0]} of %{customdata[1]} people (%{x:.1f}%)<extra></extra>'))
    base(fig,task+' participant outcome directions',max(365,len(rows)*31+150))
    fig.update_layout(barmode='stack',xaxis=dict(title='Share of participants (%)',range=[0,100]),yaxis=dict(autorange='reversed'))
    return fig


def prompt_heatmap(report,visual,profile,task,maximum):
    conditions=('E','F');z=[visual['delivery'][profile][task][c] for c in conditions];length=len(z[0])
    fig=go.Figure(go.Heatmap(z=z,x=list(range(1,length+1)),y=list(conditions),zmin=0,zmax=maximum,
        colorscale=[[0,'#ffffff'],[.12,'#e6e2f4'],[.5,'#a69acb'],[1,'#4c1d95']],
        colorbar=dict(title=dict(text='Runs with prompt (%)',side='right')),
        hovertemplate='%{y}<br>Trial %{x}<br>New prompt in %{z:.3f}% of paired runs<extra></extra>'))
    base(fig,task+' proactive prompt timing',310)
    fig.update_layout(yaxis=dict(autorange='reversed'),xaxis=dict(title='Trial of delivery before choice',range=[.5,length+.5],nticks=9),margin=dict(l=60,r=85,t=65,b=70))
    slots=list(range(20,201,20)) if task=='MAB' else [19,38,58,77,96,115,134,154,173,192]
    for index in slots:fig.add_vline(x=index,line=dict(color='rgba(70,80,95,.35)',width=1,dash='dot'))
    return fig


def exposure(report,profile,task):
    rows=[next(r for r in report['exposure'] if r['profile']==profile and r['task']==task and r['condition']==c) for c in CONDITIONS]
    fig=go.Figure(go.Bar(x=list(CONDITIONS),y=[r['prompts']['mean'] for r in rows],marker_color=[COLORS[c] for c in CONDITIONS],
        error_y=dict(type='data',symmetric=False,array=[r['prompts']['ci95'][1]-r['prompts']['mean'] for r in rows],arrayminus=[r['prompts']['mean']-r['prompts']['ci95'][0] for r in rows]),
        customdata=[[r['sum_strength']['mean'],r['sum_tv']['mean']] for r in rows],
        hovertemplate='%{x}<br>Mean prompts %{y:.3f}<br>Summed processing strength %{customdata[0]:.3f}<br>Summed choice TV %{customdata[1]:.3f}<extra></extra>'))
    base(fig,task+' prompt exposure',355)
    fig.update_layout(xaxis=dict(title='Condition'),yaxis=dict(title='Mean prompts per session',range=[0,10.8]))
    fig.add_hline(y=10,line=dict(color='#617787',dash='dot',width=1))
    return fig


def rank_heatmap(visual,profile,task,n):
    z=visual['ranks'][profile][task];x=['1st','2nd','3rd','4th','5th'];y=list(CONDITIONS)
    fig=go.Figure(go.Heatmap(z=z,x=x,y=y,zmin=0,zmax=100,colorscale='Blues',
        colorbar=dict(title=dict(text='Rank-slot share (%)',side='right')),
        hovertemplate='%{y}<br>Rank %{x}<br>%{z:.2f}% of participant rank slots<br>Tied occupied positions split equally<extra></extra>'))
    for i,row in enumerate(z):
        for j,v in enumerate(row):fig.add_annotation(x=x[j],y=y[i],text=f'{v:.1f}%',showarrow=False,font=dict(color=ink(v,100,'Blues',False),size=11))
    base(fig,task+f' ranks of participant means · n={n}',380)
    fig.update_layout(yaxis=dict(autorange='reversed'),xaxis=dict(title='Within-person rank of six-run mean; 1st is highest'),margin=dict(l=65,r=85,t=65,b=75))
    return fig


def figures(report,visual):
    output={'groups':{},'profiles':{},'colors':COLORS,'labels':LABELS,'contrast_modes':MODES}
    for task in ('MAB','TBS'):
        rows=[r for r in report['effects'] if r['metric']==task]
        group_limit=max(abs(r['mean']) for r in rows) or 1
        individual_limit=max(abs(r['effect']) for r in report['individual'] if r['metric']==task) or 1
        low=min(r['ci95'][0] for r in rows);high=max(r['ci95'][1] for r in rows);pad=(high-low)*.08 or 1
        timing_max=max(v for p in visual['delivery'].values() for c in ('E','F') for v in p[task][c]) or 1
        output['groups'][task]={mode:spec(group_heatmap(report,task,mode,group_limit)) for mode in MODES}
        for profile,n in report['cohort_sizes'].items():
            entry=output['profiles'].setdefault(profile,{})
            entry[task]={'lines':{mode:spec(line_figure(visual,profile,task,mode,n)) for mode in ('delta','absolute')},
                         'timing':spec(prompt_heatmap(report,visual,profile,task,timing_max)),
                         'exposure':spec(exposure(report,profile,task)),'ranks':spec(rank_heatmap(visual,profile,task,n)),
                         'modes':{mode:{'forest':spec(forest(report,profile,task,mode,[low-pad,high+pad])),
                                        'help':spec(help_harm(report,profile,task,mode)),
                                        'individual':spec(individual_heatmap(report,profile,task,mode,individual_limit))} for mode in MODES}}
    for profile,n in report['cohort_sizes'].items():
        output['profiles'][profile]['TBS_score']={mode:spec(line_figure(visual,profile,'TBS_score',mode,n)) for mode in ('delta','absolute')}
    return output
