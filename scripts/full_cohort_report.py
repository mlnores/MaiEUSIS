#!/usr/bin/env python3
"""Build a portable report from the independently audited full-cohort export."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from fractions import Fraction
from html import escape
from pathlib import Path
from statistics import mean

import numpy as np
import plotly
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from audit_tbs_vm_report import check, read, sha, write

PROFILES = ('MAB-specialised', 'TBS-specialised', 'Dual-regime', 'Low-expression')
SCOPES = ('evaluation', 'development', 'all')
CONDITIONS = ('A', 'C', 'D', 'E', 'F')
NAMES = {'A': 'Unassisted', 'C': 'Generic direct', 'D': 'Generic Socratic',
         'E': 'Personalised direct', 'F': 'Personalised Socratic'}
COLORS = {'A': '#687782', 'C': '#0072B2', 'D': '#D55E00', 'E': '#009E73', 'F': '#A34892'}
PROFILE_COLORS = dict(zip(PROFILES, ('#0072B2', '#D55E00', '#009E73', '#A34892')))
CONTRASTS = {'C-A': {'C': 1, 'A': -1}, 'D-A': {'D': 1, 'A': -1},
             'E-A': {'E': 1, 'A': -1}, 'F-A': {'F': 1, 'A': -1},
             'E-C': {'E': 1, 'C': -1}, 'F-D': {'F': 1, 'D': -1},
             'D-C': {'D': 1, 'C': -1}, 'F-E': {'F': 1, 'E': -1},
             'interaction': {'F': 1, 'D': -1, 'E': -1, 'C': 1}}
LABELS = {'evaluation': 'Held-out evaluation · 46 actors', 'development': 'Development · 16 actors',
          'all': 'Full cohort · 62 actors'}
UNIT = {'MAB': 'Reward points', 'TBS': 'Target attainment (%)'}
DELTA = {'MAB': 'Δ reward points', 'TBS': 'Δ target attainment (percentage points)'}
DRAWS = 10000
RANKS = ('Best (1st)', 'Second best (2nd)', 'Third best (3rd)', 'Last-but-one (4th)', 'Last (5th)')
RANK_COLORS = ('#93d6af', '#bfdeea', '#e4e9ee', '#f7cf92', '#efafb2')
RANK_METRICS = {'MAB_reward': 'MAB · total reward', 'TBS_score': 'TBS · multiplied score (secondary)',
                'TBS_targets': 'TBS · target attainment (primary)'}
RANK_UNITS = {'actor_mean': 'Actor means (three repetitions)', 'matched_repeat': 'Matched actor × repetition cases'}


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def sign(values):
    return dict(better=sum(v > 0 for v in values), same=sum(v == 0 for v in values), worse=sum(v < 0 for v in values))


def bootstrap_indices(scope, profile, n):
    seed = int.from_bytes(hashlib.sha256(f'20261119:{scope}:{profile}'.encode()).digest()[:8], 'big')
    return np.random.default_rng(seed).integers(0, n, size=(DRAWS, n))


def score_space(actor_rows, actors, people):
    """Paired absolute score coordinates; preserve task-native units on each axis."""
    values={(r['participant'],r['task'],r['condition']):r['mean_score'] for r in actor_rows}
    individual=[]
    for a in actors:
        p=a['id']
        for c in CONDITIONS[1:]:
            x0=values[p,'MAB','A'];y0=values[p,'TBS','A']
            x1=values[p,'MAB',c];y1=values[p,'TBS',c]
            individual.append(dict(participant=p,profile=a['original_profile'],split=a['provenance']['split'],condition=c,
                mab_A=x0,tbs_A=y0,mab_assisted=x1,tbs_assisted=y1,delta_mab=x1-x0,delta_tbs=y1-y0))
    profiles=[]
    for scope in SCOPES:
        for g in PROFILES:
            for c in CONDITIONS[1:]:
                chosen=[r for r in individual if r['participant'] in people[scope][g] and r['condition']==c]
                coordinates={key:mean(r[key] for r in chosen) for key in ('mab_A','tbs_A','mab_assisted','tbs_assisted')}
                profiles.append(dict(scope=scope,profile=g,condition=c,participants=len(chosen),**coordinates,
                    delta_mab=coordinates['mab_assisted']-coordinates['mab_A'],delta_tbs=coordinates['tbs_assisted']-coordinates['tbs_A']))
    ranges={}
    for name,rows in (('groups',profiles),('individuals',individual)):
        ranges[name]={}
        for axis,start,end in (('x','mab_A','mab_assisted'),('y','tbs_A','tbs_assisted')):
            coords=[r[k] for r in rows for k in (start,end)];lo=min(coords);hi=max(coords);pad=max((hi-lo)*.10,1.)
            ranges[name][axis]=[lo-pad,hi+pad]
    return dict(score_space_individuals=individual,score_space_profiles=profiles,score_space_ranges=ranges)


def rank_performance(data, actors, people):
    """Exact within-case score ordering and equal allocation of tied rank slots."""
    index={(r['participant'],r['repeat'],r['task'],r['condition']):r for r in data['sessions']}
    cases=[]
    for a in actors:
        p=a['id']
        for unit in RANK_UNITS:
            for repeat in (-1,) if unit=='actor_mean' else range(3):
                reps=range(3) if repeat==-1 else (repeat,)
                for metric in RANK_METRICS:
                    task='MAB' if metric=='MAB_reward' else 'TBS';field='primary_total' if metric=='TBS_targets' else 'score'
                    factor=Fraction(100,24) if metric=='TBS_targets' else Fraction(1)
                    values={c:factor*sum(Fraction(str(index[p,r,task,c][field])) for r in reps)/len(reps) for c in CONDITIONS}
                    for c in CONDITIONS:
                        first=1+sum(v>values[c] for v in values.values());tied=sum(v==values[c] for v in values.values())
                        cases.append(dict(participant=p,profile=a['original_profile'],split=a['provenance']['split'],unit=unit,repeat=repeat,
                            metric=metric,condition=c,value=float(values[c]),value_numerator=values[c].numerator,value_denominator=values[c].denominator,
                            rank_start=first,rank_end=first+tied-1,tie_size=tied))
    groups=[]
    for scope in SCOPES:
        for profile in ('all',*PROFILES):
            selected={p for p in people[scope][profile]}
            for unit in RANK_UNITS:
                for metric in RANK_METRICS:
                    for c in CONDITIONS:
                        chosen=[r for r in cases if r['participant'] in selected and r['unit']==unit and r['metric']==metric and r['condition']==c]
                        for rank in range(1,6):
                            occupied=[r for r in chosen if r['rank_start']<=rank<=r['rank_end']]
                            allocated=sum((Fraction(1,r['tie_size']) for r in occupied),Fraction())
                            tied=[r for r in occupied if r['tie_size']>1]
                            groups.append(dict(scope=scope,profile=profile,unit=unit,metric=metric,condition=c,rank=rank,
                                participants=len(selected),cases=len(chosen),allocated_cases=float(allocated),percentage=float(100*allocated/len(chosen)),
                                allocation_numerator=allocated.numerator,allocation_denominator=allocated.denominator,
                                strict_cases=sum(r['tie_size']==1 for r in occupied),tied_contributing_cases=len(tied),
                                tied_allocation=float(sum((Fraction(1,r['tie_size']) for r in tied),Fraction()))))
    return dict(rank_cases=cases,rank_frequencies=groups)


def derive(data):
    actors = sorted(data['actors'], key=lambda a: (PROFILES.index(a['original_profile']), a['id']))
    index = {(r['participant'], r['repeat'], r['task'], r['condition']): r for r in data['sessions']}
    check(len(index) == 1860, 'Expected 1,860 unique sessions')
    actor_rows = []; individual = []
    for a in actors:
        p = a['id']; split = a['provenance']['split']; profile = a['original_profile']
        for task in ('MAB', 'TBS'):
            factor = 1 if task == 'MAB' else 100/24
            for c in CONDITIONS:
                sessions = [index[p, r, task, c] for r in range(3)]
                actor_rows.append(dict(participant=p, profile=profile, split=split, task=task, condition=c,
                    mean_primary=factor*sum(r['primary_total'] for r in sessions)/3,
                    mean_score=mean(r['score'] for r in sessions),
                    mean_prompts=mean(r['interventions'] for r in sessions),
                    mean_omissions=mean(r['omissions'] for r in sessions),
                    mean_extras=mean(r['extra_deliveries'] for r in sessions),
                    mean_bonused=mean(r['bonused_deliveries'] for r in sessions)))
            for key, weights in CONTRASTS.items():
                changes = [sum(w*index[p, r, task, c]['primary_total'] for c, w in weights.items()) for r in range(3)]
                individual.append(dict(participant=p, profile=profile, split=split, task=task, contrast=key,
                    net_primary_total=sum(changes), mean_effect=factor*sum(changes)/3,
                    repetition_effects=[factor*x for x in changes],
                    mean_score_difference=mean(sum(w*index[p, r, task, c]['score'] for c,w in weights.items()) for r in range(3)),
                    mean_prompt_difference=mean(sum(w*index[p, r, task, c]['interventions'] for c,w in weights.items()) for r in range(3))))
    ar = {(r['participant'],r['task'],r['condition']): r for r in actor_rows}
    ir = {(r['participant'],r['task'],r['contrast']): r for r in individual}
    people = {}; conditions = []; groups = []; macros = []
    for scope in SCOPES:
        eligible = [a for a in actors if scope == 'all' or a['provenance']['split'] == scope]
        people[scope] = {g: [a['id'] for a in eligible if a['original_profile'] == g] for g in PROFILES}
        people[scope]['all'] = [a['id'] for a in eligible]
        samples = {g: bootstrap_indices(scope,g,len(people[scope][g])) for g in PROFILES}

        def summarise(profile, values):
            chosen = PROFILES if profile == 'all' else (profile,)
            arrays = [np.array([values[p] for p in people[scope][g]], dtype=float)[samples[g]].mean(axis=1) for g in chosen]
            weights = np.array([len(people[scope][g]) for g in chosen], dtype=float)
            draws = np.average(arrays,axis=0,weights=weights)
            lo,hi = np.quantile(draws,[.025,.975])
            return float(lo),float(hi),arrays

        for profile in (*PROFILES,'all'):
            ids = people[scope][profile]
            for task in ('MAB','TBS'):
                for c in CONDITIONS:
                    chosen = [ar[p,task,c] for p in ids]
                    lo,hi,_ = summarise(profile,{p:ar[p,task,c]['mean_primary'] for p in people[scope]['all']})
                    base = [ir[p,task,c+'-A'] for p in ids] if c != 'A' else []
                    conditions.append(dict(scope=scope,profile=profile,task=task,condition=c,participants=len(ids),
                        mean_primary=mean(r['mean_primary'] for r in chosen),ci_low=lo,ci_high=hi,
                        mean_gain=(1 if task=='MAB' else 100/24)*sum(r['net_primary_total'] for r in base)/(3*len(ids)) if base else 0,
                        **sign([r['net_primary_total'] for r in base] if base else [0]*len(ids)),
                        **{field:mean(r[field] for r in chosen) for field in ('mean_score','mean_prompts','mean_omissions','mean_extras','mean_bonused')}))
                for key in CONTRASTS:
                    chosen = [ir[p,task,key] for p in ids]
                    lo,hi,arrays = summarise(profile,{p:ir[p,task,key]['mean_effect'] for p in people[scope]['all']})
                    groups.append(dict(scope=scope,profile=profile,task=task,contrast=key,participants=len(ids),
                        mean_effect=(1 if task=='MAB' else 100/24)*sum(r['net_primary_total'] for r in chosen)/(3*len(ids)),ci_low=lo,ci_high=hi,
                        net_primary_total=sum(r['net_primary_total'] for r in chosen),**sign([r['net_primary_total'] for r in chosen]),
                        mean_score_difference=mean(r['mean_score_difference'] for r in chosen),
                        mean_prompt_difference=mean(r['mean_prompt_difference'] for r in chosen)))
                    if profile == 'all':
                        macro_draws = np.mean(arrays,axis=0); ml,mh = np.quantile(macro_draws,[.025,.975])
                        macro = mean((1 if task=='MAB' else 100/24)*sum(ir[p,task,key]['net_primary_total'] for p in people[scope][g])/(3*len(people[scope][g])) for g in PROFILES)
                        macros.append(dict(scope=scope,task=task,contrast=key,participants=len(ids),profiles=4,
                            weighting='Equal original-profile weight (1/4)',mean_effect=macro,ci_low=float(ml),ci_high=float(mh)))
    for rows, source, fields in ((groups,data['source_analysis']['groups'],('mean_effect','better','same','worse','mean_score_difference','mean_prompt_difference')),
                                (macros,data['source_analysis']['profile_macro_averages'],('mean_effect',))):
        for row in rows:
            keys = ('scope','profile','task','contrast') if 'profile' in row else ('scope','task','contrast')
            saved = next(r for r in source if all(r[k] == row[k] for k in keys))
            for field in fields:
                check(np.isclose(row[field],saved[field],rtol=1e-12,atol=1e-9),f'Source summary mismatch: {keys} / {field}')
    return dict(actors=actors,actor_conditions=actor_rows,individual_contrasts=individual,
        condition_results=conditions,group_contrasts=groups,profile_macro_averages=macros,people=people,
        **score_space(actor_rows,actors,people),
        **rank_performance(data,actors,people),
        bootstrap=dict(draws=DRAWS,seed_scheme='First 8 big-endian bytes of SHA256(20261119:scope:profile)',
            numpy_version=np.__version__,method='Percentile 95%; actor resampling within original profile; three repetitions and all conditions kept together; fixed group sizes; no multiplicity adjustment'))


def build(root):
    root = Path(root).resolve(); data = read(root/'report_data.json'); audit = read(root/'report_audit.json')
    check(audit['verified'] and sha(root/'report_data.json') == audit['report_data_sha256'], 'Audited source changed')
    d = derive(data); write(root/'report_derived.json',d)
    for key in ('actor_conditions','individual_contrasts','condition_results','group_contrasts','profile_macro_averages','score_space_individuals','score_space_profiles','rank_cases','rank_frequencies'):
        csv_write(root/(key+'.csv'),d[key])
    csv_write(root/'session_results.csv',data['sessions']);csv_write(root/'job_runtime.csv',data['jobs'])
    csv_write(root/'actors.csv',[dict(participant=a['id'],profile=a['original_profile'],split=a['provenance']['split'],parameter_role=a['provenance']['parameter_role']) for a in d['actors']])
    outcomes = {(r['scope'],r['profile'],r['task'],r['condition']):r for r in d['condition_results']}
    contrasts = {(r['scope'],r['profile'],r['task'],r['contrast']):r for r in d['group_contrasts']}
    individuals = {(r['participant'],r['task'],r['contrast']):r for r in d['individual_contrasts']}
    actor_values = {(r['participant'],r['task'],r['condition']):r for r in d['actor_conditions']}
    figures = []; specs = {}; first = True
    def chart(fig,identifier,kind,**meta):
        nonlocal first
        fig.update_layout(template='plotly_white',font=dict(family='Arial, sans-serif',size=13),paper_bgcolor='white',plot_bgcolor='white')
        figures.append(dict(id=identifier,kind=kind,**meta));specs[identifier]=json.loads(fig.to_json())
        result = fig.to_html(full_html=False,include_plotlyjs=True if first else False,div_id=identifier,
            config=dict(responsive=True,displaylogo=False,toImageButtonOptions=dict(format='svg',filename=identifier)))
        first = False
        return '<div class="chart">'+result+'</div>'

    def paired_layout(title,height=440):
        fig = make_subplots(rows=1,cols=2,subplot_titles=('MAB · 200 trials','TBS · 192 trials / 24 blocks'),horizontal_spacing=.14)
        fig.update_layout(title=title,height=height,margin=dict(l=85,r=30,t=100,b=75),showlegend=False)
        return fig

    def err(rows, field):
        return dict(type='data',symmetric=False,array=[max(0,r['ci_high']-r[field]) for r in rows],arrayminus=[max(0,r[field]-r['ci_low']) for r in rows])

    def table(identifier, headers, rows):
        return '<div class="table-wrap"><table id="'+identifier+'"><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

    # Common signed scales across cohort views, separately for each task and metric.
    limits = {task:max(abs(r['mean_effect']) for r in d['group_contrasts'] if r['task']==task and r['profile']!='all' and r['contrast'] in ('C-A','D-A','E-A','F-A')) for task in ('MAB','TBS')}
    score_limit = max(abs(r['mean_score_difference']) for r in d['group_contrasts'] if r['task']=='TBS' and r['profile']!='all' and r['contrast'] in ('C-A','D-A','E-A','F-A'))

    def heat(identifier,kind,z,x,y,limit,unit,custom,**meta):
        fig = go.Figure(go.Heatmap(z=z,x=x,y=y,zmin=-limit,zmax=limit,zmid=0,colorscale='RdBu',
            customdata=custom,colorbar=dict(title=unit),hovertemplate='%{y}<br>%{x}: %{z:+.3f}<br>%{customdata}<extra></extra>'))
        for row, label in enumerate(y):
            for col, condition in enumerate(x):
                value=z[row][col]; color=sample_colorscale('RdBu',[(value/limit+1)/2])[0]
                rgb=[int(v) for v in color.strip('rgb()').split(',')]
                linear=[v/255/12.92 if v/255<=.04045 else ((v/255+.055)/1.055)**2.4 for v in rgb]
                lum=sum(v*w for v,w in zip(linear,(.2126,.7152,.0722)))
                font='#000000' if (lum+.05)/.05 >= 1.05/(lum+.05) else '#ffffff'
                fig.add_annotation(x=condition,y=label,text=f'{value:+.2f}',showarrow=False,font=dict(color=font,size=12))
        fig.update_layout(title=meta.get('title',unit),height=max(390,27*len(y)+160),margin=dict(l=220,r=120,t=75,b=70),yaxis=dict(autorange='reversed'),xaxis=dict(side='top'))
        return chart(fig,identifier,kind,limit=limit,unit=unit,**meta)

    def score_plane(scope,c):
        groups=[r for r in d['score_space_profiles'] if r['scope']==scope and r['condition']==c]
        actors=[r for r in d['score_space_individuals'] if r['participant'] in d['people'][scope]['all'] and r['condition']==c]
        fig=go.Figure();first_in_group=set();individual_legend=[]
        for level,rows in (('groups',groups),('individuals',actors)):
            for r in rows:
                g=r['profile'];is_group=level=='groups';n=len(d['people'][scope][g]);identifier=g if is_group else r['participant']
                legend=is_group or g not in first_in_group
                if not is_group:
                    individual_legend.append(legend);first_in_group.add(g)
                details=[identifier,g,'group mean' if is_group else r['split'],n if is_group else 1,r['delta_mab'],r['delta_tbs']]
                unchanged=r['mab_A']==r['mab_assisted'] and r['tbs_A']==r['tbs_assisted']
                fig.add_trace(go.Scatter(x=[r['mab_A'],r['mab_assisted']],y=[r['tbs_A'],r['tbs_assisted']],
                    mode='lines+markers',name=f'{g} (n={n})',legendgroup=g,showlegend=is_group,visible=is_group,
                    line=dict(color=PROFILE_COLORS[g],width=3 if is_group else 1.3),opacity=1 if is_group else .7,
                    marker=dict(color=PROFILE_COLORS[g],size=[12,17] if is_group else [7,11],
                        symbol=['circle-open','diamond' if unchanged else 'arrow'],angleref='previous',line=dict(width=2 if is_group else 1)),
                    text=['A · '+NAMES['A'],c+' · '+NAMES[c]],customdata=[details,details],
                    meta=dict(level=level,identifier=identifier,profile=g),
                    hovertemplate='%{customdata[0]} · %{customdata[2]}<br>%{text}<br>MAB reward: %{x:,.2f}<br>TBS score: %{y:,.2f}<br>Δ MAB: %{customdata[4]:+,.2f}<br>Δ TBS score: %{customdata[5]:+,.2f}<br>Actors represented: %{customdata[3]}<extra>%{customdata[1]}</extra>'))
        count=len(actors);buttons=[]
        for label,mode in (('Profile-group means','groups'),('Individual actors','individuals'),('Both','both')):
            visible=[mode!='individuals']*4+[mode!='groups']*count
            legend=[mode!='individuals']*4+[v and mode=='individuals' for v in individual_legend]
            bounds=d['score_space_ranges']['groups' if mode=='groups' else 'individuals']
            buttons.append(dict(label=label,method='update',args=[dict(visible=visible,showlegend=legend),
                {'xaxis.range':bounds['x'],'yaxis.range':bounds['y']}]))
        bounds=d['score_space_ranges']['groups']
        fig.update_layout(title=dict(text=f'{c} · {NAMES[c]}<br><sup>{LABELS[scope]} · A → {c}</sup>'),
            height=650,margin=dict(l=110,r=35,t=155,b=150),hovermode='closest',
            xaxis=dict(title='MAB mean total reward (points)',range=bounds['x'],tickformat=',.0f',autorange=False),
            yaxis=dict(title='TBS mean multiplied score (points; secondary)',range=bounds['y'],tickformat=',.0f',autorange=False),
            legend=dict(orientation='h',x=0,y=-.18,itemclick=False,itemdoubleclick=False),
            updatemenus=[dict(type='dropdown',x=0,y=1.15,xanchor='left',yanchor='top',active=0,buttons=buttons)],
            uirevision='score-plane-'+scope+'-'+c)
        return chart(fig,scope+'-score-plane-'+c,'score-plane',scope=scope,condition=c)

    rank_index={(r['scope'],r['profile'],r['unit'],r['metric'],r['condition'],r['rank']):r for r in d['rank_frequencies']}
    def rank_chart(scope,metric):
        def state(profile,unit):
            x=[];custom=[];text=[]
            for rank in range(1,6):
                rows=[rank_index[scope,profile,unit,metric,c,rank] for c in CONDITIONS]
                x.append([r['percentage'] for r in rows])
                custom.append([[r[k] for k in ('allocated_cases','percentage','strict_cases','tied_contributing_cases','tied_allocation','cases','participants')] for r in rows])
                text.append([f"{r['allocated_cases']:.2f}".rstrip('0').rstrip('.') if r['allocated_cases'] else '' for r in rows])
            cases=rank_index[scope,profile,unit,metric,'A',1]['cases']
            title=f'Rank frequencies · {RANK_METRICS[metric]}<br><sup>{LABELS[scope]} · {profile} · {RANK_UNITS[unit]} · {cases} cases</sup>'
            return dict(x=x,customdata=custom,text=text),{'title.text':title}
        initial,layout=state('all','actor_mean');fig=go.Figure()
        for i,label in enumerate(RANKS):
            fig.add_trace(go.Bar(x=initial['x'][i],y=[c+' · '+NAMES[c] for c in CONDITIONS],orientation='h',name=label,
                marker_color=RANK_COLORS[i],text=initial['text'][i],textposition='inside',insidetextanchor='middle',
                textfont=dict(color='#162b3a'),customdata=initial['customdata'][i],
                hovertemplate='%{y}<br>'+label+'<br>Allocated cases: %{customdata[0]:.3f} / %{customdata[5]} (%{customdata[1]:.2f}%)<br>Untied cases here: %{customdata[2]}<br>Tied cases sharing this slot: %{customdata[3]}<br>Allocation from ties: %{customdata[4]:.3f}<br>Distinct actors: %{customdata[6]}<extra></extra>'))
        buttons=[]
        for unit in RANK_UNITS:
            for profile in ('all',*PROFILES):
                traces,relayout=state(profile,unit)
                buttons.append(dict(label=('All profiles' if profile=='all' else profile)+' · '+('Actor means' if unit=='actor_mean' else 'Matched repetitions'),
                    method='update',args=[traces,relayout]))
        fig.update_layout(title=dict(text=layout['title.text']),height=610,barmode='stack',margin=dict(l=200,r=30,t=155,b=140),
            xaxis=dict(title='Share of cases (%) · segment labels are allocated case counts',range=[0,100],ticksuffix='%'),
            yaxis=dict(autorange='reversed'),uniformtext=dict(minsize=11,mode='hide'),
            legend=dict(orientation='h',x=0,y=-.23,itemclick=False,itemdoubleclick=False),
            updatemenus=[dict(type='dropdown',x=0,y=1.18,xanchor='left',yanchor='top',active=0,buttons=buttons)])
        return chart(fig,scope+'-ranks-'+metric,'rank-frequency',scope=scope,metric=metric)

    main=[]
    for scope in SCOPES:
        title=LABELS[scope]; content=['<h2>'+title+'</h2>']
        content.append('<p>Each actor contributes the mean of three matched repetitions. Whiskers in group figures are conditional actor-bootstrap intervals; they do not include uncertainty in the original actor fits.</p>')
        rows=[]
        for c in CONDITIONS:
            m=outcomes[scope,'all','MAB',c];t=outcomes[scope,'all','TBS',c]
            rows.append([c+' · '+NAMES[c],f"{m['mean_primary']:.2f}",f"{m['mean_gain']:+.3f}",f"{m['mean_prompts']:.2f}",f"{t['mean_primary']:.3f}",f"{t['mean_gain']:+.3f}",f"{t['mean_prompts']:.2f}"])
        content.append(table(scope+'-means',['Condition','MAB reward','MAB ΔA','MAB prompts','TBS targets (%)','TBS ΔA (pp)','TBS prompts'],rows))
        content.append('<h3 id="'+scope+'-rank-frequency">How often each option finishes first through fifth</h3>'
            '<p>Each actor is one case by default: rank A, C, D, E and F by the mean of its three repetitions, from highest to lowest performance. Separate charts rank MAB reward, TBS multiplied score, and primary TBS target attainment. The dropdown selects a profile group and switches to individual matched actor × repetition cases. Matched repetitions are repeated observations of the same actors, not additional independent people.</p>'
            '<p><strong>Ties share their occupied rank slots equally.</strong> If two options tie for best, each contributes 0.5 cases to first place and 0.5 to second. Thus counts can be fractional; each option totals the number of cases and each rank also totals that number across options. No alphabetical or random tie-break is used. Ordering uses exact score totals or target counts before rounding. Segment widths are percentages; numbers inside segments are allocated case counts. Hover for untied counts and contributions from ties. These rankings describe order, not the size or statistical certainty of differences.</p>')
        for metric in RANK_METRICS:content.append(rank_chart(scope,metric))
        content.append('<h3 id="'+scope+'-score-space">From A to assistance in the MAB–TBS score plane</h3>'
            '<p>Each option has its own plot. An open circle marks the A baseline and the arrowhead marks the assisted endpoint; a diamond marks an unchanged endpoint. The dropdown switches between the four profile-group means, individual actors, and both. Colours identify original profile groups. Hover either endpoint for the actor or group, exact scores and paired changes.</p>'
            '<p>Coordinates average three repetitions within each actor; group means then weight those actors equally. The horizontal axis is MAB total reward; the vertical axis is the multiplied TBS score, the secondary TBS outcome—not target-attainment percentage. Arrows compare conditions for the same actors across separate task sessions, not a temporal path within a session. Moving right raises MAB reward; moving up raises TBS score. There is no combined score.</p>'
            '<p>Axis ranges are shared across all four options and all cohort scopes within each dropdown view. Axes are zoomed to the observed scores rather than anchored at zero. Arrow lengths and angles depend on these different units; use the endpoint values to compare changes. Use zoom to inspect individual paths.</p>')
        for c in CONDITIONS[1:]:content.append(score_plane(scope,c))
        for metric in ('absolute','gain','prompts','signs'):
            fig=paired_layout(title+' · '+{'absolute':'Outcomes','gain':'Paired effects versus A','prompts':'Delivered prompts per session','signs':'Actors better / same / worse than A'}[metric])
            for col,task in enumerate(('MAB','TBS'),1):
                rows=[outcomes[scope,'all',task,c] for c in CONDITIONS]
                if metric=='signs':
                    for label,color in (('better','#009E73'),('same','#8b949c'),('worse','#b92f42')):
                        fig.add_trace(go.Bar(x=list(CONDITIONS[1:]),y=[r[label] for r in rows[1:]],name=label,marker_color=color,showlegend=col==1),row=1,col=col)
                    fig.update_layout(barmode='stack',showlegend=True);unit='Actors (exact net totals across 3 repeats)'
                else:
                    selected=rows if metric!='gain' else [dict(contrasts[scope,'all',task,c+'-A']) if c!='A' else dict(mean_effect=0,ci_low=0,ci_high=0) for c in CONDITIONS]
                    field={'absolute':'mean_primary','gain':'mean_effect','prompts':'mean_prompts'}[metric]
                    fig.add_trace(go.Bar(x=list(CONDITIONS),y=[r[field] for r in selected],marker_color=[COLORS[c] for c in CONDITIONS],
                        error_y=err(selected,field) if metric!='prompts' else None,
                        customdata=[[NAMES[c]] for c in CONDITIONS],hovertemplate='%{customdata[0]}<br>%{y:.3f}<extra></extra>'),row=1,col=col)
                    unit=UNIT[task] if metric=='absolute' else DELTA[task] if metric=='gain' else 'Mean delivered prompts'
                fig.update_yaxes(title_text=unit,zeroline=True,zerolinecolor='#697580',row=1,col=col)
            content.append(chart(fig,scope+'-'+metric,metric,scope=scope))
        for task in ('MAB','TBS'):
            z=[];custom=[];ys=[]
            for g in PROFILES:
                n=len(d['people'][scope][g]);ys.append(f'{g} (n={n})');zrow=[];cr=[]
                for c in CONDITIONS[1:]:
                    r=contrasts[scope,g,task,c+'-A'];zrow.append(r['mean_effect'])
                    cr.append(f"95% interval [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]<br>Better/same/worse: {r['better']}/{r['same']}/{r['worse']}<br>Mean prompt change: {r['mean_prompt_difference']:+.2f}")
                z.append(zrow);custom.append(cr)
            content.append(heat(scope+'-'+task+'-profiles','profile-heat',z,list(CONDITIONS[1:]),ys,limits[task],DELTA[task],custom,scope=scope,task=task,title=title+' · '+task+' effects versus A'))
            fig=go.Figure();selected=[contrasts[scope,'all',task,k] for k in CONTRASTS]
            fig.add_trace(go.Scatter(x=[r['mean_effect'] for r in selected],y=list(CONTRASTS),mode='markers',error_x=err(selected,'mean_effect'),marker=dict(size=9,color='#205d82'),
                customdata=[[r['better'],r['same'],r['worse']] for r in selected],hovertemplate='%{y}: %{x:+.3f}<br>Better/same/worse %{customdata}<extra></extra>'))
            fig.add_vline(x=0,line_color='#657786',line_dash='dot');fig.update_layout(title=title+' · '+task+' paired contrasts',height=490,margin=dict(l=125,r=30,t=70,b=75),xaxis_title=DELTA[task],yaxis=dict(autorange='reversed'))
            content.append(chart(fig,scope+'-'+task+'-contrasts','contrast-forest',scope=scope,task=task))
        z=[[contrasts[scope,g,'TBS',c+'-A']['mean_score_difference'] for c in CONDITIONS[1:]] for g in PROFILES]
        content.append(heat(scope+'-score','score-heat',z,list(CONDITIONS[1:]),[f'{g} (n={len(d["people"][scope][g])})' for g in PROFILES],score_limit,'Δ TBS score points',[[g]*4 for g in PROFILES],scope=scope,task='TBS',title=title+' · TBS multiplied score (secondary)'))
        macro_rows=[]
        for task in ('MAB','TBS'):
            for c in CONDITIONS[1:]:
                a=contrasts[scope,'all',task,c+'-A'];m=next(r for r in d['profile_macro_averages'] if (r['scope'],r['task'],r['contrast'])==(scope,task,c+'-A'))
                macro_rows.append([task,c+'−A',f"{a['mean_effect']:+.3f}",f"{m['mean_effect']:+.3f}",f"[{m['ci_low']:+.3f}, {m['ci_high']:+.3f}]"])
        content.append('<h3>Unequal profile sizes: actor weighting versus equal-profile weighting</h3><p>Primary means weight each actor equally. Macro means give each original profile 25% weight. Units remain reward points for MAB and percentage points for TBS.</p>'+table(scope+'-macro',['Task','Contrast','Actor-weighted','Equal-profile macro','Macro 95% interval'],macro_rows))
        section=''.join(content)
        main.append('<section id="'+scope+'">'+section+'</section>' if scope=='evaluation' else '<details id="'+scope+'"><summary>'+title+' · supplementary</summary>'+section+'</details>')

    individual_sections=[];options=['<option value="" disabled selected>Select an actor…</option>']
    ids=[a['id'] for a in d['actors']]
    heats=[]
    for task in ('MAB','TBS'):
        z=[[individuals[p,task,c+'-A']['mean_effect'] for c in CONDITIONS[1:]] for p in ids]
        limit=max(abs(v) for row in z for v in row)
        labels=[a['id'].replace('reconstructed_','')+' · '+a['provenance']['split'] for a in d['actors']]
        custom=[[a['original_profile']+'<br>Three-repetition mean; see actor card for replicate spread']*4 for a in d['actors']]
        heats.append(heat('individual-heat-'+task,'individual-heat',z,list(CONDITIONS[1:]),labels,limit,DELTA[task],custom,task=task,title='All 62 actors · '+task+' paired effects versus A'))
    for g in PROFILES:
        cards=[];options.append('<optgroup label="'+g+'">')
        for a in [x for x in d['actors'] if x['original_profile']==g]:
            p=a['id'];split=a['provenance']['split'];options.append('<option value="'+p+'">'+p.replace('reconstructed_','')+' · '+split+'</option>')
            fig=paired_layout(p.replace('reconstructed_','')+' · '+g+' · '+split,420)
            for col,task in enumerate(('MAB','TBS'),1):
                rows=[individuals[p,task,c+'-A'] for c in CONDITIONS[1:]]
                fig.add_trace(go.Bar(x=list(CONDITIONS[1:]),y=[r['mean_effect'] for r in rows],marker_color=[COLORS[c] for c in CONDITIONS[1:]],
                    error_y=dict(type='data',symmetric=False,array=[max(r['repetition_effects'])-r['mean_effect'] for r in rows],arrayminus=[r['mean_effect']-min(r['repetition_effects']) for r in rows]),
                    customdata=[r['repetition_effects'] for r in rows],hovertemplate='%{x}−A: %{y:+.3f}<br>Repeat 0/1/2 effects: %{customdata}<extra></extra>'),row=1,col=col)
                fig.update_yaxes(title_text=DELTA[task],zeroline=True,zerolinecolor='#657786',row=1,col=col)
            cards.append('<article id="card-'+p+'">'+chart(fig,'actor-'+p,'individual-trend',participant=p,profile=g,split=split)+'<p>Whiskers show the minimum and maximum of the three paired repetition effects, not a confidence interval. Actor-card axes vary; use the heatmaps for a common scale.</p></article>')
        options.append('</optgroup>');individual_sections.append('<details><summary>'+g+' · '+str(len(cards))+' actors</summary>'+''.join(cards)+'</details>')

    fig=paired_layout('Prompt frequency and paired outcome · all actors',530);fig.update_layout(showlegend=True)
    for col,task in enumerate(('MAB','TBS'),1):
        for c in CONDITIONS[1:]:
            for split in ('evaluation','development'):
                people=[a for a in d['actors'] if a['provenance']['split']==split]
                fig.add_trace(go.Scatter(x=[actor_values[a['id'],task,c]['mean_prompts'] for a in people],
                    y=[individuals[a['id'],task,c+'-A']['mean_effect'] for a in people],mode='markers',name=c+' · '+split,
                    marker=dict(color=COLORS[c],symbol='circle' if split=='evaluation' else 'circle-open',size=7,opacity=.75),
                    text=[a['id'].replace('reconstructed_','')+' · '+a['original_profile'] for a in people],showlegend=col==1,
                    hovertemplate='%{text}<br>Prompts: %{x:.2f}<br>Effect: %{y:+.3f}<extra>%{fullData.name}</extra>'),row=1,col=col)
        fig.update_xaxes(title_text='Mean delivered prompts per session',row=1,col=col);fig.update_yaxes(title_text=DELTA[task],zeroline=True,zerolinecolor='#697580',row=1,col=col)
    burden=chart(fig,'burden','burden-scatter')
    activation=[]
    for task in ('MAB','TBS'):
        for c in ('E','F'):
            rows=[r for r in data['sessions'] if r['task']==task and r['condition']==c]
            activation.append([task,c,len(rows),sum(r['qualified_trials'] for r in rows),sum(r['bonused_deliveries'] for r in rows),sum(r['extra_deliveries'] for r in rows),sum(r['extra_deliveries']>0 for r in rows)])
    burden+='<h3>Bounded proactive scheduling: recorded activation</h3>'+table('activation',['Task','Condition','Sessions','Qualified trials','Bonused deliveries','Cooldown overrides','Sessions with overrides'],activation)
    burden+='<p>The upward adjustment is TBS-only. A qualified opportunity need not cause an extra prompt. Bonused deliveries include normal-cooldown deliveries; overrides are the subset actually delivered before the base cooldown. Prompt count is a simulated burden proxy. These contrasts do not hold frequency fixed and cannot isolate content from scheduling effects.</p>'
    fig=go.Figure(go.Histogram(x=[r['elapsed_seconds']/3600 for r in data['jobs']],nbinsx=24,marker_color='#205d82'))
    fig.update_layout(title='Recorded work-package durations',xaxis_title='Elapsed hours per actor/repetition package',yaxis_title='Packages',height=370)
    runtime=chart(fig,'runtime','runtime')
    launches=sorted(data['launches'],key=lambda r:r['started_at_utc'])
    span=(datetime.fromisoformat(data['status']['updated_at_utc'])-datetime.fromisoformat(launches[0]['started_at_utc'])).total_seconds()/3600
    runtime+=f'<p>The latest 64-worker launch lasted {data["status"]["elapsed_seconds"]/3600:.2f} hours. First recorded launch to completion spans {span:.2f} hours, including earlier two-worker launches and operator gaps. One earlier two-worker launch has no finish record. These logs do not establish CPU saturation or the optimal worker count. Per-package durations overlap and must not be summed as wall time. Peak reported worker RSS was {max(r["max_rss_bytes"] for r in data["jobs"])/1024**3:.2f} GiB.</p>'

    summary = make_summary(data,d,audit)
    (root/'summary.md').write_text(summary)
    findings='''<p><strong>MAB:</strong> all four assisted conditions improve held-out mean reward over A. E has the highest mean, but E−C and F−D are mixed across actors and their conditional intervals include zero.</p>
<p><strong>TBS:</strong> generic direct C has the largest held-out mean target-attainment gain. E delivers fewer prompts but attains fewer targets than C. Socratic D and F are close to A in the pooled mean. These are task-specific simulated outcomes at receptiveness 0.6.</p>'''
    methods='''<h2>Design and interpretation</h2><p>62 frozen reconstructed actors × 3 matched repetitions × 2 tasks × 5 conditions = 1,860 comparisons. Two fresh unassisted calibration sessions per actor/repetition are shared across conditions: 372 calibrations. MAB runs 200 trials; TBS runs 192 trials in 24 blocks. This yields 364,560 comparison trials plus 72,912 calibration trials. Condition A is freshly executed and independently checked. All sessions are complete; no failures were recorded.</p>
<p>A = unassisted; C = generic direct; D = generic Socratic; E = personalised direct; F = personalised Socratic. Actual simulated receptiveness is fixed at 0.6 for both styles and tasks. The assistant estimates uptake from public history; it is not given the actual value or the actor's private fit or original profile label. Policy-0.8 enables bounded upward adjustments in TBS only; MAB retains suppression-only personalisation. Calibration and random streams are matched within actor/repetition.</p>
<p><strong>Primary estimand:</strong> mean paired effect across the 46 evaluation actors after averaging each actor's three repetitions. MAB uses total reward points; TBS uses target attainment, with differences in percentage points. The multiplied TBS score is secondary. Units are never pooled. Better/same/worse uses the exact summed integer primary outcome differences, with no arbitrary tolerance. Profile denominators are displayed. The interaction is (F−D)−(E−C); it is not a cross-task contrast.</p>
<p><strong>Intervals:</strong> 10,000 percentile bootstrap resamples of actors within each original profile, retaining all three repetitions and conditions together and keeping profile sizes fixed. Cohort intervals use actor weighting; macro intervals give each of four profiles equal weight. These are descriptive conditional intervals for this reconstructed cohort, not population-level human confidence claims. They omit actor-fit uncertainty; the many intervals are not multiplicity adjusted. Individual-card whiskers are three-repeat ranges, not these intervals. Only three evaluation actors belong to Low-expression; those profile comparisons are exploratory.</p>
<p><strong>Limits:</strong> evaluation actors were held out from new policy development, but all actor parameters and historical profile labels come from full-data reconstruction of the original cohort. This is not independent prospective validation. TBS actor state/feedback assumptions remain provisional. Three simulated repetitions, one uptake setting and one frozen policy cannot establish generalisation to other uptake values or people. No new count-matched arm isolates frequency from personalised content/timing; no causal per-prompt benefit is estimated. Actual comprehension, language quality and human interruption cost were not measured. The task models and implementation differ, so cross-task differences cannot identify a single mechanism.</p>
<h3>Integrity and reproducibility</h3><p>The raw archive remains unchanged. This report verifies export hashes, the 86 deployed source files, all checkpoint seals and all comparison/calibration numerical trajectories; 372 fresh A controls match independent baselines. Public observer/uptake and candidate need/timing checks were reconstructed. Discrete outcomes match exactly; tiny cross-platform floating differences are accepted at 10⁻¹² tolerance (maximum observed 1.78×10⁻¹⁵). Native calibration cache hashes and recorded record/SHACL results were checked; full graph reasoning, full SHACL validation and language quality were not rerun locally. See report_audit.json for the exact scope.</p>
<p>Charts use bundled Plotly and work offline. Hover for values and use the camera button to export SVG. Numeric, HTML, CSV and JavaScript checks accompany the report; native browser visual/timing QA was not performed.</p>'''
    style='''body{font:16px/1.55 Arial,sans-serif;color:#162b3a;background:#eef3f6;margin:0}main{max-width:1250px;margin:auto;padding:28px}header,section,details{background:white;border-radius:12px;padding:24px;margin:20px 0;border:1px solid #d5dfe6}h1{font-size:34px;line-height:1.2}h2{margin-top:12px}h3{margin-top:30px}nav a{display:inline-block;margin:6px 18px 6px 0}a{color:#145a86}summary{cursor:pointer;font-size:20px;font-weight:bold}.chart,.table-wrap{overflow-x:auto;margin:22px 0}.plotly-graph-div{min-width:850px}article .plotly-graph-div{min-width:700px}article{border-top:1px solid #d5dfe6;margin-top:24px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #d5dfe6;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#eaf1f6}select{max-width:100%;padding:12px;font-size:16px}.badge{background:#e4f4eb;padding:5px 10px;border-radius:7px}p{max-width:1050px}.note{border-left:4px solid #d88625;padding:12px;background:#fff7e8}'''
    controls="""document.querySelectorAll('details').forEach(function(d){d.addEventListener('toggle',function(){if(this.open)requestAnimationFrame(()=>this.querySelectorAll('.plotly-graph-div').forEach(p=>{if(p._fullLayout)Plotly.Plots.resize(p)}))})});
document.getElementById('actor-jump').addEventListener('change',function(){if(!this.value)return;const card=document.getElementById('card-'+this.value);card.closest('details').open=true;requestAnimationFrame(()=>{card.querySelectorAll('.plotly-graph-div').forEach(p=>{if(p._fullLayout)Plotly.Plots.resize(p)});card.scrollIntoView({block:'start',behavior:'smooth'})})});"""
    downloads='<h3>Supporting files</h3><p>'+ ' · '.join('<a href="'+f+'">'+label+'</a>' for f,label in [('summary.md','Written summary'),('condition_results.csv','Condition means'),('group_contrasts.csv','Group contrasts'),('individual_contrasts.csv','Individual contrasts'),('profile_macro_averages.csv','Equal-profile means'),('rank_frequencies.csv','Rank frequencies'),('rank_cases.csv','Individual case rankings'),('score_space_profiles.csv','Score-plane group coordinates'),('score_space_individuals.csv','Score-plane individual coordinates'),('report_audit.json','Audit record'),('report_validation.json','Report validation')])+'</p>'
    html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Full-cohort MAB / TBS pilot · 19 November 2026</title><style>'+style+'</style></head><body><main><header><span class="badge">Complete · independently audited</span><h1>AI support across the full reconstructed cohort</h1><p>A, C, D, E and F · MAB and TBS · receptiveness 0.6<br>62 actors · 3 repetitions · 1,860 comparisons · completed 19 November 2026</p><nav><a href="#evaluation">Primary results</a><a href="#burden-section">Prompts & outcomes</a><a href="#individuals">All 62 actors</a><a href="#methods">Design & limits</a></nav>'+findings+'<p class="note">The held-out 46 are primary. Development 16 and full-cohort 62 views are supplementary; reconstructed actors are simulations, not new human participants.</p></header>'+''.join(main)+'<section id="burden-section"><h2>Intervention frequency and outcomes</h2>'+burden+'</section><section id="individuals"><h2>Every individual actor</h2><p>Heatmaps use common within-task scales for all actors. Each cell is a three-repetition mean effect versus A. Rows are grouped by original profile; labels indicate the development/evaluation split.</p>'+''.join(heats)+'<h3>Individual repetition profiles</h3><label for="actor-jump">Jump to actor: </label><select id="actor-jump">'+''.join(options)+'</select>'+''.join(individual_sections)+'</section><section id="methods">'+methods+'<h3>Execution record</h3>'+runtime+downloads+'</section><footer>Generated from frozen export '+data['manifest_sha256']+' · supporting summary.md, CSV tables, audit and validation records accompany this HTML.</footer></main><script>'+controls+'</script></body></html>'
    html=html.replace('<a href="#evaluation">Primary results</a>','<a href="#evaluation">Primary results</a><a href="#evaluation-rank-frequency">First through fifth</a><a href="#evaluation-score-space">MAB–TBS score paths</a>',1)
    (root/'full_cohort_report.html').write_text(html)
    figures.sort(key=lambda r:html.index('id="'+r['id']+'"'))
    write(root/'report_figures.json',dict(figures=figures,count=len(figures),plotly_version=plotly.__version__,html_sha256=sha(root/'full_cohort_report.html')))
    write(root/'report_charts.json',specs)
    print(json.dumps(dict(report=str(root/'full_cohort_report.html'),figures=len(figures),bootstrap=d['bootstrap']),indent=2))


def make_summary(data,d,audit):
    group={(r['scope'],r['profile'],r['task'],r['contrast']):r for r in d['group_contrasts']}
    outcomes={(r['scope'],r['profile'],r['task'],r['condition']):r for r in d['condition_results']}
    text=['# Full-cohort MAB/TBS pilot — completed 19 November 2026','',
          '62 reconstructed actors, receptiveness 0.6, three matched repetitions, A/C/D/E/F. All 186 packages, 1,860 comparison sessions and 372 calibration sessions completed; no failures. The primary analysis uses the 46 held-out evaluation actors. Development 16 and all 62 are supplementary.','',
          'A unassisted; C generic direct; D generic Socratic; E personalised direct; F personalised Socratic. MAB: 200 trials, total reward points. TBS: 192 trials/24 blocks, target attainment; differences in percentage points (pp). TBS multiplied score is secondary.','',
          '## Primary held-out results','',
          '| Task | Contrast | Mean paired effect | Conditional 95% interval | Better / same / worse | Mean prompt change |',
          '|---|---|---:|---|---|---:|']
    for task in ('MAB','TBS'):
        for key in CONTRASTS:
            r=group['evaluation','all',task,key]
            text.append(f"| {task} | {key} | {r['mean_effect']:+.3f} {'points' if task=='MAB' else 'pp'} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['better']} / {r['same']} / {r['worse']} | {r['mean_prompt_difference']:+.3f} |")
    text+=['','All four assistance conditions improve mean MAB reward over A. E has the highest mean. The incremental personalisation effects E−C and F−D have mixed actor-level signs and intervals spanning zero; this does not establish a reliable benefit of personalisation for every actor.','',
           'Generic direct C has the largest held-out mean TBS target-attainment gain. E attains fewer targets than C while delivering fewer prompts. D and F are near A in the pooled mean. F−D corresponds to one fewer attained target across the 46 actors × three repetitions; do not overinterpret this small net difference.','',
           '## Delivered prompts per session (held-out means)','',
           '| Condition | MAB | TBS |','|---|---:|---:|']
    for c in CONDITIONS:
        text.append(f"| {c} — {NAMES[c]} | {outcomes['evaluation','all','MAB',c]['mean_prompts']:.3f} | {outcomes['evaluation','all','TBS',c]['mean_prompts']:.3f} |")
    text+=['','## Held-out profiles: paired effects versus A','',
           '| Task | Original profile | Actors | C−A | D−A | E−A | F−A |',
           '|---|---|---:|---:|---:|---:|---:|']
    for task in ('MAB','TBS'):
        for g in PROFILES:
            vals=[group['evaluation',g,task,c+'-A'] for c in CONDITIONS[1:]]
            text.append('| '+task+' | '+g+' | '+str(vals[0]['participants'])+' | '+' | '.join(f"{r['mean_effect']:+.3f}" for r in vals)+' |')
    text+=['','MAB values are reward points; TBS values are percentage points. Original profile names describe the historical grouping, not current assistant inputs or a guarantee of benefit. In MAB, E−C is positive in three profile means but negative in TBS-specialised actors. In TBS, C exceeds E in all four profile means; E versus A is negative in the three Low-expression evaluation actors. Small cells and actor losses preclude a universal policy recommendation.','',
           'Equal-profile weighting preserves the main TBS pattern (C−A +3.962 pp; E−A +1.428 pp; E−C −2.534 pp). It changes F−D from −0.030 pp actor-weighted to +0.120 pp macro-weighted, illustrating that this near-zero contrast depends on weighting. All profile-macro contrasts and intervals are exported.']
    text+=['','## Recorded proactive activation (all 62 actors)','',
           '| Condition | TBS sessions | Qualified trials | Bonused deliveries | Actual cooldown overrides | Sessions with overrides |',
           '|---|---:|---:|---:|---:|---:|']
    for c in ('E','F'):
        rows=[r for r in data['sessions'] if r['task']=='TBS' and r['condition']==c]
        text.append('| '+c+' | '+str(len(rows))+' | '+' | '.join(str(sum(r[k] for r in rows)) for k in ('qualified_trials','bonused_deliveries','extra_deliveries'))+' | '+str(sum(r['extra_deliveries']>0 for r in rows))+' |')
    text+=['','Bonused deliveries include deliveries eligible under normal timing; cooldown overrides are the subset delivered before the base cooldown. Qualified trials need not cause a prompt. MAB has no upward adjustments. These activation counts do not identify effects versus the previous suppression-only policy, because this pilot has no such matched arm.']
    text+=['','## What can be concluded','',
           'The next decision should remain task-specific: C is the strongest pooled TBS outcome benchmark here; MAB personalisation reduces prompt counts with small, mixed incremental reward effects. Report individual losses and profile denominators rather than choosing a universal winner. The new experiment has no frequency-matched arm; personalisation contrasts combine scheduling and content, so neither per-prompt causal effectiveness nor human interruption cost is identified. The upward rule is TBS-only.','',
           '## Uncertainty and limits','',
           'Means average the three matched repetitions within each actor, then weight actors equally. Better/same/worse uses exact integer primary totals. Macro summaries give each original profile 25% weight and are exported separately. Profile sizes (development/evaluation): MAB-specialised 4/17, TBS-specialised 4/20, Dual-regime 4/6, Low-expression 4/3. Small profile cells are exploratory.','',
           'Intervals use 10,000 actor bootstrap resamples stratified by original profile, preserving the paired repetitions/conditions and group sizes. These are conditional descriptive intervals for fixed reconstructed actors, omit actor-fit uncertainty and are not adjusted for multiple comparisons. Individual chart whiskers instead show the range of three repetition effects.','',
           'The evaluation actors were held out from new policy development, but actor fits and historical profile labels use full original data. These are simulations of reconstructed people, not independent prospective human validation. TBS state/feedback assumptions are provisional. Actual simulated uptake is fixed at 0.6; the assistant estimates uptake from public history without receiving true parameters, historical profile labels or evaluator-only future outcomes. No new comprehension/language/human burden measures were collected.','',
           '## Integrity and execution','',
           f"Verified {audit['export_files_verified']:,} export-file hashes and {audit['deployed_source_files_verified']} deployed source files, 372 independent A controls, all 364,560 comparison trials and 72,912 calibration trials. {audit['candidate_model_and_timing_checks']:,} candidate public-model/timing checks passed. Exact discrete replay; maximum cross-platform floating difference {audit['cross_platform_floating_checks']['max_absolute_difference']:.3g}, tolerance 1e-12. Original analysis remains unchanged.", '',
           'Native calibration-cache hashes and recorded record/SHACL results were checked; full graph reasoning, full SHACL and language quality were not rerun locally. The HTML, charts, tables, CSVs and JavaScript have separate validation records; native browser visual/timing QA was not performed.','',
           'The final 64-worker launch lasted 16.49 hours; the first recorded launch to completion spans about 19.91 hours, including prior two-worker launches and gaps. One intermediate two-worker launch lacks a finish timestamp. Final-launch elapsed time is not total experiment wall time. Worker logs do not identify an optimal worker count or prove a hardware bottleneck.','',
           '## MAB–TBS score-plane plots','',
           'Each cohort view contains four separate plots, one for C, D, E and F. Open circles mark A and arrowheads mark the assisted endpoint. The default shows four profile-group means; use the dropdown for individual actors or both. Unchanged endpoints use a diamond. Colours identify original profile groups and hover text names the group or actor. Coordinates average the three repetitions within actors; group means then weight actors equally.','',
           'The horizontal coordinate is MAB total reward and the vertical coordinate is the multiplied TBS score (secondary), not target-attainment percentage. Arrows compare separate matched task sessions for the same actors, not a temporal within-session trajectory. Right/up means higher MAB/TBS scores respectively. No combined score or joint significance is inferred. Ranges are shared across all conditions and cohort scopes within each view, zoomed to observed scores rather than anchored at zero; lengths and angles depend on the two different units. Endpoint coordinates and changes are exported in score_space_profiles.csv and score_space_individuals.csv.','',
           '## Rank frequencies: first through fifth','',
           'Rank A/C/D/E/F within each actor by its three-repetition mean (default). Separate rankings use MAB total reward, TBS multiplied score (secondary), and TBS target attainment (primary). Dropdowns filter original profile groups and switch to matched actor × repetition cases. The latter repeat the same actors, not additional independent people.','',
           'Ties divide their occupied slots equally: two joint winners each contribute half a case to first and half to second. No arbitrary tie-break is applied. Exact score/target totals determine ties before rounding. Allocated counts may be fractional; each option sums to the case count, as does each rank across all options. These ordinal summaries do not convey effect magnitude or statistical certainty.','',
           'Held-out 46 actors, three-repetition means. Counts below are tie-adjusted allocations; strict/joint best are literal actor counts.','',
           '| Metric | Option | Best | Second | Third | Last-but-one | Last | Strict best | Joint best |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for metric,label in RANK_METRICS.items():
        for c in CONDITIONS:
            rows=sorted((r for r in d['rank_frequencies'] if (r['scope'],r['profile'],r['unit'],r['metric'],r['condition'])==('evaluation','all','actor_mean',metric,c)),key=lambda r:r['rank'])
            cases=[r for r in d['rank_cases'] if (r['split'],r['unit'],r['metric'],r['condition'])==('evaluation','actor_mean',metric,c)]
            strict=sum(r['rank_start']==1 and r['tie_size']==1 for r in cases);joint=sum(r['rank_start']==1 and r['tie_size']>1 for r in cases)
            text.append('| '+label+' | '+c+' | '+' | '.join(f"{r['allocated_cases']:.2f}" for r in rows)+f' | {strict} | {joint} |')
    text+=['','## Files','',
           '- full_cohort_report.html — offline interactive report; SVG chart export.',
           '- condition_results.csv, group_contrasts.csv, individual_contrasts.csv — all scopes, profiles and nine predefined contrasts.',
           '- profile_macro_averages.csv — separate equal-profile summaries.',
           '- score_space_profiles.csv, score_space_individuals.csv — A and assisted MAB/TBS score coordinates, paired by profile or actor.',
           '- rank_frequencies.csv, rank_cases.csv — tie-aware rank distributions and exact per-case rank intervals for both case units and all metrics.',
           '- actor_conditions.csv, actors.csv, session_results.csv, job_runtime.csv — derived actor, session and runtime tables.',
           '- report_audit.json, report_validation.json, report_javascript_validation.json — verification scope and results.',
           '- report_data.json, report_derived.json, report_charts.json, report_figures.json — machine-readable sources/specifications.',
           '- source_*.json and provenance/ — frozen run metadata and report reproduction code. Raw compressed checkpoints remain in the original results archive.','']
    return '\n'.join(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True);args=parser.parse_args();build(args.directory)
