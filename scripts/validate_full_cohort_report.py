#!/usr/bin/env python3
"""Independent arithmetic, bootstrap, chart, table and CSV checks for the report."""
import argparse
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
from plotly.colors import sample_colorscale
from audit_tbs_vm_report import read, write, sha, check
from validate_observed_mab_report import Page

PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
CS=('A','C','D','E','F');TASKS=('MAB','TBS');SCOPES=('evaluation','development','all')
CONTRASTS={'C-A':('C','A'),'D-A':('D','A'),'E-A':('E','A'),'F-A':('F','A'),
           'E-C':('E','C'),'F-D':('F','D'),'D-C':('D','C'),'F-E':('F','E'),'interaction':None}
NAMES={'A':'Unassisted','C':'Generic direct','D':'Generic Socratic','E':'Personalised direct','F':'Personalised Socratic'}
COLORS={'A':'#687782','C':'#0072B2','D':'#D55E00','E':'#009E73','F':'#A34892'}
PROFILE_COLORS=dict(zip(PROFILES,('#0072B2','#D55E00','#009E73','#A34892')))
UNITS={'MAB':'Reward points','TBS':'Target attainment (%)'}
DELTAS={'MAB':'Δ reward points','TBS':'Δ target attainment (percentage points)'}
RANK_LABELS=('Best (1st)','Second best (2nd)','Third best (3rd)','Last-but-one (4th)','Last (5th)')
RANK_COLORS=('#93d6af','#bfdeea','#e4e9ee','#f7cf92','#efafb2')
RANK_METRICS={'MAB_reward':'MAB · total reward','TBS_score':'TBS · multiplied score (secondary)','TBS_targets':'TBS · target attainment (primary)'}
RANK_UNITS={'actor_mean':'Actor means (three repetitions)','matched_repeat':'Matched actor × repetition cases'}


def close(x,y):return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-9)
def same(x,y):return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
def sign(vals):return dict(better=sum(v>0 for v in vals),same=sum(v==0 for v in vals),worse=sum(v<0 for v in vals))


def validate(root):
    root=Path(root).resolve();data=read(root/'report_data.json');audit=read(root/'report_audit.json')
    check(audit['verified'] and sha(root/'report_data.json')==audit['report_data_sha256'],'Audited data changed')
    check(sha(root/'source_analysis.json')==audit['source_analysis_sha256'],'Frozen source analysis changed')
    actors=sorted(data['actors'],key=lambda a:(PROFILES.index(a['original_profile']),a['id']))
    ids=[a['id'] for a in actors];membership={a['id']:a['original_profile'] for a in actors};splits={a['id']:a['provenance']['split'] for a in actors}
    index={(r['participant'],r['repeat'],r['task'],r['condition']):r for r in data['sessions']}
    check(set(index)=={(p,r,t,c) for p in ids for r in range(3) for t in TASKS for c in CS} and len(index)==1860,'Session grid differs')
    actor={};individual={};condition={};group={};macro={};people={};boots={}
    for p in ids:
        for task in TASKS:
            scale=1 if task=='MAB' else 100/24
            for c in CS:
                chosen=[index[p,r,task,c] for r in range(3)]
                actor[p,task,c]=dict(participant=p,profile=membership[p],split=splits[p],task=task,condition=c,
                    mean_primary=scale*sum(v['primary_total'] for v in chosen)/3,
                    mean_score=mean(v['score'] for v in chosen),mean_prompts=mean(v['interventions'] for v in chosen),
                    mean_omissions=mean(v['omissions'] for v in chosen),mean_extras=mean(v['extra_deliveries'] for v in chosen),
                    mean_bonused=mean(v['bonused_deliveries'] for v in chosen))
            for key,pair in CONTRASTS.items():
                def contrast(repeat,field):
                    if pair:return index[p,repeat,task,pair[0]][field]-index[p,repeat,task,pair[1]][field]
                    return index[p,repeat,task,'F'][field]-index[p,repeat,task,'D'][field]-index[p,repeat,task,'E'][field]+index[p,repeat,task,'C'][field]
                raw=[contrast(r,'primary_total') for r in range(3)]
                individual[p,task,key]=dict(participant=p,profile=membership[p],split=splits[p],task=task,contrast=key,
                    net_primary_total=sum(raw),mean_effect=scale*sum(raw)/3,repetition_effects=[scale*v for v in raw],
                    mean_score_difference=sum(contrast(r,'score') for r in range(3))/3,
                    mean_prompt_difference=sum(contrast(r,'interventions') for r in range(3))/3)
    for scope in SCOPES:
        people[scope]={g:[p for p in ids if membership[p]==g and (scope=='all' or splits[p]==scope)] for g in PROFILES}
        people[scope]['all']=[p for p in ids if scope=='all' or splits[p]==scope]
        for g in PROFILES:
            seed=int.from_bytes(hashlib.sha256(('20261119:'+scope+':'+g).encode()).digest()[:8],'big')
            boots[scope,g]=np.random.default_rng(seed).integers(len(people[scope][g]),size=(10000,len(people[scope][g])))
        def interval(profile,values,macro_weight=False):
            groups=PROFILES if profile=='all' else (profile,)
            resampled=[]
            for g in groups:
                arr=np.asarray([values[p] for p in people[scope][g]])
                # Sum resampled columns explicitly: independent of renderer's mean/average expression.
                resampled.append(arr[boots[scope,g]].sum(axis=1)/len(arr))
            n=[1 if macro_weight else len(people[scope][g]) for g in groups]
            draws=sum(w*v for w,v in zip(n,resampled))/sum(n)
            return tuple(float(v) for v in np.percentile(draws,[2.5,97.5]))
        for g in (*PROFILES,'all'):
            chosen=people[scope][g];n=len(chosen)
            for task in TASKS:
                scale=1 if task=='MAB' else 100/24
                for c in CS:
                    values=[actor[p,task,c] for p in chosen]
                    gains=[individual[p,task,c+'-A']['net_primary_total'] if c!='A' else 0 for p in chosen]
                    lo,hi=interval(g,{p:actor[p,task,c]['mean_primary'] for p in people[scope]['all']})
                    condition[scope,g,task,c]=dict(scope=scope,profile=g,task=task,condition=c,participants=n,
                        mean_primary=mean(v['mean_primary'] for v in values),mean_gain=scale*sum(gains)/(3*n),
                        ci_low=lo,ci_high=hi,**sign(gains),
                        **{f:mean(v[f] for v in values) for f in ('mean_score','mean_prompts','mean_omissions','mean_extras','mean_bonused')})
                for key in CONTRASTS:
                    values=[individual[p,task,key] for p in chosen];nets=[v['net_primary_total'] for v in values]
                    population={p:individual[p,task,key]['mean_effect'] for p in people[scope]['all']}
                    lo,hi=interval(g,population)
                    group[scope,g,task,key]=dict(scope=scope,profile=g,task=task,contrast=key,participants=n,
                        mean_effect=scale*sum(nets)/(3*n),net_primary_total=sum(nets),ci_low=lo,ci_high=hi,**sign(nets),
                        mean_score_difference=mean(v['mean_score_difference'] for v in values),
                        mean_prompt_difference=mean(v['mean_prompt_difference'] for v in values))
                    if g=='all':
                        ml,mh=interval(g,population,True)
                        macro[scope,task,key]=dict(scope=scope,task=task,contrast=key,participants=n,profiles=4,
                            weighting='Equal original-profile weight (1/4)',
                            mean_effect=mean(scale*sum(individual[p,task,key]['net_primary_total'] for p in people[scope][g2])/(3*len(people[scope][g2])) for g2 in PROFILES),ci_low=ml,ci_high=mh)
    plane_actors={};plane_groups={};plane_ranges={}
    for p in ids:
        for c in CS[1:]:
            x0=mean(index[p,r,'MAB','A']['score'] for r in range(3));y0=mean(index[p,r,'TBS','A']['score'] for r in range(3))
            x1=mean(index[p,r,'MAB',c]['score'] for r in range(3));y1=mean(index[p,r,'TBS',c]['score'] for r in range(3))
            plane_actors[p,c]=dict(participant=p,profile=membership[p],split=splits[p],condition=c,
                mab_A=x0,tbs_A=y0,mab_assisted=x1,tbs_assisted=y1,delta_mab=x1-x0,delta_tbs=y1-y0)
    for scope in SCOPES:
        for g in PROFILES:
            for c in CS[1:]:
                selected=people[scope][g]
                coords={f:mean(plane_actors[p,c][f] for p in selected) for f in ('mab_A','tbs_A','mab_assisted','tbs_assisted')}
                plane_groups[scope,g,c]=dict(scope=scope,profile=g,condition=c,participants=len(selected),**coords,
                    delta_mab=coords['mab_assisted']-coords['mab_A'],delta_tbs=coords['tbs_assisted']-coords['tbs_A'])
    for level,rows in (('groups',plane_groups.values()),('individuals',plane_actors.values())):
        plane_ranges[level]={}
        for axis,start,end in (('x','mab_A','mab_assisted'),('y','tbs_A','tbs_assisted')):
            vals=[r[k] for r in rows for k in (start,end)];lo=min(vals);hi=max(vals);padding=max((hi-lo)/10,1)
            plane_ranges[level][axis]=[lo-padding,hi+padding]

    rank_cases={};rank_frequencies={}
    for p in ids:
        for unit in RANK_UNITS:
            for repeat in ([-1] if unit=='actor_mean' else [0,1,2]):
                repeats=[0,1,2] if repeat==-1 else [repeat]
                for metric in RANK_METRICS:
                    task='MAB' if metric=='MAB_reward' else 'TBS'
                    field={'MAB_reward':'primary_total','TBS_score':'score','TBS_targets':'targets_attained'}[metric]
                    scale=Fraction(25,6) if metric=='TBS_targets' else Fraction(1)
                    scores={c:scale*sum(Fraction(str(index[p,r,task,c][field])) for r in repeats)/len(repeats) for c in CS}
                    position=1
                    for score in sorted(set(scores.values()),reverse=True):
                        tied=[c for c in CS if scores[c]==score]
                        for c in tied:
                            rank_cases[p,unit,repeat,metric,c]=dict(participant=p,profile=membership[p],split=splits[p],unit=unit,repeat=repeat,metric=metric,condition=c,
                                value=float(score),value_numerator=score.numerator,value_denominator=score.denominator,
                                rank_start=position,rank_end=position+len(tied)-1,tie_size=len(tied))
                        position+=len(tied)
                    check(position==6,'Rank slots incomplete')
    for scope in SCOPES:
        for profile in ('all',*PROFILES):
            selected=set(people[scope][profile])
            for unit in RANK_UNITS:
                for metric in RANK_METRICS:
                    for c in CS:
                        cases=[r for r in rank_cases.values() if r['participant'] in selected and r['unit']==unit and r['metric']==metric and r['condition']==c]
                        mass=Fraction()
                        for rank in range(1,6):
                            matches=[r for r in cases if rank in range(r['rank_start'],r['rank_end']+1)]
                            contributions=[Fraction(1,r['tie_size']) for r in matches];allocated=sum(contributions,Fraction());mass+=allocated
                            strict=sum(r['tie_size']==1 for r in matches);tied=sum(r['tie_size']>1 for r in matches)
                            rank_frequencies[scope,profile,unit,metric,c,rank]=dict(scope=scope,profile=profile,unit=unit,metric=metric,condition=c,rank=rank,
                                participants=len(selected),cases=len(cases),allocated_cases=float(allocated),percentage=float(allocated*100/len(cases)),
                                allocation_numerator=allocated.numerator,allocation_denominator=allocated.denominator,
                                strict_cases=strict,tied_contributing_cases=tied,tied_allocation=float(allocated-strict))
                        check(mass==len(cases),'Tie allocation does not conserve cases per option')
                    for rank in range(1,6):
                        rows=[rank_frequencies[scope,profile,unit,metric,c,rank] for c in CS]
                        check(sum(Fraction(r['allocation_numerator'],r['allocation_denominator']) for r in rows)==rows[0]['cases'],'Tie allocation does not conserve cases per rank')

    def compare(actual,expected,label):
        for k,v in expected.items():
            if isinstance(v,list):check(same(actual[k],v),label+' / '+k)
            elif isinstance(v,(int,float)):check(close(actual[k],v),label+' / '+k)
            else:check(actual[k]==v,label+' / '+k)
    derived=read(root/'report_derived.json')
    mappings=[('actor_conditions',actor,('participant','task','condition')),
              ('individual_contrasts',individual,('participant','task','contrast')),
              ('condition_results',condition,('scope','profile','task','condition')),
              ('group_contrasts',group,('scope','profile','task','contrast')),
              ('profile_macro_averages',macro,('scope','task','contrast')),
              ('score_space_individuals',plane_actors,('participant','condition')),
              ('score_space_profiles',plane_groups,('scope','profile','condition')),
              ('rank_cases',rank_cases,('participant','unit','repeat','metric','condition')),
              ('rank_frequencies',rank_frequencies,('scope','profile','unit','metric','condition','rank'))]
    for level in plane_ranges:
        for axis in ('x','y'):check(same(derived['score_space_ranges'][level][axis],plane_ranges[level][axis]),'Score-plane common ranges differ')
    csv_rows=0
    for name,expected,keys in mappings:
        actual={tuple(r[k] for k in keys):r for r in derived[name]}
        check(set(actual)==set(expected) and len(actual)==len(derived[name]),'Derived key grid: '+name)
        for k,row in expected.items():compare(actual[k],row,'Derived '+name)
        with (root/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==len(expected),'CSV size: '+name)
        seen=set()
        for row in rows:
            k=tuple(int(row[f]) if f in ('repeat','rank') else row[f] for f in keys);check(k not in seen,'Duplicate CSV row');seen.add(k)
            target=expected[k];typed={f:json.loads(row[f]) if isinstance(v,list) else float(row[f]) if isinstance(v,(int,float)) else row[f] for f,v in target.items()}
            compare(typed,target,'CSV '+name)
        csv_rows+=len(rows)
    for name,expected,keys in [('session_results',data['sessions'],('participant','repeat','task','condition')),
                               ('job_runtime',data['jobs'],('case',)),
                               ('actors',[dict(participant=a['id'],profile=a['original_profile'],split=splits[a['id']],parameter_role=a['provenance']['parameter_role']) for a in actors],('participant',))]:
        with (root/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==len(expected),'CSV row count: '+name)
        for actual,target in zip(rows,expected):
            for k,v in target.items():
                if isinstance(v,(list,dict)):check(json.loads(actual[k])==v,'CSV structured field: '+name)
                elif v is None:check(actual[k]=='','CSV missing field: '+name)
                elif isinstance(v,(int,float)):check(close(float(actual[k]),v),'CSV numeric field: '+name)
                else:check(actual[k]==v,'CSV text field: '+name)
        csv_rows+=len(rows)
    html=(root/'full_cohort_report.html').read_text();page=Page();page.feed(html)
    metadata=read(root/'report_figures.json');meta=metadata['figures'];specs=read(root/'report_charts.json')
    check(metadata['html_sha256']==sha(root/'full_cohort_report.html'),'HTML integrity hash')
    check(len(meta)==len(page.plot_divs)==114 and page.plot_divs==[m['id'] for m in meta],'Chart count/order')
    check({(m['scope'],m['condition']) for m in meta if m['kind']=='score-plane'}=={(s,c) for s in SCOPES for c in CS[1:]},'Score-plane grid incomplete')
    check({(m['scope'],m['metric']) for m in meta if m['kind']=='rank-frequency'}=={(s,m) for s in SCOPES for m in RANK_METRICS},'Rank-frequency grid incomplete')
    check(len(page.ids)==len(set(page.ids)) and not page.dependencies,'Duplicate identifiers/external dependencies')
    check(set(page.options)=={'',*ids} and len(page.options)==63 and all('card-'+p in page.ids for p in ids),'Actor navigation incomplete')
    decoder=json.JSONDecoder();plots={}
    for item in meta:
        matches=list(re.finditer(r'Plotly\.newPlot\(\s*'+re.escape(json.dumps(item['id']))+r'\s*,\s*',html))
        check(len(matches)==1,'Chart invocation missing/duplicated')
        traces,end=decoder.raw_decode(html[matches[0].end():]);rest=html[matches[0].end()+end:].lstrip();check(rest.startswith(','),'Layout parse')
        layout,_=decoder.raw_decode(rest[1:].lstrip())
        check(traces==specs[item['id']]['data'] and layout==specs[item['id']]['layout'],'HTML/spec divergence')
        plots[item['id']]=traces,layout
    def errorbars(trace,rows,field,axis):
        e=trace['error_'+axis]
        check(e['symmetric'] is False and same(e['array'],[max(0,r['ci_high']-r[field]) for r in rows]) and same(e['arrayminus'],[max(0,r[field]-r['ci_low']) for r in rows]),'Bootstrap whiskers differ')
    points=cells=plane_paths=rank_states=0;minimum=100.;heat_limits={}
    for item in meta:
        traces,layout=plots[item['id']];kind=item['kind'];scope=item.get('scope');task=item.get('task')
        if kind in ('absolute','gain','prompts','signs'):
            check(len(traces)==(6 if kind=='signs' else 2),'Facet trace count')
            for col,t in enumerate(TASKS):
                if kind=='signs':
                    for j,label in enumerate(('better','same','worse')):
                        tr=traces[col*3+j];vals=[condition[scope,'all',t,c][label] for c in CS[1:]]
                        check(tr['x']==list(CS[1:]) and same(tr['y'],vals) and tr['name']==label,'Exact actor signs differ');points+=4
                    check(layout['barmode']=='stack','Signs not stacked')
                else:
                    tr=traces[col];field={'absolute':'mean_primary','gain':'mean_effect','prompts':'mean_prompts'}[kind]
                    vals=[condition[scope,'all',t,c] if kind!='gain' else group[scope,'all',t,c+'-A'] if c!='A' else dict(mean_effect=0,ci_low=0,ci_high=0) for c in CS]
                    check(tr['x']==list(CS) and same(tr['y'],[r[field] for r in vals]),'Condition chart differs')
                    check(tr['marker']['color']==[COLORS[c] for c in CS],'Condition colors differ')
                    if kind!='prompts':errorbars(tr,vals,field,'y')
                    axis='yaxis' if col==0 else 'yaxis2';unit=UNITS[t] if kind=='absolute' else DELTAS[t] if kind=='gain' else 'Mean delivered prompts'
                    check(layout[axis]['title']['text']==unit,'Outcome units differ');points+=5
        elif kind in ('profile-heat','score-heat','individual-heat'):
            tr=traces[0];check(len(traces)==1 and tr['type']=='heatmap' and tr['x']==list(CS[1:]),'Heatmap structure')
            if kind=='individual-heat':
                vals=[[individual[p,task,c+'-A']['mean_effect'] for c in CS[1:]] for p in ids]
                labels=[p.replace('reconstructed_','')+' · '+splits[p] for p in ids]
                limit=max(abs(v) for row in vals for v in row)
            else:
                field='mean_score_difference' if kind=='score-heat' else 'mean_effect'
                vals=[[group[scope,g,task,c+'-A'][field] for c in CS[1:]] for g in PROFILES]
                labels=[g+f' (n={len(people[scope][g])})' for g in PROFILES]
                limit=max(abs(r[field]) for r in group.values() if r['task']==task and r['profile']!='all' and r['contrast'] in ('C-A','D-A','E-A','F-A'))
                key=(kind,task);heat_limits.setdefault(key,tr['zmax']);check(close(heat_limits[key],tr['zmax']),'Inconsistent scales between cohorts')
            check(len(vals)==len(tr['z']) and all(same(a,b) for a,b in zip(tr['z'],vals)),'Heatmap values differ')
            check(tr['y']==labels and layout['yaxis']['autorange']=='reversed','Heatmap row order differs')
            unit='Δ TBS score points' if kind=='score-heat' else DELTAS[task]
            check(tr['colorbar']['title']['text']==unit and tr['zmid']==0 and close(tr['zmax'],limit) and close(tr['zmin'],-limit),'Heatmap bounds/units')
            check(len(layout['annotations'])==len(vals)*4,'Heatmap labels missing')
            for j,row in enumerate(vals):
                for k,value in enumerate(row):
                    ann=layout['annotations'][j*4+k]
                    check(ann['text']==f'{value:+.2f}' and ann['x']==CS[k+1] and ann['y']==labels[j],'Heatmap numeric label differs')
                    rgb=sample_colorscale('RdBu',[(value/limit+1)/2])[0]
                    ch=[float(v)/255 for v in rgb.strip('rgb()').split(',')]
                    lum=sum((v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)*w for v,w in zip(ch,(.2126,.7152,.0722)))
                    fg=1 if ann['font']['color']=='#ffffff' else 0;ratio=(max(fg,lum)+.05)/(min(fg,lum)+.05)
                    check(ratio>=4.5,'Heatmap label contrast below 4.5');minimum=min(minimum,ratio)
                    if kind=='profile-heat':
                        r=group[scope,PROFILES[j],task,CS[k+1]+'-A']
                        expected=f"95% interval [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]<br>Better/same/worse: {r['better']}/{r['same']}/{r['worse']}<br>Mean prompt change: {r['mean_prompt_difference']:+.2f}"
                        check(tr['customdata'][j][k]==expected,'Heatmap hover differs')
                    cells+=1
        elif kind=='rank-frequency':
            metric=item['metric'];check(len(traces)==5 and layout['barmode']=='stack','Rank chart structure differs')
            check(layout['xaxis']['range']==[0,100] and layout['yaxis']['autorange']=='reversed','Rank chart scales/order differ')
            check(layout['legend']['itemclick'] is False and layout['legend']['itemdoubleclick'] is False,'Rank chart legend must preserve all ranks')
            def rank_state(profile,unit):
                xs=[];cs=[];texts=[]
                for rank in range(1,6):
                    rows=[rank_frequencies[scope,profile,unit,metric,c,rank] for c in CS]
                    xs.append([r['percentage'] for r in rows]);cs.append([[r[k] for k in ('allocated_cases','percentage','strict_cases','tied_contributing_cases','tied_allocation','cases','participants')] for r in rows])
                    texts.append([f"{r['allocated_cases']:.2f}".rstrip('0').rstrip('.') if r['allocated_cases'] else '' for r in rows])
                cases=rows[0]['cases'];title=f'Rank frequencies · {RANK_METRICS[metric]}<br><sup>'+{'evaluation':'Held-out evaluation · 46 actors','development':'Development · 16 actors','all':'Full cohort · 62 actors'}[scope]+f' · {profile} · {RANK_UNITS[unit]} · {cases} cases</sup>'
                return dict(x=xs,customdata=cs,text=texts),{'title.text':title}
            expected,relayout=rank_state('all','actor_mean')
            check(layout['title']['text']==relayout['title.text'],'Rank chart case denominator/title differs')
            for i,tr in enumerate(traces):
                check(tr['name']==RANK_LABELS[i] and tr['marker']['color']==RANK_COLORS[i] and tr['orientation']=='h','Rank chart position legend differs')
                check(tr['y']==[c+' · '+NAMES[c] for c in CS] and same(tr['x'],expected['x'][i]),'Rank-frequency chart values differ')
                check(tr['text']==expected['text'][i] and all(same(a,b) for a,b in zip(tr['customdata'],expected['customdata'][i])),'Rank-frequency chart counts/ties differ');points+=5
            menu=layout['updatemenus'][0];check(menu['active']==0 and len(menu['buttons'])==10,'Rank-frequency dropdown states missing')
            for button,(unit,profile) in zip(menu['buttons'],[(u,p) for u in RANK_UNITS for p in ('all',*PROFILES)]):
                expected,relayout=rank_state(profile,unit)
                label=('All profiles' if profile=='all' else profile)+' · '+('Actor means' if unit=='actor_mean' else 'Matched repetitions')
                check(button['label']==label and button['method']=='update' and button['args'][1]==relayout,'Rank-frequency dropdown labels/cases differ')
                actual=button['args'][0]
                check(set(actual)=={'x','customdata','text'} and all(same(a,b) for a,b in zip(actual['x'],expected['x'])),'Rank-frequency dropdown values differ')
                check(actual['text']==expected['text'] and all(all(same(a,b) for a,b in zip(ar,br)) for ar,br in zip(actual['customdata'],expected['customdata'])),'Rank-frequency dropdown counts/ties differ');rank_states+=1
        elif kind=='score-plane':
            c=item['condition'];selected=people[scope]['all'];rows=[plane_groups[scope,g,c] for g in PROFILES]+[plane_actors[p,c] for p in selected]
            check(len(traces)==len(rows),'Score-plane actor/group coverage differs')
            first=set();individual_legend=[]
            for i,(tr,r) in enumerate(zip(traces,rows)):
                is_group=i<4;g=r['profile'];identifier=g if is_group else r['participant'];level='groups' if is_group else 'individuals';n=len(people[scope][g])
                if not is_group:individual_legend.append(g not in first);first.add(g)
                check(same(tr['x'],[r['mab_A'],r['mab_assisted']]) and same(tr['y'],[r['tbs_A'],r['tbs_assisted']]),'Score-plane coordinates differ')
                check(tr['meta']==dict(level=level,identifier=identifier,profile=g) and tr['legendgroup']==g and tr['name']==f'{g} (n={n})','Score-plane identities differ')
                details=[identifier,g,'group mean' if is_group else r['split'],n if is_group else 1,r['delta_mab'],r['delta_tbs']]
                for detail in tr['customdata']:
                    check(detail[:4]==details[:4] and same(detail[4:],details[4:]),'Score-plane hover values differ')
                unchanged=r['mab_A']==r['mab_assisted'] and r['tbs_A']==r['tbs_assisted']
                check(tr['marker']['symbol']==['circle-open','diamond' if unchanged else 'arrow'] and tr['marker']['angleref']=='previous','Score-plane arrow direction/endpoint differs')
                check(tr['text']==['A · '+NAMES['A'],c+' · '+NAMES[c]] and tr['visible']==is_group and tr['showlegend']==is_group,'Score-plane baseline/assisted labels or initial view differ')
                check(tr['line']['color']==tr['marker']['color']==PROFILE_COLORS[g] and tr['mode']=='lines+markers','Score-plane colour or line encoding differs')
                points+=2;plane_paths+=1
            check(layout['xaxis']['title']['text']=='MAB mean total reward (points)' and layout['yaxis']['title']['text']=='TBS mean multiplied score (points; secondary)','Score-plane units differ')
            for axis in ('x','y'):check(same(layout[axis+'axis']['range'],plane_ranges['groups'][axis]) and layout[axis+'axis']['autorange'] is False,'Score-plane default ranges differ')
            check(layout['legend']['itemclick'] is False and layout['legend']['itemdoubleclick'] is False,'Score-plane legend must preserve selected view')
            menu=layout['updatemenus'][0];check(menu['active']==0 and len(menu['buttons'])==3,'Score-plane views missing')
            for button,(label,mode) in zip(menu['buttons'],(('Profile-group means','groups'),('Individual actors','individuals'),('Both','both'))):
                visible=[mode!='individuals']*4+[mode!='groups']*len(selected)
                legend=[mode!='individuals']*4+[v and mode=='individuals' for v in individual_legend]
                ranges=plane_ranges['groups' if mode=='groups' else 'individuals']
                check(button['label']==label and button['method']=='update' and button['args'][0]==dict(visible=visible,showlegend=legend),'Score-plane dropdown visibility differs')
                check(set(button['args'][1])=={'xaxis.range','yaxis.range'} and same(button['args'][1]['xaxis.range'],ranges['x']) and same(button['args'][1]['yaxis.range'],ranges['y']),'Score-plane dropdown ranges differ')
        elif kind=='contrast-forest':
            tr=traces[0];vals=[group[scope,'all',task,k] for k in CONTRASTS]
            check(tr['y']==list(CONTRASTS) and same(tr['x'],[r['mean_effect'] for r in vals]),'Contrast forest differs')
            check(layout['xaxis']['title']['text']==DELTAS[task],'Contrast units differ');errorbars(tr,vals,'mean_effect','x');points+=9
            check(tr['customdata']==[[r['better'],r['same'],r['worse']] for r in vals],'Contrast hover signs differ')
        elif kind=='individual-trend':
            p=item['participant'];check(len(traces)==2 and item['profile']==membership[p] and item['split']==splits[p],'Actor identity/facets differ')
            for col,t in enumerate(TASKS):
                tr=traces[col];vals=[individual[p,t,c+'-A'] for c in CS[1:]]
                check(tr['x']==list(CS[1:]) and same(tr['y'],[r['mean_effect'] for r in vals]),'Actor mean differs')
                check(all(same(a,r['repetition_effects']) for a,r in zip(tr['customdata'],vals)),'Actor repetition hover differs')
                e=tr['error_y'];check(e['symmetric'] is False and same(e['array'],[max(r['repetition_effects'])-r['mean_effect'] for r in vals]) and same(e['arrayminus'],[r['mean_effect']-min(r['repetition_effects']) for r in vals]),'Actor repeat ranges differ')
                axis='yaxis' if col==0 else 'yaxis2';check(layout[axis]['title']['text']==DELTAS[t],'Actor units differ');points+=4
        elif kind=='burden-scatter':
            check(len(traces)==16,'Burden scatter trace count')
            for tr,(task,c,split) in zip(traces,[(t,c,s) for t in TASKS for c in CS[1:] for s in ('evaluation','development')]):
                chosen=[p for p in ids if splits[p]==split]
                check(same(tr['x'],[actor[p,task,c]['mean_prompts'] for p in chosen]) and same(tr['y'],[individual[p,task,c+'-A']['mean_effect'] for p in chosen]),'Burden scatter differs')
                check(tr['text']==[p.replace('reconstructed_','')+' · '+membership[p] for p in chosen],'Burden identity differs')
                check(tr['marker']['symbol']==('circle' if split=='evaluation' else 'circle-open'),'Split symbols differ');points+=len(chosen)
        elif kind=='runtime':check(same(traces[0]['x'],[r['elapsed_seconds']/3600 for r in data['jobs']]),'Runtime chart differs')
        else:raise ValueError('Unhandled chart: '+kind)
    table_rows=0
    for scope in SCOPES:
        rows=page.tables[scope+'-means'];check(len(rows)==6,'Condition table length')
        for row,c in zip(rows[1:],CS):
            m=condition[scope,'all','MAB',c];t=condition[scope,'all','TBS',c]
            check(row==[c+' · '+NAMES[c],f"{m['mean_primary']:.2f}",f"{m['mean_gain']:+.3f}",f"{m['mean_prompts']:.2f}",f"{t['mean_primary']:.3f}",f"{t['mean_gain']:+.3f}",f"{t['mean_prompts']:.2f}"],'Rendered condition table differs');table_rows+=1
        rows=page.tables[scope+'-macro'];check(len(rows)==9,'Macro table length')
        for row,(task,c) in zip(rows[1:],[(t,c) for t in TASKS for c in CS[1:]]):
            a=group[scope,'all',task,c+'-A'];m=macro[scope,task,c+'-A']
            check(row==[task,c+'−A',f"{a['mean_effect']:+.3f}",f"{m['mean_effect']:+.3f}",f"[{m['ci_low']:+.3f}, {m['ci_high']:+.3f}]"],'Rendered macro table differs');table_rows+=1
    rows=page.tables['activation'];check(len(rows)==5,'Activation table length')
    for row,(task,c) in zip(rows[1:],[(t,c) for t in TASKS for c in ('E','F')]):
        vals=[r for r in data['sessions'] if r['task']==task and r['condition']==c]
        expected=[task,c,str(len(vals)),str(sum(r['qualified_trials'] for r in vals)),str(sum(r['bonused_deliveries'] for r in vals)),str(sum(r['extra_deliveries'] for r in vals)),str(sum(r['extra_deliveries']>0 for r in vals))]
        check(row==expected,'Rendered activation table differs');table_rows+=1
    written=(root/'summary.md').read_text();rank_summary_rows=[]
    for metric,label in RANK_METRICS.items():
        for c in CS:
            vals=[rank_frequencies['evaluation','all','actor_mean',metric,c,r]['allocated_cases'] for r in range(1,6)]
            cases=[r for r in rank_cases.values() if r['split']=='evaluation' and r['unit']=='actor_mean' and r['metric']==metric and r['condition']==c]
            strict=sum(r['rank_start']==1 and r['tie_size']==1 for r in cases);joint=sum(r['rank_start']==1 and r['tie_size']>1 for r in cases)
            rank_summary_rows.append('| '+label+' | '+c+' | '+' | '.join(f'{v:.2f}' for v in vals)+f' | {strict} | {joint} |')
    check(all(line in written.splitlines() for line in rank_summary_rows),'Written rank summary counts differ')
    check('not independent prospective validation' in html and 'not a confidence interval' in html and 'not multiplicity adjusted' in html,'Interpretation limits missing')
    check('full-data reconstruction' in html and 'TBS-only' in html and 'no new count-matched arm' in html.lower(),'Method descriptions missing')
    check(all(s+'-score-space' in page.ids for s in SCOPES) and 'secondary TBS outcome' in html and 'not a temporal path' in html and 'rather than anchored at zero' in html,'Score-plane explanation missing')
    check(all(s+'-rank-frequency' in page.ids for s in SCOPES) and 'Ties share their occupied rank slots equally.' in html and 'not additional independent people' in html,'Rank-frequency methods missing')
    # Explicit zero must survive floating arithmetic in profile contrasts.
    check(group['evaluation','Low-expression','TBS','F-D']['mean_effect']==0,'Exact zero lost')
    result=dict(verified=True,validated_at_utc=datetime.now(timezone.utc).isoformat(),report_sha256=sha(root/'full_cohort_report.html'),
        figures_checked=len(meta),heatmap_cells_checked=cells,trace_points_checked=points,rendered_table_rows_checked=table_rows,
        csv_rows_checked=csv_rows,group_contrasts_checked=len(group),macro_averages_checked=len(macro),score_plane_paths_checked=plane_paths,
        rank_cases_checked=len(rank_cases),rank_frequency_rows_checked=len(rank_frequencies),rank_dropdown_states_checked=rank_states,
        written_rank_summary_rows_checked=len(rank_summary_rows),
        independent_bootstrap_draws_per_scope_profile=10000,minimum_heatmap_label_contrast=minimum,external_dependencies=0,
        scope='Independent session arithmetic, exact integer signs, stratified actor bootstrap, every embedded chart/CSV/rendered table, labels/units/scales/heat-label contrast and actor navigation. Not native browser visual/timing QA.')
    write(root/'report_validation.json',result);print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True);validate(parser.parse_args().directory)
