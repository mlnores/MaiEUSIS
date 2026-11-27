#!/usr/bin/env python3
"""Independently check every chart and CSV against audited session observations."""
import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
from audit_tbs_vm_report import read,write,sha,check
from validate_observed_mab_report import Page

RHO=(.25,.5,.75);ARMS=('reference','bounded','dose_matched');CS=('C','E','D','F')
PROFILES=('MAB-specialised','TBS-specialised','Dual-regime','Low-expression')
MAP={'increase_E':(('bounded','E'),('reference','E')),'increase_F':(('bounded','F'),('reference','F')),
     'dose_E':(('bounded','E'),('dose_matched','C')),'dose_F':(('bounded','F'),('dose_matched','D'))}
NAMES={'E':'Personalised direct','F':'Personalised Socratic','C':'Generic direct','D':'Generic Socratic'}


def close(x,y):return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-9)

def same(x,y):return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))


def validate(root):
    root=Path(root).resolve();data=read(root/'report_data.json');audit=read(root/'report_audit.json')
    check(audit['verified'] and sha(root/'report_data.json')==audit['report_data_sha256'],'Audited report data changed')
    check(sha(root/'source_analysis.json')==audit['source_analysis_sha256'],'Source analysis changed')
    index={(r['participant'],r['repeat'],r['receptiveness'],r['arm'],r['condition']):r for r in data['sessions']}
    membership={a['id']:a['original_profile'] for a in data['actors']}
    people={g:[p for p in membership if membership[p]==g] for g in PROFILES};people['all']=list(membership)
    ordered=[p for g in PROFILES for p in people[g]]
    expected={(p,r,rho,arm,c) for p in people['all'] for r in range(3) for rho in RHO for arm in ARMS for c in ('A',*CS)}
    check(set(index)==expected and len(index)==len(data['sessions'])==2160,'Wrong full grid')
    individual={};group={};condition={};activation={}
    for p in people['all']:
        for rho in RHO:
            for key,(left,right) in MAP.items():
                x=[index[p,r,rho,*left] for r in range(3)];y=[index[p,r,rho,*right] for r in range(3)]
                net=sum(a['targets_attained']-b['targets_attained'] for a,b in zip(x,y))
                individual[p,rho,key]={'mean_delta_pp':100*net/72,'net_targets':net,
                    'mean_prompt_delta':sum(a['interventions']-b['interventions'] for a,b in zip(x,y))/3,
                    'mean_score_delta':sum(a['score']-b['score'] for a,b in zip(x,y))/3,
                    'mean_left_prompts':mean(a['interventions'] for a in x),'mean_right_prompts':mean(a['interventions'] for a in y),
                    'mean_actual_overrides':sum(a['extra_deliveries'] for a in x)/3,
                    'repetition_target_differences':[a['targets_attained']-b['targets_attained'] for a,b in zip(x,y)]}
    for g in (*PROFILES,'all'):
        for rho in RHO:
            for key in MAP:
                selected=[individual[p,rho,key] for p in people[g]];net=sum(r['net_targets'] for r in selected)
                group[g,rho,key]={'net_targets':net,'mean_delta_pp':100*net/(72*len(selected)),
                    'mean_prompt_delta':mean(r['mean_prompt_delta'] for r in selected),'mean_score_delta':mean(r['mean_score_delta'] for r in selected),
                    'better':sum(r['net_targets']>0 for r in selected),'same':sum(r['net_targets']==0 for r in selected),'worse':sum(r['net_targets']<0 for r in selected)}
            for arm in ARMS:
                for c in CS:
                    x=[index[p,r,rho,arm,c] for p in people[g] for r in range(3)];y=[index[p,r,rho,arm,'A'] for p in people[g] for r in range(3)]
                    condition[g,rho,arm,c]={'mean_delta_pp':100*sum(a['targets_attained']-b['targets_attained'] for a,b in zip(x,y))/(24*len(x)),
                        'mean_interventions':sum(a['interventions'] for a in x)/len(x)}
    for rho in RHO:
        for c in ('E','F'):
            rows=[index[p,r,rho,'bounded',c] for p in people['all'] for r in range(3)];g=sum((Counter(r['gates']) for r in rows),Counter())
            activation[rho,c]={'trials':9216,'enough_exposures':g['enough_style_evidence'],'supported_uptake':g['supported_uptake'],
                'qualified_trials':sum(r['qualified_trials'] for r in rows),'available_trials':sum(r['available_trials'] for r in rows),
                'bonused_deliveries':sum(r['bonused_deliveries'] for r in rows),'extra_deliveries':sum(r['extra_deliveries'] for r in rows),
                'net_prompt_change':sum(r['interventions']-index[r['participant'],r['repeat'],rho,'reference',c]['interventions'] for r in rows),
                'sessions_with_overrides':sum(r['extra_deliveries']>0 for r in rows)}
    html=(root/'proactive_report.html').read_text();page=Page();page.feed(html)
    meta=read(root/'report_figures.json')['figures'];specs=read(root/'report_charts.json')
    check(len(meta)==len(page.plot_divs)==40 and page.plot_divs==[r['id'] for r in meta],'Missing or reordered charts')
    check(len(page.ids)==len(set(page.ids)) and not page.dependencies,'Duplicate IDs or external dependencies')
    check(set(page.options)==set(ordered) and all('card-'+p in page.ids for p in ordered),'Actor links incomplete')
    decoder=json.JSONDecoder();plots={}
    for item in meta:
        identifier=item['id'];matches=list(re.finditer(r'Plotly\.newPlot\(\s*'+re.escape(json.dumps(identifier))+r'\s*,\s*',html))
        check(len(matches)==1,'Missing or duplicate Plotly invocation')
        traces,end=decoder.raw_decode(html[matches[0].end():]);rest=html[matches[0].end()+end:].lstrip();check(rest.startswith(','),'Invalid chart layout')
        layout,_=decoder.raw_decode(rest[1:].lstrip())
        check(traces==specs[identifier]['data'] and layout==specs[identifier]['layout'],'HTML/specification divergence')
        plots[identifier]=traces,layout
    points=cells=0;minimum_contrast=100.
    for item in meta:
        identifier=item['id'];traces,layout=plots[identifier];kind=item['kind']
        if kind=='overall':
            check(len(traces)==4,'Wrong overall traces')
            for t,key in zip(traces,MAP):
                vals=[group['all',rho,key] for rho in RHO]
                check(t['x']==list(RHO) and same(t['y'],[r['mean_delta_pp'] for r in vals]),'Overall effect differs')
                for row,r in zip(t['customdata'],vals):check(same(row,[r['net_targets'],r['better'],r['same'],r['worse'],r['mean_prompt_delta']]),'Overall hover differs')
                points+=3
        elif kind=='contrast-heat':
            check(len(traces)==1 and traces[0]['type']=='heatmap','Wrong contrast plot')
            t=traces[0];metric=item['metric'];profiles=item['profiles'];prefix=item['prefix'];actor=item['actor']
            lookup=individual if actor else group
            values=[[lookup[p,rho,prefix+'_'+c][metric] for c in ('E','F') for rho in RHO] for p in profiles]
            check(len(t['z'])==len(values) and all(same(a,b) for a,b in zip(t['z'],values)),'Contrast heatmap differs')
            check(t['x']==[f'{NAMES[c]}<br>ρ={rho:g}' for c in ('E','F') for rho in RHO],'Wrong contrast column order')
            labels=[p.rsplit('_',1)[-1]+' · '+membership[p] for p in profiles] if actor else [g+' (n=4)' for g in PROFILES]
            check(t['y']==labels and layout['yaxis']['autorange']=='reversed','Wrong profile/actor order')
            check(t['zmid']==0 and t['zmin']==-t['zmax'] and all(abs(x)<=t['zmax'] for row in values for x in row),'Clipped or uncentred colour scale')
            check(('score' in t['colorbar']['title']['text'].lower()) if metric=='mean_score_delta' else ('pp' in t['colorbar']['title']['text']),'Wrong heatmap units')
            check(len(layout['annotations'])==len(profiles)*6,'Missing numeric heatmap labels')
            # Verify each label and its contrast against the actual colour scale.
            from plotly.colors import sample_colorscale
            for j,row in enumerate(values):
                for k,value in enumerate(row):
                    annotation=layout['annotations'][j*6+k]
                    check(annotation['text']==f'{value:+.2f}' and annotation['x']==t['x'][k] and annotation['y']==labels[j],'Wrong numeric heat label')
                    rgb=sample_colorscale('RdBu',[(value+t['zmax'])/(2*t['zmax'])])[0]
                    ch=[float(v)/255 for v in rgb[rgb.index('(')+1:rgb.index(')')].split(',')]
                    lum=sum((c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4)*w for c,w in zip(ch,(.2126,.7152,.0722)))
                    fg=1. if annotation['font']['color']=='#ffffff' else 0.;ratio=(max(fg,lum)+.05)/(min(fg,lum)+.05)
                    check(ratio>=4.5,'Heatmap annotation has insufficient contrast');minimum_contrast=min(minimum_contrast,ratio)
            cells+=len(profiles)*6
        elif kind=='context-heat':
            t=traces[0];vals=[[condition[g,item['rho'],item['arm'],c]['mean_delta_pp'] for c in CS] for g in PROFILES]
            check(all(same(a,b) for a,b in zip(t['z'],vals)) and t['x']==[f'{c} · {NAMES[c]}' for c in CS] and t['y']==[g+' (n=4)' for g in PROFILES],'Condition context differs')
            check('pp' in t['colorbar']['title']['text'] and t['zmid']==0 and t['zmin']==-t['zmax'],'Wrong context scale/units');cells+=16
        elif kind=='prompts':
            c=item['condition'];generic='C' if c=='E' else 'D'
            pairs=[('reference',generic),('reference',c),('bounded',c),('dose_matched',generic)]
            check(len(traces)==4,'Wrong prompt traces')
            for t,(arm,condition_id) in zip(traces,pairs):check(same(t['y'],[condition['all',rho,arm,condition_id]['mean_interventions'] for rho in RHO]),'Prompt trace differs');points+=3
        elif kind=='activation':
            c=item['condition'];keys=('trials','enough_exposures','supported_uptake','qualified_trials','available_trials','bonused_deliveries','extra_deliveries')
            check(len(traces)==3,'Wrong screening traces')
            for t,rho in zip(traces,RHO):
                values=[activation[rho,c][k] for k in keys];check(t['x']==values and all(a>=b for a,b in zip(values,values[1:])),'Screening counts not nested or differ');points+=7
        elif kind=='cadence':
            check(len(traces)==4,'Wrong cadence traces')
            for t,(c,k) in zip(traces,[(c,k) for c in ('E','F') for k in ('extra_deliveries','net_prompt_change')]):
                check(same(t['y'],[activation[rho,c][k]/48 for rho in RHO]),'Overrides confused with net prompt counts');points+=3
        elif kind=='burden-outcome':
            check(len(traces)==6,'Wrong scatter facets')
            for t,(rho,c) in zip(traces,[(rho,c) for rho in RHO for c in ('E','F')]):
                vals=[individual[p,rho,'increase_'+c] for p in people['all']]
                check(same(t['x'],[v['mean_prompt_delta'] for v in vals]) and same(t['y'],[v['mean_delta_pp'] for v in vals]),'Burden/outcome scatter differs')
                check([r[0] for r in t['customdata']]==people['all'],'Scatter actor identities differ');points+=16
        elif kind=='individual-trend':
            p=item['participant'];check(len(traces)==4,'Wrong individual traces')
            for t,key in zip(traces,MAP):
                vals=[individual[p,rho,key] for rho in RHO]
                check(t['x']==list(RHO) and same(t['y'],[v['mean_delta_pp'] for v in vals]),'Individual trace differs')
                for d,v in zip(t['customdata'],vals):check(d[0]==v['net_targets'] and d[1]==str(v['repetition_target_differences']) and close(d[2],v['mean_prompt_delta']),'Individual repetition hover differs')
                points+=3
        elif kind=='override-timing':
            check(len(traces)==6,'Wrong override timing traces')
            for t,(c,rho) in zip(traces,[(c,rho) for c in ('E','F') for rho in RHO]):
                counts=Counter(e['index'] for e in data['extra_events'] if e['arm']=='bounded' and e['condition']==c and e['receptiveness']==rho)
                expected=[sum(n for pos,n in counts.items() if pos<=i)/48 for i in range(1,193)]
                check(t['x']==list(range(1,193)) and same(t['y'],expected),'Cumulative override timing differs');points+=192
        elif kind=='runtime':check(same(traces[0]['x'],[r['elapsed_seconds']/3600 for r in data['jobs']]),'Runtime distribution differs')
        else:raise ValueError('Unhandled figure kind: '+kind)
    # CSV values independently reconstructed; preserve exact integer tie signs.
    with (root/'group_contrasts.csv').open() as f:
        rows=list(csv.DictReader(f));check(len(rows)==60,'Wrong contrast CSV count')
        for r in rows:
            expected=group[r['profile'],float(r['receptiveness']),r['contrast']]
            for k,v in expected.items():check(close(float(r[k]),v),'Group CSV arithmetic differs: '+k)
    with (root/'individual_contrasts.csv').open() as f:
        rows=list(csv.DictReader(f));check(len(rows)==192,'Wrong individual CSV count')
        for r in rows:
            expected=individual[r['participant'],float(r['receptiveness']),r['contrast']]
            for k,v in expected.items():
                if isinstance(v,list):check(json.loads(r[k])==v,'Repetition CSV differs')
                else:check(close(float(r[k]),v),'Individual CSV arithmetic differs: '+k)
    with (root/'activation.csv').open() as f:
        rows=list(csv.DictReader(f));check(len(rows)==6,'Wrong activation CSV count')
        for r in rows:
            for k,v in activation[float(r['receptiveness']),r['condition']].items():check(int(r[k])==v,'Activation CSV differs')
    with (root/'session_results.csv').open() as f:
        rows=list(csv.DictReader(f));check(len(rows)==2160,'Missing exported sessions')
        for r in rows:
            v=index[r['participant'],int(r['repeat']),float(r['receptiveness']),r['arm'],r['condition']]
            for k in ('targets_attained','score','interventions','extra_deliveries','bonused_deliveries'):check(close(float(r[k]),v[k]),'Session CSV differs')
    labels={'increase_E':'Direct: bounded − reference','increase_F':'Socratic: bounded − reference',
            'dose_E':'Direct: personalised − count-matched generic','dose_F':'Socratic: personalised − count-matched generic'}
    table=page.tables['overall-table'];check(len(table)==13,'Wrong overall table length')
    for row,(rho,key) in zip(table[1:],[(rho,key) for rho in RHO for key in MAP]):
        v=group['all',rho,key]
        expected=[str(rho),labels[key],str(v['net_targets']),f"{v['mean_delta_pp']:+.3f}",
                  str(v['better']),str(v['same']),str(v['worse']),f"{v['mean_prompt_delta']:+.3f}"]
        check(row==expected,'Rendered overall table differs')
    table=page.tables['activation-table'];check(len(table)==7,'Wrong activation table length')
    for row,(rho,c) in zip(table[1:],[(rho,c) for rho in RHO for c in ('E','F')]):
        v=activation[rho,c]
        expected=[str(rho),c,*[str(v[k]) for k in ('qualified_trials','bonused_deliveries','extra_deliveries','net_prompt_change','sessions_with_overrides')]]
        check(row==expected,'Rendered activation table differs')
    check('exactly 0.000 pp' in html,'Exact zero contrast was not displayed as zero')
    check('full graph/SQLite traces were intentionally transient' in html and 'No significance or population-level confidence claim' in html,'Missing interpretation limits')
    result={'verified':True,'validated_at_utc':datetime.now(timezone.utc).isoformat(),'report_sha256':sha(root/'proactive_report.html'),
            'figures_checked':len(meta),'heatmap_cells_checked':cells,'trace_points_checked':points,'csv_session_rows':2160,
            'integer_sign_classifications_checked':60,'rendered_table_rows_checked':18,'minimum_contrast_heatmap_label_ratio':minimum_contrast,
            'external_dependencies':0,'scope':'Every embedded chart checked against audited session counts and independent contrast arithmetic; CSVs, labels, units, colour bounds, actor targets and numeric annotation contrast. Not native browser visual/timing validation.'}
    write(root/'report_validation.json',result);print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);validate(p.parse_args().directory)
