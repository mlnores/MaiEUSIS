"""Extract recorded trajectories and derive participant-paired plot data."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'deployment/paired-support-report'))
import report_data as data


def block_attained(row):
    # The final multiplier applies on a successful final gamble only.
    score=row['points_after']*(row['multiplier'] if row['outcome']>0 else 1.)
    return int(score>=row['target']),round(score*10)


def extract(payload):
    task,root,who,repeat,manifest_hash,wanted=payload
    raw=(Path(root)/'jobs'/f'{who}-r{repeat}.json.gz').read_bytes()
    data.require(hashlib.sha256(raw).hexdigest()==wanted,'Changed trajectory source bytes')
    saved=json.loads(gzip.decompress(raw));data.require(saved['manifest_sha256']==manifest_hash,'Wrong trajectory scope')
    selected=[s for s in saved['result']['sessions'] if s['case']['id'] in data.CONDITIONS
              and (s.get('task')=='MAB' if task=='MAB' else s['observer']=='current')]
    data.require(len(selected)==5,'Exactly five retained primary sessions required')
    cells={}
    for session in selected:
        rows=session['trials'];n=200 if task=='MAB' else 192
        data.require([r['index'] for r in rows]==list(range(1,n+1)),'Incomplete progress history')
        indices=[c['index'] for c in session['cues']]
        delivery=[int(i in indices) for i in range(1,n+1)]
        data.require(sum(delivery)==session['exposure']['prompts'],'Prompt timing/count mismatch')
        if task=='MAB':
            curve=[0];total=0
            for row in rows:
                total+=row['outcome'];data.require(total==row['score_after'],'Reward accumulation mismatch')
                curve.append(int(total))
            data.require(curve[-1]==session['metrics']['score'],'Final MAB reward mismatch')
            cells[session['case']['id']]={'primary':curve,'delivery':delivery}
        else:
            finals=[r for r in rows if r['remaining']==1]
            data.require([r['block'] for r in finals]==list(range(1,25)),'Missing block endpoints')
            targets=[0];scores=[0]
            for row in finals:
                met,tenths=block_attained(row);targets.append(targets[-1]+met);scores.append(scores[-1]+tenths)
            data.require(abs(targets[-1]/24-session['metrics']['primary'])<1e-12,'Final attainment mismatch')
            data.require(abs(scores[-1]/10-session['metrics']['score'])<1e-8,'Final TBS score mismatch')
            cells[session['case']['id']]={'primary':targets,'score':scores,'delivery':delivery}
    return {'participant':who,'repeat':repeat,'task':task,'cells':cells}


def bootstrap_weights(n,seed,draws):
    ix=np.random.default_rng(seed).integers(0,n,(draws,n))
    codes=ix+np.arange(draws)[:,None]*n
    return np.bincount(codes.ravel(),minlength=draws*n).reshape(draws,n)/n


def rank_allocations(scores):
    """Rows are participants; columns are A/C/D/E/F mean-score totals.

    Return condition x rank percentages; ties split occupied slots equally.
    Integer six-run endpoint totals preserve true ties.
    """
    allocation=np.zeros((5,5))
    for row in np.asarray(scores):
        offset=0
        for value in sorted(set(row.tolist()),reverse=True):
            tied=np.flatnonzero(row==value);count=len(tied)
            allocation[np.ix_(tied,np.arange(offset,offset+count))]+=1/count
            offset+=count
    return allocation/len(scores)*100


def assemble(report,records):
    jobs={(r['participant'],r['repeat'],r['task']):r['cells'] for r in records}
    people=[]
    for p in report['participants']:
        row={'id':p['id'],'source_id':p['source_id'],'profile':p['profile'],'curves':{},'delivery':{}}
        for metric,task,field in (('MAB','MAB','primary'),('TBS','TBS','primary'),('TBS_score','TBS','score')):
            row['curves'][metric]={c:[jobs[p['id'],r,task][c][field] for r in range(6)] for c in data.CONDITIONS}
            for c in data.CONDITIONS:
                data.require([v[-1] for v in row['curves'][metric][c]]==p['values'][metric][c], 'Trajectory endpoints differ from consolidated report')
        for task in ('MAB','TBS'):
            row['delivery'][task]={c:[jobs[p['id'],r,task][c]['delivery'] for r in range(6)] for c in data.CONDITIONS}
            for c in data.CONDITIONS:
                average=sum(sum(v) for v in row['delivery'][task][c])/6
                data.require(abs(average-p['process'][task][c]['prompts'])<1e-12,'Delivery endpoints differ')
        people.append(row)
    data.require(len(jobs)==720,'Expected720 recorded task worlds')
    return people


def transform(metric,array):
    array=np.asarray(array,dtype=float)
    if metric=='TBS':return array[...,1:]*100/np.arange(1,25)
    return array*(.1 if metric=='TBS_score' else 1.)


def summarize(report,people):
    series={};delivery={};ranks={};individual=[];maximum_error=0.;checks=0
    for p in people:
        individual.append({'id':p['id'],'source_id':p['source_id'],'profile':p['profile'],
            'curves':{m:{c:transform(m,np.asarray(values).sum(axis=0)/6).tolist() for c,values in by_condition.items()}
                      for m,by_condition in p['curves'].items()}})
    for group_index,(profile,n) in enumerate(report['cohort_sizes'].items()):
        selected=[p for p in people if profile=='all' or p['profile']==profile]
        data.require(len(selected)==n,'Profile trajectory membership differs')
        weights=bootstrap_weights(n,report['bootstrap']['seed']+group_index,report['bootstrap']['samples'])
        series[profile]={};delivery[profile]={};ranks[profile]={}
        for metric in ('MAB','TBS','TBS_score'):
            series[profile][metric]={};baseline=np.asarray([p['curves'][metric]['A'] for p in selected])
            for c in data.CONDITIONS:
                raw=np.asarray([p['curves'][metric][c] for p in selected])
                absolute=transform(metric,raw.sum(axis=1)/6)
                delta=transform(metric,(raw-baseline).sum(axis=1)/6)
                record={}
                for mode,values in (('absolute',absolute),('delta',delta)):
                    boot=weights@values
                    bounds=np.quantile(boot,[.025,.975],axis=0)
                    record[mode]={'mean':values.mean(axis=0).tolist(),'low':bounds[0].tolist(),'high':bounds[1].tolist()}
                    if mode=='absolute':expected=next(r for r in report['absolute'] if r['metric']==metric and r['profile']==profile and r['condition']==c)
                    elif c!='A':expected=next(r for r in report['effects'] if r['metric']==metric and r['profile']==profile and r['contrast']==c+'-A')
                    else:expected={'mean':0.,'ci95':[0.,0.]}
                    error=max(abs(record[mode]['mean'][-1]-expected['mean']),abs(record[mode]['low'][-1]-expected['ci95'][0]),abs(record[mode]['high'][-1]-expected['ci95'][1]))
                    maximum_error=max(maximum_error,error);data.require(error<1e-7,'Plot interval endpoint differs from report');checks+=1
                series[profile][metric][c]=record
        for task in ('MAB','TBS'):
            delivery[profile][task]={c:(np.asarray([p['delivery'][task][c] for p in selected]).mean(axis=(0,1))*100).tolist() for c in data.CONDITIONS}
            totals=np.asarray([[sum(p['curves'][task][c][r][-1] for r in range(6)) for c in data.CONDITIONS] for p in selected])
            allocation=rank_allocations(totals)
            data.require(np.allclose(allocation.sum(axis=0),100) and np.allclose(allocation.sum(axis=1),100),'Tie rank allocation mismatch')
            ranks[profile][task]=allocation.tolist()
    return {'series':series,'individual_curves':individual,'delivery':delivery,'ranks':ranks,
            'audit':{'source_task_worlds':720,'primary_recorded_sessions':3600,'paired_interval_endpoint_checks':checks,
                     'maximum_endpoint_error':maximum_error,'fractional_rank_rows_and_columns_sum_to100':True,
                     'TBS_block_zero_rate_omitted':True,'new_simulations':0,
                     'band_scope':'Pointwise95% participant bootstrap of six-run means; not simultaneous or model-fitting intervals.'}}
