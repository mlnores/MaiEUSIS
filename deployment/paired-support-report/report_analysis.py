"""Task-separated paired effects from the same sixty six-repeat participants."""
from collections import Counter
from itertools import combinations
import numpy as np
import report_data as data

BOOTSTRAPS=20000
SEED=20261204
METRICS={'MAB':('MAB reward','reward points',1.),
         'TBS':('TBS target attainment','percentage points',100/24),
         'TBS_score':('TBS raw score secondary','points',.1)}


def assemble(mab,tbs,extracted):
    jobs={}
    for row in extracted:
        key=(row['participant'],row['repeat'])
        jobs.setdefault(key,{}).update(row['cells'])
    people=[];checks=0
    metadata={p['id']:p for p in mab['participants']}
    for who in mab['manifest']['configuration']['ids']:
        p={'id':who,'source_id':metadata[who]['provenance']['source_id'],
           'profile':metadata[who]['original_profile'],'values':{},'process':{},'diagnostics':{}}
        for key,prefix,field in (('MAB','MAB/','primary'),('TBS','TBS_current/','primary'),
                                 ('TBS_score','TBS_current/','score_tenths'),
                                 ('TBS_challenger','TBS_challenger/','primary'),
                                 ('TBS_scheduled','TBS_scheduled/','primary')):
            p['values'][key]={c:[jobs[who,r][prefix+c][field] for r in range(6)] for c in data.CONDITIONS}
        for r in range(6):
            for c in ('A','C','D'):
                a,b,candidate=(jobs[who,r][prefix+c] for prefix in ('TBS_scheduled/','TBS_current/','TBS_challenger/'))
                data.require(a['signature']==b['signature']==candidate['signature'],'TBS shared-control trajectories differ')
                data.require(a['primary']==b['primary']==candidate['primary'] and a['score_tenths']==b['score_tenths']==candidate['score_tenths'],'Shared endpoints differ')
                checks+=1
        for task,prefix,names in (('MAB','MAB/',('C_yoke_E','D_yoke_F','F_yoke_E','E_yoke_F')),
                                  ('TBS','TBS_current/',('C_on_E','D_on_F','F_on_E','E_on_F'))):
            p['process'][task]={c:{k:sum(jobs[who,r][prefix+c][k] for r in range(6))/6
                                    for k in ('prompts','sum_strength','sum_tv')} for c in data.CONDITIONS}
            p['diagnostics'][task]={name:[jobs[who,r][prefix+name]['primary'] for r in range(6)]
                                   for name in (*names,'E_ignored','F_ignored','E_misdirected','F_misdirected')}
        people.append(p)
    data.require(Counter(p['profile'] for p in people)==Counter({'MAB-specialised':20,'TBS-specialised':23,'Dual-regime':10,'Low-expression':7}),'Profile membership changed')
    return people,{'shared_TBS_control_worlds_checked':checks,'sources_joined_on':['participant','repeat'],'primary_people':60}


def interval(values,indices):
    a=np.asarray(values,dtype=float);boot=a[indices].mean(axis=1)
    return {'n':len(a),'mean':float(a.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'improved':int((a>0).sum()),'worsened':int((a<0).sum()),'tied':int((a==0).sum())}


def person_effect(person,metric,left,right):
    values=person['values'][metric]
    # All stored endpoints are integer rewards, target counts or tenth-points.
    # Sum paired deltas before scaling to retain exact ties.
    return sum(a-b for a,b in zip(values[left],values[right]))/6*METRICS[metric][2]


def analyze(people):
    cohorts=('all',*data.PROFILES)
    members={group:[p for p in people if group=='all' or p['profile']==group] for group in cohorts}
    indices={group:np.random.default_rng(SEED+i).integers(0,len(members[group]),(BOOTSTRAPS,len(members[group])))
             for i,group in enumerate(cohorts)}
    absolute=[];effects=[];exposure=[];diagnostics=[];sensitivities=[];individual=[]
    for p in people:
        for metric in METRICS:
            for left,right in data.PAIRS:
                individual.append({'participant':p['id'],'source_id':p['source_id'],'profile':p['profile'],
                                   'metric':metric,'contrast':left+'-'+right,'effect':person_effect(p,metric,left,right)})
    for group,rows in members.items():
        ix=indices[group]
        for metric,(_,unit,scale) in METRICS.items():
            for c in data.CONDITIONS:
                values=[sum(p['values'][metric][c])/6*scale for p in rows]
                absolute.append({'profile':group,'metric':metric,'condition':c,'units':'percent' if metric=='TBS' else unit,**interval(values,ix)})
            for left,right in data.PAIRS:
                effects.append({'profile':group,'metric':metric,'contrast':left+'-'+right,'units':unit,
                                **interval([person_effect(p,metric,left,right) for p in rows],ix)})
        for task in ('MAB','TBS'):
            for c in data.CONDITIONS:
                exposure.append({'profile':group,'task':task,'condition':c,
                    **{k:interval([p['process'][task][c][k] for p in rows],ix) for k in ('prompts','sum_strength','sum_tv')}})
            names=('C_yoke_E','D_yoke_F','F_yoke_E','E_yoke_F') if task=='MAB' else ('C_on_E','D_on_F','F_on_E','E_on_F')
            for left,right in (('E',names[0]),('F',names[1]),(names[2],'E'),('F',names[3]),
                               ('E_ignored','A'),('F_ignored','A'),('E_misdirected','A'),('F_misdirected','A')):
                values=[]
                for p in rows:
                    a=p['values'][task].get(left,p['diagnostics'][task].get(left))
                    b=p['values'][task].get(right,p['diagnostics'][task].get(right))
                    data.require(a is not None and b is not None,'Missing diagnostic')
                    values.append(sum(x-y for x,y in zip(a,b))/6*METRICS[task][2])
                diagnostics.append({'profile':group,'task':task,'contrast':left+'-'+right,
                                    'units':METRICS[task][1],**interval(values,ix)})
        for variant in ('challenger','scheduled'):
            for c in ('E','F'):
                values=[sum(a-b for a,b in zip(p['values']['TBS_'+variant][c],p['values']['TBS'][c]))/6*(100/24) for p in rows]
                sensitivities.append({'profile':group,'variant':variant,'contrast':variant+'-'+('current' if variant=='challenger' else 'proactive')+' '+c,
                                      'condition':c,'units':'percentage points',**interval(values,ix)})
    # Profile differences compare paired effects within each task; no numerical
    # reward/attainment composite or cross-task subtraction is defined.
    heterogeneity=[]
    for task in ('MAB','TBS'):
        for left,right in data.PAIRS[:8]:
            for group_a,group_b in combinations(data.PROFILES,2):
                a=np.array([person_effect(p,task,left,right) for p in members[group_a]])
                b=np.array([person_effect(p,task,left,right) for p in members[group_b]])
                boot=a[indices[group_a]].mean(axis=1)-b[indices[group_b]].mean(axis=1)
                heterogeneity.append({'task':task,'contrast':left+'-'+right,'profile_a':group_a,'profile_b':group_b,
                                      'units':METRICS[task][1],'difference':float(a.mean()-b.mean()),
                                      'ci95':np.quantile(boot,[.025,.975]).tolist(),
                                      'status':'Exploratory post-hoc profile interaction; unadjusted interval.'})
    joint=[]
    for c in ('C','D','E','F'):
        cells={a+'/'+b:0 for a in ('improved','tied','worsened') for b in ('improved','tied','worsened')}
        sign=lambda x:'improved' if x>0 else 'worsened' if x<0 else 'tied'
        for p in people:cells[sign(person_effect(p,'MAB',c,'A'))+'/'+sign(person_effect(p,'TBS',c,'A'))]+=1
        joint.append({'condition':c,'row_outcome':'MAB reward','column_outcome':'TBS attainment','counts':cells,
                      'scope':'Direction-only concordance; no pooled outcome or combined efficacy test.'})
    return {'absolute':absolute,'effects':effects,'exposure':exposure,'diagnostics':diagnostics,
            'sensitivities':sensitivities,'individual':individual,'profile_interactions':heterogeneity,'joint_directions':joint,
            'cohort_sizes':{group:len(rows) for group,rows in members.items()},
            'bootstrap':{'samples':BOOTSTRAPS,'seed':SEED,'group_seed_offset':'0=all,1..4=listed profiles',
                         'same_person_indices_across_tasks':True,'intervals':'Exploratory unadjusted percentile95%',
                         'source_intervals_recomputed':True}}


def audit_source_means(report,mab,tbs):
    checked=0
    for metric,source in (('MAB',mab),('TBS',tbs),('TBS_score',tbs)):
        for row in report['effects']:
            if row['metric']!=metric:continue
            left,right=row['contrast'].split('-')
            for orientation,sgn in ((left+'-'+right,1),(right+'-'+left,-1)):
                candidates=[r for r in source['summary']['groups'] if r['profile']==row['profile'] and r['contrast']==orientation]
                if metric=='MAB':candidates=[r for r in candidates if r.get('task')=='MAB' and r.get('scope')=='primary' and r.get('scenario')=='review' and r['metric']=='primary']
                else:candidates=[r for r in candidates if r.get('observer')=='current' and r['metric']==('score' if metric=='TBS_score' else 'primary')]
                if not candidates:continue
                data.require(len(candidates)==1,'Ambiguous source contrast')
                source_value=candidates[0]['mean']*sgn*(100 if metric=='TBS' else 1)
                data.require(abs(row['mean']-source_value)<1e-8,'Reconstructed paired mean differs from verified source')
                checked+=1;break
    data.require(checked==120,'Expected eight existing contrasts x five cohorts x three endpoints')
    return {'verified_source_group_means_reproduced':checked,'new_main_cross_style_pairs':['E-D','F-C'],
            'interval_note':'Means are unchanged; percentile intervals use common report resamples rather than each original study seed.'}
