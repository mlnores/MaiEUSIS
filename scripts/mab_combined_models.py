"""Composed persistence, demographic H offsets, belief value and lagged correction."""
import math
import numpy as np
import mab_duration_models as member
import mab_belief_models as belief
import mab_window_observer as window
import demographic_profile_models as demographic

VARIANTS=('H','member','demo','belief','window','demo_belief','demo_window','belief_window','combined','combined_always','combined_demo_head')
FAMILIES=('member','demo','belief','demo_belief')
NEW_VARIANTS=FAMILIES[1:]
AGE_LABELS,EVENTS=member.AGE_LABELS,member.EVENTS
age_code=member.age_code
require=member.require
CONFIG={
 'H':(False,False,'observe_only'), 'member':(False,False,'observe_only'),
 'demo':(True,False,'observe_only'),'belief':(False,True,'observe_only'),
 'window':(False,False,'window_correction'),'demo_belief':(True,True,'observe_only'),
 'demo_window':(True,False,'window_correction'),'belief_window':(False,True,'window_correction'),
 'combined':(True,True,'window_correction'),'combined_always':(True,True,'always_correction'),
 'combined_demo_head':(True,True,'window_correction')}


def family(variant):
    d,b,_=CONFIG[variant];return 'demo_belief' if d and b else 'demo' if d else 'belief' if b else 'member'


def names(variant):
    if variant=='H':return ()
    return (*member.names('duration_member'),*(('scaled_belief_weight',) if CONFIG[variant][1] else ()))


def widths(variant,population=False):return np.array([.5 if population else .25]*36+([.75] if CONFIG[variant][1] else []))


def features(sequence,variant):
    if variant=='H':return np.zeros((len(sequence),6,0))
    x=member.features(sequence,'duration_member')
    return np.concatenate([x,np.array([s['belief_values'] for s in sequence])[:,:,None]*4/3],axis=2) if CONFIG[variant][1] else x


def design(model,history,cutoff,p,variant):
    data=member.design(model,history,cutoff,p,'duration_member');b=belief.Belief('colour_belief');states=[]
    for row,s in zip(model.canonical(history[:cutoff]),data['states']):
        states.append({**s,'belief_values':b.predict(row['index']).tolist()});b.observe(row,model.ARMS)
    return {**data,'states':states,'x':features(states,variant)}


probabilities=member.probabilities


def fit(data,prior,variant,population=False):
    sd=widths(variant,population);r=member.fit(data['x'],data['base'],data['actions'],data['eligible'],prior,sd)
    r['prior_SD']=sd.tolist();return r


def prior_for(pooled,variant):return [*pooled['coefficients'][:36],*([0.] if CONFIG[variant][1] else [])]


def trace(model,history,p,variant,theta,gains=(0.,0.),data=None):
    rows=model.canonical(history);data=design(model,rows,len(rows),p,variant) if data is None else data
    base=probabilities(data,np.asarray(theta));h=model.Filter('H',p,model.GLOBAL_DEFAULT);monitor=window.Observer();out=[]
    for row,state,uncorrected in zip(rows,data['states'],base):
        record=monitor.predict(row['index']);prob,shift,applied=window.correct(uncorrected,record,gains,CONFIG[variant][2])
        out.append({**state,**record,'baseline_probabilities':uncorrected.tolist(),'probabilities':prob.tolist(),'shift':shift.tolist(),'applied':applied,
            'rt_location':p['rt_location']+p['rt_conflict']*(-float(prob@np.log(prob))/math.log(6)-.5)})
        monitor.observe(row,model.ARMS,uncorrected,h.q.copy());h.observe(row)
    return out


def observer_data(model,rows,p,variant,theta,data=None):
    records=trace(model,rows,p,variant,theta,data=data);eligible=[j for j,r in enumerate(rows) if not r['timed_out'] and r['choice_eligible']]
    return (np.array([np.array(records[j]['features'])*float(records[j]['flagged']) for j in eligible]),
        np.log(np.array([records[j]['baseline_probabilities'] for j in eligible])),np.array([model.ARMS.index(rows[j]['choice']) for j in eligible]))
