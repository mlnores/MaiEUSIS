"""Public-evidence-only observer, Socratic rationale and anticipation gate.

This module deliberately does not import actors, simulation or reconstruction.
All input is projected onto observable fields. Probabilities are observer
estimates, never the synthetic participant's coefficients or latent state.
"""
import collections
import hashlib
import json
import math
from functools import lru_cache

from rdflib import Graph, Literal, Namespace, RDF, URIRef

VERSION='public-anticipation-1.0'
NS=Namespace('https://example.org/socratic/anticipation/')
MAB=('blue1','blue2','blue3','red1','red2','red3')
ARMS=('direct','socratic_generic','socratic_targeted','socratic_untargeted','socratic_focus_ignored')
SCENARIOS=('ignored','review','misdirected')
WINDOW={'MAB':24,'TBS':32}
CUTOFF={'MAB':150,'TBS':128}
THRESHOLD={'MAB':40.,'TBS':.015}
COST={'MAB':2.,'TBS':.002}
ROW_FIELDS=('index','trial_id','choice','outcome','timed_out','response_ms','block','remaining',
            'target','multiplier','points_before','points_after','score_after')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def rows(history):
    """Copy only observations. Non-record actor objects are never accepted."""
    if not isinstance(history,(list,tuple)):raise ValueError('Public observation records required')
    out=[]
    for r in history:
        if not isinstance(r,dict):raise ValueError('Public observation records required')
        out.append({k:r[k] for k in ROW_FIELDS if k in r})
    return out


def evaluation(task,ev):
    fields=('index','trial_id','score') if task=='MAB' else ('index','trial_id','points','target','multiplier','remaining','block')
    result={k:ev[k] for k in fields if k in ev}
    keys=('id','outcomes') if task=='MAB' else ('id','amount','probability')
    result['options']=[{k:o[k] for k in keys} for o in ev['options']]
    return result


def context(task,past,ev):
    previous=past[-1] if past else {}
    if task=='TBS' and previous.get('block')!=ev.get('block'):previous={}
    choice=previous.get('choice','NO_RESPONSE') if not previous.get('timed_out') else 'NO_RESPONSE'
    sign=1 if previous.get('outcome',0)>0 else -1 if previous.get('outcome',0)<0 else 0
    if task=='MAB':return (choice,sign)
    pressure=max(0,ev.get('target',0)-ev.get('points',ev.get('points_before',0)))/max(1,ev.get('remaining',8))
    return (min(3,int(pressure/100)),1 if ev.get('remaining')==1 else 2 if ev.get('remaining',8)<=3 else 3,choice)


def _counts(task,sessions,key,window=None):
    choices=(*MAB,'NO_RESPONSE') if task=='MAB' else ('safe','risky','NO_RESPONSE')
    total=collections.Counter();matched=collections.Counter()
    for session in sessions:
        begin=max(0,len(session)-window) if window else 0
        for i,r in enumerate(session):
            if i<begin:continue
            c='NO_RESPONSE' if r.get('timed_out') else r.get('choice')
            if c not in choices:continue
            ev={**r,'points':r.get('points_before',0)}
            total[c]+=1
            if context(task,session[:i],ev)==key:matched[c]+=1
    prior={c:(total[c]+.5)/(sum(total.values())+.5*len(choices)) for c in choices}
    result={c:(matched[c]+5*prior[c])/(sum(matched.values())+5) for c in choices}
    return result,dict(total),sum(matched.values())


def forecast(task,historical_sessions,current,ev,mode='hybrid'):
    historical_sessions=[rows(s) for s in historical_sessions];current=rows(current);ev=evaluation(task,ev)
    if any(r['index']>=ev['index'] for r in current):raise ValueError('Current/future response in forecast prefix')
    key=context(task,current,ev)
    long,total,matched=_counts(task,historical_sessions,key)
    recent,recent_counts,recent_matched=_counts(task,[current],key,WINDOW[task])
    weight=min(.75,len(current)/(len(current)+WINDOW[task])) if current else 0.
    if mode=='long_only':weight=0.
    elif mode=='recent_only':weight=1.
    elif mode!='hybrid':raise ValueError('Unknown observer ablation')
    probabilities={c:(1-weight)*long[c]+weight*recent[c] for c in long}
    return dict(probabilities=probabilities,context=list(key),recent_weight=weight,
                historical_runs=len(historical_sessions),historical_observations=sum(len(s) for s in historical_sessions),
                recent_observations=min(len(current),WINDOW[task]),historical_context_matches=matched,
                recent_context_matches=recent_matched,model='smoothed contextual frequency mixture',
                uncertainty='Prefix-estimated forecast; calibration assessed separately, not guaranteed.',
                evidence_digest=digest([historical_sessions,current[-WINDOW[task]:],ev]))


@lru_cache(maxsize=30000)
def _future_attainment(points,target,multiplier,remaining,pairs):
    values=[]
    for pair in pairs:
        values.append(max(_attainment_action(points,target,multiplier,remaining,a,p,pairs) for a,p in pair))
    return sum(values)/len(values)


def _attainment_action(points,target,multiplier,remaining,amount,probability,pairs):
    if remaining==1:
        return probability*float((points+amount)*multiplier>=target)+(1-probability)*float(points>=target)
    return probability*_future_attainment(points+amount,target,multiplier,remaining-1,pairs)+(1-probability)*_future_attainment(points,target,multiplier,remaining-1,pairs)


def quality(task,current,ev):
    current=rows(current);ev=evaluation(task,ev)
    if task=='TBS':
        from .tasks.tbs import RULES
        pairs=tuple(tuple(tuple(o) for o in pair) for pair in RULES['options'])
        # Integrates the public task's uniform offer distribution, never actual future offers.
        q={o['id']:_attainment_action(ev['points'],ev['target'],ev['multiplier'],ev['remaining'],o['amount'],o['probability'],pairs) for o in ev['options']}
        return q,dict(criterion='block_target_attainment',units='attainment probability',
                      assumption='Known uniform future-offer distribution and optimal future decisions; normative benchmark, not predicted human policy.')
    q={};uncertainty={}
    for option in ev['options']:
        outcomes=option['outcomes'];observed=[r['outcome'] for r in current if r.get('choice')==option['id'] and not r.get('timed_out')]
        counts=[1+observed.count(v) for v in outcomes];n=sum(counts)
        mean=sum(c*v for c,v in zip(counts,outcomes))/n
        variance=max(0,sum(c*v*v for c,v in zip(counts,outcomes))/n-mean*mean)/(n+1)
        q[option['id']]=mean;uncertainty[option['id']]=dict(observations=len(observed),approximate_se=math.sqrt(variance))
    return q,dict(criterion='estimated_immediate_reward',units='reward points',estimates=uncertainty,
                  assumption='Dirichlet(1,1,1) reward counts from current public outcomes; nonstationary rewards can invalidate pooled estimates.')


def tendency(history):
    history=rows(history);pairs=[(a,b) for a,b in zip(history,history[1:]) if not a.get('timed_out') and not b.get('timed_out') and b['index']==a['index']+1]
    gains=[(a,b) for a,b in pairs if a.get('outcome',0)>0]
    return dict(pairs=len(pairs),switches=sum(a['choice']!=b['choice'] for a,b in pairs),
                gain_pairs=len(gains),switch_after_gain=sum(a['choice']!=b['choice'] for a,b in gains))


def qualifies(t):
    return t['pairs']>=12 and t['gain_pairs']>=4 and t['switches']/t['pairs']>=.75 and t['switch_after_gain']/t['gain_pairs']>=.75


def normalize_signal(values):
    lo=min(values.values());hi=max(values.values())
    return {a:0. if hi-lo<1e-12 else 2*(v-lo)/(hi-lo)-1 for a,v in values.items()}


def signals(task,current,ev,pair,q):
    if task=='MAB':
        previous=current[-1].get('choice') if current and not current[-1].get('timed_out') else None
        count=collections.Counter(r.get('choice') for r in current if not r.get('timed_out'))
        return {'evidence_review':normalize_signal({a:q[a] for a in pair}),
                'repetition_review':{a:1. if a==previous else -1. for a in pair},
                'sampling_review':normalize_signal({a:1/math.sqrt(1+count[a]) for a in pair})}
    offers={o['id']:o for o in ev['options']}
    need=max(0,ev['target']-ev['points'])/ev['remaining']
    return {'target_gap_review':normalize_signal({a:q[a] for a in pair}),
            'expected_gain_review':normalize_signal({a:offers[a]['amount']*offers[a]['probability'] for a in pair}),
            'pressure_review':normalize_signal({a:offers[a]['probability']*offers[a]['amount']/(1+abs(offers[a]['amount']-need)) for a in pair})}


def decide(task,historical_sessions,current,ev,native):
    """Policy boundary: dictionaries of public records only; no actor argument."""
    current=rows(current);historical_sessions=[rows(s) for s in historical_sessions];ev=evaluation(task,ev)
    prediction=forecast(task,historical_sessions,current,ev)
    q,criterion=quality(task,current,ev)
    pair=[c['option_id'] for c in native['comparisons']]
    if len(set(pair))!=2 or not set(pair)<=set(q):raise ValueError('Two graph-supported alternatives required')
    if native['argument_evaluation']!='accepted':raise ValueError('Native comparison is not accepted')
    best=sorted(pair,key=lambda a:(-q[a],a))[0]
    p=prediction['probabilities'];valid=sum(p[a] for a in q)
    conditional={a:p[a]/valid for a in q}
    # Do not call omissions a preventable choice error: the intervention leaves them unchanged.
    regret=sum(conditional[a]*max(0,q[best]-q[a]) for a in q)
    wrong=sum(conditional[a] for a in q if q[best]-q[a]>1e-9)
    long=tendency([r for session in historical_sessions for r in session]) if task=='MAB' else None
    recent=tendency(current[-24:]) if task=='MAB' else None
    focus='balanced_review';reason='Insufficient evidence for an individual focus; retain balanced review.'
    if task=='MAB':
        previous=current[-1].get('choice') if current and not current[-1].get('timed_out') else None
        if qualifies(long) and qualifies(recent) and previous==best and previous in pair:
            focus='repetition_review';reason='Historical and recent switching after gains; the previous option has stronger current estimated reward evidence.'
        elif qualifies(long) and qualifies(recent) and max(q[a] for a in pair)-min(q[a] for a in pair)>1e-9:
            focus='evidence_review';reason='Historical and recent switching after gains; examine the accepted alternatives using accumulated reward evidence. This is evidence review, not an in-pair repetition test.'
    elif regret>=THRESHOLD[task]:
        focus='target_gap_review';reason='This person\'s forecast assigns probability to actions below the public target-attainment benchmark.'
    component=signals(task,current,ev,pair,q)
    names=tuple(component);untargeted=names[int(digest([ev.get('trial_id'),task,'untargeted'])[:8],16)%len(names)]
    benefit=.6*sum(p[a]*(q[best]-q[a]) for a in q)
    gate=regret>=THRESHOLD[task] and benefit>COST[task] and prediction['historical_observations']>=20 and len(current)>=8
    result=dict(task=task,index=ev['index'],forecast=prediction,quality=q,criterion=criterion,pair=pair,recommendation=best,
                focus=focus,untargeted_focus=untargeted,signals=component,reason=reason,
                historical_tendency=long,recent_tendency=recent,estimated_regret=regret,estimated_poor_choice_probability=wrong,
                assumed_direct_benefit=benefit,interruption_cost=COST[task],anticipate=gate,
                alternative_explanations=['Exploration may be intentional.','Recent evidence may differ from long-term tendencies.','The observer or task-value estimate may be wrong.'],
                boundary='Only public observed history and independent observer estimates. No actor parameters, learned values, latent states, random draws or future outcomes.',
                gate_limit='Risk-aware additional gate, using an assumed direct-response benefit screen. It does not estimate human causal benefit or search for extra opportunities outside the common native gate.')
    result['reasoning_graph']=reasoning_graph(result,native['supporting_arguments'])
    return result


def reasoning_graph(d,proofs):
    """Typed provenance binds forecasts, criteria and defeasible intervention reasons."""
    g=Graph();g.bind('ant',NS);root=NS['state/'+digest({k:v for k,v in d.items() if k!='reasoning_graph'})[:24]]
    g.add((root,RDF.type,NS.InterventionReasoning))
    for name,typ in [('historical',NS.EstablishedProfile),('recent',NS.RecentObservationWindow),('forecast',NS.NextActionForecast),('criterion',NS.TaskCriterion),('issue',NS.ProvisionalIssue)]:
        node=URIRef(str(root)+'/'+name);g.add((node,RDF.type,typ));g.add((root,NS.basedOn,node))
    for action,p in d['forecast']['probabilities'].items():
        node=URIRef(str(root)+'/forecast/'+action);g.add((node,RDF.type,NS.PredictedAction));g.add((node,NS.action,Literal(action)));g.add((node,NS.probability,Literal(p)));g.add((URIRef(str(root)+'/forecast'),NS.hasAction,node))
    for arg in proofs:g.add((root,NS.nativeAcceptedReason,URIRef(arg)))
    g.add((URIRef(str(root)+'/historical'),NS.observedRuns,Literal(d['forecast']['historical_runs'])))
    g.add((URIRef(str(root)+'/historical'),NS.observations,Literal(d['forecast']['historical_observations'])))
    g.add((URIRef(str(root)+'/recent'),NS.observations,Literal(d['forecast']['recent_observations'])))
    g.add((URIRef(str(root)+'/forecast'),NS.recentWeight,Literal(d['forecast']['recent_weight'])))
    g.add((root,NS.assumedDirectBenefit,Literal(d['assumed_direct_benefit'])))
    g.add((root,NS.interruptionCost,Literal(d['interruption_cost'])))
    g.add((root,NS.focus,Literal(d['focus'])));g.add((root,NS.reason,Literal(d['reason'])))
    g.add((root,NS.criterion,Literal(d['criterion']['criterion'])));g.add((root,NS.expectedRegret,Literal(d['estimated_regret'])))
    g.add((root,NS.anticipationEligible,Literal(d['anticipate'])));g.add((root,NS.evidenceDigest,Literal(d['forecast']['evidence_digest'])))
    for text in d['alternative_explanations']:g.add((root,NS.alternativeExplanation,Literal(text)))
    return sorted([str(s),str(p),o.n3()] for s,p,o in g)


def signal_for(decision,arm):
    signals=decision['signals'];balanced={a:sum(s[a] for s in signals.values())/len(signals) for a in decision['pair']}
    if arm in ('socratic_generic','socratic_focus_ignored'):return balanced
    focus=decision['untargeted_focus'] if arm=='socratic_untargeted' else decision['focus']
    return balanced if focus=='balanced_review' else signals[focus]


def wording(decision,arm):
    if arm=='direct':
        criterion='estimated mean reward' if decision['task']=='MAB' else 'estimated chance of reaching the block target'
        return 'Consider '+decision['recommendation'].upper()+' under the '+criterion+' criterion. The estimate and forecast remain uncertain.'
    focus=decision['untargeted_focus'] if arm=='socratic_untargeted' else decision['focus'] if arm in ('socratic_targeted','socratic_focus_ignored') else 'balanced_review'
    return {'balanced_review':('What do the reward evidence, recent experience and available alternatives suggest?' if decision['task']=='MAB' else 'How do immediate gains, the target gap and the chance of reaching the target compare?'),
            'repetition_review':'What evidence justifies switching again, compared with retaining the previously chosen option?',
            'evidence_review':'Which alternative has stronger support in the accumulated reward evidence?',
            'sampling_review':'What does the sampling history leave uncertain about these alternatives?',
            'target_gap_review':'Which alternative better supports reaching the target with the choices remaining?',
            'expected_gain_review':'Which alternative has the higher immediate expected gain?',
            'pressure_review':'How does the remaining target gap affect the gains you need?'}[focus]
