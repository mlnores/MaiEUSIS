"""Bounded delivery adjustments from public evidence; researcher-only schedule dose_matching."""
import copy
import math
from .records import fields,require,number
from .learning import summary

VERSION='bounded-delivery-0.1'
DEFAULTS={'enabled':True,'priority_bonus':.08,'minimum_uptake_lower':.25,
          'minimum_need_lower':.10,'minimum_improvement_lower':.025,
          'cooldown_reduction':1,'minimum_cooldown':3,'extra_per_block':1}


def settings(value=None):
    result={**DEFAULTS,**(value or {})};fields(result,list(DEFAULTS))
    require(type(result['enabled']) is bool,'Invalid proactive switch')
    for key in ('priority_bonus','minimum_uptake_lower','minimum_need_lower','minimum_improvement_lower'):
        require(number(result[key],0,1),'Invalid proactive bound')
    require(0<result['priority_bonus']<=.10,'Priority bonus must be small and positive')
    for key in ('cooldown_reduction','minimum_cooldown','extra_per_block'):
        require(type(result[key]) is int,'Invalid proactive count')
    require(result['cooldown_reduction']==1 and result['minimum_cooldown']==3 and result['extra_per_block']==1,
            'This version permits one extra opportunity per block and at most one trial of cooldown reduction')
    return result


def experiment(value=None):
    """Explicit research assignments; never accepted from a participant event."""
    result=copy.deepcopy(value or {'mode':'bounded'})
    fields(result,['mode'],['indices','source_sha256'])
    require(result['mode'] in {'reference','bounded','dose_matched'},'Unknown delivery experiment')
    if result['mode']=='dose_matched':
        fields(result,['mode','indices','source_sha256'])
        indices=result['indices']
        require(isinstance(indices,list) and all(type(i) is int and 1<=i<=192 for i in indices)
                and indices==sorted(set(indices)),'Invalid dose_matched trial schedule')
        require(all(b-a>=3 for a,b in zip(indices,indices[1:])),'Dose-matched schedule violates minimum spacing')
        h=result['source_sha256']
        require(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h),'Missing dose_matched source fingerprint')
    else:fields(result,['mode'])
    return result


def context(session,evaluation):
    config=settings(session['policy'].get('proactive'))
    assignment=experiment(session.get('delivery_experiment'))
    decisions={e['snapshot']['decision']['id']:e['snapshot']['decision'] for e in session['events']
               if 'decision' in e.get('snapshot',{})}
    delivered=[e['input'] for e in session['events'] if e['input'].get('kind')=='delivery' and e['input']['delivered']]
    block_start=((evaluation['index']-1)//8)*8+1
    in_block=[d for d in delivered if d['index']>=block_start]
    return {'version':VERSION,'configuration':config,'assignment':assignment,'preference':session['preference'],
            'base_cooldown':session['policy']['cooldown'][session['preference']],
            'threshold':session['policy']['threshold'],'fixed_interval':session['policy']['fixed_prompt_interval'],
            'since_delivery':evaluation['index']-delivered[-1]['index'] if delivered else None,
            'delivered_count':len(delivered),'block_deliveries':len(in_block),
            'block_extras':sum(bool(decisions[d['decision_id']].get('proactive_extra')) for d in in_block)}


def assess(task,evaluation,snapshot,intervention,enough,uptake):
    """Lower posterior bounds on criterion need and processing improvement.

    Before the final trial the criterion is *immediate* EV, not a claim about
    future target attainment. On the final trial it is target probability.
    The task supplies criterion values; no actor parameters or future offers enter.
    """
    from .tasks import get_task
    module=get_task(task);hook=getattr(module,'delivery_need',None)
    ctx=snapshot.get('delivery_context');empty={'qualified':False,'available':False,'priority_bonus':0.,'need':None}
    if not ctx or task!='TBS' or not hook:return empty
    config=ctx['configuration'];values=hook(evaluation)
    if values is None:return empty
    model=snapshot['participant']['online_task'];regret=[];improvement=[];weights=[]
    best=max(values['values'].values())
    for hypothesis in model['choice_hypotheses']:
        p=hypothesis['probabilities'];q=module.assistance_target(evaluation,p,intervention)
        before=sum(p[a]*v for a,v in values['values'].items())
        after=sum(q[a]*v for a,v in values['values'].items())
        regret.append(best-before);improvement.append(after-before);weights.append(hypothesis['weight'])
    need={'criterion':values['criterion'],'unit':values['unit'],
          'regret':summary(regret,weights),'processing_improvement':summary(improvement,weights)}
    fewer=snapshot['participant']['interaction'].get('reported_burden',{}).get('requests_for_fewer',0)
    qualified=(config['enabled'] and ctx['assignment']['mode']=='bounded' and enough and
               uptake['informative']>=snapshot['participant']['delivery_settings']['min_informative_exposures'] and
               uptake['interval'][0]>=config['minimum_uptake_lower'] and
               need['regret']['interval'][0]>=config['minimum_need_lower'] and
               need['processing_improvement']['interval'][0]>=config['minimum_improvement_lower'] and
               ctx['preference']!='infrequent' and not fewer)
    # A block has at most one actual override and at most the usual count + one.
    ceiling=math.ceil(8/ctx['base_cooldown'])+config['extra_per_block']
    available=qualified and ctx['block_extras']<config['extra_per_block'] and ctx['block_deliveries']<ceiling
    return {'qualified':bool(qualified),'available':bool(available),
            'priority_bonus':config['priority_bonus'] if available else 0.,'need':need}


def candidate_timing(candidate,evaluation,ctx):
    """The reference gate remains visible beside every proposed adjustment."""
    a=candidate['personalisation'];base=ctx['base_cooldown']+a['extra_cooldown']
    periodic=candidate['schedule']!='periodic' or evaluation['index']%ctx['fixed_interval']==0
    since=ctx['since_delivery'];reference_score=round(candidate['effective_usefulness']+candidate.get('support_adjustment',0.)-candidate['interruption_cost'],6)
    reference=periodic and (since is None or since>=base) and reference_score>=ctx['threshold'] and not a['redundant']
    pro=a['proactive'];config=ctx['configuration']
    cooldown=max(config['minimum_cooldown'],base-config['cooldown_reduction']) if pro['available'] else base
    # A frequent preference's existing two-trial spacing must not be lengthened.
    cooldown=min(base,cooldown)
    allowed=(periodic or pro['available']) and (since is None or since>=cooldown) and candidate['score']>=ctx['threshold'] and not a['redundant']
    if ctx['assignment']['mode']=='dose_matched':
        allowed=(dose_due(ctx,evaluation['index']) and ctx['preference']!='infrequent' and
                 (since is None or since>=3) and reference_score>=ctx['threshold'] and not a['redundant'])
        cooldown=3
    return {'reference_eligible':bool(reference),'eligible':bool(allowed),'cooldown':cooldown,
            'extra':bool(allowed and not reference and ctx['assignment']['mode']=='bounded')}


def paced_indices(count,total=192):
    """Research count control: regular slots determined only by the assigned count."""
    require(type(total) is int and 3<=total<=192,'Invalid count-control protocol length')
    require(type(count) is int and 0<=count<=total//3,'Invalid count-matched prompt budget')
    return [((2*j+1)*total)//(2*count)+1 for j in range(count)]


def dose_due(ctx,index):
    count=ctx['delivered_count'];slots=ctx['assignment']['indices']
    return count<len(slots) and index>=slots[count]
