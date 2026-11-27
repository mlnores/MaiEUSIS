"""Same-state, same-delivery content comparison on unassisted public prefixes.

These one-step counterfactuals never feed back into the anchor or observer. They
identify effects conditional on the stated processing model, not human effects
or full-session compensation. No evaluator truth enters focus selection.
"""
import copy
from .records import require
from . import adaptive_support as support
from .recommendations import structured
from .assistance_response import apply,conditional_preferences
from .tasks import get_task
from .simulation import select,uniform

VERSION='matched-state-content-0.1'
VARIANTS=('task_aware','needs_focused','untargeted_focus')
PROCESSING=('shared_content','reference')
PARAMETERS={'responsiveness':.6,'reactance':0.,'distraction':0.,'omission_probability':0.}


def response_target(evaluation,base,intervention,processing='shared_content'):
    """ONE map for all labels. The label/personalised flag is never inspected."""
    if intervention['style']=='direct':
        return conditional_preferences(base,[intervention['recommendation']['option_id']])
    if processing=='reference':
        stripped=copy.deepcopy(intervention);stripped.pop('needs_support',None)
        return get_task(intervention['task']).assistance_target(evaluation,base,stripped)
    require(processing=='shared_content','Unknown matched content response')
    focus=intervention['needs_support']['focus']
    if intervention['task']=='MAB':
        import math
        # Authored attention sensitivity, applied identically to generic,
        # personalized and untargeted focus choices. No fitted human claim.
        temperatures={'evidence_comparison':100.,'sampling_balance':50.,'change_review':200.}
        t=temperatures[focus];pairs=intervention['comparisons']
        logits={c['option_id']:c['details']['estimated_value']/t for c in pairs};top=max(logits.values())
        values={a:math.exp(v-top) for a,v in logits.items()};total=sum(values.values())
        return {a:values.get(a,0)/total for a in base}
    # The same displayed-evidence rule applies regardless of who selected focus.
    if focus=='expected_gain' and evaluation['remaining']>1:
        raw={o['id']:o['probability']*o['amount'] for o in evaluation['options']}
        total=sum(raw.values());return {a:raw[a]/total for a in base}
    stripped=copy.deepcopy(intervention);stripped.pop('needs_support',None)
    if focus=='target_gap' and evaluation['remaining']>1:
        stripped['issue']='target_gap_review'
    return get_task(intervention['task']).assistance_target(evaluation,base,stripped)


def content_set(task,style,candidate,evaluation,public_context,seed):
    """All variants share recommendation, comparisons and graph proofs."""
    need=support.select(task,evaluation,public_context)
    default='evidence_comparison' if task=='MAB' else 'final_multiplier' if evaluation['remaining']==1 else 'expected_gain'
    available=list(support.FOCI['MAB']) if task=='MAB' else ['final_multiplier'] if evaluation['remaining']==1 else ['expected_gain','target_gap']
    random_focus=available[min(len(available)-1,int(uniform(seed,'content-focus',evaluation['index'],style)*len(available)))]
    result={}
    for label,focus in zip(VARIANTS,(default,need['focus'] or default,random_focus)):
        c=copy.deepcopy(candidate);metadata={**need,'focus':focus,'processing':'content','mode':label,'delivery_adjustment':0.}
        support.decorate(c,metadata,task,style)
        condition=('C' if style=='direct' else 'D') if label!='needs_focused' else ('E' if style=='direct' else 'F')
        i=structured(task,condition,c)
        result[label]={'intervention':i,'message':c['messages'][0],'focus':focus}
    return result


def evaluate(evaluation,base,omission,env,contents,seed,style):
    """Evaluator-only potential one-step outcomes; no branch updates the anchor."""
    from .tasks.mab import ARMS
    before=(copy.deepcopy(env.evaluator_state()),copy.deepcopy(env.metrics()),env.index)
    values={};result={}
    if 'score' in evaluation:  # MAB
        state=env.evaluator_state()
        values={a:sum(p*v for p,v in zip(ps,options['outcomes'])) for a,ps,options in zip(ARMS,state['probabilities'],evaluation['options'])}
    else:values={o['id']:o['probability']*o['amount'] for o in evaluation['options']}
    for processing in PROCESSING:
        result[processing]={}
        for label,item in contents.items():
            intervention=item['intervention'];q=response_target(evaluation,base,intervention,processing)
            p,effect=apply(base,intervention,PARAMETERS,q)
            choice=select(p,uniform(seed,'content-choice',evaluation['index'],style))
            if uniform(seed,'content-omission',evaluation['index'],style)<omission:choice='NO_RESPONSE'
            branch=copy.deepcopy(env);fb=branch.outcome(evaluation,choice)
            expected=(1-omission)*sum(p[a]*v for a,v in values.items()) + omission*(-200 if 'score' in evaluation else 0)
            final=None
            if 'remaining' in evaluation and evaluation['remaining']==1:
                chance={o['id']:o['probability']*float((evaluation['points']+o['amount'])*evaluation['multiplier']>=evaluation['target'])+
                        (1-o['probability'])*float(evaluation['points']>=evaluation['target']) for o in evaluation['options']}
                final=(1-omission)*sum(p[a]*v for a,v in chance.items())+omission*float(evaluation['points']>=evaluation['target'])
            result[processing][label]={'probabilities':p,'processing_target':q,'choice':choice,'realized_gain':fb['outcome'],
                'expected_immediate_gain':expected,'final_target_probability':final,'responsiveness':.6}
    require(before==(env.evaluator_state(),env.metrics(),env.index),'Content probe changed its anchor environment')
    return result


def probe(session,evaluation,snapshot,observer,public_history,prior,base,omission,env):
    """Shared opportunities every fourth trial; shared graph gate from the anchor."""
    if evaluation['index']%4:return []
    from .intervention_policy import candidates
    profile=session['calibration_sources'][session['task']]['profile']
    config={'version':support.VERSION,'mode':'needs','prior':prior,'processing':'content'}
    public_session={**session,'condition':'F','phase':'assisted','support_configuration':config,'calibration_profile':profile}
    public_context={'environment':copy.deepcopy(snapshot['environment']),'participant':{
        'support_context':support.context(public_session,public_history),
        'online_task':{'prediction':observer.predict(evaluation),'choice_updates':observer.updates}}}
    rows=[]
    for style,condition in [('direct','C'),('socratic','D')]:
        # No individualized score, bonus, cooldown, uptake or redundancy gate.
        shared={**session,'condition':condition}
        options=candidates(shared,evaluation,snapshot)
        c=next((c for c in options if c['hypothesis'] is None and c['argument_evaluation']=='accepted' and c['timing']['eligible']),None)
        row={'version':VERSION,'task':session['task'],'index':evaluation['index'],'style':style,'opportunity':True,
             'delivered':c is not None,'delivered_variants':{k:c is not None for k in VARIANTS},
             'public_context':public_context,'evaluation':copy.deepcopy(evaluation),'contents':{},'effects':{},
             'common_delivery':{'interval':4,'individualized_scheduling':False,'candidate':copy.deepcopy(c)}}
        if c:
            args={a['id']:a for a in snapshot['graph_argumentation']['arguments']}
            require(all(args[a]['label']=='accepted' for a in c['supporting_arguments']),'Probe lacks accepted common proofs')
            row['contents']=content_set(session['task'],style,c,evaluation,public_context,env.seed)
            row['effects']=evaluate(evaluation,base,omission,env,row['contents'],env.seed,style)
        rows.append(row)
    return rows


def verify(rows,run,actor,profile,prior,make_environment):
    """Rebuild public observer/prefix and numeric probes; never trust saved focus."""
    task=run['task'];env=make_environment(task,'short' if len(run['trials']) in (24,40) else 'full',run['environment_seed'])
    observer=get_task(task).participant_observer(profile);history=[];index={(r['index'],r['style']):r for r in rows}
    require(len(index)==len(rows)==2*(len(run['trials'])//4),'Missing or duplicate fixed probe opportunity')
    for t in run['trials']:
        ev=env.evaluation(run['session_id'],t['index'])
        for style in ('direct','socratic'):
            if ev['index']%4:continue
            r=index[ev['index'],style];require(r['evaluation']==ev,'Probe state differs from anchor')
            require(r['delivered_variants']=={k:r['delivered'] for k in VARIANTS},'Content-dependent delivery')
            ctx=r['public_context'];require(ctx['environment']==get_task(task).environment(history,ev,run['_policy'],{**ev,'remaining_decisions':len(run['trials'])-len(history)}),'Probe uses a different public environment')
            require(ctx['participant']['online_task']=={'prediction':observer.predict(ev),'choice_updates':observer.updates},'Probe forecast differs from unaided public prefix')
            fake={'support_configuration':{'version':support.VERSION,'mode':'needs','prior':prior,'processing':'content'},'condition':'F','phase':'assisted','task':task,'calibration_profile':profile}
            require(ctx['participant']['support_context']==support.context(fake,history),'Probe profile/history differs')
            if r['delivered']:
                candidate=r['common_delivery']['candidate']
                contents=content_set(task,style,candidate,ev,ctx,env.seed)
                require(contents==r['contents'],'Content selection changed')
                outcome=evaluate(ev,t['baseline_probabilities'],actor['baseline_omission'][task],env,contents,env.seed,style)
                require(outcome==r['effects'],'Content response differs from the common model')
            else:require(not r['contents'] and not r['effects'],'A skipped opportunity has counterfactual deliveries')
        fb=env.outcome(ev,t['choice']);observer.observe(ev,fb,True);history.append({**fb,**get_task(task).history_context(ev)})


def summarize(rows):
    """Sufficient within-repeat sums; averaging is at actor level, not trial level."""
    out=[]
    for style in ('direct','socratic'):
        selected=[r for r in rows if r['style']==style];delivered=[r for r in selected if r['delivered']]
        for processing in PROCESSING:
            for baseline in ('task_aware','untargeted_focus'):
                for metric in ('expected_immediate_gain','realized_gain','final_target_probability'):
                    v=[r['effects'][processing]['needs_focused'][metric]-r['effects'][processing][baseline][metric] for r in delivered
                        if r['effects'][processing]['needs_focused'][metric] is not None]
                    if v:out.append({'style':style,'processing':processing,'contrast':'needs_focused-'+baseline,'metric':metric,
                        'opportunities':len(selected),'matched_deliveries':len(delivered),'evaluated_states':len(v),'sum_effect':sum(v)})
    return out
