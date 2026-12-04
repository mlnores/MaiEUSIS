"""Closed-loop TBS sessions differing only in the public assistant observer."""
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'deployment/proactive-tbs-style'))
sys.path.insert(0,str(ROOT/'deployment/tbs-observer-streak'))
import tbs_style_study as parent
import streak_model as streak

policy=parent.policy
OBSERVERS=('current','challenger')


def observer(historical,selection,fit):
    if selection=='current':return policy.retained.ContextForecast(historical)
    if selection!='challenger' or fit['features']!=list(streak.names('last_outcome')):
        raise ValueError('Frozen latest-outcome assistant required')
    return streak.Forecast(historical,'last_outcome',fit['coefficients'],continuation=False)


def case(identity,condition,*,scenario='review',schedule=None,fixed_focus=False,share=.5):
    return {'id':identity,'condition':condition,'scenario':scenario,'schedule':schedule,
            'fixed_focus':fixed_focus,'direct_share':share}


def run(data,cfg,who,repeat,selection,spec):
    condition=spec['condition'];_,personal=policy.CONDITIONS[condition]
    seed=f'{cfg["seed"]}:{who}:{repeat}:TBS';sid='style_'+parent.digest([who,repeat,'TBS'])[:20]
    historical=data['public'][who]['TBS']
    fitted=data['private'][who]['TBS']
    actor=parent.old.previous.TBSActor('state_ridge10',fitted['parameters'],fitted['omission'],seed,sid)
    predictor=observer(historical,selection,data['assistant']['people'][who]['last_outcome'])
    context=policy.PublicContext(historical)
    recipient,memory=(policy.Processing('TBS',spec['direct_share']) for _ in range(2))
    trials=[];cues=[];processing=[];audit=[];scores=[];raw_scores=[]
    while not actor.env.done:
        event=actor.evaluation();index=event['index']
        public=parent.old.policy.observer.evaluation('TBS',event)
        raw=predictor.predict(public)
        forecast,_=memory.apply(index,raw,event=public)
        candidate=policy.decide('TBS',index,context.view(),public,forecast,None,
                                 cues[-1]['index'] if cues else None,len(cues))
        if condition=='A':deliver=False
        elif spec['schedule'] is not None:deliver=index in spec['schedule']
        elif personal:deliver=candidate['gate']['deliver']
        else:deliver=index in cfg['slots']['TBS']
        # Public decision is complete. Private quantities below are evaluator/
        # recipient execution only and never update the assistant or its gate.
        baseline=actor.baseline()
        silent,_=recipient.apply(index,baseline,event=public)
        quality=candidate['quality'];best=max(quality.values())
        regret=sum(silent[a]*(best-quality[a]) for a in quality)
        audit.append({'index':index,'block':public['block'],'remaining':public['remaining'],
                      'delivered':bool(deliver),'risk_gate':candidate['risk']['wants_intervention'],
                      'eligible_gate':candidate['gate']['deliver'],
                      'evidence_sufficient':candidate['risk']['evidence_sufficient'],
                      'cooldown_ok':candidate['gate']['cooldown_ok'],'budget_ok':candidate['gate']['budget_ok'],
                      'predicted_regret':candidate['risk']['expected_regret'],'true_silent_regret':regret,
                      'true_need':bool(regret>=policy.TBS_SETTINGS['expected_regret']),
                      'predicted_poor_mass':candidate['risk']['poor_choice_mass'],
                      'true_silent_poor_mass':sum(silent[a] for a in quality if best-quality[a]>1e-12),
                      'recommendation_true_regret':best-quality[candidate['recommendation']],
                      'quality':dict(quality),'observer_forecast':forecast,'private_silent_distribution':silent,
                      'benchmark':'Public offer law/ideal future choices; not actual participant continuation.'})
        if deliver:
            candidate=copy.deepcopy(candidate)
            candidate['focus']=('target_gap_review' if spec['fixed_focus'] and personal else
                                candidate['focus'] if personal else 'balanced_review')
            candidate['delivery_basis']=('offline_fixed_focus_yoke' if spec['schedule'] is not None else
                                         'proactive_TBS_risk_gate' if personal else 'common_scheduled_review')
            if candidate['delivery_basis']!='proactive_TBS_risk_gate':
                candidate['reason']='Review delivered by '+candidate['delivery_basis']+'; individual risk is a shadow diagnostic.'
            candidate['reasoning_graph']=policy.dossier(candidate)
            recipient.receive(candidate,condition,spec['scenario'])
            memory.receive(candidate,condition,'review')
            cues.append({'index':index,'decision':candidate,'message':policy.message(candidate,condition)})
        executed,trace=recipient.apply(index,baseline,event=public)
        audit[-1]['current_choice_benchmark_change']=sum((executed[a]-silent[a])*quality[a] for a in quality)
        audit[-1]['choice_tv_from_new_prompt']=.5*sum(abs(executed[a]-silent[a]) for a in quality)
        if trace is not None:processing.append({'index':index,'new_prompt':bool(deliver),'trace':trace})
        actor.step(executed)
        row=parent.old.models.public_row(actor.history[-1])
        if not deliver:
            score=parent.old.models.score_prediction(forecast,row,tuple(forecast))
            if score is not None:
                scores.append(score);raw_scores.append(parent.old.models.score_prediction(raw,row,tuple(raw)))
        trials.append({**row,'raw_forecast':raw,'silent_forecast':forecast,'new_prompt':bool(deliver)})
        predictor.observe(row);context.observe(row)
    indices=[c['index'] for c in cues]
    if condition=='A':parent.require(not indices,'A received advice')
    elif spec['schedule'] is not None:parent.require(indices==spec['schedule'],'Yoke times changed')
    elif personal:
        parent.require(len(indices)<=policy.SETTINGS['maximum_prompts'] and
                       all(b-a>=policy.SETTINGS['cooldown_trials'] for a,b in zip(indices,indices[1:])), 'Timing limits violated')
        parent.require(all(c['decision']['focus']=='target_gap_review' for c in cues),'Native personal focus changed')
    else:parent.require(indices==cfg['slots']['TBS'],'Generic schedule changed')
    return {'observer':selection,'case':spec,'metrics':parent.old.previous.metrics('TBS',actor),
            'signature':parent.old.previous.signature(actor.history),'trials':trials,'cues':cues,
            'private_processing':processing,'evaluator_only_gate_audit':audit,
            'silent_prediction':parent.old.prediction_metrics(scores),'raw_silent_prediction':parent.old.prediction_metrics(raw_scores),
            'exposure':{'prompts':len(cues),'sum_strength':sum(r['trace']['strength'] for r in processing),
                        'sum_tv':sum(r['trace']['tv'] for r in processing)}}


def run_case(data,cfg,who,repeat,check_parent=False):
    group={};sessions=[]
    def execute(selection,spec):
        result=run(data,cfg,who,repeat,selection,spec)
        group[selection,spec['id']]=result;sessions.append(result);return result
    for selection in OBSERVERS:
        for condition in policy.CONDITIONS:
            execute(selection,case(condition,condition,scenario='unassisted' if condition=='A' else 'review'))
        for scenario in ('ignored','misdirected'):
            for condition in ('E','F'):execute(selection,case(condition+'_'+scenario,condition,scenario=scenario))
        e=[c['index'] for c in group[selection,'E']['cues']]
        f=[c['index'] for c in group[selection,'F']['cues']]
        execute(selection,case('C_on_E','C',schedule=e))
        execute(selection,case('D_on_F','D',schedule=f))
        execute(selection,case('F_on_E','F',schedule=e,fixed_focus=True))
        execute(selection,case('E_on_F','E',schedule=f,fixed_focus=True))
    for selection,other in (('current','challenger'),('challenger','current')):
        for condition in ('E','F'):
            times=[c['index'] for c in group[other,condition]['cues']]
            yoked=execute(selection,case(condition+'_other_clock',condition,schedule=times,fixed_focus=True))
            parent.require(yoked['signature']==group[other,condition]['signature'] and yoked['metrics']==group[other,condition]['metrics'],
                           'Observer affected recipient beyond timing under fixed content')
    a=group['current','A']
    for condition in ('A','C','D'):
        parent.require(group['current',condition]['signature']==group['challenger',condition]['signature'] and
                       group['current',condition]['metrics']==group['challenger',condition]['metrics'],'Observer changed A/C/D behaviour')
    parent.old.check_reference(data,cfg,who,repeat,'TBS','state_ridge10',a)
    expected=data['references']['jobs'][who+'-r'+str(repeat)]['TBS']
    for condition in ('A','C','D'):
        parent.require(group['current',condition]['signature']==expected[condition]['signature'] and
                       group['current',condition]['metrics']==expected[condition]['metrics'],'Old A/C/D changed')
    omission=[r['timed_out'] for r in a['trials']]
    for result in sessions:
        parent.require([r['timed_out'] for r in result['trials']]==omission,'Assistance changed omissions')
        if result['case']['scenario']=='ignored':parent.require(result['signature']==a['signature'],'Ignored assistance changed A')
    if check_parent:
        for condition in policy.CONDITIONS:
            old=parent.run_session(data,cfg,who,repeat,'TBS','state_ridge10','contextual',
                                   parent.describe_case(condition,condition,scenario='unassisted' if condition=='A' else 'review'))
            now=group['current',condition]
            parent.require(old['signature']==now['signature'] and old['metrics']==now['metrics'],'Current-observer fork changed')
            parent.require([c['index'] for c in old['cues']]==[c['index'] for c in now['cues']],'Current policy timing changed')
            parent.require([r['raw_forecast'] for r in old['trials']]==[r['raw_forecast'] for r in now['trials']],'Current raw forecasts changed')
    parent.require(len(sessions)==30,'Expected thirty TBS sessions')
    return {'participant':who,'repeat':repeat,'sessions':sessions,
            'checks':{'common_A_C_D_exact':True,'old_A_C_D_exact':True,'omissions_unchanged':True,
                      'ignored_equals_A':True,'fixed_clock_observer_effect_zero':True,'parent_replayed':check_parent}}
