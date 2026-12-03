import ast
import copy
import inspect
import json
import unittest

from socratic_prototype import anticipation as p
from socratic_prototype.anticipation_response import response_target


def history(n=40,alternating=True):
    return [dict(index=i+1,trial_id=f'obs_{i}',choice=('red3' if i%2 else 'red1') if alternating else 'red3',
                 timed_out=False,outcome=200,response_ms=600) for i in range(n)]


def evaluation(index=41):
    return dict(index=index,trial_id=f'ev_{index}',score=0,options=[dict(id=a,outcomes=[100,0,-100] if a.startswith('blue') else [200,0,-200]) for a in p.MAB])


def candidate(pair=('red3','red1')):
    return dict(comparisons=[dict(option_id=a) for a in pair],argument_evaluation='accepted',supporting_arguments=['https://example.org/proof'])


class AnticipationTest(unittest.TestCase):
    def test_historical_tendency_and_recent_reversal_affect_forecast(self):
        old=history(150);current=history(40,False);ev=evaluation()
        long=p.forecast('MAB',[old],current,ev,'long_only')['probabilities']
        recent=p.forecast('MAB',[old],current,ev,'recent_only')['probabilities']
        hybrid=p.forecast('MAB',[old],current,ev)['probabilities']
        self.assertGreater(recent['red3'],long['red3'])
        self.assertGreater(hybrid['red3'],long['red3'])
        self.assertLess(hybrid['red3'],recent['red3'])
        self.assertAlmostEqual(sum(hybrid.values()),1)

    def test_private_fields_and_profile_labels_cannot_change_decision(self):
        old=history(150);current=history();ev=evaluation();c=candidate()
        clean=p.decide('MAB',[old],current,ev,c)
        poisoned=lambda r:dict(r,actor_parameters={'alpha':1e9},latent_state=99,private_q=[1000]*6,profile='magic',future_outcome=200)
        other=p.decide('MAB',[[poisoned(r) for r in old]],[poisoned(r) for r in current],poisoned(ev),c)
        self.assertEqual(clean,other)
        self.assertNotIn('magic',str(other))

    def test_actor_objects_and_future_current_responses_are_rejected(self):
        with self.assertRaises(ValueError):p.rows(object())
        with self.assertRaises(ValueError):p.forecast('MAB',[history()],history(41),evaluation(41))

    def test_observer_cannot_import_execution_or_actor_modules(self):
        tree=ast.parse(inspect.getsource(p))
        modules=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertFalse(any(any(x in m for x in ('agents','simulation','reconstruction','anticipation_response')) for m in modules))

    def test_multiple_historical_sessions_and_no_omission_bridging(self):
        h=history(15);h[7].update(timed_out=True,choice='NO_RESPONSE')
        summary=p.tendency(h);self.assertEqual(summary['pairs'],12)
        f=p.forecast('MAB',[history(20),history(20,False)],history(),evaluation())
        self.assertEqual(f['historical_runs'],2);self.assertEqual(f['historical_observations'],40)

    def test_previous_option_must_be_in_supported_pair_for_repetition_focus(self):
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate(('blue1','blue2')))
        self.assertEqual(d['focus'],'balanced_review')
        self.assertLess(d['assumed_direct_benefit'],0)
        self.assertFalse(d['anticipate'])

    def test_target_attainment_is_not_immediate_expected_gain(self):
        ev=dict(index=8,trial_id='final',block=1,remaining=1,points=700,target=1000,multiplier=1,
                options=[dict(id='safe',amount=100,probability=.9),dict(id='risky',amount=350,probability=.2)])
        q,_=p.quality('TBS',[],ev)
        self.assertEqual(q,{'safe':0.,'risky':.2})
        self.assertGreater(100*.9,350*.2)

    def test_switching_tendency_can_select_evidence_without_an_inactive_retention_cue(self):
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate(('red3','blue1')))
        self.assertEqual(d['focus'],'repetition_review')
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate(('red1','blue1')))
        self.assertEqual(d['focus'],'evidence_review')

    def test_reasoning_graph_contains_provenance_and_alternatives(self):
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate())
        graph=str(d['reasoning_graph'])
        for name in ('EstablishedProfile','RecentObservationWindow','NextActionForecast','nativeAcceptedReason','alternativeExplanation'):
            self.assertIn(name,graph)
        self.assertEqual(d,json.loads(json.dumps(d)))

    def test_ignored_prompt_and_ignored_focus_controls(self):
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate());base={a:1/6 for a in p.MAB}
        for arm in p.ARMS:self.assertEqual(response_target(base,d,arm,'ignored'),base)
        for scenario in p.SCENARIOS:
            self.assertEqual(response_target(base,d,'socratic_generic',scenario),response_target(base,d,'socratic_focus_ignored',scenario))

    def test_processing_can_harm_and_misdirected_is_not_forced_to_lose(self):
        d=p.decide('MAB',[history(150)],history(),evaluation(),candidate());d['focus']='repetition_review'
        d['signals']['repetition_review']={'red3':1.,'red1':-1.};base={a:1/6 for a in p.MAB}
        review=response_target(base,d,'socratic_targeted','review');wrong=response_target(base,d,'socratic_targeted','misdirected')
        self.assertGreater(review['red3'],wrong['red3'])
        # Evaluator truth can oppose the public estimate: no guaranteed gain.
        truth={'red3':-200,'red1':200}
        self.assertLess(sum(review[a]*truth[a] for a in truth),sum(wrong[a]*truth[a] for a in truth))


if __name__=='__main__':unittest.main()
