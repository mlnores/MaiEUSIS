"""Common-60 exclusions and content comparisons that cannot alter delivery or rho."""
import copy
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from socratic_prototype import content_probes as probes,adaptive_support as support,research_cohort as cohort
from socratic_prototype.assistance_response import apply
from socratic_prototype.records import ValidationError
import needs_cohort_60_pilot as runner
ROOT=Path(__file__).resolve().parents[1]


class CohortTest(unittest.TestCase):
    def test_common60_excludes_entire_people_from_both_tasks(self):
        config,study,actors,_=runner.load_plan(ROOT/'docs/simulation/needs-cohort-60.json')
        runner.validate_plan(config,actors)
        self.assertEqual(len(actors),60);self.assertEqual(len(actors)*config['repeats'],360)
        self.assertEqual(len(actors)*config['repeats']*2*len(runner.ARMS),6480)
        self.assertFalse({'E002','E003'}&{a['provenance']['source_id'] for a in actors})
        obs=json.loads((ROOT/'socratic_prototype/data/empirical_20261105_v2/observations.json').read_text())
        audit=cohort.evidence(obs)
        self.assertEqual(audit['historical_unknown_choices'],{'E002':67,'E003':71})
        self.assertEqual(audit['retained_tbs_unknown_choices'],0)
        self.assertEqual(audit['retained_tbs_trials'],11520)

    def test_original_profiles_and_mab_problem_groups_are_not_refitted(self):
        _,_,actors,_=runner.load_plan(ROOT/'docs/simulation/needs-cohort-60.json')
        original=runner.pilot.read(ROOT/'socratic_prototype/data/empirical_20261105_v2/participants.all.json')
        old={a['id']:a for a in original}
        self.assertTrue(all(a==old[a['id']] for a in actors))
        for profile,count in [('Dual-regime',10),('Low-expression',7)]:
            self.assertEqual(sum(a['original_profile']==profile for a in actors),count)


class ProcessingTest(unittest.TestCase):
    def intervention(self,style='socratic',focus='evidence_comparison'):
        return {'task':'MAB','style':style,'personalised':False,'issue':'common_issue',
            'needs_support':{'focus':focus},'recommendation':{'option_id':'blue1'} if style=='direct' else None,
            'comparisons':[{'option_id':'blue1','details':{'estimated_value':100}},
                           {'option_id':'red1','details':{'estimated_value':0}}]}

    def test_response_depends_on_content_not_personalized_label(self):
        base={'blue1':.1,'red1':.7,'blue2':.2}
        generic=self.intervention();tailored=copy.deepcopy(generic);tailored['personalised']=True
        tailored['needs_support']['mode']='needs_focused'
        self.assertEqual(probes.response_target({},base,generic),probes.response_target({},base,tailored))

    def test_one_shared_map_can_help_or_hurt_and_uses_no_hidden_values(self):
        base={'blue1':.1,'red1':.9};ev={}
        a=probes.response_target(ev,base,self.intervention(focus='evidence_comparison'))
        b=probes.response_target(ev,base,self.intervention(focus='sampling_balance'))
        self.assertGreater(b['blue1'],a['blue1'])
        # Sharper attention helps only if the observed ranking is truly useful.
        self.assertGreater(b['blue1']*100,a['blue1']*100)
        self.assertLess(b['red1']*100,a['red1']*100)
        self.assertNotIn('true_probabilities',self.intervention())

    def test_reference_response_has_no_artificial_tailoring_advantage(self):
        base={'blue1':.1,'red1':.9};a=self.intervention();b=self.intervention(focus='sampling_balance')
        self.assertEqual(probes.response_target({},base,a,'reference'),probes.response_target({},base,b,'reference'))

    def test_direct_wording_only_effect_is_structurally_zero(self):
        base={'blue1':.1,'red1':.9}
        a=self.intervention('direct');b=self.intervention('direct','sampling_balance')
        qa=probes.response_target({},base,a);qb=probes.response_target({},base,b)
        self.assertEqual(qa,qb)
        self.assertEqual(apply(base,a,probes.PARAMETERS,qa)[0],apply(base,b,probes.PARAMETERS,qb)[0])

    def test_zero_receptiveness_ignores_both_content_variants(self):
        base={'blue1':.1,'red1':.9};parameters={**probes.PARAMETERS,'responsiveness':0}
        for focus in support.FOCI['MAB']:
            i=self.intervention(focus=focus);q=probes.response_target({},base,i)
            self.assertEqual(apply(base,i,parameters,q)[0],base)


if __name__=='__main__':unittest.main()
