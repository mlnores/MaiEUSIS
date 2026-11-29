"""Scientific aggregation and immutable input/manifest boundaries."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import switching_content_pilot as p


def inputs(folder):
    actors=[]
    for i in range(60):
        actors.append({'id':f'person_{i:03}', 'original_profile':p.PROFILES[i%4],
                       'provenance':{'source_id':f'P{i:03}','split':'development' if i<16 else 'evaluation'}})
    rows={'MAB':{},'TBS':{}}
    for a in actors:
        rows['MAB'][a['id']]=[{'index':i+1,'choice':'blue1' if i%2 else 'blue2','outcome':100,'timed_out':False} for i in range(200)]
        rows['TBS'][a['id']]=[{'index':i+1,'choice':'safe','timed_out':False} for i in range(192)]
    p.write(folder/'participants.json',actors);p.write(folder/'observations.json',rows)
    for v in ('H','OH'):
        p.write(folder/f'MAB-{v}-full.json',p.seal({'variant':v,'role':'full','cutoff':200,'manifest_sha256':'source',
                                                'actors':{a['id']:{'converged':True} for a in actors}}))
    names=('participants.json','observations.json','MAB-H-full.json','MAB-OH-full.json')
    p.write(folder/'PROVENANCE.json',{'dynamic_manifest_sha256':'source','inputs_sha256':{n:p.sha(folder/n) for n in names}})


class SwitchingPilotTest(unittest.TestCase):
    def test_changed_source_is_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as d,patch.object(p,'implementation',return_value={'test':'fixed'}):
            root=Path(d);inputs(root/'inputs');p.prepare(root/'out',root/'inputs',True)
            p.load(root/'out')
            path=root/'out/inputs/observations.json';path.write_text(path.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'Frozen input changed'):p.load(root/'out')

    def test_wrong_fit_role_is_not_accepted_as_a_full_reconstruction(self):
        with tempfile.TemporaryDirectory() as d,patch.object(p,'implementation',return_value={'test':'fixed'}):
            root=Path(d);inputs(root/'inputs')
            path=root/'inputs/MAB-H-full.json';fit=p.checked(p.read(path));fit.pop('sha256');fit['role']='train';p.write(path,p.seal(fit))
            with self.assertRaisesRegex(ValueError,'fit role'):p.prepare(root/'out',root/'inputs',True)

    def test_slots_then_repeats_then_people_and_zero_effect_for_skipped_slots(self):
        actors=[{'id':x,'original_profile':p.PROFILES[j],'provenance':{'split':'development'}} for j,x in enumerate(('person1','person2'))]
        m={'sha256':'manifest','engineering':True,'configuration':{'repeats':2}}
        def job(path):
            name=path.name;identity=name.split('-r')[0];repeat=int(name.split('-r')[1].split('.')[0]);anchors=[]
            for task,v in (('MAB','H'),('MAB','OH'),('TBS','legacy')):
                for slot in (0,1):
                    delivered=identity=='person2' or slot==0
                    effects=[]
                    if delivered:
                        for style in p.STYLES:
                            for strength in p.STRENGTHS:
                                delta=(2 if identity=='person1' else -2)*(repeat+1)
                                for content in p.response.CONTENTS:
                                    value=delta if content=='individual_targeted' and task=='MAB' and style=='socratic' and strength>0 else 0.
                                    effects.append({'style':style,'strength':strength,'content':content,
                                                    **{key:value for key in ('expected_immediate_gain','immediate_gain','final_primary',
                                                                             'expected_immediate_gain_minus_A','immediate_gain_minus_A','final_primary_minus_A')}})
                    anchors.append({'task':task,'actor_variant':v,'delivered':delivered,'effects':effects})
            return p.seal({'manifest_sha256':'manifest','coverage':{},'anchors':anchors})
        with patch.object(p,'load',return_value=(m,actors)),patch.object(p,'read_gz',side_effect=job):
            out=p.summarize(Path('unused'),False)
        select=lambda r:r['task']=='MAB' and r['actor_variant']=='H' and r['style']=='socratic' and r['strength']==.5 and r['contrast']=='individual_targeted-task_aware' and r['metric']=='final_primary'
        one=next(r for r in out['individual'] if select(r) and r['participant']=='person1')
        two=next(r for r in out['individual'] if select(r) and r['participant']=='person2')
        group=next(r for r in out['groups'] if select(r) and r['profile']=='all')
        self.assertEqual(one['mean_effect'],1.5);self.assertEqual(two['mean_effect'],-3)
        self.assertEqual(one['scheduled_slots'],4);self.assertEqual(one['matched_deliveries'],2)
        self.assertEqual(group['mean_effect'],-.75);self.assertEqual(group['actors'],2)
        self.assertEqual(group['better'],1);self.assertEqual(group['worse'],1)
        self.assertTrue(all(r['mean_effect']==0 and r['structural_control'] for r in out['individual']
                            if r['task']=='TBS' and r['contrast']=='individual_targeted-task_aware'))


if __name__=='__main__':unittest.main()
