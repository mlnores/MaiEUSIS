import json
from pathlib import Path
import sys
import tempfile
import unittest
from html.parser import HTMLParser

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report_data as data
import report_analysis as analysis
import render_report
import numpy as np


class ScriptData(HTMLParser):
    def __init__(self):super().__init__();self.in_data=False;self.text=''
    def handle_starttag(self,tag,attrs):
        if tag=='script' and dict(attrs).get('id')=='report-data':self.in_data=True
    def handle_endtag(self,tag):
        if tag=='script':self.in_data=False
    def handle_data(self,text):
        if self.in_data:self.text+=text


class ReportTests(unittest.TestCase):
    def test_paired_cancellation_preserves_exact_target_ties(self):
        p={'values':{'TBS':{'A':[11,10,11,10,11,10],'E':[10,11,10,11,10,11]}}}
        self.assertEqual(analysis.person_effect(p,'TBS','E','A'),0.)

    def test_native_task_units_remain_separate(self):
        p={'values':{'MAB':{'A':[100]*6,'E':[200]*6},'TBS':{'A':[10]*6,'E':[11]*6}}}
        self.assertEqual(analysis.person_effect(p,'MAB','E','A'),100.)
        self.assertAlmostEqual(analysis.person_effect(p,'TBS','E','A'),100/24)

    def test_bootstrap_uses_paired_differences(self):
        a=np.array([0.,100.,200.,300.]);b=a+20
        indices=np.random.default_rng(42).integers(0,4,(20000,4))
        result=analysis.interval(b-a,indices)
        self.assertEqual(result['ci95'],[20.,20.]);self.assertEqual(result['improved'],4)

    def test_immutable_source_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'value.txt').write_text('original')
            m=data.seal({'engineering':False,'configuration':{}})
            data.write(root/'manifest.json',m)
            data.write(root/'VERIFICATION.json',data.seal({'verified':True,'manifest_sha256':m['sha256'],
                'full_jobs_replayed':360,'files_sha256':{'value.txt':data.sha(root/'value.txt')}}))
            data.write(root/'status.json',{'status':'complete','verified':True})
            data.write(root/'summary.json',data.seal({'groups':[]}));data.write(root/'participants.json',[])
            (root/'inputs').mkdir();data.write(root/'inputs/participants.json',[])
            data.source(root)
            (root/'value.txt').write_text('changed')
            with self.assertRaises(ValueError):data.source(root)

    def test_html_data_roundtrip_and_embedded_end_tag(self):
        result={'cohort_sizes':{'all':60},'note':'</script><private>','participants':[]}
        document=render_report.html_report(result);parser=ScriptData();parser.feed(document)
        self.assertEqual(json.loads(parser.text),result)
        self.assertNotIn('</script><private>',document)

    def test_ten_pairs_cover_every_condition_pair(self):
        observed={frozenset(pair) for pair in data.PAIRS}
        self.assertEqual(len(observed),10)
        self.assertEqual(observed,{frozenset((a,b)) for a in data.CONDITIONS for b in data.CONDITIONS if a!=b})


if __name__=='__main__':unittest.main()
