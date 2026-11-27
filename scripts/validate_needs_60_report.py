#!/usr/bin/env python3
"""Validate published report data, assets and script syntax without simulations."""
import argparse
import collections
import hashlib
import json
import math
import re
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path


def read(p):return json.loads(Path(p).read_text())


class Inspect(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.links=[];self.external=[];self.scripts=[];self.current=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if a.get('id'):self.ids.append(a['id'])
        if tag=='a' and a.get('href'):self.links.append(a['href'])
        if tag=='script':
            if a.get('src'):self.external.append(a['src'])
            self.current=[]
    def handle_endtag(self,tag):
        if tag=='script' and self.current is not None:self.scripts.append(''.join(self.current));self.current=None
    def handle_data(self,data):
        if self.current is not None:self.current.append(data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);args=p.parse_args();root=args.report.resolve()
    d=read(root/'data/analysis.json');a=d['assistance'];audit=read(root/'audit/audit.json');coverage=read(root/'audit/baseline_and_probe_coverage.json')
    assert audit['complete'] and audit['counts']['comparisons']==6480 and audit['counts']['trials']==1411200
    assert coverage['independent_A_trajectories_verified']==720
    assert {int(k.split('|')[0]) for k in coverage['tbs_probe_remaining_choices']}=={1,5}
    assert len(d['absolute_individual'])==1080 and len(a['individual_results'])==2040
    assert len({r['participant'] for r in d['absolute_individual']})==60
    assert not any(x['participant'] in ('reconstructed_E002','reconstructed_E003') for x in d['absolute_individual'])
    for r in a['groups']:assert r['better']+r['same']+r['worse']==r['participants']
    for r in d['rank_counts']:assert math.isclose(sum(r['rank_'+str(i)] for i in range(1,10)),60)
    for r in a['content_probe_analysis']['individual']:
        assert r['matched_prompt_count_difference']==0
        if r['style']=='direct' or r['processing']=='reference':assert r['mean_effect']==0
    assert audit['focus_counts'].get('TBS|socratic|needs_focused|target_gap',0)==0
    absolute={(r['participant'],r['task'],r['condition']):r for r in d['absolute_individual']}
    for r in a['individual_results']:
        left,right=r['contrast'].split('-')
        expected=absolute[(r['participant'],r['task'],left)]['mean_primary']-absolute[(r['participant'],r['task'],right)]['mean_primary']
        assert math.isclose(expected,r['mean_effect'],abs_tol=1e-9)
    spec=read(root/'data/chart_specs.json');plots=read(root/'data/plotly_figures.json')
    for identifier,s in spec.items():
        assert (root/'figures'/(identifier+'.pdf')).is_file()
        for suffix in ('.log',):
            log=(root/'figures'/(identifier+suffix)).read_text()
            assert '! ' not in log and 'Overfull' not in log,identifier
        data=plots[identifier]['data']
        if s['kind']=='heatmap':assert data[0]['z']==s['z']
        else:
            for series,trace in zip(s['series'],data):assert trace['y']==series.get('values',series.get('y'))
        if s['kind']=='stack':
            expected=8640 if identifier=='coverage-focus' else 60
            assert all(sum(x['values'][i] for x in s['series'])==expected for i in range(len(s['labels'])))
        if s['kind'] in ('bar','stack'):
            source=(root/'figures'/(identifier+'.tex')).read_text()
            values=[v for ss in s['series'] for v in ss['values']]
            if min(values)>=0:assert 'ymin=0,' in source,identifier+' has truncated bars'
    movement=read(root/'data/movement_figure.json');assert len(movement['data'])==32
    for button in movement['layout']['updatemenus'][0]['buttons']:
        visible=button['args'][0]['visible'];assert len(visible)==32 and sum(visible)==4
    parser=Inspect();parser.feed((root/'report.html').read_text());assert len(parser.ids)==len(set(parser.ids)) and not parser.external
    for link in parser.links:
        if link.startswith('#'):assert link[1:] in parser.ids
        else:assert (root/link).is_file(),link
    with tempfile.TemporaryDirectory(prefix='needs-js-') as tmp:
        path=Path(tmp)/'scripts.json';path.write_text(json.dumps(parser.scripts))
        code='const fs=require("fs");const xs=JSON.parse(fs.readFileSync(process.argv[1],"utf8"));for(const s of xs)new Function(s);console.log("Parsed "+xs.length+" inline scripts");'
        result=subprocess.run(['node','-e',code,str(path)],capture_output=True,text=True,check=True)
    text=subprocess.check_output(['pdftotext','-layout',str(root/'report.pdf'),'-'],text=True)
    follow_path=root/'data/tbs_content_coverage.json'
    expected_pages=32 if follow_path.exists() else 22
    pages=[p for p in text.split('\f') if p.strip()];assert len(pages)==expected_pages,(len(pages),expected_pages)
    assert all(len(p.strip().splitlines())>15 for p in pages),'Sparse orphan page'
    log=(root/'report.log').read_text();assert not re.search(r'Overfull|Underfull|LaTeX Warning|^! ',log,re.M)
    result={'validated':True,'pdf_pages':len(pages),'vector_figures':len(spec),'interactive_movement_traces':32,'inline_script_syntax':result.stdout.strip(),
            'source_manifest_sha256':audit['frozen_manifest_sha256'],'checks':['Actor-level contrasts and counts','Tie-aware ranks','Matched delivery and zero controls',
                'TBS probe coverage','Chart data parity and bar baselines','Local links and offline scripts','Printable page structure and TeX log'],
            'limits':'Script syntax and data parity are checked programmatically. This is not a browser interaction test or a validation of human responses.'}
    if follow_path.exists():
        follow=read(follow_path);fa=read(root/'audit/tbs_content_coverage_audit.json')
        assert follow['audit']==fa and fa['verified'] and fa['scientific_packages']==360
        assert fa['source_manifest_sha256']==audit['frozen_manifest_sha256']
        assert fa['checks']['anchor_trials']==fa['checks']['probe_rows']==69120
        assert fa['checks']['original_position_checks']==34560
        assert fa['checks']['zero_control_pairs']==199536
        assert fa['checks']['delivered']==67164
        assert fa['checks']['distinct_q']==6780
        assert len(follow['individual'])==12480 and len({r['participant'] for r in follow['individual']})==60
        for row in follow['individual']:
            assert row['matched_prompt_count_difference']==0
            if row['style']=='direct' or row['processing']=='reference':assert row['mean_effect']==0
        for row in follow['groups']:
            assert row['better']+row['same']+row['worse']==row['actors']
            if row['metric']=='final_target_probability':assert row['stratum'] in ('all_positions','remaining_1') and row['mean_effect']==0
        fgroups=[r for r in follow['groups'] if r['scope']==r['profile']=='all' and r['style']=='socratic' and r['processing']=='shared_content' and r['stratum']=='all_positions']
        for r in fgroups:
            assert r['actors']==60 and r['evaluated_states']==(8640 if r['metric']=='final_target_probability' else 34560)
        assert all(k in spec for k in ('coverage-focus','coverage-expected','coverage-block-attainment','coverage-profile-block','coverage-tradeoff-task-aware'))
        assert len(spec)==41
        result.update(followup_manifest_sha256=fa['manifest_sha256'],followup_verified=True,
                      followup_checks=['Full paired numerical replay','Source A and old-position regression checks','Both target-gap horizons covered',
                                       'Direct and focus-ignored zero controls','Actor-weighted summaries and denominators','Immediate/final/block/task scope separated'])
    (root/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
