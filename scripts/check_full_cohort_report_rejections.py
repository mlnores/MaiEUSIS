#!/usr/bin/env python3
"""Verify that semantic report checks reject plausible corrupted outputs."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from audit_tbs_vm_report import read,write,sha,check
from validate_full_cohort_report import validate


def run(root):
    root=Path(root).resolve();validate(root);results=[]
    for kind in ('chart-and-matching-specification','csv-arithmetic','rendered-table','score-plane-endpoint','score-plane-view','rank-frequency-allocation','rank-frequency-view'):
        with tempfile.TemporaryDirectory(prefix='cohort-report-negative-') as tmp:
            target=Path(tmp)/'report';shutil.copytree(root,target)
            page=target/'full_cohort_report.html';html=page.read_text()
            if kind in ('chart-and-matching-specification','score-plane-endpoint','rank-frequency-allocation'):
                charts=read(target/'report_charts.json');identifier={'chart-and-matching-specification':'evaluation-absolute','score-plane-endpoint':'evaluation-score-plane-C','rank-frequency-allocation':'evaluation-ranks-TBS_targets'}[kind];trace=charts[identifier]['data'][0]
                axis='x' if kind=='rank-frequency-allocation' else 'y'
                before=json.dumps(trace[axis],separators=(',',':'));trace[axis][1 if kind=='score-plane-endpoint' else 0]+=100
                after=json.dumps(trace[axis],separators=(',',':'))
                start=html.index('Plotly.newPlot(                        "'+identifier+'"') if 'Plotly.newPlot(                        "'+identifier+'"' in html else html.index('"'+identifier+'",')
                position=html.index('"'+axis+'":'+before,start);html=html[:position]+html[position:].replace('"'+axis+'":'+before,'"'+axis+'":'+after,1)
                write(target/'report_charts.json',charts);page.write_text(html)
            elif kind=='csv-arithmetic':
                path=target/'group_contrasts.csv';lines=path.read_text().splitlines();fields=lines[0].split(',');values=lines[1].split(',')
                pos=fields.index('mean_effect');values[pos]=str(float(values[pos])+1);lines[1]=','.join(values);path.write_text('\n'.join(lines)+'\n')
            elif kind=='rendered-table':
                start=html.index('id="evaluation-means"');pos=html.index('<td>',html.index('<tbody>',start))
                end=html.index('</td>',pos);html=html[:pos]+'<td>Incorrect condition'+html[end:];page.write_text(html)
            elif kind=='rank-frequency-view':
                charts=read(target/'report_charts.json');identifier='evaluation-ranks-TBS_targets'
                values=charts[identifier]['layout']['updatemenus'][0]['buttons'][1]['args'][0]['x']
                before=json.dumps(values,separators=(',',':'));values[0][0]+=1;after=json.dumps(values,separators=(',',':'))
                start=html.index('"'+identifier+'",');position=html.index('"x":'+before,start)
                html=html[:position]+html[position:].replace('"x":'+before,'"x":'+after,1)
                write(target/'report_charts.json',charts);page.write_text(html)
            else:
                charts=read(target/'report_charts.json');identifier='evaluation-score-plane-C'
                visible=charts[identifier]['layout']['updatemenus'][0]['buttons'][0]['args'][0]['visible']
                before=json.dumps(visible,separators=(',',':'));visible[0]=False;after=json.dumps(visible,separators=(',',':'))
                start=html.index('"'+identifier+'",');position=html.index('"visible":'+before,start)
                html=html[:position]+html[position:].replace('"visible":'+before,'"visible":'+after,1)
                write(target/'report_charts.json',charts);page.write_text(html)
            metadata=read(target/'report_figures.json');metadata['html_sha256']=sha(page);write(target/'report_figures.json',metadata)
            try:validate(target)
            except ValueError as error:
                message=str(error);expected={'chart-and-matching-specification':'Condition chart differs','csv-arithmetic':'CSV group_contrasts','rendered-table':'Rendered condition table differs','score-plane-endpoint':'Score-plane coordinates differ','score-plane-view':'Score-plane dropdown visibility differs','rank-frequency-allocation':'Rank-frequency chart values differ','rank-frequency-view':'Rank-frequency dropdown values differ'}[kind]
                check(expected in message,'Unexpected rejection path: '+message);results.append(dict(case=kind,rejected=True,reason=message))
            else:raise ValueError('Corrupt report accepted: '+kind)
    result=dict(verified=True,validated_at_utc=datetime.now(timezone.utc).isoformat(),report_sha256=sha(root/'full_cohort_report.html'),
                positive_control_passed=True,cases=results,scope='Semantic checks reject tampered charts even with matching specifications/hashes, CSV values and rendered table cells.')
    write(root/'report_negative_validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True);run(parser.parse_args().directory)
