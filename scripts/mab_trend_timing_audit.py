#!/usr/bin/env python3
"""Read-only trace of the MAB timing diagnostic to the handover workbook.

No workbook export, timing repair, exclusion, refit or input to actor decisions.
Only cached source values are read. This checks projection, not EEG validity.
"""
import argparse
from collections import Counter,defaultdict
import math
from pathlib import Path
from statistics import median
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype.empirical.xlsx import Workbook,TAG
import tbs_feature_ablation as helper


def column(index):
    result=''
    while index:index,remainder=divmod(index-1,26);result=chr(65+remainder)+result
    return result


def audit(root,source):
    manifest=helper.checked(helper.read(root/'manifest.json'));history=helper.read(root/'inputs/histories.json')
    ids={a['provenance']['source_id']:a['id'] for a in helper.read(root/'inputs/participants.json')}
    parameters=helper.checked(helper.read(root/'fits/scope-200-parameters.json'))['models']['rt_trend']['actors']
    bound_ids={who for who,p in parameters.items() if abs(abs(p['rt_progress'])-2)<.0004}
    before=helper.sha(source);rows_checked=0;valid_RT=0;corrections=Counter();examples=[];windows=defaultdict(list)
    names=('ID_Subject','ID_OverallTrial','BEH_ChosenOption','BEH_NoResponseThisTrial','ANL_ValidChoiceRTTrial',
        'EEG_RT_s','EEG_RT_RawMarkerDifference_s','EEG_RTCorrectionApplied_s')
    with Workbook(source) as book:
        header=next(book.rows('MAB'));locations={k:column(header.index(k)+1) for k in names}
        # Confirm actual XML row positions before using ordinal record locators.
        expected_row=1
        for _,element in ET.iterparse(book.archive.open(book.sheets['MAB']),events=['end']):
            if element.tag==TAG+'row':assert int(element.get('r'))==expected_row;expected_row+=1;element.clear()
        for number,row in enumerate(book.records('MAB'),2):
            if row['ID_Subject'] not in ids:continue
            who=ids[row['ID_Subject']];trial=row['ID_OverallTrial'];target=history[who][trial-1]
            rt=row['EEG_RT_s'];usable=bool(row['ANL_ValidChoiceRTTrial']) and isinstance(rt,(float,int)) and math.isfinite(rt) and 0<=rt<=60
            expected=1000*rt if usable and not row['BEH_NoResponseThisTrial'] else None
            assert expected==target['response_ms'],(who,trial,expected,target['response_ms'])
            rows_checked+=1
            if expected is not None:
                valid_RT+=1;corrections[str(row['EEG_RTCorrectionApplied_s'])]+=1
                assert abs(rt-row['EEG_RT_RawMarkerDifference_s']-row['EEG_RTCorrectionApplied_s'])<1e-12
                if who in bound_ids:windows[who,(trial-1)//25].append(expected)
            if who in bound_ids and trial in (1,25,151,175,200):
                examples.append({'participant':who,'trial':trial,'values':{k:row[k] for k in names},
                    'cells':{k:locations[k]+str(number) for k in names}})
        dictionary=[r for r in book.records('DataDictionary') if r['VarName']=='RAW_*']
    assert rows_checked==200*len(ids) and helper.sha(source)==before
    result=helper.seal({'manifest_sha256':manifest['sha256'],'source_workbook':str(source.resolve()),'source_workbook_sha256':before,
        'sheet':'MAB','columns':locations,'projected_rows_checked':rows_checked,'recorded_RTs_checked':valid_RT,
        'EEG_correction_counts_seconds':dict(corrections),'source_dictionary_raw_RT_note':dictionary,
        'full_RT_trend_bound_contacts':sorted(bound_ids),'examples':examples,
        'observed_window_RT_medians_ms':{who:[median(windows[who,i]) if windows[who,i] else None for i in range(8)] for who in sorted(bound_ids)},
        'scope':'Every retained MAB response_ms matches 1000*EEG_RT_s under the supplied validity flags. Valid EEG_RT_s matches raw marker difference plus supplied correction. Source workbook unchanged.',
        'limits':['Cached handover values, not raw EEG event validation.','A common short median is not evidence of a clipping floor or a logging error.',
            'The documented fixed correction is not established to be wrong. No automatic exclusion, timing repair, changed bound or refit.']})
    helper.write(root/'TIMING_SOURCE_AUDIT.json',result)
    print('Timing projection checked:',rows_checked,'rows;',valid_RT,'recorded RTs; correction counts',dict(corrections))
    print('Verified source column:',locations['EEG_RT_s'])


if __name__=='__main__':
    project=Path(__file__).resolve().parents[1];parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=project/'reports/profile-fidelity-v2/mab-progress-comparison')
    parser.add_argument('--workbook',type=Path,default=next((project/'git_Irena').glob('Chapter5_Step03_*.xlsx')))
    args=parser.parse_args();audit(args.output_dir.resolve(),args.workbook.resolve())
