#!/usr/bin/env python3
"""Read-only import of the two-block age/sex handover; no demographic model fit."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean,stdev
import sys
import re
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype.empirical.xlsx import Workbook,TAG
import tbs_feature_ablation as helper

ROOT=Path(__file__).resolve().parents[1]


def describe(people):
    ages=[p['age_years'] for p in people]
    return {'participants':len(people),'recorded_sex_counts':dict(Counter(p['recorded_sex'] for p in people)),
        'age_years':{'minimum':min(ages),'maximum':max(ages),'mean':mean(ages),'sample_SD':stdev(ages)},
        'by_source_group':{group:{'participants':sum(p['source_group']==group for p in people),
            'recorded_sex_counts':dict(Counter(p['recorded_sex'] for p in people if p['source_group']==group)),
            'age_mean':mean(p['age_years'] for p in people if p['source_group']==group)} for group in sorted({p['source_group'] for p in people})}}


def extract(path):
    before=helper.sha(path);people=[];footers={}
    with Workbook(path) as book:
        helper.require(list(book.sheets)==['Sheet1'],'Unexpected demographic workbook sheets')
        rows=list(book.rows('Sheet1'));xml=ET.fromstring(book.archive.read(book.sheets['Sheet1']))
        row_numbers=[int(r.get('r')) for r in xml.iter(TAG+'row') if any(c.find(TAG+'v') is not None or c.find(TAG+'is') is not None for c in r)]
        helper.require(len(row_numbers)==len(rows),'Source row positions could not be reconciled')
        for start in (0,6):helper.require(rows[0][start:start+5]==['Group','ID','Sex','Age','Age Group'],'Unexpected source headers')
        for row_number,row in zip(row_numbers[1:],rows[1:]):
            for start in (0,6):
                group,identity,sex,age,age_group=(row+[None]*12)[start:start+5]
                if isinstance(identity,str) and re.fullmatch(r'E\d{3}',identity):
                    helper.require(group in ('SSF','AE') and sex in ('m','f'),'Unexpected source group/sex code')
                    helper.require(type(age) in (int,float) and math.isfinite(age) and 0<age<120,'Missing/invalid source age')
                    columns=('A','B','C','D','E') if start==0 else ('G','H','I','J','K')
                    people.append({'source_id':identity,'source_group':group,'recorded_sex':sex,'age_years':age,
                        'raw_age_group_label':age_group,'source_cells':dict(zip(('source_group','source_id','recorded_sex','age_years','raw_age_group_label'),
                            [c+str(row_number) for c in columns]))})
                elif isinstance(identity,str) and re.fullmatch(r'(SSF|AE) (Male|Female)',identity):
                    group,label=identity.split();helper.require(type(sex) is int,'Invalid footer count')
                    footers[group,'m' if label=='Male' else 'f']=sex
    helper.require(len(people)==62 and len({p['source_id'] for p in people})==62,'Expected 62 unique source IDs')
    actual=Counter((p['source_group'],p['recorded_sex']) for p in people)
    helper.require(dict(actual)==footers,'Participant records do not match workbook sex-count footers')
    helper.require(helper.sha(path)==before,'Source workbook changed while being read')
    return sorted(people,key=lambda p:p['source_id']),before,footers


def run(source,cohort,output):
    people,source_sha,footers=extract(source);manifest=helper.checked(helper.read(cohort/'manifest.json'))
    verification=helper.checked(helper.read(cohort/'VERIFICATION.json'))
    helper.require(verification['verified'] and verification['manifest_sha256']==manifest['sha256'],'Use verified common-60 cohort')
    file='inputs/participants.json';helper.require(helper.sha(cohort/file)==verification['files_sha256'][file],'Changed source cohort')
    actors=helper.read(cohort/file);helper.require(len(actors)==60,'Expected retained 60')
    profile=next((ROOT/'git_Irena').glob('Chapter6_Step06A_*.xlsx'))
    with Workbook(profile) as book:original_ids={r['ID_Subject'] for r in book.records('Participant_Profiles')}
    helper.require({p['source_id'] for p in people}==original_ids,'Demographics do not match original 62-person roster')
    keyed={p['source_id']:p for p in people};joined=[]
    for actor in actors:
        identity=actor['provenance']['source_id'];helper.require(identity in keyed,'Missing retained participant: '+identity)
        joined.append({'participant_id':actor['id'],**keyed[identity],'original_profile_for_reporting':actor['original_profile']})
    omitted=sorted(set(keyed)-{a['provenance']['source_id'] for a in actors})
    helper.require(omitted==['E002','E003'],'Changed common-60 exclusions')
    source_info={'workbook':str(source.resolve()),'workbook_sha256':source_sha,'sheet':'Sheet1',
        'cohort_manifest_sha256':manifest['sha256'],'cohort_verification_file_sha256':helper.sha(cohort/'VERIFICATION.json')}
    notes=['The source heading is Sex, with codes m/f reconciled to its Male/Female footers. The collection question/definition is not supplied; gender identity is not inferred.',
        'Age is retained continuously in years; sparsely filled Age Group cells are preserved as raw visual labels, not forward-filled or used as individual age measurements.',
        'Source group codes SSF/AE and original profile labels are retained as metadata, not automatically used as model predictors.',
        'No source workbook, actor record, fitted model or completed study is modified. No demographic drift association has been estimated by this import.']
    all62=helper.seal({'source':source_info,'participants':people,'notes':notes})
    retained=helper.seal({'source':source_info,'participants':joined,'excluded_source_ids':omitted,'notes':notes})
    audit=helper.seal({'source':source_info,'all62':describe(people),'retained60':describe(joined),
        'duplicate_source_ids':[],'missing_retained_ids':[],'missing_age_or_sex':[],
        'footer_reconciliation':{group:{sex:footers[group,sex] for sex in ('m','f')} for group in ('SSF','AE')},
        'original_roster_workbook_sha256':helper.sha(profile),'notes':notes})
    if output.exists() and any(output.iterdir()):
        helper.require(helper.read(output/'participants-all62.json')==all62 and helper.read(output/'participants-common60.json')==retained
            and helper.read(output/'AUDIT.json')==audit,'Existing demographic import differs; use a new versioned output')
        print('Matching audited demographic import reused unchanged.');return
    helper.write(output/'participants-all62.json',all62);helper.write(output/'participants-common60.json',retained);helper.write(output/'AUDIT.json',audit)
    helper.write(output/'PROVENANCE.json',helper.seal({'source':source_info,'import_script_sha256':helper.sha(__file__),
        'files_sha256':{name:helper.sha(output/name) for name in ('participants-all62.json','participants-common60.json','AUDIT.json')}}))
    print('Demographic import passed:',describe(joined));print('Saved:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'git_Irena/62participants_AgeGender.xlsx')
    parser.add_argument('--cohort',type=Path,default=ROOT/'reports/profile-fidelity-v2/mab-omission-calibration')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'reports/profile-fidelity-v2/demographics-20261202')
    args=parser.parse_args();run(args.source.resolve(),args.cohort.resolve(),args.output_dir.resolve())
