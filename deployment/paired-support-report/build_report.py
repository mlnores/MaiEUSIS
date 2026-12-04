#!/usr/bin/env python3
"""Consolidate verified MAB and proactive TBS results without new simulations."""
import argparse
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import platform
import sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import report_data as data
import report_analysis as analysis

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def load_sources():
    result=[]
    for kind,pointer in (('MAB','deployment/proactive-style-pilot/local-run.txt'),('TBS','deployment/tbs-observer-policy/local-run.txt')):
        s=data.source(Path((ROOT/pointer).read_text().strip()));result.append(s)
        print(kind,'verified',len(s['verification']['files_sha256']),'source files',flush=True)
    data.compatible(*result);return result


def extract(output,sources,workers):
    payloads=[]
    for kind,s in zip(('MAB','TBS'),sources):
        cfg=s['manifest']['configuration']
        for who in cfg['ids']:
            for repeat in range(6):
                name=f'jobs/{who}-r{repeat}.json.gz'
                payloads.append((kind,s['root'],who,repeat,s['manifest']['sha256'],s['verification']['files_sha256'][name]))
    records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(data.extract,p) for p in payloads]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            if len(records)%120==0:print('Extracted',len(records),'of720 verified checkpoints',flush=True)
    records.sort(key=lambda r:(r['source'],r['participant'],r['repeat']))
    value=data.seal({'source_manifests':[s['manifest']['sha256'] for s in sources],'records':records})
    (output/'EXTRACTED.json.gz').write_bytes(gzip.compress(json.dumps(value,separators=(',',':'),allow_nan=False).encode(),mtime=0))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('extract','report','all'),default='all')
    p.add_argument('--output-dir',type=Path,default=ROOT/'reports/paired-support-comparison/20261204')
    p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    sources=load_sources();compatibility=data.compatible(*sources)
    if args.stage in ('extract','all'):
        data.require(not (output/'EXTRACTED.json.gz').exists(),'Preserve existing extraction; use --stage report or a new directory')
        extract(output,sources,args.workers)
        if args.stage=='extract':return
    extracted=data.checked(json.loads(gzip.decompress((output/'EXTRACTED.json.gz').read_bytes())))
    data.require(extracted['source_manifests']==[s['manifest']['sha256'] for s in sources],'Wrong extracted source scope')
    people,join_checks=analysis.assemble(*sources,extracted['records'])
    result=analysis.analyze(people);source_checks=analysis.audit_source_means(result,*sources)
    result.update(participants=people,compatibility=compatibility,join_checks=join_checks,source_checks=source_checks,
        sources=[{'task':task,'path':str(Path(s['root']).relative_to(ROOT)),
                  'manifest_sha256':s['manifest']['sha256'],'verification_sha256':data.sha(Path(s['root'])/'VERIFICATION.json'),
                  'verified_files':len(s['verification']['files_sha256']),'replayed_jobs':360} for task,s in zip(('MAB','TBS'),sources)],
        scope='Retrospective task-separated synthesis of retained verified components. No new simulation, refitting, pooled endpoint or modification of source studies.')
    result=data.seal(result);data.write(output/'results.json',result)
    import render_report
    md=render_report.markdown(result);(output/'REPORT.md').write_text(md)
    (output/'report.html').write_text(render_report.html_report(result))
    (HERE/'RESULTS.md').write_text(md)
    files={p.name:data.sha(p) for p in output.iterdir() if p.is_file() and p.name!='DERIVATION.json'}
    receipt=data.seal({'complete':True,'new_simulations':0,'source_checks':source_checks,'join_checks':join_checks,
        'sources':result['sources'],'files_sha256':files,
        'report_code_sha256':{p.name:data.sha(p) for p in sorted(HERE.glob('*.py'))},
        'tracked_report_sha256':data.sha(HERE/'RESULTS.md'),
        'python':platform.python_version(),'numpy':analysis.np.__version__})
    data.write(output/'DERIVATION.json',receipt)
    print('Report complete:',output,flush=True)
    for task in ('MAB','TBS'):
        for r in result['effects']:
            if r['metric']==task and r['profile']=='all' and r['contrast'] in ('C-A','D-A','E-A','F-A','E-C','F-D'):
                print(task,r['contrast'],r['mean'],r['ci95'],flush=True)


if __name__=='__main__':main()
