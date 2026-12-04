#!/usr/bin/env python3
"""Read recorded trials; prepare fixed-environment plot means and intervals."""
import argparse
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import curve_data as curves
data=curves.data
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=ROOT/'reports/paired-support-comparison/20261204')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--reuse-trajectories',action='store_true')
    args=p.parse_args();root=args.directory.resolve()
    report=data.checked(data.read(root/'results.json'));receipt=data.checked(data.read(root/'DERIVATION.json'))
    for name,value in receipt['files_sha256'].items():data.require(data.sha(root/name)==value,'Changed numeric report '+name)
    raw_path=root/'TRAJECTORIES.json.gz'
    if not args.reuse_trajectories:
        data.require(not raw_path.exists(),'Preserve existing trajectory cache; use --reuse-trajectories')
        payloads=[]
        for info in report['sources']:
            source=data.source(ROOT/info['path']);m=source['manifest']
            data.require(m['sha256']==info['manifest_sha256'],'Wrong progress source')
            data.require(data.sha(Path(source['root'])/'VERIFICATION.json')==info['verification_sha256'],'Changed progress verification')
            for who in m['configuration']['ids']:
                for repeat in range(6):
                    name=f'jobs/{who}-r{repeat}.json.gz'
                    payloads.append((info['task'],source['root'],who,repeat,m['sha256'],source['verification']['files_sha256'][name]))
        records=[]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(curves.extract,p) for p in payloads]
            for future in concurrent.futures.as_completed(futures):
                records.append(future.result())
                if len(records)%120==0:print('Read',len(records),'of720 recorded task worlds',flush=True)
        records.sort(key=lambda r:(r['task'],r['participant'],r['repeat']))
        saved=data.seal({'report_sha256':data.sha(root/'results.json'),'records':records})
        raw_path.write_bytes(gzip.compress(json.dumps(saved,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    saved=data.checked(json.loads(gzip.decompress(raw_path.read_bytes())))
    data.require(saved['report_sha256']==data.sha(root/'results.json'),'Trajectory cache belongs to another report')
    people=curves.assemble(report,saved['records'])
    visual=curves.summarize(report,people)
    visual.update(report_sha256=data.sha(root/'results.json'),trajectories_sha256=data.sha(raw_path),
                  numerical_python=sys.version.split()[0],numpy=curves.np.__version__,
                  calculation_code_sha256={name:data.sha(HERE/name) for name in ('curve_data.py','prepare_visual_data.py')})
    data.write(root/'VISUAL_DATA.json',data.seal(visual))
    print('Prepared progress data and150 interval endpoint checks:',visual['audit'],flush=True)


if __name__=='__main__':main()
