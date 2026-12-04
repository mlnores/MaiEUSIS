#!/usr/bin/env python3
"""Run local and isolated-package engineering before declaring a bundle ready."""
from pathlib import Path
import subprocess
import sys
import tempfile

import build_bundle
import tbs_style_study as study


def command(args, log, cwd=None):
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-B', *map(str, args)], cwd=cwd or study.ROOT,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    print('Passed:', log.name, flush=True)


def main():
    validation = study.HERE / 'validation'
    validation.mkdir(exist_ok=True)
    local = validation / 'engineering'
    study.require(not local.exists(), 'Preserve existing engineering; use an unchanged ready release or inspect its evidence')
    command(['-m', 'unittest', 'discover', '-s', study.HERE, '-p', 'test_*.py', '-v'], validation / 'unit-tests.log')
    command([study.HERE/'tbs_style_study.py', '--engineering', '--stage', 'all',
             '--output-dir', local, '--workers', '4'], validation/'engineering.log')
    local_manifest = study.load(local)
    study.verified_reuse(local, local_manifest)
    with tempfile.TemporaryDirectory(prefix='tbs-proactive-cold-') as td:
        package = build_bundle.stage(Path(td))
        command(['-m', 'unittest', 'discover', '-s', 'deployment/proactive-tbs-style',
                 '-p', 'test_*.py', '-v'], validation/'cold-tests.log', package)
        cold = Path(td)/'cold-run'
        command([package/'deployment/proactive-tbs-style/tbs_style_study.py', '--engineering',
                 '--stage', 'all', '--output-dir', cold, '--workers', '4'], validation/'cold-engineering.log', package)
        # A cold stage creates the same platform implementation, while its paths
        # and manifest differ. Read its sealed receipts without importing from it.
        cm = study.checked(study.read(cold/'manifest.json'))
        cv = study.checked(study.read(cold/'VERIFICATION.json'))
        study.require(cm['implementation']==study.implementation() and cv['verified'] and
                      cv['full_jobs_replayed']==4, 'Cold engineering did not fully verify')
        for name,value in cv['files_sha256'].items():study.require(study.sha(cold/name)==value,'Cold evidence changed')
        for name in ('manifest.json','status.json','VERIFICATION.json'):
            study.write(validation/('cold-'+name), study.read(cold/name))
    names = ('unit-tests.log','engineering.log','cold-tests.log','cold-engineering.log',
             'engineering/VERIFICATION.json','engineering/manifest.json',
             'cold-VERIFICATION.json','cold-manifest.json','cold-status.json')
    files = {'validation/'+name:study.sha(validation/name) for name in names}
    ready = study.seal({'ready':True, 'engineering_only':True,
                        'implementation':study.implementation(), 'files_sha256':files,
                        'design_sha256':study.sha(study.HERE/'DESIGN.md'),
                        'scope':'Unit contracts and four existing profile fixtures, local and cold package, all 52 sessions/job with full numerical/aggregate replay; no full scientific pilot launched.'})
    study.write(validation/'READY.json', ready)
    print('Ready: local and cold engineering verified. No full pilot launched.', flush=True)


if __name__=='__main__':main()
