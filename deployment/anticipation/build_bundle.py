#!/usr/bin/env python3
"""Package verified source inputs and engineering-validated new pilot code."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import anticipation_pilot as p


def build():
    source=ROOT/'switching-content-received/switching-content-results'
    m=p.checked(p.read(source/'manifest.json'));v=p.checked(p.read(source/'VERIFICATION.json'))
    p.require(v['verified'] and not m['engineering'] and v['manifest_sha256']==m['sha256'],'Verified scientific source required')
    for line in (source/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1);p.require(p.sha(source/name)==h,'Source checksum changed: '+name)
    validation=p.read(HERE/'validation/READY.json')
    impl=p.implementation();p.require(validation['ready'] and validation['implementation']==impl,'Repeat engineering validation for current code')
    p.require(validation['input_files']==m['input_files'],'Engineering validated different source inputs')
    archive=HERE/'anticipation-bundle.tar.gz';runtime=Path(p.base.response.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='anticipation-bundle-') as td:
        stage=Path(td);shutil.copytree(source/'inputs',stage/'inputs')
        for name,h in m['input_files'].items():p.require(p.sha(stage/'inputs'/name)==h,'Input changed')
        for name,h in impl['runtime_files'].items():
            p.require(p.sha(runtime/name)==h,'Runtime changed during packaging')
            target=stage/'runtime/socratic_prototype'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/name,target)
        paths=[ROOT/'scripts/anticipation_pilot.py',ROOT/'scripts/switching_content_pilot.py']
        paths += [ROOT/'tests'/name for name in ('test_anticipation.py','test_anticipation_pilot.py','test_switching_support.py','test_switching_pilot.py')]
        paths += [HERE/name for name in ('DESIGN.md','RUNBOOK.md','requirements-vm.txt','run_study.sh','build_bundle.py')]
        for path in paths:
            target=stage/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        shutil.copytree(HERE/'validation',stage/'deployment/anticipation/validation')
        files=sorted(p for p in stage.rglob('*') if p.is_file())
        (stage/'BUNDLE_SHA256SUMS').write_text(''.join(p.sha(f)+'  '+str(f.relative_to(stage))+'\n' for f in files))
        with tarfile.open(archive,'w:gz') as tf:
            for path in [*files,stage/'BUNDLE_SHA256SUMS']:tf.add(path,arcname=str(path.relative_to(stage)),recursive=False)
    Path(str(archive)+'.sha256').write_text(p.sha(archive)+'  '+archive.name+'\n')
    result=dict(archive=str(archive.relative_to(ROOT)),sha256=p.sha(archive),bytes=archive.stat().st_size,scientific_packages=360,
                scientific_run_launched=False,implementation=impl)
    p.write(HERE/'bundle-metadata.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='implementation'},indent=2))


if __name__=='__main__':build()
