#!/usr/bin/env python3
"""Package a reconstruction-only study after both engineering replays pass."""
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import json

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import mab_fidelity_v2_pilot as mab
import tbs_fidelity_v2_pilot as tbs


def build():
    validation=mab.read(HERE/'validation/READY.json')
    mab.require(validation['ready'] and validation['MAB_implementation']==mab.implementation() and validation['TBS_implementation']==tbs.implementation(),'Repeat engineering checks for current code')
    source=ROOT/'switching-content-received/switching-content-results'
    sm=mab.checked(mab.read(source/'manifest.json'));sv=mab.checked(mab.read(source/'VERIFICATION.json'))
    mab.require(sv['verified'] and sv['manifest_sha256']==sm['sha256'] and not sm['engineering'],'Verified source required')
    for name,h in sm['input_files'].items():mab.require(mab.sha(source/'inputs'/name)==h,'Original input changed')
    actors=mab.read(source/'participants.json');raw=mab.read(source/'inputs/observations.json')
    projected={task:{a['provenance']['source_id']:raw[task][a['id']] for a in actors} for task in ('MAB','TBS')}
    inputs=HERE/'inputs';mab.write(inputs/'participants.json',actors);mab.write(inputs/'observations.json',projected)
    mab.write(inputs/'PROVENANCE.json',dict(source_manifest_sha256=sm['sha256'],source_verification_sha256=sv['sha256'],
        source_input_sha256=sm['input_files'],source_observations_sha256=mab.sha(source/'inputs/observations.json'),
        notice='Original 60 empirical individuals, no assistance; only task-key projection from reconstructed ID to original source ID.'))
    mab.require(validation['input_files']=={n:mab.sha(inputs/n) for n in ('participants.json','observations.json','PROVENANCE.json')},'Engineering used different inputs')
    archive=HERE/'profile-fidelity-v2-bundle.tar.gz';runtime=Path(mab.model.__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='fidelity-v2-bundle-') as td:
        stage=Path(td);shutil.copytree(inputs,stage/'inputs')
        scripts=('mab_fidelity_v2_pilot.py','tbs_fidelity_v2_pilot.py','mab_dynamic_pilot.py')
        tests=('test_profile_fidelity_v2.py','test_mab_dynamic.py','test_mab_dynamic_pilot.py')
        paths=[ROOT/'scripts'/n for n in scripts]+[ROOT/'tests'/n for n in tests]
        paths += [HERE/n for n in ('DESIGN.md','RUNBOOK.md','run_study.sh','requirements-vm.txt','build_bundle.py')]
        for path in paths:
            target=stage/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        for rel,h in mab.implementation()['runtime_files'].items():
            mab.require(mab.sha(runtime/rel)==h,'Runtime changed during packaging')
            target=stage/'runtime/socratic_prototype'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/rel,target)
        shutil.copytree(HERE/'validation',stage/'deployment/profile-fidelity-v2/validation')
        files=sorted(p for p in stage.rglob('*') if p.is_file());(stage/'BUNDLE_SHA256SUMS').write_text(''.join(mab.sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in files))
        with tarfile.open(archive,'w:gz') as tf:
            for p in [*files,stage/'BUNDLE_SHA256SUMS']:tf.add(p,arcname=str(p.relative_to(stage)),recursive=False)
    Path(str(archive)+'.sha256').write_text(mab.sha(archive)+'  '+archive.name+'\n')
    metadata=dict(archive=str(archive.relative_to(ROOT)),sha256=mab.sha(archive),bytes=archive.stat().st_size,
        participants=60,MAB_variants=list(mab.model.VARIANTS),TBS_variants=list(tbs.model.VARIANTS),
        assistance=False,scientific_run_launched=False)
    mab.write(HERE/'bundle-metadata.json',metadata);print(json.dumps(metadata,indent=2))


if __name__=='__main__':build()
