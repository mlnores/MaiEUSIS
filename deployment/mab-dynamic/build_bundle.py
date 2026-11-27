#!/usr/bin/env python3
"""Package the new research model and a checksum-bound common-60 MAB snapshot."""
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import mab_dynamic_pilot as pilot


def inputs():
    source=ROOT/'needs-cohort-60-received/needs-60-results'
    actors=pilot.read(source/'assistance/participants.json');original=pilot.read(source/'provenance/empirical/observations.json')
    manifest=pilot.checked(pilot.read(source/'assistance/manifest.json'))
    pilot.require(manifest['sha256']=='5fa254a42779b4175bf41226e67e95bd3c78b01479149d13b8c725c5f79b6c20','Wrong completed source study')
    pilot.require(pilot.digest(actors)==manifest['actors_sha256'],'Original actors changed')
    pilot.require(len(actors)==60,'Wrong source cohort')
    selected={a['provenance']['source_id'] for a in actors}
    histories={'MAB':{k:v for k,v in original['MAB'].items() if k in selected}}
    pilot.require(len(histories['MAB'])==60,'MAB histories missing')
    folder=HERE/'inputs';folder.mkdir(parents=True,exist_ok=True)
    pilot.write(folder/'participants.json',actors);pilot.write(folder/'observations.json',histories)
    provenance={'source_assistance_manifest_sha256':pilot.read(source/'assistance/manifest.json')['sha256'],
                'source_participants_sha256':pilot.sha(source/'assistance/participants.json'),
                'source_observations_sha256':pilot.sha(source/'provenance/empirical/observations.json'),
                'projection':'Retain original 60 actor records and their original MAB observations; no new fits, imputed RTs or altered outcomes.',
                'actors':60,'trials':12000,'recorded_rt_count':sum(r.get('response_ms') is not None for h in histories['MAB'].values() for r in h),
                'omissions':sum(r['timed_out'] for h in histories['MAB'].values() for r in h)}
    pilot.write(folder/'PROVENANCE.json',provenance)
    return folder


def build():
    source_inputs=inputs();runtime=Path(pilot.model.__file__).resolve().parents[1]
    impl=pilot.implementation();archive=HERE/'mab-dynamic-bundle.tar.gz'
    files=[ROOT/'scripts/mab_dynamic_pilot.py',ROOT/'tests/test_mab_dynamic.py',ROOT/'tests/test_mab_dynamic_pilot.py']
    files.extend(HERE/n for n in ('DESIGN.md','RUNBOOK.md','requirements-vm.txt','build_bundle.py','run_study.sh'))
    with tempfile.TemporaryDirectory(prefix='mab-dynamic-bundle-') as td:
        stage=Path(td)
        for p in files:
            target=stage/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        shutil.copytree(source_inputs,stage/'inputs')
        for rel,digest in impl['runtime_files'].items():
            p=runtime/rel;pilot.require(pilot.sha(p)==digest,'Runtime source changed during packaging')
            target=stage/'runtime/socratic_prototype'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        if (HERE/'validation').exists():
            shutil.copytree(HERE/'validation',stage/'deployment/mab-dynamic/validation',ignore=shutil.ignore_patterns('bundle-build.log'))
        paths=sorted(p for p in stage.rglob('*') if p.is_file())
        (stage/'BUNDLE_SHA256SUMS').write_text(''.join(pilot.sha(p)+'  '+str(p.relative_to(stage))+'\n' for p in paths))
        with tarfile.open(archive,'w:gz') as tf:
            for p in paths+[stage/'BUNDLE_SHA256SUMS']:tf.add(p,arcname=str(p.relative_to(stage)),recursive=False)
    Path(str(archive)+'.sha256').write_text(pilot.sha(archive)+'  '+archive.name+'\n')
    metadata={'archive':archive.name,'sha256':pilot.sha(archive),'bytes':archive.stat().st_size,
              'runner_sha256':impl['runner_sha256'],'model_version':pilot.model.VERSION,'actors':60,
              'variants':list(pilot.model.VARIANTS),'training_trials':150,'test_trials':50,
              'scientific_comparison_launched':False,'assistance_interface':'Research-only joint sampler; legacy assistance actors remain unchanged.'}
    pilot.write(HERE/'bundle-metadata.json',metadata);print(json.dumps(metadata,indent=2))


if __name__=='__main__':build()
