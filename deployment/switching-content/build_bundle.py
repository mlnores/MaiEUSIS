#!/usr/bin/env python3
"""Freeze validated reconstruction fits/observations, runtime and pilot runner."""
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
import switching_content_pilot as p


def build():
    received=ROOT/'mab-dynamic-received/mab-dynamic-results'
    original=ROOT/'needs-cohort-60-received/needs-60-results'
    m=p.checked(p.read(received/'manifest.json'));v=p.checked(p.read(received/'VERIFICATION.json'))
    p.require(v['verified'] and v['manifest_sha256']==m['sha256'] and not m['engineering'],'Use complete scientific reconstruction results')
    for name in ('participants.json','histories.json','fits/full/H/model.json','fits/full/OH/model.json'):
        p.require(p.sha(received/name)==v['files_sha256'][name],'Verified source changed: '+name)
    actors=p.read(received/'participants.json')
    old=p.checked(p.read(original/'assistance/manifest.json'))
    p.require(p.digest(actors)==old['actors_sha256'],'Original TBS cohort differs')
    observations=p.read(original/'provenance/empirical/observations.json')
    p.require(p.sha(original/'provenance/empirical/observations.json')==m['input_provenance']['source_observations_sha256'],'Original human observations changed')
    ids={a['provenance']['source_id']:a['id'] for a in actors}
    histories={'MAB':{ids[k]:v for k,v in observations['MAB'].items() if k in ids},
               'TBS':{ids[k]:v for k,v in observations['TBS'].items() if k in ids}}
    inputs=HERE/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    p.write(inputs/'participants.json',actors);p.write(inputs/'observations.json',histories)
    for variant in ('H','OH'):shutil.copy2(received/f'fits/full/{variant}/model.json',inputs/f'MAB-{variant}-full.json')
    names=('participants.json','observations.json','MAB-H-full.json','MAB-OH-full.json')
    example=histories['MAB']['reconstructed_E005'];tbs=histories['TBS']['reconstructed_E005']
    illustration={'participant':'reconstructed_E005','MAB_summary':p.response.summary(example),
                  'MAB_recorded_reward':sum(r['outcome'] for r in example),
                  'TBS_targets_attained':sum(r['adjusted_after']>=r['target'] for r in tbs if r['remaining']==1),
                  'TBS_blocks':24,'training_prefix_qualifies':p.response.qualifies(p.response.summary(example[:150])),
                  'notice':'Already examined empirical illustration, not an independent validation case or fitted assistance response.'}
    p.write(inputs/'PROVENANCE.json',{'dynamic_manifest_sha256':m['sha256'],'dynamic_verification_sha256':v['sha256'],
                                     'original_assistance_manifest_sha256':old['sha256'],
                                     'inputs_sha256':{n:p.sha(inputs/n) for n in names},
                                     'illustration':illustration,
                                     'notice':'Original 60 individuals, unchanged TBS actors; H/OH are frozen full-data MAB reconstructions. No new fits.'})
    runtime=Path(p.response.__file__).resolve().parents[1];impl=p.implementation()
    archive=HERE/'switching-content-bundle.tar.gz'
    with tempfile.TemporaryDirectory(prefix='switching-bundle-') as td:
        stage=Path(td);shutil.copytree(inputs,stage/'inputs')
        for rel,h in impl['runtime_files'].items():
            target=stage/'runtime/socratic_prototype'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            p.require(p.sha(runtime/rel)==h,'Source changed while packaging');shutil.copy2(runtime/rel,target)
        paths=[ROOT/'scripts/switching_content_pilot.py',ROOT/'tests/test_switching_support.py',ROOT/'tests/test_switching_pilot.py']
        paths += [HERE/n for n in ('DESIGN.md','RUNBOOK.md','requirements-vm.txt','run_study.sh','build_bundle.py')]
        for source in paths:
            target=stage/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        if (HERE/'validation').exists():shutil.copytree(HERE/'validation',stage/'deployment/switching-content/validation')
        files=sorted(f for f in stage.rglob('*') if f.is_file())
        (stage/'BUNDLE_SHA256SUMS').write_text(''.join(p.sha(f)+'  '+str(f.relative_to(stage))+'\n' for f in files))
        with tarfile.open(archive,'w:gz') as tf:
            for f in [*files,stage/'BUNDLE_SHA256SUMS']:tf.add(f,arcname=str(f.relative_to(stage)),recursive=False)
    Path(str(archive)+'.sha256').write_text(p.sha(archive)+'  '+archive.name+'\n')
    meta={'archive':str(archive.relative_to(ROOT)),'sha256':p.sha(archive),'bytes':archive.stat().st_size,
          'actors':60,'repeats':6,'scientific_packages':360,'scientific_run_launched':False,'implementation':impl}
    p.write(HERE/'bundle-metadata.json',meta);print(json.dumps({k:v for k,v in meta.items() if k!='implementation'},indent=2))


if __name__=='__main__':build()
