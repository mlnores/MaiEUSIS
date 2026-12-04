#!/usr/bin/env python3
"""Package the frozen proactive pilot after local and cold engineering replay."""
import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile
import tbs_style_study as study

HERE,ROOT=study.HERE,study.ROOT


def prepare_inputs(source):
    m=study.previous_pilot.load(source);study.previous_pilot.verified_reuse(source,m)
    v=study.checked(study.read(source/'VERIFICATION.json'))
    study.require(not m['engineering'] and v['full_jobs_replayed']==360,'Verified complete source required')
    directory=HERE/'inputs';study.require(not directory.exists(),'Do not replace an existing frozen input selection')
    directory.mkdir()
    names=('participants.json','public.json','private.json','observers.json','validation.json','INPUTS.json','SOURCE_BINDINGS.json')
    files={}
    for name in names:
        value=v['files_sha256']['inputs/'+name];study.require(study.sha(source/'inputs'/name)==value,'Source input changed')
        shutil.copyfile(source/'inputs'/name,directory/name);files[name]=value
    records={}
    for who,repeat in study.previous_pilot.tasks(m):
        name=f'jobs/{who}-r{repeat}.json.gz'
        study.require(study.sha(source/name)==v['files_sha256'][name],'Changed matched source job')
        saved=study.old.read_job(source/name)
        study.require(saved['manifest_sha256']==m['sha256'],'Wrong matched job scope')
        records[who+'-r'+str(repeat)]={task:{s['case']['id']:{'signature':s['signature'],'metrics':s['metrics']}
            for s in saved['result']['sessions'] if s['task']==task} for task,_,_ in study.TASKS}
    study.write(directory/'REFERENCES.json',study.seal({'source_manifest_sha256':m['sha256'],'jobs':records}))
    files['REFERENCES.json']=study.sha(directory/'REFERENCES.json')
    study.write(directory/'SOURCE.json',study.seal({'verified':True,'participants':60,'input_files':files,
        'packages':study.implementation()['base']['base']['packages'],'source_name':source.name,
        'matched_source_manifest_sha256':m['sha256'],
        'source_manifest':m,'source_verification':v,'selection':{'MAB_actor':'score_moderate','MAB_observer':'combined_always','consideration':'own_half20'}}))
    study.validate_inputs(directory);print('Frozen verified inputs prepared.',flush=True)


def stage(destination):
    study.validate_inputs(HERE/'inputs')
    study.snapshot(destination)
    package=destination/'provenance/package'
    shutil.copytree(HERE/'inputs',package/'deployment/proactive-tbs-style/inputs')
    return package


def build():
    ready=study.checked(study.read(HERE/'validation/READY.json'))
    study.require(ready['ready'] and ready['implementation']==study.implementation(),'Repeat engineering checks for changed code')
    study.require(ready['design_sha256']==study.sha(HERE/'DESIGN.md'),'Repeat engineering checks for changed protocol')
    for name,value in ready['files_sha256'].items():study.require(study.sha(HERE/name)==value,'Changed readiness evidence: '+name)
    archive=HERE/'proactive-tbs-style-bundle.tar.gz'
    with tempfile.TemporaryDirectory(prefix='proactive-bundle-') as td:
        package=stage(Path(td));target=package/'deployment/proactive-tbs-style/validation';target.mkdir()
        shutil.copyfile(HERE/'validation/READY.json',target/'READY.json')
        files=sorted(p for p in package.rglob('*') if p.is_file())
        sums=package/'BUNDLE_SHA256SUMS';sums.write_text(''.join(study.sha(p)+'  '+str(p.relative_to(package))+'\n' for p in files))
        with tarfile.open(archive,'w:gz') as tar:
            for p in [*files,sums]:tar.add(p,arcname=str(p.relative_to(package)),recursive=False)
    Path(str(archive)+'.sha256').write_text(study.sha(archive)+'  '+archive.name+'\n')
    metadata={'archive':str(archive.relative_to(ROOT)),'sha256':study.sha(archive),'bytes':archive.stat().st_size,
              'participants':60,'paired_repeats':6,'jobs':360,'primary_sessions':3600,'sessions_including_controls':18720,
              'native_compiler_required':False,'scientific_run_launched':False,'readiness_sha256':ready['sha256']}
    study.write(HERE/'bundle-metadata.json',metadata);print(metadata,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare-inputs',action='store_true');p.add_argument('--source',type=Path);p.add_argument('--stage-dir',type=Path)
    a=p.parse_args()
    if a.prepare_inputs:
        source=a.source or Path((ROOT/'deployment/proactive-style-pilot/local-run.txt').read_text().strip())
        prepare_inputs(source.resolve())
    elif a.stage_dir:print(stage(a.stage_dir.resolve()),flush=True)
    else:build()
