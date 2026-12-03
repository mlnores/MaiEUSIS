#!/usr/bin/env python3
"""Extract verified selected models, then build a cold-tested portable bundle."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
import dual_participant_support as study


def prepare_inputs():
    roots = {'score': ROOT / 'reports/profile-fidelity-v2/mab-score-priority-20261203',
             'combined': ROOT / 'reports/profile-fidelity-v2/mab-combined-20261202',
             'support': ROOT / 'reports/repeated-socratic/run-20261130'}
    receipts, selected = {}, {}
    for label, root in roots.items():
        m = study.checked(study.read(root / 'manifest.json'))
        v = study.checked(study.read(root / 'VERIFICATION.json'))
        study.require(v['verified'] and not m['engineering'] and v['manifest_sha256'] == m['sha256'], 'Verified full source required: ' + label)
        for name, value in v['files_sha256'].items():
            study.require(study.sha(root / name) == value, 'Changed source: ' + label + '/' + name)
        receipts[label] = {'manifest': m, 'verification': v}
    bindings = []

    def use(label, name, compressed=False):
        root = roots[label]
        m, v = receipts[label]['manifest'], receipts[label]['verification']
        expected = v['files_sha256'].get(name, m.get('files_sha256', {}).get(name))
        if expected is None and name.startswith('inputs/'):
            expected = m.get('input_files', {}).get(name[7:])
        study.require(expected is not None and study.sha(root / name) == expected, 'Unbound source selection: ' + label + '/' + name)
        bindings.append({'source': label, 'file': name, 'sha256': expected})
        return study.read_job(root / name)['result'] if compressed else study.read(root / name)

    people = use('score', 'inputs/participants.json')
    older_people = use('support', 'inputs/participants.json')
    study.require([p['id'] for p in people] == [p['id'] for p in older_people] and len(people) == 60, 'Cohorts differ')
    history = use('score', 'inputs/histories.json')
    prior_history = use('support', 'inputs/histories.json')
    tbs = use('support', 'inputs/TBS-actors.json')
    public, private, observers, validation = {}, {}, {}, {}
    for person in people:
        who = person['id']
        h = study.models.model.canonical(history[who])
        study.require(len(h) == 200 and study.models.review.observer.rows(h) == study.models.review.observer.rows(study.models.model.canonical(prior_history['MAB'][who])), 'MAB source histories differ')
        reference = study.checked(use('score', 'inputs/reference-' + who + '.json'))
        calibrated = use('score', 'jobs/calibrate-' + who + '.json.gz', True)
        score = calibrated['fits']['moderate']
        study.require(score['cap'] == .5 and score['objective'] == 'absolute_mean_score_error', 'Wrong retained score objective')
        private[who] = {'MAB': {'parameters': reference['parameters'], 'coefficients': reference['member_fit']['coefficients'],
                                 'heads': reference['heads'], 'rt_mask': [r['response_ms'] is not None for r in h],
                                 'score': {'anchor': score['anchor'], 'weight': score['weight']}},
                        'TBS': {'parameters': tbs[who]['state_ridge10'], 'omission': tbs[who]['omission']}}
        public[who] = {'MAB': study.models.review.observer.rows(h[:150]),
                       'TBS': study.models.review.observer.rows(prior_history['TBS'][who][:128])}
        ref = study.checked(use('combined', 'inputs/reference-' + who + '.json'))
        evaluated = use('combined', 'jobs/evaluate-' + who + '.json.gz', True)
        trained = use('combined', f"jobs/train-{ref['fold']}-150.json.gz", True)
        study.require(who not in trained['training_ids'] and ref['fold'] == evaluated['fold'], 'Observer fold leakage')
        observers[who] = {}
        for observer in study.models.OBSERVERS:
            family = 'demo_belief' if observer == 'combined_always' else 'member'
            mode = 'demo' if observer == 'combined_always' else 'pooled'
            observers[who][observer] = {'parameters': ref['parameters'][mode]['150'],
                                        'coefficients': evaluated['models'][observer]['fits']['150']['coefficients'],
                                        'gains': trained['models'][family]['observer']['gains'],
                                        'fit_prefix': 150, 'fold': ref['fold'],
                                        'training_ids': trained['training_ids']}
        validation[who] = {'history': h, 'expected': {o: evaluated['models'][o]['primary']['probabilities'] for o in study.models.OBSERVERS}}
    # Relevant task/dynamic laws must still be identical to the frozen sources.
    frozen = roots['score'] / 'provenance/runtime/socratic_prototype'
    runtime = Path(study.policy.__file__).resolve().parent
    for name in ('simulation.py', 'reconstruction/mab_structure.py', 'reconstruction/mab_dynamic.py',
                 'tasks/mab_execution.py', 'tasks/tbs_execution.py', 'reconstruction/tbs_structure.py'):
        study.require(study.sha(frozen / name) == study.sha(runtime / name), 'Frozen task/learning code differs: ' + name)
    directory = HERE / 'inputs'
    study.require(not directory.exists(), 'Inputs already exist; do not silently replace a frozen selection')
    directory.mkdir()
    for name, value in {'participants': people, 'public': public, 'private': private,
                        'observers': observers, 'validation': validation}.items():
        study.write(directory / (name + '.json'), value)
    study.write(directory / 'SOURCE_BINDINGS.json', study.seal({'sources': receipts, 'selected_files': bindings,
                 'selection': {'behaviour_generator': 'duration_member: best retained balanced behavioural actor',
                               'score_generator': 'moderate: recommended outcome-first compromise, not absolute minimum score error',
                               'primary_observer': 'combined_always: lowest primary held-out NLL in combined comparison',
                               'control_observer': 'member', 'tbs': 'state_ridge10 with contextual observer'}}))
    files = {p.name: study.sha(p) for p in sorted(directory.glob('*.json'))}
    study.write(directory / 'INPUTS.json', study.seal({'files_sha256': files,
                  'packages': study.implementation()['packages'], 'participants': 60,
                  'notice': 'Observer fits prefix150, actor fits full200; no additional fitting or native compiler required.'}))
    print('Prepared frozen inputs:', directory)


def stage(destination):
    study.validate_inputs(HERE / 'inputs')
    shutil.copytree(HERE / 'inputs', destination / 'deployment/dual-participant-support/inputs')
    for p in sorted((ROOT / 'scripts').glob('*.py')):
        target = destination / 'scripts' / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    runtime = Path(study.policy.__file__).resolve().parent
    for p in study.runtime_paths():
        target = destination / 'runtime/socratic_prototype' / p.relative_to(runtime)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    for name in ('DESIGN.md', 'RUNBOOK.md', 'requirements-vm.txt', 'run_study.sh', 'build_bundle.py',
                 'launch_compute01.sh', 'launch_guest.sh', 'tmux_entry.sh'):
        target = destination / 'deployment/dual-participant-support' / name
        shutil.copyfile(HERE / name, target)
    for name in ('test_dual_participant_support.py',):
        target = destination / 'tests' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'tests' / name, target)


def build():
    ready = study.checked(study.read(HERE / 'validation/READY.json'))
    study.require(ready['ready'] and ready['implementation'] == study.implementation(), 'Repeat engineering/cold-bundle checks for this code')
    study.require(ready['input_receipt_sha256'] == study.sha(HERE / 'inputs/INPUTS.json'), 'Engineering used different inputs')
    for name, value in ready['files_sha256'].items():
        study.require(study.sha(HERE / name) == value, 'Changed engineering evidence: ' + name)
    archive = HERE / 'dual-participant-support-bundle.tar.gz'
    with tempfile.TemporaryDirectory(prefix='dual-support-bundle-') as temp:
        destination = Path(temp)
        stage(destination)
        target = destination / 'deployment/dual-participant-support/validation'
        target.mkdir()
        shutil.copyfile(HERE / 'validation/READY.json', target / 'READY.json')
        files = sorted(p for p in destination.rglob('*') if p.is_file())
        sums = destination / 'BUNDLE_SHA256SUMS'
        sums.write_text(''.join(study.sha(p) + '  ' + str(p.relative_to(destination)) + '\n' for p in files))
        with tarfile.open(archive, 'w:gz') as tar:
            for p in [*files, sums]:
                tar.add(p, arcname=str(p.relative_to(destination)), recursive=False)
    Path(str(archive) + '.sha256').write_text(study.sha(archive) + '  ' + archive.name + '\n')
    metadata = {'archive': str(archive.relative_to(ROOT)), 'sha256': study.sha(archive), 'bytes': archive.stat().st_size,
                'participants': 60, 'repeats': 6, 'jobs': 360, 'sessions_per_job': 80, 'full_sessions': 28800,
                'trials': 5713920, 'native_compiler_required': False, 'scientific_run_launched': False,
                'engineering_ready_sha256': ready['sha256']}
    study.write(HERE / 'bundle-metadata.json', metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-inputs', action='store_true')
    parser.add_argument('--stage-dir', type=Path)
    args = parser.parse_args()
    if args.prepare_inputs:
        prepare_inputs()
    elif args.stage_dir:
        stage(args.stage_dir.resolve())
    else:
        build()
