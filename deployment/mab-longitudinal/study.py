#!/usr/bin/env python3
"""Resumable, participant-sequential longitudinal MAB calibration comparison."""
import argparse
import concurrent.futures
import copy
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'deployment/mab-500-extension'))
spec = importlib.util.spec_from_file_location('mab500_source', ROOT / 'deployment/mab-500-extension/study.py')
source_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_module)
import longitudinal
import calibration

read, write, sha, seal, checked, require, digest, lease = (
    getattr(source_module, k) for k in ('read', 'write', 'sha', 'seal', 'checked', 'require', 'digest', 'lease'))
VERSION = 'mab-longitudinal-1.0'
NUMERIC_FILES = ('study.py', 'longitudinal.py', 'calibration.py')
CONDITIONS = ('A', 'C', 'D', 'E', 'F')
STATE = None


def implementation():
    return {'source': source_module.implementation(), 'longitudinal': {n: sha(HERE / n) for n in NUMERIC_FILES}}


def prepare(root, source):
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty output directory')
    m = source_module.load(source)
    v = checked(read(source / 'VERIFICATION.json'))
    status = read(source / 'status.json')
    require(status['verified'] and status['status'] == 'complete' and not m['engineering'], 'Verified500 source required')
    require(v['manifest_sha256'] == m['sha256'] and v['full_jobs_replayed'] == 360, 'Source replay incomplete')
    for name, value in v['files_sha256'].items():
        require(sha(source / name) == value, 'Changed source artifact: ' + name)
    cfg = copy.deepcopy(m['configuration'])
    cfg.update(calibration=calibration.SETTINGS, ordered_sessions=list(range(6)), scientific_jobs=60,
               primary_sessions=[1, 2, 3, 4, 5], primary_contrasts=['E persistent-reset', 'F persistent-reset'])
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'inputs', root / 'inputs')
    shutil.copytree(source / 'provenance', root / 'provenance/source-package')
    for name in (*NUMERIC_FILES, 'DESIGN.md'):
        target = root / 'provenance/longitudinal' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / name, target)
    shutil.copyfile(HERE / 'DESIGN.md', root / 'DESIGN.md')
    write(root / 'provenance/source-manifest.json', m)
    write(root / 'provenance/source-verification.json', v)
    files = {str(p.relative_to(root)): sha(p) for d in ('inputs', 'provenance')
             for p in sorted((root / d).rglob('*')) if p.is_file()}
    manifest = seal({'version': VERSION, 'engineering': False, 'configuration': cfg,
                     'implementation': implementation(), 'files_sha256': files,
                     'source': str(source), 'source_manifest_sha256': m['sha256'],
                     'design_sha256': sha(root / 'DESIGN.md')})
    write(root / 'manifest.json', manifest)
    update_status(root, manifest, 'prepared')
    return manifest


def load(root):
    m = checked(read(root / 'manifest.json'))
    require(m['version'] == VERSION and m['implementation'] == implementation(), 'Frozen numerical implementation changed')
    require(m['configuration']['calibration'] == calibration.SETTINGS, 'Calibration settings changed')
    require(sha(root / 'DESIGN.md') == m['design_sha256'] == sha(HERE / 'DESIGN.md'), 'Protocol changed')
    for name, value in m['files_sha256'].items():
        require(sha(root / name) == value, 'Changed input/provenance: ' + name)
    return m


def update_status(root, m, state, verified=False):
    done = sum((root / 'jobs' / f'{who}.json.gz').exists() for who in m['configuration']['ids'])
    write(root / 'status.json', {'status': state, 'verified': verified, 'engineering': False,
                                'completed_jobs': done, 'total_jobs': 60,
                                'closed_loop_sessions': done * 30, 'fixed_path_sessions': done * 30,
                                'ordered_sessions_per_person_condition': 6, 'trials_per_session': 500})


def initialize(root):
    global STATE
    root = Path(root)
    m = load(root)
    data = {n: read(root / 'inputs' / (n + '.json')) for n in ('participants', 'public', 'private', 'observers')}
    source_v = checked(read(root / 'provenance/source-verification.json'))
    STATE = root, m, data, source_v


def path(session):
    keys = ('index', 'choice', 'timed_out', 'choice_eligible', 'model_eligible', 'outcome', 'response_ms', 'score_after')
    return [{k: row[k] for k in keys} for row in session['trials']]


def reference(session):
    return {'curve': [0] + [int(row['score_after']) for row in session['trials']],
            'delivery': [int(row['new_prompt']) for row in session['trials']],
            'exposure': session['exposure'], 'prediction': longitudinal.source_scores(session)}


def scientific_job(who):
    root, m, data, source_v = STATE
    source = Path(m['source'])
    references, hashes = {}, {}
    for r in range(6):
        name = f'jobs/{who}-r{r}.json.gz'
        raw = (source / name).read_bytes()
        require(sha(source / name) == source_v['files_sha256'][name], 'Changed source job')
        saved = json.loads(gzip.decompress(raw))
        require(saved['manifest_sha256'] == m['source_manifest_sha256'], 'Wrong source job scope')
        references[r] = saved['result']['sessions']
        hashes[name] = sha(source / name)
    cells = {}
    for c in CONDITIONS:
        live, shadow = calibration.Calibration(), calibration.Calibration()
        sessions = []
        for r in range(6):
            previous = references[r][c]
            result = longitudinal.run_session(data, m['configuration'], who, r, c, live)
            if r == 0:
                require({k: result[k] for k in previous} == previous, c + ': first session changed')
            if c in ('A', 'C', 'D'):
                require(path(result) == path(previous), c + ': shadow calibration altered actions/RT')
            omission = [row['timed_out'] for row in previous['trials']]
            require([row['timed_out'] for row in result['trials']] == omission, 'Omission pairing changed')
            require(result['calibration']['before']['completed_sessions'] == r, 'Future session entered calibration')
            shadow_result = longitudinal.shadow_session(data['observers'][who]['combined_always'], previous, r, shadow)
            require(shadow_result['baseline'] == reference(previous)['prediction'], 'Fixed-path prediction comparator changed')
            if r == 0:
                require(shadow_result['persistent'] == shadow_result['baseline'], 'First shadow session not exact')
            sessions.append({'repeat': r, 'persistent': result, 'reset': reference(previous), 'shadow': shadow_result})
        cells[c] = sessions
    return {'participant': who, 'cells': cells, 'source_job_sha256': hashes,
            'first_session_exact': True, 'A_C_D_action_RT_paths_exact': True,
            'calibration_chains_separate': True, 'task_state_resets': True}


def worker(who, stage):
    root, m, _, _ = STATE
    prefix = 'preflight' if stage == 'preflight' else 'jobs'
    target = root / prefix / (who + '.json.gz')
    if target.exists() and stage != 'replay':
        saved = source_module.original.old.read_job(target)
        require(saved['manifest_sha256'] == m['sha256'], 'Wrong checkpoint scope')
    else:
        result = scientific_job(who)
        if stage == 'replay':
            saved = source_module.original.old.read_job(target)
            require(saved['manifest_sha256'] == m['sha256'] and saved['result'] == result, 'Full chain replay mismatch')
        else:
            source_module.original.old.write_job(target, {'manifest_sha256': m['sha256'], 'result': result})
    return str(target.relative_to(root)), sha(target)


def run(root, m, workers, stage):
    people = m['configuration']['fixtures'] if stage == 'preflight' else m['configuration']['ids']
    update_status(root, m, 'preflight' if stage == 'preflight' else 'verifying' if stage == 'replay' else 'running')
    start = time.monotonic()
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(str(root),)) as pool:
        futures = {pool.submit(worker, who, stage): who for who in people}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, value = future.result()
            hashes[name] = value
            print(stage, n, '/', len(people), futures[future], f'{time.monotonic()-start:.1f}s elapsed', flush=True)
            if stage != 'preflight':
                update_status(root, m, 'verifying' if stage == 'replay' else 'running')
    if stage == 'preflight':
        write(root / 'PREFLIGHT.json', seal({'ready': True, 'manifest_sha256': m['sha256'],
              'first_sessions_exact': True, 'A_C_D_paths_exact': True, 'task_state_resets': True,
              'fixed_path_observer_replayed_exactly': True, 'files_sha256': hashes}))
    elif stage == 'run':
        update_status(root, m, 'run_complete')
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/mab-longitudinal/20261204')
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/mab-500-extension/20261204')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stage', choices=('prepare', 'preflight', 'run', 'verify', 'all'), default='all')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    if not (root / 'manifest.json').exists():
        prepare(root, args.source.resolve())
    m = load(root)
    if args.stage == 'prepare':
        return
    with lease(root / '.runner.lock'):
        if args.stage in ('preflight', 'all'):
            run(root, m, args.workers, 'preflight')
        if args.stage in ('run', 'all'):
            pre = checked(read(root / 'PREFLIGHT.json'))
            require(pre['ready'] and pre['manifest_sha256'] == m['sha256'], 'Complete preflight first')
            run(root, m, args.workers, 'run')
        if args.stage in ('verify', 'all'):
            hashes = run(root, m, args.workers, 'replay')
            pre = checked(read(root / 'PREFLIGHT.json'))
            require(pre['ready'] and pre['manifest_sha256'] == m['sha256'], 'Wrong preflight scope')
            for name, value in pre['files_sha256'].items():
                require(sha(root / name) == value, 'Changed preflight')
            hashes.update(pre['files_sha256']); hashes.update(m['files_sha256'])
            hashes.update({n: sha(root / n) for n in ('manifest.json', 'DESIGN.md', 'PREFLIGHT.json')})
            write(root / 'VERIFICATION.json', seal({'verified': True, 'manifest_sha256': m['sha256'],
                  'full_participant_chains_replayed': 60, 'closed_loop_sessions_replayed': 1800,
                  'fixed_path_sessions_replayed': 1800, 'exact_first_sessions': 300,
                  'A_C_D_action_RT_sessions_exact': 1080, 'files_sha256': hashes}))
            update_status(root, m, 'complete', verified=True)


if __name__ == '__main__':
    main()
