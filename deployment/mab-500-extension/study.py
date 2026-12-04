#!/usr/bin/env python3
"""Frozen, resumable MAB-only 500-trial extension with exact-prefix checks."""
import argparse
import concurrent.futures
import copy
import gzip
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
for folder in ('scripts', 'deployment/participant-reconsideration', 'deployment/proactive-style-pilot', 'deployment/paired-support-report'):
    sys.path.insert(0, str(ROOT / folder))
import style_study as original
import report_data as receipts
import extended_models as extension

read, write, sha, seal, checked, require, digest, lease = (
    getattr(original, k) for k in ('read', 'write', 'sha', 'seal', 'checked', 'require', 'digest', 'lease'))
VERSION = 'mab-500-extension-1.0'
CONDITIONS = ('A', 'C', 'D', 'E', 'F')
NUMERIC_FILES = ('study.py', 'extended_models.py')
STATE = None


def implementation():
    return {'original': original.implementation(), 'extension': {n: sha(HERE / n) for n in NUMERIC_FILES},
            'receipt_helper': sha(ROOT / 'deployment/paired-support-report/report_data.py')}


def prepare(root, source):
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty run directory')
    evidence = receipts.source(source)
    m = evidence['manifest']
    require(m['implementation'] == original.implementation(), 'Original numerical implementation changed')
    original.validate_inputs(source / 'inputs')
    cfg = copy.deepcopy(m['configuration'])
    cfg.update(horizon=500, conditions=list(CONDITIONS), maximum_prompts=25,
               slots={'MAB': list(range(20, 501, 20))}, sessions_per_job=5,
               bootstrap_seed=20261204, bootstrap_samples=20000)
    require(len(cfg['ids']) == 60 and cfg['repeats'] == 6, 'Same60 and six paired repeats required')
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'inputs', root / 'inputs')
    original.snapshot(root)
    for name in (*NUMERIC_FILES, 'DESIGN.md'):
        target = root / 'provenance/extension' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / name, target)
    shutil.copyfile(HERE / 'DESIGN.md', root / 'DESIGN.md')
    write(root / 'provenance/source-manifest.json', m)
    write(root / 'provenance/source-verification.json', evidence['verification'])
    files = {str(p.relative_to(root)): sha(p) for d in ('inputs', 'provenance')
             for p in sorted((root / d).rglob('*')) if p.is_file()}
    manifest = seal({'version': VERSION, 'engineering': False, 'configuration': cfg,
                     'implementation': implementation(), 'files_sha256': files,
                     'source': str(source), 'source_manifest_sha256': m['sha256'],
                     'source_verification_sha256': evidence['verification']['sha256'],
                     'design_sha256': sha(root / 'DESIGN.md')})
    write(root / 'manifest.json', manifest)
    status(root, manifest, 'prepared')
    return manifest


def load(root):
    m = checked(read(root / 'manifest.json'))
    require(m['version'] == VERSION and m['implementation'] == implementation(), 'Frozen numerical implementation changed')
    require(sha(root / 'DESIGN.md') == m['design_sha256'] == sha(HERE / 'DESIGN.md'), 'Protocol changed')
    for name, value in m['files_sha256'].items():
        require(sha(root / name) == value, 'Changed input/provenance: ' + name)
    return m


def jobs(m):
    return [(who, r) for who in m['configuration']['ids'] for r in range(6)]


def status(root, m, state, verified=False):
    count = sum((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in jobs(m))
    write(root / 'status.json', {'status': state, 'verified': verified, 'engineering': False,
                                'completed_jobs': count, 'total_jobs': 360,
                                'sessions': count * 5, 'trials_per_session': 500})


def initialize(root):
    global STATE
    root = Path(root)
    m = load(root)
    data = {n: read(root / 'inputs' / (n + '.json')) for n in ('participants', 'public', 'private', 'observers')}
    v = checked(read(root / 'provenance/source-verification.json'))
    STATE = root, m, data, v


def scientific_job(who, repeat, controls=False):
    root, m, data, source_v = STATE
    name = f'jobs/{who}-r{repeat}.json.gz'
    source_path = Path(m['source']) / name
    require(sha(source_path) == source_v['files_sha256'][name], 'Changed original scientific job')
    saved = json.loads(gzip.decompress(source_path.read_bytes()))
    require(saved['manifest_sha256'] == m['source_manifest_sha256'], 'Wrong original job scope')
    references = {s['case']['id']: s for s in saved['result']['sessions']
                  if s['task'] == 'MAB' and s['case']['id'] in CONDITIONS}
    require(set(references) == set(CONDITIONS), 'Missing original primary cell')
    sessions = {}
    for c in CONDITIONS:
        session = extension.run_session(data, m['configuration'], who, repeat, c)
        require(session['trials'][:200] == references[c]['trials'], f'{who} r{repeat} {c}: first200 rows changed')
        require([v for v in session['cues'] if v['index'] <= 200] == references[c]['cues'], f'{who} r{repeat} {c}: first200 cues changed')
        total = 0
        for i, row in enumerate(session['trials'], 1):
            total += row['outcome']
            require(row['index'] == i and row['score_after'] == total, 'Score accumulation mismatch')
        require([r['timed_out'] for r in session['trials']] == [r['timed_out'] for r in (session if c == 'A' else sessions['A'])['trials']],
                'Support altered omission draws')
        sessions[c] = session
    if controls:
        for c in CONDITIONS[1:]:
            ignored = extension.run_session(data, m['configuration'], who, repeat, c, ignored=True)
            def public_path(s):
                return [{k: r[k] for k in ('index', 'choice', 'timed_out', 'outcome', 'response_ms', 'score_after')} for r in s['trials']]
            require(public_path(ignored) == public_path(sessions['A']), 'Ignored support changed500-trial A')
    return {'participant': who, 'repeat': repeat, 'sessions': sessions,
            'first200_rows_and_cues_exact': True, 'ignored_controls_passed': controls}


def worker(who, repeat, stage):
    root, m, _, _ = STATE
    prefix = 'preflight' if stage == 'preflight' else 'jobs'
    path = root / prefix / f'{who}-r{repeat}.json.gz'
    if path.exists() and stage != 'replay':
        saved = original.old.read_job(path)
        require(saved['manifest_sha256'] == m['sha256'], 'Wrong checkpoint scope')
    else:
        result = scientific_job(who, repeat, controls=stage == 'preflight')
        if stage == 'replay':
            saved = original.old.read_job(path)
            require(saved['manifest_sha256'] == m['sha256'] and saved['result'] == result, 'Complete numerical replay mismatch')
        else:
            original.old.write_job(path, {'manifest_sha256': m['sha256'], 'result': result})
    return str(path.relative_to(root)), sha(path)


def run(root, m, workers, stage):
    todo = [(who, 0) for who in m['configuration']['fixtures']] if stage == 'preflight' else jobs(m)
    start = time.monotonic()
    status(root, m, 'preflight' if stage == 'preflight' else 'verifying' if stage == 'replay' else 'running')
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(str(root),)) as pool:
        futures = {pool.submit(worker, who, repeat, stage): (who, repeat) for who, repeat in todo}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, value = future.result()
            hashes[name] = value
            print(stage, n, '/', len(todo), *futures[future], f'{time.monotonic()-start:.1f}s elapsed', flush=True)
            if stage != 'preflight':
                status(root, m, 'verifying' if stage == 'replay' else 'running')
    if stage == 'preflight':
        write(root / 'PREFLIGHT.json', seal({'ready': True, 'manifest_sha256': m['sha256'],
              'fixtures': m['configuration']['fixtures'], 'ignored_support_500_exact': True, 'files_sha256': hashes}))
    elif stage == 'run':
        status(root, m, 'run_complete')
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/mab-500-extension/20261204')
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/proactive-style-pilot/local-20261203T155026Z')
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
            p = checked(read(root / 'PREFLIGHT.json'))
            require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Complete preflight first')
            run(root, m, args.workers, 'run')
        if args.stage in ('verify', 'all'):
            hashes = run(root, m, args.workers, 'replay')
            p = checked(read(root / 'PREFLIGHT.json'))
            require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Wrong preflight scope')
            for name, value in p['files_sha256'].items():
                require(sha(root / name) == value, 'Changed preflight')
            hashes.update(p['files_sha256']); hashes.update(m['files_sha256'])
            hashes.update({n: sha(root / n) for n in ('manifest.json', 'DESIGN.md', 'PREFLIGHT.json')})
            write(root / 'VERIFICATION.json', seal({'verified': True, 'manifest_sha256': m['sha256'],
                  'full_jobs_replayed': 360, 'sessions_replayed': 1800, 'first200_exact_sessions': 1800,
                  'trials_per_session': 500, 'files_sha256': hashes}))
            status(root, m, 'complete', verified=True)


if __name__ == '__main__':
    main()
