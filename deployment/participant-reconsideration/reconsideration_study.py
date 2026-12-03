#!/usr/bin/env python3
"""Frozen recipient-owned reconsideration experiment; retains moderate scores."""
import argparse
from collections import Counter
import concurrent.futures
import copy
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'runtime' if (ROOT / 'runtime').exists() else ROOT))
sys.dont_write_bytecode = True
import numpy as np
import dual_participant_support as old
import participant_response as response

read, write, sha, seal, checked, require, digest, lease = (
    getattr(old, k) for k in ('read', 'write', 'sha', 'seal', 'checked', 'require', 'digest', 'lease'))
VERSION = 'participant-reconsideration-1.0'
TASKS = (('MAB', 'score_moderate', 'combined_always'), ('TBS', 'state_ridge10', 'contextual'))


def implementation():
    return {'base': old.implementation(), 'experiment': {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}}


def reference_record(session):
    return {**{k: session[k] for k in ('signature', 'metrics', 'prediction')},
            'trials_digest': digest(session['trials']), 'cues_digest': digest(session['cues']),
            'shadow_digest': digest(session['shadow_events'])}


def snapshot(root):
    package = root / 'provenance/package'
    for p in sorted((ROOT / 'scripts').glob('*.py')):
        target = package / 'scripts' / p.name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
    runtime = Path(old.policy.__file__).resolve().parent
    for p in old.runtime_paths():
        target = package / 'runtime/socratic_prototype' / p.relative_to(runtime)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.suffix in ('.py', '.md', '.sh'):
            target = package / 'deployment/participant-reconsideration' / p.name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)


def prepare(root, source, engineering=False):
    source_manifest = old.load(source)
    verification = old.verified_reuse(source, source_manifest)
    require(not source_manifest['engineering'] and verification['full_jobs_replayed'] == 360, 'Verified full source study required')
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty run directory')
    people = read(source / 'inputs/participants.json')
    fixtures = source_manifest['configuration']['fixtures']
    cfg = copy.deepcopy(source_manifest['configuration'])
    cfg.update(ids=fixtures if engineering else [p['id'] for p in people], repeats=1 if engineering else 6,
               generators=['score_moderate'], observers=['combined_always'], response_modes=list(response.MODES),
               primary_observer='combined_always', scenarios=list(old.SCENARIOS))
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'inputs', root / 'inputs')
    legacy_bindings = {}
    for who in cfg['ids']:
        for repeat in range(cfg['repeats']):
            name = f'jobs/{who}-r{repeat}.json.gz'
            require(sha(source / name) == verification['files_sha256'][name], 'Changed source job')
            saved = old.read_job(source / name)
            require(saved['manifest_sha256'] == source_manifest['sha256'], 'Wrong source scope')
            records = {}
            for session in saved['result']['sessions']:
                cell = tuple(session[k] for k in ('task', 'generator', 'observer'))
                if cell in TASKS:
                    records['|'.join((session['task'], session['arm'], session['scenario']))] = reference_record(session)
            require(len(records) == 32, 'Expected exactly two original task cells')
            target = root / 'inputs/legacy' / f'{who}-r{repeat}.json'
            write(target, seal({'source_file': name, 'source_sha256': verification['files_sha256'][name], 'records': records}))
            legacy_bindings[name] = verification['files_sha256'][name]
        print('Prepared references', who, flush=True)
    write(root / 'provenance/source-manifest.json', source_manifest)
    write(root / 'provenance/source-verification.json', verification)
    shutil.copyfile(HERE / 'DESIGN.md', root / 'DESIGN.md')
    snapshot(root)
    files = {str(p.relative_to(root)): sha(p) for folder in ('inputs', 'provenance')
             for p in sorted((root / folder).rglob('*')) if p.is_file()}
    manifest = seal({'version': VERSION, 'engineering': engineering, 'configuration': cfg,
                     'implementation': implementation(), 'files_sha256': files, 'design_sha256': sha(root / 'DESIGN.md'),
                     'source_manifest_sha256': source_manifest['sha256'], 'source_jobs': legacy_bindings,
                     'source_namespace_reused_for_paired_mechanism_comparison': True})
    write(root / 'manifest.json', manifest)
    status(root, manifest, 'prepared')
    return manifest


def load(root):
    m = checked(read(root / 'manifest.json'))
    require(m['version'] == VERSION and m['implementation'] == implementation(), 'Frozen experiment code/platform/packages changed')
    require(sha(root / 'DESIGN.md') == m['design_sha256'] == sha(HERE / 'DESIGN.md'), 'Frozen protocol changed')
    for name, value in m['files_sha256'].items():
        require(sha(root / name) == value, 'Frozen input/provenance changed: ' + name)
    return m


def run_session(data, cfg, who, repeat, task, generator, observer, mode, arm, scenario):
    seed = f'{cfg["seed"]}:{who}:{repeat}:{task}'
    sid = 'dual_' + digest([who, repeat, task])[:20]
    donor = cfg['donors'][who] if arm == 'history_shuffled' else who
    historical = data['public'][donor][task]
    if task == 'MAB':
        actor = old.models.Participant(data['private'][who]['MAB'], 'score_moderate', seed, sid)
        predictor = old.models.Predictor(data['observers'][donor]['combined_always'], 'combined_always')
    else:
        spec = data['private'][who]['TBS']
        actor = old.previous.TBSActor('state_ridge10', spec['parameters'], spec['omission'], seed, sid)
        predictor = None
        contextual = response.ContextForecast(historical)
    processor = response.Reconsideration(mode, task, cfg['receptiveness'], cfg['strength'])
    cues, trials, scored, shadow, private_processing = [], [], [], [], []
    while not actor.env.done:
        event = actor.evaluation(); index = event['index']
        if predictor:
            forecast = dict(zip(old.models.ARMS, map(float, predictor.predict())))
        else:
            forecast = contextual.predict(event)
        public = None
        slot = index in cfg['slots'][task]
        if slot:
            public = old.models.decision(task, historical, actor.history, event, [seed, index], forecast)
            shadow.append({'index': index, 'intervene': public['evidence']['shadow_intervene'],
                           'expected_public_disadvantage': public['evidence']['expected_public_disadvantage'], 'focus': public['focus']})
        baseline = actor.baseline()
        if slot:
            processor.receive(index, public, arm, scenario)
        adjusted, trace = processor.apply(index, baseline,
            q=actor.state.q if task == 'MAB' else None, counts=actor.state.counts if task == 'MAB' else None,
            previous=actor.state.previous if task == 'MAB' else None, event=event,
            decision=public, arm=arm, scenario=scenario)
        if trace is not None:
            private_processing.append({'index': index, 'is_question_slot': slot, 'processing': trace,
                                       'baseline': baseline, 'executed': adjusted})
        if slot:
            cues.append({'index': index, 'historical_source': donor, 'message': old.policy.wording(public, arm),
                         'decision': public, 'private_execution': {'baseline': baseline, 'response': adjusted},
                         'active': max(abs(adjusted[a] - baseline[a]) for a in baseline) > 1e-12})
        actor.step(adjusted)
        row = old.models.public_row(actor.history[-1])
        item = old.models.score_prediction(forecast, row, tuple(forecast))
        if item is not None: scored.append(item)
        trials.append({**row, 'forecast': forecast})
        if predictor: predictor.observe(row)
        else: contextual.observe(row)
    require([c['index'] for c in cues] == cfg['slots'][task], 'Common delivery changed')
    budget = sum(p['processing']['strength'] for p in private_processing)
    between = [p for p in private_processing if not p['is_question_slot']]
    require(mode not in ('legacy', 'own_immediate') or not between, 'Immediate review persisted between questions')
    return {'task': task, 'generator': generator, 'observer': observer, 'response_mode': mode, 'arm': arm, 'scenario': scenario,
            'metrics': old.previous.metrics(task, actor), 'prediction': old.prediction_metrics(scored),
            'signature': old.previous.signature(actor.history), 'trials': trials, 'cues': cues, 'shadow_events': shadow,
            'private_processing': private_processing,
            'exposure': {'sum_strength': budget, 'sum_tv': sum(p['processing']['tv'] for p in private_processing),
                         'active_steps': sum(p['processing']['tv'] > 1e-12 for p in private_processing),
                         'between_question_active_steps': sum(p['processing']['tv'] > 1e-12 for p in between)}}


def run_case(root, manifest, who, repeat):
    started = time.monotonic(); data = old.inputs(root); cfg = manifest['configuration']
    reference = checked(read(root / 'inputs/legacy' / f'{who}-r{repeat}.json'))['records']
    sessions, coverage = [], Counter()
    for task, generator, observer in TASKS:
        baseline = old.run_session(data, cfg, who, repeat, task, generator, observer, 'A', 'unassisted')
        old.check_reference(data, cfg, who, repeat, task, generator, baseline)
        require(reference_record(baseline) == reference['|'.join((task, 'A', 'unassisted'))], 'Unassisted source changed')
        baseline.update(response_mode='A', exposure={'sum_strength': 0., 'sum_tv': 0., 'active_steps': 0, 'between_question_active_steps': 0})
        sessions.append(baseline)
        omissions = [r['timed_out'] for r in baseline['trials']]
        for mode in response.MODES:
            for scenario in old.SCENARIOS:
                group = {}
                for arm in old.ARMS:
                    result = run_session(data, cfg, who, repeat, task, generator, observer, mode, arm, scenario)
                    group[arm] = result; sessions.append(result)
                    require([r['timed_out'] for r in result['trials']] == omissions, 'Support changed omission draws')
                    if scenario == 'ignored': require(result['signature'] == baseline['signature'], 'Ignored response changed A')
                    if mode == 'legacy': require(reference_record(result) == reference['|'.join((task, arm, scenario))], 'Legacy source reproduction differs')
                    key = '|'.join((task, mode, scenario, arm))
                    for field in result['exposure']: coverage[key + '|' + field] += result['exposure'][field]
                require(group['focus_ignored']['signature'] == group['generic']['signature'], 'Focus-ignored differs from generic')
                require(group['targeted']['exposure']['sum_strength'] == group['generic']['exposure']['sum_strength'], 'Unequal processing budgets')
                coverage['|'.join((task, mode, scenario, 'different_content_slots'))] += sum(
                    a['private_execution']['response'] != b['private_execution']['response']
                    for a, b in zip(group['targeted']['cues'], group['generic']['cues']))
    return {'participant': who, 'repeat': repeat, 'sessions': sessions, 'coverage': dict(coverage),
            'human_validation': old.human_predictions(data, who) if repeat == 0 else None,
            'elapsed_seconds': time.monotonic() - started}


def tasks(m):
    return [(who, r) for who in m['configuration']['ids'] for r in range(m['configuration']['repeats'])]


def status(root, m, state, verified=False):
    done = sum((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in tasks(m))
    write(root / 'status.json', {'status': state, 'verified': verified, 'engineering': m['engineering'],
                                'completed_jobs': done, 'total_jobs': len(tasks(m))})


def worker(root, who, repeat, prefix='jobs', replay=False):
    root = Path(root); m = load(root); path = root / prefix / f'{who}-r{repeat}.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with lease(path.with_suffix('.lock')):
        if path.exists() and not replay:
            saved = old.read_job(path); require(saved['manifest_sha256'] == m['sha256'], 'Wrong job scope')
        else:
            result = run_case(root, m, who, repeat)
            if replay:
                saved = old.read_job(path); require(saved['manifest_sha256'] == m['sha256'], 'Wrong replay scope')
                require({k: v for k, v in result.items() if k != 'elapsed_seconds'} ==
                        {k: v for k, v in saved['result'].items() if k != 'elapsed_seconds'}, 'Numerical replay differs')
            else:
                old.write_job(path, {'manifest_sha256': m['sha256'], 'result': result}); saved = old.read_job(path)
    return {'file': str(path.relative_to(root)), 'sha256': sha(path), 'seconds': saved['result']['elapsed_seconds']}


def run(root, workers, preflight=False, replay=False, max_jobs=None):
    m = load(root); todo = [(who, 0) for who in m['configuration']['fixtures']] if preflight else tasks(m)
    prefix = 'preflight' if preflight else 'jobs'
    if max_jobs is not None:
        require(not replay and not preflight and max_jobs > 0, 'Batch limit applies only to run')
        todo = [(who, r) for who, r in todo if not (root / prefix / f'{who}-r{r}.json.gz').exists()][:max_jobs]
    if not preflight: status(root, m, 'verifying' if replay else 'running')
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        fs = {pool.submit(worker, str(root), who, r, prefix, replay): (who, r) for who, r in todo}
        for future in concurrent.futures.as_completed(fs):
            item = future.result(); hashes[item['file']] = item['sha256']
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed', *fs[future], f"{item['seconds']:.1f}s", flush=True)
            if not preflight: status(root, m, 'verifying' if replay else 'running')
    if preflight:
        counts = Counter()
        for who, r in todo: counts.update(old.read_job(root / prefix / f'{who}-r{r}.json.gz')['result']['coverage'])
        for task, _, _ in TASKS:
            for mode in response.MODES:
                require(counts[f'{task}|{mode}|review|different_content_slots'] > 0, 'Inactive content contrast')
                require(counts[f'{task}|{mode}|review|targeted|active_steps'] > 0, 'Inactive recipient response')
                if mode in ('own_half5', 'own_half20'):
                    require(counts[f'{task}|{mode}|review|generic|between_question_active_steps'] > 0, 'Inactive carryover')
        write(root / 'PREFLIGHT.json', seal({'manifest_sha256': m['sha256'], 'ready': True, 'coverage': dict(counts), 'files_sha256': hashes}))
    elif not replay:
        status(root, m, 'run_complete' if all((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in tasks(m)) else 'incomplete')
    return hashes


def verified_reuse(root, m):
    v = checked(read(root / 'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256'] == m['sha256'], 'Wrong verification scope')
    for name, value in v['files_sha256'].items(): require(sha(root / name) == value, 'Changed verified artifact: ' + name)


def verify(root, workers):
    import reconsideration_summary as summary
    m = load(root); saved = checked(read(root / 'summary.json'))
    hashes = run(root, workers, replay=True)
    require(saved == summary.summarize(root, save=False), 'Aggregation replay differs')
    p = checked(read(root / 'PREFLIGHT.json')); require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Wrong preflight')
    for name, value in p['files_sha256'].items(): require(sha(root / name) == value, 'Changed preflight')
    hashes.update(p['files_sha256']); hashes.update(m['files_sha256'])
    for name in ('manifest.json', 'DESIGN.md', 'summary.json', 'REPORT.txt', 'PREFLIGHT.json'): hashes[name] = sha(root / name)
    write(root / 'VERIFICATION.json', seal({'verified': True, 'manifest_sha256': m['sha256'], 'full_jobs_replayed': len(tasks(m)),
                                           'files_sha256': hashes, 'scope': 'Every trajectory, own-state response, cue, exposure, legacy equality, observer forecast and aggregate replayed.'}))
    status(root, m, 'complete', verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'preflight', 'run', 'summarize', 'verify', 'all'), default='all')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--max-jobs', type=int)
    args = parser.parse_args(); root = args.output_dir.resolve()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    if args.stage == 'prepare' or args.stage == 'all' and not (root / 'manifest.json').exists():
        source = args.source or Path((ROOT / 'deployment/dual-participant-support/local-run.txt').read_text().strip())
        prepare(root, source.resolve(), args.engineering)
        if args.stage == 'prepare': return
    with lease(root / '.runner.lock'):
        m = load(root); require(m['engineering'] == args.engineering, 'Engineering mode mismatch')
        if args.stage == 'all' and read(root / 'status.json')['verified']:
            verified_reuse(root, m); print('Already complete and verified; reused unchanged.', flush=True); return
        if args.stage in ('preflight', 'all'): run(root, args.workers, preflight=True)
        if args.stage in ('run', 'all'):
            p = checked(read(root / 'PREFLIGHT.json')); require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Complete preflight first')
            run(root, args.workers, max_jobs=args.max_jobs)
        if args.stage in ('summarize', 'verify', 'all'):
            require(all((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in tasks(m)), 'Run incomplete; resume same directory')
        if args.stage in ('summarize', 'all'):
            import reconsideration_summary as summary
            summary.summarize(root)
        if args.stage in ('verify', 'all'): verify(root, args.workers)


if __name__ == '__main__':
    main()
