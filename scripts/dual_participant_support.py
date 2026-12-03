#!/usr/bin/env python3
"""Portable, resumable dual-participant repeated-support experiment. No refitting."""
import argparse
from collections import Counter
import concurrent.futures
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import mean
import sys
import tarfile
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime' if (ROOT / 'runtime').exists() else ROOT))
sys.dont_write_bytecode = True
import numpy as np
import dual_participant_models as models
import repeated_socratic_pilot as previous
import tbs_feature_ablation as helper

read, write, sha, seal, checked, require, digest, lease = (
    getattr(helper, k) for k in ('read', 'write', 'sha', 'seal', 'checked', 'require', 'digest', 'lease'))
policy = models.review
VERSION = 'dual-participant-support-1.0'
HERE = ROOT / 'deployment/dual-participant-support'
ARMS = policy.ARMS
SCENARIOS = policy.SCENARIOS


def runtime_paths():
    runtime = Path(policy.__file__).resolve().parent
    result = []
    for folder, directories, files in os.walk(runtime):
        directories[:] = sorted(d for d in directories if d not in ('data', '__pycache__') and not d.startswith('.'))
        for name in sorted(files):
            path = Path(folder) / name
            if path.suffix in ('.py', '.json', '.ttl'):
                result.append(path)
    return sorted(result)


def implementation():
    """All shipped Python/runtime code is frozen, including transitive imports."""
    runtime = Path(policy.__file__).resolve().parent
    scripts = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'scripts').glob('*.py'))}
    runtime_files = {str(p.relative_to(runtime)): sha(p) for p in runtime_paths()}
    return {'scripts': scripts, 'runtime': runtime_files,
            'packages': {k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'rdflib', 'pgmpy', 'pyshacl')},
            'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine()}


def read_job(path):
    return checked(json.loads(gzip.decompress(Path(path).read_bytes())))


def write_job(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(gzip.compress(json.dumps(seal(value), separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    temporary.replace(path)


def validate_inputs(directory):
    source = checked(read(directory / 'INPUTS.json'))
    for name, value in source['files_sha256'].items():
        require(sha(directory / name) == value, 'Changed packaged input: ' + name)
    require(len(read(directory / 'participants.json')) == 60, 'Expected common 60')
    return source


def prepare(root, input_dir, repeats=6, engineering=False):
    source = validate_inputs(input_dir)
    require(source['packages'] == implementation()['packages'], 'Use the frozen numerical/runtime package versions')
    require(repeats >= 1, 'Positive repeat count required')
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty run directory')
    people = read(input_dir / 'participants.json')
    require(all(p['provenance']['source_id'] not in ('E002', 'E003') for p in people), 'Excluded source participants')
    fixtures = [next(p['id'] for p in people if p['original_profile'] == group and p['provenance']['split'] == 'development')
                for group in helper.PROFILES]
    ids = fixtures if engineering else [p['id'] for p in people]
    donors = {p['id']: people[(i + 17) % len(people)]['id'] for i, p in enumerate(people)}
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(input_dir, root / 'inputs')
    shutil.copyfile(HERE / 'DESIGN.md', root / 'DESIGN.md')
    config = {'ids': ids, 'fixtures': fixtures, 'repeats': 1 if engineering else repeats,
              'generators': list(models.GENERATORS), 'observers': list(models.OBSERVERS),
              'primary_observer': 'combined_always', 'comparison_observer': 'member',
              'arms': list(ARMS), 'scenarios': list(SCENARIOS), 'historical_cutoffs': {'MAB': 150, 'TBS': 128},
              'slots': {task: list(policy.slots(n)) for task, n in (('MAB', 200), ('TBS', 192))},
              'seed': 'dual-participant-support-20261203-v1', 'donors': donors,
              'receptiveness': .6, 'strength': .5, 'bootstrap_seed': 20261203,
              'delivery': 'Ten fixed reviews, including generic fallback; intervention gate is shadow only.',
              'tbs': 'One retained state_ridge10 actor and public contextual observer; not duplicated by MAB variant.'}
    manifest = seal({'version': VERSION, 'engineering': engineering, 'configuration': config,
                     'implementation': implementation(), 'input_receipt': source,
                     'input_receipt_sha256': sha(root / 'inputs/INPUTS.json'), 'design_sha256': sha(root / 'DESIGN.md')})
    write(root / 'manifest.json', manifest)
    write(root / 'status.json', {'status': 'prepared', 'verified': False, 'completed_jobs': 0,
                                'total_jobs': len(ids) * config['repeats'], 'engineering': engineering})
    return manifest


def load(root):
    m = checked(read(root / 'manifest.json'))
    require(m['version'] == VERSION and m['implementation'] == implementation(), 'Frozen code, platform or dependencies changed')
    require(sha(root / 'inputs/INPUTS.json') == m['input_receipt_sha256'], 'Changed input receipt')
    require(validate_inputs(root / 'inputs') == m['input_receipt'], 'Changed input manifest')
    require(sha(root / 'DESIGN.md') == m['design_sha256'] == sha(HERE / 'DESIGN.md'), 'Changed scientific protocol')
    return m


def inputs(root):
    return {name: read(root / 'inputs' / (name + '.json'))
            for name in ('participants', 'public', 'private', 'observers', 'validation')}


def human_predictions(data, who):
    """Replay original prefix-150 held-out forecasts, never full-fit coefficients."""
    rows = data['validation'][who]['history']
    records = {}
    for observer in models.OBSERVERS:
        actor = models.Predictor(data['observers'][who][observer], observer)
        predictions, scored = [], []
        for row in rows:
            p = dict(zip(models.ARMS, map(float, actor.predict())))
            predictions.append(list(p.values()))
            if row['index'] > 150:
                item = models.score_prediction(p, row, models.ARMS)
                if item is not None:
                    scored.append(item)
            actor.observe(row)
        expected = np.asarray(data['validation'][who]['expected'][observer])
        delta = float(np.max(np.abs(np.array(predictions)[150:] - expected)))
        require(delta < 1e-11, 'Prefix-only human forecast changed: ' + who + '/' + observer)
        records[observer] = {'scope': 'Previously examined empirical trials151-200, parameters from prefix150; internal validation.',
                             'maximum_probability_error_vs_archive': delta, **prediction_metrics(scored)}
    return records


def prediction_metrics(records):
    bins = []
    for i in range(10):
        subset = [r for r in records if min(9, int(r['confidence'] * 10)) == i]
        bins.append({'bin': i, 'n': len(subset), 'confidence_sum': sum(r['confidence'] for r in subset),
                     'correct_sum': sum(r['correct'] for r in subset)})
    return {'n': len(records), 'nll': mean(r['nll'] for r in records) if records else None,
            'brier': mean(r['brier'] for r in records) if records else None,
            'top1_accuracy': mean(r['correct'] for r in records) if records else None, 'calibration_bins': bins}


def run_session(data, cfg, who, repeat, task, generator, observer, arm, scenario):
    seed = f'{cfg["seed"]}:{who}:{repeat}:{task}'
    sid = 'dual_' + digest([who, repeat, task])[:20]
    donor = cfg['donors'][who] if arm == 'history_shuffled' else who
    historical = data['public'][donor][task]
    if task == 'MAB':
        participant = models.Participant(data['private'][who]['MAB'], generator, seed, sid)
        predictor = models.Predictor(data['observers'][donor][observer], observer)
    else:
        spec = data['private'][who]['TBS']
        participant = previous.TBSActor('state_ridge10', spec['parameters'], spec['omission'], seed, sid)
        predictor = None
    cues, trials, scored, shadow = [], [], [], []
    while not participant.env.done:
        event = participant.evaluation()
        # Observer prediction precedes feedback and sees no participant baseline.
        if predictor:
            probabilities = dict(zip(models.ARMS, map(float, predictor.predict())))
        else:
            raw = policy.observer.forecast('TBS', [historical], participant.history, event)['probabilities']
            mass = raw['safe'] + raw['risky']
            probabilities = {a: raw[a] / mass for a in ('safe', 'risky')}
        response = None
        if event['index'] in cfg['slots'][task]:
            public = models.decision(task, historical, participant.history, event,
                                     [seed, event['index']], probabilities)
            shadow.append({'index': event['index'], 'intervene': public['evidence']['shadow_intervene'],
                           'expected_public_disadvantage': public['evidence']['expected_public_disadvantage'],
                           'focus': public['focus']})
        if arm != 'A' and event['index'] in cfg['slots'][task]:
            baseline = participant.baseline()
            response = policy.response(baseline, public, arm, scenario, cfg['receptiveness'], cfg['strength'])
            cues.append({'index': event['index'], 'historical_source': donor,
                         'message': policy.wording(public, arm), 'decision': public,
                         'private_execution': {'baseline': baseline, 'response': response},
                         'active': max(abs(response[a] - baseline[a]) for a in baseline) > 1e-12})
        feedback = participant.step(response)
        row = models.public_row(participant.history[-1])
        item = models.score_prediction(probabilities, row, tuple(probabilities))
        if item is not None:
            scored.append(item)
        trials.append({**row, 'forecast': probabilities})
        if predictor:
            predictor.observe(row)
    require(len(trials) == (200 if task == 'MAB' else 192), 'Incomplete task')
    require(not cues if arm == 'A' else [c['index'] for c in cues] == cfg['slots'][task], 'Common delivery changed')
    return {'task': task, 'generator': generator, 'observer': observer, 'arm': arm, 'scenario': scenario,
            'metrics': previous.metrics(task, participant), 'prediction': prediction_metrics(scored),
            'signature': previous.signature(participant.history), 'trials': trials, 'cues': cues,
            'shadow_events': shadow}


def check_reference(data, cfg, who, repeat, task, generator, baseline):
    """Independent original scalar sampler under the same new random streams."""
    seed = f'{cfg["seed"]}:{who}:{repeat}:{task}'
    if task == 'MAB':
        import mab_score_priority_simulation as reference
        p = data['private'][who]['MAB']
        anchor, weight = (p['score']['anchor'], p['score']['weight']) if generator == 'score_moderate' else (0, 0.)
        rows, _ = reference.scalar(models.model, p['parameters'], *p['heads'], p['coefficients'], anchor, weight, seed, p['rt_mask'])
    else:
        spec = data['private'][who]['TBS']
        actor = previous.TBSActor('state_ridge10', spec['parameters'], spec['omission'], seed, 'reference')
        rows, _ = previous.tbs_structure.simulate(actor.parameters, actor.model_variant, seed, spec['omission'])
    # Scores, choices and timing masks exact; RT tolerates platform math rounding.
    keys = ('index', 'choice', 'outcome', 'timed_out', 'score_after', 'points_after', 'block', 'remaining')
    require([[r.get(k) for k in keys] for r in rows] == [[r.get(k) for k in keys] for r in baseline['trials']], 'Original sampler control failed')
    for a, b in zip(rows, baseline['trials']):
        require((a.get('response_ms') is None) == (b.get('response_ms') is None), 'Original RT mask differs')
        if a.get('response_ms') is not None:
            require(math_close(a['response_ms'], b['response_ms']), 'Original RT sampler differs')


def math_close(a, b):
    return abs(a - b) <= 1e-10 * max(1., abs(a), abs(b))


def run_case(root, manifest, who, repeat):
    started = time.monotonic()
    data = inputs(root)
    cfg = manifest['configuration']
    sessions, coverage = [], Counter()
    cells = [('MAB', g, o) for g in models.GENERATORS for o in models.OBSERVERS] + [('TBS', 'state_ridge10', 'contextual')]
    baseline_signatures = {}
    for task, generator, observer in cells:
        baseline = run_session(data, cfg, who, repeat, task, generator, observer, 'A', 'unassisted')
        check_reference(data, cfg, who, repeat, task, generator, baseline)
        if (task, generator) in baseline_signatures:
            require(baseline['signature'] == baseline_signatures[task, generator], 'Observer changed unassisted participant')
        baseline_signatures[task, generator] = baseline['signature']
        sessions.append(baseline)
        for scenario in SCENARIOS:
            group = {}
            for arm in ARMS:
                s = run_session(data, cfg, who, repeat, task, generator, observer, arm, scenario)
                group[arm] = s
                sessions.append(s)
                key = '|'.join((task, generator, observer, scenario, arm))
                coverage[key + '|cues'] += len(s['cues'])
                coverage[key + '|active'] += sum(c['active'] for c in s['cues'])
                coverage[key + '|shadow_gate'] += sum(c['decision']['evidence']['shadow_intervene'] for c in s['cues'])
                if scenario == 'ignored':
                    require(s['signature'] == baseline['signature'], 'Ignored response must equal A')
                require([r['timed_out'] for r in s['trials']] == [r['timed_out'] for r in baseline['trials']], 'Support changed omission draws')
            require(group['focus_ignored']['signature'] == group['generic']['signature'], 'Focus-ignored must equal generic')
            key = '|'.join((task, generator, observer, scenario))
            coverage[key + '|targeted_generic_active_slots'] += sum(
                a['private_execution']['response'] != b['private_execution']['response']
                for a, b in zip(group['targeted']['cues'], group['generic']['cues']))
    return {'participant': who, 'repeat': repeat, 'sessions': sessions, 'coverage': dict(coverage),
            'human_validation': human_predictions(data, who) if repeat == 0 else None,
            'elapsed_seconds': time.monotonic() - started}


def worker(root, who, repeat, preflight=False, replay=False):
    root = Path(root)
    m = load(root)
    path = root / ('preflight' if preflight else 'jobs') / f'{who}-r{repeat}.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with lease(path.with_suffix('.lock')):
        if path.exists() and not replay:
            saved = read_job(path)
            require(saved['manifest_sha256'] == m['sha256'], 'Wrong job scope')
        else:
            result = run_case(root, m, who, repeat)
            if replay:
                saved = read_job(path)
                require(saved['manifest_sha256'] == m['sha256'], 'Wrong replay scope')
                a = {k: v for k, v in result.items() if k != 'elapsed_seconds'}
                b = {k: v for k, v in saved['result'].items() if k != 'elapsed_seconds'}
                require(a == b, 'Full numerical replay differs: ' + who)
            else:
                write_job(path, {'manifest_sha256': m['sha256'], 'result': result})
                saved = read_job(path)
    return {'file': str(path.relative_to(root)), 'sha256': sha(path), 'elapsed_seconds': saved['result']['elapsed_seconds']}


def tasks(m, preflight=False):
    return [(who, r) for who in (m['configuration']['fixtures'] if preflight else m['configuration']['ids'])
            for r in range(1 if preflight else m['configuration']['repeats'])]


def run(root, workers, preflight=False, replay=False, max_jobs=None):
    m = load(root)
    todo = tasks(m, preflight)
    if max_jobs is not None:
        require(max_jobs >= 1, 'Positive batch size required')
        require(not replay and not preflight, 'Batch limits apply only to run stage')
        todo = [(who, r) for who, r in todo if not (root / 'jobs' / f'{who}-r{r}.json.gz').exists()][:max_jobs]
    hashes = {}
    # Never leave a stale verified=true status while running/replaying.
    if not preflight:
        status(root, m, 'verifying' if replay else 'running')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, str(root), who, r, preflight, replay): (who, r) for who, r in todo}
        for f in concurrent.futures.as_completed(futures):
            item = f.result()
            hashes[item['file']] = item['sha256']
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed', *futures[f], f"{item['elapsed_seconds']:.1f}s", flush=True)
            if not preflight:
                status(root, m, 'verifying' if replay else 'running')
    if preflight:
        counts = Counter()
        for who, r in todo:
            counts.update(read_job(root / 'preflight' / f'{who}-r{r}.json.gz')['result']['coverage'])
        for task, generator, observer in [('MAB', g, o) for g in models.GENERATORS for o in models.OBSERVERS] + [('TBS', 'state_ridge10', 'contextual')]:
            key = '|'.join((task, generator, observer, 'review', 'targeted_generic_active_slots'))
            require(counts[key] > 0, 'No active content contrast in engineering fixtures: ' + key)
        write(root / 'PREFLIGHT.json', seal({'manifest_sha256': m['sha256'], 'ready': True, 'files_sha256': hashes,
                                            'coverage': dict(counts), 'fixtures': m['configuration']['fixtures']}))
    elif not replay:
        status(root, m, 'run_complete' if completed(root, m) == len(tasks(m)) else 'incomplete')
    return hashes


def completed(root, m):
    return sum((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in tasks(m))


def status(root, m, state, verified=False):
    write(root / 'status.json', {'status': state, 'verified': verified, 'completed_jobs': completed(root, m),
                                'total_jobs': len(tasks(m)), 'engineering': m['engineering']})


def verify(root, workers):
    import dual_participant_summary as summary
    m = load(root)
    saved = checked(read(root / 'summary.json'))
    hashes = run(root, workers, replay=True)
    require(saved == summary.summarize(root, save=False), 'Summary replay differs')
    preflight = checked(read(root / 'PREFLIGHT.json'))
    require(preflight['ready'] and preflight['manifest_sha256'] == m['sha256'], 'Wrong preflight scope')
    for name, value in preflight['files_sha256'].items():
        require(sha(root / name) == value, 'Changed preflight result')
    hashes.update(preflight['files_sha256'])
    for p in sorted((root / 'inputs').rglob('*')):
        if p.is_file():
            hashes[str(p.relative_to(root))] = sha(p)
    for name in ('manifest.json', 'DESIGN.md', 'PREFLIGHT.json', 'summary.json', 'REPORT.txt'):
        hashes[name] = sha(root / name)
    write(root / 'VERIFICATION.json', seal({'manifest_sha256': m['sha256'], 'verified': True,
                                           'full_jobs_replayed': len(tasks(m)), 'files_sha256': hashes,
                                           'scope': 'Every full trajectory, forecast, cue, RDF dossier, exact control and aggregate replayed.'}))
    status(root, m, 'complete', verified=True)


def verified_reuse(root, m):
    v = checked(read(root / 'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256'] == m['sha256'], 'Wrong verification scope')
    for name, value in v['files_sha256'].items():
        require(sha(root / name) == value, 'Verified artifact changed: ' + name)
    return v


def export(root, archive):
    m = load(root)
    require(read(root / 'status.json')['verified'], 'Export requires verified completion')
    v = verified_reuse(root, m)
    require(not archive.exists() and not str(archive.resolve()).startswith(str(root.resolve()) + os.sep), 'Use a new archive outside the run')
    temporary = archive.with_suffix('.tmp')
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(temporary, 'w:gz') as tar:
        for name in sorted(v['files_sha256']):
            tar.add(root / name, arcname=root.name + '/' + name, recursive=False)
        for name in ('status.json', 'VERIFICATION.json'):
            tar.add(root / name, arcname=root.name + '/' + name, recursive=False)
    temporary.replace(archive)
    Path(str(archive) + '.sha256').write_text(sha(archive) + '  ' + archive.name + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'preflight', 'run', 'summarize', 'verify', 'export', 'all'), default='all')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path, default=HERE / 'inputs')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--max-jobs', type=int)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    root = args.output_dir.resolve()
    if args.stage == 'prepare' or args.stage == 'all' and not (root / 'manifest.json').exists():
        prepare(root, args.input_dir.resolve(), args.repeats, args.engineering)
        if args.stage == 'prepare':
            return
    with lease(root / '.runner.lock'):
        m = load(root)
        require(m['engineering'] == args.engineering, 'Engineering/scientific mode mismatch')
        require(args.engineering or args.repeats == m['configuration']['repeats'], 'Repeat count changed')
        if args.stage == 'all' and read(root / 'status.json').get('verified'):
            verified_reuse(root, m)
            print('Already complete and verified; reused unchanged.', flush=True)
            return
        if args.stage in ('preflight', 'all'):
            run(root, args.workers, preflight=True)
        if args.stage in ('run', 'all'):
            p = checked(read(root / 'PREFLIGHT.json'))
            require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Run preflight first')
            run(root, args.workers, max_jobs=args.max_jobs)
        if args.stage in ('summarize', 'verify', 'all'):
            require(completed(root, m) == len(tasks(m)), 'Run incomplete; resume the same output directory')
        if args.stage in ('summarize', 'all'):
            import dual_participant_summary as summary
            summary.summarize(root)
        if args.stage in ('verify', 'all'):
            verify(root, args.workers)
        if args.stage == 'export':
            require(args.archive is not None, '--archive required')
            export(root, args.archive.resolve())


if __name__ == '__main__':
    main()
