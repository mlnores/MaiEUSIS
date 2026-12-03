#!/usr/bin/env python3
"""Repeated generic versus targeted Socratic review over both full tasks.

New frozen study: fixed matched delivery schedule, genuinely sequential paths,
public-only targeting and authored cue-response assumptions. Default: common 60,
six paired repetitions, H/OH and frozen shrunk/legacy TBS actors. No deployment.
"""
import argparse
from collections import Counter
import concurrent.futures
import copy
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime' if (ROOT / 'runtime').exists() else ROOT))
sys.dont_write_bytecode = True
import numpy as np
import tbs_feature_ablation as helper
from socratic_prototype import repeated_socratic as policy
from socratic_prototype.reconstruction import switching_support as execution
from socratic_prototype.reconstruction import mab_dynamic, tbs_structure
from socratic_prototype.simulation import Environment, select, uniform

VERSION = 'repeated-socratic-pilot-1.1'
DEFAULT_OUTPUT = ROOT / 'reports/repeated-socratic/run-20261130'
TASK_VARIANTS = (('MAB', 'H'), ('MAB', 'OH'), ('TBS', 'state_ridge10'), ('TBS', 'legacy'))
PROFILES = helper.PROFILES
read, write, checked, seal, sha, digest, require, lease = (getattr(helper, k) for k in ('read', 'write', 'checked', 'seal', 'sha', 'digest', 'require', 'lease'))


def implementation():
    runtime = Path(policy.__file__).resolve().parent
    files = {str(p.relative_to(runtime)): sha(p) for p in sorted(runtime.rglob('*'))
             if p.is_file() and p.suffix in ('.py', '.json', '.ttl') and 'data' not in p.relative_to(runtime).parts}
    return {'runner_sha256': sha(__file__), 'helper_sha256': sha(helper.__file__), 'runtime_files': files,
            'packages': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'rdflib', 'pgmpy', 'pyshacl')}}


def read_job(path):
    return checked(json.loads(gzip.decompress(Path(path).read_bytes())))


def write_job(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(gzip.compress(json.dumps(seal(data), separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    temporary.replace(path)


def validate_export(root, numerical_key='verified'):
    manifest = checked(read(root / 'manifest.json'))
    verification = checked(read(root / 'VERIFICATION.json'))
    require(verification[numerical_key] and verification['manifest_sha256'] == manifest['sha256'], 'Unverified source scope')
    require(not manifest['engineering'], 'Use the full scientific source cohort')
    for name, expected in verification['files_sha256'].items():
        require(sha(root / name) == expected, 'Changed source artifact: ' + name)
    return manifest


def prepare(output, mab_source, tbs_source, validation_source, repeats=6, engineering=False):
    mm = validate_export(mab_source)
    tm = validate_export(tbs_source)
    vm = validate_export(validation_source, 'numerical_replay_verified')
    candidate = checked(read(validation_source / 'CANDIDATE.json'))
    require(candidate['validation_manifest_sha256'] == vm['sha256'] and vm['source_manifest_sha256'] == tm['sha256'], 'Candidate/cohort scope differs')
    require(candidate['family'] == 'goal_previous_gain' and candidate['scheme'] == 'state_ridge10', 'Wrong frozen TBS candidate')
    actors = read(mab_source / 'participants.json')
    require(actors == read(tbs_source / 'participants.json') and len(actors) == 60, 'Expected the common-60 cohort')
    require(all(a['provenance']['source_id'] not in ('E002', 'E003') for a in actors), 'Excluded people reappeared')
    histories = {'MAB': read(mab_source / 'histories.json'), 'TBS': read(tbs_source / 'histories.json')}
    require(all(len(histories['MAB'][a['id']]) == 200 and len(histories['TBS'][a['id']]) == 192 for a in actors), 'Incomplete source histories')
    # Old generative/task code must still match the code under which actors were
    # verified. The new public policy is a separately recorded extension.
    runtime = Path(policy.__file__).parent
    for name, expected in tm['implementation']['runtime_files'].items():
        require(sha(runtime / name) == expected, 'Original task/actor runtime changed: ' + name)
    fits = {}
    for variant in ('H', 'OH'):
        fits[variant] = checked(read(mab_source / 'fits/full' / variant / 'model.json'))
        require(fits[variant]['manifest_sha256'] == mm['sha256'] and fits[variant]['role'] == 'full', 'Wrong MAB reconstruction fit')
    tbs = {}
    for actor in actors:
        who = actor['id']
        legacy = next(x for x in checked(read(tbs_source / 'jobs' / (who + '.json')))['result']['models'] if x['variant'] == 'legacy')
        tbs[who] = {'state_ridge10': candidate['parameters'][who]['full_parameters'], 'legacy': legacy['full_parameters'],
                    'omission': (sum(r['timed_out'] for r in histories['TBS'][who]) + .5) / 193}
    ids = sorted(a['id'] for a in actors)
    donors = {who: ids[(i + 17) % len(ids)] for i, who in enumerate(ids)}
    fixtures = []
    for i, profile in enumerate(PROFILES):
        candidates = sorted(a['id'] for a in actors if a['original_profile'] == profile and a['provenance']['split'] == 'development')
        qualifying = [who for who in candidates if policy.observer.qualifies(policy.observer.tendency(histories['MAB'][who][:150]))]
        fixtures.append((qualifying if i % 2 and qualifying else candidates)[0])
    if engineering:
        actors = [a for a in actors if a['id'] in fixtures]
        repeats = 1
    require(repeats >= 1, 'Positive repetition count required')
    configuration = {'repeats': repeats, 'actors': len(actors), 'task_variants': [list(x) for x in TASK_VARIANTS],
        'arms': list(policy.ARMS), 'scenarios': list(policy.SCENARIOS), 'slots': {t: list(policy.slots(n)) for t, n in (('MAB', 200), ('TBS', 192))},
        'receptiveness': .6, 'processing_strength': .5, 'seed': 'repeated-socratic-20261130-v1',
        'historical_cutoffs': {'MAB': 150, 'TBS': 128}, 'shuffled_history_donors': donors,
        'delivery': 'Ten fixed progress slots; every supported arm receives every slot; no state/outcome/arm-specific delivery gate.',
        'response': 'Full-action-space multiplicative bounded signal review, mixed with baseline; equal signal allocation budget and receptiveness.',
        'fixture_selection': 'One development fixture per profile; alternating historical qualifying/fallback coverage, without inspecting treatment outcomes.',
        'no_actor_refitting_or_profile_targets': True}
    inputs = {'participants.json': actors, 'histories.json': histories, 'TBS-actors.json': tbs,
              **{f'MAB-{variant}-full.json': fits[variant] for variant in fits}}
    for protected in (mab_source, tbs_source, validation_source):
        require(not output.resolve().is_relative_to(protected.resolve()) and not protected.resolve().is_relative_to(output.resolve()), 'Use a separate study directory')
    require(not output.exists() or not any(output.iterdir()), 'Prepare a new empty study directory')
    output.mkdir(parents=True, exist_ok=True)
    for name, value in inputs.items():
        write(output / 'inputs' / name, value)
    # Retain executable source, not only hashes of a working tree that may
    # change after this study. The archived runner can resume with --output-dir.
    code = implementation()
    provenance = output / 'provenance'
    for name in code['runtime_files']:
        destination = provenance / 'runtime/socratic_prototype' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runtime / name, destination)
    for source in (Path(__file__), Path(helper.__file__)):
        destination = provenance / 'scripts' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    shutil.copyfile(ROOT / 'deployment/repeated-socratic/DESIGN.txt', provenance / 'DESIGN.txt')
    provenance_files = {str(p.relative_to(output)): sha(p) for p in sorted(provenance.rglob('*')) if p.is_file()}
    manifest = seal({'version': VERSION, 'engineering': engineering, 'configuration': configuration, 'fixtures': fixtures,
        'implementation': code, 'provenance_files': provenance_files,
        'input_files': {name: sha(output / 'inputs' / name) for name in inputs},
        'source_manifests': {'MAB': mm['sha256'], 'TBS': tm['sha256'], 'TBS_validation': vm['sha256'], 'TBS_candidate': candidate['sha256']},
        'limits': ['Conditional simulation under authored receptiveness and response assumptions; not estimated human support efficacy.',
            'Primary actors are MAB H and internally validated shrunk TBS; OH and legacy TBS are sensitivity checks, not extra participants.',
            'This new fixed review policy does not use the old native performance/deficit delivery gate. RDF dossiers record public review grounds, not native acceptance.',
            'Every supported arm receives ten prompts; focus may fall back to generic. Effects are final full-session differences, never sums of single-cue continuations.',
            'Future prompts use each arm\'s evolving public history. No actor coefficients, hidden environment probabilities, latent states or future outcomes enter targeting.',
            'The policy contrast includes changed later task states and later questions; it is not a same-state isolated cue effect.',
            'Only one observed historical session per task/person is available; its first 150/128 trials supply attributed historical evidence.',
            'Cue response uses a fixed coefficient budget, not language comprehension or recovered human learning. Only ordinary task learning carries effects between cues.',
            'Assisted states may differ from the unassisted observations used to fit actors; no assisted-state human validation is available.',
            'Ignored and focus-ignored controls must replay A and generic exactly. Misdirected review is a stress test, not an estimated human misunderstanding rate.',
            'Reading time, fatigue, interruption cost and physical response deadlines are not modeled. MAB RT is a recorded-time model; TBS timing is a placeholder.',
            'Repetitions are averaged within person. Bootstrap intervals resample people and omit actor-fitting and intervention-response uncertainty.',
            'All source people and model choices were previously examined. No external validation or clinical/educational efficacy claim is supported.']})
    write(output / 'manifest.json', manifest)
    write(output / 'status.json', {'status': 'prepared', 'verified': False, 'total_jobs': len(actors) * repeats, 'completed_jobs': 0})
    return manifest


def load(root):
    manifest = checked(read(root / 'manifest.json'))
    require(manifest['version'] == VERSION and manifest['implementation'] == implementation(), 'Frozen study code or dependencies changed')
    for name, expected in manifest['input_files'].items():
        require(sha(root / 'inputs' / name) == expected, 'Frozen study input changed: ' + name)
    for name, expected in manifest['provenance_files'].items():
        require(sha(root / name) == expected, 'Archived study code/protocol changed: ' + name)
    return manifest, read(root / 'inputs/participants.json')


class TBSActor:
    def __init__(self, variant, parameters, omission, seed, session_id):
        self.variant = variant
        self.parameters = parameters
        if variant == 'state_ridge10':
            names = list(tbs_structure.feature_names('goal_history_pair'))
            values = dict(zip(parameters['features'], zip(parameters['coefficients'], parameters['means'], parameters['scales'])))
            self.parameters = {'intercept': parameters['intercept'], 'features': names,
                'coefficients': [values.get(k, (0., 0., 1.))[0] for k in names], 'means': [values.get(k, (0., 0., 1.))[1] for k in names],
                'scales': [values.get(k, (0., 0., 1.))[2] for k in names]}
        self.model_variant = 'legacy' if variant == 'legacy' else 'goal_history_pair'
        self.omission, self.seed, self.session_id = omission, seed, session_id
        self.env = Environment('TBS', 'full', seed)
        self.history, self._evaluation = [], None

    def evaluation(self):
        if self._evaluation is None:
            self._evaluation = self.env.evaluation(self.session_id, len(self.history) + 1)
        return copy.deepcopy(self._evaluation)

    def baseline(self):
        event = self.evaluation()
        pair = [(o['amount'], o['probability']) for o in event['options']]
        p = tbs_structure.probability(tbs_structure.features(self.model_variant, event, self.history, pair), self.parameters)
        return {'safe': 1 - p, 'risky': p}

    def step(self, probabilities=None):
        event = self.evaluation()
        probabilities = self.baseline() if probabilities is None else probabilities
        choice = select(probabilities, uniform(self.seed, 'choice', event['index']))
        if uniform(self.seed, 'omission', event['index']) < self.omission:
            choice = 'NO_RESPONSE'
        feedback = self.env.outcome(event, choice)
        self.history.append({**feedback, 'block': event['block'], 'remaining': event['remaining'], 'target': event['target'],
            'multiplier': event['multiplier'], 'points_before': event['points'], 'choice_eligible': not feedback['timed_out'], 'model_eligible': not feedback['timed_out']})
        self._evaluation = None
        return feedback


def signature(history):
    return digest([[r['index'], r['choice'], r['outcome'], r['timed_out'], r.get('response_ms'), r.get('score_after'),
                    r.get('points_after'), r.get('block'), r.get('remaining')] for r in history])


def actor_for(inputs, identity, task, variant, seed, session_id):
    if task == 'MAB':
        fit = inputs['MAB-' + variant + '-full.json']
        return execution.MABActor(variant, fit['actors'][identity]['parameters'], fit['population'], seed,
            [r.get('response_ms') is not None for r in inputs['histories.json']['MAB'][identity]], session_id)
    spec = inputs['TBS-actors.json'][identity]
    return TBSActor(variant, spec[variant], spec['omission'], seed, session_id)


def metrics(task, actor):
    native = actor.env.metrics()
    valid = [r for r in actor.history if not r['timed_out']]
    pairs = [(a, b) for a, b in zip(actor.history, actor.history[1:]) if not a['timed_out'] and not b['timed_out']
             and (task == 'MAB' or a['block'] == b['block'])]
    result = {'primary': float(native['score']) if task == 'MAB' else native['targets_attained'] / 24,
              'score': float(native['score']), 'omission_rate': 1 - len(valid) / len(actor.history),
              'switch_rate': mean(a['choice'] != b['choice'] for a, b in pairs) if pairs else None}
    if task == 'TBS':
        result.update(attainment=native['targets_attained'] / 24, risky_rate=mean(r['choice'] == 'risky' for r in valid) if valid else 0.)
    return result


def run_session(inputs, cfg, identity, repeat, task, variant, arm, scenario):
    seed = f'{cfg["seed"]}:{identity}:{repeat}:{task}'
    sid = 'repeated_' + digest([identity, repeat, task])[:24]
    actor = actor_for(inputs, identity, task, variant, seed, sid)
    cues = []
    while not actor.env.done:
        event = actor.evaluation()
        index = event['index']
        choices = None
        if arm != 'A' and index in cfg['slots'][task]:
            donor = cfg['shuffled_history_donors'][identity] if arm == 'history_shuffled' else identity
            historical = inputs['histories.json'][task][donor][:cfg['historical_cutoffs'][task]]
            decision = policy.decide(task, [historical], actor.history, event, [seed, index])
            if task == 'MAB':
                private = actor.state.predict(index)['choices']
                choices = np.array([list(policy.response(dict(zip(policy.observer.MAB, map(float, row))), decision, arm, scenario,
                    cfg['receptiveness'], cfg['processing_strength']).values()) for row in private])
                active = bool(np.max(np.abs(choices - private)) > 1e-12)
            else:
                private = actor.baseline()
                choices = policy.response(private, decision, arm, scenario, cfg['receptiveness'], cfg['processing_strength'])
                active = max(abs(choices[a] - private[a]) for a in private) > 1e-12
            cues.append({'index': index, 'remaining': event.get('remaining'), 'message': policy.wording(decision, arm),
                'message_focus': decision['untargeted_focus'] if arm == 'untargeted' else 'balanced_review' if arm == 'generic' else decision['focus'],
                'processing_focus': 'balanced_review' if arm in ('generic', 'focus_ignored') else decision['untargeted_focus'] if arm == 'untargeted' else decision['focus'],
                'response_active': active, 'historical_source': donor, 'decision': decision, 'decision_sha256': digest(decision),
                'execution': {'private_baseline_probabilities': private.tolist() if isinstance(private, np.ndarray) else private,
                              'probabilities': choices.tolist() if isinstance(choices, np.ndarray) else choices}})
        actor.step(choices)
    require(len(actor.history) == (200 if task == 'MAB' else 192), 'Incomplete full task')
    require(arm == 'A' or [c['index'] for c in cues] == cfg['slots'][task], 'Delivery schedule changed by content/history')
    return {'task': task, 'actor_variant': variant, 'arm': arm, 'scenario': scenario, 'metrics': metrics(task, actor),
            'trajectory_sha256': signature(actor.history), 'trials': policy.observer.rows(actor.history), 'cues': cues}


def run_case(root, manifest, identity, repeat):
    started = time.monotonic()
    inputs = {name: read(root / 'inputs' / name) for name in manifest['input_files']}
    cfg = manifest['configuration']
    sessions, coverage = [], Counter()
    for task, variant in TASK_VARIANTS:
        baseline = run_session(inputs, cfg, identity, repeat, task, variant, 'A', 'unassisted')
        seed = f'{cfg["seed"]}:{identity}:{repeat}:{task}'
        if task == 'MAB':
            fit = inputs['MAB-' + variant + '-full.json']
            history, _ = mab_dynamic.simulate(variant, fit['actors'][identity]['parameters'], fit['population'], seed,
                [r.get('response_ms') is not None for r in inputs['histories.json']['MAB'][identity]])
        else:
            spec = inputs['TBS-actors.json'][identity]
            actor = actor_for(inputs, identity, task, variant, seed, 'reference')
            history, _ = tbs_structure.simulate(actor.parameters, actor.model_variant, seed, spec['omission'])
        require(signature(history) == baseline['trajectory_sha256'], 'Independent unassisted sampler control failed')
        sessions.append(baseline)
        for scenario in policy.SCENARIOS:
            group = {}
            for arm in policy.ARMS:
                result = run_session(inputs, cfg, identity, repeat, task, variant, arm, scenario)
                group[arm] = result
                sessions.append(result)
                coverage[f'{task}|{variant}|{scenario}|{arm}|cues'] += len(result['cues'])
                coverage[f'{task}|{variant}|{scenario}|{arm}|active'] += sum(c['response_active'] for c in result['cues'])
                if arm in ('targeted', 'history_shuffled'):
                    coverage[f'{task}|{variant}|{scenario}|{arm}|focused'] += sum(c['message_focus'] != 'balanced_review' for c in result['cues'])
                if scenario == 'ignored':
                    require(result['trajectory_sha256'] == baseline['trajectory_sha256'], 'Ignored support must exactly replay A')
                require([r['timed_out'] for r in result['trials']] == [r['timed_out'] for r in baseline['trials']], 'Support changed omission draws')
            require(group['focus_ignored']['trajectory_sha256'] == group['generic']['trajectory_sha256'], 'Focus-ignored must exactly replay generic')
            for a, b, label in (('targeted', 'generic', 'targeted_generic'), ('targeted', 'history_shuffled', 'historical_attribution'), ('targeted', 'untargeted', 'targeted_untargeted')):
                coverage[f'{task}|{variant}|{scenario}|{label}|different_trajectories'] += group[a]['trajectory_sha256'] != group[b]['trajectory_sha256']
                coverage[f'{task}|{variant}|{scenario}|{label}|different_focus_slots'] += sum(x['message_focus'] != y['message_focus'] for x, y in zip(group[a]['cues'], group[b]['cues']))
                coverage[f'{task}|{variant}|{scenario}|{label}|different_response_slots'] += sum(digest(x['execution']['probabilities']) != digest(y['execution']['probabilities']) for x, y in zip(group[a]['cues'], group[b]['cues']))
    return {'participant': identity, 'repeat': repeat, 'sessions': sessions, 'coverage': dict(coverage),
            'elapsed_seconds': time.monotonic() - started, 'scope': 'Sequential repeated-support full-session rollouts; no single-cue effect summation.'}


def worker(root, identity, repeat, preflight=False):
    root = Path(root)
    manifest, _ = load(root)
    path = root / ('preflight/jobs' if preflight else 'jobs') / f'{identity}-r{repeat}.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with lease(path.with_suffix('.lock')):
        if path.exists():
            saved = read_job(path)
            require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong package scope')
            return {'participant': identity, 'repeat': repeat, 'elapsed_seconds': saved['result']['elapsed_seconds']}
        result = run_case(root, manifest, identity, repeat)
        write_job(path, {'manifest_sha256': manifest['sha256'], 'result': result})
        # Large trajectories stay on disk; do not retain every completed job in
        # the coordinator's Future objects.
        return {'participant': identity, 'repeat': repeat, 'elapsed_seconds': result['elapsed_seconds']}


def run_stage(root, workers, preflight=False, max_jobs=None):
    manifest, actors = load(root)
    cfg = manifest['configuration']
    tasks = [(who, 0) for who in manifest['fixtures']] if preflight else [(a['id'], r) for a in actors for r in range(cfg['repeats'])]
    prefix = 'preflight/jobs' if preflight else 'jobs'
    todo = [(who, r) for who, r in tasks if not (root / prefix / f'{who}-r{r}.json.gz').exists()]
    completed = len(tasks) - len(todo)
    if max_jobs is not None:
        todo = todo[:max_jobs]
    if not preflight:
        write(root / 'status.json', {'status': 'running', 'verified': False, 'completed_jobs': completed, 'total_jobs': len(tasks)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        fs = {pool.submit(worker, str(root), who, repeat, preflight): (who, repeat) for who, repeat in todo}
        for future in concurrent.futures.as_completed(fs):
            who, repeat = fs[future]
            result = future.result()
            completed += 1
            if not preflight:
                write(root / 'status.json', {'status': 'running', 'verified': False, 'completed_jobs': completed, 'total_jobs': len(tasks)})
            print('Preflight' if preflight else 'Completed', who, repeat, f"{result['elapsed_seconds']:.1f}s", flush=True)
    paths = [root / prefix / f'{who}-r{r}.json.gz' for who, r in tasks if (root / prefix / f'{who}-r{r}.json.gz').exists()]
    if preflight:
        require(len(paths) == 4, 'Four development fixtures required')
        coverage = Counter()
        for path in paths:
            job = read_job(path)
            coverage.update(job['result']['coverage'])
        for task, variant in (('MAB', 'H'), ('TBS', 'state_ridge10')):
            require(coverage[f'{task}|{variant}|review|targeted_generic|different_response_slots'] > 0, 'Targeted/generic response comparison inactive: ' + task)
        write(root / 'PREFLIGHT.json', seal({'manifest_sha256': manifest['sha256'], 'ready': True, 'fixtures': manifest['fixtures'],
            'coverage': dict(coverage), 'controls': 'Complete A, ignored/A, focus-ignored/generic, common-dose and unchanged-omission controls passed in every fixture.'}))
    else:
        write(root / 'status.json', {'status': 'run_complete' if len(paths) == len(tasks) else 'incomplete', 'verified': False,
                                    'completed_jobs': len(paths), 'total_jobs': len(tasks)})
    return {'completed_jobs': len(paths), 'total_jobs': len(tasks)}


def paired_effect(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261130)
    bootstrap = a[rng.integers(0, len(a), size=(20000, len(a)))].mean(axis=1)
    return {'actors': len(a), 'mean_effect': float(a.mean()), 'bootstrap_95_interval': np.quantile(bootstrap, [.025, .975]).tolist(),
            'better': int((a > 0).sum()), 'worse': int((a < 0).sum()), 'tied': int((a == 0).sum())}


def summarize(root, save=True):
    manifest, actors = load(root)
    cfg = manifest['configuration']
    by_person = {a['id']: [] for a in actors}
    coverage = Counter()
    contrasts = (('targeted', 'generic'), ('generic', 'A'), ('targeted', 'A'), ('targeted', 'untargeted'),
                 ('targeted', 'focus_ignored'), ('targeted', 'history_shuffled'))
    for actor in actors:
        for repeat in range(cfg['repeats']):
            job = read_job(root / 'jobs' / f'{actor["id"]}-r{repeat}.json.gz')
            require(job['manifest_sha256'] == manifest['sha256'], 'Wrong result scope')
            by_person[actor['id']].append({'sessions': [{k: s[k] for k in ('task', 'actor_variant', 'arm', 'scenario', 'metrics')}
                                                       for s in job['result']['sessions']]})
            coverage.update(job['result']['coverage'])
    individual, groups = [], []
    for actor in actors:
        who = actor['id']
        for task, variant in TASK_VARIANTS:
            for scenario in policy.SCENARIOS:
                for left, right in contrasts:
                    for metric in ('primary', 'score') if task == 'TBS' else ('primary',):
                        effects = []
                        for job in by_person[who]:
                            rows = {(s['arm'], s['scenario']): s for s in job['sessions'] if s['task'] == task and s['actor_variant'] == variant}
                            l = rows[left, scenario]
                            r = rows['A', 'unassisted'] if right == 'A' else rows[right, scenario]
                            effects.append(l['metrics'][metric] - r['metrics'][metric])
                        individual.append({'participant': who, 'profile': actor['original_profile'], 'task': task, 'actor_variant': variant,
                            'scenario': scenario, 'contrast': left + '-' + right, 'metric': metric, 'mean_effect': mean(effects),
                            'repetitions': len(effects), 'per_repeat_effects': effects})
    keys = {(r['task'], r['actor_variant'], r['scenario'], r['contrast'], r['metric']) for r in individual}
    for task, variant, scenario, contrast, metric in sorted(keys):
        for profile in ('all', *PROFILES):
            rows = [r for r in individual if (r['task'], r['actor_variant'], r['scenario'], r['contrast'], r['metric']) == (task, variant, scenario, contrast, metric)
                    and (profile == 'all' or r['profile'] == profile)]
            if rows:
                groups.append({'task': task, 'actor_variant': variant, 'scenario': scenario, 'contrast': contrast, 'metric': metric,
                    'profile': profile, **paired_effect([r['mean_effect'] for r in rows])})
    result = {'manifest_sha256': manifest['sha256'], 'individual': individual, 'groups': groups, 'coverage': dict(coverage),
        'aggregation': 'Full-session contrasts, repetitions within participant, participants equally; no pooling across task units or actor sensitivities.', 'limits': manifest['limits']}
    if save:
        write(root / 'summary.json', seal(result))
        render_report(root, result, manifest)
    return result


def render_report(root, summary, manifest):
    lines = ['REPEATED GENERIC AND TARGETED SOCRATIC SUPPORT', '=' * 82, '',
        f"Participants: {manifest['configuration']['actors']}; paired repetitions/person: {manifest['configuration']['repeats']}.",
        'Full MAB (200 trials) and TBS (192 trials), each with ten fixed progress slots.',
        'Every arm continues on its own evolving history. Historical evidence is task-specific.',
        'Positive effects improve the final task outcome. TBS primary effects are shown in percentage points.', '',
        'FINAL-SESSION CONTRASTS, ALL PARTICIPANTS',
        f"{'Task/actor':22s} {'Scenario':12s} {'Contrast':30s} {'Mean':>11s} {'95% interval':>24s} {'Better/Worse':>14s}"]
    for g in summary['groups']:
        if g['profile'] == 'all' and g['metric'] == 'primary':
            scale = 100 if g['task'] == 'TBS' else 1
            lo, hi = g['bootstrap_95_interval']
            lines.append(f"{g['task']+'/'+g['actor_variant']:22s} {g['scenario']:12s} {g['contrast']:30s} {scale*g['mean_effect']:+11.3f} [{scale*lo:+10.3f}, {scale*hi:+10.3f}] {g['better']:3d}/{g['worse']:<3d}")
    lines += ['', 'DELIVERY AND PERSONALIZATION COVERAGE',
              'Counts are across all repetitions. Different focus does not guarantee different choices.', '']
    for key, count in sorted(summary['coverage'].items()):
        if '|review|' in key and ('|focused' in key or '|different_trajectories' in key or '|different_focus_slots' in key or '|different_response_slots' in key):
            lines.append(key + ': ' + str(count))
    lines += ['', 'CONTROLS', 'All ignored paths must exactly replay A, and focus-ignored paths must replay',
        'generic. Supported paths share the same ten cue indices; omission draws are',
        'unchanged. A is independently replayed through the original unaided sampler.', '',
        'LIMITS', *('- ' + line for line in summary['limits']), '',
        'See summary.json for profiles, person-level harm/help and score sensitivities.',
        'jobs/*.json.gz retain every sequential trajectory, cue decision and public RDF dossier.']
    (root / 'REPORT.txt').write_text('\n'.join(lines) + '\n')


def verify_worker(root, identity, repeat):
    root = Path(root)
    manifest, _ = load(root)
    path = root / 'jobs' / f'{identity}-r{repeat}.json.gz'
    saved = read_job(path)
    result = run_case(root, manifest, identity, repeat)
    # Runtime measurements are not part of numerical reproducibility.
    a = {k: v for k, v in saved['result'].items() if k != 'elapsed_seconds'}
    b = {k: v for k, v in result.items() if k != 'elapsed_seconds'}
    require(a == b, 'Full repeated-support replay differs: ' + identity + ' r' + str(repeat))
    return str(path.relative_to(root)), sha(path)


def verify(root, workers):
    manifest, actors = load(root)
    tasks = [(a['id'], r) for a in actors for r in range(manifest['configuration']['repeats'])]
    hashes = {**manifest['provenance_files'], **{'inputs/' + name: value for name, value in manifest['input_files'].items()}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        fs = {pool.submit(verify_worker, str(root), who, repeat): (who, repeat) for who, repeat in tasks}
        for f in concurrent.futures.as_completed(fs):
            name, h = f.result()
            hashes[name] = h
            print('Verified', name, flush=True)
    saved_summary = checked(read(root / 'summary.json'))
    require(saved_summary == seal(summarize(root, False)), 'Aggregation replay differs')
    hashes['summary.json'] = sha(root / 'summary.json')
    hashes['REPORT.txt'] = sha(root / 'REPORT.txt')
    hashes['PREFLIGHT.json'] = sha(root / 'PREFLIGHT.json')
    write(root / 'VERIFICATION.json', seal({'manifest_sha256': manifest['sha256'], 'verified': True, 'full_jobs_replayed': len(tasks),
        'scope': 'All actor trajectories, public decisions/RDF, response conditions, controls and summary replayed exactly.', 'files_sha256': hashes}))
    write(root / 'status.json', {'status': 'complete', 'verified': True, 'completed_jobs': len(tasks), 'total_jobs': len(tasks), 'engineering': manifest['engineering']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'preflight', 'run', 'summarize', 'verify', 'all'), default='all')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--mab-source', type=Path, default=ROOT / 'profile-fidelity-v2-received/fidelity-v2-mab-results')
    parser.add_argument('--tbs-source', type=Path, default=helper.DEFAULT_SOURCE)
    parser.add_argument('--validation-source', type=Path, default=ROOT / 'reports/profile-fidelity-v2/tbs-candidate-validation')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--max-jobs', type=int)
    args = parser.parse_args()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    root = args.output_dir.resolve()
    if args.stage == 'prepare' or args.stage == 'all' and not (root / 'manifest.json').exists():
        prepare(root, args.mab_source.resolve(), args.tbs_source.resolve(), args.validation_source.resolve(), args.repeats, args.engineering)
        if args.stage == 'prepare':
            return
    with lease(root / '.runner.lock'):
        manifest, _ = load(root)
        require(args.engineering == manifest['engineering'], 'Engineering/scientific mode mismatch')
        if not args.engineering:
            require(args.repeats == manifest['configuration']['repeats'], 'Resume repetition count changed')
        status = read(root / 'status.json')
        if args.stage == 'all' and status['status'] == 'complete' and status['verified']:
            v = checked(read(root / 'VERIFICATION.json'))
            require(v['verified'] and v['manifest_sha256'] == manifest['sha256'], 'Verification scope differs')
            for name, expected in v['files_sha256'].items():
                require(sha(root / name) == expected, 'Verified result changed: ' + name)
            print('Already complete and verified; results reused unchanged.', flush=True)
            return
        if args.stage in ('preflight', 'all'):
            run_stage(root, args.workers, preflight=True)
        if args.stage in ('run', 'all'):
            preflight = checked(read(root / 'PREFLIGHT.json'))
            require(preflight['ready'] and preflight['manifest_sha256'] == manifest['sha256'], 'Complete this manifest preflight first')
            run_stage(root, args.workers, max_jobs=args.max_jobs)
        if args.stage in ('summarize', 'all'):
            status = read(root / 'status.json')
            if status['completed_jobs'] != status['total_jobs']:
                print('Measured batch incomplete; resume the same manifest.', flush=True)
                return
            summarize(root)
        if args.stage in ('verify', 'all'):
            verify(root, args.workers)


if __name__ == '__main__':
    main()
