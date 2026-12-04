#!/usr/bin/env python3
"""Matched A/C/D/E/F pilot with public-only proactive MAB and TBS timing."""
import argparse
from collections import Counter
import concurrent.futures
import copy
from pathlib import Path
import os
import shutil
from statistics import mean
import sys
import tarfile
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'deployment/participant-reconsideration'))
sys.path.insert(0, str(ROOT / 'deployment/proactive-style-pilot'))
sys.path.insert(0, str(ROOT / 'runtime' if (ROOT / 'runtime').exists() else ROOT))
sys.dont_write_bytecode = True
import numpy as np
import reconsideration_study as prior
import style_study as previous_pilot
import tbs_policy as policy
old = prior.old
read, write, sha, seal, checked, require, digest, lease = (
    getattr(old, k) for k in ('read', 'write', 'sha', 'seal', 'checked', 'require', 'digest', 'lease'))
VERSION = 'proactive-tbs-style-1.0'
TASKS = (('MAB', 'score_moderate', 'combined_always'), ('TBS', 'state_ridge10', 'contextual'))


def implementation():
    return {'base': prior.implementation(), 'previous_pilot': previous_pilot.implementation(),
            'pilot': {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}}


def validate_inputs(directory):
    receipt = checked(read(directory / 'SOURCE.json'))
    require(receipt['verified'] and receipt['participants'] == 60, 'Verified common60 source required')
    for name, value in receipt['input_files'].items(): require(sha(directory / name) == value, 'Changed input: ' + name)
    old.validate_inputs(directory)
    require(receipt['packages'] == implementation()['base']['base']['packages'], 'Frozen package versions required')
    refs = checked(read(directory / 'REFERENCES.json'))
    require(refs['source_manifest_sha256'] == receipt['matched_source_manifest_sha256'], 'Wrong matched reference scope')
    require(len(refs['jobs']) == 360, 'Complete 360-job reference required')
    return receipt


def snapshot(root):
    previous_pilot.snapshot(root)
    package = root / 'provenance/package'
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in ('.py', '.md', '.sh', '.txt') and p.name not in ('local-run.txt',):
            target = package / 'deployment/proactive-tbs-style' / p.name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)


def prepare(root, input_dir, engineering=False):
    receipt = validate_inputs(input_dir)
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty run directory')
    people = read(input_dir / 'participants.json')
    fixtures = [next(p['id'] for p in people if p['original_profile'] == group and p['provenance']['split'] == 'development') for group in old.helper.PROFILES]
    ids = fixtures if engineering else [p['id'] for p in people]
    cfg = {'ids': ids, 'fixtures': fixtures, 'repeats': 1 if engineering else 6,
           'seed': 'proactive-style-20261203-v1', 'settings': dict(policy.SETTINGS),
           'conditions': list(policy.CONDITIONS), 'slots': {t: list(old.policy.slots(n)) for t, n in (('MAB', 200), ('TBS', 192))},
           'donors': {p['id']: people[(i + 17) % len(people)]['id'] for i, p in enumerate(people)},
           'receptiveness': .6, 'strength': .5, 'sessions_per_job': 52,
           'tbs_settings': dict(policy.TBS_SETTINGS),
           'matched_source_manifest_sha256': receipt['matched_source_manifest_sha256'],
           'same_seed_policy_comparison': True}
    root.mkdir(parents=True, exist_ok=True); shutil.copytree(input_dir, root / 'inputs')
    snapshot(root); shutil.copyfile(HERE / 'DESIGN.md', root / 'DESIGN.md')
    files = {str(p.relative_to(root)): sha(p) for folder in ('inputs', 'provenance') for p in sorted((root / folder).rglob('*')) if p.is_file()}
    m = seal({'version': VERSION, 'engineering': engineering, 'configuration': cfg, 'implementation': implementation(),
              'files_sha256': files, 'design_sha256': sha(root / 'DESIGN.md'), 'source_receipt_sha256': receipt['sha256']})
    write(root / 'manifest.json', m); status(root, m, 'prepared'); return m


def load(root):
    m = checked(read(root / 'manifest.json'))
    require(m['version'] == VERSION and m['implementation'] == implementation(), 'Frozen pilot code/platform/packages changed')
    require(m['configuration']['settings'] == policy.SETTINGS, 'Policy settings changed')
    require(m['configuration']['tbs_settings'] == policy.TBS_SETTINGS, 'TBS settings changed')
    require(sha(root / 'DESIGN.md') == m['design_sha256'] == sha(HERE / 'DESIGN.md'), 'Frozen protocol changed')
    for name, value in m['files_sha256'].items(): require(sha(root / name) == value, 'Changed input/provenance: ' + name)
    require(validate_inputs(root / 'inputs')['sha256'] == m['source_receipt_sha256'], 'Changed source receipt')
    return m


def describe_case(identity, condition, *, scenario='review', schedule=None, shuffled=False, ignore_focus=False, share=.5):
    return {'id': identity, 'condition': condition, 'scenario': scenario, 'schedule': schedule,
            'shuffled': shuffled, 'ignore_focus': ignore_focus, 'direct_share': share}


def run_session(data, cfg, who, repeat, task, generator, observer, case):
    condition = case['condition']; style, personal = policy.CONDITIONS[condition]
    seed = f'{cfg["seed"]}:{who}:{repeat}:{task}'; sid = 'style_' + digest([who, repeat, task])[:20]
    donor = cfg['donors'][who] if case['shuffled'] else who
    historical = data['public'][donor][task]
    context = policy.PublicContext(historical); value_model = policy.RewardEstimate() if task == 'MAB' else None
    if task == 'MAB':
        actor = old.models.Participant(data['private'][who]['MAB'], 'score_moderate', seed, sid)
        observer_model = old.models.Predictor(data['observers'][donor]['combined_always'], 'combined_always')
    else:
        spec = data['private'][who]['TBS']
        actor = old.previous.TBSActor('state_ridge10', spec['parameters'], spec['omission'], seed, sid)
        observer_model = policy.retained.ContextForecast(historical)
    recipient, observer_memory = (policy.Processing(task, case['direct_share']) for _ in range(2))
    cues, trials, processing, silent_scores, raw_scores, audit = [], [], [], [], [], []
    while not actor.env.done:
        event = actor.evaluation(); index = event['index']; public_event = old.policy.observer.evaluation(task, event)
        if task == 'MAB':
            raw = dict(zip(policy.ARMS, map(float, observer_model.predict())))
            estimated_state = {'q': observer_model.state.q, 'counts': observer_model.state.counts, 'previous': observer_model.state.previous, 'event': public_event}
        else:
            raw = observer_model.predict(public_event); estimated_state = {'event': public_event}
        forecast, _ = observer_memory.apply(index, raw, **estimated_state)
        estimate = value_model.predict() if value_model else None
        candidate = policy.decide(task, index, context.view(), public_event, forecast, estimate,
                                  cues[-1]['index'] if cues else None, len(cues))
        if condition == 'A': deliver = False
        elif case['schedule'] is not None: deliver = index in case['schedule']
        elif personal: deliver = candidate['gate']['deliver']
        else: deliver = index in cfg['slots'][task]
        # Candidate is now sealed by the public computation. Private quantities
        # below are for execution/evaluation and never passed back to the gate.
        baseline = actor.baseline()
        actual_state = ({'q': actor.state.q, 'counts': actor.state.counts, 'previous': actor.state.previous, 'event': public_event}
                        if task == 'MAB' else {'event': public_event})
        actual_silent, _ = recipient.apply(index, baseline, **actual_state)
        if task == 'MAB':
            hidden = actor.env.evaluator_state()['probabilities']
            true_values = np.array([(p[0] - p[2]) * (100 if a < 3 else 200) for a, p in enumerate(hidden)])
            actual_p = np.array([actual_silent[a] for a in policy.ARMS])
            gaps = true_values.max() - true_values
            true_regret = float(actual_p @ gaps)
            true_bad_mass = float(actual_p[gaps > policy.SETTINGS['inferiority_margin_points']].sum())
            audit.append({'index': index, 'delivered': bool(deliver), 'risk_gate': candidate['risk']['wants_intervention'],
                          'eligible_gate': candidate['gate']['deliver'], 'evidence_sufficient': candidate['risk']['evidence_sufficient'],
                          'cooldown_ok': candidate['gate']['cooldown_ok'], 'budget_ok': candidate['gate']['budget_ok'],
                          'predicted_regret': candidate['risk']['expected_regret'], 'true_silent_regret': true_regret,
                          'predicted_poor_mass': candidate['risk']['poor_choice_mass'], 'true_silent_poor_mass': true_bad_mass,
                          'true_need': bool(true_regret >= policy.SETTINGS['expected_regret_points'] and true_bad_mass >= policy.SETTINGS['poor_choice_mass']),
                          'recommendation_true_regret': float(gaps[policy.ARMS.index(candidate['recommendation'])]),
                          'estimated_values': estimate['means'], 'estimated_variances': estimate['variances'],
                          'effective_counts': estimate['effective_counts'],
                          'superiority_probabilities': candidate['risk']['superiority_probabilities'], 'true_values': true_values.tolist(),
                          'observer_forecast': forecast, 'private_silent_distribution': actual_silent})
        else:
            quality = candidate['quality']; best_value = max(quality.values())
            silent_regret = sum(actual_silent[a] * (best_value - quality[a]) for a in quality)
            # The displayed offers and public normative benchmark are identical
            # for policy/evaluator; only the private no-new choice mix is hidden.
            audit.append({'index': index, 'delivered': bool(deliver),
                          'risk_gate': candidate['risk']['wants_intervention'],
                          'eligible_gate': candidate['gate']['deliver'],
                          'evidence_sufficient': candidate['risk']['evidence_sufficient'],
                          'cooldown_ok': candidate['gate']['cooldown_ok'],
                          'budget_ok': candidate['gate']['budget_ok'],
                          'predicted_regret': candidate['risk']['expected_regret'],
                          'true_silent_regret': silent_regret,
                          'predicted_poor_mass': candidate['risk']['poor_choice_mass'],
                          'true_silent_poor_mass': sum(actual_silent[a] for a in quality if best_value-quality[a] > 1e-12),
                          'true_need': bool(silent_regret >= policy.TBS_SETTINGS['expected_regret']),
                          'recommendation_true_regret': best_value-quality[candidate['recommendation']],
                          'quality': dict(quality), 'observer_forecast': forecast,
                          'private_silent_distribution': actual_silent,
                          'benchmark': 'Public uniform future offers and ideal future choices; not actual participant continuation.'})
        if deliver:
            candidate = copy.deepcopy(candidate)
            candidate['focus'] = candidate['focus'] if personal else 'balanced_review'
            candidate['delivery_basis'] = ('retained_scheduled_reference' if case['id'].endswith('_scheduled') else
                                            'offline_yoked_schedule' if case['schedule'] is not None else
                                            'proactive_' + task + '_risk_gate' if personal else 'common_scheduled_review')
            if not candidate['delivery_basis'].startswith('proactive_'):
                candidate['reason'] = ('Review delivered by ' + candidate['delivery_basis'] +
                    '; individual risk estimates are shadow diagnostics, not the delivery warrant.')
            candidate['reasoning_graph'] = policy.dossier(candidate)
            # Only the private executor sees the hidden response scenario.
            recipient.receive(candidate, condition, case['scenario'], case['ignore_focus'])
            observer_memory.receive(candidate, condition, 'review')
            cues.append({'index': index, 'decision': candidate, 'message': policy.message(candidate, condition),
                         'historical_source': donor, 'schedule_forced': case['schedule'] is not None,
                         'operative_focus': recipient.focus, 'condition': condition})
        executed, trace = recipient.apply(index, baseline, **actual_state)
        if task == 'TBS':
            audit[-1]['current_choice_benchmark_change'] = sum((executed[a]-actual_silent[a])*quality[a] for a in quality)
            audit[-1]['choice_tv_from_new_prompt'] = .5*sum(abs(executed[a]-actual_silent[a]) for a in quality)
        if trace is not None: processing.append({'index': index, 'new_prompt': bool(deliver), 'trace': trace})
        actor.step(executed)
        row = old.models.public_row(actor.history[-1])
        if not deliver:
            score = old.models.score_prediction(forecast, row, tuple(forecast))
            if score is not None:
                silent_scores.append(score); raw_scores.append(old.models.score_prediction(raw, row, tuple(raw)))
        trials.append({**row, 'raw_forecast': raw, 'silent_forecast': forecast, 'new_prompt': bool(deliver)})
        observer_model.observe(row)
        context.observe(row)
        if value_model: value_model.observe(row)
    indices = [c['index'] for c in cues]
    if condition == 'A': require(not indices, 'A received assistance')
    elif case['schedule'] is not None: require(indices == case['schedule'], 'Yoke timing changed')
    elif personal:
        require(len(indices) <= policy.SETTINGS['maximum_prompts'] and all(b - a >= policy.SETTINGS['cooldown_trials'] for a, b in zip(indices, indices[1:])), 'Adaptive timing limits violated')
    else: require(indices == cfg['slots'][task], 'Generic schedule changed')
    return {'case': case, 'task': task, 'generator': generator, 'observer': observer, 'metrics': old.previous.metrics(task, actor),
            'signature': old.previous.signature(actor.history), 'trials': trials, 'cues': cues, 'private_processing': processing,
            'silent_prediction': old.prediction_metrics(silent_scores), 'raw_silent_prediction': old.prediction_metrics(raw_scores),
            'exposure': {'prompts': len(indices), 'focused_prompts': sum(c['decision']['focus'] != 'balanced_review' for c in cues) if personal else 0,
                         'sum_strength': sum(p['trace']['strength'] for p in processing), 'sum_tv': sum(p['trace']['tv'] for p in processing)},
            'evaluator_only_gate_audit': audit}


def run_case(root, manifest, who, repeat):
    started = time.monotonic(); cfg = manifest['configuration']; data = old.inputs(root)
    sessions, coverage = [], Counter()
    for task, generator, observer in TASKS:
        group = {}
        def execute(case):
            result = run_session(data, cfg, who, repeat, task, generator, observer, case)
            group[case['id']] = result; sessions.append(result)
            return result
        a = execute(describe_case('A', 'A', scenario='unassisted'))
        old.check_reference(data, cfg, who, repeat, task, generator, a)
        omissions = [r['timed_out'] for r in a['trials']]
        for scenario in ('review', 'ignored', 'misdirected'):
            for condition in ('C', 'D', 'E', 'F'):
                execute(describe_case(condition if scenario == 'review' else condition + '_' + scenario, condition, scenario=scenario))
        if task == 'TBS':
            for condition in ('E', 'F'):
                execute(describe_case(condition + '_scheduled', condition, schedule=cfg['slots'][task]))
        e_times = [c['index'] for c in group['E']['cues']]; f_times = [c['index'] for c in group['F']['cues']]
        for name, condition, schedule in (('C_yoke_E', 'C', e_times), ('D_yoke_F', 'D', f_times), ('F_yoke_E', 'F', e_times), ('E_yoke_F', 'E', f_times)):
            execute(describe_case(name, condition, schedule=schedule))
        for condition, schedule in (('E', e_times), ('F', f_times)):
            execute(describe_case(condition + '_shuffled', condition, shuffled=True))
            execute(describe_case(condition + '_focus_ignored', condition, schedule=schedule, ignore_focus=True))
        for share in (0., 1.):
            for condition in ('C', 'E'): execute(describe_case(condition + '_share' + str(int(share)), condition, share=share))
        require(group['C_share0']['signature'] == group['D']['signature'], 'Zero instruction share C/D equality failed')
        require(group['E_share0']['signature'] == group['F']['signature'], 'Zero instruction share E/F equality failed')
        require(group['E_focus_ignored']['signature'] == group['C_yoke_E']['signature'], 'E focus-ignored/yoked-generic equality failed')
        require(group['F_focus_ignored']['signature'] == group['D_yoke_F']['signature'], 'F focus-ignored/yoked-generic equality failed')
        retained = prior.run_session(data, cfg, who, repeat, task, generator, observer, 'own_half20', 'generic', 'review')
        require(retained['signature'] == group['D']['signature'], 'Retained half20 Socratic D changed')
        for result in group.values():
            require([r['timed_out'] for r in result['trials']] == omissions, 'Assistance changed omissions')
            if result['case']['scenario'] == 'ignored': require(result['signature'] == a['signature'], 'Ignored assistance changed A')
            key = task + '|' + result['case']['id']
            for name, value in result['exposure'].items(): coverage[key + '|' + name] += value
        refs = checked(read(root / 'inputs/REFERENCES.json'))['jobs'][who + '-r' + str(repeat)][task]
        for name, result in group.items():
            reference = name if task == 'MAB' or name in ('A', 'C', 'D') else {'E_scheduled': 'E', 'F_scheduled': 'F'}.get(name)
            if reference is not None:
                require(result['signature'] == refs[reference]['signature'] and result['metrics'] == refs[reference]['metrics'],
                        'Matched previous pilot trajectory changed: ' + task + '/' + name)
    require(len(sessions) == cfg['sessions_per_job'], 'Wrong session count')
    return {'participant': who, 'repeat': repeat, 'sessions': sessions, 'coverage': dict(coverage), 'elapsed_seconds': time.monotonic() - started}


def preflight_checks(root, m, hashes):
    counts = Counter()
    for who in m['configuration']['fixtures']:
        counts.update(old.read_job(root / 'preflight' / f'{who}-r0.json.gz')['result']['coverage'])
    require(all(counts[f'{task}|{c}|prompts'] == 40 for task, _, _ in TASKS for c in ('C', 'D')), 'Four fixtures need ten generic prompts')
    write(root / 'PREFLIGHT.json', seal({'manifest_sha256': m['sha256'], 'ready': True, 'coverage': dict(counts), 'files_sha256': hashes,
           'gate_coverage_note': 'Zero or sparse adaptive coverage is reported, not tuned using support gains.'}))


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
        preflight_checks(root, m, hashes)
    elif not replay:
        status(root, m, 'run_complete' if all((root / 'jobs' / f'{who}-r{r}.json.gz').exists() for who, r in tasks(m)) else 'incomplete')
    return hashes

def verified_reuse(root, m):
    v = checked(read(root / 'VERIFICATION.json'))
    require(v['verified'] and v['manifest_sha256'] == m['sha256'], 'Wrong verification scope')
    for name, value in v['files_sha256'].items(): require(sha(root / name) == value, 'Changed verified artifact: ' + name)

def verify(root, workers):
    import tbs_style_summary as summary
    m = load(root); saved = checked(read(root / 'summary.json'))
    hashes = run(root, workers, replay=True)
    require(saved == summary.summarize(root, save=False), 'Aggregation replay differs')
    p = checked(read(root / 'PREFLIGHT.json')); require(p['ready'] and p['manifest_sha256'] == m['sha256'], 'Wrong preflight')
    for name, value in p['files_sha256'].items(): require(sha(root / name) == value, 'Changed preflight')
    hashes.update(p['files_sha256']); hashes.update(m['files_sha256'])
    for name in ('manifest.json', 'DESIGN.md', 'summary.json', 'REPORT.txt', 'PREFLIGHT.json'): hashes[name] = sha(root / name)
    write(root / 'VERIFICATION.json', seal({'verified': True, 'manifest_sha256': m['sha256'], 'full_jobs_replayed': len(tasks(m)),
                                           'files_sha256': hashes, 'scope': 'Every closed-loop trajectory, gate, cue, evaluator audit, matched control and aggregate replayed.'}))
    status(root, m, 'complete', verified=True)


def export(root, archive):
    m=load(root);require(read(root/'status.json')['verified'],'Verified completion required')
    verified_reuse(root,m);v=checked(read(root/'VERIFICATION.json'))
    require(not archive.exists() and not archive.resolve().is_relative_to(root.resolve()),'Use a new archive outside the run')
    archive.parent.mkdir(parents=True,exist_ok=True);temporary=archive.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz') as tar:
        for name in sorted(v['files_sha256']):tar.add(root/name,arcname=root.name+'/'+name,recursive=False)
        for name in ('status.json','VERIFICATION.json'):tar.add(root/name,arcname=root.name+'/'+name,recursive=False)
    temporary.replace(archive);Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare','preflight','run','summarize','verify','export','all'), default='all')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path, default=HERE/'inputs')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--max-jobs', type=int)
    parser.add_argument('--archive',type=Path)
    args = parser.parse_args();root = args.output_dir.resolve()
    require(1 <= args.workers <= (os.cpu_count() or 1), 'Invalid worker count')
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.input_dir.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        m=load(root);require(m['engineering']==args.engineering,'Engineering mode mismatch')
        if args.stage=='all' and read(root/'status.json')['verified']:
            verified_reuse(root,m);print('Already complete and verified; reused unchanged.',flush=True);return
        if args.stage in ('preflight','all'):run(root,args.workers,preflight=True)
        if args.stage in ('run','all'):
            p=checked(read(root/'PREFLIGHT.json'));require(p['ready'] and p['manifest_sha256']==m['sha256'],'Complete preflight first')
            run(root,args.workers,max_jobs=args.max_jobs)
        if args.stage in ('summarize','verify','all'):
            require(all((root/'jobs'/f'{who}-r{r}.json.gz').exists() for who,r in tasks(m)),'Run incomplete; resume same directory')
        if args.stage in ('summarize','all'):
            import tbs_style_summary as summary
            summary.summarize(root)
        if args.stage in ('verify','all'):verify(root,args.workers)
        if args.stage=='export':
            require(args.archive is not None,'--archive required');export(root,args.archive.resolve())


if __name__=='__main__':main()
