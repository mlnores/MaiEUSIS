#!/usr/bin/env python3
"""Controlled H choice-only versus joint choice/RT refits, common 60 cohort.

Shared source joint prior and nuisance parameters stay fixed within each role.
The original joint fit is retained separately from the matched joint refit.
"""
import argparse
import concurrent.futures
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import mab_objective_fit as fitting
import mab_discrepancy_study as old
import mab_discrepancy_diagnostics as diagnostic
import tbs_feature_ablation as helper

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/profile-fidelity-v2/mab-objective-comparison'
PREVIOUS = ROOT / 'reports/profile-fidelity-v2/mab-discrepancy-drift'
SOURCE = ROOT / 'profile-fidelity-v2-received/fidelity-v2-mab-results'
VERSION = 'mab-objective-study-1.0'
CONDITIONS = ('source_joint', 'joint_refit', 'choice_only')
PROFILES = helper.PROFILES
read, write, seal, checked, sha, digest, require, lease = (getattr(helper, k) for k in ('read', 'write', 'seal', 'checked', 'sha', 'digest', 'require', 'lease'))


def implementation():
    return {'scripts': {Path(p).name: sha(p) for p in (__file__, fitting.__file__, old.__file__, diagnostic.__file__, helper.__file__)},
            'packages': {k: importlib.metadata.version(k) for k in ('numpy', 'scipy')}}


def verified_source(root):
    manifest, verification = checked(read(root / 'manifest.json')), checked(read(root / 'VERIFICATION.json'))
    require(verification['verified'] and verification['manifest_sha256'] == manifest['sha256'] and not manifest['engineering'], 'Use verified scientific source')
    for name, expected in verification['files_sha256'].items():
        require(sha(root / name) == expected, 'Changed source artifact: ' + name)
    return manifest, verification


def prepare(root, source, previous, engineering):
    source_manifest, source_verification = verified_source(source)
    prior_manifest, prior_verification = verified_source(previous)
    old.load(previous)
    require(prior_manifest['source_manifest_sha256'] == source_manifest['sha256'], 'Baseline studies differ')
    require(implementation()['packages'] == source_manifest['implementation']['packages'], 'Use frozen .venv NumPy/SciPy')
    actors, histories = read(source / 'participants.json'), read(source / 'histories.json')
    require(actors == read(previous / 'inputs/participants.json') and len(actors) == 60, 'Expected common 60')
    require(digest(histories) == source_manifest['histories_sha256'] and digest(actors) == source_manifest['actor_sha256'], 'Changed source cohort')
    require(all(a['provenance']['source_id'] not in ('E002', 'E003') for a in actors), 'Excluded participants reappeared')
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty comparison directory')
    for protected in (source, previous):
        require(not root.resolve().is_relative_to(protected.resolve()) and not protected.resolve().is_relative_to(root.resolve()), 'Keep comparison separate')
    fixtures = [next(a['id'] for a in actors if a['original_profile'] == p and a['provenance']['split'] == 'development') for p in PROFILES]
    selected = [a for a in actors if a['id'] in fixtures] if engineering else actors
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'inputs/participants.json', selected)
    write(root / 'inputs/histories.json', histories)
    for role in ('train', 'full'):
        original = source / f'fits/{role}/H/model.json'
        fit = checked(read(original))
        require(fit['variant'] == 'H' and fit['role'] == role and fit['cutoff'] == (150 if role == 'train' else 200), 'Wrong source fit')
        shutil.copyfile(original, root / f'inputs/H-{role}.json')
    for actor in selected:
        for folder, original in (('source-simulation', source / 'simulation/jobs' / f'H-{actor["id"]}.json'),
                                 ('prior-diagnostic', previous / 'jobs' / f'{actor["id"]}.json.gz')):
            destination = root / 'inputs' / folder / original.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
    for relative in prior_manifest['files_sha256']:
        if relative.startswith('provenance/runtime/'):
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(previous / relative, destination)
    for path in (__file__, fitting.__file__, old.__file__, diagnostic.__file__, helper.__file__):
        destination = root / 'provenance/scripts' / Path(path).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    for name, value in (('source-manifest.json', source_manifest), ('source-verification.json', source_verification),
                        ('prior-manifest.json', prior_manifest), ('prior-verification.json', prior_verification)):
        write(root / 'provenance/evidence' / name, value)
    shutil.copyfile(ROOT / 'deployment/mab-objective-comparison/DESIGN.txt', root / 'provenance/DESIGN.txt')
    cfg = {'conditions': list(CONDITIONS), 'training_cutoff': 150, 'policy_parameters': list(fitting.KEYS),
        'optimizer_starts': 3, 'maxiter': 500, 'fresh_repeats': 4 if engineering else 256,
        'window_repeats': 4 if engineering else 64, 'branch_repeats': 16 if engineering else 128,
        'fresh_seed': source_manifest['configuration']['seed'], 'branch_seed': prior_manifest['configuration']['branch_seed'],
        'fit_seed': 'mab-objective-comparison-20261130-v1', 'anchors': {str(k): list(v) for k, v in diagnostic.ANCHORS.items()},
        'scope': 'Conditional fitting-objective contrast; common source joint prior/scales and fixed source joint omission/RT nuisance parameters.',
        'no_prior_repooling_or_actor_promotion': True}
    files = {str(p.relative_to(root)): sha(p) for folder in ('inputs', 'provenance') for p in sorted((root / folder).rglob('*')) if p.is_file()}
    manifest = seal({'version': VERSION, 'engineering': engineering, 'configuration': cfg, 'fixtures': fixtures,
        'source_manifest_sha256': source_manifest['sha256'], 'prior_manifest_sha256': prior_manifest['sha256'],
        'implementation': implementation(), 'files_sha256': files,
        'limits': ['Exploratory internal comparison on the same previously examined 60 people; no new human validation.',
            'The objective contrast conditions on the original joint-derived prior and nuisance estimates; it is not a separately repooled choice-only pipeline.',
            'Both refits optimize the same six policy parameters, common penalty, bounds, starts and budget. Joint-refit versus original quantifies optimization/reference drift.',
            'Training priors and nuisance estimates come only from trials 1-150. Full-history fits are reconstruction and never score prospective forecasts.',
            'No scores, profile labels, held-out choices, future outcomes or target ranking enter fitting. Profiles are reporting metadata.',
            'Full-task simulations share archived task/choice/outcome streams and the source historical RT-availability mask. They condition on full-history point estimates.',
            'Continuation forecasts use exact past-only environment filtering and training-only RT missingness; conditioned feedback advantages are calibrated synthetically.',
            'Score errors include task/outcome variation. Closer observed scores or group gaps alone do not establish a better policy.',
            'Participant bootstrap intervals are exploratory and unadjusted; fitting, shared-prior, model-selection and collection-version uncertainty are omitted.',
            'A value residual measures observed action expected reward minus actor expected reward on the same historical prefix; it is not a realised reward difference or causal score-error decomposition.',
            'Repetitions and overlapping continuation anchors are not independent people. The source task law is assumed, not recovered historical environment truth.']})
    write(root / 'manifest.json', manifest)
    write(root / 'status.json', {'status': 'prepared', 'verified': False, 'completed_jobs': 0, 'total_jobs': len(selected), 'engineering': engineering})
    return manifest


def load(root):
    manifest = checked(read(root / 'manifest.json'))
    require(manifest['version'] == VERSION and manifest['implementation'] == implementation(), 'Frozen code/dependencies changed')
    for name, expected in manifest['files_sha256'].items():
        require(sha(root / name) == expected, 'Frozen input/provenance changed: ' + name)
    return manifest, read(root / 'inputs/participants.json')


def seed(cfg, identity, role):
    return int(digest([cfg['fit_seed'], identity, role])[:8], 16)


def source_metrics(row):
    return {name: row[key] for name, key in (('score', 'MAB_FinalAccumulatedPoints'), ('switch_rate', 'MAB_SwitchRate_Overall'),
        ('post_gain_stay', 'MAB_PostPositiveStayRate_Overall'), ('omission_rate', 'missed_response_rate'), ('red_rate', 'red_choice_rate'))}


def run_person(root, manifest, actor):
    started = time.monotonic()
    model = old.frozen_model(root)
    cfg, identity = manifest['configuration'], actor['id']
    history = read(root / 'inputs/histories.json')[identity]
    source = {role: checked(read(root / f'inputs/H-{role}.json')) for role in ('train', 'full')}
    original = checked(read(root / f'inputs/source-simulation/H-{identity}.json'))
    prior = old.read_job(root / f'inputs/prior-diagnostic/{identity}.json.gz')
    require(original['manifest_sha256'] == manifest['source_manifest_sha256'] and prior['manifest_sha256'] == manifest['prior_manifest_sha256'], 'Wrong source job scope')
    original = original['result']
    baseline = next(m for m in prior['result']['models'] if m['variant'] == 'H')
    require(baseline['source_score_draws'] == [d['MAB_FinalAccumulatedPoints'] for d in original['draws']], 'Source score references differ')
    fits = {}
    checks = []
    for role, cutoff in (('train', 150), ('full', 200)):
        checks.append(fitting.check_reference(model, history, source[role]['actors'][identity]['parameters'], source[role]['population'], cutoff))
        fits[role] = {'source_joint': {'parameters': source[role]['actors'][identity]['parameters'], 'objective': 'source_joint', 'cutoff': cutoff}}
        for mode in fitting.OBJECTIVES:
            fits[role][mode] = fitting.fit(model, history, source[role], identity, mode, cutoff, seed(cfg, identity, role),
                starts=cfg['optimizer_starts'], maxiter=cfg['maxiter'])
    responses = [r for r in history[:150] if not r['timed_out']]
    missing_rt = mean(r['response_ms'] is None for r in responses)
    results = []
    for condition in CONDITIONS:
        local = {}
        predictions = {}
        for role in ('train', 'full'):
            parameters = fits[role][condition]['parameters']
            local[role] = diagnostic.local_audit(model, history, 'H', {'actors': parameters, 'population': source[role]['population']}, role)
            if condition == 'source_joint':
                require(local[role] == baseline['local'][role], 'Original local audit differs')
            if role == 'train':
                prediction = model.likelihood(history, 'H', parameters, source[role]['population'], cutoff=150)
                predictions = {'choice_loss': prediction['components']['choice_nll'] / prediction['counts']['choices'],
                    'rt_loss': prediction['components']['rt_nll'] / prediction['counts']['response_times'],
                    'counts': prediction['counts']}
                if condition == 'source_joint':
                    require(abs(prediction['joint_nll'] - source['train']['actors'][identity]['prediction']['joint_nll']) < 1e-8, 'Original prediction replay differs')
        windows = [{'first': a, 'last': b, 'observed': diagnostic.window_metrics(history, a, b), 'draws': []} for a, b in diagnostic.WINDOWS]
        trajectory_hashes = []
        if condition == 'source_joint':
            draws = [source_metrics(r) for r in original['draws'][:cfg['fresh_repeats']]]
            for window, previous in zip(windows, baseline['windows']):
                require(window['observed'] == previous['observed'], 'Historical window changed')
                window['draws'] = previous['draws'][:cfg['window_repeats']]
            trajectory_hashes = baseline['fresh_trajectory_hashes'][:cfg['window_repeats']]
            draw_source = 'Original fully verified 256 source draws; window trajectory hashes reused from verified discrepancy study.'
        else:
            draws = []
            for repeat in range(cfg['fresh_repeats']):
                stream = f'{cfg["fresh_seed"]}:free:{identity}:{repeat}'
                generated, _ = model.simulate('H', fits['full'][condition]['parameters'], source['full']['population'], stream,
                    [r['response_ms'] is not None for r in history])
                draws.append(diagnostic.window_metrics(generated, 1, 200))
                trajectory_hashes.append(digest(generated))
                if repeat < cfg['window_repeats']:
                    for window in windows:
                        window['draws'].append(diagnostic.window_metrics(generated, window['first'], window['last']))
            draw_source = 'New full-task draws, common archived seeds across all conditions.'
        anchors = []
        if condition == 'source_joint' and not manifest['engineering']:
            require(len(baseline['continuations'][0]['branch_trajectory_hashes']) == cfg['branch_repeats'], 'Baseline branch count differs')
            require(abs(missing_rt - baseline['training_RT_missing_fraction']) < 1e-15, 'Baseline RT assumption differs')
            anchors = baseline['continuations']
        else:
            for start, horizons in diagnostic.ANCHORS.items():
                streams = [f'{cfg["branch_seed"]}:{identity}:{start}:{r}' for r in range(cfg['branch_repeats'])]
                anchors.append(diagnostic.anchor_audit(model, history, 'H', fits['train'][condition]['parameters'], source['train']['population'],
                    start, streams, horizons, missing_rt))
        results.append({'condition': condition, 'fits': {role: fits[role][condition] for role in ('train', 'full')},
            'local': local, 'prediction': predictions, 'fresh_draws': draws, 'fresh_source': draw_source,
            'fresh_trajectory_hashes': trajectory_hashes, 'windows': windows, 'continuations': anchors})
    return {'participant': identity, 'profile': actor['original_profile'], 'models': results,
        'reference_checks': checks, 'observed': source_metrics(original['empirical']), 'elapsed_seconds': time.monotonic() - started}


def worker(root, identity, preflight=False, replay=False):
    root = Path(root)
    manifest, actors = load(root)
    actor = next(a for a in actors if a['id'] == identity)
    path = root / ('preflight/jobs' if preflight else 'jobs') / (identity + '.json.gz')
    if path.exists() and not replay:
        saved = old.read_job(path)
        require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong existing job scope')
        return identity, sha(path)
    result = run_person(root, manifest, actor)
    if replay:
        saved = old.read_job(path)
        require(saved['manifest_sha256'] == manifest['sha256'], 'Wrong replay scope')
        require({k: v for k, v in saved['result'].items() if k != 'elapsed_seconds'} ==
                {k: v for k, v in result.items() if k != 'elapsed_seconds'}, 'Full fit/simulation replay differs: ' + identity)
    else:
        old.save_job(path, {'manifest_sha256': manifest['sha256'], 'result': result})
    return identity, sha(path)


def run_stage(root, workers, preflight=False, replay=False):
    manifest, actors = load(root)
    selected = [a for a in actors if not preflight or a['id'] in manifest['fixtures']]
    if not preflight:
        write(root / 'status.json', {'status': 'verifying' if replay else 'running', 'verified': False,
            'completed_jobs': 0, 'total_jobs': len(selected), 'engineering': manifest['engineering']})
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, str(root), a['id'], preflight, replay) for a in selected]
        for count, f in enumerate(concurrent.futures.as_completed(futures), 1):
            identity, h = f.result()
            hashes[f'jobs/{identity}.json.gz'] = h
            print('Replayed' if replay else 'Preflight' if preflight else 'Completed', identity, f'{count}/{len(selected)}', flush=True)
            if not preflight:
                write(root / 'status.json', {'status': 'verifying' if replay else 'running', 'verified': False,
                    'completed_jobs': count, 'total_jobs': len(selected), 'engineering': manifest['engineering']})
    if preflight:
        write(root / 'PREFLIGHT.json', seal({'manifest_sha256': manifest['sha256'], 'ready': True,
            'participants': [a['id'] for a in selected], 'checks': 'All fits converged; exact H projection/gradient, immutable nuisances, source local/prediction references and one-step continuation identities passed.'}))
    return hashes


def paired(values):
    result = old.effect(values)
    result.update(improved=sum(x < 0 for x in values), worse=sum(x > 0 for x in values), tied=sum(x == 0 for x in values))
    return result


def summarize(root, save=True):
    manifest, actors = load(root)
    people = []
    for actor in actors:
        job = old.read_job(root / 'jobs' / (actor['id'] + '.json.gz'))
        require(job['manifest_sha256'] == manifest['sha256'], 'Wrong summary scope')
        result = job['result']
        reference = next(m for m in result['models'] if m['condition'] == 'source_joint')
        for model in result['models']:
            heldout = [r for r in model['local']['train'] if r['index'] > 150]
            eligible = [r for r in heldout if r['choice_loss'] is not None]
            value_bias = sum(r['choice_value_residual'] for r in heldout)
            metrics = {'choice_loss': mean(r['choice_loss'] for r in eligible), 'brier': mean(r['brier'] for r in eligible),
                'rt_loss': model['prediction']['rt_loss'], 'value_bias': value_bias, 'value_abs_error': abs(value_bias)}
            require(abs(metrics['choice_loss'] - model['prediction']['choice_loss']) < 1e-10, 'Choice-loss aggregation differs')
            fresh = {}
            for metric, observed in result['observed'].items():
                values = [r[metric] for r in model['fresh_draws'] if r[metric] is not None]
                average = mean(values)
                low, high = np.quantile(values, [.025, .975])
                fresh[metric] = {'observed': observed, 'mean': average, 'absolute_error': abs(observed - average),
                    'covered': bool(low <= observed <= high), 'draws': values}
            continuations = []
            all_rows = [d for a in model['continuations'] for d in a['diagnostics']]
            for horizon in (1, 5, 10, 25, 50):
                rows = [d for d in all_rows if d['horizon'] == horizon]
                valid = [d for d in rows if d['eligible_choice']]
                row = {'horizon': horizon, 'score_MAE': mean(abs(d['observed_score_delta'] - d['predicted_score_delta']) for d in rows),
                    'score_interval_coverage': mean(d['score_covered'] for d in rows), 'eligible_choices': len(valid)}
                if valid:
                    for metric in ('free_choice_loss', 'conditioned_choice_loss', 'model_expected_information_gap', 'free_brier'):
                        row[metric] = mean(d[metric] for d in valid)
                    row['excess_information_gap'] = row['free_choice_loss'] - row['conditioned_choice_loss'] - row['model_expected_information_gap']
                continuations.append(row)
            projection = {role: max(abs(x-y) for a,b in zip(model['local'][role], reference['local'][role])
                for x,y in zip(a['choice_probabilities'], b['choice_probabilities'])) for role in ('train', 'full')}
            people.append({'participant': result['participant'], 'profile': result['profile'], 'condition': model['condition'],
                'heldout': metrics, 'fresh': fresh, 'windows': model['windows'], 'continuations': continuations,
                'source_probability_max_difference': projection,
                'fits': {role: {k:v for k,v in model['fits'][role].items() if k != 'parameters'} for role in ('train','full')}})
    groups, comparisons, fresh_groups, fresh_comparisons, window_groups = [], [], [], [], []
    continuation_groups, continuation_comparisons, gaps = [], [], []
    contrasts = (('choice_only', 'joint_refit'), ('choice_only', 'source_joint'), ('joint_refit', 'source_joint'))
    for profile in ('all', *PROFILES):
        for condition in CONDITIONS:
            selected = [r for r in people if r['condition'] == condition and (profile == 'all' or r['profile'] == profile)]
            groups.append({'profile': profile, 'condition': condition, 'metrics':
                {metric: old.effect([r['heldout'][metric] for r in selected]) for metric in selected[0]['heldout']},
                'maximum_probability_difference_from_source': {role: max(r['source_probability_max_difference'][role] for r in selected) for role in ('train','full')}})
            metrics = {}
            for metric in selected[0]['fresh']:
                rows = [r['fresh'][metric] for r in selected]
                draws = np.array([r['draws'] for r in rows])
                observed = np.array([r['observed'] for r in rows])
                loo = (draws.sum(axis=1)[:,None] - draws) / (draws.shape[1] - 1)
                errors = np.abs(observed - draws.mean(axis=1))
                metrics[metric] = {'observed_mean': float(observed.mean()), 'generated_mean': float(draws.mean()),
                    'individual_MAE': old.effect(errors), 'individual_interval_coverage': mean(r['covered'] for r in rows),
                    'model_noise_MAE_reference': old.distribution(np.abs(draws-loo).mean(axis=0), errors.mean())}
            fresh_groups.append({'profile': profile, 'condition': condition, 'metrics': metrics})
            for first, last in diagnostic.WINDOWS:
                windows = [next(w for w in r['windows'] if w['first']==first) for r in selected]
                for metric in windows[0]['observed']:
                    valid = [w for w in windows if w['observed'][metric] is not None and all(d[metric] is not None for d in w['draws'])]
                    if valid:
                        draws = np.array([[d[metric] for d in w['draws']] for w in valid])
                        observed = np.array([w['observed'][metric] for w in valid])
                        window_groups.append({'profile':profile,'condition':condition,'first':first,'last':last,'metric':metric,
                            'participants':len(valid), **old.distribution(draws.mean(axis=0), observed.mean())})
            for horizon in (1,5,10,25,50):
                rows = [next(d for d in r['continuations'] if d['horizon']==horizon) for r in selected]
                metrics = {}
                for metric in ('free_choice_loss','conditioned_choice_loss','excess_information_gap','free_brier','score_MAE','score_interval_coverage'):
                    values = [r[metric] for r in rows if metric in r]
                    if values:
                        metrics[metric] = old.effect(values)
                continuation_groups.append({'profile':profile,'condition':condition,'horizon':horizon,'metrics':metrics})
        selected = [r for r in people if profile=='all' or r['profile']==profile]
        index = {(r['participant'],r['condition']):r for r in selected}
        identities = sorted({r['participant'] for r in selected})
        for left,right in contrasts:
            metrics = {}
            for metric in selected[0]['heldout']:
                values = [index[who,left]['heldout'][metric]-index[who,right]['heldout'][metric] for who in identities]
                metrics[metric] = old.effect(values) if metric=='value_bias' else paired(values)
            comparisons.append({'profile':profile,'contrast':left+'-'+right,'metrics':metrics})
            fresh_comparisons.append({'profile':profile,'contrast':left+'-'+right,'metrics':
                {metric:paired([index[who,left]['fresh'][metric]['absolute_error']-index[who,right]['fresh'][metric]['absolute_error'] for who in identities])
                 for metric in selected[0]['fresh']}})
            for horizon in (1,5,10,25,50):
                pair = [(next(d for d in index[who,left]['continuations'] if d['horizon']==horizon),
                         next(d for d in index[who,right]['continuations'] if d['horizon']==horizon)) for who in identities]
                metrics = {}
                for metric in ('free_choice_loss','conditioned_choice_loss','score_MAE'):
                    values = [a[metric]-b[metric] for a,b in pair if metric in a and metric in b]
                    if values:
                        metrics[metric]=paired(values)
                continuation_comparisons.append({'profile':profile,'contrast':left+'-'+right,'horizon':horizon,'metrics':metrics})
    for condition in CONDITIONS:
        dual = [r for r in people if r['condition']==condition and r['profile']=='Dual-regime']
        low = [r for r in people if r['condition']==condition and r['profile']=='Low-expression']
        draws = np.mean([r['fresh']['score']['draws'] for r in dual],axis=0)-np.mean([r['fresh']['score']['draws'] for r in low],axis=0)
        observed = mean(r['fresh']['score']['observed'] for r in dual)-mean(r['fresh']['score']['observed'] for r in low)
        gaps.append({'condition':condition,**old.distribution(draws,observed),'fraction_reversed':float(np.mean(draws<0))})
    # Retain compact person-level metrics; raw replicas and histories stay in jobs.
    compact = [{k:v for k,v in r.items() if k not in ('windows',)} for r in people]
    result = {'manifest_sha256':manifest['sha256'],'heldout_groups':groups,'heldout_comparisons':comparisons,
        'fresh_groups':fresh_groups,'fresh_MAE_comparisons':fresh_comparisons,'window_groups':window_groups,
        'continuation_groups':continuation_groups,'continuation_comparisons':continuation_comparisons,'gap_groups':gaps,
        'individual':compact,'limits':manifest['limits'],
        'aggregation':'Repetitions/anchors within participant, then participants equally. Loss/error contrasts are candidate minus baseline; negative improves.'}
    if save:
        write(root/'summary.json',seal(result))
        report(root,result,manifest)
    return result


def interval(value):
    lo,hi=value['participant_bootstrap_95']
    return f"{value['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def report(root, summary, manifest):
    lines=['H FITTING OBJECTIVE: CONTROLLED CHOICE-ONLY VERSUS JOINT CHOICE/RT', '='*92,'',
        f"Participants: {len(read(root/'inputs/participants.json'))}; engineering: {manifest['engineering']}.",
        'Both refits optimize six policy parameters with the same source joint prior and fixed omission/RT nuisances.',
        'source_joint = archived original; joint_refit = controlled refit including RT likelihood; choice_only = RT weight zero.',
        'Only train-through-150 fits score held-out trials 151-200. Full fits measure reconstruction.', '',
        'HELD-OUT RESULTS: ALL PARTICIPANTS',
        'Condition       Choice loss    Brier       RT loss        Value residual (points / last 50) [95%]']
    for row in summary['heldout_groups']:
        if row['profile']=='all':
            m=row['metrics']
            lines.append(f"{row['condition']:15s} {m['choice_loss']['mean']:11.6f} {m['brier']['mean']:10.6f} {m['rt_loss']['mean']:12.6f} {interval(m['value_bias'])}")
    lines+=['','PAIRED HELD-OUT CONTRASTS: NEGATIVE LOSS/ABSOLUTE ERROR IS BETTER']
    for row in summary['heldout_comparisons']:
        if row['profile']=='all':
            for metric in ('choice_loss','brier','rt_loss','value_abs_error','value_bias'):
                value=row['metrics'][metric]
                counts=f"; improved/worse/tied {value['improved']}/{value['worse']}/{value['tied']}" if 'improved' in value else '; signed shift only'
                lines.append(row['contrast']+' '+metric+': '+interval(value)+counts)
    lines+=['','FULL-HISTORY FRESH RECONSTRUCTION: ALL PARTICIPANTS','Condition       Observed   Generated  Score MAE   Noise-reference MAE    Switch MAE']
    for row in summary['fresh_groups']:
        if row['profile']=='all':
            m=row['metrics'];s=m['score']
            lines.append(f"{row['condition']:15s} {s['observed_mean']:9.2f} {s['generated_mean']:10.2f} {s['individual_MAE']['mean']:10.2f} {s['model_noise_MAE_reference']['generated_mean']:19.2f} {m['switch_rate']['individual_MAE']['mean']:12.6f}")
    lines+=['','DUAL-MINUS-LOW GENERATED SCORE GAP (DESCRIPTIVE, NOT A FITTING TARGET)']
    for row in summary['gap_groups']:
        lines.append(f"{row['condition']}: observed {row['observed']:+.2f}; generated {row['generated_mean']:+.2f}; 95% {row['simulation_95_interval']}; fraction >= observed {row['fraction_at_or_above_observed']:.4f}.")
    lines+=['','HELD-OUT FREE CONTINUATION LOSS: CHOICE-ONLY MINUS JOINT REFIT']
    for row in summary['continuation_comparisons']:
        if row['profile']=='all' and row['contrast']=='choice_only-joint_refit':
            lines.append(f"Horizon {row['horizon']:2d}: "+interval(row['metrics']['free_choice_loss']))
    lines+=['','REFERENCE/OPTIMIZATION DRIFT: MAXIMUM HISTORICAL-PREFIX CHOICE-PROBABILITY DIFFERENCE']
    for row in summary['heldout_groups']:
        if row['profile']=='all':lines.append(row['condition']+': '+str(row['maximum_probability_difference_from_source']))
    lines+=['','INTERPRETATION','Assess prospective loss, signed and absolute value calibration, behaviour and outcome distributions together.',
        'Reduced value bias or a more attractive group gap alone cannot select an actor.',
        'All profiles, individual harm/help, temporal windows and source comparisons are in summary.json.',
        'Full fits, probabilities, nuisance checks, fresh paths and continuation hashes/replicas are retained in jobs.',
        '', 'LIMITS',*('- '+x for x in summary['limits'])]
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')


def verify(root, workers):
    manifest,_=load(root)
    hashes=run_stage(root,workers,replay=True)
    require(checked(read(root/'summary.json'))==seal(summarize(root,False)), 'Summary replay differs')
    hashes.update(manifest['files_sha256'])
    for name in ('summary.json','REPORT.txt','PREFLIGHT.json'):hashes[name]=sha(root/name)
    write(root/'VERIFICATION.json',seal({'manifest_sha256':manifest['sha256'],'verified':True,
        'full_jobs_replayed':len(read(root/'inputs/participants.json')),'files_sha256':hashes,
        'scope':'All new refits, reference projections/gradients, held-out predictions, local decompositions, fresh trajectories, conditional branches and aggregate summary replayed exactly. Original baseline reuses fully verified source artifacts.'}))
    n=len(read(root/'inputs/participants.json'))
    write(root/'status.json',{'status':'complete','verified':True,'completed_jobs':n,'total_jobs':n,'engineering':manifest['engineering']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--previous',type=Path,default=PREVIOUS)
    parser.add_argument('--stage',choices=('prepare','preflight','run','summarize','verify','all'),default='all')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--engineering',action='store_true')
    args=parser.parse_args()
    require(1<=args.workers<=(os.cpu_count() or 1),'Invalid worker count')
    root=args.output_dir.resolve()
    if args.stage=='prepare' or args.stage=='all' and not (root/'manifest.json').exists():
        prepare(root,args.source.resolve(),args.previous.resolve(),args.engineering)
        if args.stage=='prepare':return
    with lease(root/'.runner.lock'):
        manifest,_=load(root)
        require(args.engineering==manifest['engineering'],'Engineering/scientific mode mismatch')
        status=read(root/'status.json')
        if args.stage=='all' and status['status']=='complete' and status['verified']:
            verification=checked(read(root/'VERIFICATION.json'))
            require(verification['verified'] and verification['manifest_sha256']==manifest['sha256'],'Verification scope changed')
            for name,expected in verification['files_sha256'].items():require(sha(root/name)==expected,'Verified artifact changed: '+name)
            print('Already complete and verified; matching results reused unchanged.',flush=True)
            return
        try:
            if args.stage in ('preflight','all'):run_stage(root,args.workers,preflight=True)
            if args.stage in ('run','all'):
                preflight=checked(read(root/'PREFLIGHT.json'))
                require(preflight['ready'] and preflight['manifest_sha256']==manifest['sha256'],'Complete preflight first')
                run_stage(root,args.workers)
            if args.stage in ('summarize','all'):summarize(root)
            if args.stage in ('verify','all'):verify(root,args.workers)
        except BaseException as error:
            previous=read(root/'status.json')
            write(root/'status.json',{**previous,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed','verified':False,'error':str(error)})
            raise


if __name__=='__main__':main()
