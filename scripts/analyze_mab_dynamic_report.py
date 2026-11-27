#!/usr/bin/env python3
"""Audit and describe the frozen dynamic MAB run without editing its contents.

Use the pinned research environment. No refitting, model promotion, or new
assistance simulations occur. Bootstrap intervals describe resampling of the
existing people conditional on the already estimated population parameters.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

PROFILES = ('MAB-specialised', 'TBS-specialised', 'Dual-regime', 'Low-expression')
PRED_METRICS = ('per_trial_joint_nll', 'mean_choice_nll', 'mean_omission_nll', 'mean_rt_nll')
SCORE = 'MAB_FinalAccumulatedPoints'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def interval(values, tag):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(digest(tag)[:12], 16))
    draws = x[rng.integers(len(x), size=(20000, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), n=len(x))


def correlation(x, y):
    return dict(pearson=float(pearsonr(x, y).statistic), spearman=float(spearmanr(x, y).statistic)) if np.std(x) and np.std(y) else dict(pearson=None, spearman=None)


def analyze(source, output):
    source = source.resolve()
    for folder in ('audit', 'data', 'figures', 'reproduction'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    maximum = 0.

    def close(a, b, label):
        nonlocal maximum
        if isinstance(a, dict):
            assert set(a) == set(b), label
            for k in a:
                close(a[k], b[k], label + ':' + k)
        elif a is None or isinstance(a, (str, bool)):
            assert a == b, label
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), label
            for x, y in zip(a, b):
                close(x, y, label)
        else:
            error = abs(a - b)
            maximum = max(maximum, error)
            assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (label, a, b)

    checksums = (source / 'SHA256SUMS').read_text().splitlines()
    for line in checksums:
        h, rel = line.split('  ', 1)
        path = (source / rel).resolve()
        assert source in path.parents and path.is_file(), rel
        assert sha(path) == h, rel
    sealed = 0
    for path in source.rglob('*.json'):
        value = read(path)
        if isinstance(value, dict) and 'sha256' in value:
            assert value['sha256'] == digest({k: v for k, v in value.items() if k != 'sha256'}), path
            sealed += 1
    manifest = read(source / 'manifest.json')
    verification = read(source / 'VERIFICATION.json')
    status = read(source / 'status.json')
    assert status['status'] == 'complete' and all(status['stages'].values())
    assert not manifest['engineering'] and verification['verified'] and not verification['engineering']
    assert verification['manifest_sha256'] == manifest['sha256']
    for rel, h in verification['files_sha256'].items():
        assert sha(source / rel) == h, rel
    runtime = source / 'provenance/runtime/socratic_prototype'
    for rel, h in manifest['implementation']['runtime_files'].items():
        assert sha(runtime / rel) == h, rel
    assert sha(source / 'provenance/scripts/mab_dynamic_pilot.py') == manifest['implementation']['runner_sha256']
    sys.path.insert(0, str(runtime.parent))
    from socratic_prototype.reconstruction import mab_dynamic as model
    from socratic_prototype.empirical.evaluation import metrics
    from importlib.metadata import version
    assert all(version(k) == v for k, v in manifest['implementation']['packages'].items())
    actors = read(source / 'participants.json')
    histories = read(source / 'histories.json')
    variants = manifest['configuration']['variants']
    ids = sorted(histories)
    assert len(ids) == len(actors) == 60 and len(variants) == 8
    assert digest(actors) == manifest['actor_sha256'] and digest(histories) == manifest['histories_sha256']
    assert not any(a['provenance']['source_id'] in ('E002', 'E003') for a in actors)
    amap = {a['id']: a for a in actors}
    prediction = read(source / 'prediction.json')
    simulation = read(source / 'simulation.json')
    recovery = read(source / 'recovery.json')
    for obj in (prediction, simulation, recovery):
        assert obj['manifest_sha256'] == manifest['sha256']
    assert simulation['complete'] and recovery['complete']
    pi = {(r['participant'], r['variant']): r for r in prediction['individual']}
    assert len(pi) == 480
    fits = {role: {v: read(source / f'fits/{role}/{v}/model.json') for v in variants} for role in ('train', 'full')}
    fit_diagnostics, prediction_blocks, attention = [], [], []
    total_replayed = 0
    # Replay all full-data objectives and prefix objectives/test predictions with
    # archived code. Each test observation is scored before its status/choice/RT.
    for role in ('train', 'full'):
        for v in variants:
            fit = fits[role][v]
            assert fit['manifest_sha256'] == manifest['sha256'] and set(fit['actors']) == set(ids)
            for identity in ids:
                saved = fit['actors'][identity]
                assert saved['converged'] and saved['starts'] == saved['converged_starts'] == 3
                state = model.Filter(v, saved['parameters'], fit['population'])
                sums = dict(joint_nll=0., choice_nll=0., omission_nll=0., rt_nll=0.)
                test = {k: 0. for k in sums}
                blocks = collections.defaultdict(lambda: {k: 0. for k in sums})
                for row in histories[identity]:
                    pred = state.predict(row['index'])
                    if role == 'full' and v in ('O', 'OH', 'SOH'):
                        attention.append(dict(participant=identity, profile=amap[identity]['original_profile'], variant=v, trial=row['index'], state1_prior=float(pred['prior'][1]), omission_probability=float(pred['omission_probability'])))
                    val, _, parts = state.observe(row)
                    if role == 'full' or row['index'] <= 150:
                        sums['joint_nll'] += val
                        for key in parts:
                            sums[key] += parts[key]
                    if role == 'train' and row['index'] > 150:
                        test['joint_nll'] += val
                        b = blocks[(row['index'] - 151) // 25]
                        b['joint_nll'] += val
                        for key in parts:
                            test[key] += parts[key]
                            b[key] += parts[key]
                close(sums['joint_nll'], saved['joint_nll'], 'Fit NLL')
                close({k: sums[k] for k in saved['components']}, saved['components'], 'Fit components')
                penalty = .5 * sum(((saved['parameters'][k] - fit['prior'][k]) / model.PRIOR_SCALES[k]) ** 2 for k in saved['parameters'])
                close(sums['joint_nll'] + penalty, saved['objective'], 'MAP objective')
                if role == 'train':
                    for key in test:
                        close(test[key], pi[(identity, v)][key], 'Test NLL')
                    for block, values in blocks.items():
                        prediction_blocks.append(dict(participant=identity, profile=amap[identity]['original_profile'], variant=v, start=151+25*block, end=175+25*block, **values))
                fit_diagnostics.append(dict(role=role, variant=v, participant=identity, converged=saved['converged'], boundary_parameters=';'.join(saved['boundary_parameters']), raw_gradient_max=saved['gradient_max'], iterations=saved['iterations']))
                total_replayed += 1
            print('Replayed', role, v, total_replayed, '/ 960 fits', flush=True)
    # Verify group arithmetic and common denominators independently of the writer.
    for identity in ids:
        for v in variants:
            r = pi[(identity, v)]
            assert r['counts'] == pi[(identity, 'M0')]['counts']
            close(r['joint_nll'], sum(r[k] for k in ('choice_nll', 'omission_nll', 'rt_nll')), 'Predictive decomposition')
            for metric in PRED_METRICS:
                close(r[metric] - pi[(identity, 'M0')][metric], r[metric + '_minus_M0'], 'Paired predictive delta')
    for group in prediction['groups']:
        rows = [r for r in pi.values() if r['variant'] == group['variant'] and (group['scope'] == 'all' or r['split'] == group['scope']) and (group['profile'] == 'all' or r['profile'] == group['profile'])]
        assert len(rows) == group['actors']
        for metric in PRED_METRICS:
            close(np.mean([r[metric] for r in rows]), group[metric], 'Predictive group')
    sj, sim_individual = {}, []
    for v in variants:
        for identity in ids:
            job = read(source / f'simulation/jobs/{v}-{identity}.json')
            assert job['manifest_sha256'] == manifest['sha256']
            r = job['result']
            assert len(r['draws']) == 256 and [d['repeat'] for d in r['draws']] == list(range(256))
            hist = []; score = 0.
            for row in histories[identity]:
                score += row['outcome']; hist.append(dict(row, score_after=score))
            observed = metrics('MAB', hist, amap[identity]['task_models']['MAB'])
            for key, value in observed.items():
                close(value, r['empirical'][key], 'Empirical metric')
            for metric, value in r['means'].items():
                draws = [d[metric] for d in r['draws'] if d[metric] is not None]
                close(float(np.mean(draws)) if draws else None, value, 'Simulation mean')
                if value is None:
                    continue
                qlo, qhi = np.quantile(draws, [.025, .975])
                sim_individual.append(dict(participant=identity, profile=r['profile'], split=r['split'], variant=v, metric=metric, observed=r['empirical'][metric], simulated=value, error=value-r['empirical'][metric], abs_error=abs(value-r['empirical'][metric]), simulation_sd=float(np.std(draws, ddof=1)), mean_mc_se=float(np.std(draws, ddof=1)/16), draw_q025=float(qlo), draw_q975=float(qhi), observed_in_draw_interval=bool(qlo <= r['empirical'][metric] <= qhi)))
            sj[(identity, v)] = r
    for group in simulation['groups']:
        rows = [sj[(i, group['variant'])] for i in ids if group['profile'] == 'all' or amap[i]['original_profile'] == group['profile']]
        assert len(rows) == group['actors']
        for metric, values in group['metrics'].items():
            valid = [r for r in rows if r['means'][metric] is not None and r['empirical'][metric] is not None]
            close(dict(observed_mean=float(np.mean([r['empirical'][metric] for r in valid])), simulated_mean=float(np.mean([r['means'][metric] for r in valid])), mean_absolute_actor_error=float(np.mean([abs(r['means'][metric]-r['empirical'][metric]) for r in valid]))), values, 'Simulation group')
    print('Recomputed all simulation means and empirical metrics.', flush=True)
    pred_groups, pred_contrasts, baseline_comparisons = [], [], []
    for profile in ('all', *PROFILES):
        for split in ('all', 'development', 'evaluation'):
            people = [i for i in ids if (profile == 'all' or amap[i]['original_profile'] == profile) and (split == 'all' or amap[i]['provenance']['split'] == split)]
            if not people:
                continue
            for v in variants:
                for metric in PRED_METRICS:
                    raw = np.array([pi[(i, v)][metric] for i in people])
                    delta = raw - [pi[(i, 'M0')][metric] for i in people]
                    pred_groups.append(dict(profile=profile, split=split, variant=v, metric=metric, absolute_mean=float(raw.mean()), **interval(delta, [profile, split, v, metric]), better=int(np.sum(delta < -1e-8)), worse=int(np.sum(delta > 1e-8))))
    for plus, minus in [('OH', 'H'), ('SOH', 'OH'), ('SH', 'H'), ('SO', 'O')]:
        for metric in PRED_METRICS:
            delta = [pi[(i, plus)][metric] - pi[(i, minus)][metric] for i in ids]
            pred_contrasts.append(dict(contrast=plus+'-'+minus, metric=metric, **interval(delta, [plus, minus, metric])))
    # S/O/H factorial averages are paired descriptive contrasts across candidates.
    mechanism_effects = []
    for mechanism in 'SOH':
        pairs = [(v, ''.join(x for x in v if x != mechanism) or 'M0') for v in variants if mechanism in v and v != 'M0']
        for metric in PRED_METRICS:
            delta = [np.mean([pi[(i, p)][metric]-pi[(i, m)][metric] for p, m in pairs]) for i in ids]
            mechanism_effects.append(dict(mechanism=mechanism, metric=metric, **interval(delta, [mechanism, metric])))
    for identity in ids:
        history = histories[identity]
        eligible = [r for r in history[:150] if r['choice_eligible'] and not r['timed_out']]
        counts = collections.Counter(r['choice'] for r in eligible)
        tests = [r for r in history[150:] if r['choice_eligible'] and not r['timed_out']]
        frequency = float(np.mean([-math.log((counts[r['choice']] + 1) / (len(eligible) + 6)) for r in tests]))
        baseline_comparisons.append(dict(participant=identity, profile=amap[identity]['original_profile'], eligible_test_choices=len(tests), uniform_nll=math.log(6), frequency_nll=frequency, M0_nll=pi[(identity,'M0')]['mean_choice_nll'], H_nll=pi[(identity,'H')]['mean_choice_nll'], OH_nll=pi[(identity,'OH')]['mean_choice_nll']))
    ranking, fidelity = [], []
    for metric in ('per_trial_joint_nll', 'mean_choice_nll'):
        for identity in ids:
            best = min(pi[(identity, v)][metric] for v in variants)
            winners = [v for v in variants if abs(pi[(identity, v)][metric]-best)<1e-8]
            ranking.extend(dict(participant=identity, profile=amap[identity]['original_profile'], metric=metric, winner=v, weight=1/len(winners)) for v in winners)
    for profile in ('all', *PROFILES):
        for v in variants:
            for metric in sj[(ids[0],v)]['means']:
                rows = [r for r in sim_individual if r['variant']==v and r['metric']==metric and (profile=='all' or r['profile']==profile)]
                x = [r['observed'] for r in rows]; y = [r['simulated'] for r in rows]
                fidelity.append(dict(profile=profile, variant=v, metric=metric, n=len(rows), observed_mean=float(np.mean(x)), simulated_mean=float(np.mean(y)), bias=float(np.mean(np.array(y)-x)), mae=float(np.mean([r['abs_error'] for r in rows])), rmse=float(np.sqrt(np.mean([(a-b)**2 for a,b in zip(x,y)]))), draw_interval_coverage=sum(r['observed_in_draw_interval'] for r in rows), **correlation(x,y)))
    gaps, paired_gaps = [], []
    dual = [i for i in ids if amap[i]['original_profile']=='Dual-regime']
    low = [i for i in ids if amap[i]['original_profile']=='Low-expression']
    def repeat_gap(v):
        return np.array([np.mean([sj[(i,v)]['draws'][k][SCORE] for i in dual])-np.mean([sj[(i,v)]['draws'][k][SCORE] for i in low]) for k in range(256)])
    for v in variants:
        draws = repeat_gap(v); se = float(draws.std(ddof=1)/16)
        triples=draws[:255].reshape(85,3).mean(axis=1)
        gaps.append(dict(variant=v, gap=float(draws.mean()), mc_se=se, mc_lo=float(draws.mean()-1.96*se), mc_hi=float(draws.mean()+1.96*se), fraction_empirical_gap=float(draws.mean()/2070), single_session_batch_reversal_count=int(np.sum(draws<0)), single_session_batches=256, three_session_batch_reversal_count=int(np.sum(triples<0)), three_session_batches=85))
        delta = draws-repeat_gap('M0')
        paired_gaps.append(dict(variant=v, minus_M0=float(delta.mean()), paired_mc_se=float(delta.std(ddof=1)/16)))
    confusion = {g:dict.fromkeys(variants,0.) for g in variants}
    recovery_parameters, recovery_rows = [], []
    for path in sorted((source/'recovery/jobs').glob('*.json')):
        job=read(path);assert job['manifest_sha256']==manifest['sha256'];r=job['result']
        best=min(c['prediction']['joint_nll'] for c in r['candidates'].values())
        assert r['winners']==[v for v,c in r['candidates'].items() if abs(c['prediction']['joint_nll']-best)<1e-8]
        for winner in r['winners']:
            confusion[r['generator']][winner]+=1/len(r['winners'])
        g=r['generator'];identity=r['participant'];truth=fits['train'][g]['actors'][identity]['parameters']
        for key,value in truth.items():
            recovered=r['candidates'][g]['parameters'][key]
            close(recovered-value,r['individual_parameter_errors'][key],'Parameter recovery')
            recovery_parameters.append(dict(participant=identity,generator=g,repeat=r['repeat'],parameter=key,true=value,recovered=recovered,error=recovered-value))
        recovery_rows.append(dict(participant=identity,generator=g,repeat=r['repeat'],winners=';'.join(r['winners'])))
    assert len(recovery_rows)==recovery['total_jobs']==256
    close(confusion,recovery['conditional_model_confusion'],'Model confusion')
    recovery_mechanisms=[]
    for mechanism in 'SOH':
        for present in (False,True):
            cases=[r for r in recovery_rows if (mechanism in r['generator'] and r['generator']!='M0')==present]
            positives=sum(np.mean([mechanism in w and w!='M0' for w in r['winners'].split(';')]) for r in cases)
            recovery_mechanisms.append(dict(mechanism=mechanism,true_present=present,cases=len(cases),selected_present=float(positives),selected_present_fraction=float(positives/len(cases))))
    parameter_summary=[]
    for key in sorted({r['parameter'] for r in recovery_parameters}):
        rows=[r for r in recovery_parameters if r['parameter']==key]
        parameter_summary.append(dict(parameter=key,n=len(rows),mean_error=float(np.mean([r['error'] for r in rows])),mae=float(np.mean([abs(r['error']) for r in rows])),rmse=float(np.sqrt(np.mean([r['error']**2 for r in rows]))),**correlation([r['true'] for r in rows],[r['recovered'] for r in rows])))
    state_groups=[]
    for profile in PROFILES:
        for v in ('O','OH','SOH'):
            for start in (1,51,101,151):
                rows=[r for r in attention if r['profile']==profile and r['variant']==v and start<=r['trial']<start+50]
                state_groups.append(dict(profile=profile,variant=v,start=start,end=start+49,state1_prior=float(np.mean([r['state1_prior'] for r in rows])),omission_probability=float(np.mean([r['omission_probability'] for r in rows]))))
    audit=dict(verified=True,source_directory=str(source),manifest_sha256=manifest['sha256'],export_files_checked=len(checksums),sealed_json_checked=sealed,server_verified_json_checked=len(verification['files_sha256']),local_fitted_objectives_replayed=total_replayed,local_heldout_predictions_replayed=480,local_simulation_packages_reaggregated=480,local_recovery_cases_reaggregated=256,maximum_reaggregation_or_replay_difference=maximum,server_numerical_replay={k:v for k,v in verification.items() if k not in ('files_sha256','sha256')},scope='Local hash/seal/code checks, replay of every fitted objective and real-data prediction, reaggregation of stored simulations/recovery. Full synthetic trajectory replay was performed on the server and is checksum-bound here; it is not repeated locally.',packages=manifest['implementation']['packages'])
    observed_blocks=[]
    for profile in ('all',*PROFILES):
        for start in (1,51,101,151):
            people=[i for i in ids if profile=='all' or amap[i]['original_profile']==profile]
            rows=[r for i in people for r in histories[i] if start<=r['index']<start+50]
            times=[r['response_ms'] for r in rows if not r['timed_out'] and r['response_ms'] is not None]
            person_times=[[r['response_ms'] for r in histories[i] if start<=r['index']<start+50 and not r['timed_out'] and r['response_ms'] is not None] for i in people]
            observed_blocks.append(dict(profile=profile,start=start,end=start+49,actors=len(people),trials=len(rows),omissions=sum(r['timed_out'] for r in rows),recorded_times=len(times),trial_weighted_mean_rt_ms=float(np.mean(times)),person_weighted_mean_rt_ms=float(np.mean([np.mean(t) for t in person_times if t]))))
    tables=dict(prediction_groups=pred_groups,prediction_contrasts=pred_contrasts,mechanism_effects=mechanism_effects,choice_baselines=baseline_comparisons,prediction_individual=prediction['individual'],prediction_blocks=prediction_blocks,winners=ranking,fidelity=fidelity,simulation_individual=sim_individual,profile_gaps=gaps,paired_gap_changes=paired_gaps,recovery_cases=recovery_rows,recovery_parameters=recovery_parameters,recovery_parameter_summary=parameter_summary,fit_diagnostics=fit_diagnostics,recovery_mechanisms=recovery_mechanisms,response_state_blocks=state_groups,observed_time_blocks=observed_blocks)
    for name,rows in tables.items():
        csv_write(output/'data'/f'{name}.csv',rows)
    data=dict(manifest_sha256=manifest['sha256'],configuration=manifest['configuration'],profile_counts=dict(collections.Counter(a['original_profile'] for a in actors)),split_counts=dict(collections.Counter(a['provenance']['split'] for a in actors)),observations=dict(trials=sum(len(h) for h in histories.values()),omissions=sum(r['timed_out'] for h in histories.values() for r in h),recorded_rt=sum(r['response_ms'] is not None for h in histories.values() for r in h),test_counts={k:sum(pi[(i,'M0')]['counts'][k] for i in ids) for k in pi[(ids[0],'M0')]['counts']}),confusion=confusion,population_full={v:fits['full'][v]['population'] for v in variants},bootstrap_notice='20,000 paired participant bootstrap resamples, fixed fitted parameters/population, percentile 95% intervals. These reflect descriptive cohort resampling, not a refitted population posterior or external validation.',simulation_interval_notice='256 draws per actor. 95% draw ranges describe new sessions conditional on fixed full-data fits, not parameter uncertainty. Gap error bars are Monte Carlo error for the fixed cohort only.',**tables)
    write(output/'audit/audit.json',audit)
    write(output/'data/analysis.json',data)
    print('Audit and analysis complete.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=Path('mab-dynamic-received/mab-dynamic-results'));parser.add_argument('--output',type=Path,default=Path('reports/mab-dynamic'))
    args=parser.parse_args();analyze(args.source,args.output)
