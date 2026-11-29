#!/usr/bin/env python3
"""Extract and replay one existing matched content example; no new study."""
import argparse
import csv
import json
from pathlib import Path

import analyze_switching_content_report as audit


def extract(source,out):
    source=source.absolute();out.mkdir(parents=True,exist_ok=True)
    audit.initialize(source);p=audit.P
    manifest=audit.checked(audit.read(source/'manifest.json'))
    listed=dict(line.split('  ',1)[::-1] for line in (source/'SHA256SUMS').read_text().splitlines())
    assert all(audit.sha(source/name)==digest for name,digest in listed.items())
    inventory=[];selected=[]
    for path in sorted((source/'jobs').glob('*.json.gz')):
        job=audit.checked(audit.read_gz(path))
        baseline=next(b for b in job['baselines'] if (b['task'],b['actor_variant'])==('MAB','H'))
        for a in job['anchors']:
            if (a['task'],a['actor_variant'],a['delivered'])!=('MAB','H',True):continue
            e={r['content']:r for r in a['effects'] if r['style']=='socratic' and r['strength']==.5}
            t,g=e['individual_targeted'],e['task_aware'];previous=baseline['trials'][a['index']-2][1]
            pair=[c['option_id'] for c in a['common_candidates']['socratic']['comparisons']]
            row=dict(participant=job['participant'],repeat=job['repeat'],index=a['index'],
                     focus_selected=a['focus_selection']['applicable'],previous_in_pair=previous in pair,
                     generic_switches=g['immediate_choice']!=previous,targeted_retains=t['immediate_choice']==previous,
                     extra_expected_points=t['expected_immediate_gain']-g['expected_immediate_gain'],
                     extra_final_points=t['final_primary']-g['final_primary'],
                     final_points_above_A=t['final_primary']-a['A_final_primary'])
            qualifies=all(row[k] for k in ('focus_selected','previous_in_pair','generic_switches','targeted_retains')) and all(row[k]>1e-10 for k in ('extra_expected_points','extra_final_points','final_points_above_A'))
            row['illustration_criteria_met']=qualifies;inventory.append(row)
            if qualifies:selected.append((path,job,a))
    assert len(selected)==1,'Illustration rule should identify exactly one recorded case'
    path,job,anchor=selected[0]
    assert (job['participant'],job['repeat'],anchor['index'])==('reconstructed_E011',1,80)
    print('Selected recorded E011 / repetition index 1 / H / choice 80 / strength 0.5',flush=True)
    package_replay=audit.replay_case(path)['audit']
    actor_spec=next(x for x in audit.read(source/'participants.json') if x['id']==job['participant'])
    actor=p.make_actor(source,manifest,actor_spec,1,'MAB','H')
    for _ in range(79):actor.evaluation();actor.step()
    ev,snapshot,candidates=p.public_session(actor,'MAB',manifest['created_at_utc'])
    assert ev==anchor['evaluation'] and candidates==anchor['common_candidates']
    assert snapshot['graph_argumentation']==anchor['graph'],'Selected native graph replay differs'
    assert snapshot['participant']==anchor['public_participant']
    baseline=next(b for b in job['baselines'] if (b['task'],b['actor_variant'])==('MAB','H'))
    rows={r['content']:r for r in anchor['effects'] if r['style']=='socratic' and r['strength']==.5}
    pre=baseline['trials'][:79]
    trajectories={'A':baseline['trials']}
    for label,row in rows.items():trajectories[label]=pre+anchor['branches'][row['branch_id']]['suffix']
    divergences=[(g[:3],t[:3]) for g,t in zip(trajectories['task_aware'],trajectories['individual_targeted']) if g[1:3]!=t[1:3]]
    assert len(divergences)==1
    observations=audit.read(source/'inputs/observations.json')['MAB'][job['participant']]
    historical=p.response.summary(observations[:150]);recent=p.response.summary(actor.history[-24:])
    assert historical==anchor['focus_selection']['historical_prefix'] and recent==anchor['focus_selection']['recent_public_prefix']
    p0=actor.state.predict(80)['choices']
    shared=dict(prompt_count=1,choice=80,score_before=ev['score'],previous_choice=actor.history[-1]['choice'],
                previous_reward=actor.history[-1]['outcome'],style='socratic',actor='H',processing_strength=.5,
                receptiveness=.6,comparison_pair=[x['option_id'] for x in candidates['socratic']['comparisons']],
                choice_draw=p.response.uniform(actor.seed,'dynamic-choice',80))
    summary=audit.read(source/'summary.json')
    context=next(r for r in summary['individual'] if (r['participant'],r['task'],r['actor_variant'],r['style'],r['strength'],r['contrast'],r['metric'])==
                 (job['participant'],'MAB','H','socratic',.5,'individual_targeted-task_aware','final_primary'))
    data=dict(manifest_sha256=manifest['sha256'],source_package=str(path.relative_to(source)),
              source_package_sha256=audit.sha(path),source_package_seal=job['sha256'],participant='E011',profile=job['profile'],
              repetition_index=1,repetition_number=2,shared=shared,human_summary_first150=historical,
              human_summary_full=p.response.summary(observations),human_recorded_final_score=observations[-1]['score_after'],
              current_public_summary=recent,comparisons=candidates['socratic']['comparisons'],
              native_question=candidates['socratic']['messages'][0],effects=rows,
              baseline_expected_points=actor.expected_gain(p0),baseline_probabilities=p0.tolist()[0],
              baseline_final=anchor['A_final_primary'],baseline_immediate_gain=anchor['A_immediate_gain'],
              baseline_immediate_choice=baseline['trials'][79][1],
              choices=list(p.response.ARMS),trajectories=trajectories,divergent_choices_and_outcomes=divergences,
              individual_all_anchors_context=context,
              selection=dict(post_hoc=True,delivered_H_partial_states=len(inventory),
                             targeted_selected=sum(r['focus_selected'] for r in inventory),
                             positive_final_extra=sum(r['extra_final_points']>1e-10 for r in inventory),
                             cases_meeting_all_illustration_criteria=len(selected),
                             rule='Existing primary-H Socratic strength-0.5 state: selected focus, previous option in accepted pair, generic switches, targeted retains, positive expected and final gain over generic, and final gain over A. This is an explanatory selection, not an efficacy analysis.'),
              verification=dict(source_files_checked=len(listed),native_graph_rebuilt=True,native_candidates_identical=True,
                                focus_evidence_recomputed=True,package_numeric_replay=package_replay),
              graph=anchor['graph'])
    (out/'case.json').write_text(json.dumps(data,indent=2)+'\n')
    with (out/'search_inventory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(inventory[0]));w.writeheader();w.writerows(inventory)
    with (out/'trajectories.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['branch','choice_index','choice','reward','cumulative_score'])
        for label,trajectory in trajectories.items():
            score=0
            for i,choice,reward,rt in trajectory:
                score+=reward;w.writerow([label,i,choice,reward,score])
    # Human observations identify the tendency; simulated observations trigger its current use.
    (out/'behavioural_evidence.json').write_text(json.dumps(dict(human_first150=observations[:150],current_simulated_last24=actor.history[-24:]),indent=2)+'\n')
    print(json.dumps(data['verification'],indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=Path('switching-content-received/switching-content-results'))
    ap.add_argument('--output',type=Path,default=Path('reports/switching-single-case/data'));args=ap.parse_args();extract(args.source,args.output)
