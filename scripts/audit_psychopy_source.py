#!/usr/bin/env python3
"""Inspect supplied task AST; never import or run the PsychoPy experiment."""
import argparse
import ast
import copy
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from socratic_prototype.empirical.xlsx import Workbook
from socratic_prototype.tasks import mab, tbs
from socratic_prototype.tasks.mab_execution import INITIAL
from socratic_prototype.tasks.tbs_execution import Environment as TBSEnvironment


def check(ok,message):
    if not ok:raise ValueError(message)


def value(node,names=None):
    """Evaluate only arithmetic/data expressions needed for the source contract."""
    names=names or {}
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node,ast.Name):return names[node.id]
    if isinstance(node,ast.List):return [value(n,names) for n in node.elts]
    if isinstance(node,ast.Subscript):return value(node.value,names)[value(node.slice,names)]
    if isinstance(node,ast.BinOp):
        a,b=value(node.left,names),value(node.right,names)
        if isinstance(node.op,ast.Div):return a/b
        if isinstance(node.op,ast.Add):return a+b
        if isinstance(node.op,ast.Sub):return a-b
        if isinstance(node.op,ast.Mult):return a*b
    if isinstance(node,ast.Compare) and len(node.ops)==1:
        a,b=value(node.left,names),value(node.comparators[0],names);op=node.ops[0]
        if isinstance(op,ast.Lt):return a<b
        if isinstance(op,ast.Eq):return a==b
        if isinstance(op,ast.In):return a in b
    if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And):return all(value(n,names) for n in node.values)
    if isinstance(node,ast.IfExp):return value(node.body if value(node.test,names) else node.orelse,names)
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='random.random' and not node.args:return names['win_uniform']
    raise ValueError('Unsupported expression in source audit: '+ast.dump(node))


def assignments(function,name):
    return [n for n in ast.walk(function) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]


def named_function(tree,name):
    found=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
    check(len(found)==1,'Expected one function '+name);return found[0]


def main(source_path,output):
    source_path=Path(source_path).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    content=source_path.read_bytes();text=content.decode('utf-8');tree=ast.parse(text,filename=str(source_path))
    task1=named_function(tree,'task_1');task2=named_function(tree,'task_2');jumps=named_function(task1,'apply_abrupt_changes')
    source_arms=ast.literal_eval(assignments(task1,'arm_properties')[0].value)
    for i,arm in enumerate(mab.ARMS):
        check(source_arms[arm]['probabilities']==INITIAL[i],'MAB initial probabilities differ: '+arm)
        check(source_arms[arm]['outcomes']==([100,0,-100] if arm.startswith('blue') else [200,0,-200]),'MAB outcome amounts differ')
    stage_calls=[n for n in ast.walk(task1) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run_stage']
    stages=[tuple(ast.literal_eval(a) for a in n.args) for n in stage_calls]
    check(stages==[(1,50),(2,150)] and sum(n for _,n in stages)==mab.PROTOCOLS['full'],'MAB stages differ')
    chances=assignments(jumps,'jump_chance')[0]
    check(value(chances.value,{'color_group':'blue'})==1/16 and value(chances.value,{'color_group':'red'})==1/4,'MAB jump chances differ')
    swap=next(n for n in ast.walk(jumps) if isinstance(n,ast.Assign) and isinstance(n.value,ast.List))
    check(value(swap.value,{'p':[.7,.2,.1]})==[.2,.7,.1],'MAB swap differs')
    stage=named_function(task1,'run_stage');loop=next(n for n in stage.body if isinstance(n,ast.For))
    check(isinstance(loop.body[0],ast.If) and ast.unparse(loop.body[0].test)=='stage == 2','MAB change stage differs')
    check(ast.unparse(loop.body[0].body[0])=='apply_abrupt_changes()' and ast.unparse(loop.body[1])=='run_trial(trial_number, stage)','MAB change order differs')
    runtrial=named_function(task1,'run_trial');timeout=next(n for n in runtrial.body if isinstance(n,ast.If) and ast.unparse(n.test)=='not response_made')
    penalties=[n for n in timeout.body if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id=='total_score']
    check(len(penalties)==1 and isinstance(penalties[0].op,ast.Sub) and ast.literal_eval(penalties[0].value)==200,'MAB timeout score differs')
    source_options=ast.literal_eval(assignments(task2,'options')[0].value)
    expected=[[ [p[side]['amount'],p[side]['prob']/100] for side in ('safe','risky')] for p in source_options]
    targets=ast.literal_eval(assignments(task2,'targets')[0].value);multipliers=ast.literal_eval(assignments(task2,'multipliers')[0].value)
    check(expected==tbs.RULES['options'] and targets==tbs.RULES['targets'] and multipliers==tbs.RULES['multipliers'],'TBS task constants differ')
    block=next(n for n in task2.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='block')
    trials=next(n for n in block.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='trial')
    check(ast.unparse(block.iter)=='range(24)' and ast.unparse(trials.iter)=='range(8)','TBS protocol differs')
    target_draw=assignments(task2,'current_target')[0];pair_draw=assignments(task2,'option_set')[0]
    check(ast.unparse(target_draw.value)=='random.choice(targets)' and target_draw in block.body,'Target sampling differs')
    check(ast.unparse(pair_draw.value)=='random.choice(options)' and pair_draw in trials.body,'Pair sampling differs')
    check(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('remove','pop','shuffle') for n in ast.walk(trials)),'Pair list mutation requires review')
    chosen=assignments(task2,'chosen_option_key');check(len(chosen)==2,'Unexpected chosen-option assignments')
    check(ast.literal_eval(chosen[0].value)=='no_response','Unexpected no-response label')
    check(value(chosen[1].value,{'response':['1']})=='safe' and value(chosen[1].value,{'response':['9']})=='risky','Choice mapping differs')
    response_branch=next(n for n in trials.body if isinstance(n,ast.If) and ast.unparse(n.test)=='response')
    check(chosen[1] in response_branch.body,'Choice assignment depends on unexpected guard')
    win_assign=next(n for n in response_branch.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='is_win' for t in n.targets))
    check(ast.unparse(win_assign.value)=="random.random() < chosen_option['prob'] / 100",'Win draw differs')
    gain_if=next(n for n in trials.body if isinstance(n,ast.If) and ast.unparse(n.test)=='is_win')
    gain_update=gain_if.body[0]
    check(isinstance(gain_update,ast.AugAssign) and ast.unparse(gain_update.target)=='current_points' and isinstance(gain_update.op,ast.Add),'Gain update differs')
    check(ast.unparse(gain_update.value)=="chosen_option['amount']",'Gain magnitude differs')
    final_if=next(n for n in block.body if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp))
    check(ast.unparse(final_if.test)=='trial == 7 and is_win','Final multiplier condition differs')
    update=final_if.body[0];check(isinstance(update,ast.AugAssign) and isinstance(update.op,ast.Mult) and ast.unparse(update.target)=='current_points' and ast.unparse(update.value)=='block_multiplier','Multiplier update differs')
    csv_with=next(n for n in trials.body if isinstance(n,ast.With))
    writer=next(n for n in ast.walk(csv_with) if isinstance(n,ast.Call) and ast.unparse(n.func)=='writer.writerow')
    columns=writer.args[0].elts
    check(ast.unparse(columns[3])=='chosen_option_key' and ast.unparse(columns[5])=='current_points','TBS CSV choice/points differ')
    check(csv_with.lineno>gain_if.lineno and csv_with.lineno<final_if.lineno,'TBS logging/multiplier order differs')
    seed_calls=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('seed','setstate','set_state')]
    check(not seed_calls,'Source has explicit RNG setup requiring separate review')
    # Boundary checks interpret only the whitelisted arithmetic AST above.
    controlled=0
    for pair_index,pair in enumerate(source_options):
        for target_index,(target,multiplier) in enumerate(zip(targets,multipliers)):
            for index,points in ((1,0),(4,0),(4,500),(4,1000),(8,0),(8,500),(8,1000)):
                for action in ('safe','risky','NO_RESPONSE'):
                    probability=pair[action]['prob']/100 if action!='NO_RESPONSE' else 0
                    uniforms=[0.,max(0,probability-1e-12),probability,min(1-1e-12,probability+1e-12),1-1e-12] if action!='NO_RESPONSE' else [0.,1-1e-12]
                    for u in uniforms:
                        win=False if action=='NO_RESPONSE' else value(win_assign.value,{'chosen_option':pair[action],'win_uniform':u})
                        gain=value(gain_update.value,{'chosen_option':pair[action]}) if win else 0
                        raw=points+gain;adjusted=raw*multiplier if value(final_if.test,{'trial':index-1,'is_win':win}) else raw
                        def random_source(seed,channel,*keys):
                            return (pair_index+.5)/8 if channel=='pair' else (target_index+.5)/4 if channel=='target' else u
                        env=TBSEnvironment('full','source-boundaries',random_source);env.points=points
                        ev=env.evaluation('source-boundaries',index);fb=env.outcome(ev,action)
                        check(ev['points']==points and ev['target']==target and ev['multiplier']==multiplier,'TBS state mismatch')
                        check(fb['outcome']==gain and fb['points_after']==raw,'TBS controlled gain mismatch')
                        if index==8:check(env.blocks[-1]['score']==adjusted and env.blocks[-1]['attained']==(adjusted>=target),'TBS multiplier/attainment mismatch')
                        controlled+=1
    historical=json.loads((output/'source_recheck.json').read_text())
    check(historical['tasks']['TBS']['unknown_choices']==138,'Unexpected unknown-choice source count')
    data=json.loads((Path(__file__).resolve().parents[1]/'socratic_prototype/data/empirical_20261105_v2/observations.json').read_text())
    unknown=[r for rs in data['TBS'].values() for r in rs if r['choice'] is None]
    check(len(unknown)==138 and all(not r['timed_out'] and r['outcome']==0 for r in unknown),'Missing-choice classification differs')
    provenance=output/'provenance';provenance.mkdir(exist_ok=True)
    snapshot=provenance/'PsychoPy_MAB_TBS_supplied_20261122.py';snapshot.write_bytes(content)
    result=dict(verified=True,reviewed_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=hashlib.sha256(content).hexdigest(),source_lines=len(text.splitlines()),
        source_snapshot=str(snapshot.relative_to(output)),source_was_not_imported_or_executed=True,
        scope='AST/literal inspection plus restricted interpretation of arithmetic expressions; no PsychoPy, windows, parallel port, file-writing task code, or experiment run.',
        tbs=dict(design_pairs_matched=8,targets_and_multipliers_matched=True,pair_sampling='random.choice(options) once per trial; fixed list, with replacement; uniform prior 1/8 under normal Python random.choice semantics',
            pair_sampling_line=pair_draw.lineno,target_sampling_line=target_draw.lineno,win_rule_line=win_assign.lineno,
            gain_update_line=gain_update.lineno,csv_logging_line=writer.lineno,multiplier_condition_line=final_if.lineno,
            csv_points_are_pre_multiplier=True,multiplier_only_after_final_trial_win=True,controlled_arithmetic_cases_passed=controlled,
            logger_choice_values=['no_response','safe','risky'],historical_unknown_choice_trials=138,historical_unknown_choices_all_no_gain=True,
            missing_choice_logging_explained=False,
            missing_choice_finding='This supplied version assigns and logs safe/risky for both winning and losing responses. It has no N/A/missing-choice branch. The 138 historical lost-choice records require data-collection-version/raw-log/import provenance; this file does not establish their missingness mechanism.'),
        mab=dict(initial_probabilities_and_outcomes_matched=True,stages=stages,blue_jump_probability=1/16,red_jump_probability=1/4,
            jump_before_volatile_choice=True,swap='positive and neutral probabilities; negative unchanged',timeout_penalty=-200,
            source_key_mapping={a:p['key'] for a,p in source_arms.items()},current_key_mapping=mab.KEYS,
            key_mapping_differences={a:dict(source=source_arms[a]['key'],current=mab.KEYS[a]) for a in mab.ARMS if source_arms[a]['key']!=mab.KEYS[a]},
            key_difference_scope='Presentation/keyboard mapping differs for three arms. Synthetic runs and imported histories use canonical arm IDs; this does not explain the numerical score discrepancy.'),
        rng=dict(explicit_seed_calls=seed_calls,states_or_realised_pairs_logged=False,
            inference='No explicit seed or RNG-state logging is present in this supplied file. Historical realised sequences cannot be regenerated from this source alone.'),
        limitations=['The supplied text has no recorded collection-version identifier; source agreement does not certify that this exact version generated every historical CSV.',
                     'Missing-choice provenance remains unresolved and must be reflected in latent-choice modeling/sensitivity analysis.',
                     'Distributional task-rule agreement does not validate autonomous actor behaviour, language response, physical timing or EEG triggers.'])
    (output/'source_contract_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copy2(Path(__file__),provenance/Path(__file__).name)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();main(a.source,a.output_dir)
