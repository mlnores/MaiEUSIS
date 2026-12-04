"""Repository Markdown and offline HTML tables for task-separated effects."""
import html
import json
import report_data as data

LABELS={'A':'Unassisted','C':'Generic direct','D':'Generic Socratic','E':'Personalised direct proactive','F':'Personalised Socratic proactive'}


def number(x,metric,signed=False):
    digits=3 if metric=='TBS' else 1
    return format(x,('+' if signed else '')+'.'+str(digits)+'f')


def estimate(row,metric):
    return number(row['mean'],metric,True)+' ['+number(row['ci95'][0],metric,True)+', '+number(row['ci95'][1],metric,True)+']'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |',
                      *('| '+' | '.join(map(str,row))+' |' for row in rows)])


def markdown(report):
    lines=['# Paired MAB reward and TBS attainment','',
        '4 December 2026. The same 60 reconstructed participants, six paired repetitions per condition.', '',
        '**The required simulations are complete.** This report joins compatible verified results: '
        'the retained MAB pilot and the latest proactive TBS run using the current contextual observer. '
        'No new simulation or participant/assistant refit was performed. MAB reward and TBS attainment '
        'remain separate primary outcomes; there is no pooled performance score.','',
        'Direct C and E improve overall MAB reward over A in this simulation. Personalised proactive E '
        'also improves TBS attainment over A. Overall Socratic D/F gains over A remain uncertain. '
        'E versus C is inconclusive in MAB and positive in TBS. These are conditional synthetic effects, '
        'not measured human intervention efficacy.','',
        '## Conditions and retained configuration','',
        table(['Condition','Support'],[(c,LABELS[c]) for c in data.CONDITIONS]),'',
        'MAB uses the moderate known-score participant generator and the combined behavioural observer. '
        'TBS uses the retained state_ridge10 participant and the current contextual observer. C/D receive '
        'ten scheduled prompts. E/F evaluate risk proactively using task-specific criteria, with a common '
        'ten-prompt cap and ten-trial spacing. Uptake is 0.6, strength 0.5, own-evidence half-life 20, '
        'and direct instruction share 0.5. Actual prompt counts and probability movement differ across '
        'conditions; nominal strength is not an equal-dose guarantee.','',
        'Both sources use the same participant order, six repetitions, random-stream namespace, actor/task '
        'runtime and byte-identical actor, participant, historical-prefix and observer input files. '
        'MAB and TBS use task-specific streams within that common namespace. Each condition resets its '
        'session state; cross-condition or cross-task fatigue/carryover was not simulated.','',
        'The older MAB source also contains TBS sessions with scheduled E/F. Those are historical '
        'sensitivities only. The main TBS comparison uses the later verified proactive E/F sessions.','',
        '## Overall paired primary effects','',
        'Each effect is the six-repeat mean difference within a person, then the mean across people. '
        'Intervals are exploratory unadjusted 95% person-bootstrap intervals. Positive values favour '
        'the left condition. Improved/worsened/tied refers to people, not simulation trials.','']
    for metric,title,unit in (('MAB','MAB total reward','reward points per 200-trial session'),('TBS','TBS target attainment','percentage points across 24 blocks per 192-trial session')):
        lines += ['### '+title,'',unit+'.','',table(['Contrast','Mean effect [95% interval]','Improved / worsened / tied'],
            [(r['contrast'],estimate(r,metric),f"{r['improved']} / {r['worsened']} / {r['tied']}") for r in report['effects'] if r['metric']==metric and r['profile']=='all']), '']
    lines += ['## Condition means overall and by profile','',
              'TBS entries are attained-target percentages, not relative percentage changes. MAB entries are final reward points.','']
    for metric,title in (('MAB','MAB reward points'),('TBS','TBS attained targets percent')):
        rows=[]
        for profile,n in report['cohort_sizes'].items():
            cells=[next(r for r in report['absolute'] if r['profile']==profile and r['metric']==metric and r['condition']==c) for c in data.CONDITIONS]
            rows.append([profile,n,*[number(r['mean'],metric) for r in cells]])
        lines += ['### '+title,'',table(['Profile','n',*data.CONDITIONS],rows),'']
    lines += ['## Paired effects versus A by profile','',
              'These are the original empirical reporting labels. They never enter a delivery gate. '
              'The groups contain 20 MAB-specialised, 23 TBS-specialised, 10 Dual-regime and seven '
              'Low-expression people. A significant-looking interval in one group and a wide interval '
              'in another does not itself establish that the groups respond differently.','']
    for metric,title in (('MAB','MAB reward points'),('TBS','TBS attainment percentage points')):
        lines += ['### '+title,'',table(['Profile','Condition minus A','Effect [95% interval]','Improved / worsened / tied'],
            [(r['profile'],r['contrast'],estimate(r,metric),f"{r['improved']} / {r['worsened']} / {r['tied']}")
             for r in report['effects'] if r['metric']==metric and r['profile']!='all' and r['contrast'] in ('C-A','D-A','E-A','F-A')]),'']
    lines += ['## Reading the profile results','',
              'MAB personalised direct E has positive unadjusted intervals versus A for the '
              'MAB-specialised and Dual-regime groups. Generic direct C has a positive interval '
              'in the TBS-specialised group. This does not establish a between-profile difference: '
              'the direct interaction comparisons are a separate exploratory analysis.','',
              'TBS proactive E has positive unadjusted intervals versus A in all four profiles, '
              'with point gains from about 0.417 to 0.694 percentage points. E beyond generic C '
              'is clearest for the MAB-specialised and Dual-regime groups.','',
              'The seven-person Low-expression group illustrates why the endpoints and profiles '
              'must stay visible. In MAB, generic Socratic D gains about 123.8 reward points over A, '
              'while personal Socratic F is about 173.8 points below D. In TBS, personal Socratic F '
              'gains about 0.397 attainment percentage points over A and 0.496 over D. These are '
              'exploratory subgroup signals with small samples and multiple comparisons; they '
              'do not justify choosing a policy for a person from their profile label alone.','',
              '## Personalisation and style by profile','',
              'E-C and F-D compare the full personalised policy with generic support of the same style, '
              'including changed timing/dose. C-D and E-F compare direct with Socratic support. '
              'Offline matched-clock controls below address a different, narrower question.','']
    for metric,title in (('MAB','MAB reward points'),('TBS','TBS attainment percentage points')):
        lines += ['### '+title,'',table(['Profile','Contrast','Effect [95% interval]','Improved / worsened / tied'],
            [(r['profile'],r['contrast'],estimate(r,metric),f"{r['improved']} / {r['worsened']} / {r['tied']}")
             for r in report['effects'] if r['metric']==metric and r['profile']!='all' and r['contrast'] in ('E-C','F-D','C-D','E-F')]),'']
    lines += ['## Prompt exposure and matched-clock controls','',
              table(['Task','Condition','Mean prompts','Summed processing strength','Summed probability TV'],
                    [(r['task'],r['condition'],f"{r['prompts']['mean']:.3f}",f"{r['sum_strength']['mean']:.3f}",f"{r['sum_tv']['mean']:.3f}") for r in report['exposure'] if r['profile']=='all']),'',
              'Yokes use researcher-assigned clocks from a completed paired arm; they are offline '
              'diagnostics, not online policies with future timing information. For TBS, personal '
              'yokes preserve target-gap focus. Direct/Socratic differences depend on the authored '
              'instruction-following rule; equal nominal strength does not equalise actual choice movement.','',
              table(['Task','Offline contrast','Effect [95% interval]'],
                    [(r['task'],r['contrast'],estimate(r,r['task'])) for r in report['diagnostics'] if r['profile']=='all']),'',
              'Ignored E/F reproduce A exactly. Misdirected support is a reversed-signal sensitivity, '
              'not an estimate of actual human misunderstanding. All profiles and controls remain '
              'available in the machine-readable results and HTML profile selector.','',
              '## TBS raw score secondary outcome','',
              'Raw TBS points are reported separately from attainment. They do not replace the target '
              'endpoint or enter a cross-task composite.','',
              table(['Profile','Contrast','Mean points [95% interval]'],
                    [(r['profile'],r['contrast'],estimate(r,'TBS_score')) for r in report['effects'] if r['metric']=='TBS_score' and r['contrast'] in ('C-A','D-A','E-A','F-A','E-C','F-D')]),'',
              '## TBS observer and scheduling sensitivities','',
              'The current observer is the retained primary configuration. Challenger minus current '
              'shows no overall support upgrade. Scheduled minus proactive compares the older fixed '
              'TBS E/F policy with the newer retained policy under the same people, actors and seed '
              'worlds. This is a whole timing/focus-selection policy difference, not timing alone.','',
              table(['Profile','Sensitivity','Attainment effect pp [95% interval]'],
                    [(r['profile'],r['contrast'],estimate(r,'TBS')) for r in report['sensitivities']]),'',
              '## Profile interactions and individual effects','',
              'The HTML appendix and results.json contain all ten paired contrasts for every profile, '
              'all 60 individual mean effects, and 96 direct comparisons between profile-specific '
              'paired effects for the eight main contrasts. Profile interaction intervals use '
              'independent within-profile resamples and are post-hoc, exploratory and unadjusted '
              'for multiple comparisons. Small groups limit precision.','',
              'Direction-only joint tables describe whether the same person improves, ties or worsens '
              'in each task. They are descriptive counts, not a pooled efficacy endpoint.','',
              '## Interpretation and reproducibility','',
              'Known empirical outcomes informed participant reconstruction, including the moderate '
              'MAB score calibration. The assistance response assumptions are authored: no human '
              'trust/comprehension effect, additional reading time or deadline cost was estimated. '
              'The intervals condition on fitted participants and omit fitting, response and '
              'model-selection uncertainty. This is internal simulation on an examined cohort and '
              'seed namespace, not independent human validation.','',
              'The report regenerates 20,000 percentile bootstrap resamples with seed 20261204 '
              '(profile offsets are recorded in results.json), sharing each cohort’s person indices '
              'across tasks without mixing their numerical outcomes. Means reproduce all 120 '
              'available source group contrasts. Intervals can differ slightly from an earlier '
              'study’s published values because its bootstrap seed differed. TBS target counts and '
              'raw tenth-points remain integer until after within-person differencing, preserving ties.','',
              table(['Selected endpoint','Verified source','Numerically replayed jobs','Source files checked'],
                    [(r['task'],r['path'],r['replayed_jobs'],r['verified_files']) for r in report['sources']]),'',
              'The derived report contains results.json, REPORT.md, report.html, EXTRACTED.json.gz '
              'and DERIVATION.json with source, code and output hashes. Sources were read only; '
              'no participant, predictor, protocol, frozen result or support bundle was changed.','']
    return '\n'.join(lines)


def html_report(report):
    payload=json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',chr(92)+'u003c')
    options=''.join('<option value="'+html.escape(k)+'">'+html.escape(k)+' · n='+str(n)+'</option>' for k,n in report['cohort_sizes'].items())
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paired MAB reward and TBS attainment</title><style>
:root{font-family:system-ui,-apple-system,sans-serif;color:#142838;background:#f3f6f7;font-size:15px}body{max-width:1180px;margin:auto;padding:28px}h1{font-size:2rem;margin-bottom:8px}h2{font-size:1.35rem}h3{font-size:1.05rem}p{line-height:1.6;max-width:1000px}header,.card{background:white;border:1px solid #dce5e9;border-radius:12px;padding:24px;margin-bottom:20px}.muted{color:#526775}.notice{border-left:4px solid #287b79;padding-left:16px}.controls{display:flex;gap:22px;align-items:end;flex-wrap:wrap;position:sticky;top:0;background:#f3f6f7;padding:12px 0;z-index:2}label{display:flex;flex-direction:column;gap:6px;font-weight:600}select,input{font:inherit;padding:9px;border:1px solid #aebfc8;border-radius:5px;background:white}table{border-collapse:collapse;width:100%;font-size:.92rem}th,td{text-align:right;border-bottom:1px solid #e0e7eb;padding:10px 8px;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf3f5}caption{text-align:left;font-weight:600;padding:10px 0}.scroll{overflow-x:auto}.pos{color:#17634f}.neg{color:#9e3b35}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.grid .card{min-width:0}details{margin:18px 0}summary{cursor:pointer;font-weight:650}footer{font-size:.86rem;color:#526775;padding:16px 0}@media(max-width:900px){.grid{grid-template-columns:1fr}body{padding:14px}}@media print{body{max-width:none;padding:0;background:white}.controls{position:static}.card,header{break-inside:avoid}.grid{display:block}details{display:block}}
</style></head><body><header><p class="muted">4 December 2026 · 60 people · six paired repetitions · verified source runs</p>
<h1>Paired MAB reward and TBS attainment</h1><p class="notice"><strong>The simulations are complete.</strong> Direct support has positive overall effects under the retained response assumptions. Socratic gains over A remain uncertain. Keep the two task endpoints separate; these are synthetic effects, not measured human efficacy.</p>
<p>MAB: moderate score participant and combined observer. TBS: retained participant and current contextual observer, with proactive E/F. No new simulation or refitting was needed for this report.</p>
<p><strong>A</strong> unassisted · <strong>C</strong> generic direct · <strong>D</strong> generic Socratic · <strong>E</strong> personalised direct proactive · <strong>F</strong> personalised Socratic proactive</p></header>
<div class="controls"><label>Profile<select id="profile">'''+options+'''</select></label><label>Comparisons<select id="mode"><option value="all">All ten paired contrasts</option><option value="baseline">C/D/E/F versus A</option><option value="personal">Personalisation and style</option></select></label></div>
<main><div id="panels" class="grid"></div><section class="card"><h2>Matched-clock and response controls</h2><p class="muted">Positive values favour the left condition. Offline clocks do not constitute an online policy. Ignored and reversed-signal sensitivities are separate from primary support.</p><div id="diagnostics" class="scroll"></div></section>
<section class="card"><h2>TBS raw score secondary outcome</h2><p class="muted">Points are secondary here. The primary TBS endpoint remains attained targets.</p><div id="secondary" class="scroll"></div></section>
<section class="card"><h2>TBS observer and historical scheduling sensitivities</h2><p class="muted">Challenger minus current; historical scheduled policy minus retained proactive policy. The main comparison always uses current proactive TBS E/F.</p><div id="sensitivities" class="scroll"></div></section>
<section class="card"><h2>Individual paired effects</h2><p class="muted">Six-repeat person means versus A. Task units stay separate.</p><label>Find participant<input id="search" type="search" placeholder="E004"></label><div id="individual" class="scroll"></div></section>
<section class="card"><details><summary>Exploratory profile interactions</summary><p class="muted">Differences between paired effects in two profiles, within each task. All96 intervals are unadjusted post-hoc comparisons. A difference in significance alone is not an interaction.</p><div id="interactions" class="scroll"></div></details><details><summary>Joint directions without pooling task outcomes</summary><p class="muted">Rows are MAB reward; columns are TBS attainment. These counts do not define a combined efficacy endpoint.</p><div id="joint"></div></details></section>
<section class="card"><h2>Method and source checks</h2><p>Each condition is a full independent session in the same paired seed world. Average six repeats within people, then bootstrap people 20,000 times. Intervals are exploratory unadjusted 95% percentile intervals. Common report resamples can yield slightly different interval endpoints from older source reports; all available source paired means are reproduced.</p><p>The sources have the same cohort, actor/task runtime, response settings and byte-identical participant, private actor, public-prefix and observer input files. TBS A/C/D match across both studies and observers in all 1,080 paired worlds. Profile labels are reporting metadata, not delivery features.</p><p>These are reconstructed participants and authored uptake/processing assumptions. No human trust/comprehension effect, additional reading/deadline cost or fitting uncertainty is estimated. No cross-task or cross-condition carryover is simulated. Primary E-C/F-D include changed timing and dose; same-clock controls address narrower questions.</p><p><a href="REPORT.md">Complete text tables and methods</a> · <a href="results.json">Machine-readable results</a> · <a href="DERIVATION.json">Derivation and source hashes</a></p></section></main>
<footer>Local offline report. MAB reward points and TBS attainment percentage points are never averaged, subtracted across tasks or placed on a common outcome scale.</footer>
<script id="report-data" type="application/json">'''+payload+'''</script><script>
const R=JSON.parse(document.getElementById('report-data').textContent);
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const fmt=(x,m,sign=false)=>(sign&&x>0?'+':'')+x.toFixed(m==='TBS'?3:1);
const est=(r,m)=>fmt(r.mean,m,true)+' ['+fmt(r.ci95[0],m,true)+', '+fmt(r.ci95[1],m,true)+']';
const table=(heads,rows)=>'<table><thead><tr>'+heads.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+esc(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const active=()=>{let mode=document.getElementById('mode').value;return mode==='baseline'?['C-A','D-A','E-A','F-A']:mode==='personal'?['E-C','F-D','C-D','E-F']:null};
function render(){const profile=document.getElementById('profile').value,filter=active();let panels='';
for(const m of ['MAB','TBS']){let means=R.absolute.filter(r=>r.profile===profile&&r.metric===m),effects=R.effects.filter(r=>r.profile===profile&&r.metric===m&&(!filter||filter.includes(r.contrast))),exposure=R.exposure.filter(r=>r.profile===profile&&r.task===m);
panels+='<section class="card"><h2>'+m+(m==='MAB'?' reward':' attainment')+'</h2><p class="muted">'+(m==='MAB'?'Total points per 200 trials; paired effects in reward points.':'Attained-target percentage; paired effects in percentage points.')+'</p><div class="scroll">'+table(['Condition','Mean outcome'],means.map(r=>[r.condition,fmt(r.mean,m)+(m==='TBS'?'%':'')]))+table(['Paired contrast','Effect [95% interval]','Improved / worsened / tied'],effects.map(r=>[r.contrast,est(r,m),r.improved+' / '+r.worsened+' / '+r.tied]))+table(['Condition','Mean prompts','Summed strength','Probability TV'],exposure.map(r=>[r.condition,r.prompts.mean.toFixed(3),r.sum_strength.mean.toFixed(3),r.sum_tv.mean.toFixed(3)]))+'</div></section>'}
document.getElementById('panels').innerHTML=panels;
document.getElementById('diagnostics').innerHTML=table(['Task','Offline contrast','Effect [95% interval]'],R.diagnostics.filter(r=>r.profile===profile).map(r=>[r.task,r.contrast,est(r,r.task)]));
document.getElementById('secondary').innerHTML=table(['Contrast','Points [95% interval]','Improved / worsened / tied'],R.effects.filter(r=>r.profile===profile&&r.metric==='TBS_score'&&(!filter||filter.includes(r.contrast))).map(r=>[r.contrast,est(r,'TBS_score'),r.improved+' / '+r.worsened+' / '+r.tied]));
document.getElementById('sensitivities').innerHTML=table(['Sensitivity','Attainment effect pp [95% interval]','Improved / worsened / tied'],R.sensitivities.filter(r=>r.profile===profile).map(r=>[r.contrast,est(r,'TBS'),r.improved+' / '+r.worsened+' / '+r.tied]));
const query=document.getElementById('search').value.toLowerCase(),people=R.participants.filter(p=>(profile==='all'||p.profile===profile)&&p.source_id.toLowerCase().includes(query));
const value=(p,m,c)=>R.individual.find(r=>r.participant===p.id&&r.metric===m&&r.contrast===c+'-A').effect;
document.getElementById('individual').innerHTML=table(['Person','Profile','MAB C-A','MAB D-A','MAB E-A','MAB F-A','TBS C-A pp','TBS D-A pp','TBS E-A pp','TBS F-A pp'],people.map(p=>[p.source_id,p.profile,...['MAB','TBS'].flatMap(m=>['C','D','E','F'].map(c=>fmt(value(p,m,c),m,true)))]));
document.getElementById('interactions').innerHTML=table(['Task','Contrast','Profile A minus profile B','Difference [95% interval]'],R.profile_interactions.filter(r=>profile==='all'||r.profile_a===profile||r.profile_b===profile).map(r=>[r.task,r.contrast,r.profile_a+' minus '+r.profile_b,est({mean:r.difference,ci95:r.ci95},r.task)]));
document.getElementById('joint').innerHTML=R.joint_directions.map(r=>'<h3>'+r.condition+' minus A</h3>'+table(['MAB / TBS','Improved','Tied','Worsened'],['improved','tied','worsened'].map(a=>[a,...['improved','tied','worsened'].map(b=>r.counts[a+'/'+b])]))).join('');}
document.getElementById('profile').addEventListener('change',render);document.getElementById('mode').addEventListener('change',render);document.getElementById('search').addEventListener('input',render);render();
</script></body></html>'''
