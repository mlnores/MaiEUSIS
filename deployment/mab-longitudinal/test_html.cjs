const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8'),blocks=[...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)];
assert.equal(blocks.length,3);for(const i of [0,2])new vm.Script(blocks[i][2]);assert.equal(/<script[^>]+src=/i.test(html),false);
const R=JSON.parse(blocks[1][2]);
class Element{constructor(){this.value='';this.checked=true;this.disabled=false;this.listeners={};this.textContent='';this.markup='';}set innerHTML(s){this.markup=s;}addEventListener(e,fn){this.listeners[e]=fn;}}
const ids=['profile','condition','metric','bands','context','status','study-data','policy-table','support-table','prediction-table'];const nodes=Object.fromEntries(ids.map(id=>[id,new Element()]));nodes['study-data'].textContent=blocks[1][2];nodes.profile.value='all';nodes.condition.value='E';nodes.metric.value='nll';const plots=new Map();
const context=vm.createContext({document:{getElementById(id){assert.ok(nodes[id],id);return nodes[id];},querySelectorAll(){return[];}},Plotly:{react(id,data,layout,config){plots.set(id,{data,layout,config});return Promise.resolve();},Plots:{resize(){}}},window:{addEventListener(){}},console});
function near(a,b,label){assert.ok(Math.abs(a-b)<1e-8,label+': '+a+' != '+b);}
(async()=>{vm.runInContext(blocks[2][2],context);await new Promise(setImmediate);let states=0;
for(const profile of R.profiles)for(const condition of R.conditions)for(const metric of ['nll','brier','accuracy'])for(const bands of [false,true]){
nodes.profile.value=profile;nodes.condition.value=condition;nodes.metric.value=metric;nodes.bands.checked=bands;await context.render();assert.equal(plots.size,12);const g=R.groups[profile],factor=metric==='accuracy'?100:1;
for(const c of ['E','F']){const t=plots.get('policy-chart').data.find(t=>t.name.startsWith(c+' · ')&&!t.name.endsWith(' upper')&&!t.name.endsWith(' lower'));assert.ok(t);assert.equal(t.x.length,6);assert.equal(t.x[0],1);near(t.y[0],0,'first-session reward control');near(t.y[5],g.policy_effects[c].reward.by_session.mean[5],'reward endpoint');}
const delta=plots.get('prediction-delta').data.find(t=>t.name.startsWith(condition+' · ')&&!t.name.endsWith(' upper')&&!t.name.endsWith(' lower'));assert.ok(delta);near(delta.y[0],0,'first-session prediction control');near(delta.y[5],g.fixed_path_effects[condition][metric].by_session.mean[5]*factor,'prediction units/endpoint');
const ps=R.people.filter(p=>profile==='all'||p.profile===profile);const absolute=plots.get('prediction-chart').data.find(t=>t.name.includes('persistent'));const expected=ps.reduce((s,p)=>s+p.cells[condition].fixed_path[metric].persistent[5],0)/ps.length*factor;near(absolute.y[5],expected,'identical-choice absolute quality');
for(const [id,rows,cols]of [['profile-policy',5,2],['profile-prediction',5,5],['people-policy',g.n,2],['people-prediction',g.n,5]]){const t=plots.get(id).data[0];assert.equal(t.z.length,rows);assert.equal(t.x.length,cols);assert.equal(t.y.length,rows);for(const row of t.z)assert.equal(row.length,cols);}
const coeff=plots.get('coefficients-chart').data[0];assert.equal(coeff.z.length,11);for(let j=0;j<11;j++){near(coeff.z[j][0],0,'initial coefficients');near(coeff.z[j][5],g.calibration[condition].mean_start[5][j],'retained coefficient');}
const knowledge=plots.get('knowledge-chart').data.find(t=>t.name.includes('prior eligible')&&!t.name.endsWith(' upper')&&!t.name.endsWith(' lower'));near(knowledge.y[0],0,'empty prior history');for(let i=1;i<6;i++)assert.ok(knowledge.y[i]>knowledge.y[i-1]);
const help=plots.get('help-chart').data;for(let i=0;i<2;i++)near(help.reduce((s,t)=>s+t.y[i],0),100,'help/tie/loss');
assert.equal(plots.get('prediction-delta').data.filter(t=>t.name.endsWith(' upper')).length,bands?5:0);assert.ok(nodes['policy-table'].markup.includes('sessions 2–6'));assert.ok(nodes['prediction-table'].markup.includes('Fixed-path'));states++;
}
assert.ok(nodes.status.textContent.startsWith('12 charts ready'));
console.log(JSON.stringify({passed:true,control_combinations:states,charts_per_view:plots.size,plotly_and_controller_syntax_valid:true,first_session_controls_and_prediction_units_checked:true,profile_and_condition_filters_checked:true,knowledge_and_coefficient_continuity_checked:true,external_script_dependencies:0,actual_browser_preview:false}));
})().catch(e=>{console.error(e);process.exit(1);});
