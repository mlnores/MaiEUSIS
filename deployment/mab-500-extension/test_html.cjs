const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2],'utf8');
const blocks=[...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)];
assert.equal(blocks.length,3);for(const i of [0,2])new vm.Script(blocks[i][2]);
assert.equal(/<script[^>]+src=/i.test(html),false);
const R=JSON.parse(blocks[1][2]);
class Element{constructor(){this.value='';this.checked=true;this.disabled=false;this.children=[];this.listeners={};this.textContent='';this.markup='';}set innerHTML(x){this.children=[];this.value='';this.markup=x;}appendChild(c){this.children.push(c);if(this.children.length===1)this.value=c.value;}addEventListener(e,fn){this.listeners[e]=fn;}get options(){return this.children;}}
const ids=['profile','view','person','contrasts','bands','context','status','study-data','checkpoints','window-table','rate-table'];
const nodes=Object.fromEntries(ids.map(id=>[id,new Element()]));nodes['study-data'].textContent=blocks[1][2];nodes.profile.value='all';nodes.view.value='delta';nodes.contrasts.value='baseline';
const plots=new Map();const context=vm.createContext({document:{getElementById(id){assert.ok(nodes[id],id);return nodes[id];},createElement(){return new Element();},querySelectorAll(){return[];}},Plotly:{react(id,data,layout,config){plots.set(id,{data,layout,config});return Promise.resolve();},Plots:{resize(){}}},window:{addEventListener(){}},console});
function near(a,b,label){assert.ok(Math.abs(a-b)<1e-7,label+': '+a+' != '+b);}
(async()=>{vm.runInContext(blocks[2][2],context);await new Promise(setImmediate);let states=0;
for(const profile of R.profiles){nodes.profile.value=profile;context.updatePeople();const g=R.groups[profile];assert.equal(nodes.person.children.length,g.n+1);
 for(const mode of ['baseline','personal','all'])for(const view of ['delta','absolute'])for(const bands of [false,true])for(const person of ['',R.people.find(p=>profile==='all'||p.profile===profile).id]){
 nodes.contrasts.value=mode;nodes.view.value=view;nodes.bands.checked=bands;nodes.person.value=person;await context.render();assert.equal(plots.size,11);assert.equal(nodes.bands.disabled,Boolean(person));
 for(const c of ['C','D','E','F']){const first=plots.get('progress-chart').data.find(t=>t.name.startsWith(c+' · '));const late=plots.get('late-chart').data.find(t=>t.name.startsWith(c+' · '));assert.ok(first&&late);assert.equal(first.x.length,501);assert.equal(late.x.length,301);assert.equal(late.x[0],200);near(late.y[0],0,'late origin');
 let endpoint,increment;if(person){const p=R.people.find(p=>p.id===person);endpoint=(p.totals[c][500]-(view==='delta'?p.totals.A[500]:0))/6;increment=(p.totals[c][500]-p.totals.A[500]-p.totals[c][200]+p.totals.A[200])/6;}else{endpoint=g.series[c][view].mean[500];increment=g.effects[c+'-A'].windows.late300.mean;}
 near(first.y.at(-1),endpoint,'full endpoint');near(late.y.at(-1),increment,'late endpoint');}
 const count={baseline:4,personal:2,all:10}[mode];assert.equal(plots.get('profile-final').data[0].z.length,5);assert.equal(plots.get('profile-final').data[0].x.length,count);assert.equal(plots.get('people-chart').data[0].y.length,g.n);assert.equal(plots.get('people-chart').data[0].x.length,count);
 for(const id of ['help-chart','late-help-chart']){const t=plots.get(id).data;for(let i=0;i<count;i++)near(t.reduce((sum,row)=>sum+row.y[i],0),100,'help/tie/loss percentages');}
 const timing=plots.get('timing-chart').data[0];assert.equal(timing.x.length,500);assert.equal(timing.z.length,4);for(const row of timing.z)assert.equal(row.length,500);
 for(let c=0;c<2;c++)near(plots.get('dose-chart').data.reduce((s,t)=>s+t.y[c],0),25,'generic prompt total');
 const b=plots.get('progress-chart').data.filter(t=>t.name.endsWith(' upper'));assert.equal(b.length,!person&&bands?(view==='delta'?4:5):0);
 assert.ok(nodes.checkpoints.markup.includes('Trial 500'));assert.ok(nodes['window-table'].markup.includes('401–500'));states++;
 }}
assert.ok(nodes.status.textContent.startsWith('11 charts ready'));
console.log(JSON.stringify({passed:true,control_combinations:states,charts_per_view:plots.size,plotly_and_controller_syntax_valid:true,endpoint_and_late_rebasing_checked:true,profile_and_person_filters_checked:true,prompt_exposure_and_help_loss_checked:true,external_script_dependencies:0,actual_browser_preview:false}));
})().catch(e=>{console.error(e);process.exit(1);});
