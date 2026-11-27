'use strict';
// Compile every inline script, then exercise the actual generated controls with a small DOM fixture.
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const assert = require('node:assert/strict'), crypto = require('node:crypto');
const root = path.resolve(process.argv[2] || '');
assert(process.argv[2], 'Pass the completed report directory');
const report = path.join(root, 'full_cohort_report.html');
const html = fs.readFileSync(report, 'utf8');
const blocks = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
assert(blocks.length > 33, 'Plotly and client scripts are missing');
blocks.forEach((code, i) => new vm.Script(code, {filename: 'report-inline-'+i+'.js'}));
const metadata = JSON.parse(fs.readFileSync(path.join(root, 'report_figures.json'), 'utf8'));
const people = metadata.figures.filter(r => r.kind === 'individual-trend');
assert.equal(people.length, 62);
const groups = new Map(), cards = new Map(), resized = [], scrolled = [], handlers = {};
for (const row of people) {
  if (!groups.has(row.profile)) groups.set(row.profile, {
    open: false, handlers: {}, plots: [],
    addEventListener(name, fn) { this.handlers[name] = fn; },
    querySelectorAll(selector) { assert.equal(selector, '.plotly-graph-div'); return this.plots; }
  });
  const group = groups.get(row.profile);
  const plot = {_fullLayout: {}, id: row.id}; group.plots.push(plot);
  cards.set('card-'+row.participant, {
    closest(selector) { assert.equal(selector, 'details'); return group; },
    querySelectorAll(selector) { assert.equal(selector, '.plotly-graph-div'); return [plot]; },
    scrollIntoView(options) { assert.equal(options.block, 'start'); scrolled.push(row.participant); }
  });
}
const context = {
  document: {
    querySelectorAll(selector) { assert.equal(selector, 'details'); return [...groups.values()]; },
    getElementById(id) {
      if (id === 'actor-jump') return {addEventListener(name, fn) { handlers[name] = fn; }};
      assert(cards.has(id), 'Jump target does not exist'); return cards.get(id);
    }
  },
  requestAnimationFrame(fn) { fn(); },
  Plotly: {Plots: {resize(plot) { resized.push(plot.id); }}}
};
vm.runInNewContext(blocks.at(-1), context, {filename: 'report-controls.js'});
handlers.change.call({value: ''});
assert.equal(resized.length, 0, 'Empty placeholder must not jump');
for (const group of groups.values()) {
  group.open = true; group.handlers.toggle.call(group);
}
assert.equal(resized.length, 62, 'Opening clusters must resize all individual figures');
resized.length = 0;
for (const row of people) {
  const group = groups.get(row.profile); group.open = false;
  handlers.change.call({value: row.participant});
  assert(group.open, 'Jump did not open the actor cluster');
}
assert.equal(resized.length, 62);
assert.deepEqual(scrolled, people.map(r => r.participant));
const planes = metadata.figures.filter(r => r.kind === 'score-plane');
assert.equal(planes.length, 12);
let planeViews = 0;
for (const row of planes) {
  const code = blocks.find(b => b.includes('Plotly.newPlot(') && b.includes(JSON.stringify(row.id)));
  assert(code, 'Score-plane initializer missing');
  let captured;
  vm.runInNewContext(code, {
    window: {}, document: {getElementById(id) {assert.equal(id, row.id); return true;}},
    Plotly: {newPlot(id, data, layout, config) {
      assert.equal(id, row.id); captured = JSON.parse(JSON.stringify({data, layout, config}));
    }}
  }, {filename: row.id+'.js'});
  assert(captured, 'Score-plane initializer did not run');
  const count = {evaluation: 46, development: 16, all: 62}[row.scope];
  assert.equal(captured.data.length, count+4);
  for (const [i, button] of captured.layout.updatemenus[0].buttons.entries()) {
    assert.equal(button.method, 'update');
    const state = button.args[0], ranges = button.args[1];
    assert.equal(state.visible.length, count+4);
    assert.equal(state.showlegend.length, count+4);
    assert.equal(state.visible.filter(Boolean).length, [4, count, count+4][i]);
    assert.equal(state.showlegend.filter(Boolean).length, 4);
    for (const axis of ['xaxis.range','yaxis.range']) {
      assert.equal(ranges[axis].length, 2);
      assert(ranges[axis][1] > ranges[axis][0]);
    }
    planeViews++;
  }
}
const rankPlots = metadata.figures.filter(r => r.kind === 'rank-frequency');
assert.equal(rankPlots.length, 9);
let rankViews = 0;
for (const row of rankPlots) {
  const code = blocks.find(b => b.includes('Plotly.newPlot(') && b.includes(JSON.stringify(row.id)));
  let captured;
  vm.runInNewContext(code, {
    window: {}, document: {getElementById(id) {assert.equal(id, row.id); return true;}},
    Plotly: {newPlot(id, data, layout) {
      assert.equal(id, row.id); captured = JSON.parse(JSON.stringify({data, layout}));
    }}
  }, {filename: row.id+'.js'});
  assert.equal(captured.data.length, 5);
  const buttons = captured.layout.updatemenus[0].buttons;
  assert.equal(buttons.length, 10);
  for (const button of buttons) {
    assert.equal(button.method, 'update');
    const state = button.args[0];
    assert.equal(state.x.length, 5); assert.equal(state.customdata.length, 5);
    for (let option=0; option<5; option++) {
      let percent=0, count=0;
      const denominator=state.customdata[0][option][5];
      for (let rank=0; rank<5; rank++) {
        assert.equal(state.x[rank].length, 5);
        const cell=state.customdata[rank][option];
        assert.equal(cell[5], denominator);
        assert(Math.abs(state.x[rank][option]-100*cell[0]/denominator)<1e-8);
        assert(Math.abs(cell[0]-cell[2]-cell[4])<1e-8);
        percent+=state.x[rank][option];count+=cell[0];
      }
      assert(Math.abs(percent-100)<1e-8);
      assert(Math.abs(count-denominator)<1e-8);
    }
    rankViews++;
  }
}
const result = {
  validated_at_utc: new Date().toISOString(),
  report_sha256: crypto.createHash('sha256').update(html).digest('hex'),
  compiled_inline_scripts: blocks.length,
  actor_jump_targets_exercised: scrolled.length,
  cluster_resize_targets_exercised: 62,
  score_plane_inline_initializations_exercised: planes.length,
  score_plane_view_configurations_checked: planeViews,
  rank_frequency_inline_initializations_exercised: rankPlots.length,
  rank_frequency_view_configurations_checked: rankViews,
  verified: true,
  scope: 'JavaScript syntax, actual generated control handlers, score-plane/rank inline initializers and declarative view configurations including rank totals; not native browser visual/timing validation.'
};
fs.writeFileSync(path.join(root, 'report_javascript_validation.json'), JSON.stringify(result, null, 2)+'\n');
process.stdout.write(JSON.stringify(result, null, 2)+'\n');
