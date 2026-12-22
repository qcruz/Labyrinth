const chartWindows = (() => {
  const sizes = {};
  function bind(unit, options, fallback, redraw) {
    const select = document.getElementById(unit + 'Range');
    const key = 'labyrinth.window.' + unit;
    let saved;
    try { saved = localStorage.getItem(key); } catch {}
    sizes[unit] = saved != null && options.includes(Number(saved)) ? Number(saved) : fallback;
    select.replaceChildren(...options.map(n => new Option((n ? 'Last ' + n : 'All') + ' ' + unit + 's', String(n))));
    select.value = String(sizes[unit]);
    select.onchange = () => {
      sizes[unit] = Number(select.value);
      try { localStorage.setItem(key, select.value); } catch {}
      redraw();
    };
  }
  return {bind, rows: (items, unit) => sizes[unit] ? items.slice(-sizes[unit]) : items};
})();

function projectKPIs(rows) {
  const latest = rows.at(-1);
  const tests = row => row?.head_alignment?.byte_self_test;
  const t = tests(latest);
  const composite = row => {
    const rates = Object.values(row?.running_avgs || {}).filter(Number.isFinite);
    return rates.length ? rates.reduce((s,v)=>s+100*v,0)/rates.length : null;
  };
  const score = composite(latest);
  const best = rows.reduce((peak,row) => {
    const v = composite(row);
    return v != null && (!peak || v > peak.score) ? {score:v,epoch:row.epoch} : peak;
  },null);
  const visible = chartWindows.rows(rows,'epoch');
  function card(name, value, note, color, get) {
    const values = visible.map(get);
    const finite = values.filter(Number.isFinite);
    let trend = '';
    if (finite.length > 1) {
      const lo = Math.min(...finite), span = Math.max(...finite)-lo;
      const path = values.map((v,i) => !Number.isFinite(v) ? '' :
        (Number.isFinite(values[i-1])?'L':'M')+(4+152*i/(values.length-1)).toFixed(1)+' '+(span ? 44-38*(v-lo)/span : 25).toFixed(1)).join(' ');
      trend = `<svg viewBox="0 0 160 50" aria-hidden="true"><path d="${path}" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
    }
    return `<article class="panel tile" style="--ink:${color}"><small>${name}</small><div><b>${value}</b>${trend}</div><p>${note}</p></article>`;
  }
  const byteRate = row => tests(row)?.reader === t?.reader && tests(row)?.tests ? tests(row).accuracy : null;
  const rate = byteRate(latest);
  return card('Next-byte accuracy',Number.isFinite(rate)?(rate*100).toFixed(2)+'%':'—',
    t?.tests ? t.correct.toLocaleString()+' correct / '+t.tests.toLocaleString()+' self-tests' : 'Awaiting self-tests',
    'var(--accent)',byteRate) +
    card('Avg composite score',score == null?'—':score.toFixed(3),
      best ? 'Peak '+best.score.toFixed(3)+' · Epoch '+Number(best.epoch).toLocaleString() : 'Awaiting training',
      'var(--purple)',composite);
}

const workspace = (() => {
  const el = id => document.getElementById(id);
  const valid = Number.isFinite;
  const fmt = (v, digits = 3) => valid(v) ? v.toFixed(digits) : '—';
  const count = v => valid(v) ? v.toLocaleString() : '—';
  const pct = v => valid(v) ? fmt(v * 100, 1) + '%' : '—';
  const colors = ['#67e2c0','#b8a0ff','#7abaff','#ffbc78'];
  const total = h => h.n_correct + h.n_wrong;
  const accuracy = h => h.n_correct / total(h);
  const legacy = {
    'Reward per action': [['Net', h => h.net_per_action], ['Value prediction', h => h.predicted_rate]],
    'Reward windows': [['64 actions', h => h.rate_64], ['256 actions', h => h.rate_256]],
    'Value error': [['Model', h => h.rate_model_mae], ['Baseline', h => h.rate_baseline_mae]],
    'Confidence': [['Direction accuracy', h => h.conf_verification_acc], ['Baseline', h => h.conf_baseline]],
  };
  const predictive = {
    'Lifetime accuracy': [['Observed', h => h.byte_self_test?.accuracy], ['Value forecast', h => h.byte_self_test?.value]],
    'Confidence and hits': [['Confidence', h => h.byte_self_test?.confidence], ['Hit rate', h => h.byte_self_test?.forecast_accuracy]],
    'Prediction error': [['Confidence Brier', h => h.byte_self_test?.raw_brier], ['Reward Brier', h => h.byte_self_test?.brier]],
    'Novelty': [['Relative novelty', h => h.byte_self_test?.novelty]],
  };
  const shared = {
    'Answer accuracy': [['Accepted', accuracy], ['Exact', h => h.exact_matches / total(h)]],
    'Byte shutter · bytes per symbol': [['Bytes per symbol', (_, r) => r.byte_shutter?.epoch_bytes_per_symbol]],
    'Node turnover': [['Created', (_, r) => r.byte_shutter?.new_nodes], ['Removed', (_, r) => r.byte_shutter?.removed_nodes]],
    'New nodes per million bytes': [['All nodes', (_, r) => r.byte_shutter?.nodes_per_mb]],
    'World model': [['Nodes', (_, r) => r.wm_nodes], ['Edges', (_, r) => r.wm_edges]]
  };
  let history = [], metric, series;

  function plot() {
    const windowRows = chartWindows.rows(history, 'epoch');
    const reader = history.at(-1)?.head_alignment?.byte_self_test?.reader;
    const rows = Object.hasOwn(predictive,metric) && metric !== 'Lifetime accuracy'
      ? windowRows.filter(r => r.head_alignment?.byte_self_test?.reader === reader)
      : windowRows;
    const lines = series[metric].map(([name, get]) => ({
      name, values: rows.map(r => get(r.head_alignment || {}, r))
    }));
    const data = lines.flatMap(l => l.values.filter(valid));
    if (!data.length) {
      el('plot').textContent = 'No samples for this metric in the selected window.';
      return;
    }
    const lo = data.reduce((a,b) => Math.min(a,b));
    const hi = data.reduce((a,b) => Math.max(a,b));
    const pad = (hi-lo || Math.abs(hi) || 1) * 0.12;
    const x = i => rows.length === 1 ? 345 : 85 + i * 520 / (rows.length - 1);
    const y = v => 16 + 164 * (hi + pad - v) / (hi - lo + 2*pad);
    let svg = '';
    for (let i=0; i<5; i++) {
      const tick = hi + pad - i*(hi-lo+2*pad)/4;
      svg += `<path stroke="#2a3746" d="M85 ${y(tick)}h520"/><text x="74" y="${y(tick)+4}" text-anchor="end">${Number(tick.toPrecision(4))}</text>`;
    }
    const labels = Math.min(5,rows.length);
    for (let i=0; i<labels; i++) {
      const j = Math.round(i*(rows.length-1)/Math.max(1,labels-1));
      svg += `<text x="${x(j)}" y="205" text-anchor="middle">E${count(rows[j].epoch)}</text>`;
    }
    lines.forEach(({name,values},k) => {
      let path = '';
      values.forEach((v,i) => {
        if (!valid(v)) return;
        path += (valid(values[i-1])?'L':'M') + x(i)+' '+y(v);
        if (rows.length<=50 || !valid(values[i+1]) || !valid(values[i-1])) {
          svg += `<circle cx="${x(i)}" cy="${y(v)}" r="${rows.length===1?6:3}" fill="${colors[k]}"><title>${name} · E${count(rows[i].epoch)} · ${fmt(v,5)}</title></circle>`;
        }
      });
      svg += `<path d="${path}" stroke="${colors[k]}" stroke-width="2.5" fill="none"/>`;
    });
    el('plot').innerHTML = `<svg viewBox="0 0 640 220" role="img" aria-label="${metric} by epoch">${svg}</svg><div class="line">${lines.map((l,i)=>`<span><i style="--ink:${colors[i]}"></i>${l.name} · ${fmt(l.values.at(-1),metric==='World model'?0:4)}</span>`).join('')}</div><p>${rows.length===1?'One epoch recorded. Trends begin at two epochs.':'Latest values shown · '+rows.length+' epochs in view'}</p>`;
  }

  function update(rows) {
    history = rows;
    const main = projectKPIs(rows);
    el('overviewKPIs').innerHTML = main;
    el('trainingKPIs').innerHTML = main;
    const r = rows.at(-1);
    if (!r) {
      el('overview').innerHTML = '<div class="panel">Waiting for the first completed epoch. You can also drop a training_history.json file here.</div>';
      return;
    }
    const h = r.head_alignment || {}, b = r.behavior || {}, n = total(h);
    const t = h.byte_self_test;
    const sparse = t?.target === 'average_earned_reward_v1';
    const active = sparse || t && (t.target ?? h.value_target) === 'lifetime_self_test_accuracy_v1';
    series = {...(active ? predictive : legacy), ...shared};
    if (sparse) {
      series['Lifetime accuracy'] = [['Observed', h => h.byte_self_test?.accuracy]];
      series['Prediction error'] = [['Confidence Brier', h => h.byte_self_test?.raw_brier]];
      series['Reward per self-test'] = [['Earned', h => h.byte_self_test?.average_reward], ['Forecast', h => h.byte_self_test?.expected]];
      series['Relative value'] = [['Value', h => h.byte_self_test?.value], ['TD error', h => h.byte_self_test?.value_mae]];
    }
    if (!Object.hasOwn(series, metric)) metric = Object.keys(series)[0];
    const tiles = items => '<div class="tiles">' + items.map(([name,value,detail],i) =>
      `<article class="panel tile" style="--ink:${colors[i]}"><small>${name}</small><b>${value}</b><p>${detail}</p></article>`).join('') + '</div>';
    const options = (values,selected) => values.map(v => `<option ${v===selected?'selected':''}>${v}</option>`).join('');
    const bars = [['Policy entropy',b.policy_entropy],['Top action probability',b.top_action_probability],
      ['Empty submits',h.empty_submits/n],['Forced submits',h.forced_submits/n]];
    el('overview').innerHTML = `
      <div class="line"><h2>Epoch ${count(r.epoch)}</h2><p>Next sandbox milestone · E${count((Math.floor(r.epoch/25)+1)*25)}</p></div>
      ${tiles([
        ['Actions per answer', fmt(b.steps_per_round,2), count(h.n_transitions)+' transitions'],
        ['Exact accuracy',pct(h.exact_matches/n),count(h.exact_matches)+' exact · '+count(h.n_correct-h.exact_matches)+' partial · '+count(h.n_wrong)+' missed'],
        ['World model nodes',count(r.wm_nodes),count(r.wm_edges)+' edges'],
        ['Epoch duration',valid(r.epoch_time_s)?fmt(r.epoch_time_s,1)+' s':'—',valid(r.epoch_time_s)&&r.epoch_time_s>0?fmt(h.n_transitions/r.epoch_time_s,2)+' transitions / s':'Throughput pending']
      ])}
      ${valid(h.precision_alpha) ? `<div class="panel"><h2>Training tier ${count(h.curriculum_tier)} · ${h.exact_only ? "Exact answers only" : "precision exponent "+fmt(h.precision_alpha,3)}</h2><p>Accepted ${pct(accuracy(h))}${valid(h.examples_saved)?' · '+count(h.examples_saved)+' library additions or improvements this run':''}</p></div>` : ''}
      ${r.packing ? `<div class="panel"><h2>Direct packing · context retained</h2><p>${count(r.packing.steps)} training decisions · nodes ${pct(r.packing.kept_nodes/r.packing.nodes)} · directed links ${pct(r.packing.kept_links/r.packing.links)} · parallel links ${pct(r.packing.kept_splits/r.packing.splits)}</p></div>` : ''}
      ${r.byte_shutter ? `<div class="panel"><h2>Byte shutter</h2><p>${count(r.byte_shutter.input_bytes)} input bytes this epoch · ${fmt(r.byte_shutter.epoch_bytes_per_symbol, 2)} bytes per symbol · ${count(r.byte_shutter.chunks)} learned chunks · ${count(r.byte_shutter.new_nodes)} nodes created · ${count(r.byte_shutter.removed_nodes)} removed</p></div>` : ''}
      <div class="split">
        <article class="panel"><div class="line"><h2>History</h2>
          <select id="metric" aria-label="History metric">${options(Object.keys(series),metric)}</select>
        </div><div id="plot"></div></article>
        <article class="panel"><h2>Policy behavior</h2>
          ${bars.map(([name,v],i)=>`<div class="pair"><span>${name}</span><b>${pct(v)}</b></div><div class="track"><div style="--ink:${colors[i]};width:${valid(v)?Math.max(0,Math.min(100,v*100)):0}%"></div></div>`).join('')}
          <div class="pair"><span>Collapse streak</span><b>${count(b.collapse_streak)}</b></div>
          <p>Empty and forced submits can overlap.</p>
        </article>
      </div>
      <div class="line"><h2>Prediction heads</h2><p>${active ? count(t.forecasts)+' self-test forecasts using this reader' : 'Lower mean absolute error (MAE) is better'}</p></div>
      ${tiles(active ? [
        ['Confidence', pct(t.confidence), t.forecasts ? 'Observed hits '+pct(t.forecast_accuracy) : 'Awaiting first self-test'],
        ['Novelty', pct(t.novelty), 'Relative to average familiarity'],
        sparse ? ['Mean earned reward', fmt(t.average_reward,4), 'Forecast '+fmt(t.expected,4)+' · '+count(t.boosted)+' boosted hits'] :
        ['Expected reward', pct(t.expected), 'Brier score '+fmt(t.brier,5)],
        sparse ? ['Relative value', fmt(t.value,4), 'Mean absolute TD error '+fmt(t.value_mae,5)] :
        ['Value forecast', pct(t.value), 'Lifetime accuracy MAE '+fmt(t.value_mae,5)]
      ] : [
        ['Confidence',pct(h.conf_verification_acc),'Direction accuracy · baseline '+pct(h.conf_baseline)],
        ['Novelty',fmt(h.nov_mae),'Activation change MAE'],
        ['Reward',fmt(h.step_reward_mae),'All-action MAE · nonterminal '+fmt(h.nonterminal_reward_mae)],
        ['Value',fmt(h.rate_model_mae),'Rate MAE · baseline '+fmt(h.rate_baseline_mae)+' · n = '+count(h.value_baseline_samples)]
      ])}`;
    el('metric').onchange = e => { metric = e.target.value; plot(); };
    plot();
  }

  const key = 'labyrinth.board.v1';
  const stages = ['Backlog','In progress','Done'];
  let tasks = [], editing = -1, snapshot = '', raw = null;
  function board() {
    el('lanes').replaceChildren();
    stages.forEach((stage,i) => {
      const lane = document.createElement('section');
      lane.className = 'lane';
      const list = tasks.filter(t => t.stage === stage);
      lane.innerHTML = `<h2><i style="--ink:${colors[[2,1,0][i]]}"></i>${stage} · ${list.length}</h2>`;
      for (const task of list) {
        const card = document.createElement('button');
        for (const [tag,text] of [['small',task.priority+' priority'],['strong',task.title],['p',task.notes],['p',task.snapshot]]) {
          if (!text) continue;
          const node = document.createElement(tag);
          node.textContent = text;
          card.append(node);
        }
        card.onclick = () => openTask(tasks.indexOf(task));
        lane.append(card);
      }
      const add = document.createElement('button');
      add.textContent = '+ Add task';
      add.onclick = () => openTask(-1,stage);
      lane.append(add);
      el('lanes').append(lane);
    });
    const active = tasks.filter(t=>t.stage===stages[1]);
    el('focusTask').textContent = active.length ? active.length+' in progress · '+active.map(t=>t.title).join(' · ') :
      tasks.length ? tasks.filter(t=>t.stage===stages[0]).length+' in backlog · No work in progress' : 'Track experiments and attach epoch metrics to your notes.';
  }
  function read() {
    try {
      raw = localStorage.getItem(key);
      tasks = JSON.parse(raw || '[]');
      if (!Array.isArray(tasks) || tasks.some(t=>!stages.includes(t?.stage))) throw Error();
      board();
    } catch {
      el('focusTask').textContent = el('lanes').textContent = 'Board unavailable. Check browser storage.';
      el('createTask').disabled = el('backup').disabled = true;
    }
  }
  function openTask(index,stage=stages[0]) {
    editing = index;
    const t = tasks[index], r = history.at(-1), h = r?.head_alignment || {};
    const test = h.byte_self_test;
    const score = test?.target === 'average_earned_reward_v1'
      ? 'mean reward '+fmt(test.average_reward,4)+' · relative value '+fmt(test.value,4)
      : (test?.target ?? h.value_target) === 'lifetime_self_test_accuracy_v1'
      ? 'lifetime accuracy '+pct(test?.accuracy)+' · value MAE '+fmt(test?.value_mae)
      : 'net/action '+fmt(h.net_per_action,4)+' · value MAE '+fmt(h.rate_model_mae);
    snapshot = t ? t.snapshot : r ? `E${count(r.epoch)} · ${valid(r.timestamp)?new Date(r.timestamp*1000).toLocaleString():''} · ${score} · answer accuracy ${pct(accuracy(h))}` : '';
    el('stamp').textContent = snapshot;
    el('taskTitle').value = t?.title || '';
    el('notes').value = t?.notes || '';
    el('priority').value = t?.priority || 'Normal';
    el('stage').value = t?.stage || stage;
    el('removeTask').hidden = !t;
    el('editor').showModal();
    el('taskTitle').focus();
  }
  function save(next) {
    try {
      if (localStorage.getItem(key) !== raw) {
        alert('Board changed in another tab. Copy your edits and reload before saving.');
        return;
      }
      const value = JSON.stringify(next);
      localStorage.setItem(key,value);
      raw = value;
    } catch {
      alert('Could not save. Check browser storage.');
      return;
    }
    tasks = next;
    board();
    el('editor').close();
  }
  el('taskForm').onsubmit = e => {
    e.preventDefault();
    const title = el('taskTitle').value.trim();
    if (!title) return;
    const next = tasks.slice();
    next[editing<0?next.length:editing] = {title,notes:el('notes').value,priority:el('priority').value,stage:el('stage').value,snapshot};
    save(next);
  };
  el('createTask').onclick = () => openTask(-1);
  el('cancelTask').onclick = () => el('editor').close();
  el('removeTask').onclick = () => {
    if (editing>=0 && confirm('Delete this task and its notes?')) save(tasks.filter((_,i)=>i!==editing));
  };
  el('backup').onclick = () => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(tasks,null,2)],{type:'application/json'}));
    link.download = 'labyrinth-board.json';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  window.addEventListener('storage',e => {
    if ((!e.key || e.key===key) && !el('editor').open) read();
  });
  read();
  let transferRows = [];
  function drawTransfer() {
    const rows = chartWindows.rows(transferRows, 'session');
    const plot = el('transferPlot'), stats = el('transferWindowStats');
    if (!rows.length) { plot.replaceChildren(); stats.textContent = ''; return; }
    const pp = n => (n > 0 ? '+' : '') + fmt(n,1) + ' pp';
    const mean = rows.reduce((a,r) => a+r.delta,0)/rows.length;
    stats.textContent = rows.length+' complete · Mean '+pp(mean)+' · '+rows.filter(r=>r.delta>0).length+' improved';
    const scale = 48 / Math.max(1,...rows.map(r=>Math.abs(r.delta)));
    const width = 800 / rows.length;
    const bars = rows.map((r,i) => {
      const height = Math.max(1, Math.abs(r.delta)*scale);
      const fill = r.delta > 0 ? '#67e2c0' : r.delta < 0 ? '#ff947c' : '#95a6bb';
      return `<rect x="${(i+.11)*width}" width="${.78*width}" y="${54-Math.max(0,r.delta*scale)}" height="${height}" fill="${fill}"><title>E${Number(r.epoch)} · ${count(r.before)} → ${count(r.after)} · ${pp(r.delta)}</title></rect>`;
    }).join('');
    plot.innerHTML = `<svg viewBox="0 0 800 108" preserveAspectRatio="none" role="img" aria-label="Change in accuracy per sandbox session, mean ${pp(mean)}"><path stroke="#60758a" d="M0 54H800"/>${bars}</svg><div class="axis">E${count(rows[0].epoch)}<span>Change in accuracy · zero at center</span>E${count(rows.at(-1).epoch)}</div>`;
  }

  async function refreshTransfer() {
    const title = el('transferSummary'), table = el('transferHistory');
    try {
      const resp = await fetch('sandbox_transfer.json', {cache:'no-store'});
      if (!resp.ok) throw Error('Session history unavailable');
      const sessions = await resp.json();
      const complete = sessions.filter(r => r.complete);
      transferRows = complete;
      drawTransfer();
      const applied = complete.filter(r => r.applied === true);
      const pp = d => (d>0?'+':'') + fmt(d,1) + ' pp';
      const mean = rows => rows.reduce((n,r) => n+r.delta,0)/rows.length;
      const recent = applied.slice(-5), previous = applied.slice(-10,-5);
      const sum = (rows,key) => rows.reduce((total,r)=>total+r[key],0);
      const base = sum(complete,'before'), retained = sum(complete,'retained');
      const change = recent.length ? mean(recent) : null;
      const color = change>0 ? 'var(--accent)' : change<0 ? '#ffad91' : 'var(--fg)';
      const headline = '<strong style="color:var(--fg)">Sandbox transfer</strong>' + (recent.length ?
        `<b style="font-size:25px;color:${color}">${pp(change)}</b>
        <span>Last ${recent.length} applied · E${Number(recent[0].epoch)}–${Number(recent.at(-1).epoch)}</span>
        <span>${sum(recent,'gained')} gained · ${sum(recent,'lost')} lost · ${100*recent.length} matched attempts</span>`+
        (previous.length===5 ? `<span>Previous 5 · ${pp(mean(previous))}</span>` : '') :
        '<span>Awaiting first complete applied session</span>');
      title.innerHTML = headline;
      el('sbTransferHeadline').innerHTML = headline;
      table.innerHTML = `<p>Every 25 epochs · 100 matched TextProd questions per session · All checkpoints including trials</p>
        <p>Mean change ${complete.length?pp(mean(complete)):'—'} · Retention ${pct(retained/base)} · Partial sessions excluded from averages</p>
        <table><thead><tr><th>Session</th><th>Learning</th><th>Epoch</th><th>Before</th><th>After</th><th>Change</th><th>Gained</th><th>Lost</th><th>Retained</th><th>Actions</th><th>Updates</th></tr></thead>
        <tbody>${sessions.slice().reverse().map(r=>`<tr><td>${new Date(r.timestamp*1000).toLocaleString()}${r.complete?'':' · partial'}</td><td>${r.applied?'Applied':r.learning_mode==='continual'?'Not applied':'Trial'}</td><td>${count(r.epoch)}</td><td>${count(r.before)}%</td><td>${count(r.after)}%</td><td>${pp(r.delta)}</td><td>${count(r.gained)}</td><td>${count(r.lost)}</td><td>${pct(r.retained/r.before)}</td><td>${count(r.actions)}</td><td>${count(r.updates)}</td></tr>`).join('')}</tbody></table>`;
    } catch {
      title.textContent = 'Sandbox transfer · Session history unavailable';
      el('sbTransferHeadline').textContent = title.textContent;
      transferRows = []; drawTransfer();
      table.replaceChildren();
    }
  }
  return {update, refreshTransfer, drawTransfer};
})();
