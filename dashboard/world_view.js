const worldView = (() => {
  const el = name => document.getElementById('wv' + name);
  const fmt = n => n == null ? '—' : Number(n).toLocaleString('en-US',{maximumFractionDigits:4});
  const label = t => t === '' || /\s/.test(t) ? JSON.stringify(t) : t;
  const text = t => esc(label(t));
  let token = null, frame, timer, busy = false, paused = false, visible = false, limit = 50;
  const button = t => `<button data-pick="${esc(JSON.stringify(t))}">${text(t)}</button>`;
  const table = (heads, rows) => '<table><thead><tr>' + heads.map(h=>'<th>'+h+'</th>').join('') +
    '</tr></thead><tbody>' + rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  function pick(t) {
    token = t;
    limit = 50;
    el('Search').value = '';
    el('Matches').replaceChildren();
    paused = false;
    el('Pause').textContent = 'Pause';
    el('Status').textContent = 'Waiting for next sample';
    poll();
  }
  function draw(d) {
    const edges = d.links.slice(0,10);
    const short = t => esc(label(t).slice(0,16));
    const nodes = edges.map(([t,dir,w],i) => {
      const left = i%2 === 0, x = left ? 160 : 520, y = 32 + Math.floor(i/2)*60;
      const strength = Math.min(1,Math.abs(w)/(Math.abs(edges[0][2]) || 1));
      const color = dir === 'out' ? 'var(--accent)' : 'var(--purple)';
      return `<g data-pick="${esc(JSON.stringify(t))}" role="button" tabindex="0">
        <title>${text(t)} · ${dir} · ${fmt(w)}</title>
        <line x1="340" y1="152" x2="${x}" y2="${y}" stroke="${color}" stroke-width="${1+strength*3}" opacity=".65"/>
        <circle cx="${x}" cy="${y}" r="6" fill="${color}"/>
        <text x="${x+(left?-12:12)}" y="${y+5}" text-anchor="${left?'end':'start'}">${short(t)}</text></g>`;
    });
    el('Graph').innerHTML = edges.length ? `<svg viewBox="0 0 680 304" aria-label="Strongest directed connections">
      ${nodes.join('')}<rect x="260" y="130" width="160" height="44" rx="12" fill="var(--surface)" stroke="var(--accent)"/>
      <text text-anchor="middle" x="340" y="157">${short(d.selected)}</text></svg>` : '';
    el('Caption').textContent = edges.length ? 'Strongest primary edges · Green outgoing · Purple incoming · Width shows weight' : 'No primary connections';
  }
  function edges() {
    const rows = frame?.links || [];
    el('Count').textContent = fmt(rows.length) + ' directed edges';
    if (!el('Edges').open) return;
    el('List').innerHTML = table(['Token','Direction','Weight','Distance','Count','Recency','Strength','Threshold','Activation'],
      rows.slice(0,limit).map(([name,dir,...v]) => [button(name),dir,...Array.from({length:7},(_,i)=>fmt(v[i]))]));
    el('More').hidden = rows.length <= limit;
  }
  function history() {
    if (!frame || !el('History').open) return;
    el('Note').textContent = fmt(frame.observations) + ' saved observations · Recording inactive · Link weights are accumulated signal memberships.';
    const picker = el('Signal'), keys = Object.keys(frame.signals).sort();
    if (Array.from(picker.options,o=>o.value).join() !== keys.join()) {
      const old = picker.value;
      picker.replaceChildren(...keys.map(k => new Option(k,k)));
      picker.value = keys.includes(old) ? old : keys.includes('«reward_neutral»') ? '«reward_neutral»' : keys[0] || '';
    }
    const key = picker.value;
    const links = Object.entries(frame.associations).map(([a,row])=>[a,row[key]]).filter(x=>x[1]>0).sort((a,b)=>b[1]-a[1]);
    el('Links').innerHTML = links.length ? table(['Control','Link weight','Share of signal'],
      links.map(([a,w])=>[button(a),fmt(w),fmt(100*w/frame.signals[key])+'%'])) : 'No saved links';
  }
  function render(d) {
    frame = d;
    const age = Math.max(0, Math.floor(Date.now()/1000 - d.timestamp));
    el('Status').textContent = (age > 5 ? 'Last sample' : 'Live')+' · E'+d.epoch+' · '+age+'s ago · '+fmt(d.nodes)+' nodes · '+fmt(d.edges)+' primary edges';
    el('Stats').textContent = 'Before '+d.control+' · Reward prediction '+fmt(d.predicted_reward)+' · Value '+fmt(d.value);
    el('Matches').innerHTML = d.matches.map(button).join('') || (d.search ? 'No matching tokens' : '');
    el('Active').innerHTML = d.active.map(([t,v]) =>
      `<button data-pick="${esc(JSON.stringify(t))}" aria-pressed="${d.selected===t}" style="--bar:${100*Math.max(0,Math.min(1,v))}%"><span>${text(t)}</span>${fmt(v)}</button>`).join('');
    el('Title').textContent = d.selected == null ? 'No active token' : (token == null ? 'Following ' : 'Pinned ') + label(d.selected);
    const n = d.node;
    el('Node').textContent = n ? '#'+n.id+' · Activation '+fmt(n.activation)+' · Frequency '+fmt(n.frequency)+' · Stability '+fmt(n.stability)+' · Recency '+fmt(n.recency) : 'Token unavailable in this graph';
    if (n) draw(d);
    else { el('Graph').replaceChildren(); el('Caption').replaceChildren(); }
    el('Returns').innerHTML = d.returns?.length ? '<details><summary>Historical returns for this token</summary>'+table(['Action','Support','Mean return'], d.returns.map(([a,w,r])=>[text(a),fmt(w),fmt(r)]))+'</details>' : '';
    edges();
    history();
  }
  async function poll() {
    if (!visible || busy || paused || document.hidden) return;
    busy = true;
    const query = new URLSearchParams({search:el('Search').value});
    if (token !== null) query.set('token',token);
    try {
      const resp = await fetch('/world-view?'+query,{cache:'no-store'});
      if (!resp.ok) throw Error('Restart the dashboard server to enable live samples');
      const d = await resp.json();
      if (paused || !visible) return;
      if (d.error) throw Error(d.error);
      if (!d.timestamp || d.token !== token || d.search !== el('Search').value) {
        el('Status').textContent = 'Waiting for a TextProd sample';
      } else render(d);
    } catch(e) { el('Status').textContent = e.message; }
    finally { busy = false; }
  }
  document.getElementById('worldView').addEventListener('click',e=>{
    const target = e.target.closest('[data-pick]');
    if (target) pick(JSON.parse(target.dataset.pick));
  });
  el('Graph').onkeydown = e => {
    if (e.key === 'Enter' && e.target.dataset.pick) pick(JSON.parse(e.target.dataset.pick));
  };
  el('Edges').ontoggle = edges;
  el('More').onclick = () => { limit += 50; edges(); };
  el('History').ontoggle = el('Signal').onchange = history;
  el('Search').oninput = poll;
  el('Follow').onclick = () => pick(null);
  el('Pause').onclick = () => {
    paused = !paused;
    el('Pause').textContent = paused ? 'Resume' : 'Pause';
    if (paused) el('Status').textContent = 'Paused · E'+(frame?.epoch ?? '—');
    else poll();
  };
  return {show(on) {
    visible = on;
    clearInterval(timer);
    if (on) { poll(); timer = setInterval(poll,1200); }
  }};
})();
