const graphRun = (() => {
  const field = name => document.getElementById('graph'+name);
  const fmt = n => (n ?? 0).toLocaleString();
  const share = (n,total) => total ? (100*n/total).toFixed(1)+'%' : '—';
  let pending = false;
  let revision = null;
  function schedule(d) {
    const cfg=d.schedule;
    if(!cfg) {
      field('Schedule').textContent='Restart the dashboard server to load sandbox scheduling.';
      return;
    }
    if(revision!==cfg.revision) {
      revision=cfg.revision;
      field('Every').value=cfg.every/1000;
      field('Duration').value=cfg.duration;
    }
    field('Auto').checked=cfg.enabled;
    field('Auto').disabled=false;
    field('Every').disabled=field('Duration').disabled=cfg.enabled;
    let note='Off. Turn on to save this schedule for factoid training.';
    if(cfg.enabled) {
      if(d.auto_remaining && d.running) note=fmt(d.auto_remaining)+' sandbox actions remaining';
      else if(d.running && d.mode==='training' && d.schedule_revision===revision)
        note=fmt(d.next_sandbox)+' training actions until sandbox';
      else note='Enabled for the next updated training worker';
      note+=' · Turn off to edit or cancel. Settings persist across runs.';
    }
    field('Schedule').textContent=note+' · '+fmt(d.stats?.sandbox_completed)+' sessions completed · '+fmt(d.stats?.auto_actions)+' automatic actions';
  }
  field('Auto').onchange=async()=>{
    const enabled=field('Auto').checked;
    if(pending) {field('Auto').checked=!enabled;return;}
    pending=true;
    field('Auto').disabled=true;
    field('Message').textContent='';
    try {
      const body={action:'schedule',enabled,every:Number(field('Every').value)*1000,duration:Number(field('Duration').value)};
      const reply=await (await fetch('/graph-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      if(!reply.ok) throw Error(reply.error);
    } catch(e) { field('Message').textContent=e.message; }
    finally {pending=false;field('Auto').disabled=false;}
    refresh();
  };
  function settings() {
    const box=field('Continuous');
    box.disabled=field('Mode').value!=='training';
    if(box.disabled) box.checked=false;
    field('Budget').disabled=box.checked;
  }
  field('Continuous').onchange=field('Mode').onchange=settings;
  settings();
  function render(d) {
    const s = d.stats || {}, r = d.run || {};
    if(!pending) schedule(d);
    if(!field('HalfLife').dataset.loaded && d.half_life!=null){
      field('HalfLife').value=d.half_life;
      field('HalfLife').dataset.loaded='1';
    }
    if(!field('FormThreshold').dataset.loaded && d.form_threshold!=null){
      field('FormThreshold').value=d.form_threshold;
      field('FormThreshold').dataset.loaded='1';
    }
    if(!field('SleepTrim').dataset.loaded && d.sleep_trim!=null){
      field('SleepTrim').value=d.sleep_trim;
      field('SleepTrim').dataset.loaded='1';
    }
    if(!field('SleepEvery').dataset.loaded && d.sleep_every!=null){
      field('SleepEvery').value=d.sleep_every;
      field('SleepEvery').dataset.loaded='1';
    }
    if(!field('EdgeCap').dataset.loaded && d.edge_cap!=null){
      field('EdgeCap').value=d.edge_cap;
      field('EdgeCap').dataset.loaded='1';
    }
    if(d.stages && !field('Stage').dataset.ready) {
      field('Stage').replaceChildren(...Object.entries(d.stages).map(([k,v])=>new Option(v,k)));
      field('Stage').dataset.ready='1';
    }
    field('New').disabled = d.running;
    field('Resume').disabled = d.running || !d.saved;
    field('Stop').disabled = !d.running;
    field('Status').textContent = [d.status,d.mode,d.reviewing ? 'Review · '+(d.stages?.[d.page]||d.page)+' · Retry '+d.stage : d.stages?.[d.page]||d.page,d.mode==='training' && d.stage!=='answer' ? fmt(d.wins)+'/10' : '',d.continuous ? fmt(r.actions)+' actions · continuous' : d.budget && fmt((r.actions||0)-(r.auto_actions||0))+' / '+fmt(d.budget)+' actions'].filter(Boolean).join(' · ');
    if (d.error) field('Message').textContent = d.error;
    field('Saved').textContent=d.saved_at ? 'Last save '+new Date(d.saved_at*1000).toLocaleString() : 'Activity windows begin on the next run.';
    const rows=[...(d.windows||[])];
    if(d.partial?.counts?.actions) rows.push(d.partial);
    field('Windows').replaceChildren(...rows.reverse().map(w=>{
      const tr=document.createElement('tr'), c=w.counts;
      const key=w.stage.toLowerCase();
      const target=['n','ne','nex','next'].includes(key) || (['containsn','n8','n4','n2','ne4','nex5','next6'].includes(key) && w.growth_version>=2);
      const selected=w.growth_version?w.selected:w.selected+['writeText','appendText','writeTop','writeSequence'].reduce((n,k)=>n+(c[k]||0),0);
      for(const value of [fmt(w.end),w.stage,w.half_life||'Off',w.form_threshold??'—',w.sleep_trim??'—',w.sleep_every?fmt(w.sleep_every):'—',fmt(c.actions),fmt(selected),share(selected,selected+(c.spontaneous||0)),
                          w.spike_rate==null?'—':fmt(100*w.spike_rate)+'%',
                          w.spike_rate==null?fmt(c.spontaneous)+' forced':fmt(c.spike_changes)+' / '+fmt(c.spike_trials),
                          w.growth_version && target ? fmt(c[key+'_contains']) : '—',
                          w.growth_version && target ? fmt(c[key+'_correct'])+' / '+fmt(c[key+'_submitted']) :
                            key==='n'?fmt(c.n_exact)+' / '+fmt(c.n_attempts):'—',
                          fmt(c.passes),w.growth_version?fmt(c.input_pairs):'—',
                          fmt((c.formed||0)-(c.input_pairs||0)),w.growth_version?fmt(c.sleep_tested):'—',fmt(c.removed),c.edges_trimmed==null?'—':fmt(c.edges_trimmed)]) {
        const td=document.createElement('td');
        td.textContent=value;
        tr.append(td);
      }
      return tr;
    }));
    // APP chart — Actions Per Pass over windows (chronological order)
    if(typeof Chart!=='undefined') {
      const chronological=[...(d.windows||[])];
      if(d.partial?.counts?.actions) chronological.push(d.partial);
      let cumActions=0, cumPasses=0;
      const labels=[], windowAPP=[], cumulativeAPP=[];
      for(const w of chronological) {
        const c=w.counts;
        cumActions+=c.actions||0;
        cumPasses+=c.passes||0;
        labels.push(fmt(w.end));
        windowAPP.push(c.passes ? Math.round((c.actions||0)/c.passes) : null);
        cumulativeAPP.push(cumPasses ? Math.round(cumActions/cumPasses) : null);
      }
      const canvas=document.getElementById('graphAPPChart');
      if(canvas && labels.length) {
        Chart.getChart?.(canvas)?.destroy();
        new Chart(canvas.getContext('2d'),{type:'line',data:{labels,datasets:[
          {label:'Window APP',data:windowAPP,borderColor:'#58a6ff',backgroundColor:'rgba(88,166,255,0.1)',fill:true,tension:0.3,pointRadius:2},
          {label:'Cumulative APP',data:cumulativeAPP,borderColor:'#f0883e',borderDash:[6,3],tension:0.3,pointRadius:2}
        ]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:'#c9d1d9',font:{size:11}}}},
          scales:{x:{ticks:{color:'#8b949e',maxTicksLimit:12}},y:{ticks:{color:'#8b949e'},title:{display:true,text:'Actions per pass',color:'#8b949e'}}}}});
      }
      const summaryEl=field('APPSummary');
      if(summaryEl) {
        const latest=windowAPP.filter(v=>v!=null);
        const cumLatest=cumulativeAPP.filter(v=>v!=null);
        summaryEl.textContent=cumLatest.length ? 'Cumulative APP: '+fmt(cumLatest[cumLatest.length-1])+
          (latest.length ? ' · Latest window: '+fmt(latest[latest.length-1]) : '') +
          ' · '+fmt(cumPasses)+' total passes in '+fmt(chronological.length)+' windows' : 'No passes yet';
      }
    }
    if(d.half_life!=null) field('Saved').textContent+=' · '+(d.half_life ? d.half_life+' tick half-life' : 'Lag only');
    if(d.spike_rate!=null) field('Saved').textContent+=' · '+fmt(100*d.spike_rate)+'% spike';
    if(d.form_threshold!=null) field('Saved').textContent+=' · threshold='+d.form_threshold;
    if(d.sleep_trim!=null) field('Saved').textContent+=' · trim='+d.sleep_trim+'%';
    if(d.sleep_every!=null) field('Saved').textContent+=' · sleep every '+fmt(d.sleep_every);
    const organic=d.organic||{};
    const totalOrganic=Object.values(organic).reduce((n,v)=>n+v,0);
    const totalCtrl=Object.values(d.control_groups||{}).flat().reduce((n,k)=>n+(r[k]||0),0);
    const eh=d.edge_health||d._edge_health||{};
    const cards = [['Total passes',fmt(d.submit_correct)],['Unique passed',fmt(d.unique)],['Attempt accuracy',d.submit_attempts ? (100*d.attempt_accuracy).toFixed(1)+'% ('+fmt(d.submit_correct)+'/'+fmt(d.submit_attempts)+')' : '—'],
                   ['Tier wins',d.wins+'/10'],['Seen pool',fmt(d.seen)],
                   ['Forced submits',fmt(d.forced_submits)],['Byte escapes',fmt(d.byte_answers)],
                   ['Organic controls',fmt(totalOrganic)+' / '+fmt(totalCtrl)+' ('+share(totalOrganic,totalCtrl)+')'],
                   ['Nodes',fmt(d.nodes)+' / '+fmt(d.limit)],['Directed edges',fmt(d.edges)],
                   ['Edge fire rate',eh.fire_rate!=null?eh.fire_rate+'%':'…'],
                   ['Edges fired (cs>0)',fmt(eh.cs_nonzero)],['Max conn_strength',fmt(eh.cs_max)],
                   ['Live edges (ea>thr)',fmt(eh.ea_live)],['Control edges',fmt(eh.ctrl_edges)],
                   ['Control cs total',fmt(eh.ctrl_cs_total)],['Edges fired stat',fmt(s.edges_fired)],
                   ['External bytes',fmt(r.external_bytes)],['Read-linked / 1k',s.actions ? (1000*(s.read_formed||0)/s.actions).toFixed(2) : '—'],
                   ['Sandbox commands',fmt(s.commands)]];
    field('Kpis').replaceChildren(...cards.map(([label,value])=>{
      const card=document.createElement('article');
      card.className='panel tile';
      const title=document.createElement('small'), number=document.createElement('b');
      title.textContent=label;
      number.textContent=value;
      card.append(title,number);
      return card;
    }));
    field('Observation').textContent=d.prompt || 'No observation yet';
    field('Output').textContent='Target '+(d.target||'—')+' · Staged '+(d.staged||'—')+' · Buffer '+(d.buffer||'—')+' · Last submit '+(d.last_submit||'—');
    const log=d.activation_log||[];
    const logEl=field('ActivationLog');
    if(logEl && log.length) {
      const text=log.map(t=>{
        if(typeof t==='string') {
          if(t==='|read|') return '\n━━━ read ━━━\n';
          return ' «'+t+'» ';
        }
        if(t===10) return '\n';
        if(t===13) return '';
        if(t>=32&&t<127) return String.fromCharCode(t);
        return '\u00b7';
      }).join('');
      logEl.textContent=text;
      logEl.scrollTop=logEl.scrollHeight;
    }
    const groups=d.control_groups || {Controls:d.controls || []};
    const total=Object.values(groups).flat().reduce((n,k)=>n+(r[k]||0),0);
    const free=total-(r.spontaneous||0);
    field('ControlSummary').textContent=total ? 'This run · '+fmt(free)+' of '+fmt(total)+' controls unassisted ('+share(free,total)+')' : 'Awaiting controls';
    const detail=d.control_detail||{};
    field('ControlList').replaceChildren(...Object.entries(groups).flatMap(([title,names])=>
      names.map(k=>{
        const tr=document.createElement('tr'), uses=r[k]||0, spikes=r['assisted_'+k]||0;
        const org=organic[k]||0;
        const cd=detail[k]||{};
        const split=d.control_split ? [fmt(uses-spikes),fmt(spikes),share(uses-spikes,uses)] : ['—','—','—'];
        for(const value of [title,k,
          cd.activation!=null?cd.activation.toFixed(3):'—',
          cd.forward!=null?cd.forward.toFixed(3):'—',
          cd.signal!=null?cd.signal.toFixed(3):'—',
          cd.avg_signal!=null?cd.avg_signal.toFixed(4):'—',
          cd.cs_incoming!=null?cd.cs_incoming.toFixed(2):'—',
          fmt(uses),...split,fmt(org),fmt(s[k])]){
          const td=document.createElement('td');
          td.textContent=value;
          tr.append(td);
        }
        return tr;
      })
    ));
    field('Counts').textContent=[['actions',s.actions],['scans',s.scan],['submits',s.submit],
      ['forced or spike-assisted controls',s.spontaneous],['distinct questions passed',d.unique],['reviews',s.review],['reviews passed',s.review_passes],
      ['external bytes',s.external_bytes]].map(([k,v])=>fmt(v)+' '+k).join(' · ');
    field('Growth').textContent=[['sleeps',s.sleeps],['literal compounds',d.chunks],['associations',d.events],
      ['formed',s.formed],['input pairs',s.input_pairs],['sleep formations',(s.formed||0)-(s.input_pairs||0)],['read-linked',s.read_formed],['retained',s.retained],['nodes removed',s.removed],['edges trimmed',s.edges_trimmed],['edges lost with nodes',s.incident_edges_removed]].map(([k,v])=>fmt(v)+' '+k).join(' · ');
  }
  async function refresh() {
    if(pending) return;
    try {
      const res = await fetch('/graph-run',{cache:'no-store'});
      if(!res.ok) throw Error('Restart the dashboard server to load graph controls.');
      render(await res.json());
    } catch(e) { field('Message').textContent=e.message; }
  }
  async function send(action) {
    if(pending) return;
    pending=true;
    field('Message').textContent='';
    try {
      const body={action, change_stage:field('ChangeStage').checked, continuous:field('Continuous').checked, randomize:field('Randomize').checked, mode:field('Mode').value, stage:field('Stage').value,
        limit:field('Limit').value, actions:field('Budget').value,
        exploration:field('Age').value, half_life:field('HalfLife').valueAsNumber, spontaneous:Number(field('Random').value)/100,
        form_threshold:Number(field('FormThreshold').value), sleep_trim:Number(field('SleepTrim').value), sleep_every:Number(field('SleepEvery').value), edge_cap:Number(field('EdgeCap').value)};
      const res=await fetch('/graph-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const reply=await res.json();
      if(!reply.ok) throw Error(reply.error);
      if(action!=='stop') field('ChangeStage').checked=false;
    } catch(e) { field('Message').textContent=e.message; }
    finally { pending=false; }
    refresh();
  }
  for(const name of ['New','Resume','Stop']) field(name).onclick=()=>send(name.toLowerCase());
  field('SaveConfig').onclick=async()=>{
    if(pending) return;
    pending=true;
    field('Message').textContent='';
    try {
      const body={action:'save_config', form_threshold:Number(field('FormThreshold').value),
        sleep_trim:Number(field('SleepTrim').value), sleep_every:Number(field('SleepEvery').value), edge_cap:Number(field('EdgeCap').value)};
      const reply=await (await fetch('/graph-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      if(!reply.ok) throw Error(reply.error);
      field('Message').textContent='Config saved';
    } catch(e) { field('Message').textContent=e.message; }
    finally {pending=false;}
  };
  setInterval(()=>{if(document.getElementById('tab-graph').classList.contains('active') && document.getElementById('graphAutoRefresh').checked) refresh();},2000);
  return {refresh};
})();
