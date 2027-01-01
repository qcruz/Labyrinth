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
      else if(d.sandbox_ready===false && d.mode==='training')
        note='Armed · countdown begins after all control tiers are passed';
      else if(d.running && d.mode==='training' && d.schedule_revision===revision && d.next_sandbox!=null)
        note=d.next_sandbox===0?'Sandbox due after this round':fmt(d.next_sandbox)+' training actions until sandbox';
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
  let running=false, mlpAvailable=false;
  let continuousTraining=field('Continuous').checked;
  function settings() {
    const box=field('Continuous');
    box.disabled=field('Mode').value!=='training';
    field('MLP').disabled=running || box.disabled || !mlpAvailable;
    if(box.disabled && !running) field('MLP').checked=false;
    box.checked=!box.disabled && continuousTraining;
    field('Budget').disabled=box.checked;
  }
  field('Continuous').onchange=()=>{
    continuousTraining=field('Continuous').checked;
    settings();
  };
  field('Mode').onchange=settings;
  settings();
  function renderRecords(snapshot) {
    const entries=snapshot?.records||[];
    const row=values=>{
      const tr=document.createElement('tr');
      for(const value of values){
        const td=document.createElement('td');
        td.textContent=value;
        tr.append(td);
      }
      return tr;
    };
    field('RecordsAt').textContent=snapshot
      ? 'Action '+fmt(snapshot.action)+' · refreshes every 3 minutes and at run end'
      : 'Available after the updated worker starts';
    const leads=entries.filter(x=>['Most activated node','Strongest edge'].includes(x.title));
    field('Leaders').textContent=leads.map(x=>x.title+' · '+x.name+' · '+fmt(x.value)+' '+x.unit).join('   |   ');
    field('Records').replaceChildren(...entries.map(x=>row([x.title,x.name,fmt(x.value)+' '+x.unit,x.detail])));
    const mean=(sum,n)=>n?(sum/n).toFixed(2):'—';
    const rate=(hits,n)=>n?share(hits,n)+' ('+fmt(hits)+' / '+fmt(n)+')':'—';
    field('PredictionGroups').replaceChildren(...Object.entries(snapshot?.groups||{}).map(([name,g])=>
      row([name,fmt(g.used)+' / '+fmt(g.nodes),mean(g.incoming,g.nodes),mean(g.outgoing,g.nodes),
        mean(g.in_strength,g.incoming),mean(g.out_strength,g.outgoing),
        rate(g.hits,g.trials),rate(g.control_hits,g.control_trials)])));
    field('Dormant').textContent=snapshot?.groups
      ? fmt(snapshot.dormant)+' associations have retired constituents and are dormant.'
      : 'Available when the updated worker publishes a snapshot.';
    const bands=['Under 100','100–999','1,000–9,999','10,000+'];
    field('Ages').replaceChildren(...(snapshot?bands.map((band,i)=>{
      const all=snapshot.ages[i], controls=snapshot.control_ages[i];
      return row([band,fmt(all),share(all,snapshot.links),fmt(controls),share(controls,snapshot.paths)]);
    }):[]));
  }
  const sliders={Exploration:'exploration',DiscoveryUse:'discovery_use',
    LoopPressure:'loop_pressure',NoveltyReach:'novelty_reach'};
  const tunables=Object.entries({...sliders,Limit:'limit',HalfLife:'half_life',
    FormThreshold:'form_threshold',SleepTrim:'sleep_trim',EdgeTrim:'edge_trim',
    SleepEvery:'sleep_every',ControlCap:'control_cap',EdgeCap:'edge_cap'});
  let defaults={}, checkpoint=null, editing=false;
  function updateSlider(name) {
    if(name in sliders) field(name+'Value').textContent=Math.round(field(name).valueAsNumber*100)+'%';
  }
  function displaySettings(values,dirty=false){
    editing=dirty;
    for(const [name,key] of tunables){
      if(values[key]!=null) field(name).value=values[key];
      updateSlider(name);
    }
  }
  function editedSettings() {
    return Object.fromEntries(tunables.map(([name,key])=>[key,field(name).valueAsNumber]));
  }
  function settingsNote(){
    field('SettingsNote').textContent=editing?'Custom settings for the next start or resume':
      checkpoint?'Showing checkpoint settings for Resume. Start new graph uses saved defaults unless you edit these fields.':'Showing defaults for a new graph';
  }
  for(const [name] of tunables) field(name).oninput=()=>{
    editing=true;
    updateSlider(name);
    settingsNote();
  };
  field('RestoreConfig').onclick=()=>{if(checkpoint) displaySettings(checkpoint,true); settingsNote();};
  field('Defaults').onclick=()=>{displaySettings(defaults,!!checkpoint); settingsNote();};
  function syncSettings(d) {
    defaults=d.settings||{};
    checkpoint=d.checkpoint_settings||null;
    field('RestoreConfig').disabled=!checkpoint;
    if(!editing) displaySettings(checkpoint||defaults);
    settingsNote();
  }
  function render(d) {
    renderRecords(d.graph_records);
    running=!!d.running;
    mlpAvailable=!!d.mlp_available;
    if(running && d.status!=='Loading') field('MLP').checked=!!d.mlp;
    settings();
    const mScore=d.mlp;
    field('MLPStatus').textContent=!mlpAvailable?'Restart dashboard for MLP':
      mScore ? (running?'':'Last run · ')+(mScore.version==='shared_mlp_v3'?'36 → 32 → 16 → 1 · ':'')+fmt(mScore.updates)+' updates · '+mScore.arm+
        ' '+fmt(mScore.actions)+(mScore.version==='shared_mlp_v3'?
        ' actions · '+fmt(mScore.window)+' minimum':'/'+fmt(mScore.window))+(mScore.last?' · score '+mScore.last.score.toFixed(1):'') : '';
    const s = d.stats || {}, r = d.run || {};
    // All training passes, including reviews and non-submit control wins.
    const actionPasses=(row,prefix="")=>(row[prefix+"control_passes"]||0)+(row[prefix+"write_passes"]||0);
    const totalPasses = s.passes ?? ((d.submit_correct || 0) + actionPasses(s));
    if(!pending) schedule(d);
    syncSettings(d);
    if(d.stages && !field('Stage').dataset.ready) {
      field('Stage').replaceChildren(...Object.entries(d.stages).map(([k,v])=>new Option(v,k)));
      field('Stage').dataset.ready='1';
    }
    field('New').disabled = d.running;
    field('Resume').disabled = d.running || !d.saved;
    field('Stop').disabled = !d.running;
    const sandbox=d.mode==='sandbox';
    field('Status').textContent=[d.status,d.mode,
      sandbox && d.page,
      d.reviewing && 'Review · '+d.page,
      !sandbox && !d.reviewing && d.miss_streak>0 && 'Retry '+fmt(d.miss_streak),
      d.continuous ? fmt(r.actions)+' actions · continuous' :
        d.budget && fmt((r.actions||0)-(r.auto_actions||0))+' / '+fmt(d.budget)+' actions'
    ].filter(Boolean).join(' · ');
    if (d.error) field('Message').textContent = d.error;
    field('Auto').disabled=!!(d.running && !d.selections && !d.schedule?.enabled) || !d.schedule;
    field('Saved').textContent=d.saved_at ? 'Last save '+new Date(d.saved_at*1000).toLocaleString() : 'Activity windows begin on the next run.';
    const rows=[...(d.windows||[])];
    if(d.partial?.counts?.actions) rows.push(d.partial);
    field('Windows').replaceChildren(...rows.reverse().map(w=>{
      const tr=document.createElement('tr'), c=w.counts;
      for(const value of [fmt(w.end),w.stage,w.half_life||'Off',w.form_threshold??'—',w.sleep_trim??'—',w.edge_trim??'—',
          w.sleep_every?fmt(w.sleep_every):'—',fmt(c.actions),
          c.paired ? share(c.flips||0,c.paired)+' ('+fmt(c.flips)+' / '+fmt(c.paired)+')' : '—',
          fmt(w.mode==='sandbox'?c.commands:c.passes),fmt(c.input_pairs),
          fmt((c.formed||0)-(c.input_pairs||0)),fmt(c.removed),fmt(c.edges_trimmed)]) {
        const td=document.createElement('td');
        td.textContent=value;
        tr.append(td);
      }
      return tr;
    }));
    // APP chart — Actions Per Pass over windows (chronological order)
    if(typeof Chart!=='undefined') {
      const chronological=(d.windows||[]).filter(w=>w.mode==="training");
      if(d.partial?.mode==="training" && d.partial.counts?.actions) chronological.push(d.partial);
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
      if(canvas) {
        Chart.getChart?.(canvas)?.destroy();
        new Chart(canvas.getContext('2d'),{type:'line',data:{labels,datasets:[
          {label:'Window APP',data:windowAPP,borderColor:'#58a6ff',backgroundColor:'rgba(88,166,255,0.1)',fill:true,tension:0.3,pointRadius:2},
          {label:'Displayed APP',data:cumulativeAPP,borderColor:'#f0883e',borderDash:[6,3],tension:0.3,pointRadius:2}
        ]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:'#c9d1d9',font:{size:11}}}},
          scales:{x:{ticks:{color:'#8b949e',maxTicksLimit:12}},y:{ticks:{color:'#8b949e'},title:{display:true,text:'Actions per pass',color:'#8b949e'}}}}});
      }
      const summaryEl=field('APPSummary');
      if(summaryEl) {
        const latest=windowAPP.filter(v=>v!=null);
        const cumLatest=cumulativeAPP.filter(v=>v!=null);
        summaryEl.textContent=cumLatest.length ? 'Displayed APP: '+fmt(cumLatest[cumLatest.length-1])+
          (latest.length ? ' · Latest window: '+fmt(latest[latest.length-1]) : '') +
          ' · '+fmt(cumPasses)+' total passes in '+fmt(chronological.length)+' windows' : 'No passes yet';
      }
    }
    if(d.half_life!=null) field('Saved').textContent+=' · '+(d.half_life ? d.half_life+' tick half-life' : 'Lag only');
    if(d.form_threshold!=null) field('Saved').textContent+=' · threshold='+d.form_threshold;
    if(d.sleep_trim!=null) field('Saved').textContent+=' · node trim='+d.sleep_trim+'%';
    if(d.edge_trim!=null) field('Saved').textContent+=' · edge trim='+d.edge_trim+'%';
    if(d.sleep_every!=null) field('Saved').textContent+=' · sleep every '+fmt(d.sleep_every);
    const history=field('History'), scope=field('Scope');
    const mode=history.value||d.mode, commands=mode==='sandbox';
    const t=d.selections?.[mode];
    history.onchange=()=>render(d);
    const keys=Object.keys(t?.pages||{}).sort();
    const signature=JSON.stringify([mode,keys]);
    if(scope.dataset.signature!==signature) {
      const previous=scope.dataset.mode===mode ? scope.value : '';
      scope.replaceChildren(new Option(commands?'All pages':'All stages',''),
        ...keys.map(k=>new Option(k,k)));
      scope.value=keys.includes(previous)?previous:'';
      scope.dataset.mode=mode;
      scope.dataset.signature=signature;
    }
    scope.onchange=()=>render(d);
    const m=(scope.value?t?.pages?.[scope.value]:t?.total)||{};
    const submits=(m.rounds||0)-(m.bytes||0)-(m.no_submit||0)-actionPasses(m);
    const cards=t?[
      [commands?'Commands / round':'Passes / round',share(m.success,m.rounds)],
      ['Random choice',share(m.flips,m.paired)],
      [commands?'Commands / submit':'Passes / submit',share((m.success||0)-actionPasses(m),submits)],
      ['Rounds',fmt(m.rounds)],
      ['Nodes',fmt(d.nodes)+' / '+fmt(d.limit)],['Edges',fmt(d.edges)]
    ]:[
      ['Commands',fmt(s.commands)],
      ['All submissions',fmt(d.submit_attempts)],['Early submits',fmt(s.early_submits)],
      ['Nodes',fmt(d.nodes)+' / '+fmt(d.limit)],['Edges',fmt(d.edges)]
    ];
    field('SelectionNote').textContent=t
      ? 'Completed '+mode+' rounds since tracking began · '+fmt(m.flips)+' of '+fmt(m.paired)+' choices changed by noise · '+fmt(m.no_submit)+' missed without submitting.'+(m.bytes?' Historical byte exits: '+fmt(m.bytes)+'.':'')
      : 'Paired tracking starts on the next updated worker. Earlier runs have no comparison data.';
    const groupsToShow=[['same','All matched'],['changed','At least one changed'],['unpaired','Unmeasured']];
    field('Comparison').replaceChildren(...groupsToShow.filter(([k])=>k!=='unpaired'||m[k]).map(([k,title])=>{
      const tr=document.createElement('tr'), n=m[k], wins=m[k+'_success'], attempts=m[k+'_submits'];
      for(const v of [title,...(t?[fmt(n),fmt(attempts),fmt(wins),share(wins,n),share((wins||0)-actionPasses(m,k+'_'),attempts)]:Array(5).fill('—'))]){
        const td=document.createElement('td');td.textContent=v;tr.append(td);
      }
      return tr;
    }));
    const trace=[...(t?.recent||[])];
    if(t?.pending?.length) trace.push({page:d.page,outcome:'pending',steps:t.pending});
    field('Trace').textContent=trace.reverse().filter(x=>!scope.value||scope.value===x.page).map(x=>
      x.page+' · '+x.outcome+(x.forced?' · forced':'')+'\n'+
      x.steps.map(([a,b],i)=>(i+1)+'. '+(a??'—')+' → '+b).join('\n')
    ).join('\n\n')||'No matching rounds in the last 12.';
    const winsByPage=Object.entries(t?.successes||{}).filter(([page])=>!scope.value||page===scope.value)
      .flatMap(([page,items])=>items.map(item=>({...item,page})))
      .sort((a,b)=>b.steps[0].action-a.steps[0].action);
    field('SuccessTrace').textContent=winsByPage.map(item=>
      item.page+' · action '+fmt(item.steps[0].action)+(item.forced?' · forced submit':'')+'\n'+
      item.steps.map(step=>step.control+' · rank '+(step.rank??'—')+' · emitted '+(step.emitted??step.staged??'—')+
        ' · buffer '+step.buffer+' ('+fmt(step.length)+' bytes)').join('\n')
    ).join('\n\n')||'No recorded successes for this selection.';
    field('Commands').hidden=!sandbox;
    field('Commands').textContent='Offered · '+(d.offered||[]).join('  ')+' · Last accepted · '+(d.last_command||'—');
    const stages=Object.keys(d.stages||{}), tier=d.tier??(stages.indexOf(d.stage)+1);
    const needed=d.wins_needed??10, total=d.tiers??stages.length;
    const progress=d.progress??d.unique;
    const trials=s.byte_trials||0, hits=s.byte_hits||0;
    const bytes=s.compression_bytes||0, symbols=s.compression_symbols||0;
    const stageName={containsLetter:'Contains a letter',containsDigit:'Contains a digit',
      containsN:'Contains N',copyAnswer:'Copy answer',answer:'Predict answer',
      nonempty:'Nonempty output',control:'Any control',submit:'Submit',write:'Write'}[d.stage]||d.stage;
    const primary=[
      ['Prediction accuracy',share(hits,trials),trials?fmt(hits)+' of '+fmt(trials)+' next bytes correct':'Waiting for predictions'],
      ['Compression',symbols?(bytes/symbols).toFixed(2)+'×':'—',
       symbols?'External bytes per graph symbol':s.external_bytes?'Tracking starts on worker restart':'Waiting for input'],
      ['Progression',tier?'Tier '+tier+' / '+total:'—',
       d.stage?stageName+' · '+fmt(d.wins)+' / '+needed+' wins':'Awaiting training']
    ];
    field('Compression').textContent=symbols?fmt(bytes)+' external bytes represented by '+fmt(symbols)+' symbols since tracking began.':'';
    cards.unshift(['Questions passed',fmt(totalPasses),'Includes repeat passes'],
      ['Unique passed',d.unique_passed==null?'—':fmt(d.unique_passed),'Distinct question IDs'],
      ['Overall progress',progress==null?'—':fmt(progress)+' / '+fmt(total*needed),'Tier wins']);
    function drawCards(id, items) {
      field(id).replaceChildren(...items.map(([label,value,note])=>{
      const card=document.createElement('article');
      card.className='panel tile';
      const title=document.createElement('small'), number=document.createElement('b');
      title.textContent=label;
      number.textContent=value;
      card.append(title,number);
      if(note){
        const detail=document.createElement('p');
        detail.textContent=note;
        card.append(detail);
      }
      return card;
      }));
    }
    drawCards('Progress',primary);
    if(d.adaptive_thresholds){
      const fires = [
        ['Deterministic crossings', r.deterministic_fires||0, 'Cleared before noise'],
        ['Noise-assisted crossings', r.noise_assisted_fires||0, 'Cleared only after noise'],
        ...(d.single_winner ? [['Below threshold during input',r.below_threshold_fires||0,'Control won on score']] : []),
        [d.single_winner?'Below threshold at input end':'End-of-input fallbacks', r.end_of_input_fallbacks||0, d.single_winner?'Control won after reading':'No control qualified']
      ];
      const total=fires.reduce((sum,[,count])=>sum+count,0);
      for(const [label,count,note] of fires){
        cards.push([label,share(count,total),fmt(count)+' of '+fmt(total)+' actions this run · '+note]);
      }
    }
    if(r.predictable_checks){
      cards.push(['Saturation spikes',share(r.predictable_wins||0,r.predictable_spikes||0),
        fmt(r.predictable_wins||0)+' of '+fmt(r.predictable_spikes||0)+' extra spikes changed the winner this run · '+
        fmt(r.post_input_spike_wins||0)+' after input ended · '+fmt(r.local_unseen_spikes||0)+' spikes on locally unseen controls']);
    }
    if(r.training_early_attempts){
      cards.push(['Mid-stream submit accuracy',share(r.training_early_passes||0,r.training_early_attempts),
        fmt(r.training_early_passes||0)+' accepted out of '+fmt(r.training_early_attempts)+' training submissions before the last byte this run']);
    }
    if(r.passive_retries){
      cards.push(['Controls after waiting',share(r.retry_controls||0,r.passive_retries),
        fmt(r.retry_controls||0)+' controls in '+fmt(r.passive_retries)+' repeated decisions · '+fmt(r.retry_submits||0)+' submits this run']);
    }
    if(r.cascade_removed && r.credited_cascade_losses!=null){
      cards.push(['Credited cascade losses',share(r.credited_cascade_losses||0,r.cascade_removed),
        fmt(r.credited_cascade_losses||0)+' dependent nodes with credit out of '+fmt(r.cascade_removed)+' removed this run']);
    }
    drawCards('Kpis',cards);
    field('Observation').textContent=d.prompt || 'No observation yet';
    const readProgress=d.streaming
      ? 'Read '+fmt(d.bytes_read)+' / '+fmt(d.input_size)+' bytes · '
      : '';
    const waits=d.single_winner ? fmt(r.content_wins)+' content wins · '+fmt(r.silent_waits)+' no-signal waits this run · ' : '';
    field('Output').textContent=readProgress+'Target '+(d.target||'—')+' · Buffer '+(d.buffer||'—')+' · Last result '+(d.last_result||d.last_submit||'—');
    const log=d.activation_log||[];
    const logEl=field('ActivationLog');
    if(logEl && log.length) {
      const text=log.map(t=>{
        if(typeof t==='string') {
          if(t==='|read|') return '\n━━━ input ━━━\n';
          if(t==='|scan|') return '\n━━━ rescan ━━━\n';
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
    const efficiency=(total,scale)=>total?(100*hits*scale/total).toFixed(2):'—';
    field('Forecast').textContent=trials?
      'Next-byte accuracy '+(100*hits/trials).toFixed(2)+'% ('+fmt(hits)+' / '+fmt(trials)+') · '+
      efficiency(s.byte_trial_nodes,10000)+' points per 10k average nodes · '+
      efficiency(s.byte_trial_edges,1000000)+' points per million average edges':'';
    const health=d.edge_health;
    if(health) field('Health').textContent=fmt(health.cs_nonzero)+' confirmed edges · '+health.fire_rate+'% of edges · '+fmt(health.ea_live)+' live edges · '+fmt(health.ctrl_edges)+' incoming control edges';
    else if(!s.actions) field('Health').textContent='';
    const groups=d.control_groups || {Controls:d.controls || []};
    field('ControlSummary').textContent=waits+fmt(s.early_submits)+' early submits · '+(d.score_scale?.startsWith('activation_use_') ?
      'Explore '+Math.round(100*d.exploration)+'% / exploit '+Math.round(100*(1-d.exploration))+'% · Policy changes '+share(r.policy_changes||0,r.policy_comparisons||0)+' · ' : '')+'Checkpoint · '+fmt(s.actions)+' actions · '+fmt(totalPasses)+' training passes · '+fmt(s.commands)+' sandbox commands · '+fmt(s.interrupt_actions)+' controls during input · '+fmt(s.no_submit_misses)+' missed without submitting';
    const detail=d.control_detail||{};
    field('ControlList').replaceChildren(...Object.entries(groups).flatMap(([title,names])=>
      names.map(k=>{
        const tr=document.createElement('tr'), uses=r[k]||0;
        const cd=detail[k]||{}, counts=m.controls?.[k]||{};
        const same=counts.same||0, changed=counts.changed||0;
        const split=m.paired ? [fmt(same),fmt(changed),share(same,same+changed)] : ['—','—','—'];
        const f=cd.decision, fixed=v=>v==null?'—':v.toFixed(3);
        const legacy=!d.score_scale?.startsWith('activation_use_');
        for(const value of [title,k,
          fixed(legacy?cd.activation:f?.current),
          fixed(legacy?cd.forward:f?.prediction),fixed(f?.baseline),fixed(f?.uncertainty),fixed(f?.improvement),fixed(f?.prior),fixed(f?.spike),
          fixed(f?.novelty),fixed(f?.utility),fixed(f?.exploit ?? f?.focused),fixed(f?.explore),fixed(f?.gate),
          fixed(f?.score),fixed(f?.explored),fixed(f?.threshold),fixed(cd.activation_use),
          fixed(legacy?cd.inhibition:f?.inhibition),
          counts.samples?(counts.reach_sum/counts.samples).toFixed(3):'—',
          counts.samples?(counts.external_nodes/counts.samples).toFixed(2):'—',
          cd.frequency!=null?cd.frequency.toFixed(2):'—',
          cd.avg_incoming!=null?cd.avg_incoming.toFixed(2):'—',
          cd.cs_incoming!=null?cd.cs_incoming.toFixed(2):'—',
          fmt(uses),fmt(r['no_effect_'+k]||0),...split,fmt(s[k])]){
          const td=document.createElement('td');
          td.textContent=value;
          tr.append(td);
        }
        return tr;
      })
    ));
    field('Counts').textContent=[['actions',s.actions],['scans',s.scan],['submits',s.submit],
      ['curriculum progress',progress],['seen entries',d.seen],
      ['external bytes',s.external_bytes]].map(([k,v])=>fmt(v)+' '+k).join(' · ');
    const usage = key => Number(s[key] || 0);
    const results = key => fmt(usage(key+'_hits'))+' / '+fmt(usage(key+'_trials'));
    field('Consolidation').textContent = 'Extended tails '+fmt(usage('tail_extended'))+' of '+fmt(usage('tail_activations'))+
      ' activations · delayed hits / trials '+results('tail')+' · timing merges '+fmt(usage('timing_merged'))+
      ' of '+fmt(usage('timing_compared'))+' comparisons · post-merge hits / trials '+results('timing');
    field('Alternatives').replaceChildren(...[['shared_out','Shared prediction'],['shared_in','Shared context'],
      ['tail','Coactive tails'],['random','Random']].map(([key,label])=>{
      const prefix = 'or_'+key, count = suffix => usage(prefix+'_'+suffix);
      const row=document.createElement('tr');
      for(const value of [label,fmt(count('proposed')),fmt(count('formed')),fmt(count('formed')-count('removed')),
        fmt(count('active')),results(prefix),fmt(count('credited'))]){
        row.insertCell().textContent=value;
      }
      return row;
    }));
    field('Growth').textContent=[['sleeps',s.sleeps],['literal compounds',d.chunks],['associations',d.events],
      ['formed',s.formed],['output byte ticks',s.output_ticks],['output chunks',s.output_chunks],['input pairs',s.input_pairs],['longer input chunks',s.input_chunks],['sleep formations',(s.sleep_chunks||0)+(s.sleep_events||0)+(s.sleep_or||0)],['read-linked',s.read_formed],['retained',s.retained],['nodes removed',s.removed],['allocations avoided',s.edge_allocations_avoided],['formation skips',s.formation_skipped],['unsupported edges removed',s.unsupported_removed],['below-chance edges removed',s.below_chance_removed],['edges trimmed',s.edges_trimmed],['edges lost with nodes',s.incident_edges_removed]].map(([k,v])=>fmt(v)+' '+k).join(' · ');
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
      const body={action, mlp:field('Mode').value==='training' && field('MLP').checked, change_stage:field('ChangeStage').checked, continuous:field('Continuous').checked, randomize:field('Randomize').checked, mode:field('Mode').value, stage:field('Stage').value,
        actions:field('Budget').value,
        spontaneous:0, ...(editing ? editedSettings() : action==='new' ? defaults : {})};
      const res=await fetch('/graph-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const reply=await res.json();
      if(!reply.ok) throw Error(reply.error);
      if(action!=='stop'){
        field('ChangeStage').checked=false;
        editing=false;
      }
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
      const body={action:'save_config', ...editedSettings()};
      const reply=await (await fetch('/graph-run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      if(!reply.ok) throw Error(reply.error);
      defaults=editedSettings();
      field('Message').textContent='Defaults saved.';
    } catch(e) { field('Message').textContent=e.message; }
    finally {pending=false;}
  };
  setInterval(()=>{if(document.getElementById('tab-graph').classList.contains('active') && document.getElementById('graphAutoRefresh').checked) refresh();},2000);
  refresh();
  return {refresh};
})();
