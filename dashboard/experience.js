const experienceView = (() => {
  const el = id => document.getElementById(id);
  const num = n => n == null ? '—' : Number(n).toLocaleString();
  const pct = n => n == null ? '—' : (100*n).toFixed(1)+'%';
  let timer, data, busy = false;
  function renderSelected() {
    if (!data) return;
    const item=data.libraries.find(x=>x.name===el('expLibrary').value);
    const selected=el('expAction').value;
    const fit=selected==='fit';
    el('expFit').hidden=!fit;
    el('expSize').textContent=fit?'Passes':'Example target';
    el('expAmount').max=fit?50:5000;
    el('expLaunch').disabled=busy || !!data.job?.running || (selected!=='collect' && !item?.ready);
    el('expLibrary').disabled=!item;
    el('expDetails').textContent=item ?
      'Epoch '+num(item.epoch)+' · '+num(item.parts)+' data files · '+(item.ready?'Ready':'Incomplete') :
      'No completed libraries yet. Collect text examples to begin.';
    el('expMetrics').innerHTML=[
      ['Verified matches',item?.prompts,'#77bfff'],['Exact answers',item?.exact,'#67e2c0'],
      ['Policy steps',item?.steps,'#baa4ff'],['Candidate sets',item?.scorer,'#f5c578']
    ].map(([label,value,color])=>'<div class="panel tile" style="--ink:'+color+'"><small>'+label+'</small><b>'+num(value)+'</b></div>').join('');
    const paths=Object.entries(item?.paths||{}).sort((a,b)=>b[1]-a[1]);
    el('expPaths').innerHTML=paths.map(([path,n])=>'<div class="pair"><span>'+esc(path.split(' ').join(' → '))+'</span><strong>'+num(n)+'</strong></div><div class="track"><div style="--ink:var(--accent);width:'+Math.min(100,100*n/Math.max(item.exact,1))+'%"></div></div>').join('') || '<p>Run an audit to summarize exact paths.</p>';
    el('expAudit').disabled=!item?.ready || busy || !!data.job?.running;
    el('expHint').textContent=fit?'Policy fitting uses exact answers only. The scorer learns from labeled choices.':
      selected==='collect'?'Capture a frozen copy of the current checkpoint and replay previously successful text questions.':
      'Use the selected frozen graph to verify forward and backward lookup paths.';
  }
  async function refresh() {
    clearTimeout(timer);
    try {
      const response=await fetch('/experience',{cache:'no-store'});
      if (!response.ok) throw Error('Library unavailable');
      data=await response.json();
      if (data.error) throw Error(data.error);
      const counts=data.starting;
      el('startTotal').textContent=num(counts?.prompts);
      el('startCounts').textContent=counts ?
        (counts.limit ? 'Of '+num(counts.limit)+' prompts · '+num(counts.current)+' current version · ' : '')+
        num(counts.steps)+' actions'+(counts.byte_limit ? ' · '+(counts.payload/2**30).toFixed(2)+' / '+(counts.byte_limit/2**30)+' GiB' : '') :
        'Sample count unavailable. Refresh the library after restarting the dashboard server.';
      el('pretrainedCkptBtn').disabled=!counts?.prompts;
      const picker=el('expLibrary'),old=picker.value;
      picker.replaceChildren(...data.libraries.map(l=>new Option(l.name,l.name)));
      if (data.libraries.some(l=>l.name===old)) picker.value=old;
      if (!old && !data.libraries.length) el('expAction').value='collect';
      const job=data.job;
      el('expJob').textContent=job?job.name+' · '+(job.running?'Running':job.code===0?'Finished':job.code<0?'Cancelled':'Failed')+' '+job.detail:'No active dashboard job';
      el('expCancel').hidden=!job?.running;
      el('expWarning').textContent=data.warnings.length?'Unreadable runs: '+data.warnings.join(', '):'';
      el('expModels').innerHTML=data.models.map(m=>'<tr><td>'+esc(m.name)+'</td><td>'+esc(m.kind)+'</td><td>'+m.start+'</td><td>'+num(m.rows)+'</td><td>'+num(m.n)+'</td><td>'+pct(m.before)+'</td><td style="color:var(--accent)">'+pct(m.after)+'</td><td>'+num(m.seconds)+' s</td></tr>').join('') || '<tr><td colspan="8">No training results yet.</td></tr>';
      renderSelected();
      if (job?.running) timer=setTimeout(refresh,3000);
    } catch(e) {
      el('startTotal').textContent='—';
      el('startCounts').textContent='Sample count unavailable';
      el('pretrainedCkptBtn').disabled=true;
      el('expWarning').textContent=e.message;
    }
  }
  async function start(action) {
    if (busy) return;
    if (action==='cancel' && !confirm('Cancel this library job? Partial output will stay on disk.')) return;
    busy=true;
    renderSelected();
    try {
      const body={action,library:el('expLibrary').value,amount:Number(el('expAmount').value),
                  kind:el('expKind').value,warm:el('expWarm').checked,name:data?.job?.name};
      const response=await fetch('/experience',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const result=await response.json();
      if (!result.ok) throw Error(result.error);
      await refresh();
    } catch(e) { el('expWarning').textContent=e.message; }
    finally {busy=false;renderSelected();}
  }
  el('expLibrary').onchange=renderSelected;
  el('expAction').onchange=()=>{
    el('expAmount').value=el('expAction').value==='fit'?6:500;
    renderSelected();
  };
  el('expForm').onsubmit=e=>{e.preventDefault();start(el('expAction').value);};
  el('expAudit').onclick=()=>start('audit');
  el('expCancel').onclick=()=>start('cancel');
  el('expRefresh').onclick=refresh;
  return {refresh};
})();
