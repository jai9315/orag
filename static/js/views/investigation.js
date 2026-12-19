import { E } from '../dom.js';

const sections = [
  ['executive_summary','Executive summary'], ['individual_document_findings','Individual document findings'],
  ['comparative_analysis','Comparative analysis'], ['common_methodologies','Common methodologies'],
  ['differences','Differences'], ['contradictory_findings','Contradictory findings'],
  ['research_gaps','Research gaps'], ['final_conclusions','Final conclusions'], ['references','References']
];

function refs(citations, cid) {
  return (citations || []).map(ref => `<button class="ct" data-investigation-passage="${E(ref.passage_id)}" data-investigation-cid="${E(cid)}" data-investigation-quote="${E(ref.quote)}">${E(ref.source)}${ref.page_number == null ? '' : ` · page ${E(ref.page_number)}`}</button>`).join(' ');
}
function findings(value, cid) {
  if (typeof value === 'string') return `<p class="mu">${E(value)}</p>`;
  if (!Array.isArray(value) || !value.length) return '<p class="mu">Insufficient evidence in uploaded documents</p>';
  return value.map(item => `<div class="sr"><p>${E(item.text)}</p><div>${refs(item.citations,cid)}</div></div>`).join('');
}
function reportView(report,cid) {
  if (!report) return '';
  return `<div class="investigation-report">${sections.map(([key,title]) => {
    const value=report[key]; let content;
    if (key === 'references') content=Array.isArray(value) && value.length ? value.map(ref => `<div class="sr">${refs([ref],cid)}<blockquote>${E(ref.quote)}</blockquote></div>`).join('') : '<p class="mu">No validated references.</p>';
    else if (key === 'individual_document_findings' && Array.isArray(value)) content=value.map(doc => `<div class="card"><h3>${E(doc.source)}</h3>${['findings','methodologies','limitations'].map(k => `<h4>${E(k)}</h4>${findings(doc[k],cid)}`).join('')}</div>`).join('');
    else content=findings(value,cid);
    return `<section class="card evidence-run"><h2>${E(title)}</h2>${content}</section>`;
  }).join('')}${(report.limitations || []).map(note => `<p class="mu sm1">${E(note)}</p>`).join('')}</div>`;
}
function inspector(inspect) {
  if (!inspect) return '';
  if (inspect.loading) return '<aside class="card" role="status">Loading source…</aside>';
  if (inspect.error) return `<aside class="card"><p class="fe">${E(inspect.error)}</p><button class="bt g" data-investigation-close>Close</button></aside>`;
  const text=String(inspect.passage.text || ''), quote=inspect.quote || '', pos=quote ? text.indexOf(quote) : -1;
  const body=pos<0 ? E(text) : E(text.slice(0,pos))+'<mark>'+E(quote)+'</mark>'+E(text.slice(pos+quote.length));
  return `<aside class="card source-inspector"><h2>Source inspector</h2><p>${E(inspect.passage.source)}${inspect.passage.page_number == null ? '' : ` · page ${E(inspect.passage.page_number)}`}</p><p class="mu sm1">Full indexed passage${pos<0 ? ' · saved quote no longer matches' : ''}</p><p class="source-text">${body}</p><button class="bt g" data-investigation-close>Close</button></aside>`;
}
export function investigationView(state,conversations,current) {
  const cid=state.cid || current, job=state.selected;
  return `<div class="pg"><h1>Deep Investigation</h1><p class="mu">A bounded, cited research report. Model judgments require review.</p>
    <label for="investigation-conversation">Conversation</label><select id="investigation-conversation" class="in">${conversations.map(c=>`<option value="${E(c.id)}" ${c.id===cid?'selected':''}>${E(c.t)}</option>`).join('')}</select>
    <form id="investigation-form" style="margin:16px 0"><label for="investigation-question">Research question</label><textarea class="in" id="investigation-question" rows="3" maxlength="2000" required></textarea>
    <label for="investigation-subquestions">Maximum sub-questions</label><select class="in" id="investigation-subquestions"><option>3</option><option>4</option><option>5</option></select>
    <label><input type="checkbox" id="investigation-conflicts" checked> Check cross-document contradictions</label><button class="bt" ${state.loading?'disabled':''}>Start investigation</button></form>
    ${state.error?`<p class="fe">${E(state.error)}</p>`:''}<h2>Investigations</h2>
    ${(state.runs||[]).length ? `<div class="fl">${state.runs.map(run=>`<button class="bt g" data-investigation-select="${E(run.investigation_id)}">${E(run.question)} · ${E(run.status)}</button>`).join('')}</div>` : '<p class="mu">No investigations for this conversation.</p>'}
    ${job ? `<div class="card"><h2>${E(job.question)}</h2><p role="status">${E(job.status)} · ${E(job.stage_label)} · ${E(job.progress)}%</p><progress max="100" value="${E(job.progress)}"></progress>${job.error?`<p class="fe">${E(job.error)}</p>`:''}${job.sub_questions?.length?`<ul>${job.sub_questions.map(q=>`<li>${E(q)}</li>`).join('')}</ul>`:''}</div>` : ''}
    <div class="contradiction-layout">${job?.report ? reportView(job.report,cid) : '<div></div>'}${inspector(state.inspect)}</div></div>`;
}

export function setupInvestigation({state,request,json,draw,toast}) {
  let timer=null, generation=0;
  // Polling must not discard an in-progress research question or its focus.
  function drawPreservingDraft(){
    const question=document.querySelector('#investigation-question');
    const max=document.querySelector('#investigation-subquestions');
    const conflicts=document.querySelector('#investigation-conflicts');
    const draft=question ? {text:question.value, max:max?.value, conflicts:conflicts?.checked,
      focused:document.activeElement===question, start:question.selectionStart, end:question.selectionEnd} : null;
    draw();
    if(!draft)return;
    const next=document.querySelector('#investigation-question');
    if(next){next.value=draft.text;if(draft.focused){next.focus();next.setSelectionRange(draft.start,draft.end);}}
    const nextMax=document.querySelector('#investigation-subquestions');if(nextMax&&draft.max)nextMax.value=draft.max;
    const nextConflicts=document.querySelector('#investigation-conflicts');if(nextConflicts)nextConflicts.checked=draft.conflicts;
  }
  function stop(){generation++; if(timer) clearTimeout(timer); timer=null;}
  async function load(cid) {
    stop(); const token=generation;
    state.investigation={cid,runs:[],selected:null,inspect:null,loading:true,error:null};
    if(location.hash==='#investigation') draw();
    try {
      const runs=await request('/orag-api/investigations?conversation_id='+encodeURIComponent(cid));
      if(token!==generation || location.hash!=='#investigation') return;
      Object.assign(state.investigation,{runs,loading:false}); draw();
      if(runs.length) select(runs[0].investigation_id);
    } catch(e){if(token===generation){state.investigation.loading=false;state.investigation.error=e.message;if(location.hash==='#investigation')draw();}}
  }
  async function select(id) {
    stop(); const token=generation, cid=state.investigation.cid;
    async function poll(){
      try {
        const job=await request('/orag-api/investigation/'+encodeURIComponent(id));
        if(token!==generation || location.hash!=='#investigation' || cid!==state.investigation.cid) return;
        state.investigation.selected=job;
        state.investigation.runs=state.investigation.runs.map(r=>r.investigation_id===id?job:r);
        drawPreservingDraft();
        if(['queued','running'].includes(job.status)) timer=setTimeout(poll,1500);
      } catch(e){if(token===generation){state.investigation.error=e.message;if(location.hash==='#investigation')draw();}}
    }
    await poll();
  }
  addEventListener('hashchange',()=>{if(location.hash!=='#investigation')stop();});
  document.addEventListener('change',event=>{if(event.target.id==='investigation-conversation')load(event.target.value);});
  document.addEventListener('submit',async event=>{
    if(event.target.id!=='investigation-form')return;
    event.preventDefault();
    const cid=state.investigation.cid||state.cur, question=document.querySelector('#investigation-question').value.trim();
    const options={max_sub_questions:Number(document.querySelector('#investigation-subquestions').value),include_contradictions:document.querySelector('#investigation-conflicts').checked};
    if(!question)return;
    state.investigation.loading=true;draw();
    try {await request('/orag-api/investigation/run',json({conversation_id:cid,question,options}));if(location.hash==='#investigation'&&cid===state.investigation.cid)await load(cid);}
    catch(e){if(cid===state.investigation.cid){state.investigation.loading=false;state.investigation.error=e.message;if(location.hash==='#investigation')draw();}}
  });
  document.addEventListener('click',async event=>{
    const button=event.target.closest('[data-investigation-select]');
    if(button){select(button.dataset.investigationSelect);return;}
    if(event.target.closest('[data-investigation-close]')){state.investigation.inspect=null;draw();return;}
    const cite=event.target.closest('[data-investigation-passage]');if(!cite)return;
    const cid=cite.dataset.investigationCid, pid=cite.dataset.investigationPassage, quote=cite.dataset.investigationQuote;
    state.investigation.inspect={loading:true};draw();
    try {const passage=await request('/orag-api/evidence/passage?conversation_id='+encodeURIComponent(cid)+'&passage_id='+encodeURIComponent(pid));if(cid===state.investigation.cid)state.investigation.inspect={passage,quote};}
    catch(e){if(cid===state.investigation.cid)state.investigation.inspect={error:e.message};}
    if(location.hash==='#investigation')draw();
  });
  return {load,stop};
}
