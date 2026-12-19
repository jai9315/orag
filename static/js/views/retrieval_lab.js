import { E } from '../dom.js';

const stageNames=[['vector','Vector'],['bm25','BM25'],['rrf','RRF'],['rerank','Reranker']];
function delta(value){return value==null?'—':value>0?`▲ +${E(value)}`:value<0?`▼ ${E(value)}`:'—';}
function stageCell(p,stage,shift){const rank=p[`${stage}_rank`], score=p[`${stage}_score`];return `<td>Rank ${rank==null?'—':E(rank)}<br>Score ${score==null?'—':E(score)}${shift?`<br>${delta(p[shift])}`:''}</td>`;}
function mapping(rows){
  if(!rows?.length)return '<p class="mu">No linked verification for this trace.</p>';
  return rows.map(c=>`<article class="card evidence-run"><span class="pl ${c.category==='contradicted'?'er':c.category==='unverified'?'wn':'ok'}">${E(c.verdict)}</span><h3>${E(c.claim)}</h3><p>${E(c.explanation)}</p>${(c.limitations||[]).map(x=>`<p class="mu sm1">${E(x)}</p>`).join('')}
    ${(c.passage_ids||[]).map(id=>`<button class="ct" data-lab-focus="${E(id)}">${E(id)}</button>`).join('')}
    ${(c.missing_passage_ids||[]).map(id=>`<p class="mu sm1">Not in this trace: ${E(id)}</p>`).join('')}</article>`).join('');
}
function inspector(inspect){
  if(!inspect)return '';
  if(inspect.loading)return '<aside class="card" role="status">Loading passage…</aside>';
  if(inspect.error)return `<aside class="card"><p class="fe">${E(inspect.error)}</p><button class="bt g" data-lab-close>Close</button></aside>`;
  return `<aside class="card source-inspector"><h2>Source inspector</h2><p>${E(inspect.passage.source)}${inspect.passage.page_number==null?'':` · page ${E(inspect.passage.page_number)}`}</p><p class="mu sm1">Full indexed passage</p><p class="source-text">${E(inspect.passage.text)}</p><button class="bt g" data-lab-close>Close</button></aside>`;
}
const benchmarkConfigs=[['vector_only','A · Vector only'],['bm25_only','B · BM25 only'],['hybrid_rrf','C · Hybrid RRF'],['hybrid_rerank','D · Hybrid rerank'],['hybrid_verification','E · Hybrid verification']];
const benchmarkDefaults=()=>({tab:'retrieval',runs:[],selected:null,loading:false,running:false,error:null,options:{configs:benchmarkConfigs.map(([id])=>id),top_k:5,max_queries:5,include_generation:false,include_contradictions:false,use_ragas:false}});
function metric(m){
  if(!m||m.value==null)return `Unavailable${m?.denominator!=null?` (n=${E(m.denominator)})`:''}`;
  return `${E(typeof m.value==='number'?m.value.toFixed(3):m.value)} (n=${E(m.denominator??'unknown')})`;
}
function excluded(total,denominator){return Number.isInteger(total)&&Number.isInteger(denominator)&&total>=denominator?E(total-denominator):'unavailable';}
function duration(v){return typeof v==='number'&&Number.isFinite(v)?E(v.toFixed(1)):'Unavailable';}
function benchmarkPanel(b,privacy){
  const opts=b.options||benchmarkDefaults().options,run=b.selected, result=run?.results, entries=Object.entries(result?.configs||{});
  const labels=[['recall_at_k','Recall@K'],['mrr','MRR'],['answer_faithfulness','Faithfulness'],['answer_relevance','Relevance'],['citation_correctness','Citation correctness'],['unsupported_claim_rate','Unsupported claim rate']];
  const textTime=value=>{if(value==null)return 'Unknown time';const time=Number(value)*1000;return Number.isFinite(time)&&Number.isFinite(new Date(time).getTime())?new Date(time).toLocaleString():'Unknown time';};
  return `<div class="pg"><h1>Retrieval Lab</h1><div class="evidence-tabs"><button class="bt g" data-lab-tab="retrieval">Retrieval trace</button><button class="bt g" data-lab-tab="bench" aria-pressed="true">Evaluation &amp; Benchmarks</button></div><p class="mu">Run the versioned synthetic dataset in an isolated temporary index. Scores are measured, not guarantees of factual correctness.</p>
  <form id="benchmark-form" class="card evidence-run"><h2>Run evaluation</h2><fieldset ${b.running?'disabled':''}><legend>Configurations</legend><div class="benchmark-options">${benchmarkConfigs.map(([id,label])=>`<label><input type="checkbox" name="benchmark-config" value="${id}" ${opts.configs.includes(id)?'checked':''}> ${E(label)}</label>`).join('')}</div>
  <label>Top K (1–10) <input class="in benchmark-number" name="top_k" type="number" min="1" max="10" required value="${E(opts.top_k)}"></label>
  <label>Maximum queries (1–10) <input class="in benchmark-number" name="max_queries" type="number" min="1" max="10" required value="${E(opts.max_queries)}"></label>
  <div class="benchmark-options"><label><input type="checkbox" name="include_generation" ${opts.include_generation?'checked':''}> Include generation &amp; grounding</label><label><input type="checkbox" name="include_contradictions" ${opts.include_contradictions?'checked':''}> Include contradiction scoring</label><label><input type="checkbox" name="use_ragas" ${opts.use_ragas?'checked':''}> Optional RAGAS exact match</label></div><p class="mu sm1">${privacy?.mode==='CLOUD'?'Reranking is unavailable in CLOUD mode. ':'Reranking requires a cached local model. '}RAGAS availability is determined when a run executes; its optional exact-match metric requires generated answers. Verification configuration E requires generation. Generation and contradiction scoring can take time and may require cloud consent.</p>
  <button class="bt" type="submit">${b.running?'Running…':'Run benchmark'}</button></fieldset></form>
  ${b.running?'<p role="status">Evaluation running; please wait…</p>':''}${b.error?`<p class="fe" role="alert">${E(b.error)}</p>`:''}
  <div class="card evidence-run"><div class="benchmark-heading"><h2>Saved runs</h2><button class="bt g" data-benchmark-refresh ${b.loading?'disabled':''}>Refresh</button></div><label for="benchmark-runs">Choose a run</label><select class="in" id="benchmark-runs"><option value="">Select a run</option>${(b.runs||[]).map(r=>`<option value="${E(r.evaluation_id)}" ${r.evaluation_id===run?.evaluation_id?'selected':''}>${E(textTime(r.created_at))} · dataset ${E(r.dataset_version)} · ${E(r.results?.metadata?.privacy_mode||'mode unavailable')} · ${E(r.status)}</option>`).join('')}</select>${b.loading?'<p role="status">Loading saved runs…</p>':''}${!(b.runs||[]).length&&!b.loading?'<p class="mu">No saved evaluations yet.</p>':''}</div>
  ${run?`<section><h2>Comparison</h2><p>Dataset ${E(run.dataset_version)} · ${E(run.status)} · privacy ${E(result?.metadata?.privacy_mode||'unavailable')} · top K ${E(result?.metadata?.top_k??'unavailable')}</p>${run.error?`<p class="fe">${E(run.error)}</p>`:''}${result?`<p class="mu">RAGAS: ${E(result.ragas_status||'unknown')} · ${result.ragas_available?'installed':'not installed'}${result.ragas_note?` · ${E(result.ragas_note)}`:''}</p><div class="tw"><table class="dt benchmark-table"><thead><tr><th>Metric</th>${entries.map(([name,row])=>`<th>${E(benchmarkConfigs.find(([id])=>id===name)?.[1]||name)}<br><span class="pl">${E(row.status||'unknown')}</span>${row.reason?`<p>${E(row.reason)}</p>`:''}</th>`).join('')}</tr></thead><tbody>${labels.map(([key,label])=>`<tr><th>${E(label)}</th>${entries.map(([,row])=>`<td>${metric(row[key])}</td>`).join('')}</tr>`).join('')}${[['precision','Contradiction precision'],['recall','Contradiction recall'],['f1','Contradiction F1']].map(([key,label])=>`<tr><th>${E(label)}</th>${entries.map(([,row])=>`<td>${metric(row.contradictions?.[key])}<br><span class="mu sm1">Scored pairs: ${E(row.contradictions?.n_pairs??'unavailable')} · skipped: ${E(row.contradictions?.skipped_case_ids?.length??'unavailable')}</span></td>`).join('')}</tr>`).join('')}${result.ragas_exact_match?`<tr><th>RAGAS exact match</th>${entries.map(([name])=>`<td>${metric(result.ragas_exact_match[name])}</td>`).join('')}</tr>`:''}<tr><th>Latency mean / p95 ms</th>${entries.map(([,row])=>`<td>${duration(row.latency?.mean_ms)} / ${duration(row.latency?.p95_ms)} (n=${E(row.latency?.count??'unavailable')})</td>`).join('')}</tr><tr><th>Counts and stage notes</th>${entries.map(([,row])=>`<td>Queries: ${E(row.n_queries??'unavailable')}<br>Excluded retrieval queries: ${excluded(row.n_queries,row.recall_at_k?.denominator)}<br>Unscored relevance queries: ${excluded(row.n_queries,row.answer_relevance?.denominator)}<br>Scored claims: ${E(row.n_claims??'unavailable')}<br>Unscored claims: ${E(row.n_claims_unscored??'unavailable')} / ${E(row.n_claims_observed??'unavailable')}<br>Citations: ${E(row.n_citations??'unavailable')}${['generation_status','verification_status','contradictions_status'].filter(k=>row[k]).map(k=>`<br>${E(k)}: ${E(row[k])}`).join('')}</td>`).join('')}</tr></tbody></table></div>`:'<p class="mu">No completed measurements are available for this run.</p>'}
  ${run.report_markdown?`<details class="card evidence-run"><summary>Markdown comparison report</summary><button class="bt g" data-benchmark-copy>Copy report</button><pre class="benchmark-report">${E(run.report_markdown)}</pre></details>`:''}</section>`:''}</div>`;
}

export function retrievalLabView(state,conversations,current,health,benchmark,privacy){
  const b=benchmark||benchmarkDefaults();
  if(b.tab==='bench')return benchmarkPanel(b,privacy);
  const cid=state.cid||current, trace=state.trace, q=trace?.query_interpretation||{}, cloud=health?.deploy_mode==='cloud';
  return `<div class="pg"><h1>Retrieval Lab</h1><div class="evidence-tabs"><button class="bt g" data-lab-tab="retrieval" aria-pressed="true">Retrieval trace</button><button class="bt g" data-lab-tab="bench">Evaluation &amp; Benchmarks</button></div><p class="mu">Native scores use different scales; rank deltas are not factual confidence.</p>
  <label for="lab-conversation">Conversation</label><select class="in" id="lab-conversation">${conversations.map(c=>`<option value="${E(c.id)}" ${c.id===cid?'selected':''}>${E(c.t)}</option>`).join('')}</select>
  <form id="lab-form" class="card evidence-run"><label for="lab-query">Query</label><input class="in" id="lab-query" required value="${E(trace?.query||'')}">
  <label for="lab-count">Results (1–10)</label><input class="in" id="lab-count" type="number" min="1" max="10" value="${E(q.n_results||5)}">
  <label for="lab-source">Source filter</label><select class="in" id="lab-source"><option value="">All sources</option>${(state.docs||[]).map(d=>`<option value="${E(d.filename)}" ${q.source_filter===d.filename?'selected':''}>${E(d.filename)}</option>`).join('')}</select>
  <label><input type="checkbox" id="lab-rerank" ${q.use_reranker!==false&&!cloud?'checked':''} ${cloud?'disabled':''}> Reranker ${cloud?'(unavailable in cloud mode)':''}</label>
  <button class="bt" ${state.loading?'disabled':''}>Run retrieval</button></form>
  <label for="lab-verification">Saved verification</label><select class="in" id="lab-verification"><option value="">No linked verification</option>${(state.verifications||[]).map(v=>`<option value="${E(v.id)}" ${state.verificationId===v.id?'selected':''}>${E(v.question||'Custom claims')} · ${v.trace_available?'saved trace':'no saved trace'}</option>`).join('')}</select>
  ${state.loading?'<p role="status">Loading…</p>':''}${state.error?`<p class="fe">${E(state.error)}</p>`:''}${(state.limitations||[]).map(x=>`<p class="mu">${E(x)}</p>`).join('')}
  ${trace?`<section class="card evidence-run"><h2>Query interpretation &amp; scope</h2><p>Query: ${E(q.raw_query)}</p><p>BM25 terms: ${(q.bm25_terms||[]).map(E).join(', ')||'None'}</p><p>Filter: ${E(q.source_filter||'All sources')} · Indexed: ${E(q.total_indexed_documents??'unknown')} documents, ${E(q.total_indexed_chunks??'unknown')} chunks</p><p>Searched documents: ${(q.searched_documents||[]).map(E).join(', ')||'None available'}</p><div class="evidence-summary">${stageNames.map(([key,label])=>`<span class="pl" title="${E(trace.stages_executed?.[key]?.reason||'')}">${E(label)}: ${E(trace.stages_executed?.[key]?.status||'unknown')}</span>`).join('')}</div></section>
  <div class="contradiction-layout"><div><div class="tw"><table><thead><tr><th>Passage / source / page</th><th>Vector</th><th>BM25</th><th>RRF<br>Vector / BM25 shift</th><th>Rerank<br>RRF shift</th><th>Why selected</th></tr></thead><tbody>${(trace.passage_traces||[]).map(p=>`<tr data-lab-row="${E(p.passage_id)}"><td><strong>${E(p.source)}</strong>${p.page_number==null?'':` · page ${E(p.page_number)}`}<br>${E(p.passage_id)}<p>${E(p.snippet)}</p><button class="bt g" data-lab-inspect="${E(p.passage_id)}">Inspect passage</button></td>${stageCell(p,'vector')}${stageCell(p,'bm25')}${stageCell(p,'rrf')}<td>Rank ${p.rerank_rank==null?'—':E(p.rerank_rank)}<br>Score ${p.rerank_score==null?'—':E(p.rerank_score)}<br>${delta(p.rrf_to_rerank_delta)}</td><td>${p.selected?'Selected':'Not selected'}<br>Vector → RRF ${delta(p.vector_to_rrf_delta)}<br>BM25 → RRF ${delta(p.bm25_to_rrf_delta)}<ul>${(p.selection_explanation||[]).map(x=>`<li>${E(x)}</li>`).join('')}</ul></td></tr>`).join('')}</tbody></table></div><h2>Evidence-to-answer mapping</h2>${mapping(state.mapping)}</div>${inspector(state.inspect)}</div>`:`<h2>Evidence-to-answer mapping</h2>${mapping(state.mapping)}<p class="mu">Run a search or select a saved verification.</p>`}</div>`;
}
export function setupRetrievalLab({state,request,json,draw,toast}){
  let generation=0;
  let benchmarkGeneration=0;
  function bench(){return state.benchmark||(state.benchmark=benchmarkDefaults());}
  async function loadBenchmarks(){
    const b=bench(), token=++benchmarkGeneration,epoch=state.epoch;b.loading=true;b.error=null;if(location.hash==='#debug'&&b.tab==='bench')draw();
    try{const runs=await request('/orag-api/evaluation/results');if(token!==benchmarkGeneration||epoch!==state.epoch)return;b.runs=runs;b.loading=false;if(location.hash==='#debug'&&b.tab==='bench')draw();}
    catch(e){if(token!==benchmarkGeneration||epoch!==state.epoch)return;b.loading=false;b.error=e.message;if(location.hash==='#debug'&&b.tab==='bench')draw();}
  }
  async function selectBenchmark(id){
    const b=bench(), token=++benchmarkGeneration,epoch=state.epoch;b.loading=true;b.error=null;if(!id){b.selected=null;b.loading=false;draw();return;}draw();
    try{const run=await request('/orag-api/evaluation/results/'+encodeURIComponent(id));if(token!==benchmarkGeneration||epoch!==state.epoch)return;b.selected=run;b.loading=false;if(location.hash==='#debug'&&b.tab==='bench')draw();}
    catch(e){if(token!==benchmarkGeneration||epoch!==state.epoch)return;b.loading=false;b.error=e.message;if(location.hash==='#debug'&&b.tab==='bench')draw();}
  }

  async function load(cid,id=null){
    const token=++generation;
    state.lab={cid,docs:[],verifications:[],trace:null,mapping:[],verificationId:null,inspect:null,loading:true,error:null,limitations:[]};if(location.hash==='#debug')draw();
    try{const [docs,verifications]=await Promise.all([request('/orag-api/documents?conversation_id='+encodeURIComponent(cid)),request('/orag-api/evidence/verifications?conversation_id='+encodeURIComponent(cid))]);
      if(token!==generation)return;Object.assign(state.lab,{docs,verifications,loading:false});if(location.hash==='#debug')draw();if(id)await openSaved(id,token);
    }catch(e){if(token===generation){state.lab.loading=false;state.lab.error=e.message;if(location.hash==='#debug')draw();}}
  }
  async function openSaved(id,token=++generation){
    const cid=state.lab.cid;state.lab.loading=true;state.lab.error=null;state.lab.verificationId=id;if(location.hash==='#debug')draw();
    try{const data=await request('/orag-api/debug/trace/'+encodeURIComponent(id));if(token!==generation||cid!==state.lab.cid)return;
      Object.assign(state.lab,{trace:data.trace,mapping:data.claim_evidence_map,limitations:data.limitations,loading:false});if(location.hash==='#debug')draw();
    }catch(e){if(token===generation){state.lab.loading=false;state.lab.error=e.message;if(location.hash==='#debug')draw();}}
  }
  document.addEventListener('change',e=>{
    if(e.target.id==='benchmark-runs'){selectBenchmark(e.target.value);return;}
    if(e.target.id==='lab-conversation')load(e.target.value);
    if(e.target.id==='lab-verification'){if(e.target.value)openSaved(e.target.value);else{state.lab.verificationId=null;state.lab.mapping=[];state.lab.limitations=[];draw();}}
  });
  document.addEventListener('submit',async e=>{
    if(e.target.id==='benchmark-form'){
      e.preventDefault();const form=e.target,b=bench();if(b.running)return;
      const configs=[...form.querySelectorAll('[name="benchmark-config"]:checked')].map(x=>x.value);
      const top_k=Number(form.elements.top_k.value),max_queries=Number(form.elements.max_queries.value);
      if(!configs.length||!Number.isInteger(top_k)||top_k<1||top_k>10||!Number.isInteger(max_queries)||max_queries<1||max_queries>10){b.error='Select at least one configuration and use values from 1 to 10.';draw();return;}
      b.options={configs,top_k,max_queries,include_generation:form.elements.include_generation.checked,include_contradictions:form.elements.include_contradictions.checked,use_ragas:form.elements.use_ragas.checked};
      const epoch=state.epoch;b.running=true;b.error=null;draw();
      try{const run=await request('/orag-api/evaluation/run',json(b.options));if(epoch!==state.epoch)return;b.selected=run;b.running=false;await loadBenchmarks();}
      catch(error){if(epoch!==state.epoch)return;b.running=false;await loadBenchmarks();b.error=error.message;if(location.hash==='#debug'&&b.tab==='bench')draw();}
      return;
    }
    if(e.target.id!=='lab-form')return;e.preventDefault();
    const cid=state.lab.cid, question=document.querySelector('#lab-query').value.trim(), n_results=Number(document.querySelector('#lab-count').value), source_filter=document.querySelector('#lab-source').value||null, use_reranker=document.querySelector('#lab-rerank').checked;
    if(!question)return;const token=++generation;state.lab.loading=true;draw();
    try{const data=await request('/orag-api/debug/search',json({conversation_id:cid,question,n_results,source_filter,use_reranker,verification_id:state.lab.verificationId}));if(token!==generation||cid!==state.lab.cid)return;Object.assign(state.lab,{trace:data,mapping:data.claim_evidence_map,loading:false,error:null,limitations:[]});draw();}
    catch(error){if(token===generation){state.lab.loading=false;state.lab.error=error.message;draw();}}
  });
  document.addEventListener('click',async e=>{
    const tab=e.target.closest('[data-lab-tab]');if(tab){const b=bench();b.tab=tab.dataset.labTab;draw();if(b.tab==='bench')await loadBenchmarks();return;}
    if(e.target.closest('[data-benchmark-refresh]')){await loadBenchmarks();return;}
    if(e.target.closest('[data-benchmark-copy]')){try{if(!navigator.clipboard?.writeText)throw Error('Clipboard unavailable');await navigator.clipboard.writeText(bench().selected?.report_markdown||'');toast('Report copied.');}catch(error){toast('Copy unavailable; select the report text to copy.');}return;}
    const jump=e.target.closest('[data-lab-id]');if(jump){location.hash='debug';await load(jump.dataset.labCid,jump.dataset.labId);return;}
    const focus=e.target.closest('[data-lab-focus]');if(focus){const row=[...document.querySelectorAll('[data-lab-row]')].find(x=>x.dataset.labRow===focus.dataset.labFocus);row?.scrollIntoView({behavior:'smooth',block:'center'});return;}
    if(e.target.closest('[data-lab-close]')){state.lab.inspect=null;draw();return;}
    const inspect=e.target.closest('[data-lab-inspect]');if(!inspect)return;
    const cid=state.lab.cid,pid=inspect.dataset.labInspect;state.lab.inspect={loading:true};draw();
    try{const passage=await request('/orag-api/evidence/passage?conversation_id='+encodeURIComponent(cid)+'&passage_id='+encodeURIComponent(pid));if(cid===state.lab.cid)state.lab.inspect={passage};}
    catch(error){if(cid===state.lab.cid)state.lab.inspect={error:error.message};}if(location.hash==='#debug')draw();
  });
  return {load};
}
