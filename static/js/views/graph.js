import { E } from '../dom.js';

const types=['ORGANIZATION','PERSON','PRODUCT','TECHNOLOGY','CONCEPT','DOCUMENT','EVENT','LOCATION'];
const colors={ORGANIZATION:'#7a9c8d',PERSON:'#c49e86',PRODUCT:'#94a6bb',TECHNOLOGY:'#a89abb',CONCEPT:'#b7aa82',DOCUMENT:'#93a19b',EVENT:'#b59a9a',LOCATION:'#8da9a3'};
function inspector(detail, graph){
  if(!detail)return '<p class="mu">Select a node or edge to inspect its sources.</p>';
  if(detail.loading)return '<p role="status">Loading source evidence…</p>';
  if(detail.error)return `<p class="fe">${E(detail.error)}</p>`;
  if(detail.entity){const n=detail.entity;const names=Object.fromEntries((graph.nodes||[]).map(x=>[x.entity_id,x.name]));
    return `<h2>${E(n.name)}</h2><span class="pl">${E(n.type)}</span><p>Aliases: ${n.aliases?.length?n.aliases.map(E).join(', '):'None'}</p><p>Supporting documents: ${(n.supporting_documents||[]).map(E).join(', ')||'None available'}</p>
      ${n.stale_evidence_count?`<p class="mu">${E(n.stale_evidence_count)} stale evidence reference(s) unavailable.</p>`:''}
      <h3>Extracted document claims</h3>${(n.relationships||[]).map(r=>`<p>${E(names[r.source_entity_id]||r.source_entity_id)} → ${E(r.relation)} → ${E(names[r.target_entity_id]||r.target_entity_id)}</p>`).join('')}
      <h3>Supporting passages</h3>${(n.supporting_passages||[]).map(ref=>`<div class="sr"><strong>${E(ref.source)}</strong>${ref.page_number==null?'':` · page ${E(ref.page_number)}`}<blockquote><mark>${E(ref.quote)}</mark></blockquote><p class="source-text">${E(ref.snippet)}</p></div>`).join('')}`;}
  if(detail.edge){return `<h2>Extracted document claim</h2><p>${E(detail.edge.relation)}</p>${detail.stale?`<p class="mu">${E(detail.stale)} stale reference(s) unavailable.</p>`:''}${(detail.refs||[]).map(ref=>`<div class="sr"><strong>${E(ref.source)}</strong>${ref.page_number==null?'':` · page ${E(ref.page_number)}`}<blockquote><mark>${E(ref.quote)}</mark></blockquote><p class="source-text">${E(ref.snippet)}</p></div>`).join('')}`;}
  return '';
}
export function graphView(state,conversations,current){
  const cid=state.cid||current, graph=state.payload||{}, filters=state.filters||{};
  return `<div class="pg"><h1>Knowledge Graph</h1><p class="mu">Relationships are extracted document claims, not independently verified facts.</p>
    <label for="graph-conversation">Conversation</label><select id="graph-conversation" class="in">${conversations.map(c=>`<option value="${E(c.id)}" ${c.id===cid?'selected':''}>${E(c.t)}</option>`).join('')}</select>
    <div class="evidence-summary"><button class="bt" data-graph-build ${state.loading?'disabled':''}>Build / Refresh Graph</button><span class="pl">Nodes: ${E(graph.stats?.node_count??0)}</span><span class="pl">Edges: ${E(graph.stats?.edge_count??0)}</span><span class="pl">Cross-document entities: ${E(graph.stats?.cross_document_entities??0)}</span></div>
    ${state.loading?'<p role="status">Working…</p>':''}${state.error?`<p class="fe">${E(state.error)}</p>`:''}${(graph.limitations||[]).map(x=>`<p class="mu sm1">${E(x)}</p>`).join('')}
    <div class="fl"><input class="in" id="graph-search" placeholder="Search entities" value="${E(filters.query||'')}"><select class="in" id="graph-type"><option value="">All entity types</option>${types.map(t=>`<option value="${E(t)}" ${filters.type===t?'selected':''}>${E(t)}</option>`).join('')}</select><label><input type="checkbox" id="graph-cross" ${filters.cross?'checked':''}> Cross-document only</label><button class="bt g" data-graph-zoom="in">Zoom in</button><button class="bt g" data-graph-zoom="out">Zoom out</button><button class="bt g" data-graph-zoom="reset">Reset view</button></div>
    ${!graph.built?'<p class="mu">No graph built for this conversation. Build one to begin.</p>':!(graph.nodes||[]).length?'<p class="mu">No grounded relationships were found in the sampled passages.</p>':''}
    <div class="graph-layout"><div><div id="graph-canvas" aria-label="Interactive knowledge graph"></div><p class="mu sm1">Drag nodes or canvas to pan; scroll to zoom. Select a node or edge to inspect.</p></div><aside class="card graph-inspector" aria-label="Graph inspector">${inspector(state.detail,graph)}</aside></div></div>`;
}
export function setupGraph({state,request,json,draw}){
  let cy=null,token=0,viewport=null;
  function destroy(){if(cy){try{viewport={zoom:cy.zoom(),pan:cy.pan()};cy.destroy();}catch(e){}cy=null;}}
  function filter(){if(!cy)return;const f=state.graph.filters||{}, q=(f.query||'').toLowerCase();
    cy.nodes().forEach(n=>{const d=n.data();const show=(!q||(d.name+' '+d.aliases.join(' ')).toLowerCase().includes(q))&&(!f.type||d.type===f.type)&&(!f.cross||d.cross);n.style('display',show?'element':'none');});
    cy.edges().forEach(e=>e.style('display',e.source().style('display')!=='none'&&e.target().style('display')!=='none'?'element':'none'));
  }
  function mount(){
    destroy();if(location.hash!=='#graph')return;
    const container=document.querySelector('#graph-canvas'),payload=state.graph.payload;
    if(!container||!payload?.built||!payload.nodes?.length)return;
    if(typeof window.cytoscape!=='function'){container.textContent='Graph renderer unavailable.';return;}
    const nodes=payload.nodes.map(n=>({data:{id:n.entity_id,name:n.name,type:n.type,aliases:n.aliases||[],cross:!!n.cross_document,color:colors[n.type]||'#999'}}));
    const edges=payload.edges.map(e=>({data:{id:e.edge_id,source:e.source_entity_id,target:e.target_entity_id,label:e.relation}}));
    cy=window.cytoscape({container,elements:[...nodes,...edges],layout:{name:'grid',padding:35},minZoom:.3,maxZoom:3,
      style:[{selector:'node',style:{label:'data(name)','background-color':'data(color)',color:'#e8e3df','font-size':11,'text-valign':'center','text-halign':'center','text-wrap':'wrap','text-max-width':85,width:35,height:35,'text-background-color':'#171717','text-background-opacity':.85,'text-background-padding':2}},
      {selector:'edge',style:{label:'data(label)',width:1.5,'line-color':'#898581','target-arrow-color':'#898581','target-arrow-shape':'triangle','curve-style':'bezier',color:'#d6ceca','font-size':9,'text-rotation':'autorotate','text-background-color':'#171717','text-background-opacity':.9,'text-background-padding':2}}]});
    if(viewport){cy.zoom(viewport.zoom);cy.pan(viewport.pan);}else cy.fit(undefined,35);
    cy.on('tap','node',event=>inspectNode(event.target.id()));
    cy.on('tap','edge',event=>inspectEdge(event.target.id()));filter();
  }
  async function load(cid){const requestToken=++token;destroy();viewport=null;state.graph={cid,payload:null,filters:{query:'',type:'',cross:false},detail:null,loading:true,error:null};if(location.hash==='#graph')draw();
    try{const payload=await request('/orag-api/knowledge-graph?conversation_id='+encodeURIComponent(cid));if(requestToken!==token)return;Object.assign(state.graph,{payload,loading:false});if(location.hash==='#graph')draw();}
    catch(error){if(requestToken===token){state.graph.loading=false;state.graph.error=error.message;if(location.hash==='#graph')draw();}}
  }
  async function inspectNode(id){const cid=state.graph.cid,requestToken=++token;state.graph.detail={loading:true};draw();
    try{const entity=await request('/orag-api/knowledge-graph/entities/'+encodeURIComponent(id)+'?conversation_id='+encodeURIComponent(cid));if(requestToken===token&&cid===state.graph.cid)state.graph.detail={entity};}
    catch(error){if(requestToken===token&&cid===state.graph.cid)state.graph.detail={error:error.message};}if(location.hash==='#graph')draw();}
  async function inspectEdge(id){const cid=state.graph.cid,edge=state.graph.payload?.edges.find(x=>x.edge_id===id),requestToken=++token;if(!edge)return;
    state.graph.detail={loading:true};draw();const refs=[], list=edge.evidence_refs||[];let stale=0;
    for(const ref of list){try{const p=await request('/orag-api/evidence/passage?conversation_id='+encodeURIComponent(cid)+'&passage_id='+encodeURIComponent(ref.passage_id));if(p.source===ref.source&&p.text.includes(ref.quote))refs.push({...ref,page_number:p.page_number,snippet:p.text});else stale++;}catch(e){stale++;}}
    if(requestToken===token&&cid===state.graph.cid)state.graph.detail={edge,refs,stale};if(location.hash==='#graph')draw();}
  document.addEventListener('change',e=>{if(e.target.id==='graph-conversation')load(e.target.value);else if(e.target.id==='graph-type'){state.graph.filters.type=e.target.value;filter();}else if(e.target.id==='graph-cross'){state.graph.filters.cross=e.target.checked;filter();}});
  document.addEventListener('input',e=>{if(e.target.id==='graph-search'){state.graph.filters.query=e.target.value;filter();}});
  document.addEventListener('click',async e=>{
    const zoom=e.target.closest('[data-graph-zoom]');if(zoom&&cy){const action=zoom.dataset.graphZoom;if(action==='reset'){cy.fit(undefined,35);viewport=null;}else cy.zoom({level:cy.zoom()*(action==='in'?1.2:1/1.2),renderedPosition:{x:cy.width()/2,y:cy.height()/2}});return;}
    if(!e.target.closest('[data-graph-build]'))return;const cid=state.graph.cid,requestToken=++token;state.graph.loading=true;state.graph.error=null;draw();
    try{const payload=await request('/orag-api/knowledge-graph/build',json({conversation_id:cid}));if(requestToken===token&&cid===state.graph.cid)Object.assign(state.graph,{payload,loading:false,detail:null});}
    catch(error){if(requestToken===token&&cid===state.graph.cid){state.graph.loading=false;state.graph.error=error.message;}}if(location.hash==='#graph')draw();
  });
  addEventListener('hashchange',()=>{if(location.hash!=='#graph'){token++;destroy();}});
  return {load,mount};
}
