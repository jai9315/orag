import { E } from '../dom.js';

export function processingLabel(s) {
  if (!s) return 'Processing mode unavailable';
  if (s.mode === 'PRIVATE') return 'PRIVATE · Local Only';
  if (s.mode === 'HYBRID') return s.external_processing_active ? 'HYBRID · Local + Cloud Consented' : 'HYBRID · Local Only (Cloud Blocked)';
  if (s.mode === 'CLOUD') return 'CLOUD · External Processing';
  return 'Processing mode unavailable';
}

export function privacyView(s) {
  if (!s) return '<div class="pg"><h1>Privacy &amp; processing</h1><p>Loading privacy status…</p><button class="bt g" data-privacy-reload>Retry</button></div>';
  const cap=s.capabilities||{}, docs=s.indexed_documents||{};
  const names={llm:'LLM',embeddings:'Embeddings',reranker:'Reranker',ocr:'OCR',audio_stt:'Audio STT',storage:'Storage'};
  const locations={local:'Local',external:'External',blocked_pending_consent:'Blocked — Consent Required'};
  const modes=['PRIVATE','HYBRID','CLOUD'];
  const reason=m=>m!=='CLOUD'&&!cap.local_stack_available?'Local Chroma and Sentence-Transformers dependencies are unavailable.':m==='CLOUD'&&docs.local?'Local-indexed documents exist; remove them before switching.':m!=='CLOUD'&&docs.cloud?'Cloud-indexed documents exist; remove them before switching.':'';
  return `<div class="pg privacy-page"><div class="hd"><div><h1>Privacy &amp; processing</h1><p class="mu">Choose where processing happens. Server default: ${E(s.server_default_mode)}</p></div><button class="bt g" data-privacy-reload>Refresh</button></div>
  <div class="card"><h2>Processing mode</h2><form id="privacy-form"><div class="privacy-modes">${modes.map(m=>{const r=reason(m);return `<label class="privacy-mode"><input type="radio" name="privacy-mode" value="${m}" ${s.mode===m?'checked':''} ${r?'disabled':''}> <strong>${m}</strong><p class="mu sm1">${E(r||({'PRIVATE':'Local processing only.','HYBRID':'Local retrieval; Groq requires your consent.','CLOUD':'Groq and Gemini process content externally.'}[m]))}</p></label>`}).join('')}</div>
  <p class="mu sm1">Groq key: ${cap.cloud_llm_configured?'configured':'not configured'} · Gemini key: ${cap.cloud_embeddings_configured?'configured':'not configured'}. Key presence does not confirm service availability. Cached local models and OCR/Whisper dependencies must also be installed.</p><h2>Hybrid cloud consent</h2><p class="mu">Groq LLM receives questions, conversation history and retrieved document passages. Groq Whisper receives uploaded audio or video. Consent can be revoked at any time.</p>
  <p><label><input type="checkbox" id="privacy-llm" ${s.allow_cloud_llm?'checked':''}> Allow Groq LLM processing</label></p><p><label><input type="checkbox" id="privacy-stt" ${s.allow_cloud_stt?'checked':''}> Allow Groq Whisper transcription</label></p><button class="bt" type="submit">Save privacy settings</button><span id="privacy-message" role="status"></span></form></div>
  <h2>Component execution</h2><div class="tw"><table class="dt"><thead><tr><th>Component</th><th>Location</th><th>Provider</th></tr></thead><tbody>${Object.entries(names).map(([key,name])=>{const item=s.execution_map?.[key]||{};return `<tr><td>${E(name)}</td><td>${E(locations[item.location]||'Unavailable')}</td><td>${E(item.provider||'Unavailable')}</td></tr>`}).join('')}</tbody></table></div>
  <h2>Recent privacy audit</h2><p class="mu">Metadata only; document text is not recorded here. Application controls are not an OS firewall; use network isolation for strict air-gapped environments.</p><div class="tw"><table class="dt"><thead><tr><th>Time</th><th>Decision</th><th>Action</th><th>Provider</th><th>Mode</th></tr></thead><tbody>${(s.audit_log||[]).map(a=>`<tr><td>${E(Number.isFinite(Number(a.created_at))?new Date(Number(a.created_at)*1000).toLocaleString():'Unknown')}</td><td>${a.allowed?'Allowed':'Blocked'}</td><td>${E(a.action)}</td><td>${E(a.provider)}</td><td>${E(a.mode)}</td></tr>`).join('')||'<tr><td colspan="5">No recorded events.</td></tr>'}</tbody></table></div></div>`;
}

export function setupPrivacy({state, request, draw, toast}) {
  async function load() { try { state.privacy=await request('/orag-api/privacy/status'); draw(); } catch(e) { toast(e.message); } }
  document.addEventListener('click', e=>{if(e.target.closest('[data-privacy-reload]'))load();});
  document.addEventListener('submit',async e=>{
    if(e.target.id!=='privacy-form')return;
    e.preventDefault(); const form=e.target, mode=form.querySelector('[name="privacy-mode"]:checked')?.value;
    if(!mode){toast('Select an available mode.');return;}
    const button=form.querySelector('button[type="submit"]');button.disabled=true;
    try { state.privacy=await request('/orag-api/privacy/mode',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,allow_cloud_llm:form.querySelector('#privacy-llm').checked,allow_cloud_stt:form.querySelector('#privacy-stt').checked})});draw();toast('Privacy settings saved.'); }
    catch(err){const message=document.querySelector('#privacy-message');if(message)message.textContent=err.message;}
    finally{button.disabled=false;}
  });
  function consentRequired(data){
    const overlay=document.createElement('div');overlay.className='mo';
    const box=document.createElement('div');box.className='md';box.setAttribute('role','dialog');box.setAttribute('aria-modal','true');
    const title=document.createElement('h2');title.textContent='External processing requires consent';
    const detail=document.createElement('p');detail.textContent=[data.provider,data.capability,data.disclosure].filter(x=>typeof x==='string').join(' · ');
    const review=document.createElement('button');review.className='bt';review.textContent='Review / Grant Consent';
    review.onclick=()=>{overlay.remove();if(location.hash==='#privacy')load();else location.hash='privacy';};
    const cancel=document.createElement('button');cancel.className='bt g';cancel.textContent='Keep Local / Cancel';cancel.onclick=()=>overlay.remove();
    box.append(title,detail,review,cancel);overlay.append(box);document.body.append(overlay);
  }
  return {load,consentRequired};
}
