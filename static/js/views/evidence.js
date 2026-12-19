import { E } from '../dom.js';
import { contradictionsView } from './contradictions.js';

const statuses = [
  ['SUPPORTED', 'Supported', 'ok'], ['PARTIALLY_SUPPORTED', 'Partially supported', 'ac'],
  ['CONTRADICTED', 'Contradicted', 'er'], ['INSUFFICIENT_EVIDENCE', 'Insufficient evidence', 'wn']
];

function summary(run) {
  return `<div class="evidence-summary">${statuses.map(([key, label, css]) =>
    `<span class="pl ${css}">${E(label)}: ${E(run.summary?.[key] ?? 0)}</span>`).join(' ')}</div>`;
}

function cards(run) {
  const notes = (run.limitations || []).map(x => `<p class="mu">${E(x)}</p>`).join('');
  return notes + (run.claims || []).map(item => {
    const status = statuses.find(x => x[0] === item.verdict) || statuses[3];
    const quotes = (item.evidence || []).map(ref => {
      const scores = ref.retrieval_scores || {};
      return `<div class="sr"><strong>${E(ref.source)}</strong>${ref.page_number == null ? '' : ` · page ${E(ref.page_number)}`}
        <blockquote>${E(ref.quote)}</blockquote>
        <p class="mu sm1">Retrieval relevance (not factual confidence): ${['vector','bm25','rrf','rerank'].map(k => `${E(k)}: ${scores[k] == null ? 'unavailable' : E(scores[k])}`).join(' · ')}</p></div>`;
    }).join('');
    return `<article class="card evidence-card"><span class="pl ${status[2]}">${E(status[1])}</span>
      <h2>${E(item.claim)}</h2><p>${E(item.explanation)}</p>${quotes}
      ${(item.limitations || []).map(note => `<p class="mu sm1">${E(note)}</p>`).join('')}</article>`;
  }).join('') || '<p class="mu">No claims were verified in this run.</p>';
}

export function evidenceView(state, conversations, current) {
  const selected = state.cid || current;
  return `<div class="pg"><div class="hd"><div><h1>Evidence Explorer</h1>
    <p class="mu">Model verdicts are fallible. Retrieval relevance is not factual confidence.</p></div></div>
    <label for="evidence-conversation">Conversation</label>
    <select id="evidence-conversation" class="in">${conversations.map(c =>
      `<option value="${E(c.id)}" ${c.id === selected ? 'selected' : ''}>${E(c.t)}</option>`).join('')}</select>
    <nav class="evidence-tabs" aria-label="Evidence sections"><button class="bt g" data-evidence-tab="verification" aria-pressed="${state.tab !== 'contradictions'}">Verification</button>
    <button class="bt g" data-evidence-tab="contradictions" aria-pressed="${state.tab === 'contradictions'}">Contradictions</button></nav>
    ${state.tab === 'contradictions' ? contradictionsView(state) : `<form id="evidence-form" style="margin:16px 0"><label for="evidence-claims">Claims to verify (one per line)</label>
    <textarea id="evidence-claims" class="in" rows="4" maxlength="64000" required></textarea>
    <button class="bt" style="margin-top:8px" ${state.loading ? 'disabled' : ''}>Verify claims</button></form>
    ${state.runs?.length ? state.runs.map((run, i) => `<details class="card evidence-run" ${i === 0 ? 'open' : ''}>
      <summary>${E(run.question || 'Custom claims')} · ${E(new Date(run.created_at * 1000).toLocaleString())}</summary>
      <button class="bt g" data-lab-id="${E(run.id)}" data-lab-cid="${E(run.conversation_id)}">Inspect retrieval</button>
      ${summary(run)}${cards(run)}</details>`).join('') : (!state.loading ? '<p class="mu">No saved verification runs for this conversation.</p>' : '')}`}
    ${state.loading ? '<p role="status">Working…</p>' : ''}${state.error ? `<p class="fe">${E(state.error)}</p>` : ''}</div>`;
}

export function setupEvidence({ state, request, json, draw, saveConversation, toast }) {
  async function load(cid) {
    if (!cid) return;
    const tab = state.evidence.tab || 'verification';
    state.evidence = {cid, tab, runs: [], contradictions: [], inspect: null, loading: true, error: null};
    if (location.hash === '#evidence') draw();
    try {
      const [runs, contradictions] = await Promise.all([
        request('/orag-api/evidence/verifications?conversation_id=' + encodeURIComponent(cid)),
        request('/orag-api/evidence/contradictions?conversation_id=' + encodeURIComponent(cid))]);
      if (state.evidence.cid === cid) Object.assign(state.evidence, {runs, contradictions, loading: false, error: null});
    } catch (error) {
      if (state.evidence.cid === cid) Object.assign(state.evidence, {loading: false, error: error.message});
    }
    if (location.hash === '#evidence') draw();
  }
  document.addEventListener('change', event => {
    if (event.target.id === 'evidence-conversation') load(event.target.value);
  });
  document.addEventListener('submit', async event => {
    if (event.target.id !== 'evidence-form') return;
    event.preventDefault();
    const claims = document.querySelector('#evidence-claims').value.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    if (!claims.length) return;
    if (claims.length > 32 || claims.some(c => c.length > 2000)) { toast('Use up to 32 claims of at most 2000 characters each.'); return; }
    const cid = state.evidence.cid || state.cur;
    state.evidence.loading = true; state.evidence.error = null; draw();
    try {
      await request('/orag-api/evidence/verify', json({conversation_id: cid, claims}));
      await load(cid);
    } catch (error) {
      if (state.evidence.cid === cid) {state.evidence.loading = false; state.evidence.error = error.message;}
      if (location.hash === '#evidence') draw();
    }
  });
  document.addEventListener('submit', async event => {
    if (event.target.id !== 'contradictions-form') return;
    event.preventDefault();
    const cid = state.evidence.cid || state.cur;
    const topic = document.querySelector('#contradiction-topic').value.trim() || null;
    state.evidence.loading = true; state.evidence.error = null; draw();
    try {
      await request('/orag-api/evidence/contradictions', json({conversation_id: cid, topic}));
      await load(cid);
    } catch (error) {
      if (state.evidence.cid === cid) {state.evidence.loading = false; state.evidence.error = error.message;}
      if (location.hash === '#evidence') draw();
    }
  });
  document.addEventListener('click', async event => {
    const tab = event.target.closest('[data-evidence-tab]');
    if (tab) {state.evidence.tab = tab.dataset.evidenceTab; state.evidence.inspect = null; draw(); return;}
    if (event.target.closest('[data-inspect-close]')) {state.evidence.inspect = null; draw(); return;}
    const inspect = event.target.closest('[data-inspect-passage]');
    if (inspect) {
      const cid = inspect.dataset.inspectCid, pid = inspect.dataset.inspectPassage, quote = inspect.dataset.inspectQuote;
      state.evidence.inspect = {loading: true}; draw();
      try {
        const passage = await request('/orag-api/evidence/passage?conversation_id=' + encodeURIComponent(cid) + '&passage_id=' + encodeURIComponent(pid));
        if (state.evidence.cid === cid) state.evidence.inspect = {passage, quote};
      } catch (error) {if (state.evidence.cid === cid) state.evidence.inspect = {error: error.message};}
      if (location.hash === '#evidence') draw();
      return;
    }
    const button = event.target.closest('[data-evidence-answer]');
    if (!button) return;
    const conversation = state.convs.find(c => c.id === state.cur);
    const index = Number(button.dataset.evidenceAnswer);
    const message = conversation?.m[index];
    const question = message?.question || conversation?.m.slice(0, index).reverse().find(m => m.r === 'u')?.t;
    if (!message || !question) {toast('The original question is unavailable.'); return;}
    button.disabled = true; button.textContent = 'Verifying…';
    try {
      const hints = (message.c || []).filter(c => c.passage_id).map(c => ({passage_id: c.passage_id}));
      const result = await request('/orag-api/evidence/verify', json({conversation_id: conversation.id,
        question, answer: message.answer || message.t, retrieved_chunks: hints}));
      message.verification = result;
      await saveConversation(conversation);
      toast('Verification saved in Evidence Explorer.');
      if (state.cur === conversation.id && location.hash === '#chat') draw();
    } catch (error) {toast(error.message); button.disabled = false; button.textContent = 'Verify claims';}
  });
  return { load };
}
