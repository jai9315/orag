import { E } from '../dom.js';

function evidenceSide(side, cid, index) {
  return `<section class="conflict-side"><h3>Source ${index === 0 ? 'A' : 'B'}</h3><p>${E(side.claim)}</p>
    ${(side.evidence || []).map(ref => `<div class="sr"><strong>${E(ref.source)}</strong>${ref.page_number == null ? '' : ` · page ${E(ref.page_number)}`}
      <blockquote><mark>${E(ref.quote)}</mark></blockquote>
      <button class="bt g" data-inspect-passage="${E(ref.passage_id)}" data-inspect-quote="${E(ref.quote)}" data-inspect-cid="${E(cid)}">Inspect source</button></div>`).join('')}</section>`;
}

function conflictCard(conflict, cid) {
  return `<article class="card evidence-card"><span class="pl wn">${E(conflict.conflict_type)}</span>
    <h2>${E(conflict.description)}</h2><p>${E(conflict.explanation)}</p>
    <div class="conflict-sides">${(conflict.sides || []).map((side, i) => evidenceSide(side, cid, i)).join('')}</div></article>`;
}

function inspector(inspect) {
  if (!inspect) return '';
  if (inspect.loading) return '<aside class="card" role="status">Loading source…</aside>';
  if (inspect.error) return `<aside class="card"><p class="fe">${E(inspect.error)}</p><button class="bt g" data-inspect-close>Close</button></aside>`;
  const text = String(inspect.passage.text || ''), quote = inspect.quote || '', pos = quote ? text.indexOf(quote) : -1;
  const body = pos < 0 ? E(text) : E(text.slice(0, pos)) + '<mark>' + E(quote) + '</mark>' + E(text.slice(pos + quote.length));
  return `<aside class="card source-inspector" aria-label="Source inspector"><h2>Source inspector</h2><p><strong>${E(inspect.passage.source)}</strong>${inspect.passage.page_number == null ? '' : ` · page ${E(inspect.passage.page_number)}`}</p>
    <p class="mu sm1">Full indexed passage${pos < 0 ? ' · saved quote no longer matches this passage' : ''}</p>
    <p class="source-text">${body}</p><button class="bt g" data-inspect-close>Close</button></aside>`;
}

export function contradictionsView(state) {
  const runs = state.contradictions || [];
  return `<form id="contradictions-form" style="margin:16px 0"><label for="contradiction-topic">Topic (optional; leave empty for a full scan)</label>
    <input class="in" id="contradiction-topic" maxlength="500" placeholder="All documents">
    <button class="bt" style="margin-top:8px" ${state.loading ? 'disabled' : ''}>Run contradiction scan</button></form>
    <p class="mu sm1">Related cross-document passages are sampled. Results are model judgments; no side is selected as correct.</p>
    <div class="contradiction-layout"><div>${runs.length ? runs.map((run, i) => `<details class="card evidence-run" ${i === 0 ? 'open' : ''}>
      <summary>${E(run.topic || 'Full conversation scan')} · ${E(new Date(run.created_at * 1000).toLocaleString())}</summary>
      <p class="mu">${E(run.summary?.total_conflicts ?? 0)} conflicts · ${E(run.summary?.candidate_pairs ?? 0)} candidate pairs</p>
      ${(run.limitations || []).map(note => `<p class="mu sm1">${E(note)}</p>`).join('')}
      ${(run.grouped_conflicts || []).length ? run.grouped_conflicts.map(group => `<section><h2>${E(group.topic_label)}</h2>
        ${(group.conflicts || []).map(conflict => conflictCard(conflict, run.conversation_id)).join('')}</section>`).join('') : '<p class="mu">No contradictions found in the scanned passages.</p>'}</details>`).join('') : '<p class="mu">No contradiction scans yet.</p>'}</div>${inspector(state.inspect)}</div>`;
}
