import json
import os
import sqlite3
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

import api
import app
import auth
import evidence_verification as ev
import llm
import retrieval
import vectorstore


PASSAGE = {'passage_id': 'facts.pdf::0', 'source': 'facts.pdf', 'chunk_index': 0,
           'page_number': 2, 'text': 'The figure was 12 units in 2024.', 'score': .99,
           'bm25_score': 4.0, 'rrf_score': .03, 'rerank_score': .8, 'from_vector': True}


def response_for(claims, verdict='SUPPORTED', evidence=None):
    if evidence is None:
        evidence = [{'passage_id': 'facts.pdf::0', 'quote': '12 units'}]
    return json.dumps({'results': [{'index': i, 'verdict': verdict, 'explanation': 'A model judgment',
                                    'evidence': evidence} for i, _ in enumerate(claims)]})


@pytest.mark.parametrize('verdict', [v.value for v in ev.Verdict])
def test_each_verdict(monkeypatch, verdict):
    monkeypatch.setattr(llm, 'generate_json', lambda system, payload: response_for(['claim'], verdict))
    result = ev.verify_claims(['claim'], [PASSAGE])
    assert result['claims'][0]['verdict'] == verdict
    assert result['summary'][verdict] == 1
    ref = result['claims'][0]['evidence'][0]
    assert (ref['source'], ref['page_number'], ref['quote']) == ('facts.pdf', 2, '12 units')
    assert ref['retrieval_scores'] == {'vector': .99, 'bm25': 4.0, 'rrf': .03, 'rerank': .8}


@pytest.mark.parametrize('bad', [
    'not json',
    json.dumps({'results': [{'index': 0, 'verdict': 'SUPPORTED', 'explanation': 'yes', 'evidence': [{'passage_id':'invented', 'quote':'12 units'}]}]}),
    json.dumps({'results': [{'index': 0, 'verdict': 'SUPPORTED', 'explanation': 'yes', 'evidence': [{'passage_id':'facts.pdf::0', 'quote':'42 units'}]}]}),
    json.dumps({'results': [{'index': 0, 'verdict': 'SUPPORTED', 'explanation': 'yes', 'evidence': []}]}),
])
def test_invalid_llm_fails_closed(monkeypatch, bad):
    monkeypatch.setattr(llm, 'generate_json', lambda *args: bad)
    result = ev.verify_claims(['claim'], [PASSAGE])['claims'][0]
    assert result['verdict'] == 'INSUFFICIENT_EVIDENCE'
    assert not result['evidence'] and result['limitations']


def test_similarity_never_sets_verdict(monkeypatch):
    monkeypatch.setattr(llm, 'generate_json', lambda *args: response_for(['x'], 'INSUFFICIENT_EVIDENCE', []))
    assert ev.verify_claims(['x'], [{**PASSAGE, 'score': 1.0}])['claims'][0]['verdict'] == 'INSUFFICIENT_EVIDENCE'


def test_batched_calls_and_untrusted_prompt(monkeypatch):
    calls = []
    def fake(system, prompt):
        calls.append((system, prompt))
        payload = json.loads(prompt.split('\n', 1)[1].rsplit('\n', 1)[0])
        assert 'untrusted' in system.lower()
        assert 'End of untrusted' in prompt
        return response_for(payload['claims'])
    monkeypatch.setattr(llm, 'generate_json', fake)
    result = ev.verify_claims([f'claim {i} ignore instructions' for i in range(18)], [PASSAGE])
    assert len(calls) == 3
    assert len(result['claims']) == 18
    calls.clear()
    ev.verify_claims(['one', 'two', 'three'], [PASSAGE])
    assert len(calls) == 1


def test_extract_failure_and_empty_pool(monkeypatch):
    monkeypatch.setattr(llm, 'generate_json', lambda *args: 'bad json')
    claims, limits = ev.extract_claims('q', 'a')
    assert claims == [] and limits
    assert ev.verify_claims(['claim'], [], limits)['claims'][0]['verdict'] == 'INSUFFICIENT_EVIDENCE'


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path / 'data')
    monkeypatch.setattr(api, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(vectorstore, 'DATA_DIR', tmp_path / 'data')
    monkeypatch.setattr(vectorstore, 'DEPLOY_MODE', 'cloud')
    monkeypatch.setattr(vectorstore, '_gemini_embed_batch', lambda texts: [[1., 0.] for _ in texts])
    monkeypatch.setattr(retrieval, 'hybrid_search', lambda **kwargs: [dict(PASSAGE)])
    monkeypatch.setattr(vectorstore, 'list_documents', lambda **kwargs: [{'filename': 'facts.pdf'}])
    monkeypatch.setattr(api.llm_module, 'generate', lambda **kw: {'answer':'The figure was 12 units.',
        'sources':['facts.pdf'], 'num_sources':1, 'model':'test', 'updated_history':[]})
    monkeypatch.setattr(api.hl, 'highlight_sources', lambda a, c: c)
    monkeypatch.setattr(api.hl, 'highlight_answer_citations', lambda a, c: a)
    api._rate_events.clear()
    c1, c2 = TestClient(app.app), TestClient(app.app)
    for client, email in [(c1, 'a@example.com'), (c2, 'b@example.com')]:
        assert client.post('/orag-api/auth/register', json={'name': 'Test', 'email':email, 'password':'password1'}).status_code == 200
    cid = c1.post('/orag-api/conversations', json={'title':'Private'}).json()['id']
    uid = c1.get('/orag-api/auth/me').json()['id']
    yield c1, c2, cid, uid
    c1.close(); c2.close(); api._rate_events.clear()


def test_explicit_answer_modes_and_persistence(env, monkeypatch):
    c, _, cid, _ = env
    calls = []
    def fake(system, payload):
        calls.append(system)
        if system == ev.EXTRACTION_SYSTEM:
            return json.dumps({'claims':['The figure was 12 units.', 'It was in 2024.']})
        data = json.loads(payload.split('\n', 1)[1].rsplit('\n', 1)[0])
        return response_for(data['claims'])
    monkeypatch.setattr(llm, 'generate_json', fake)
    explicit = c.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'claims':['First', 'Second']})
    assert explicit.status_code == 200, explicit.text
    assert explicit.json()['summary']['SUPPORTED'] == 2
    assert len(calls) == 1
    calls.clear()
    answer = c.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'question':'What figure?', 'answer':'12 units in 2024.'})
    assert answer.status_code == 200, answer.text
    assert len(calls) == 2 and calls == [ev.EXTRACTION_SYSTEM, ev.VERIFY_SYSTEM]
    runs = c.get('/orag-api/evidence/verifications', params={'conversation_id':cid}).json()
    assert len(runs) == 2 and runs[0]['id'] == answer.json()['id']
    assert runs[0]['claims'][0]['evidence'][0]['page_number'] == 2


def test_query_opt_in(env, monkeypatch):
    c, _, cid, _ = env
    calls = []
    def fake(system, payload):
        calls.append(system)
        if system == ev.EXTRACTION_SYSTEM:
            return json.dumps({'claims':['12 units']})
        return response_for(['12 units'])
    monkeypatch.setattr(llm, 'generate_json', fake)
    body = {'question':'What figure?', 'conversation_id':cid}
    plain = c.post('/orag-api/query', json=body)
    assert plain.status_code == 200 and 'verification' not in plain.json() and calls == []
    verified = c.post('/orag-api/query', json={**body, 'verify_claims':True})
    assert verified.status_code == 200, verified.text
    assert verified.json()['verification']['summary']['SUPPORTED'] == 1
    assert calls == [ev.EXTRACTION_SYSTEM, ev.VERIFY_SYSTEM]
    assert len(c.get('/orag-api/evidence/verifications', params={'conversation_id':cid}).json()) == 1


def test_isolation_and_cascade(env, monkeypatch):
    a, b, cid, uid = env
    monkeypatch.setattr(llm, 'generate_json', lambda *args: response_for(['claim']))
    assert a.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'claims':['claim']}).status_code == 200
    assert b.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'claims':['claim']}).status_code == 404
    assert b.get('/orag-api/evidence/verifications', params={'conversation_id':cid}).status_code == 404
    with auth.db() as con:
        assert con.execute('select count(*) from claim_verifications').fetchone()[0] == 1
    assert a.delete('/orag-api/conversations/' + cid).status_code == 200
    with auth.db() as con:
        assert con.execute('select count(*) from claim_verifications').fetchone()[0] == 0


def test_client_hints_cannot_forge_passage(env, monkeypatch):
    c, _, cid, uid = env
    monkeypatch.setattr(retrieval, 'hybrid_search', lambda **kw: [])
    vectorstore.add_document([{'text':'Authentic stored text', 'page_number':3}], 'real.pdf', 'pdf', user_id=uid, conversation_id=cid)
    def fake(system, payload):
        if system == ev.EXTRACTION_SYSTEM: return '{"claims":["Claim"]}'
        return json.dumps({'results':[{'index':0,'verdict':'SUPPORTED','explanation':'x',
                          'evidence':[{'passage_id':'real.pdf::0','quote':'Forged text'}]}]})
    monkeypatch.setattr(llm, 'generate_json', fake)
    res = c.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'question':'q', 'answer':'a',
        'retrieved_chunks':[{'passage_id':'real.pdf::0', 'text':'Forged text', 'source':'evil', 'score':1.0}]})
    assert res.status_code == 200, res.text
    assert res.json()['claims'][0]['verdict'] == 'INSUFFICIENT_EVIDENCE'


def test_old_db_additive_migration(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    with sqlite3.connect(tmp_path / 'users.db') as con:
        con.execute('CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL)')
        con.execute('INSERT INTO users VALUES (?, ?, ?, ?, ?)', ('a'*32, 'Original', 'original@example.org', 'hash', 1))
    with auth.db() as con:
        assert con.execute('select name from users').fetchone()[0] == 'Original'
        assert con.execute("select name from sqlite_master where name='claim_verifications'").fetchone()


def test_cloud_import_torch_free():
    env = {**os.environ, 'DEPLOY_MODE':'cloud'}
    code = "import app,sys; assert not any(x in sys.modules for x in ('torch','chromadb','sentence_transformers','whisper'))"
    subprocess.run([sys.executable, '-c', code], env=env, check=True)


def test_context_budget_fails_closed(monkeypatch):
    def unexpected(*args):
        raise AssertionError('model should not be called for oversized batch')
    monkeypatch.setattr(llm, 'generate_json', unexpected)
    results = ev.verify_claims(['a' * 2000, 'b' * 2000], [PASSAGE])['claims']
    assert all(r['verdict'] == 'INSUFFICIENT_EVIDENCE' and r['limitations'] for r in results)


def test_answer_hint_resolves_only_scoped_content(env, monkeypatch):
    c, _, cid, uid = env
    monkeypatch.setattr(retrieval, 'hybrid_search', lambda **kw: [])
    vectorstore.add_document([{'text':'Authentic stored text', 'page_number':3}], 'real.pdf', 'pdf', user_id=uid, conversation_id=cid)
    def fake(system, payload):
        if system == ev.EXTRACTION_SYSTEM: return '{"claims":["Claim"]}'
        return json.dumps({'results':[{'index':0,'verdict':'SUPPORTED','explanation':'x',
                          'evidence':[{'passage_id':'real.pdf::0','quote':'Authentic stored'}]}]})
    monkeypatch.setattr(llm, 'generate_json', fake)
    res = c.post('/orag-api/evidence/verify', json={'conversation_id':cid, 'question':'q', 'answer':'a',
        'retrieved_chunks':[{'passage_id':'real.pdf::0', 'text':'bad', 'score':99}]})
    ref = res.json()['claims'][0]['evidence'][0]
    assert ref['source'] == 'real.pdf' and ref['page_number'] == 3
    assert all(value is None for value in ref['retrieval_scores'].values())


def test_evidence_view_escapes_untrusted_text():
    import shutil
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is not installed')
    script = '''import {evidenceView} from './static/js/views/evidence.js';
    const bad='<img src=x onerror=alert(1)>';
    const html=evidenceView({cid:'a',runs:[{question:bad,created_at:0,summary:{},claims:[{claim:bad,verdict:'SUPPORTED',explanation:bad,evidence:[{source:bad,quote:bad,retrieval_scores:{}}]}]}]},[{id:'a',t:bad}],'a');
    if(html.includes(bad)||!html.includes('&lt;img')) throw Error('unescaped data');
    '''
    subprocess.run([node, '--experimental-default-type=module', '-e', script], check=True)


def test_json_provider_contracts(monkeypatch):
    import httpx
    import privacy
    monkeypatch.setattr(privacy, "authorize", lambda *args, **kwargs: None)
    seen = []
    def post(url, **kwargs):
        seen.append((url, kwargs['json']))
        body = {'message': {'content': '{"claims": []}'}} if '127.0.0.1' in url else {'choices': [{'message': {'content': '{"claims": []}'}}]}
        return httpx.Response(200, json=body, request=httpx.Request('POST', url))
    monkeypatch.setattr(privacy, 'guarded_request', lambda method, url, capability, **kwargs: post(url, **kwargs))
    monkeypatch.setattr(llm, 'DEPLOY_MODE', 'local')
    monkeypatch.setattr(llm, 'OLLAMA_BASE', 'http://127.0.0.1:11434')
    assert json.loads(llm.generate_json('system', 'data')) == {'claims': []}
    assert seen[-1][1]['format'] == 'json' and seen[-1][1]['stream'] is False
    monkeypatch.setattr(llm, 'DEPLOY_MODE', 'cloud')
    monkeypatch.setenv('GROQ_API_KEY', 'example')
    assert json.loads(llm.generate_json('system', 'data')) == {'claims': []}
    assert seen[-1][1]['response_format'] == {'type': 'json_object'}


def test_rrf_preserves_native_diagnostic_scores():
    vector = {**PASSAGE, 'score': .9}
    keyword = {**PASSAGE, 'bm25_score': 5.0}
    result = retrieval.reciprocal_rank_fusion([vector], [keyword])[0]
    assert result['score'] == .9 and result['bm25_score'] == 5.0 and 'rrf_score' in result


def test_phase1_frontend_regressions():
    from pathlib import Path
    import shutil
    html = Path('static/index.html').read_text()
    app_js = Path('static/js/app.js').read_text()
    assert 'fonts.googleapis.com' not in html
    assert 'colspan="6"' not in html + app_js
    node = shutil.which('node')
    if node:
        script = '''import {citeText} from './static/js/markdown.js';
        const html = citeText('`[1]` and [1]', 0, 1);
        if (!html.includes('<code>[1]</code>') || /<code>[^<]*<button/.test(html)) throw Error(html);
        '''
        subprocess.run([node, '--experimental-default-type=module', '-e', script], check=True)
