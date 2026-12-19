"""Tests for the standalone policy primitives; integration is still required."""
import httpx
import pytest

import privacy


def ctx(mode, **kwargs):
    return privacy.PrivacyContext('', mode, **kwargs)


def test_context_required_and_restored():
    with pytest.raises(privacy.PrivacyPolicyError):
        privacy.current_context()
    with privacy.privacy_scope(ctx('PRIVATE')):
        with privacy.privacy_scope(ctx('CLOUD')):
            assert privacy.current_context().mode == privacy.PrivacyMode.CLOUD
        assert privacy.current_context().mode == privacy.PrivacyMode.PRIVATE
    with pytest.raises(privacy.PrivacyPolicyError):
        privacy.current_context()


def test_private_origins_and_redirect(monkeypatch):
    monkeypatch.setenv('OLLAMA_BASE', 'http://localhost:11434')
    calls = []
    def dispatch(request):
        calls.append(str(request.url))
        return httpx.Response(302, headers={'Location': 'https://evil.example/'})
    transport = httpx.MockTransport(dispatch)
    with privacy.privacy_scope(ctx('PRIVATE')):
        privacy.validate_request('http://localhost:11434/api/chat', 'ollama')
        for url, cap in [('https://api.groq.com/x','llm'),
                         ('https://generativelanguage.googleapis.com/x','embeddings'),
                         ('https://evil.example/x','ollama')]:
            with pytest.raises(privacy.PrivacyPolicyError):
                privacy.guarded_request('GET',url,capability=cap,transport=transport)
        with pytest.raises(privacy.PrivacyPolicyError):
            privacy.guarded_request('GET','http://localhost:11434/api/chat',capability='ollama',transport=transport)
        assert calls == ['http://localhost:11434/api/chat']
        monkeypatch.setenv('OLLAMA_BASE', 'http://evil.example:11434')
        with pytest.raises(privacy.PrivacyPolicyError):
            privacy.validate_request('http://evil.example:11434/api/chat', 'ollama')


@pytest.mark.parametrize('capability,url', [
    ('llm','https://api.groq.com/openai/v1/chat/completions'),
    ('stt','https://api.groq.com/openai/v1/audio/transcriptions')])
def test_hybrid_consent_scoped(capability, url):
    with privacy.privacy_scope(ctx('HYBRID')):
        with pytest.raises(privacy.ExternalConsentRequiredError) as err:
            privacy.validate_request(url, capability)
        assert err.value.capability == capability and err.value.provider == 'Groq'
    with privacy.privacy_scope(ctx('HYBRID', **{'allow_cloud_'+capability: True})):
        privacy.validate_request(url, capability)
    with privacy.privacy_scope(ctx('HYBRID')):
        with pytest.raises(privacy.ExternalConsentRequiredError):
            privacy.validate_request(url, capability)


def test_hybrid_blocks_embeddings_and_cloud_allows():
    url = 'https://generativelanguage.googleapis.com/v1/models'
    with privacy.privacy_scope(ctx('HYBRID')):
        with pytest.raises(privacy.PrivacyPolicyError): privacy.validate_request(url,'embeddings')
    with privacy.privacy_scope(ctx('CLOUD')):
        privacy.validate_request(url, 'embeddings')
        with pytest.raises(privacy.PrivacyPolicyError): privacy.validate_request('https://evil.example/', 'embeddings')


def test_legacy_db_migrates_additively(tmp_path, monkeypatch):
    import sqlite3
    import auth
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    db = sqlite3.connect(tmp_path / 'users.db')
    db.execute('CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL)')
    db.execute("INSERT INTO users VALUES ('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','Legacy','legacy@example.com','hash',1)")
    db.commit(); db.close()
    with auth.db() as db:
        assert db.execute('SELECT name FROM users').fetchone()[0] == 'Legacy'
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {'privacy_preferences','privacy_audit_log'} <= tables
        db.execute("INSERT INTO privacy_preferences (user_id,mode,updated_at) VALUES (?,?,?)", ('a'*32,'PRIVATE',1))
        db.execute("INSERT INTO privacy_audit_log(user_id,action,provider,mode,allowed,reason,created_at) VALUES (?,?,?,?,?,?,?)", ('a'*32,'llm','Groq','PRIVATE',0,'blocked',1))
        db.execute('DELETE FROM users WHERE id=?',('a'*32,))
        assert db.execute('SELECT count(*) FROM privacy_preferences').fetchone()[0] == 0
        assert db.execute('SELECT count(*) FROM privacy_audit_log').fetchone()[0] == 0


def test_preferences_compatibility_and_audit(tmp_path, monkeypatch):
    import json
    import sqlite3
    import auth
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    uid = 'b' * 32
    with auth.db() as db:
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)', (uid,'Test','test@example.com','hash',1))
    monkeypatch.setattr(privacy, 'local_dependencies_available', lambda: False)
    with pytest.raises(privacy.IncompatibleIndexError):
        auth.update_user_privacy_preferences(uid, 'PRIVATE')
    auth.update_user_privacy_preferences(uid, 'CLOUD')
    monkeypatch.setattr(privacy, 'local_dependencies_available', lambda: True)
    cloud = tmp_path / uid / ('c' * 32) / 'cloud_vectors.json'
    cloud.parent.mkdir(parents=True)
    cloud.write_text(json.dumps({'docs': [{'text':'secret'}]}))
    with pytest.raises(privacy.IncompatibleIndexError):
        auth.update_user_privacy_preferences(uid, 'PRIVATE')
    cloud.write_text('{"docs": []}')
    result = auth.update_user_privacy_preferences(uid, 'HYBRID', allow_cloud_llm=True)
    assert result['mode'] == 'HYBRID' and result['allow_cloud_llm'] == 1
    assert privacy.resolve_privacy_context(uid).allow_cloud_llm
    con = sqlite3.connect(tmp_path / 'chroma.sqlite3')
    con.executescript('''CREATE TABLE collections (id TEXT, name TEXT);
                         CREATE TABLE segments (id TEXT, collection TEXT);
                         CREATE TABLE embeddings (segment_id TEXT);''')
    con.execute('INSERT INTO collections VALUES (?,?)', ('col', 'orag_' + uid + '_' + 'c'*32))
    con.execute('INSERT INTO segments VALUES (?,?)', ('seg','col'))
    con.execute('INSERT INTO embeddings VALUES (?)', ('seg',))
    con.commit(); con.close()
    with pytest.raises(privacy.IncompatibleIndexError):
        auth.update_user_privacy_preferences(uid, 'CLOUD')
    auth.record_privacy_audit(uid, None, 'llm', 'Groq', 'HYBRID', False, 'consent_required')
    assert auth.list_privacy_audit(uid)[0]['reason'] == 'consent_required'
    with pytest.raises(ValueError):
        auth.record_privacy_audit(uid, None, 'llm', 'Groq', 'HYBRID', False, 'document secret')


def test_preference_update_serializes_with_api_index_lock(tmp_path, monkeypatch):
    import threading
    import api
    import auth
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    uid = 'e' * 32
    with auth.db() as db:
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)', (uid, 'Test', 'lock@example.com', 'hash', 1))
    entered = threading.Event()
    completed = threading.Event()
    errors = []
    monkeypatch.setattr(privacy, 'ensure_mode_compatible', lambda *args: entered.set())
    @api.synchronized
    def index_write(*, current_user):
        worker = threading.Thread(target=update)
        worker.start()
        assert not entered.wait(.1)
        return worker
    def update():
        try:
            auth.update_user_privacy_preferences(uid, 'CLOUD')
        except Exception as exc:
            errors.append(exc)
        finally:
            completed.set()
    worker = index_write(current_user={'id': uid})
    assert completed.wait(5)
    worker.join()
    assert entered.is_set() and not errors


def test_local_model_loaders_are_offline(monkeypatch):
    import os
    import sys
    import types
    import retrieval
    import vectorstore
    seen = []
    class Model:
        def __init__(self, name, **kwargs):
            seen.append((name, kwargs, os.environ.get('HF_HUB_OFFLINE')))
        def encode(self, value, **kwargs):
            class Arr:
                def tolist(self): return [[1.0]]
            return Arr()
    monkeypatch.setitem(sys.modules, 'sentence_transformers', types.SimpleNamespace(SentenceTransformer=Model, CrossEncoder=Model))
    monkeypatch.setattr(retrieval, '_reranker', None)
    monkeypatch.delenv('HF_HUB_OFFLINE', raising=False)
    monkeypatch.delenv('TRANSFORMERS_OFFLINE', raising=False)
    embedding = vectorstore._local_embedding_function()
    assert embedding(['x']) == [[1.0]]
    retrieval._get_reranker()
    assert len(seen) == 2
    assert all(item[1]['local_files_only'] is True and item[1]['device'] == 'cpu' and item[2] == '1' for item in seen)


def test_provider_entrypoints_block_private(monkeypatch, tmp_path):
    import ingest
    import llm
    import vectorstore
    monkeypatch.setenv('GROQ_API_KEY', 'test')
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    with privacy.privacy_scope(ctx('PRIVATE')):
        with pytest.raises(privacy.PrivacyPolicyError):
            llm._generate_cloud([], 'example')
        with pytest.raises(privacy.PrivacyPolicyError):
            vectorstore._gemini_embed('private', 'RETRIEVAL_QUERY')
        monkeypatch.setattr(llm, 'OLLAMA_BASE', 'http://evil.example:11434')
        with pytest.raises(privacy.PrivacyPolicyError):
            llm.generate_json('system', 'private')
        # No API call is permitted for local transcription: it selects local Whisper.
        monkeypatch.setattr(ingest, '_get_whisper', lambda: (_ for _ in ()).throw(RuntimeError('local only')))
        with pytest.raises(RuntimeError, match='local only'):
            ingest.extract_audio(str(tmp_path / 'test.wav'))


def test_query_hybrid_consent_and_audit(tmp_path, monkeypatch):
    import json
    from contextlib import contextmanager
    from fastapi.testclient import TestClient
    import api, app, auth, retrieval, vectorstore
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(vectorstore, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(privacy, 'local_dependencies_available', lambda: True)
    monkeypatch.setenv('GROQ_API_KEY', 'test')
    monkeypatch.setattr(vectorstore, 'list_documents', lambda **kw: [{'filename':'a.pdf'}])
    passage = {'source':'a.pdf', 'text':'Private passage', 'passage_id':'a.pdf::0', 'chunk_index':0}
    monkeypatch.setattr(retrieval, 'hybrid_search', lambda **kw: [passage])
    monkeypatch.setattr(api.hl, 'highlight_sources', lambda answer, chunks: chunks)
    monkeypatch.setattr(api.hl, 'highlight_answer_citations', lambda answer, chunks: answer)
    calls=[]
    def dispatch(request):
        calls.append(request)
        return httpx.Response(200, json={'choices':[{'message':{'content':'Answer'}}]})
    original = privacy.guarded_client
    @contextmanager
    def mock_client(capability, **kwargs):
        with original(capability, transport=httpx.MockTransport(dispatch), timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy, 'guarded_client', mock_client)
    a,b=TestClient(app.app),TestClient(app.app)
    try:
        for client,email in ((a,'a@privacy.test'),(b,'b@privacy.test')):
            assert client.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
        uid_a=a.get('/orag-api/auth/me').json()['id'];uid_b=b.get('/orag-api/auth/me').json()['id']
        cid_a=a.post('/orag-api/conversations',json={}).json()['id'];cid_b=b.post('/orag-api/conversations',json={}).json()['id']
        auth.update_user_privacy_preferences(uid_a,'HYBRID')
        auth.update_user_privacy_preferences(uid_b,'HYBRID')
        def query(client,cid): return client.post('/orag-api/query',json={'conversation_id':cid,'question':'Question'})
        assert query(a,cid_a).json()['error']=='consent_required'
        assert not calls
        auth.update_user_privacy_preferences(uid_a,'HYBRID',allow_cloud_llm=True)
        response=query(a,cid_a)
        assert response.status_code==200, response.text
        assert len(calls)==1
        assert query(b,cid_b).json()['error']=='consent_required'
        auth.update_user_privacy_preferences(uid_a,'HYBRID')
        assert query(a,cid_a).json()['error']=='consent_required'
        events=auth.list_privacy_audit(uid_a)
        assert {event['reason'] for event in events} >= {'allowed','consent_required'}
        assert 'Private passage' not in json.dumps(events)
    finally:
        a.close(); b.close()


def test_worker_uses_user_consent_and_audits(tmp_path, monkeypatch):
    import json
    import threading
    from contextlib import contextmanager
    import auth, investigation, vectorstore
    monkeypatch.setattr(auth, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(vectorstore, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(privacy, 'local_dependencies_available', lambda: True)
    monkeypatch.setenv('GROQ_API_KEY', 'test')
    uid='d'*32; cid='c'*32
    with auth.db() as db:
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)',(uid,'Test','worker@example.com','hash',1))
        db.execute('INSERT INTO conversations VALUES (?,?,?,?,?)',(cid,uid,'test','[]',1))
    auth.update_user_privacy_preferences(uid,'HYBRID')
    monkeypatch.setattr(investigation, '_gather', lambda *a: ({},[],[]))
    monkeypatch.setattr(investigation, 'analyze', lambda *a: [])
    monkeypatch.setattr(investigation, 'synthesize', lambda *a: {'report':'ok'})
    original=privacy.guarded_client
    @contextmanager
    def mock_client(capability, **kwargs):
        content=json.dumps({'sub_questions':['one','two','three']})
        with original(capability, transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'choices':[{'message':{'content':content}}]})), timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy,'guarded_client',mock_client)
    def run_job():
        job=auth.create_investigation(uid,cid,'private question',{})
        worker=threading.Thread(target=investigation.worker,args=(job['investigation_id'],))
        worker.start();worker.join(5);assert not worker.is_alive()
        return auth.get_investigation(uid,job['investigation_id'])
    denied=run_job()
    assert denied['status']=='failed' and 'Consent required' in denied['error']
    auth.update_user_privacy_preferences(uid,'HYBRID',allow_cloud_llm=True)
    assert run_job()['status']=='completed'
    assert {r['reason'] for r in auth.list_privacy_audit(uid)} >= {'consent_required','allowed'}
    assert 'private question' not in json.dumps(auth.list_privacy_audit(uid))


def test_hybrid_audio_consent_before_dispatch(tmp_path,monkeypatch):
    import ingest
    monkeypatch.setenv('GROQ_API_KEY','test')
    audio=tmp_path/'input.wav';audio.write_bytes(b'private audio')
    with privacy.privacy_scope(ctx('HYBRID')):
        with pytest.raises(privacy.ExternalConsentRequiredError) as exc:
            ingest.extract_audio(str(audio))
        assert exc.value.capability=='stt'


def test_hybrid_evidence_contradictions_graph_scope(tmp_path, monkeypatch):
    import json
    from contextlib import contextmanager
    from fastapi.testclient import TestClient
    import api, app, auth, retrieval, vectorstore, knowledge_graph
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path)
    monkeypatch.setattr(knowledge_graph,'DATA_DIR',tmp_path)
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda:True)
    monkeypatch.setenv('GROQ_API_KEY','test')
    passages=[{'source':f'{name}.pdf','text':f'Acme annual revenue report lists sales of {n} million',
               'passage_id':f'{name}.pdf::0','chunk_index':0} for name,n in [('a',12),('b',30)]]
    monkeypatch.setattr(vectorstore,'list_documents',lambda **kw:[{'filename':'a.pdf'},{'filename':'b.pdf'}])
    monkeypatch.setattr(vectorstore,'representative_passages',lambda **kw:(passages,False))
    monkeypatch.setattr(retrieval,'hybrid_search',lambda **kw:passages)
    def dispatch(request):
        data=json.loads(request.content)
        system=data['messages'][0]['content']
        if 'Judge every indexed claim' in system:
            content={'results':[{'index':0,'verdict':'INSUFFICIENT_EVIDENCE','explanation':'Insufficient','evidence':[]}]}
        elif 'Compare the supplied pairs' in system:
            content={'results':[{'pair_id':0,'classification':'COMPATIBLE'}]}
        else:
            content={'entities':[],'relationships':[]}
        return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(content)}}]})
    original=privacy.guarded_client
    @contextmanager
    def mock_client(capability,**kwargs):
        with original(capability,transport=httpx.MockTransport(dispatch),timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy,'guarded_client',mock_client)
    client=TestClient(app.app)
    try:
        assert client.post('/orag-api/auth/register',json={'name':'Test','email':'route@privacy.test','password':'password1'}).status_code==200
        uid=client.get('/orag-api/auth/me').json()['id'];cid=client.post('/orag-api/conversations',json={}).json()['id']
        endpoints=[('/orag-api/evidence/verify',{'conversation_id':cid,'claims':['Revenue']}),
                   ('/orag-api/evidence/contradictions',{'conversation_id':cid}),
                   ('/orag-api/knowledge-graph/build',{'conversation_id':cid})]
        for consent in (False,True,False):
            auth.update_user_privacy_preferences(uid,'HYBRID',allow_cloud_llm=consent)
            for url,payload in endpoints:
                res=client.post(url,json=payload)
                assert res.status_code==(200 if consent else 403), (url,res.status_code,res.text)
                if not consent: assert res.json()['error']=='consent_required'
        assert all('Acme annual' not in json.dumps(event) for event in auth.list_privacy_audit(uid))
    finally:client.close()


def test_worker_refreshes_consent_between_stages(tmp_path, monkeypatch):
    import json, threading
    from contextlib import contextmanager
    import auth, investigation, llm, vectorstore
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path)
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda:True)
    monkeypatch.setenv('GROQ_API_KEY','test')
    uid='1'*32;cid='2'*32
    with auth.db() as db:
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)',(uid,'Test','revocation@example.com','hash',1))
        db.execute('INSERT INTO conversations VALUES (?,?,?,?,?)',(cid,uid,'test','[]',1))
    auth.update_user_privacy_preferences(uid,'HYBRID',allow_cloud_llm=True)
    monkeypatch.setattr(investigation,'_gather',lambda *args:({},[],[]))
    def revoke(*args):
        auth.update_user_privacy_preferences(uid,'HYBRID',allow_cloud_llm=False)
        return []
    monkeypatch.setattr(investigation,'analyze',revoke)
    monkeypatch.setattr(investigation,'synthesize',lambda *args:llm.generate_json('system','document data'))
    original=privacy.guarded_client
    @contextmanager
    def mock_client(capability,**kwargs):
        content=json.dumps({'sub_questions':['one','two','three']})
        with original(capability,transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'choices':[{'message':{'content':content}}]})),timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy,'guarded_client',mock_client)
    job=auth.create_investigation(uid,cid,'private question',{})
    t=threading.Thread(target=investigation.worker,args=(job['investigation_id'],));t.start();t.join(5)
    assert not t.is_alive()
    result=auth.get_investigation(uid,job['investigation_id'])
    assert result['status']=='failed' and 'Consent required' in result['error']
    assert {e['reason'] for e in auth.list_privacy_audit(uid)} >= {'allowed','consent_required'}


def test_health_reports_server_default(monkeypatch):
    from fastapi.testclient import TestClient
    import api, app
    monkeypatch.setattr(api.llm_module,'check_llm',lambda:(False,[]))
    health=TestClient(app.app).get('/health').json()
    assert health['privacy_mode'] in ('PRIVATE','HYBRID','CLOUD')
    assert health['privacy_mode_scope']=='server_default'
    assert {'status','deploy_mode','llm_running','ollama_running','available_models'} <= set(health)


def test_llm_redirect_is_blocked_at_real_provider_boundary(monkeypatch):
    from contextlib import contextmanager
    import llm
    monkeypatch.setenv('OLLAMA_BASE','http://127.0.0.1:11434')
    monkeypatch.setattr(llm,'OLLAMA_BASE','http://127.0.0.1:11434')
    sent=[]
    def dispatch(request):
        sent.append(str(request.url))
        return httpx.Response(302,headers={'Location':'https://external.example/private'})
    original=privacy.guarded_client
    @contextmanager
    def mock_client(capability,**kwargs):
        with original(capability,transport=httpx.MockTransport(dispatch),timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy,'guarded_client',mock_client)
    with privacy.privacy_scope(ctx('PRIVATE')):
        with pytest.raises(privacy.PrivacyPolicyError):
            llm.generate_json('system','private text')
    assert sent==['http://127.0.0.1:11434/api/chat']


def test_hybrid_audio_grant_revoke_real_guard(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import ingest
    audio=tmp_path/'input.wav';audio.write_bytes(b'private audio')
    monkeypatch.setenv('GROQ_API_KEY','test')
    sent=[]
    def dispatch(request):
        sent.append(str(request.url))
        return httpx.Response(200,json={'text':'spoken words'})
    original=privacy.guarded_client
    @contextmanager
    def mock_client(capability,**kwargs):
        with original(capability,transport=httpx.MockTransport(dispatch),timeout=kwargs.get('timeout',30)) as client:
            yield client
    monkeypatch.setattr(privacy,'guarded_client',mock_client)
    for consent in (False,True,False):
        with privacy.privacy_scope(ctx('HYBRID',allow_cloud_stt=consent)):
            if consent:
                assert ingest.extract_audio(str(audio))=='spoken words'
            else:
                with pytest.raises(privacy.ExternalConsentRequiredError):ingest.extract_audio(str(audio))
    assert sent==['https://api.groq.com/openai/v1/audio/transcriptions']
