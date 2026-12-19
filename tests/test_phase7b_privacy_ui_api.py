import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
import api
import app
import auth
import privacy
import retrieval
import vectorstore


@pytest.fixture
def users(tmp_path, monkeypatch):
    api._rate_events.clear()
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path)
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda: True)
    monkeypatch.setenv('GROQ_API_KEY','test')
    monkeypatch.setenv('GEMINI_API_KEY','test')
    a,b=TestClient(app.app),TestClient(app.app)
    for c,email in [(a,'alice@privacy.test'),(b,'bob@privacy.test')]:
        assert c.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
    yield a,b,tmp_path
    a.close();b.close();api._rate_events.clear()


def put(c,mode,**kwargs):return c.put('/orag-api/privacy/mode',json={'mode':mode,**kwargs})


def test_status_auth_execution_map_and_isolation(users):
    a,b,_=users
    assert TestClient(app.app).get('/orag-api/privacy/status').status_code==401
    for mode, flags, external, llm, emb in [('PRIVATE',{},False,'local','local'),('HYBRID',{},False,'blocked_pending_consent','local'),('HYBRID',{'allow_cloud_llm':True},True,'external','local'),('CLOUD',{},True,'external','external')]:
        response=put(a,mode,**flags);assert response.status_code==200,response.text
        status=response.json()
        assert status['mode']==mode and status['external_processing_active'] is external
        assert status['execution_map']['llm']['location']==llm
        assert status['execution_map']['embeddings']['location']==emb
        assert set(status['execution_map'])=={'llm','embeddings','reranker','ocr','audio_stt','storage'}
        assert status['capabilities']['cloud_embeddings_configured']
    other=b.get('/orag-api/privacy/status').json()
    assert not other['allow_cloud_llm'] and not other['audit_log']
    assert a.get('/orag-api/privacy/status').json()['audit_log']
    assert put(b,'PRIVATE',allow_cloud_llm='true').status_code==422


def test_capability_and_index_conflict(users,monkeypatch):
    a,_,root=users
    uid=a.get('/orag-api/auth/me').json()['id']
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda:False)
    r=put(a,'PRIVATE');assert r.status_code==409 and r.json()['error']=='incompatible_index'
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda:True)
    cloud=root/uid/('b'*32)/'cloud_vectors.json';cloud.parent.mkdir(parents=True);cloud.write_text('{"docs":[{"text":"secret"}]}')
    assert a.get('/orag-api/privacy/status').json()['indexed_documents']['cloud'] is True
    assert put(a,'HYBRID').status_code==409
    assert put(a,'CLOUD').status_code==200


def test_consent_grant_and_revoke_effect_on_query(users,monkeypatch):
    a,_,_=users
    cid=a.post('/orag-api/conversations',json={}).json()['id']
    monkeypatch.setattr(vectorstore,'list_documents',lambda **kw:[{'filename':'doc.pdf'}])
    monkeypatch.setattr(retrieval,'hybrid_search',lambda **kw:[{'source':'doc.pdf','text':'private text'}])
    monkeypatch.setattr(api.hl,'highlight_sources',lambda a,c:c)
    monkeypatch.setattr(api.hl,'highlight_answer_citations',lambda a,c:a)
    calls=[]
    original=privacy.guarded_client
    @contextmanager
    def client(capability,**kwargs):
        def dispatch(request):
            calls.append(request)
            return httpx.Response(200,json={'choices':[{'message':{'content':'answer'}}]})
        with original(capability,transport=httpx.MockTransport(dispatch),timeout=kwargs.get('timeout',30)) as c:yield c
    monkeypatch.setattr(privacy,'guarded_client',client)
    def query():return a.post('/orag-api/query',json={'conversation_id':cid,'question':'question'})
    for consent in (False,True,False):
        assert put(a,'HYBRID',allow_cloud_llm=consent).status_code==200
        r=query();assert r.status_code==(200 if consent else 403),r.text
        if not consent:assert r.json()['error']=='consent_required'
    assert len(calls)==1
    events=a.get('/orag-api/privacy/status').json()['audit_log']
    assert {'consent_granted','consent_revoked','consent_required'} <= {x['reason'] for x in events}
    assert 'private text' not in json.dumps(events)


def test_frontend_escaping_labels_and_local_assets():
    root=Path(__file__).resolve().parents[1]
    appjs=(root/'static/js/app.js').read_text()
    page=(root/'static/index.html').read_text()
    module=(root/'static/js/views/privacy.js').read_text()
    assert "consent_required" in appjs and 'privacyUI.consentRequired' in appjs
    assert 'Review / Grant Consent' in module and 'Keep Local / Cancel' in module
    assert 'https://' not in page and 'http://' not in page
    script='''import {privacyView, processingLabel} from './static/js/views/privacy.js';
    const bad='<img src=x onerror=alert(1)>';
    let html=privacyView({mode:'CLOUD',server_default_mode:bad,capabilities:{},indexed_documents:{},execution_map:{llm:{location:'external',provider:bad}},audit_log:[{created_at:1,action:bad,provider:bad,mode:bad}]});
    if(html.includes(bad)||!html.includes('&lt;img')) throw Error('unsafe html');
    for(const s of [{mode:'CLOUD',external_processing_active:true},{mode:'HYBRID',external_processing_active:true}]) if(processingLabel(s).toLowerCase().includes('offline')) throw Error('misleading');'''
    subprocess.run(['node','--experimental-default-type=module','-e',script],cwd=root,check=True)


def test_cloud_import_does_not_import_torch():
    env={**os.environ,'DEPLOY_MODE':'cloud','PRIVACY_MODE':'CLOUD'}
    subprocess.run([sys.executable,'-c','import sys,api; assert "torch" not in sys.modules'],env=env,check=True)


def test_local_index_prevents_cloud_switch(users):
    import sqlite3
    a,_,root=users
    uid=a.get('/orag-api/auth/me').json()['id']
    db=sqlite3.connect(root/'chroma.sqlite3')
    db.executescript('CREATE TABLE collections (id TEXT, name TEXT); CREATE TABLE segments (id TEXT, collection TEXT); CREATE TABLE embeddings (segment_id TEXT);')
    db.execute('INSERT INTO collections VALUES (?,?)',('col','orag_'+uid+'_'+'c'*32))
    db.execute('INSERT INTO segments VALUES (?,?)',('seg','col'))
    db.execute('INSERT INTO embeddings VALUES (?)',('seg',))
    db.commit();db.close()
    assert a.get('/orag-api/privacy/status').json()['indexed_documents']['local'] is True
    assert put(a,'HYBRID').status_code==200
    response=put(a,'CLOUD')
    assert response.status_code==409 and response.json()['error']=='incompatible_index'
    assert a.get('/orag-api/privacy/status').json()['mode']=='HYBRID'
