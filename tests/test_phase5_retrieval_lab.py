import json
import os
import sqlite3
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
import api
import app
import auth
import evidence_verification as ev
import llm
import retrieval
import vectorstore
import bm25_index

A={'passage_id':'a.pdf::0','source':'a.pdf','text':'Acme revenue is 10 units','chunk_index':0,'page_number':1,'score':.9}
B={'passage_id':'b.pdf::0','source':'b.pdf','text':'Acme revenue is 20 units','chunk_index':0,'page_number':2,'score':.8}
C={'passage_id':'c.pdf::0','source':'c.pdf','text':'Acme revenue was unchanged','chunk_index':0,'page_number':None,'bm25_score':2.}

@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(vectorstore,'query',lambda **kw:[dict(A),dict(B)])
    class Index:
        def query(self,**kw):return [{**B,'bm25_score':4.},dict(C)]
    monkeypatch.setattr(bm25_index,'get_bm25',lambda *args:Index())
    monkeypatch.setattr(vectorstore,'get_stats',lambda **kw:{'files':[{'filename':'a.pdf'},{'filename':'b.pdf'},{'filename':'c.pdf'}], 'total_files':3,'total_chunks':3})


def test_trace_ranks_and_deltas_local(pipeline,monkeypatch):
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','local')
    def rerank(q,hits,top_n):
        order={'a.pdf::0':3.,'c.pdf::0':2.,'b.pdf::0':1.}
        return sorted([{**h,'rerank_score':order[h['passage_id']]} for h in hits],key=lambda x:-x['rerank_score'])[:top_n]
    monkeypatch.setattr(retrieval,'rerank',rerank)
    final,t=retrieval.trace_hybrid_search('Acme revenue',n_results=2,user_id='a'*32,conversation_id='b'*32)
    rows={r['passage_id']:r for r in t['passage_traces']}
    assert [x['passage_id'] for x in final]==['a.pdf::0','c.pdf::0']
    assert (rows['b.pdf::0']['vector_rank'],rows['b.pdf::0']['bm25_rank'],rows['b.pdf::0']['rrf_rank'],rows['b.pdf::0']['rerank_rank'])==(2,1,1,3)
    assert (rows['b.pdf::0']['vector_to_rrf_delta'],rows['b.pdf::0']['bm25_to_rrf_delta'],rows['b.pdf::0']['rrf_to_rerank_delta'])==(1,0,-2)
    assert rows['a.pdf::0']['bm25_rank'] is None and rows['a.pdf::0']['rrf_to_rerank_delta']==1
    assert rows['c.pdf::0']['vector_rank'] is None and rows['c.pdf::0']['rerank_rank']==2
    assert rows['b.pdf::0']['selected'] is False and rows['a.pdf::0']['vector_score']==.9
    assert rows['b.pdf::0']['bm25_score']==4. and 'Acme' not in rows['b.pdf::0']['matched_bm25_terms']
    assert 'acme' in rows['b.pdf::0']['matched_bm25_terms']
    assert t['query_interpretation']['searched_documents']==['a.pdf','b.pdf','c.pdf']
    assert t['stages_executed']['rerank']['status']=='executed'
    assert any('both retrievers' in s for s in rows['b.pdf::0']['selection_explanation'])
    assert set(('query','vector_top5','bm25_top5','rrf_top5','reranked_top5'))<=set(t)


def test_cloud_disabled_and_failure_reporting(pipeline,monkeypatch):
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','cloud')
    cloud=retrieval.search_debug('Acme',n=2,user_id='a'*32,conversation_id='b'*32)
    assert cloud['stages_executed']['rerank']['status']=='skipped_cloud_mode'
    assert cloud['reranked_top5']==[] and all(r['rerank_score'] is None for r in cloud['passage_traces'])
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','local')
    disabled=retrieval.search_debug('Acme',n=2,use_reranker=False,source_filter='a.pdf',user_id='a'*32,conversation_id='b'*32)
    assert disabled['stages_executed']['rerank']['status']=='disabled_by_user'
    assert disabled['query_interpretation']['searched_documents']==['a.pdf']
    def fail(*args,**kwargs):raise RuntimeError('secret')
    monkeypatch.setattr(retrieval,'rerank',fail)
    fallback=retrieval.search_debug('Acme',n=2,user_id='a'*32,conversation_id='b'*32)
    assert fallback['stages_executed']['rerank']['status']=='fallback_on_error'
    assert fallback['reranked_top5']==[] and all(r['rrf_to_rerank_delta'] is None for r in fallback['passage_traces'])


@pytest.fixture
def clients(tmp_path,monkeypatch,pipeline):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(api,'UPLOAD_DIR',tmp_path/'uploads')
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','cloud')
    monkeypatch.setattr(vectorstore,'list_documents',lambda **kw:[{'filename':'a.pdf'}])
    monkeypatch.setattr(api.llm_module,'generate',lambda **kw:{'answer':'Answer','sources':['a.pdf'],'num_sources':1,'model':'stub','updated_history':[]})
    monkeypatch.setattr(api.hl,'highlight_sources',lambda a,c:c)
    monkeypatch.setattr(api.hl,'highlight_answer_citations',lambda a,c:a)
    api._rate_events.clear()
    a,b=TestClient(app.app),TestClient(app.app)
    for c,email in [(a,'a@example.org'),(b,'b@example.org')]:
        assert c.post('/orag-api/auth/register',json={'name':'T','email':email,'password':'password'}).status_code==200
    cid=a.post('/orag-api/conversations',json={}).json()['id']
    yield a,b,cid
    a.close();b.close();api._rate_events.clear()


def test_persisted_trace_mapping_and_no_debug_llm(clients,monkeypatch):
    a,b,cid=clients; calls=[]
    def fake(system,prompt):
        calls.append(system)
        if system==ev.EXTRACTION_SYSTEM:return json.dumps({'claims':['one','two','three']})
        refs=[{'passage_id':'a.pdf::0','quote':'10 units'}]
        refs2=[{'passage_id':'b.pdf::0','quote':'20 units'}]
        return json.dumps({'results':[{'index':0,'verdict':'SUPPORTED','explanation':'x','evidence':refs},
            {'index':1,'verdict':'CONTRADICTED','explanation':'y','evidence':refs2},
            {'index':2,'verdict':'INSUFFICIENT_EVIDENCE','explanation':'z','evidence':[]}]})
    monkeypatch.setattr(llm,'generate_json',fake)
    result=a.post('/orag-api/query',json={'question':'Acme revenue','conversation_id':cid,'verify_claims':True,'n_results':3})
    assert result.status_code==200,result.text
    vid=result.json()['verification']['id']; assert result.json()['verification']['trace_available']
    count=len(calls)
    trace=a.get('/orag-api/debug/trace/'+vid)
    assert trace.status_code==200 and trace.json()['trace']['query']=='Acme revenue'
    mapping=trace.json()['claim_evidence_map']
    assert [m['category'] for m in mapping]==['supported','contradicted','unverified']
    assert mapping[0]['passage_ids']==['a.pdf::0'] and mapping[1]['passage_ids']==['b.pdf::0']
    assert mapping[2]['passage_ids']==[]
    debug=a.post('/orag-api/debug/search',json={'question':'Acme revenue','conversation_id':cid,'verification_id':vid,'n_results':3})
    assert debug.status_code==200 and debug.json()['claim_evidence_map']==mapping
    assert len(calls)==count
    assert b.get('/orag-api/debug/trace/'+vid).status_code==404
    assert b.post('/orag-api/debug/search',json={'question':'x','conversation_id':cid,'verification_id':vid}).status_code==404
    assert a.post('/orag-api/debug/search',json={'question':'x','conversation_id':cid,'verification_id':'bad'}).status_code==404


def test_old_verification_without_trace(clients):
    a,_,cid=clients
    uid=a.get('/orag-api/auth/me').json()['id']
    saved=auth.save_verification(uid,cid,'q','answer',{'claims':[],'summary':{},'limitations':[]})
    response=a.get('/orag-api/debug/trace/'+saved['id'])
    assert response.status_code==200 and response.json()['trace'] is None and response.json()['limitations']


def test_additive_migration(tmp_path,monkeypatch):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    with sqlite3.connect(tmp_path/'users.db') as db:
        db.execute('CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL)')
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)',('a'*32,'Old','old@example.org','hash',1))
        db.execute('CREATE TABLE claim_verifications (id TEXT PRIMARY KEY,user_id TEXT,conversation_id TEXT,question TEXT,answer TEXT,result_json TEXT,created_at REAL)')
        db.execute("INSERT INTO claim_verifications VALUES ('v','aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','c','q','a','{}',1)")
    with auth.db() as db:
        assert db.execute('select name from users').fetchone()[0]=='Old'
        assert db.execute('select retrieval_trace_json from claim_verifications').fetchone()[0] is None


def test_cloud_import_torch_free():
    subprocess.run([sys.executable,'-c',"import app,sys; assert not any(x in sys.modules for x in ('torch','chromadb','sentence_transformers','whisper'))"],env={**os.environ,'DEPLOY_MODE':'cloud'},check=True)


def test_view_escapes_untrusted():
    import shutil
    node=shutil.which('node')
    if not node:pytest.skip('Node unavailable')
    script='''import {retrievalLabView} from './static/js/views/retrieval_lab.js';
    const x='<img src=x onerror=alert(1)>'; const row={passage_id:x,source:x,snippet:x,selection_explanation:[x]};
    const state={cid:'a',docs:[{filename:x}],verifications:[{id:x,question:x}],trace:{query:x,query_interpretation:{raw_query:x,bm25_terms:[x],searched_documents:[x]},stages_executed:{vector:{status:x,reason:x}},passage_traces:[row]},mapping:[{claim:x,verdict:x,explanation:x,passage_ids:[x]}],inspect:{passage:{source:x,text:x}}};
    const h=retrievalLabView(state,[{id:'a',t:x}],'a',{});if(h.includes(x)||!h.includes('&lt;img'))throw Error('unescaped');'''
    subprocess.run([node,'--experimental-default-type=module','-e',script],check=True)


def test_hybrid_semantics_same_as_trace(pipeline,monkeypatch):
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','local')
    class Model:
        def predict(self,pairs,show_progress_bar=False):
            return [float(len(p[1])) for p in pairs]
    monkeypatch.setattr(retrieval,'_get_reranker',lambda:Model())
    kwargs={'n_results':2,'user_id':'a'*32,'conversation_id':'b'*32}
    normal=retrieval.hybrid_search('Acme',**kwargs)
    traced,trace=retrieval.trace_hybrid_search('Acme',**kwargs)
    assert normal==traced
    assert sum(row['selected'] for row in trace['passage_traces'])==2


def test_rerank_internal_exception_is_fallback(pipeline,monkeypatch):
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','local')
    def fail():raise RuntimeError('offline')
    monkeypatch.setattr(retrieval,'_get_reranker',fail)
    t=retrieval.search_debug('Acme',n=2,user_id='a'*32,conversation_id='b'*32)
    assert t['stages_executed']['rerank']['status']=='fallback_on_error'
    assert all(row['rerank_score'] is None for row in t['passage_traces'])


def test_matched_terms_use_full_passage(pipeline,monkeypatch):
    monkeypatch.setattr(retrieval,'DEPLOY_MODE','cloud')
    long={**A,'text':'prefix ' * 80 + ' hiddenword'}
    monkeypatch.setattr(vectorstore,'query',lambda **kw:[long])
    class Index:
        def query(self,**kw):return [{**long,'bm25_score':1.}]
    monkeypatch.setattr(bm25_index,'get_bm25',lambda *args:Index())
    t=retrieval.search_debug('hiddenword',user_id='a'*32,conversation_id='b'*32)
    assert 'hiddenword' in t['passage_traces'][0]['matched_bm25_terms']


def test_latest_link_and_other_conversation_rejected(clients):
    a,_,cid=clients
    uid=a.get('/orag-api/auth/me').json()['id']
    other=a.post('/orag-api/conversations',json={'title':'Other'}).json()['id']
    item=auth.save_verification(uid,cid,'q','a',{'claims':[{'claim':'c','verdict':'INSUFFICIENT_EVIDENCE','explanation':'insufficient','limitations':[],'evidence':[]}],'summary':{},'limitations':[]})
    latest=a.post('/orag-api/debug/search',json={'question':'Acme','conversation_id':cid,'include_latest_verification':True})
    assert latest.status_code==200 and latest.json()['verification_id']==item['id']
    assert latest.json()['claim_evidence_map'][0]['category']=='unverified'
    wrong=a.post('/orag-api/debug/search',json={'question':'Acme','conversation_id':other,'verification_id':item['id']})
    assert wrong.status_code==404
