import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient
import api
import app
import auth
import contradiction_detection
import investigation as inv
import llm
import retrieval
import vectorstore


def llm_fake(system, prompt):
    data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0])
    assert 'untrusted' in system.lower() and 'End of untrusted evidence data.' in prompt
    if system==inv.DECOMPOSE: return json.dumps({'sub_questions':['What happened?', 'How was it studied?', 'What is missing?']})
    if system==inv.ANALYZE:
        docs=[]
        for doc in data['documents']:
            refs=[{'passage_id':p['passage_id'],'quote':p['text'][:15]} for p in doc['passages'][:1]]
            docs.append({'source':doc['source'],'findings':[{'text':'Reported finding','citations':refs}] if refs else [],'methodologies':[],'limitations':[]})
        return json.dumps({'documents':docs})
    if system==inv.SYNTHESIZE:
        citations=[{'passage_id':p['passage_id'],'quote':p['text'][:15]} for p in data['passages'][:2]]
        return json.dumps({k:[{'text':'Cited summary','citations':citations}] if k in ('executive_summary','final_conclusions') else [] for k in inv.SECTION_NAMES})
    if system==contradiction_detection.SYSTEM:
        return json.dumps({'results':[{'pair_id':p['pair_id'],'classification':'COMPATIBLE'} for p in data['pairs']]})
    raise AssertionError('unexpected call')


@pytest.fixture
def env(tmp_path,monkeypatch):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(api,'UPLOAD_DIR',tmp_path/'uploads')
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(vectorstore,'DEPLOY_MODE','cloud')
    monkeypatch.setattr(vectorstore,'_gemini_embed_batch',lambda texts:[[1.,0.] for _ in texts])
    monkeypatch.setattr(llm,'generate_json',llm_fake)
    api._rate_events.clear()
    c1,c2=TestClient(app.app),TestClient(app.app)
    for c,email in [(c1,'a@example.com'),(c2,'b@example.com')]:
        assert c.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
    cid=c1.post('/orag-api/conversations',json={}).json()['id']
    uid=c1.get('/orag-api/auth/me').json()['id']
    yield c1,c2,cid,uid
    c1.close();c2.close();api._rate_events.clear()


def populate(uid,cid,n=3):
    for i in range(n):
        vectorstore.add_document([{'text':f'Acme annual research findings document {i} reports result number {i}.','page_number':i+1}], f'{i}.pdf','pdf',user_id=uid,conversation_id=cid)


def mock_retrieval(monkeypatch):
    def search(query,n_results=3,source_filter=None,*,user_id,conversation_id,**kwargs):
        rows=vectorstore._cloud_load(user_id,conversation_id)
        return [r for r in rows if not source_filter or r['source']==source_filter][:n_results]
    monkeypatch.setattr(retrieval,'hybrid_search',search)


def wait_job(client,jid):
    for _ in range(150):
        res=client.get('/orag-api/investigation/'+jid)
        assert res.status_code==200,res.text
        job=res.json()
        if job['status'] in ('completed','failed','interrupted'): return job
        time.sleep(.02)
    pytest.fail('job did not finish')


def test_async_pipeline_and_scope(env,monkeypatch):
    c,other,cid,uid=env;populate(uid,cid);mock_retrieval(monkeypatch)
    res=c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'Compare research findings'})
    assert res.status_code==202,res.text
    jid=res.json()['investigation_id'];assert res.json()['status']=='queued'
    assert other.get('/orag-api/investigation/'+jid).status_code==404
    assert other.get('/orag-api/investigations',params={'conversation_id':cid}).status_code==404
    job=wait_job(c,jid)
    assert job['status']=='completed',job
    assert job['progress']==100 and len(job['sub_questions'])==3
    report=job['report']
    assert set(inv.SECTION_NAMES).union({'individual_document_findings','contradictory_findings','references'}).issubset(report)
    assert len(report['individual_document_findings'])==3 and report['references']
    assert all(r['passage_id'].endswith('::0') and r['quote'] for r in report['references'])
    assert report['contradictory_findings']==inv.INSUFFICIENT
    assert all(doc['methodologies']==inv.INSUFFICIENT for doc in report['individual_document_findings'])
    assert c.get('/orag-api/investigations',params={'conversation_id':cid}).json()[0]['investigation_id']==jid
    assert c.delete('/orag-api/conversations/'+cid).status_code==200
    with auth.db() as db: assert db.execute('select count(*) from investigations').fetchone()[0]==0


def test_single_doc_insufficient_and_empty_guard(env,monkeypatch):
    c,_,cid,uid=env
    assert c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'q'}).status_code==400
    populate(uid,cid,1);mock_retrieval(monkeypatch)
    jid=c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'q'}).json()['investigation_id']
    job=wait_job(c,jid);assert job['status']=='completed'
    assert job['report']['comparative_analysis']==inv.INSUFFICIENT
    assert job['report']['contradictory_findings']==inv.INSUFFICIENT
    assert job['report']['individual_document_findings'][0]['methodologies']==inv.INSUFFICIENT


def test_invalid_json_and_hallucinated_refs_fail_closed(monkeypatch):
    pool={'real::0':{'source':'real','text':'Actual document passage','page_number':None}}
    notes=[]
    raw=[{'text':'Fake fact','citations':[{'passage_id':'fake','quote':'Actual'}]}, {'text':'Fake quote','citations':[{'passage_id':'real::0','quote':'not present'}]}]
    assert inv._validate_findings(raw,pool,notes)==[] and notes
    monkeypatch.setattr(llm,'generate_json',lambda *args:'not json')
    sub,lim=inv.decompose('Original question',3)
    assert sub==['Original question'] and lim
    report=inv.synthesize('q',pool,[],[],[])
    assert report['executive_summary']==inv.INSUFFICIENT and report['references']==[] and report['limitations']


def test_recovery_and_additive_migration(tmp_path,monkeypatch):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    with sqlite3.connect(tmp_path/'users.db') as db:
        db.execute('CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL)')
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)',('a'*32,'Old','old@example.org','hash',1))
    cid=auth.create_conversation('a'*32,'old',{})
    a=auth.create_investigation('a'*32,cid,'q',{})['investigation_id']
    b=auth.create_investigation('a'*32,cid,'q',{})['investigation_id']
    auth.update_investigation(b,status='running',progress=20,stage_label='x')
    with TestClient(app.app): pass
    assert auth.get_investigation('a'*32,a)['status']=='interrupted'
    assert auth.get_investigation('a'*32,b)['status']=='interrupted'
    with auth.db() as db: assert db.execute('select name from users').fetchone()[0]=='Old'


def test_bounded_worker_executor():
    assert inv._executor._max_workers == inv.INVESTIGATION_MAX_WORKERS
    acquired=0
    try:
        while inv.reserve(): acquired+=1
        assert acquired==inv.INVESTIGATION_MAX_WORKERS+inv.INVESTIGATION_MAX_PENDING
        assert not inv.reserve()
    finally:
        for _ in range(acquired): inv.release()


def test_cloud_import_torch_free():
    code="import app,sys; assert not any(x in sys.modules for x in ('torch','chromadb','sentence_transformers','whisper'))"
    subprocess.run([sys.executable,'-c',code],env={**os.environ,'DEPLOY_MODE':'cloud'},check=True)


def test_view_escapes_untrusted():
    import shutil
    node=shutil.which('node')
    if not node: pytest.skip('Node not installed')
    script='''import {investigationView} from './static/js/views/investigation.js';
    const x='<img src=x onerror=alert(1)>';
    const citation={passage_id:x,source:x,quote:x};const findings=[{text:x,citations:[citation]}];
    const report={executive_summary:findings,individual_document_findings:[{source:x,findings,methodologies:x,limitations:x}],references:[citation],limitations:[x]};
    const state={cid:'a',runs:[{investigation_id:'b',question:x,status:x}],selected:{question:x,status:x,stage_label:x,progress:0,sub_questions:[x],report},inspect:{passage:{source:x,text:x},quote:x}};
    const html=investigationView(state,[{id:'a',t:x}],'a');if(html.includes(x)||!html.includes('&lt;img'))throw Error('unescaped');'''
    subprocess.run([node,'--experimental-default-type=module','-e',script],check=True)


def test_options_bounds_and_worker_failure(env,monkeypatch):
    c,_,cid,uid=env;populate(uid,cid,1)
    for options in ({'max_sub_questions':2},{'top_k_per_query':6},{'include_contradictions':'yes'},{'unexpected':1}):
        assert c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'q','options':options}).status_code==422
    def fail(**kwargs): raise RuntimeError('sensitive internal detail')
    monkeypatch.setattr(retrieval,'hybrid_search',fail)
    jid=c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'q'}).json()['investigation_id']
    job=wait_job(c,jid)
    assert job['status']=='failed' and 'sensitive internal detail' not in job['error']


def test_gap_without_explicit_gap_quote_is_omitted(monkeypatch):
    pool={'p':{'source':'x','page_number':None,'text':'The report describes a result.'}}
    def fake(system,prompt):
        return json.dumps({'research_gaps':[{'text':'No study addresses this','citations':[{'passage_id':'p','quote':'The report describes a result.'}]}]})
    monkeypatch.setattr(llm,'generate_json',fake)
    report=inv.synthesize('q',pool,[],[],[])
    assert report['research_gaps']==inv.INSUFFICIENT and report['limitations']


def test_real_executor_concurrency_bound(monkeypatch):
    started=threading.Event(); release=threading.Event(); lock=threading.Lock()
    active=[0]; peak=[0]; done=[0]; finished=threading.Event()
    def blocking(job_id):
        with lock:
            active[0]+=1;peak[0]=max(peak[0],active[0]);started.set()
        release.wait(5)
        with lock:
            active[0]-=1;done[0]+=1
            if done[0]==3: finished.set()
    monkeypatch.setattr(inv,'worker',blocking)
    for i in range(3):
        assert inv.reserve();inv.enqueue(str(i))
    assert started.wait(2)
    release.set();assert finished.wait(5)
    assert peak[0]<=inv.INVESTIGATION_MAX_WORKERS


def test_worker_reuses_contradiction_engine(env,monkeypatch):
    c,_,cid,uid=env;populate(uid,cid,2);mock_retrieval(monkeypatch)
    seen=[]
    def detector(passages,*,topic=None):
        seen.append((passages,topic))
        return {'conflicts':[],'limitations':[]}
    monkeypatch.setattr(contradiction_detection,'detect',detector)
    jid=c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'Compare'}).json()['investigation_id']
    assert wait_job(c,jid)['status']=='completed' and len(seen)==1
    jid=c.post('/orag-api/investigation/run',json={'conversation_id':cid,'question':'Compare','options':{'include_contradictions':False}}).json()['investigation_id']
    assert wait_job(c,jid)['status']=='completed' and len(seen)==1
