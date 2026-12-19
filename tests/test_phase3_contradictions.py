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
import contradiction_detection as cd
import llm
import retrieval
import vectorstore


A = {'passage_id':'a.pdf::0', 'source':'a.pdf', 'page_number':1, 'chunk_index':0,
     'text':'Acme annual revenue report lists sales of 12 million in 2024.'}
B = {'passage_id':'b.pdf::0', 'source':'b.pdf', 'page_number':2, 'chunk_index':0,
     'text':'Acme annual revenue report lists sales of 30 million in 2024.'}


def result(pair_id=0, kind='numeric', label='Acme revenue', a='a.pdf::0', b='b.pdf::0', qa='12 million', qb='30 million'):
    return {'pair_id':pair_id, 'classification':'CONFLICT', 'conflict_type':kind,
            'topic_label':label, 'description':'Different reported values', 'explanation':'The reports give different values for the same period.',
            'sides':[{'claim':'Revenue is 12 million', 'passage_id':a, 'quote':qa},
                     {'claim':'Revenue is 30 million', 'passage_id':b, 'quote':qb}]}


def fake_result(kind='numeric', classification='CONFLICT', calls=None):
    def fake(system, prompt):
        if calls is not None: calls.append((system,prompt))
        data = json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0])
        items = []
        for pair in data['pairs']:
            x,y = pair['passages']
            if classification != 'CONFLICT':
                items.append({'pair_id':pair['pair_id'], 'classification':classification}); continue
            item = result(pair['pair_id'], kind, a=x['passage_id'], b=y['passage_id'],
                          qa=x['text'][:20], qb=y['text'][:20])
            items.append(item)
        return json.dumps({'results':items})
    return fake


@pytest.mark.parametrize('kind', ['temporal','numeric','factual','entity'])
def test_conflict_types_and_grounding(monkeypatch, kind):
    monkeypatch.setattr(llm, 'generate_json', fake_result(kind))
    output = cd.detect([A,B])
    conflict = output['conflicts'][0]
    assert conflict['conflict_type'] == kind and conflict['group_key'] == 'acme-revenue'
    assert {s['evidence'][0]['source'] for s in conflict['sides']} == {'a.pdf','b.pdf'}
    assert conflict['sides'][0]['evidence'][0]['page_number'] == 1
    assert output['grouped_conflicts'][0]['conflicts'] == [conflict]
    assert 'winner' not in conflict and 'correct' not in conflict['explanation'].lower()


@pytest.mark.parametrize('classification', ['COMPATIBLE','UNRELATED'])
def test_compatible_dates_scopes_entities_are_not_flagged(monkeypatch, classification):
    calls = []
    monkeypatch.setattr(llm, 'generate_json', fake_result(classification=classification, calls=calls))
    output = cd.detect([A,{**B,'text':'Acme annual revenue report lists sales of 30 million in 2023.'}])
    assert output['conflicts'] == []
    assert all(x in calls[0][0].lower() for x in ('entity','scope','time window'))


def test_no_same_document_pairs_or_unrelated(monkeypatch):
    def forbidden(*args): raise AssertionError('should not call LLM')
    monkeypatch.setattr(llm, 'generate_json', forbidden)
    assert not cd.detect([A, {**B,'source':'a.pdf'}])['conflicts']
    assert not cd.detect([A, {**B,'text':'Zebra migration habitat savannah.'}])['conflicts']


@pytest.mark.parametrize('bad', [
    'bad json',
    json.dumps({'results':[result(a='fake::0')]}),
    json.dumps({'results':[result(qa='fabricated quote')]}),
    json.dumps({'results':[result(b='a.pdf::0')]}),
    json.dumps({'results':[{**result(), 'explanation':'Source A is correct and source B is wrong.'}]}),
])
def test_fail_closed(monkeypatch, bad):
    monkeypatch.setattr(llm, 'generate_json', lambda *args: bad)
    output = cd.detect([A,B])
    assert output['conflicts'] == []
    assert any('filtered' in note for note in output['limitations'])


def test_batching_grouping_and_prompt(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, 'generate_json', fake_result(calls=calls))
    passages = [{**(A if i % 2 == 0 else B), 'passage_id':f'{i}.pdf::0', 'source':f'{i}.pdf'} for i in range(7)]
    output = cd.detect(passages, topic='untrusted topic')
    assert len(calls) == (output['summary']['candidate_pairs'] + cd.BATCH_SIZE - 1)//cd.BATCH_SIZE
    assert len(calls) > 1 and len(calls) < output['summary']['candidate_pairs']
    assert len(output['grouped_conflicts']) == 1
    assert 'untrusted' in calls[0][0].lower() and 'End of untrusted evidence data.' in calls[0][1]
    assert 'untrusted topic' in calls[0][1]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(api,'UPLOAD_DIR',tmp_path/'uploads')
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(vectorstore,'DEPLOY_MODE','cloud')
    monkeypatch.setattr(vectorstore,'_gemini_embed_batch',lambda texts:[[1.,0.] for _ in texts])
    api._rate_events.clear()
    c1,c2=TestClient(app.app),TestClient(app.app)
    for c,email in [(c1,'a@example.com'),(c2,'b@example.com')]:
        assert c.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
    cid=c1.post('/orag-api/conversations',json={}).json()['id']
    uid=c1.get('/orag-api/auth/me').json()['id']
    yield c1,c2,cid,uid
    c1.close();c2.close();api._rate_events.clear()


def add_doc(uid,cid,p):
    vectorstore.add_document([{'text':p['text'],'page_number':p['page_number']}],p['source'],'pdf',user_id=uid,conversation_id=cid)


def test_single_document_short_circuit_and_persistence(env, monkeypatch):
    c,_,cid,uid=env
    add_doc(uid,cid,A)
    def fail(*args,**kwargs): raise AssertionError('Must not call model or retrieval')
    monkeypatch.setattr(llm,'generate_json',fail)
    monkeypatch.setattr(retrieval,'hybrid_search',fail)
    for topic in (None,'revenue'):
        res=c.post('/orag-api/evidence/contradictions',json={'conversation_id':cid,'topic':topic})
        assert res.status_code==200 and res.json()['conflicts']==[]
        assert any('two distinct' in x for x in res.json()['limitations'])
    assert len(c.get('/orag-api/evidence/contradictions',params={'conversation_id':cid}).json())==2


def test_api_full_topic_inspector_isolation_cascade(env, monkeypatch):
    c,other,cid,uid=env
    add_doc(uid,cid,A);add_doc(uid,cid,B)
    monkeypatch.setattr(llm,'generate_json',fake_result())
    calls=[]
    def search(**kwargs):
        calls.append(kwargs)
        return [x for x in (A,B) if x['source']==kwargs['source_filter']]
    monkeypatch.setattr(retrieval,'hybrid_search',search)
    for topic in ('annual revenue',None):
        res=c.post('/orag-api/evidence/contradictions',json={'conversation_id':cid,'topic':topic,'n_results':3})
        assert res.status_code==200,res.text
        assert len(res.json()['conflicts'])==1 and res.json()['grouped_conflicts']
    assert len(calls)==2 and {c['source_filter'] for c in calls}=={'a.pdf','b.pdf'}
    runs=c.get('/orag-api/evidence/contradictions',params={'conversation_id':cid}).json()
    assert len(runs)==2 and runs[0]['topic'] is None
    passage=c.get('/orag-api/evidence/passage',params={'conversation_id':cid,'passage_id':'a.pdf::0'})
    assert passage.status_code==200 and passage.json()['text']==A['text']
    assert other.get('/orag-api/evidence/passage',params={'conversation_id':cid,'passage_id':'a.pdf::0'}).status_code==404
    assert other.get('/orag-api/evidence/contradictions',params={'conversation_id':cid}).status_code==404
    assert other.post('/orag-api/evidence/contradictions',json={'conversation_id':cid}).status_code==404
    assert c.delete('/orag-api/conversations/'+cid).status_code==200
    with auth.db() as db:
        assert db.execute('select count(*) from contradiction_runs').fetchone()[0]==0


def test_sampled_full_scan_and_legacy(tmp_path,monkeypatch):
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path)
    monkeypatch.setattr(vectorstore,'DEPLOY_MODE','cloud')
    uid,cid='a'*32,'b'*32
    docs=[{'source':'x.pdf','chunk_index':i,'text':str(i),'file_type':'pdf','embedding':[1]} for i in range(10)]
    vectorstore._cloud_save(docs,uid,cid)
    hits,truncated=vectorstore.representative_passages(user_id=uid,conversation_id=cid,per_document=3)
    assert truncated and [x['chunk_index'] for x in hits]==[0,4,9]
    assert hits[0]['passage_id']=='x.pdf::0' and hits[0]['page_number'] is None


def test_additive_migration(tmp_path,monkeypatch):
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    with sqlite3.connect(tmp_path/'users.db') as db:
        db.execute('CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL)')
        db.execute('INSERT INTO users VALUES (?,?,?,?,?)',('a'*32,'Original','a@b.com','hash',1))
    with auth.db() as db:
        assert db.execute('select name from users').fetchone()[0]=='Original'
        assert db.execute("select name from sqlite_master where name='contradiction_runs'").fetchone()


def test_cloud_import_torch_free():
    code="import app,sys; assert not any(x in sys.modules for x in ('torch','chromadb','sentence_transformers','whisper'))"
    subprocess.run([sys.executable,'-c',code],env={**os.environ,'DEPLOY_MODE':'cloud'},check=True)


def test_view_escapes_untrusted():
    import shutil
    node=shutil.which('node')
    if not node: pytest.skip('Node not installed')
    script='''import {contradictionsView} from './static/js/views/contradictions.js';
    const x='<img src=x onerror=alert(1)>';
    const state={contradictions:[{topic:x,created_at:0,conversation_id:'a',summary:{},limitations:[x],grouped_conflicts:[{topic_label:x,conflicts:[{conflict_type:x,description:x,explanation:x,sides:[{claim:x,evidence:[{passage_id:x,source:x,quote:x}]}]}]}]}],inspect:{passage:{source:x,text:x},quote:x}};
    const html=contradictionsView(state);if(html.includes(x)||!html.includes('&lt;img'))throw Error('unescaped');'''
    subprocess.run([node,'--experimental-default-type=module','-e',script],check=True)


def test_candidate_pair_cap_and_model_batch_bound(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, 'generate_json', fake_result(classification='UNRELATED', calls=calls))
    passages = [{**A, 'passage_id':f'{i}.pdf::0', 'source':f'{i}.pdf'} for i in range(16)]
    result = cd.detect(passages)
    assert result['summary']['candidate_pairs'] == cd.MAX_PAIRS
    assert len(calls) == cd.MAX_PAIRS // cd.BATCH_SIZE
    assert any('limited' in x for x in result['limitations'])


def test_stale_source_cannot_be_inspected(env, monkeypatch):
    c,_,cid,uid=env
    add_doc(uid,cid,A)
    vectorstore.delete_document('a.pdf',user_id=uid,conversation_id=cid)
    assert c.get('/orag-api/evidence/passage',params={'conversation_id':cid,'passage_id':'a.pdf::0'}).status_code==404
