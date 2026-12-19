import json
import os
import subprocess
import sys

import networkx as nx
import pytest
from fastapi.testclient import TestClient
import api
import app
import auth
import bm25_index
import knowledge_graph as kg
import llm
import vectorstore

A={'passage_id':'a.pdf::0','source':'a.pdf','page_number':1,'text':'Acme Corp builds Delta Engine for research.'}
B={'passage_id':'b.pdf::0','source':'b.pdf','page_number':2,'text':'ACME builds Delta Engine for production.'}


def response(data):
    entities=[];relations=[]
    for p in data['passages']:
        company='Acme Corp' if p['passage_id'].startswith('a.') else 'ACME'
        entities.extend([{'name':company,'type':'ORGANIZATION','aliases':['Acme' if company=='Acme Corp' else 'Acme Corp']},
                         {'name':'Delta Engine','type':'PRODUCT','aliases':[]}])
        relations.append({'source_entity':company,'relation':'builds','target_entity':'Delta Engine','passage_id':p['passage_id'],'quote':p['text']})
    return {'entities':entities,'relationships':relations}


def fake(calls=None):
    def run(system,prompt):
        if calls is not None:calls.append((system,prompt))
        data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0])
        return json.dumps(response(data))
    return run


def test_batched_merge_networkx_and_prompt(monkeypatch):
    calls=[];monkeypatch.setattr(llm,'generate_json',fake(calls))
    g=kg.construct([A,B])
    assert len(calls)==1 and 'untrusted' in calls[0][0].lower() and 'End of untrusted evidence data.' in calls[0][1]
    assert g['stats']=={'node_count':2,'edge_count':1,'cross_document_entities':2,'connected_components':1}
    company=next(n for n in g['nodes'] if n['type']=='ORGANIZATION')
    assert company['cross_document'] and company['documents']==['a.pdf','b.pdf'] and company['mention_count']==2
    assert company['degree']==1 and len(g['edges'][0]['evidence_refs'])==2
    assert kg.construct([A,B],existing=g)['nodes'][0]['entity_id']==g['nodes'][0]['entity_id']
    graph=nx.MultiDiGraph();graph.add_nodes_from([n['entity_id'] for n in g['nodes']]);graph.add_edges_from([(e['source_entity_id'],e['target_entity_id']) for e in g['edges']])
    assert graph.number_of_nodes()==2 and nx.number_weakly_connected_components(graph)==1


@pytest.mark.parametrize('kind',['malformed','fabricated','ungrounded','selfloop','missing_entity'])
def test_fail_closed(monkeypatch,kind):
    data=response({'passages':[A]})
    if kind=='malformed':out='not json'
    else:
        if kind=='fabricated':data['relationships'][0]['passage_id']='fake'
        if kind=='ungrounded':data['relationships'][0]['quote']='Acme Corp builds fake'
        if kind=='selfloop':data['relationships'][0]['target_entity']='Acme Corp'
        if kind=='missing_entity':data['relationships'][0]['target_entity']='unknown'
        out=json.dumps(data)
    monkeypatch.setattr(llm,'generate_json',lambda *args:out)
    graph=kg.construct([A])
    assert graph['nodes']==[] and graph['edges']==[] and graph['limitations']


def test_bounds_and_batch_count(monkeypatch):
    monkeypatch.setattr(kg,'MAX_NODES',2)
    calls=[]
    def run(system,prompt):
        calls.append(prompt);data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0])
        ents=[];rels=[]
        for p in data['passages']:
            i=p['passage_id'];ents.extend([{'name':'Acme','type':'ORGANIZATION'}, {'name':i,'type':'PRODUCT'}])
            rels.append({'source_entity':'Acme','target_entity':i,'relation':'builds','passage_id':i,'quote':p['text']})
        return json.dumps({'entities':ents,'relationships':rels})
    monkeypatch.setattr(llm,'generate_json',run)
    passages=[{'passage_id':f'Product{i}','source':f'{i}.pdf','text':f'Acme builds Product{i}','page_number':None} for i in range(9)]
    g=kg.construct(passages)
    assert len(calls)==3 and g['stats']['node_count']<=2 and g['stats']['edge_count']<=kg.MAX_EDGES
    assert any('dropped' in x for x in g['limitations'])


@pytest.fixture
def env(tmp_path,monkeypatch):
    data=tmp_path/'data'
    for module in (auth,vectorstore,bm25_index,kg):monkeypatch.setattr(module,'DATA_DIR',data)
    monkeypatch.setattr(api,'UPLOAD_DIR',tmp_path/'uploads')
    monkeypatch.setattr(vectorstore,'DEPLOY_MODE','cloud')
    monkeypatch.setattr(vectorstore,'_gemini_embed_batch',lambda texts:[[1.,0.] for _ in texts])
    monkeypatch.setattr(llm,'generate_json',fake())
    bm25_index._indexes.clear();api._rate_events.clear()
    a,b=TestClient(app.app),TestClient(app.app)
    for c,email in [(a,'a@example.org'),(b,'b@example.org')]:
        assert c.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
    cid=a.post('/orag-api/conversations',json={}).json()['id'];uid=a.get('/orag-api/auth/me').json()['id']
    yield a,b,cid,uid,data
    a.close();b.close();bm25_index._indexes.clear();api._rate_events.clear()


def add(uid,cid,p):
    vectorstore.add_document([{'text':p['text'],'page_number':p['page_number']}],p['source'],'pdf',user_id=uid,conversation_id=cid)
    bm25_index.get_bm25(uid,cid).add_documents([{'text':p['text'],'page_number':p['page_number']}],p['source'],'pdf')


def test_api_build_entity_isolation_prune_and_cleanup(env):
    a,b,cid,uid,data=env
    empty=a.get('/orag-api/knowledge-graph',params={'conversation_id':cid})
    assert empty.status_code==200 and not empty.json()['built']
    assert a.post('/orag-api/knowledge-graph/build',json={'conversation_id':cid}).status_code==400
    add(uid,cid,A);add(uid,cid,B)
    res=a.post('/orag-api/knowledge-graph/build',json={'conversation_id':cid,'max_passages':8})
    assert res.status_code==200,res.text
    graph=res.json();assert graph['stats']['node_count']==2 and graph['stats']['cross_document_entities']==2
    path=data/uid/cid/'knowledge_graph.json';assert path.exists()
    node=next(n for n in graph['nodes'] if n['type']=='ORGANIZATION')
    detail=a.get('/orag-api/knowledge-graph/entities/'+node['entity_id'],params={'conversation_id':cid})
    assert detail.status_code==200 and len(detail.json()['supporting_passages'])==2
    assert detail.json()['supporting_passages'][0]['snippet'] and detail.json()['relationships']
    assert a.get('/orag-api/knowledge-graph/entities/missing',params={'conversation_id':cid}).status_code==404
    assert b.get('/orag-api/knowledge-graph',params={'conversation_id':cid}).status_code==404
    assert b.get('/orag-api/knowledge-graph/entities/'+node['entity_id'],params={'conversation_id':cid}).status_code==404
    assert b.post('/orag-api/knowledge-graph/build',json={'conversation_id':cid}).status_code==404
    assert a.delete('/orag-api/documents/a.pdf',params={'conversation_id':cid}).status_code==200
    pruned=a.get('/orag-api/knowledge-graph',params={'conversation_id':cid}).json()
    assert pruned['stats']['node_count']==2 and pruned['stats']['edge_count']==1 and pruned['stats']['cross_document_entities']==0
    assert {r['source'] for r in pruned['evidence_refs']}=={'b.pdf'}
    assert a.delete('/orag-api/documents/b.pdf',params={'conversation_id':cid}).status_code==200
    assert a.get('/orag-api/knowledge-graph',params={'conversation_id':cid}).json()['nodes']==[]
    assert a.delete('/orag-api/conversations/'+cid).status_code==200 and not path.exists()


def test_stale_passage_excluded_from_entity_detail(env):
    a,_,cid,uid,_=env;add(uid,cid,A)
    graph=a.post('/orag-api/knowledge-graph/build',json={'conversation_id':cid}).json()
    vectorstore.delete_document('a.pdf',user_id=uid,conversation_id=cid)
    detail=a.get('/orag-api/knowledge-graph/entities/'+graph['nodes'][0]['entity_id'],params={'conversation_id':cid}).json()
    assert detail['supporting_passages']==[] and detail['stale_evidence_count']==1


def test_cloud_torch_free_and_local_vendor():
    code="import app,sys; assert not any(x in sys.modules for x in ('torch','chromadb','sentence_transformers','whisper'))"
    subprocess.run([sys.executable,'-c',code],env={**os.environ,'DEPLOY_MODE':'cloud'},check=True)
    from pathlib import Path
    html=Path('static/index.html').read_text();js=Path('static/js/views/graph.js').read_text()
    assert 'https://' not in html and 'https://' not in js
    assert '/static/vendor/cytoscape.min.js' in html
    assert Path('static/vendor/cytoscape.min.js').stat().st_size>10000
    assert Path('static/vendor/CYTOSCAPE_LICENSE.txt').is_file()


def test_graph_view_escapes_untrusted():
    import shutil
    node=shutil.which('node')
    if not node:pytest.skip('Node unavailable')
    script='''import {graphView} from './static/js/views/graph.js';const x='<img src=x onerror=alert(1)>';
    const state={cid:'a',filters:{query:x},payload:{built:true,nodes:[{entity_id:'x',name:x}],limitations:[x],stats:{}},detail:{entity:{name:x,type:x,aliases:[x],supporting_documents:[x],relationships:[{source_entity_id:'x',target_entity_id:x,relation:x}],supporting_passages:[{source:x,quote:x,snippet:x}]}}};
    const h=graphView(state,[{id:'a',t:x}],'a');if(h.includes(x)||!h.includes('&lt;img'))throw Error('unescaped');'''
    subprocess.run([node,'--experimental-default-type=module','-e',script],check=True)


def test_atomic_write_does_not_replace_existing_on_failure(env,monkeypatch):
    a,_,cid,uid,_=env;add(uid,cid,A)
    old=a.post('/orag-api/knowledge-graph/build',json={'conversation_id':cid}).json()
    def fail(*args):raise OSError('simulated write failure')
    monkeypatch.setattr(kg.os,'replace',fail)
    with pytest.raises(OSError):kg.save(uid,cid,{'broken':True})
    assert kg.load(uid,cid)==old


def test_quote_must_name_both_entities(monkeypatch):
    data=response({'passages':[A]})
    data['relationships'][0]['quote']='Acme Corp builds'
    monkeypatch.setattr(llm,'generate_json',lambda *args:json.dumps(data))
    graph=kg.construct([A])
    assert not graph['edges'] and any('dropped' in x for x in graph['limitations'])


def test_cytoscape_bundle_executes_headless():
    import shutil
    node=shutil.which('node')
    if not node:pytest.skip('Node unavailable')
    script="const c=require('./static/vendor/cytoscape.min.js');const g=c({headless:true,elements:[{data:{id:'a'}},{data:{id:'b'}},{data:{id:'e',source:'a',target:'b'}}]});if(g.nodes().length!==2||g.edges().length!==1)throw Error('failed');g.destroy();"
    subprocess.run([node,'-e',script],check=True)
