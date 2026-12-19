import math
import pytest
import evaluation


def test_dataset_validates_sources_anchors_and_labels():
    data, corpus=evaluation.load_dataset()
    assert len(corpus)==4 and len(data['queries'])==10
    assert sum(q['unanswerable'] for q in data['queries'])==2
    assert {c['conflict_type'] for c in data['contradiction_cases']}=={'temporal','numeric','factual','entity',None}


def test_retrieval_metrics_and_zero_denominators():
    assert evaluation.recall_at_k(['a','a','b'],['a','b'],2)=={'numerator':1,'denominator':2,'value':.5}
    assert evaluation.reciprocal_rank(['x','b'],['b'],2)==.5
    assert evaluation.reciprocal_rank(['x'],[],1) is None
    assert evaluation.mean_reciprocal_rank([1,.5,None])['value']==.75
    assert evaluation.recall_at_k(['x'],[],1)['value'] is None


def test_citations_unsupported_contradictions_and_latency():
    citations=[{'passage_id':'a','quote':'red'}, {'passage_id':'a','quote':'blue'}]
    assert evaluation.citation_correctness(citations,{'a':'red apple'})['value']==.5
    assert evaluation.citation_correctness([], {})['value'] is None
    assert evaluation.unsupported_claim_rate(3,4)['value']==.25
    m=evaluation.contradiction_metrics([True,True,False],[True,False,True])
    assert m['precision']['value']==m['recall']['value']==m['f1']['value']==.5
    assert evaluation.contradiction_metrics([],[])['f1']['value'] is None
    assert evaluation.latency_stats(range(1,21))=={'count':20,'mean_ms':10.5,'p95_ms':19.0}
    assert evaluation.latency_stats([])['mean_ms'] is None
    with pytest.raises(ValueError): evaluation.latency_stats([math.nan])


def test_backend_end_to_end_and_scoped_results(tmp_path, monkeypatch):
    import json
    import tempfile
    import httpx
    from fastapi.testclient import TestClient
    import api, app, auth, vectorstore, privacy, llm
    api._rate_events.clear()
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(vectorstore,'DATA_DIR',tmp_path/'data')
    temp=tmp_path/'temporary';temp.mkdir();monkeypatch.setattr(tempfile,'tempdir',str(temp))
    monkeypatch.setattr(vectorstore,'_gemini_embed_batch',lambda texts:[[1.,0.] for _ in texts])
    monkeypatch.setattr(vectorstore,'_gemini_embed',lambda *args:[1.,0.])
    def fake(system,prompt):
        if system.startswith('Answer only'):
            data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0]); p=data['passages'][0]
            return json.dumps({'answer':'An answer','claims':['A claim'],'citations':[{'passage_id':p['passage_id'],'quote':p['text'][:12]}]})
        if system.startswith('Judge every indexed'):
            data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0]); p=data['passages'][0]
            return json.dumps({'results':[{'index':i,'verdict':'SUPPORTED','explanation':'Supported','evidence':[{'passage_id':p['passage_id'],'quote':p['text'][:12]}]} for i,_ in enumerate(data['claims'])]})
        if system.startswith('Evaluate whether'):return json.dumps({'relevant':True})
        if system.startswith('Compare the supplied pairs'):
            data=json.loads(prompt.split('\n',1)[1].rsplit('\n',1)[0]);return json.dumps({'results':[{'pair_id':p['pair_id'],'classification':'COMPATIBLE'} for p in data['pairs']]})
        raise AssertionError(system)
    monkeypatch.setattr(llm,'generate_json',fake)
    a,b=TestClient(app.app),TestClient(app.app)
    try:
        for c,email in [(a,'eval-a@example.com'),(b,'eval-b@example.com')]:
            assert c.post('/orag-api/auth/register',json={'name':'Test','email':email,'password':'password1'}).status_code==200
        uid=a.get('/orag-api/auth/me').json()['id']
        auth.update_user_privacy_preferences(uid,'CLOUD')
        before=auth.conversations(uid)
        response=a.post('/orag-api/evaluation/run',json={'configs':['A','B','C','D','E'],'top_k':2,'max_queries':2,'include_generation':True,'include_contradictions':True,'use_ragas':True})
        assert response.status_code==200,response.text
        run=response.json();assert run['status']=='completed'
        result=run['results']; assert set(result['configs'])==set(evaluation.CONFIGS)
        assert result['configs']['hybrid_rerank']['status']=='stage_unavailable'
        assert result['configs']['hybrid_verification']['queries'][0]['pipeline_verification']
        assert result['configs']['vector_only']['answer_faithfulness']['denominator']==2
        assert result['configs']['vector_only']['citation_correctness']['denominator']==2
        assert result['ragas_available'] is False and result['ragas_status']=='unavailable'
        assert '# Evaluation comparison' in run['report_markdown']
        assert a.get('/orag-api/evaluation/results').json()[0]['evaluation_id']==run['evaluation_id']
        assert a.get('/orag-api/evaluation/results/'+run['evaluation_id']).status_code==200
        assert b.get('/orag-api/evaluation/results').json()==[]
        assert b.get('/orag-api/evaluation/results/'+run['evaluation_id']).status_code==404
        assert auth.conversations(uid)==before and not list(temp.iterdir())
    finally:
        a.close();b.close();api._rate_events.clear()


def test_evaluation_rejects_unconsented_hybrid(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    import api,app,auth,privacy,vectorstore
    api._rate_events.clear();monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    monkeypatch.setattr(privacy,'local_dependencies_available',lambda:True)
    monkeypatch.setenv('GROQ_API_KEY','test')
    c=TestClient(app.app)
    try:
        assert c.post('/orag-api/auth/register',json={'name':'Test','email':'eval-c@example.com','password':'password1'}).status_code==200
        uid=c.get('/orag-api/auth/me').json()['id'];auth.update_user_privacy_preferences(uid,'HYBRID')
        response=c.post('/orag-api/evaluation/run',json={'configs':['B'],'max_queries':1,'include_generation':True})
        assert response.status_code==403 and response.json()['error']=='consent_required'
        assert c.get('/orag-api/evaluation/results').json()[0]['status']=='failed'
    finally:c.close();api._rate_events.clear()


def test_evaluation_legacy_additive_and_cloud_import(tmp_path,monkeypatch):
    import os, sqlite3, subprocess, sys
    import auth
    monkeypatch.setattr(auth,'DATA_DIR',tmp_path)
    con=sqlite3.connect(tmp_path/'users.db')
    con.execute('CREATE TABLE users(id TEXT PRIMARY KEY,name TEXT NOT NULL,email TEXT UNIQUE NOT NULL,password_hash TEXT NOT NULL,created_at REAL NOT NULL)')
    con.execute('INSERT INTO users VALUES (?,?,?,?,?)',('a'*32,'Legacy','legacy@example.com','hash',1));con.commit();con.close()
    with auth.db() as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='evaluation_runs'").fetchone()
        assert db.execute('SELECT name FROM users').fetchone()[0]=='Legacy'
    env={**os.environ,'DEPLOY_MODE':'cloud','PRIVACY_MODE':'CLOUD'}
    subprocess.run([sys.executable,'-c','import sys,api,evaluation; assert "torch" not in sys.modules'],env=env,check=True)


def test_optional_ragas_exact_match_adapter(monkeypatch):
    import sys, types, importlib.util
    import privacy, evidence_verification
    fake=types.ModuleType('ragas'); fake.__path__=[]
    metrics=types.ModuleType('ragas.metrics'); schema=types.ModuleType('ragas.dataset_schema')
    invoked=[]
    class Sample:
        def __init__(self,reference,response):self.reference=reference;self.response=response
    class ExactMatch:
        async def _single_turn_ascore(self,sample,callbacks):
            invoked.append((sample.reference,sample.response))
            return float(sample.reference==sample.response)
    metrics.ExactMatch=ExactMatch;schema.SingleTurnSample=Sample
    monkeypatch.setitem(sys.modules,'ragas',fake);monkeypatch.setitem(sys.modules,'ragas.metrics',metrics);monkeypatch.setitem(sys.modules,'ragas.dataset_schema',schema)
    original=importlib.util.find_spec
    monkeypatch.setattr(importlib.util,'find_spec',lambda name,*args:object() if name=='ragas' else original(name,*args))
    monkeypatch.setattr(evaluation,'_answer',lambda *args:{'answer':'ORX-742-B','claims':[],'citations':[]})
    monkeypatch.setattr(evaluation,'_judge_relevance',lambda *args:True)
    monkeypatch.setattr(evidence_verification,'verify_claims',lambda *args:{'claims':[]})
    config={'configs':['bm25_only'],'top_k':2,'max_queries':1,'include_generation':True,'include_contradictions':False,'use_ragas':True}
    with privacy.privacy_scope(privacy.PrivacyContext('',privacy.PrivacyMode.PRIVATE)):
        result=evaluation.run(config)
    assert result['ragas_status']=='completed' and invoked==[('ORX-742-B','ORX-742-B')]
    assert result['ragas_exact_match']['bm25_only']['value']==1


def test_verification_stage_marked_unavailable_without_generation(monkeypatch):
    import privacy
    monkeypatch.setattr(evaluation,'_embeddings',lambda passages,tmp:lambda query,n:passages[:n])
    config={'configs':['hybrid_verification'],'top_k':2,'max_queries':1,'include_generation':False,'include_contradictions':False,'use_ragas':False}
    with privacy.privacy_scope(privacy.PrivacyContext('',privacy.PrivacyMode.PRIVATE)):
        result=evaluation.run(config)
    assert result['configs']['hybrid_verification']['status']=='stage_unavailable'
    assert result['configs']['hybrid_verification']['n_queries']==1


def test_benchmark_frontend_safe_rendering_and_shared_consent():
    import subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    view=(root/'static/js/views/retrieval_lab.js').read_text()
    app=(root/'static/js/app.js').read_text()
    html=(root/'static/index.html').read_text()
    assert '/orag-api/evaluation/run' in view and '/orag-api/evaluation/results' in view
    assert "d.error==='consent_required'" in app and 'privacyUI.consentRequired(d)' in app
    assert 'https://' not in html and 'http://' not in html
    script=r'''
      import {retrievalLabView} from './static/js/views/retrieval_lab.js';
      const bad='<img src=x onerror=alert(1)>';
      const b={tab:'bench',runs:[{evaluation_id:bad,dataset_version:bad,status:bad,created_at:1,results:{metadata:{privacy_mode:bad}}}],
        selected:{evaluation_id:bad,dataset_version:bad,status:bad,error:bad,report_markdown:bad,
        results:{ragas_status:bad,ragas_note:bad,metadata:{privacy_mode:bad},configs:{[bad]:{status:bad,reason:bad,recall_at_k:{value:.75,denominator:2},n_queries:3,n_claims_unscored:1,n_claims_observed:2}}}},error:bad,
        options:{configs:['vector_only'],top_k:5,max_queries:5}};
      const html=retrievalLabView({},[],null,{},b,{mode:'CLOUD'});
      if(html.includes(bad)||!html.includes('&lt;img'))throw Error('unescaped data');
      for(const text of ['0.750 (n=2)','Excluded retrieval queries: 1','Unscored claims: 1 / 2','stage','Markdown comparison report','Reranking is unavailable in CLOUD mode'])
        if(!html.includes(text))throw Error('missing '+text);
      const empty=retrievalLabView({},[],null,{}, {tab:'bench',runs:[],options:{configs:[],top_k:5,max_queries:5}},{});
      if(empty.includes('0.750')||empty.includes('<table'))throw Error('invented benchmark');
    '''
    subprocess.run(['node','--experimental-default-type=module','-e',script],cwd=root,check=True)


def test_benchmark_frontend_requests_selection_and_copy():
    import subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    script=r'''
      import {setupRetrievalLab} from './static/js/views/retrieval_lab.js';
      const events={}, calls=[], state={epoch:1,lab:{},benchmark:null};let copied='';
      globalThis.document={addEventListener:(name,fn)=>{events[name]=fn}};
      globalThis.location={hash:'#debug'};
      Object.defineProperty(globalThis,'navigator',{value:{clipboard:{writeText:async text=>{copied=text}}},configurable:true});
      const request=async(path,opts)=>{calls.push([path,opts]);
        if(path==='/orag-api/evaluation/run')return {evaluation_id:'run-a',report_markdown:'actual report',results:{configs:{}}};
        if(path==='/orag-api/evaluation/results')return [{evaluation_id:'run-a'}];
        if(path==='/orag-api/evaluation/results/run-a')return {evaluation_id:'run-a',report_markdown:'persisted report'};
        throw Error('unexpected '+path);
      };
      setupRetrievalLab({state,request,json:v=>({body:JSON.stringify(v)}),draw:()=>{},toast:()=>{}});
      const click=target=>events.click({target:{closest:selector=>selector===target?({dataset:{labTab:'bench'}}):null}});
      await click('[data-lab-tab]');
      if(calls[0][0]!=='/orag-api/evaluation/results')throw Error('missing list');
      const form={id:'benchmark-form',elements:{top_k:{value:'3'},max_queries:{value:'2'},include_generation:{checked:true},include_contradictions:{checked:false},use_ragas:{checked:false}},querySelectorAll:()=>[{value:'vector_only'},{value:'hybrid_rrf'}]};
      await events.submit({target:form,preventDefault:()=>{}});
      const payload=JSON.parse(calls.find(c=>c[0]==='/orag-api/evaluation/run')[1].body);
      if(payload.top_k!==3||payload.max_queries!==2||payload.configs.length!==2||!payload.include_generation)throw Error('bad run payload');
      await events.change({target:{id:'benchmark-runs',value:'run-a'}});
      await click('[data-benchmark-copy]');
      if(copied!=='persisted report'||state.benchmark.selected.evaluation_id!=='run-a')throw Error('selection/copy broken');
    '''
    subprocess.run(['node','--experimental-default-type=module','-e',script],cwd=root,check=True)
