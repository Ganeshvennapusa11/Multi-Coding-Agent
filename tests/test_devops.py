from fastapi.testclient import TestClient
from devops.app import app
from devops.workflows import build_workflow, redact, Report, Finding
import pytest

client = TestClient(app)


@pytest.mark.parametrize('mode', ['issue','logs','tests','release'])
def test_analysis(mode):
    response = client.post('/api/analyze', json={'mode':mode,'source':'login failed\nrequest timed out\npassword=secret123'})
    assert response.status_code == 200
    body = response.json()
    assert body['engine'] == 'local'
    assert body['report']['findings']
    assert 'secret123' not in response.text
    assert all(set(f['evidence']) <= {1,2,3} for f in body['report']['findings'])


def test_secret_redaction():
    assert 'private' not in redact('mongodb://user:private@host token=private')
    assert 'ghp_abc123' not in redact('ghp_abc123')
    assert 'with spaces' not in redact('password="secret with spaces"')
    assert 'dXNlcjpwYXNz' not in redact('Authorization: Basic dXNlcjpwYXNz')


def test_whitespace_and_invalid_repo():
    assert client.post('/api/analyze', json={'mode':'logs','source':'   '}).status_code == 422
    assert client.post('/api/github/issue',json={'repository':'../repo','issue':1}).status_code == 422


def test_hosted_ai_requires_own_key(monkeypatch):
    monkeypatch.setenv('RENDER','true')
    assert client.post('/api/analyze',json={'mode':'logs','source':'timeout','use_ai':True}).status_code == 401
    assert client.post('/api/analyze',json={'mode':'logs','source':'timeout'}).status_code == 200


def test_invalid_reference_rejected():
    class Fake:
        def with_structured_output(self, schema, **kwargs): return self
        def invoke(self, messages):
            return Report(summary='Fake',findings=[Finding(title='Fake',detail='Fake',evidence=[999])],next_steps=['Review'],limitations=[])
    with pytest.raises(ValueError, match='evidence'):
        build_workflow(Fake()).invoke({'mode':'logs','source':'one line'})


def test_github_fetch(monkeypatch):
    import httpx
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url,headers):
            assert url == 'https://api.github.com/repos/example/project/issues/9'
            return httpx.Response(200, request=httpx.Request('GET',url),json={'title':'Login error','state':'open','body':'Reproduce on startup','html_url':'https://github.com/example/project/issues/9'})
    monkeypatch.setattr('devops.app.httpx.Client', FakeClient)
    assert 'Login error' in client.post('/api/github/issue',json={'repository':'example/project','issue':9}).json()['source']
    response = client.post('/api/analyze',json={'mode':'issue','github_issue':{'repository':'example/project','issue':9}})
    assert response.status_code == 200
    assert 'Login error' in response.json()['evidence'][0]['text']


def test_invalid_evidence_combinations_and_no_key_echo():
    ref = {'repository':'example/project','issue':9}
    for payload in [{'mode':'logs','github_issue':ref}, {'mode':'issue','source':'manual text','github_issue':ref}]:
        response = client.post('/api/analyze',json={**payload,'api_key':'secret-example'})
        assert response.status_code == 422
        assert 'secret-example' not in response.text


def test_github_rate_limit(monkeypatch):
    import httpx
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url,headers):
            return httpx.Response(403,request=httpx.Request('GET',url),headers={'x-ratelimit-remaining':'0'})
    monkeypatch.setattr('devops.app.httpx.Client', FakeClient)
    response = client.post('/api/analyze',json={'mode':'issue','github_issue':{'repository':'example/project','issue':9}})
    assert response.status_code == 429
    assert 'GitHub rate limit' in response.json()['detail']
