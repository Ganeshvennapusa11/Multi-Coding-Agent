from fastapi.testclient import TestClient
from devops.app import app
from devops.workflows import build_workflow, redact, Report, Finding, collect
import pytest

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_issue_cache():
    from devops.app import _issue_cache
    _issue_cache.clear()
    yield
    _issue_cache.clear()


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
    assert 'example-jwt-value' not in redact('JWT_SECRET=example-jwt-value')
    assert 'example-api-value' not in redact('GROQ_API_KEY=example-api-value')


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
    calls = []
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url,headers):
            calls.append(url)
            assert url == 'https://api.github.com/repos/example/project/issues/9'
            return httpx.Response(200, request=httpx.Request('GET',url),json={'title':'Login error','state':'open','body':'Reproduce on startup','html_url':'https://github.com/example/project/issues/9'})
    monkeypatch.setattr('devops.app.httpx.Client', FakeClient)
    assert 'Login error' in client.post('/api/github/issue',json={'repository':'example/project','issue':9}).json()['source']
    response = client.post('/api/analyze',json={'mode':'issue','github_issue':{'repository':'example/project','issue':9}})
    assert response.status_code == 200
    assert 'Login error' in response.json()['evidence'][0]['text']
    assert len(calls) == 1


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


def test_private_issue_is_not_cached(monkeypatch):
    import httpx
    calls = []
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url,headers):
            calls.append(headers.get('Authorization'))
            return httpx.Response(200,request=httpx.Request('GET',url),json={'title':'Issue','state':'open','body':'test','html_url':'https://github.com/example/project/issues/9'})
    monkeypatch.delenv('RENDER', raising=False)
    monkeypatch.setenv('GITHUB_TOKEN','private-test-token')
    monkeypatch.setattr('devops.app.httpx.Client',FakeClient)
    ref={'repository':'example/project','issue':9}
    assert client.post('/api/github/issue',json=ref).status_code == 200
    monkeypatch.delenv('GITHUB_TOKEN')
    assert client.post('/api/github/issue',json=ref).status_code == 200
    assert calls == ['Bearer private-test-token', None]


def test_long_evidence_preserves_error_and_tail():
    lines = ['INFO normal activity'] * 160
    lines[81] = 'ValueError: request context mismatch'
    lines[-1] = 'Python 3.12, Flask 3.1.1'
    evidence = collect({'source':'\n'.join(lines)})['evidence']
    assert len(evidence) <= 100
    assert {1,82,160} <= {x['id'] for x in evidence}
    assert sum(len(x['text']) for x in evidence) <= 12000
    result = build_workflow().invoke({'mode':'logs','source':'\n'.join(lines)})
    assert 'omitted lines' in result['report'].limitations[-1]


def test_retry_invalid_model_evidence():
    class Fake:
        calls = 0
        def with_structured_output(self, schema, **kwargs): return self
        def invoke(self, messages):
            self.calls += 1
            return Report(summary='Report',findings=[Finding(title='Finding',detail='Observed error',evidence=[999 if self.calls==1 else 1])],next_steps=['Review'],limitations=[])
    fake = Fake()
    result = build_workflow(fake).invoke({'mode':'logs','source':'ValueError: test'})
    assert fake.calls == 2
    assert result['report'].findings[0].evidence == [1]
