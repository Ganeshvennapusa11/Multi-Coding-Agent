import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, SecretStr
from dotenv import load_dotenv

from devops.workflows import Mode, build_workflow

app = FastAPI(title='Developer Operations Assistant', version='1.0.0')
ROOT = Path(__file__).parent
load_dotenv()


class AnalysisRequest(BaseModel):
    mode: Mode
    source: str = Field(min_length=1, max_length=50000)
    use_ai: bool = False
    api_key: SecretStr | None = Field(default=None, max_length=256)


class IssueRequest(BaseModel):
    repository: str = Field(pattern=r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$', max_length=200)
    issue: int = Field(gt=0, le=100000000)


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT/'index.html').read_text(encoding='utf-8')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/api/analyze')
def analyze(request: AnalysisRequest):
    if not request.source.strip():
        raise HTTPException(422, 'Input must contain evidence')
    try:
        llm = None
        if request.use_ai:
            from langchain_groq import ChatGroq
            key = request.api_key.get_secret_value().strip() if request.api_key else None
            if os.getenv('RENDER') and not key:
                raise HTTPException(401, 'Enter your own Groq API key to use AI mode on the public demo.')
            llm = ChatGroq(api_key=key or os.getenv('GROQ_API_KEY'), model=os.getenv('DEVOPS_MODEL', 'openai/gpt-oss-20b'), temperature=0,
                           timeout=40, max_retries=1)
        state = build_workflow(llm).invoke({'mode': request.mode, 'source': request.source})
        return {'report': state['report'].model_dump(), 'evidence': state['evidence'], 'engine': state['engine']}
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(502, 'Analysis could not be validated. Review your input or use local mode.')
    except Exception:
        raise HTTPException(503, 'Analysis provider unavailable. Try local mode or check configuration.')


@app.post('/api/github/issue')
def issue(request: IssueRequest):
    owner, repo = request.repository.split('/')
    if owner in ('.','..') or repo in ('.','..'):
        raise HTTPException(422, 'Invalid repository')
    headers = {'Accept':'application/vnd.github+json', 'User-Agent':'developer-operations-assistant'}
    if os.getenv('GITHUB_TOKEN') and not os.getenv('RENDER'):
        headers['Authorization'] = 'Bearer '+os.environ['GITHUB_TOKEN']
    try:
        with httpx.Client(timeout=12, follow_redirects=False) as client:
            response = client.get(f'https://api.github.com/repos/{owner}/{repo}/issues/{request.issue}', headers=headers)
            response.raise_for_status()
            item = response.json()
        if 'pull_request' in item:
            raise HTTPException(422, 'Enter an issue number, not a pull request')
        source = f"Issue #{request.issue}: {item['title']}\nState: {item['state']}\n{item.get('body') or ''}"
        return {'source': source[:50000], 'url': item['html_url']}
    except httpx.HTTPStatusError as exc:
        raise HTTPException(404 if exc.response.status_code == 404 else 502, 'GitHub issue could not be read')
    except httpx.HTTPError:
        raise HTTPException(503, 'GitHub unavailable')
