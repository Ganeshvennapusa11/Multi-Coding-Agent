import os
import logging
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, SecretStr, model_validator
from groq import AuthenticationError, RateLimitError, APITimeoutError, BadRequestError, APIConnectionError
from dotenv import load_dotenv

from devops.workflows import Mode, build_workflow

app = FastAPI(title='Developer Operations Assistant', version='1.0.0')
ROOT = Path(__file__).parent
load_dotenv()
logger = logging.getLogger(__name__)
_issue_cache = OrderedDict()
_cache_lock = Lock()
_CACHE_TTL = 300
_CACHE_SIZE = 64


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Validation errors can contain the original input (including API keys).
    return JSONResponse(status_code=422, content={'detail': 'Invalid request. Check the issue reference, input text and API key length.'})


class IssueRequest(BaseModel):
    repository: str = Field(pattern=r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$', max_length=200)
    issue: int = Field(gt=0, le=100000000)


class AnalysisRequest(BaseModel):
    mode: Mode
    source: str | None = Field(default=None, max_length=50000)
    github_issue: IssueRequest | None = None
    use_ai: bool = False
    api_key: SecretStr | None = Field(default=None, max_length=256)

    @model_validator(mode='after')
    def validate_evidence(self):
        if self.github_issue is not None:
            if self.mode != 'issue' or self.source is not None:
                raise ValueError('Provide a GitHub issue reference only for issue triage, or provide text.')
        elif not self.source or not self.source.strip():
            raise ValueError('Input must contain evidence')
        return self


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT/'index.html').read_text(encoding='utf-8')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/api/analyze')
def analyze(request: AnalysisRequest):
    try:
        llm = None
        if request.use_ai:
            from langchain_groq import ChatGroq
            key = request.api_key.get_secret_value().strip() if request.api_key else None
            if os.getenv('RENDER') and not key:
                raise HTTPException(401, 'Enter your own Groq API key to use AI mode on the public demo.')
            llm = ChatGroq(api_key=key or os.getenv('GROQ_API_KEY'), model=os.getenv('DEVOPS_MODEL', 'openai/gpt-oss-20b'), temperature=0,
                           timeout=40, max_retries=1)
        source = fetch_issue(request.github_issue)['source'] if request.github_issue else request.source
        state = build_workflow(llm).invoke({'mode': request.mode, 'source': source})
        return {'report': state['report'].model_dump(), 'evidence': state['evidence'], 'engine': state['engine']}
    except HTTPException:
        raise
    except AuthenticationError:
        raise HTTPException(401, 'Groq rejected the API key. Check that it is valid.')
    except RateLimitError:
        raise HTTPException(429, 'Groq rate limit reached. Wait and try again.')
    except APITimeoutError:
        raise HTTPException(504, 'Groq took too long to respond. Try again shortly.')
    except APIConnectionError:
        raise HTTPException(503, 'Could not connect to Groq. Try again shortly.')
    except BadRequestError:
        logger.warning('Groq rejected an analysis request')
        raise HTTPException(502, 'Groq could not generate a valid report. Retry or provide a shorter evidence excerpt.')
    except ValueError:
        raise HTTPException(502, 'Analysis could not be validated. Review your input or use local mode.')
    except Exception as exc:
        logger.warning('Analysis failed: %s', type(exc).__name__)
        raise HTTPException(503, 'Analysis provider unavailable. Try local mode or check configuration.')


def fetch_issue(request: IssueRequest):
    owner, repo = request.repository.split('/')
    if owner in ('.','..') or repo in ('.','..'):
        raise HTTPException(422, 'Invalid repository')
    headers = {'Accept':'application/vnd.github+json', 'User-Agent':'developer-operations-assistant'}
    if os.getenv('GITHUB_TOKEN') and not os.getenv('RENDER'):
        headers['Authorization'] = 'Bearer '+os.environ['GITHUB_TOKEN']
    # Only unauthenticated public responses may enter the shared cache.
    cacheable = 'Authorization' not in headers
    cache_key = (request.repository.lower(), request.issue)
    if cacheable:
        with _cache_lock:
            cached = _issue_cache.get(cache_key)
            if cached and time.monotonic() - cached[0] < _CACHE_TTL:
                _issue_cache.move_to_end(cache_key)
                return dict(cached[1])
            _issue_cache.pop(cache_key, None)
    try:
        with httpx.Client(timeout=12, follow_redirects=False) as client:
            response = client.get(f'https://api.github.com/repos/{owner}/{repo}/issues/{request.issue}', headers=headers)
            response.raise_for_status()
            item = response.json()
        if 'pull_request' in item:
            raise HTTPException(422, 'Enter an issue number, not a pull request')
        source = f"Issue #{request.issue}: {item['title']}\nState: {item['state']}\n{item.get('body') or ''}"
        result = {'source': source[:50000], 'url': item['html_url']}
        if cacheable:
            with _cache_lock:
                _issue_cache[cache_key] = (time.monotonic(), result)
                _issue_cache.move_to_end(cache_key)
                while len(_issue_cache) > _CACHE_SIZE:
                    _issue_cache.popitem(last=False)
        return dict(result)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429 or (exc.response.status_code == 403 and (exc.response.headers.get('x-ratelimit-remaining') == '0' or exc.response.headers.get('retry-after'))):
            raise HTTPException(429, 'GitHub rate limit reached. Try again later or paste a short issue summary.')
        raise HTTPException(404 if exc.response.status_code == 404 else 502, 'GitHub issue could not be read')
    except httpx.HTTPError:
        raise HTTPException(503, 'GitHub unavailable')
    except (ValueError, KeyError, TypeError):
        raise HTTPException(502, 'GitHub returned an unexpected response. Try again shortly.')


@app.post('/api/github/issue')
def issue(request: IssueRequest):
    return fetch_issue(request)
