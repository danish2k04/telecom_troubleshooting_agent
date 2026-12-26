"""A small HTTP API over the same code as the command line: /search, /ask and /health."""

import threading
from importlib import resources
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from specrag.answer import DEFAULT_MODEL, OLLAMA_URL, LLMError, answer_question
from specrag.search import Searcher

MAX_QUESTION_CHARS = 2000
STATIC = resources.files("specrag").joinpath("static")
# The web page (src/specrag/static/index.html): one file, nothing loaded from other sites.
PAGE = STATIC.joinpath("index.html").read_text(encoding="utf-8")
# Its fonts, read once. Only these exact file names can be requested (no path is ever built from
# the URL), so there is nothing to traverse.
FONTS = {
    f.name: f.read_bytes() for f in STATIC.joinpath("fonts").iterdir() if f.name.endswith(".woff2")
}
# The same rules as the <meta> tag in the page, plus frame-ancestors (a <meta> tag cannot set it).
PAGE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(5, ge=1, le=20)
    method: Literal["hybrid", "bm25", "vector"] = "hybrid"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(5, ge=1, le=10)  # each section is up to ~300 words; 10 still fits the context


class Section(BaseModel):
    section: str
    title: str
    part: int
    n_parts: int
    score: float
    text: str
    cited: bool | None = None  # only set by /ask: did the answer cite this section?


class SearchResponse(BaseModel):
    question: str
    results: list[Section]


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool  # the model said the sources do not contain the answer
    cited: list[str]
    warnings: list[str]  # e.g. cites a section it was not given, or cites nothing
    sources: list[Section]
    model: str


def create_app(
    searcher: Searcher,
    spec: str = "38.300",
    version: str = "j50",
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
) -> FastAPI:
    """Build the web app around an already loaded searcher (so tests can pass a small one)."""
    app = FastAPI(title="specrag", description=f"Questions about 3GPP TS {spec} ({version})")
    # One request at a time: the local model answers one question at a time anyway, and this
    # keeps the embedding model free of concurrent calls.
    lock = threading.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, err: RequestValidationError) -> JSONResponse:
        # FastAPI's own 422 echoes the rejected input back. That can be megabytes, and a value
        # such as NaN cannot be written as JSON at all. Say what is wrong, not what was sent.
        problems = [
            {"loc": list(e["loc"]), "msg": str(e["msg"]), "type": e["type"]} for e in err.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": problems})

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = PAGE_CSP
        return response

    # `async def` runs on the event loop, not in the pool of worker threads. A long /ask holds
    # one worker per waiting request, and these two must still answer while that happens.
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def home() -> str:
        return PAGE

    @app.get("/fonts/{name}", include_in_schema=False)
    async def font(name: str) -> Response:
        data = FONTS.get(name)
        if data is None:
            raise HTTPException(status_code=404, detail="No such font")
        return Response(
            data,
            media_type="font/woff2",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "spec": spec, "version": version, "chunks": len(searcher.chunks)}

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        try:
            with lock:
                hits = searcher.search(request.question, k=request.k, method=request.method)
        except ValueError as err:  # e.g. a question with no letters or digits
            raise HTTPException(status_code=422, detail=str(err)) from err
        return SearchResponse(
            question=request.question, results=[to_section(hit) for hit in hits]
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            with lock:
                answer = answer_question(
                    searcher, request.question, k=request.k, model=model, base_url=ollama_url
                )
        except LLMError as err:  # the model server is down, slow or answered badly
            raise HTTPException(status_code=502, detail=str(err)) from err
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        cited = set(answer.report.cited)
        return AskResponse(
            question=request.question,
            answer=answer.text,
            refused=answer.report.refused,
            cited=list(answer.report.cited),
            warnings=answer.report.problems,
            sources=[to_section(hit, cited) for hit in answer.hits],
            model=answer.model,
        )

    return app


def to_section(hit, cited: set[str] | None = None) -> Section:
    c = hit.chunk
    return Section(
        section=c.section,
        title=c.title,
        part=c.part,
        n_parts=c.n_parts,
        score=hit.score,
        text=c.text,
        cited=None if cited is None else c.section in cited,
    )


def load_app(
    data_dir: Path, spec: str, version: str, model: str, ollama_url: str
) -> FastAPI:
    """Load the saved index (slow: it reads the embedding model once) and build the app."""
    searcher = Searcher.load(data_dir, spec, version)
    return create_app(searcher, spec, version, model, ollama_url)
