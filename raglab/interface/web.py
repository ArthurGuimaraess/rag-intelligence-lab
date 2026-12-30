"""Web interface module for RAG Intelligence Lab."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from raglab import RAGPipeline
from raglab.core.ingest_boundary import IngestPathError, allowed_ingest_path
from raglab.generation import SearchMode

app = FastAPI(title="RAG Intelligence Lab", version="0.1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    method: SearchMode = SearchMode.HYBRID
    top_k: int = Field(default=5, ge=1, le=100)


class IngestRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    force: bool = False


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    methods: list[SearchMode] | None = Field(default=None, max_length=3)
    top_k: int = Field(default=10, ge=1, le=100)


class _PipelineState:
    pipeline: RAGPipeline | None = None


_state = _PipelineState()
_pipeline_lock = Lock()
_ingest_lock = Lock()


def get_pipeline() -> RAGPipeline:
    with _pipeline_lock:
        if _state.pipeline is None:
            candidate = RAGPipeline()
            candidate.initialize()
            _state.pipeline = candidate
        return _state.pipeline


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"request": request})


@app.post("/api/query")
def query_api(req: QueryRequest) -> JSONResponse:
    p = get_pipeline()
    return JSONResponse(p.query(req.question, top_k=req.top_k, mode=req.method))


@app.post("/api/ingest")
def ingest_api(req: IngestRequest) -> JSONResponse:
    # Only a dedicated inbox is accepted through the web interface.
    project = Path.cwd().resolve()
    root = project / "data" / "ingest"
    if not root.resolve().is_relative_to(project):
        raise HTTPException(status_code=403, detail="Invalid ingestion directory")
    try:
        path = allowed_ingest_path(req.path, root)
    except IngestPathError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=403, detail="Cannot access ingestion path") from exc
    with _ingest_lock:
        p = get_pipeline()
        results = p.ingest(path, force=req.force)
        p.index_documents(results if isinstance(results, list) else [results])
        stats = p.stats
    return JSONResponse(
        {"documents": stats["store_stats"]["documents"], "chunks": stats["store_stats"]["chunks"]}
    )


@app.post("/api/compare")
def compare_api(req: CompareRequest) -> JSONResponse:
    p = get_pipeline()
    methods = req.methods or list(SearchMode)
    results = {}
    for method in methods:
        retrieved = p.retrieve(req.query, top_k=req.top_k, mode=method)
        results[method.value] = [
            {"rank": r.rank, "chunk_id": r.chunk_id, "score": r.score, "text": r.text[:200]}
            for r in retrieved
        ]
    return JSONResponse({"query": req.query, "results": results})


@app.get("/api/stats")
def stats_api() -> JSONResponse:
    p = get_pipeline()
    return JSONResponse(p.stats)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# Templates
templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=templates_dir)


def create_app() -> FastAPI:
    return app
