import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.embedding_retrieval import EmbeddingIndex
from app.hybrid import HybridIndex
from app.ingest import chunk_documents
from app.llm import LLMConfigurationError, LLMError, OpenAICompatibleLLM
from app.qa import NO_EVIDENCE_ANSWER, answer_question
from app.retrieval import BM25Index

app = FastAPI(title="agent-kb")
app.state.chunks = []
app.state.index = BM25Index([])
app.state.llm = None
app.state.retriever = "bm25"


class DocumentInput(BaseModel):
    source: str = Field(min_length=1)
    text: str


class IngestRequest(BaseModel):
    documents: list[DocumentInput]
    chunk_size: int = Field(default=500, gt=0)
    overlap: int = Field(default=50, ge=0)
    retriever: Literal["bm25", "embedding", "hybrid"] = "bm25"


class IngestResponse(BaseModel):
    document_count: int
    chunk_count: int
    retriever: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, gt=0)


class SearchResult(BaseModel):
    source: str
    chunk_index: int
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    retriever: str
    results: list[SearchResult]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, gt=0)


class CitationModel(BaseModel):
    source: str
    chunk_index: int


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationModel]
    contexts: list[SearchResult]


class AgentRequest(BaseModel):
    task: str = Field(min_length=1)
    max_steps: int = Field(default=5, ge=1, le=10)


class AgentResponse(BaseModel):
    task: str
    answer: str
    citations: list[CitationModel]
    contexts: list[SearchResult]
    trace: list[dict[str, Any]]
    steps: int


@app.get("/")
def root():
    return {"service": "agent-kb", "health": "/health", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-kb"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    """Replace the in-memory knowledge base with new chunks and a new index."""
    documents = [document.model_dump() for document in request.documents]
    try:
        chunks = chunk_documents(
            documents,
            chunk_size=request.chunk_size,
            overlap=request.overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        if request.retriever == "bm25":
            index = BM25Index(chunks)
        else:
            local_only = os.getenv(
                "EMBEDDING_LOCAL_FILES_ONLY", "1"
            ).strip().lower() not in {"0", "false", "no"}
            embedding_index = EmbeddingIndex(chunks, local_files_only=local_only)
            if request.retriever == "embedding":
                index = embedding_index
            else:
                index = HybridIndex(BM25Index(chunks), embedding_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"failed to initialize {request.retriever} index: {exc}",
        ) from exc

    app.state.chunks = chunks
    app.state.index = index
    app.state.retriever = request.retriever
    return IngestResponse(
        document_count=len(documents),
        chunk_count=len(chunks),
        retriever=request.retriever,
    )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    """Search the current in-memory index and return Top-k chunks."""
    results = app.state.index.search(request.query, top_k=request.top_k)
    return SearchResponse(
        query=request.query,
        retriever=app.state.retriever,
        results=results,
    )


def _get_llm():
    if app.state.llm is None:
        app.state.llm = OpenAICompatibleLLM.from_env()
    return app.state.llm


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question from retrieved chunks, requiring valid citations."""
    if not app.state.chunks:
        raise HTTPException(
            status_code=409,
            detail="no documents ingested; call POST /ingest first",
        )

    if not app.state.index.search(request.question, top_k=request.top_k):
        return AskResponse(
            question=request.question,
            answer=NO_EVIDENCE_ANSWER,
            citations=[],
            contexts=[],
        )

    try:
        result = answer_question(
            app.state.index,
            request.question,
            _get_llm(),
            top_k=request.top_k,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AskResponse(
        question=request.question,
        answer=result.answer,
        citations=[
            CitationModel(source=citation.source, chunk_index=citation.chunk_index)
            for citation in result.citations
        ],
        contexts=result.contexts,
    )


@app.post("/agent/run", response_model=AgentResponse)
def agent_run(request: AgentRequest):
    """Run a bounded tool-calling Agent loop over the current knowledge base."""
    if not app.state.chunks:
        raise HTTPException(
            status_code=409,
            detail="no documents ingested; call POST /ingest first",
        )

    try:
        result = run_agent(
            app.state.index,
            app.state.chunks,
            request.task,
            _get_llm(),
            max_steps=request.max_steps,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return AgentResponse(
        task=request.task,
        answer=result.answer,
        citations=[
            CitationModel(source=citation.source, chunk_index=citation.chunk_index)
            for citation in result.citations
        ],
        contexts=result.contexts,
        trace=result.trace,
        steps=result.steps,
    )
