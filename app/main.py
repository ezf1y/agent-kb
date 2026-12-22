from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.ingest import chunk_documents
from app.retrieval import BM25Index

app = FastAPI(title="agent-kb")
app.state.chunks = []
app.state.index = BM25Index([])


class DocumentInput(BaseModel):
    source: str = Field(min_length=1)
    text: str


class IngestRequest(BaseModel):
    documents: list[DocumentInput]
    chunk_size: int = Field(default=500, gt=0)
    overlap: int = Field(default=50, ge=0)


class IngestResponse(BaseModel):
    document_count: int
    chunk_count: int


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
    results: list[SearchResult]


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

    app.state.chunks = chunks
    app.state.index = BM25Index(chunks)
    return IngestResponse(
        document_count=len(documents),
        chunk_count=len(chunks),
    )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    """Search the current in-memory index and return Top-k chunks."""
    results = app.state.index.search(request.query, top_k=request.top_k)
    return SearchResponse(query=request.query, results=results)
