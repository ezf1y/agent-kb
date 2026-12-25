import pytest
from fastapi import HTTPException

from app.llm import OpenAICompatibleLLM
from app.main import (
    AskRequest,
    DocumentInput,
    IngestRequest,
    app,
    ask,
    ingest,
)
from app.qa import NO_EVIDENCE_ANSWER
from app.retrieval import BM25Index


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages = None

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.answer


@pytest.fixture(autouse=True)
def reset_state():
    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.llm = None
    yield
    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.llm = None


def ingest_sample():
    ingest(
        IngestRequest(
            documents=[
                DocumentInput(
                    source="rag.md",
                    text="RAG 是检索增强生成，先检索资料再生成回答。",
                ),
                DocumentInput(
                    source="python.md",
                    text="Python 是一种常用的编程语言。",
                ),
            ],
            chunk_size=100,
            overlap=10,
        )
    )


def test_ask_returns_answer_with_valid_citation_and_prompt_context():
    ingest_sample()
    fake = FakeLLM("RAG 是检索增强生成 [rag.md#0]。")
    app.state.llm = fake

    response = ask(AskRequest(question="RAG 是什么？", top_k=1))

    assert response.answer == "RAG 是检索增强生成 [rag.md#0]。"
    assert [(c.source, c.chunk_index) for c in response.citations] == [("rag.md", 0)]
    assert response.contexts[0].source == "rag.md"
    assert "source=rag.md#0" in fake.messages[-1]["content"]


def test_ask_refuses_answer_without_valid_citation():
    ingest_sample()
    fake = FakeLLM("RAG 是检索增强生成。")
    app.state.llm = fake

    response = ask(AskRequest(question="RAG 是什么？", top_k=1))

    assert response.answer == NO_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.contexts


def test_ask_refuses_answer_with_fabricated_citation():
    ingest_sample()
    fake = FakeLLM("RAG 是检索增强生成 [ghost.md#9]。")
    app.state.llm = fake

    response = ask(AskRequest(question="RAG 是什么？", top_k=1))

    assert response.answer == NO_EVIDENCE_ANSWER
    assert response.citations == []


def test_ask_requires_ingested_documents():
    with pytest.raises(HTTPException) as exc_info:
        ask(AskRequest(question="RAG 是什么？"))

    assert exc_info.value.status_code == 409


def test_ask_requires_llm_configuration(monkeypatch):
    ingest_sample()
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        ask(AskRequest(question="RAG 是什么？", top_k=1))

    assert exc_info.value.status_code == 503


def test_openai_compatible_client_parses_response(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"hello"}}]}'

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["auth"] = req.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr("app.llm.request.urlopen", fake_urlopen)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    llm = OpenAICompatibleLLM.from_env()
    result = llm.chat([{"role": "user", "content": "hi"}])

    assert result == "hello"
    assert captured["url"] == "https://example.com/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["timeout"] == 30.0
