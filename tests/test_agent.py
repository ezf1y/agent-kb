import copy
import json

import pytest
from fastapi import HTTPException

from app.agent import STEP_LIMIT_ANSWER, TOOL_SCHEMAS, run_agent
from app.llm import OpenAICompatibleLLM
from app.main import (
    AgentRequest,
    DocumentInput,
    IngestRequest,
    agent_run,
    app,
    ingest,
)
from app.qa import NO_EVIDENCE_ANSWER
from app.retrieval import BM25Index


class ScriptedToolLLM:
    def __init__(self, responses: list[dict]):
        self.responses = iter(responses)
        self.calls: list[dict] = []

    def complete(self, messages, *, tools=None):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        return next(self.responses)


def tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


def final_message(content: str) -> dict:
    return {"role": "assistant", "content": content}


@pytest.fixture(autouse=True)
def reset_state():
    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.llm = None
    yield
    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.llm = None


def seed_documents():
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


def test_agent_runs_multiple_tools_and_returns_trace_and_citations():
    seed_documents()
    llm = ScriptedToolLLM(
        [
            tool_call("call_sources", "list_sources", {}),
            tool_call("call_search", "search_kb", {"query": "RAG 是什么", "top_k": 1}),
            final_message("RAG 是检索增强生成 [rag.md#0]。"),
        ]
    )

    result = run_agent(app.state.index, app.state.chunks, "RAG 是什么？", llm, max_steps=5)

    assert result.answer == "RAG 是检索增强生成 [rag.md#0]。"
    assert [(c.source, c.chunk_index) for c in result.citations] == [("rag.md", 0)]
    assert result.steps == 3
    assert result.contexts[0]["source"] == "rag.md"
    assert [entry["type"] for entry in result.trace] == [
        "tool_call",
        "tool_call",
        "final",
    ]
    assert result.trace[0]["tool"] == "list_sources"
    assert result.trace[1]["tool"] == "search_kb"
    assert [tool["function"]["name"] for tool in TOOL_SCHEMAS] == [
        "search_kb",
        "list_sources",
    ]

    second_call_messages = llm.calls[1]["messages"]
    assert second_call_messages[-1]["role"] == "tool"
    assert second_call_messages[-1]["tool_call_id"] == "call_sources"
    assert llm.calls[2]["messages"][-1]["role"] == "tool"
    assert llm.calls[2]["messages"][-1]["tool_call_id"] == "call_search"
    observation = json.loads(llm.calls[2]["messages"][-1]["content"])
    assert observation["results"][0]["source"] == "rag.md"


def test_agent_refuses_hallucinated_citation_without_retrieval():
    seed_documents()
    llm = ScriptedToolLLM([final_message("RAG 是检索增强生成 [rag.md#0]。")])

    result = run_agent(app.state.index, app.state.chunks, "RAG 是什么？", llm, max_steps=3)

    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.citations == []
    assert result.steps == 1
    assert result.trace[-1]["type"] == "rejected_final"


def test_agent_stops_at_max_steps():
    seed_documents()
    repeat = tool_call("call_repeat", "search_kb", {"query": "RAG", "top_k": 1})
    llm = ScriptedToolLLM([copy.deepcopy(repeat), copy.deepcopy(repeat)])

    result = run_agent(app.state.index, app.state.chunks, "一直查", llm, max_steps=2)

    assert result.answer == STEP_LIMIT_ANSWER
    assert result.citations == []
    assert result.steps == 2
    assert result.trace[-1]["type"] == "stopped"
    assert len([x for x in result.trace if x["type"] == "tool_call"]) == 2


def test_agent_handles_invalid_tool_arguments_as_observation():
    seed_documents()
    llm = ScriptedToolLLM(
        [
            tool_call("bad_args", "search_kb", {"query": "RAG", "top_k": 99}),
            final_message(NO_EVIDENCE_ANSWER),
        ]
    )

    result = run_agent(app.state.index, app.state.chunks, "RAG", llm, max_steps=3)

    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.trace[0]["observation"]["error"] == "top_k must be between 1 and 5"


def test_agent_api_requires_ingested_documents():
    with pytest.raises(HTTPException) as exc_info:
        agent_run(AgentRequest(task="RAG 是什么？"))

    assert exc_info.value.status_code == 409


def test_openai_compatible_complete_returns_tool_calls(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_kb",
                                            "arguments": '{"query": "RAG"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("app.llm.request.urlopen", fake_urlopen)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    llm = OpenAICompatibleLLM.from_env()

    message = llm.complete(
        [{"role": "user", "content": "RAG 是什么？"}],
        tools=TOOL_SCHEMAS,
    )

    assert message["tool_calls"][0]["function"]["name"] == "search_kb"
    assert captured["payload"]["tools"] == TOOL_SCHEMAS
    assert captured["payload"]["tool_choice"] == "auto"
