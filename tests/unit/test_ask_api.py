"""POST /ask through the real app, with the graph wired to fakes."""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from taxlens.agent.graph import get_graph
from taxlens.agent.nodes import qa
from taxlens.agent.prompts import DISCLAIMER, NOT_FOUND, PROMPT_VERSION
from taxlens.api.routes import ask as ask_route
from taxlens.llm import providers
from taxlens.llm.providers import ProviderUnavailableError
from taxlens.retrieval.base import ChunkRecord, VectorStoreUnavailableError
from taxlens.security.auth import create_access_token
from taxlens.storage.models import PUBLIC_WORKSPACE_ID, User
from tests.fakes import FakeVectorStore, ScriptedChatModel, corpus_chunks, wire_qa

CITED = "Section 194J requires TDS at 10% on fees for professional services [S1]."


@pytest.fixture
def client(api_app: FastAPI, auth_headers: dict[str, str]) -> TestClient:
    """Signed in as ``api_user`` (every scope but admin, member of ``ws-a``)."""
    get_graph.cache_clear()
    return TestClient(api_app, headers=auth_headers)


@pytest.fixture
def anonymous(api_app: FastAPI) -> TestClient:
    return TestClient(api_app)


@pytest.fixture
def store() -> FakeVectorStore:
    s = FakeVectorStore()
    s.upsert(corpus_chunks())
    return s


def test_ask_returns_a_cited_answer(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel(CITED))
    r = client.post("/ask", json={"question": "TDS rate on professional fees?"})
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True and body["route"] == "qa" and body["answer"] == CITED
    assert body["disclaimer"] == DISCLAIMER and body["prompt_version"] == PROMPT_VERSION
    assert body["model"] and body["calculation"] is None
    assert body["trace_id"] is None  # tracing is off in tests
    assert len(r.headers["X-Request-Id"]) == 32  # a fresh uuid4 hex
    [c] = body["citations"]
    assert c == {
        "ref": "S1",
        "chunk_id": "ita-1961#00000",
        "title": "Income-tax Act, 1961 — s. 194J",
        "doc_type": "act",
        "section": "194J",
        "page": 10,
        "issued_on": None,
        "source_url": "https://example.gov.in/ita-1961.pdf",
        "workspace_id": "public",
    }


def test_filters_and_top_k_reach_retrieval(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedChatModel(NOT_FOUND)
    wire_qa(monkeypatch, store, llm)
    r = client.post(
        "/ask",
        json={
            "question": "exempt services?",
            "filters": {"doc_types": ["notification"]},
            "top_k": 1,
        },
    )
    assert r.status_code == 200
    assert r.json()["found"] is False and r.json()["citations"] == []
    human = llm.prompts[0][1].content
    assert 'id="S1"' in human and 'id="S2"' not in human and "Notification 12/2017" in human


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid?", "top_k": 50}).status_code == 422


def test_no_llm_provider_is_a_503_envelope(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel())

    def unavailable() -> None:
        raise ProviderUnavailableError("no LLM provider available")

    monkeypatch.setattr(qa, "get_llm", unavailable)
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers={"X-Request-Id": "req-1"})
    assert r.status_code == 503
    assert r.json() == {
        "error": {
            "code": "llm_unavailable",
            "message": "no LLM provider available",
            "request_id": "req-1",
        }
    }


def test_both_providers_failing_is_a_503_that_says_when_to_retry(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found on day 24: two 429s came back as a plain-text 500."""

    class QuotaExceeded(FakeListChatModel):
        def _call(self, *args: Any, **kwargs: Any) -> str:
            raise RuntimeError("429 quota exceeded for org_secret")

    wire_qa(monkeypatch, store, ScriptedChatModel())
    monkeypatch.setattr(providers, "_build", lambda *_: QuotaExceeded(responses=["x"]))
    monkeypatch.setattr(qa, "get_llm", providers.get_chat_model)
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers={"X-Request-Id": "req-2"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "30"
    error = r.json()["error"]
    assert (error["code"], error["request_id"]) == ("llm_unavailable", "req-2")
    assert "org_secret" not in r.text


def test_a_vector_store_outage_is_a_503(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel())

    def down(**_: Any) -> None:
        raise VectorStoreUnavailableError("The search index is unavailable")

    monkeypatch.setattr(store, "hybrid_search", down)
    r = client.post("/ask", json={"question": "TDS on fees?"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "30"
    assert r.json()["error"]["code"] == "search_unavailable"


def test_an_unexpected_error_is_an_enveloped_500_with_the_request_id(
    api_app: FastAPI,
    auth_headers: dict[str, str],
    store: FakeVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel())  # no scripted reply left: IndexError
    client = TestClient(api_app, headers=auth_headers, raise_server_exceptions=False)
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers={"X-Request-Id": "req-3"})
    assert r.status_code == 500 and r.headers["X-Request-Id"] == "req-3"
    error = r.json()["error"]
    assert (error["code"], error["request_id"]) == ("internal_error", "req-3")
    assert "pop from empty list" not in r.text


def test_calc_route_returns_the_calculation(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel(), route="calc")  # extracts ₹14 lakh salary
    r = client.post("/ask", json={"question": "Salary 14 lakh, new regime, FY 2025-26: tax?"})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "calc" and body["found"] is True and body["citations"] == []
    calc = body["calculation"]
    assert calc["total_tax"] == 81_900 and calc["taxable_income"] == 1_325_000
    assert calc["regime"] == "new" and calc["rules_source"] == "Finance Act, 2025"
    assert calc["breakdown"][-1] == {
        "lower": 1_200_000,
        "upper": 1_325_000,
        "rate": 0.15,
        "tax": 18_750,
    }
    assert "₹81,900" in body["answer"]


def test_calc_clarification_is_not_found(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain_core.runnables import RunnableLambda

    from taxlens.agent.nodes import calc

    wire_qa(monkeypatch, store, ScriptedChatModel(), route="calc")
    ask_back = calc.CalcExtraction(clarification="What is your annual income?")
    monkeypatch.setattr(calc, "get_extractor", lambda: RunnableLambda(lambda _: ask_back))
    body = client.post("/ask", json={"question": "How much tax do I pay?"}).json()
    assert (body["route"], body["found"], body["calculation"]) == ("calc", False, None)
    assert body["answer"] == "What is your annual income?"


def test_refuse_route(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire_qa(monkeypatch, store, ScriptedChatModel(), route="refuse")
    body = client.post("/ask", json={"question": "Write a poem"}).json()
    assert (body["route"], body["found"], body["citations"]) == ("refuse", False, [])


def test_every_response_has_a_request_id(client: TestClient) -> None:
    ids = {client.get("/health").headers["X-Request-Id"] for _ in range(3)}
    assert len(ids) == 3  # one per request
    assert client.post("/ask", json={"question": "hi"}).headers["X-Request-Id"]  # 422 too


@pytest.mark.parametrize(
    ("sent", "kept"),
    [("gw-1234.abc_DEF", True), ("bad id <script>", False), ("x" * 65, False), ("", False)],
)
def test_a_caller_request_id_is_kept_only_when_it_looks_like_one(
    client: TestClient, sent: str, kept: bool
) -> None:
    got = client.get("/health", headers={"X-Request-Id": sent}).headers["X-Request-Id"]
    assert (got == sent) is kept
    if not kept:
        assert len(got) == 32


# ── auth (day 15) ─────────────────────────────────────────────────────
def test_no_token_is_a_401(anonymous: TestClient) -> None:
    r = anonymous.post("/ask", json={"question": "TDS rate on professional fees?"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert r.headers["WWW-Authenticate"] == 'Bearer scope="ask"'


def test_auth_is_checked_before_the_body(anonymous: TestClient) -> None:
    r = anonymous.post("/ask", json={"question": "hi"})  # invalid body, but no token first
    assert r.status_code == 401


def test_without_the_ask_scope_it_is_a_403(
    anonymous: TestClient, make_user: Callable[..., User]
) -> None:
    user = make_user(email="redactor@example.com", scopes=["redact"])
    token = create_access_token(user.id, ["redact"], [])
    r = anonymous.post(
        "/ask",
        json={"question": "TDS rate on professional fees?"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 403
    assert r.json()["error"]["message"] == "Missing scope(s): ask"


def _capture_workspaces(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_answer(question: str, *, workspace_ids: list[str], **_: Any) -> dict:
        seen.append(list(workspace_ids))
        return {"answer": NOT_FOUND, "route": "qa", "citations": []}

    monkeypatch.setattr(ask_route, "answer_question", fake_answer)
    return seen


def test_only_the_public_corpus_without_a_workspace_header(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_workspaces(monkeypatch)
    assert client.post("/ask", json={"question": "TDS on fees?"}).status_code == 200
    assert seen == [[PUBLIC_WORKSPACE_ID]]


def test_a_members_workspace_is_searched_with_the_public_corpus(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_workspaces(monkeypatch)
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers={"X-Workspace-Id": "ws-a"})
    assert r.status_code == 200
    assert seen == [["ws-a", PUBLIC_WORKSPACE_ID]]


def test_another_workspace_is_a_403_and_never_searched(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_workspaces(monkeypatch)
    r = client.post("/ask", json={"question": "TDS on fees?"}, headers={"X-Workspace-Id": "ws-b"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
    assert seen == []


# ── workspace + public retrieval, end to end on FakeVectorStore ───────────
def _client_chunk(workspace_id: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        id=f"engagement-{workspace_id}#00000",
        workspace_id=workspace_id,
        document_id=f"engagement-{workspace_id}",
        content=text,
        embedding=[1.0, 0.0],  # the same vector as 194J: every "fee" question finds it
        doc_type="client_doc",
        title=f"Engagement letter ({workspace_id})",
    )


def test_a_workspace_question_cites_the_client_doc_and_the_public_corpus(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.upsert([_client_chunk("ws-a", "Client A pays Rs. 5 lakh in professional fees.")])
    store.upsert([_client_chunk("ws-b", "Client B secret: fees of Rs. 9 crore.")])
    llm = ScriptedChatModel("TDS at 10% applies [S1][S2].")
    wire_qa(monkeypatch, store, llm)
    r = client.post(
        "/ask", json={"question": "TDS on our fees?"}, headers={"X-Workspace-Id": "ws-a"}
    )
    assert r.status_code == 200
    by_ws = {c["workspace_id"]: c["chunk_id"] for c in r.json()["citations"]}
    assert by_ws == {"ws-a": "engagement-ws-a#00000", "public": "ita-1961#00000"}
    prompt = str(llm.prompts[0])
    assert "Client A" in prompt and "Client B" not in prompt


def test_without_a_header_a_client_doc_is_never_retrieved(
    client: TestClient, store: FakeVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.upsert([_client_chunk("ws-a", "Client A pays Rs. 5 lakh in professional fees.")])
    llm = ScriptedChatModel(CITED)
    wire_qa(monkeypatch, store, llm)
    r = client.post("/ask", json={"question": "TDS on our fees?"})
    assert {c["workspace_id"] for c in r.json()["citations"]} == {"public"}
    assert "Client A" not in str(llm.prompts[0])
