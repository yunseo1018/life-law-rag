"""app.py API 테스트: Ollama·DB에 연결하지 않고 가짜로 대체한다"""
import pytest
from fastapi.testclient import TestClient

import app as app_module

KEY = {"X-Admin-Key": "test-admin-key"}
FAKE_ANSWER = {
    "answer": "테스트 답변", "refused": False, "refuse_reason": None, "rewritten": "해고",
    "sources": [{"law": "근로기준법", "article": "제26조(해고의 예고)", "paragraph_no": None, "distance": 0.3}],
    "disclaimer": "※ 테스트 안내",
}


class FakeConn:
    # psycopg.connect() 대신 쓰는 가짜 연결: execute().fetchall()이 정해 둔 행을 돌려준다
    def __init__(self, rows): self.rows = rows
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params=None): return self
    def fetchall(self): return self.rows


@pytest.fixture
def client(monkeypatch):
    # lifespan의 모델 예열(ollama)과 DB 조회를 가짜로 바꾼다
    monkeypatch.setattr(app_module.ollama, "chat", lambda **k: None)
    monkeypatch.setattr(app_module.ollama, "embed", lambda **k: None)
    rows = [("근로기준법", "제26조", None, "근로기준법 제26조(해고의 예고) …", False)]
    monkeypatch.setattr(app_module.psycopg, "connect", lambda *a, **k: FakeConn(rows))
    monkeypatch.setattr(app_module.rag, "answer", lambda q, rewrite=True: {**FAKE_ANSWER, "sources": [dict(s) for s in FAKE_ANSWER["sources"]]})
    with TestClient(app_module.app) as c:
        yield c


@pytest.mark.parametrize("question", ["가", "   ", " 가 ", "가" * 501])
def test_ask_잘못된_질문은_422(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_ask_질문_필드가_없으면_422(client):
    assert client.post("/api/ask", json={}).status_code == 422


@pytest.mark.parametrize("question", ["가나", "  가나  ", "가" * 500])
def test_ask_경계값은_통과(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 200


def test_ask_정상_응답에_relevance_content_추가(client):
    res = client.post("/api/ask", json={"question": "사장님이 내일부터 나오지 말래요"})
    assert res.status_code == 200
    body = res.json()
    s = body["sources"][0]
    assert body["answer"] == "테스트 답변"
    assert s["distance"] == 0.3 and s["relevance"] == 70          # round((1 - 0.3) * 100)
    assert s["content"].startswith("근로기준법 제26조") and s["is_pending"] is False


def test_ask_rag_예외는_503이고_내용이_새지_않음(client, monkeypatch):
    def boom(q, rewrite=True): raise RuntimeError("secret-db-password-xyz")
    monkeypatch.setattr(app_module.rag, "answer", boom)
    res = client.post("/api/ask", json={"question": "아무 질문"})
    assert res.status_code == 503
    assert res.json() == {"detail": app_module.ERROR_MSG}
    assert "secret" not in res.text and "RuntimeError" not in res.text


def test_logs_키가_없거나_틀리면_403(client):
    assert client.get("/api/logs").status_code == 403
    assert client.get("/api/logs", headers={"X-Admin-Key": "wrong"}).status_code == 403
    assert client.post("/api/admin/reindex").status_code == 403


def test_logs_맞는_키는_200(client, monkeypatch):
    rows = [("2026-12-20", "질문", "재작성", False, None, 0.3)]
    monkeypatch.setattr(app_module.psycopg, "connect", lambda *a, **k: FakeConn(rows))
    res = client.get("/api/logs?limit=5", headers=KEY)
    assert res.status_code == 200
    assert res.json()[0]["question"] == "질문"


def test_logs_limit_범위는_1부터_200(client):
    assert client.get("/api/logs?limit=0", headers=KEY).status_code == 422
    assert client.get("/api/logs?limit=201", headers=KEY).status_code == 422
