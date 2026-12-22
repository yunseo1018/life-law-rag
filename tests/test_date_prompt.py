"""rag.answer가 답변 프롬프트 맨 앞에 오늘 날짜를 넣는지 테스트: LLM·DB는 가짜"""
from datetime import date

import pytest

import rag

CHUNK = {"law": "근로기준법", "article_no": "제26조", "title": "해고의 예고", "paragraph_no": None,
         "content": "근로기준법 제26조(해고의 예고) ...", "is_pending": False, "distance": 0.3}


class FakeConn:
    def __enter__(self): return self
    def __exit__(self, *a): return False


@pytest.fixture
def prompts(monkeypatch):
    # 답변 LLM에 보낸 system 프롬프트를 모아 두는 가짜 환경
    sent = []
    monkeypatch.setattr(rag.psycopg, "connect", lambda *a, **k: FakeConn())
    monkeypatch.setattr(rag, "register_vector", lambda conn: None)
    monkeypatch.setattr(rag, "rewrite_query", lambda q: {"in_scope": True, "query": "해고"})
    monkeypatch.setattr(rag, "search_multi", lambda conn, texts: ([CHUNK], 0.3))
    monkeypatch.setattr(rag, "save_log", lambda *a, **k: None)

    def fake_chat(model, options, keep_alive, messages):
        sent.append(messages[0]["content"])
        return {"message": {"content": "테스트 답변"}}
    monkeypatch.setattr(rag.ollama, "chat", fake_chat)
    return sent


def test_today_인자가_프롬프트_맨_앞에_들어간다(prompts):
    rag.answer("해고 예고", today=date(2026, 12, 22))
    assert prompts[0].startswith("오늘은 2026년 12월 22일이다.")


def test_날짜는_0을_붙이지_않는다(prompts):
    rag.answer("해고 예고", today=date(2027, 1, 5))
    assert "2027년 1월 5일" in prompts[0]


def test_today를_안_넘기면_오늘_날짜가_들어간다(prompts):
    d = date.today()
    rag.answer("해고 예고")
    assert prompts[0].startswith(f"오늘은 {d.year}년 {d.month}월 {d.day}일이다.")


def test_날짜_뒤에_기존_답변_규칙이_이어진다(prompts):
    rag.answer("해고 예고", today=date(2026, 12, 22))
    assert "현재 시행 중인 것을 먼저 안내하고" in prompts[0]
    assert rag.ANSWER_RULES in prompts[0]
