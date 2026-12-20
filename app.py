"""FastAPI 서버: 질문 답변 / 로그 조회 / 재색인 / 상태 확인 + 웹 화면
실행: uvicorn app:app --reload   (프로젝트 폴더에서 — ingest가 data/raw를 상대 경로로 읽음)"""
import logging, os, re, secrets, threading
from contextlib import asynccontextmanager
from pathlib import Path

import ollama
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

import ingest
import rag                                   # rag를 불러오면서 .env도 읽힌다

log = logging.getLogger("uvicorn.error")
ERROR_MSG = "일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
reindex_lock = threading.Lock()              # 재색인은 동시에 한 번만


@asynccontextmanager
async def lifespan(app):
    # 시작 단계: 관리자 키가 없으면 멈춘다 / 두 모델을 미리 메모리에 올린다(첫 질문이 느리지 않게)
    if not os.environ.get("ADMIN_KEY"):
        raise RuntimeError("ADMIN_KEY가 .env에 없습니다")
    try:
        ollama.chat(model=rag.LLM_MODEL, messages=[{"role": "user", "content": "안녕"}],
                    options={"num_predict": 1}, keep_alive=rag.KEEP)
        ollama.embed(model=rag.EMBED_MODEL, input=["안녕"], keep_alive=rag.KEEP)
    except Exception:
        log.exception("모델 예열 실패 (Ollama가 켜져 있는지 확인)")
    yield


app = FastAPI(title="lawbot", lifespan=lifespan)


class Ask(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)       # 앞뒤 공백을 먼저 지운 뒤 길이를 본다
    question: str = Field(min_length=2, max_length=500)


def require_admin(x_admin_key: str | None = Header(default=None)):
    # 관리자 인증: 헤더 값을 시간 일정 비교(compare_digest)로 확인
    ok = x_admin_key and secrets.compare_digest(x_admin_key.encode(), os.environ["ADMIN_KEY"].encode())
    if not ok:
        raise HTTPException(status_code=403, detail="관리자 키가 올바르지 않습니다.")


def add_extra(sources):
    # 화면용 정보 추가: 관련도 % + 시행 예정 여부 + 조문 원문 (출처 전체를 쿼리 한 번으로 조회)
    if not sources:
        return sources
    nos = [re.match(r"제\d+조(?:의\d+)?", s["article"]).group() for s in sources]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute(
            "SELECT l.name, c.article_no, c.paragraph_no, c.content, c.is_pending"
            " FROM chunk c JOIN law l ON l.id = c.law_id"
            " WHERE l.name = ANY(%s) AND c.article_no = ANY(%s)",
            ([s["law"] for s in sources], nos)).fetchall()
    found = {(r[0], r[1], r[2]): r for r in rows}        # (법령, 조, 항) → 조각
    for s, no in zip(sources, nos):
        row = found.get((s["law"], no, s["paragraph_no"]))
        s["relevance"] = round((1 - s["distance"]) * 100)
        s["is_pending"] = bool(row and row[4])
        s["content"] = row[3] if row else None
    return sources


@app.post("/api/ask")
def ask(body: Ask):
    try:
        result = rag.answer(body.question, rewrite=True)
        add_extra(result["sources"])
    except Exception:
        log.exception("질문 처리 중 오류")
        raise HTTPException(status_code=503, detail=ERROR_MSG)
    return result


@app.get("/api/logs", dependencies=[Depends(require_admin)])
def logs(limit: int = Query(50, ge=1, le=200)):
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute(
            "SELECT created_at, question, rewritten, refused, refuse_reason, min_dist"
            " FROM query_log ORDER BY id DESC LIMIT %s", (limit,)).fetchall()
    keys = ["created_at", "question", "rewritten", "refused", "refuse_reason", "min_dist"]
    return [dict(zip(keys, r)) for r in rows]


@app.post("/api/admin/reindex", dependencies=[Depends(require_admin)])
def reindex():
    if not reindex_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="이미 재색인이 진행 중입니다.")
    try:
        ingest.main()                         # 파싱 → 청킹 → 임베딩 → DB 저장
        with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
            rows = conn.execute(
                "SELECT l.name, count(c.id) FROM law l LEFT JOIN chunk c ON c.law_id = l.id"
                " GROUP BY l.name ORDER BY l.name").fetchall()
        return {"chunks_by_law": {name: n for name, n in rows}}
    finally:
        reindex_lock.release()


@app.get("/api/health")
def health():
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as conn:
            n = conn.execute("SELECT count(*) FROM chunk").fetchone()[0]
        return {"db": True, "chunks": n}
    except Exception:
        return {"db": False, "chunks": None}


# API 라우트를 모두 등록한 뒤, 맨 마지막에 웹 화면을 "/"에 붙인다
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
