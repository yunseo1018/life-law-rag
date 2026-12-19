"""환경 점검: DB(pgvector) / 임베딩 모델 / 법령 원본 파일"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # .env 읽기

# 1) DB 접속 + pgvector 버전
try:
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = %s", ("vector",)
        ).fetchone()
        print("[DB] pgvector 버전:", row[0] if row else "설치 안 됨")
except Exception as e:
    print("[DB] 실패 - DATABASE_URL 또는 lawdb 컨테이너를 확인하세요:", e)

# 2) bge-m3 임베딩 차원
try:
    import ollama

    vec = ollama.embeddings(model="bge-m3", prompt="주휴수당")["embedding"]
    print("[임베딩] 벡터 길이:", len(vec))
    if len(vec) != 1024:
        print("[임베딩] 경고: 1024가 아닙니다!")
except Exception as e:
    print("[임베딩] 실패 - Ollama 실행/bge-m3 설치를 확인하세요:", e)

# 3) 법령 원본 JSON
try:
    files = sorted(Path("data/raw").glob("*.json"))
    print(f"[데이터] JSON {len(files)}개:", [f.name for f in files])
    if len(files) != 5:
        print("[데이터] 경고: 5개가 아닙니다!")
except Exception as e:
    print("[데이터] 실패 - data/raw 폴더를 확인하세요:", e)
