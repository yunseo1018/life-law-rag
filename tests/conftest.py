"""테스트 공통 설정: 가짜 환경변수 (app/rag를 불러오기 전에 정해야 한다)"""
import os

# rag.py·app.py가 불러올 때 읽는 값. 진짜 .env 값이 있어도 이 값이 우선한다 (.env는 덮어쓰지 않음)
os.environ["ADMIN_KEY"] = "test-admin-key"
os.environ["LLM_MODEL"] = "test-model"
os.environ["DATABASE_URL"] = "postgresql://test:test@localhost:1/test"   # 연결하지 않는다
