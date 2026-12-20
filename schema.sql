-- 확장 (pgvector)
CREATE EXTENSION IF NOT EXISTS vector;

-- 법령: 법령 1개 = 1행
CREATE TABLE IF NOT EXISTS law (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,   -- 법령명_한글
    mst         TEXT,                   -- 법령일련번호 (API 재수집용)
    promulgated DATE,                   -- 공포일자
    enforced    DATE                    -- 시행일자
);

-- 조문 조각: 법령 1개에 여러 개 (검색 단위)
CREATE TABLE IF NOT EXISTS chunk (
    id           SERIAL PRIMARY KEY,
    law_id       INT NOT NULL REFERENCES law(id) ON DELETE CASCADE,
    article_no   TEXT NOT NULL,          -- 조문 번호만 (예: 제56조, 제10조의2)
    paragraph_no TEXT,                   -- 항 단위로 쪼갠 조각만 (예: ②), 아니면 NULL
    title        TEXT,                   -- 조문 제목 (예: 연장·야간 및 휴일 근로)
    content      TEXT NOT NULL,          -- 원문 (시행 예정 표시 포함)
    is_pending   BOOLEAN NOT NULL DEFAULT false,  -- 시행 예정 조항 포함 여부
    embedding    vector(1024) NOT NULL   -- bge-m3 임베딩
);

-- 코사인 거리 검색용 HNSW 인덱스
CREATE INDEX IF NOT EXISTS chunk_embedding_idx
    ON chunk USING hnsw (embedding vector_cosine_ops);

-- 질문 로그: 검색 결과·최단 거리·거절 여부를 남겨 MAX_DISTANCE 튜닝과 운영 분석에 사용
CREATE TABLE IF NOT EXISTS query_log (
    id            SERIAL PRIMARY KEY,
    question      TEXT NOT NULL,
    rewritten     TEXT,                  -- 재작성된 검색 문장
    retrieved_ids INT[],                 -- 검색된 chunk id (가까운 순)
    min_dist      REAL,                  -- 가장 가까운 거리
    refused       BOOLEAN NOT NULL,      -- 근거가 없어 거절했는지
    refuse_reason TEXT,                  -- 'out_of_scope' / 'too_far' / 'insufficient' / NULL
    answer        TEXT,                  -- 거절이면 NULL
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
