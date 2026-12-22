# lawbot — 20대 자취·알바생 생활 법률 RAG 챗봇

## 목적
해군 SW개발병 포트폴리오용 프로젝트 (12/24 제출). 나는 면접에서 모든 코드를 직접 설명해야 한다.
→ 짧고 읽기 쉬운 코드가 최우선. 영리한 코드보다 설명하기 쉬운 코드.

## 작업 규칙
- 명령 실행·파일 수정 전에 승인을 받는다.
- .env는 읽지도, 수정하지도, 출력하지도 않는다. 비밀 값은 코드에 쓰지 않고 python-dotenv로 읽는다.
- 코드에 짧은 한국어 주석. 함수는 짧게. 클래스·추상화·새 프레임워크를 임의로 추가하지 않는다.
- 새 패키지는 설치 전에 묻고, 설치하면 requirements.txt를 갱신한다.
- 아래 "확정 사항"을 바꿔야 하면 먼저 이유를 설명하고 승인을 받는다.
- 작업이 끝나면 "바꾼 파일 / 실행 방법 / 확인 결과"를 3줄로 요약한다.
- 커밋 메시지는 한국어로, "feat: …", "fix: …", "chore: …", "docs: …" 형식.

## 환경
- Windows + Git Bash. Python venv(.venv). 실행 전 `source .venv/Scripts/activate`
- DB: Docker 컨테이너 `lawdb` (pgvector/pgvector:pg16, user/db `lawbot`, 포트 5432, pgvector 1.0.0)
  - SQL 파일 실행: `docker exec -i lawdb psql -U lawbot -d lawbot < 파일.sql`
  - Git Bash에서 docker 명령 인자에 `/경로`가 있으면 앞에 `MSYS_NO_PATHCONV=1`
- Ollama(로컬 전용, 클라우드 모델 금지): 임베딩 `bge-m3`(1024차원), 답변 `exaone3.5:7.8b`(.env의 LLM_MODEL)
- .env 키: LAW_OC, DATABASE_URL, ADMIN_KEY, LLM_MODEL

## 폴더 구조 (목표)
lawbot/
├─ CLAUDE.md, README.md, requirements.txt, .env(비공개), .env.example, .gitignore
├─ check_env.py        # 환경 점검
├─ schema.sql          # 테이블 생성
├─ ingest.py           # 파싱 → 청킹 → 임베딩 → DB 저장
├─ rag.py              # 검색 + 거절 + 답변 + 로그
├─ app.py              # FastAPI 서버
├─ static/index.html   # 웹 화면
├─ eval/questions.json, eval/evaluate.py
└─ data/raw/           # 법령 원본 JSON 5개 (Git 제외)

## 데이터 사실 (실제 API 응답으로 검증됨 — 추측으로 바꾸지 말 것)
- data/raw/에 법령 JSON 5개: 근로기준법, 주택임대차보호법, 최저임금법, 근로자퇴직급여 보장법, 최저임금법 시행령. 법령 API는 등록된 집 IP에서만 호출되므로 다시 수집하지 않는다.
- 구조: `법령` → `기본정보`(법령명_한글, 공포일자, 시행일자, 조문시행일자문자열) / `조문.조문단위[]` → `항` → `호` → `목`
- 항/호/목은 list일 때도 dict 하나일 때도 있다 → as_list로 통일
- `조문여부`가 "전문"이면 장 제목 → 제외. 삭제된 조문·항 제외. `<개정 …>`, `<신설 …>` 꼬리표 제거
- 근로기준법에는 공포됐지만 시행 전인 조항이 섞여 있다 → 해당 조·항 끝에 "[※ YYYY.MM.DD 시행 예정, 현재 미시행]" 표시
- 파싱 결과 약 295개 조문, 800자 초과 28개는 항 단위로 추가 분할
- 검증된 파싱 함수는 ingest 작업 때 따로 준다. 그 코드를 기준으로 쓴다.

## 확정 사항 (면접 설명 포인트)
- 테이블: law(법령) 1:N chunk(조문 조각), chunk에 원문 content + embedding vector(1024), HNSW 인덱스(vector_cosine_ops), query_log
- 검색: LLM이 질문을 범위 판단 + 법률 용어로 재작성 → 재작성 문장의 조문 번호(제N조)는 정규식으로 제거(프롬프트 규칙을 모델이 안 지켜도 확실하게)
  → 원래 질문과 재작성 문장을 각각 임베딩해 상위 10개씩 검색 → RRF(조각 점수 = Σ 1/(60+순위))로 합쳐 상위 5개.
  거절은 2단계(범위 밖이면 거절 / 두 검색 결과 중 가장 가까운 거리가 MAX_DISTANCE보다 멀면 거절), 거절 시 답변 LLM 호출 안 함.
  rewrite 스위치로 v1(그대로 검색)과 v2(재작성 후 검색)를 비교할 수 있게 유지.
- 답변: 주어진 조문만 근거, 문장마다 [법령명 제N조], temperature 0.1, 시행 예정 조항을 현재 법처럼 말하지 않음, 모든 답에 "법률 자문 아님" 안내
  조문에 없는 숫자로 예시 계산을 만들지 않음(계산 방법만 설명). 답변에 "제공된 조문만으로는 확인할 수 없습니다"가 있으면 코드가 고정 안내문으로 바꾸고(refuse_reason='insufficient') 출처는 그대로 보여줌
- rag.py는 v2.4로 동결(v2.3 + 답변 프롬프트 날짜 주입). 수정하지 않는다
- 평가: test 셋(questions.json)은 v2.2 개선 전 기준점으로 확정, 튜닝 판단에 쓰지 않음. MAX_DISTANCE는 dev 셋으로만 정함. 개선 후 측정은 새 셋(test2)으로
- SQL은 항상 파라미터 바인딩 (문자열 이어붙이기 금지)
