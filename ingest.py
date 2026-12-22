"""법령 JSON(+최저임금 고시 JSON) → 파싱 → 청킹(긴 조문은 항 단위 분할) → bge-m3 임베딩 → lawdb 저장"""
import json, re, os
from datetime import date, datetime
from pathlib import Path

import numpy as np
import ollama
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

# ───────── 1. 파싱 (5개 법에서 검증된 코드, 로직 변경 금지) ─────────
TAG = re.compile(r"<(개정|신설|전문개정|본조신설)[^>]*>")   # 개정 꼬리표 제거
DELETED = re.compile(r"^제\d+조(의\d+)?\s*삭제")            # 삭제된 조문
DELETED_LINE = re.compile(r"^\S+\s*삭제\s*(<[^>]*>)?$")     # "③ 삭제 <2017.11.28>"

def as_list(x):
    # 항/호/목이 리스트일 때도, 딕셔너리 하나일 때도 있어서 리스트로 통일
    if x is None: return []
    return x if isinstance(x, list) else [x]

def text(x):
    # 문자열이든 중첩 리스트든 평평한 문자열로 + 개정 꼬리표 제거
    if isinstance(x, list): return " ".join(text(i) for i in x)
    return TAG.sub("", str(x)).strip()

def article_no(u):
    # 조문번호 43 + 가지번호 2 → "제43조의2"
    no = f"제{u['조문번호']}조"
    if u.get("조문가지번호"): no += f"의{u['조문가지번호']}"
    return no

def pending_info(info):
    # 이번 개정 공포일과 조문별 예외 시행일
    p = info["공포일자"]                                   # "20260609"
    promul = f"{int(p[:4])}.{int(p[4:6])}.{int(p[6:])}"    # "2026.6.9"
    # 형식: "날짜:조문,조문,날짜:조문" → 날짜가 나오면 이후 조문에 계속 적용
    early, cur = {}, None
    for tok in info.get("조문시행일자문자열", "").split(","):
        tok = tok.strip()
        if not tok: continue
        if ":" in tok:
            cur, tok = tok.split(":", 1)
        for a in tok.split("ㆍ"):
            if cur and a.strip():
                early[a.strip()] = cur.strip()             # {"제43조": "20260918", "제44조": "20260918"}
    return promul, early, info["시행일자"]

def is_pending(no, revised_str, promul, early, eff_all, today):
    # 이번 개정으로 바뀌었고 그 조문 시행일이 오늘 이후 → 아직 시행 전
    eff = early.get(no, eff_all)
    return promul in (revised_str or "") and eff > today, eff

def flatten_hang(hang, no, pinfo, today):
    # 항 → 호 → 목 순서로 펼치고, 시행 전 항에는 표시를 붙임
    promul, early, eff_all = pinfo
    lines = []
    for h in as_list(hang):
        if h.get("항내용"):
            line = text(h["항내용"])
            pending, eff = is_pending(no, h.get("항제개정일자문자열"), promul, early, eff_all, today)
            if pending:
                line += f" [※ {eff[:4]}.{eff[4:6]}.{eff[6:]} 시행 예정, 현재 미시행]"
            lines.append(line)
        for ho in as_list(h.get("호")):
            lines.append("  " + text(ho.get("호내용", "")))
            for mok in as_list(ho.get("목")):
                lines.append("    " + text(mok.get("목내용", "")))
    return [l for l in lines if l.strip() and not DELETED_LINE.match(l.strip())]

def parse_law(path, today):
    law = json.load(open(path, encoding="utf-8"))["법령"]
    info = law["기본정보"]
    name = info["법령명_한글"]
    pinfo = pending_info(info)
    chunks = []
    for u in as_list(law["조문"]["조문단위"]):
        if u.get("조문여부") != "조문":        # 장 제목 건너뜀
            continue
        body = text(u.get("조문내용", ""))
        if DELETED.match(body):                 # 삭제 조문 건너뜀
            continue
        no = article_no(u)
        pending, eff = is_pending(no, u.get("조문제개정일자문자열"), *pinfo, today)
        if pending:
            body += f" [※ {eff[:4]}.{eff[4:6]}.{eff[6:]} 시행 예정, 현재 미시행]"
        content = "\n".join([body] + flatten_hang(u.get("항"), no, pinfo, today))
        chunks.append({
            "law": name, "article_no": no,
            "title": u.get("조문제목", ""),
            "effective": u.get("조문시행일자"),
            "content": f"{name} {content}",      # "근로기준법 제56조(...)"로 시작 → 검색 정확도↑
        })
    return info, chunks

# ───────── 2. 긴 조문 분할 ─────────
MAX_LEN = 800

def split_long(chunk, unit, pinfo, today):
    # 800자 초과 + 내용 있는 항이 2개 이상이면 항마다 조각 1개로 나눈다
    hangs = as_list(unit.get("항"))
    if len(chunk["content"]) <= MAX_LEN or sum(1 for h in hangs if h.get("항내용")) < 2:
        return [chunk]                                   # 나누지 않음 (paragraph_no 없음)
    name = chunk["law"]
    head = chunk["content"].split("\n", 1)[0][len(name) + 1:]   # 조문 머리줄 (예: "제56조(...)")
    pieces = []
    for h in hangs:
        lines = flatten_hang([h], chunk["article_no"], pinfo, today)
        if not lines:                                    # 삭제된 항 건너뜀
            continue
        num = h.get("항번호") or text(h.get("항내용", ""))[:1]   # 항번호, 없으면 첫 글자
        pieces.append({**chunk, "paragraph_no": num or None,
                       "content": f"{name} {head} {num}\n" + "\n".join(lines)})
    return pieces

# ───────── 3. 임베딩 + DB 저장 ─────────
# 기본정보에 MST가 없어서 대응표 사용 (재수집용)
MST = {"근로기준법": "286771", "근로자퇴직급여 보장법": "284455", "주택임대차보호법": "276291",
       "최저임금법": "285389", "최저임금법 시행령": "292365",
       "근로기준법 시행령": "292561", "주택임대차보호법 시행령": "287183"}

def to_date(s):
    # "20260609" → date
    return datetime.strptime(s, "%Y%m%d").date()

def embed(texts):
    # 16개씩 묶어서 bge-m3 임베딩
    vecs = []
    for i in range(0, len(texts), 16):
        vecs += ollama.embed(model="bge-m3", input=texts[i:i + 16])["embeddings"]
    return vecs

def save_to_db(conn, name, mst, promulgated, enforced, final, vecs):
    # law 1행 + chunk N행 저장 (같은 이름이 있으면 지우고 다시 넣음)
    try:
        conn.execute("DELETE FROM law WHERE name = %s", (name,))   # CASCADE로 조각도 삭제
        law_id = conn.execute(
            "INSERT INTO law (name, mst, promulgated, enforced) VALUES (%s, %s, %s, %s) RETURNING id",
            (name, mst, promulgated, enforced),
        ).fetchone()[0]
        for c, v in zip(final, vecs):
            conn.execute(
                "INSERT INTO chunk (law_id, article_no, paragraph_no, title, content, is_pending, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (law_id, c["article_no"], c.get("paragraph_no"), c["title"], c["content"],
                 "[※" in c["content"], np.array(v)),
            )
        conn.commit()
    except Exception:
        conn.rollback()                                  # 이 법령만 롤백
        raise

def ingest_law(conn, path, today):
    info, chunks = parse_law(path, today)
    name = info["법령명_한글"]
    # 원본 조문을 조문번호로 찾을 수 있게 (분할할 때 항 데이터가 필요)
    raw = json.load(open(path, encoding="utf-8"))["법령"]["조문"]["조문단위"]
    units = {article_no(u): u for u in as_list(raw) if u.get("조문여부") == "조문"}
    pinfo = pending_info(info)

    final, split_cnt = [], 0
    for c in chunks:
        pieces = split_long(c, units[c["article_no"]], pinfo, today)
        split_cnt += len(pieces) > 1
        final += pieces

    vecs = embed([c["content"] for c in final])          # 임베딩 먼저 (DB 트랜잭션을 짧게)
    save_to_db(conn, name, MST[name], to_date(info["공포일자"]), to_date(info["시행일자"]), final, vecs)
    pending_cnt = sum("[※" in c["content"] for c in final)
    print(f"{name}: 조각 {len(final)}개 (분할 {split_cnt}개, 시행 예정 {pending_cnt}개)")

# ───────── 4. 최저임금 고시 (admrul_search.py --save가 만든 JSON) ─────────
def notice_chunk(g, name, today):
    # 고시 1개 → 조각 1개. 금액은 PDF에서 뽑은 값. 적용 시작일이 오늘보다 뒤면 시행 예정 표시
    b = g["기본정보"]
    s, e = g["적용시작"], g["적용종료"]
    dot = lambda d: f"{d[:4]}.{int(d[4:6])}.{int(d[6:])}."       # "20270101" → "2027.1.1."
    content = (f"{name} 고용노동부고시 제{b['발령번호']}호 ({dot(b['발령일자'])} 발령)\n"
               f"{dot(s)}부터 {dot(e)}까지 적용되는 최저임금액: 모든 산업 시간급 {g['시간급']:,}원.\n"
               f"월 환산액 {g['월환산액']:,}원 (주 소정근로 40시간을 근무할 경우, 월 환산 기준시간 수 209시간(주당 유급주휴 8시간 포함) 기준).\n"
               "사업의 종류별 구분 없이 모든 사업장에 동일하게 적용.")
    if s > today:
        content += f" [※ {s[:4]}.{s[4:6]}.{s[6:]} 시행 예정, 현재 미시행]"
    return {"article_no": "최저임금액", "title": "최저임금 고시", "content": content}

def ingest_notice(conn, path, today):
    g = json.load(open(path, encoding="utf-8"))["고시"]
    name = path.stem                                     # 파일 이름 = 최저임금 고시(2027년 적용)
    b = g["기본정보"]
    chunk = notice_chunk(g, name, today)
    vecs = embed([chunk["content"]])
    save_to_db(conn, name, b["행정규칙일련번호"], to_date(b["발령일자"]), to_date(g["적용시작"]), [chunk], vecs)
    print(f"{name}: 조각 1개 (시행 예정 {int('[※' in chunk['content'])}개)")

def main():
    load_dotenv()
    today = date.today().strftime("%Y%m%d")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        for path in sorted(Path("data/raw").glob("*.json")):
            if path.name.startswith("최저임금 고시"):
                ingest_notice(conn, path, today)
            else:
                ingest_law(conn, path, today)

if __name__ == "__main__":
    main()
