"""v2.4(답변 프롬프트에 날짜 주입) 답변 비교: test2 답할 질문 16개 (판정은 사람이 한다, 튜닝 아님)
  python eval/compare_v24.py
- v2.3 답변: eval/answers_test2_key.json에 저장된 값 (12/20, 조각 442개 DB에서 만든 것)
- v2.4 답변: 지금 DB(조각 562개)에서 today=2026-12-22로 생성
- 참고: v2.3 프롬프트(날짜 없음)를 지금 DB에서 다시 돌린 값. 데이터 변화와 프롬프트 변화를 나눠 보려는 용도
  (재작성은 질문마다 한 번만 만들어 두 실행이 같은 검색 문장을 쓰게 한다)"""
import json, os, re, sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rag

rag.save_log = lambda *a, **k: None                      # 평가 실행이 query_log에 섞이지 않게
TODAY = date(2026, 12, 22)
CITE = re.compile(r"[가-힣 ]+? 제\d+조(?:의\d+)?")

questions = [q for q in json.load(open(HERE / "test2.json", encoding="utf-8")) if q["answerable"]]
old = json.load(open(HERE / "answers_test2_key.json", encoding="utf-8"))["answers"]

orig_rewrite, cache = rag.rewrite_query, {}
rag.rewrite_query = lambda q: cache.setdefault(q, orig_rewrite(q))   # 질문마다 재작성 1회만


def run(q, with_date):
    # with_date=False면 v2.3 프롬프트(날짜 안내 없음)로 돌린다
    saved = rag.DATE_RULE
    if not with_date:
        rag.DATE_RULE = ""
    try:
        r = rag.answer(q["question"], rewrite=True, today=TODAY)
    finally:
        rag.DATE_RULE = saved
    return {"answer": r["answer"], "refuse_reason": r["refuse_reason"],
            "sources": [f"{s['law']} {s['article']} ({s['distance']})" for s in r["sources"]]}


def arts(sources):
    # 출처 목록 → 조문 집합 ("근로기준법 제46조")
    return {CITE.search(s).group(0).strip() for s in sources if CITE.search(s)}


def cites(text):
    # 답변의 대괄호 인용 → 조문 집합
    return {m.group(0).strip() for b in re.findall(r"\[([^\[\]]+)\]", text) for m in CITE.finditer(b)}


def diff_line(a, b):
    # 달라진 점 한 줄 (사실만, 판정 없음): 출처·상태·인용 조문·길이
    parts = []
    sa, sb = arts(a["sources"]), arts(b["sources"])
    parts.append("출처 같음" if sa == sb else f"출처 변경(추가 {sorted(sb - sa) or '-'}, 제외 {sorted(sa - sb) or '-'})")
    ra, rb = a["refuse_reason"], b["refuse_reason"]
    parts.append("상태 같음" if ra == rb else f"상태 {ra}→{rb}")
    ca, cb = cites(a["answer"]), cites(b["answer"])
    parts.append("인용 조문 같음" if ca == cb else f"인용 조문 변경(추가 {sorted(cb - ca) or '-'}, 제외 {sorted(ca - cb) or '-'})")
    parts.append(f"길이 {len(a['answer'])}→{len(b['answer'])}자")
    return " / ".join(parts)


rows = []
for q in questions:
    i = str(q["id"])
    v23 = {k: old[i]["v2.3"][k] for k in ("answer", "refuse_reason", "sources")}
    v23now, v24 = run(q, with_date=False), run(q, with_date=True)
    rows.append({"id": q["id"], "question": q["question"], "v2.3": v23, "v2.3_now": v23now, "v2.4": v24,
                 "diff": diff_line(v23, v24), "diff_prompt_only": diff_line(v23now, v24)})
    print("완료", q["id"], flush=True)
json.dump({"today": str(TODAY), "rows": rows}, open(HERE / "answers_test2_v24.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lst(key, cond):
    return [r["id"] for r in rows if cond(r)]

changed_src = lst("src", lambda r: arts(r["v2.3"]["sources"]) != arts(r["v2.4"]["sources"]))
changed_state = lst("state", lambda r: r["v2.3"]["refuse_reason"] != r["v2.4"]["refuse_reason"])
changed_cite = lst("cite", lambda r: cites(r["v2.3"]["answer"]) != cites(r["v2.4"]["answer"]))
p_state = lst("s", lambda r: r["v2.3_now"]["refuse_reason"] != r["v2.4"]["refuse_reason"])
p_cite = lst("c", lambda r: cites(r["v2.3_now"]["answer"]) != cites(r["v2.4"]["answer"]))
p_text = lst("t", lambda r: r["v2.3_now"]["answer"] != r["v2.4"]["answer"])

L = ["# v2.3 vs v2.4 답변 비교 (test2 답할 질문 16개)", "",
     "판정은 하지 않았다 (사람이 한다). 튜닝 아님.", "",
     "- v2.3 답변: `answers_test2_key.json`에 저장된 값. 2026-12-20, **조각 442개** DB(시행령·고시 추가 전)에서 만든 답변이다.",
     "- v2.4 답변: 2026-12-22, **조각 562개** DB, `today=2026-12-22`로 생성한 답변이다.",
     "- 그래서 \"달라진 점\"에는 **데이터 추가(시행령 2개, 고시 2개)의 영향과 프롬프트(날짜 주입)의 영향이 섞여 있다.** 둘을 나눠 보려고 같은 DB·같은 재작성 문장에서 v2.3 프롬프트로 다시 돌린 답변(참고)과 v2.4를 비교한 한 줄도 같이 적었다.",
     "- 모델은 temperature 0.1이어도 실행마다 문장이 조금씩 다를 수 있어서, 본문이 다르다는 것만으로 프롬프트 효과라고 볼 수 없다.", "",
     "## 요약", "",
     f"- 출처 조문이 달라진 질문 (v2.3 저장본 vs v2.4): {changed_src}",
     f"- 답변 상태(refuse_reason)가 달라진 질문: {changed_state}",
     f"- 인용 조문 집합이 달라진 질문: {changed_cite}",
     f"- (참고, 프롬프트 효과만: 같은 DB·같은 검색 문장) 상태가 달라진 질문: {p_state}",
     f"- (참고, 프롬프트 효과만) 인용 조문 집합이 달라진 질문: {p_cite}",
     f"- (참고, 프롬프트 효과만) 답변 본문이 한 글자라도 달라진 질문: {p_text}", ""]
for r in rows:
    L += [f"## {r['id']}. {r['question']}", ""]
    for tag, key in (("v2.3 (저장본, 442조각)", "v2.3"), ("v2.4 (562조각, 날짜 주입)", "v2.4")):
        v = r[key]
        L += [f"### {tag}", "", f"- 상태: {v['refuse_reason']}", "", "```", v["answer"], "```", "",
              "- 출처: " + " / ".join(v["sources"]), ""]
    L += [f"**달라진 점**: {r['diff']}", "", f"(참고, 프롬프트만) {r['diff_prompt_only']}", ""]
(HERE / "answers_test2_v24_compare.md").write_text("\n".join(L), encoding="utf-8")
print("출처 변경:", changed_src, "| 상태 변경:", changed_state, "| 인용 변경:", changed_cite)
print("프롬프트만 - 상태:", p_state, "| 인용:", p_cite, "| 본문:", p_text)
