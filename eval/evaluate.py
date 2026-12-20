"""평가: 검색(v1/v2) → 거절 → 답변 출처 정확도
결과: eval/results_v2.2.json, eval/answers_v2.2.md"""
import json, os, re, sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # 상위 폴더의 rag.py를 불러오기 위해

import psycopg
from pgvector.psycopg import register_vector
import rag

rag.save_log = lambda *a, **k: None           # 평가 실행이 query_log에 섞이지 않게 로그 저장을 끈다

# 답변 속 [법령명 제N조(제목) 제N항] 인용을 뽑는 정규식
LAWS = "최저임금법 시행령|근로자퇴직급여 보장법|근로기준법|주택임대차보호법|최저임금법"
CITE = re.compile(rf"(?:(?P<law>{LAWS})\s*)?(?P<art>제\d+조(?:의\d+)?)(?:\([^)]*\))?(?:\s*제(?P<hang>\d+)항)?")


# ───────── 검색 평가 ─────────
def retrieve(conn, question, rewrite):
    # answer()와 같은 검색·거절 규칙. 거절 여부와 상관없이 검색 품질을 보려고 항상 검색한다
    rw = rag.rewrite_query(question) if rewrite else {"in_scope": True, "query": question}
    ranked = rag.search_multi(conn, rag.search_texts(question, rw["query"], rewrite), k=50)
    if not rw["in_scope"]:
        reason = "out_of_scope"
    elif ranked[0]["distance"] > rag.MAX_DISTANCE:
        reason = "too_far"
    else:
        reason = None
    return rw["query"], ranked, reason


def eval_search(conn, questions, rewrite):
    rows = []
    for q in questions:
        rewritten, ranked, reason = retrieve(conn, q["question"], rewrite)
        gold = [tuple(g) for g in q["gold"]]
        arts, seen = [], set()                      # 조문 단위 순위 (같은 조문 조각은 한 번만)
        for c in ranked:
            key = (c["law"], c["article_no"])
            if key not in seen:
                seen.add(key)
                arts.append((key, c["distance"]))
        top5 = {(c["law"], c["article_no"]) for c in ranked[:5]}   # 답변 LLM이 보는 조각 5개
        rank = next((i + 1 for i, (k, _) in enumerate(arts) if k in gold), None)
        rows.append({
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "n_gold": len(gold), "rewritten": rewritten if rewrite else None, "reason": reason,
            "top1": round(ranked[0]["distance"], 3),
            "hit": any(g in top5 for g in gold), "all_hit": all(g in top5 for g in gold),
            "rank": rank, "top3": [f"{k[0]} {k[1]}({d:.3f})" for k, d in arts[:3]],
        })
    return rows


def dist_stats(rows):
    d = [r["top1"] for r in rows]
    return {"min": min(d), "max": max(d), "mean": round(mean(d), 3)}


def summarize(rows):
    ans = [r for r in rows if r["answerable"]]
    ref = [r for r in rows if not r["answerable"]]
    multi = [r for r in ans if r["n_gold"] > 1]
    return {
        "recall5": round(sum(r["hit"] for r in ans) / len(ans), 3),
        "mrr": round(mean(1 / r["rank"] if r["rank"] else 0 for r in ans), 3),
        "refuse_ok": sum(r["reason"] is not None for r in ref),
        "false_refuse": {"out_of_scope": sum(r["reason"] == "out_of_scope" for r in ans),
                         "too_far": sum(r["reason"] == "too_far" for r in ans)},
        "all_gold_top5": f"{sum(r['all_hit'] for r in multi)}/{len(multi)}",
        "dist_answerable": dist_stats(ans), "dist_refuse": dist_stats(ref),
    }


# ───────── 답변 평가 ─────────
def has_paragraph(conn, law, art, n):
    # 그 조문 원문에 n번째 항 표시(①②…)가 실제로 있는지
    mark = chr(0x2460 + n - 1) if 1 <= n <= 20 else None
    rows = conn.execute(
        "SELECT c.content FROM chunk c JOIN law l ON l.id = c.law_id WHERE l.name = %s AND c.article_no = %s",
        (law, art)).fetchall()
    return mark is not None and any(mark in r[0] for r in rows)


def parse_cites(answer):
    # 대괄호 안의 인용만 (법령명, 조, 항) 로 뽑는다. 법령명이 없으면 앞 인용의 법령명을 쓴다
    cites, last_law = [], None
    for br in re.finditer(r"\[([^\]]*)\]", answer):
        for m in CITE.finditer(br.group(1)):
            last_law = m["law"] or last_law
            cites.append((last_law, m["art"], int(m["hang"]) if m["hang"] else None, m.group(0)))
    return cites


def eval_answers(conn, questions):
    total = correct = no_cite = refused = 0
    per_q = []
    for q in questions:
        res = rag.answer(q["question"], rewrite=True)
        item = {"id": q["id"], "question": q["question"], "expected": q["expected"],
                "gold": q["gold"], "rewritten": res["rewritten"], "refused": res["refused"]}
        if res["refused"]:
            refused += 1
            item.update(answer=f"(거절: {res['refuse_reason']})", sources=[], cites=[])
        else:
            retrieved = {(s["law"], re.match(r"제\d+조(?:의\d+)?", s["article"]).group()) for s in res["sources"]}
            cites = parse_cites(res["answer"])
            checked = []
            for law, art, hang, raw in cites:
                ok = (law, art) in retrieved and (hang is None or has_paragraph(conn, law, art, hang))
                checked.append({"cite": raw, "law": law, "ok": ok})
            total += len(checked)
            correct += sum(c["ok"] for c in checked)
            no_cite += not checked
            item.update(answer=res["answer"], cites=checked,
                        sources=[f"{s['law']} {s['article']}{s['paragraph_no'] or ''} ({s['distance']})"
                                 for s in res["sources"]])
        per_q.append(item)
    return {"cites_total": total, "cites_correct": correct,
            "accuracy": round(correct / total, 3) if total else None,
            "no_cite_answers": no_cite, "refused": refused, "per_question": per_q}


def write_answers_md(per_q, path):
    # 법적 방향을 사람이 검토할 수 있게 질문 / expected / 실제 답변 / 출처로 저장
    out = ["# 답변 평가용 (v2.2) — 법적 방향은 직접 검토\n"]
    for r in per_q:
        gold = ", ".join(f"{g[0]} {g[1]}" for g in r["gold"])
        out += [f"## {r['id']}. {r['question']}", f"- 정답 조문: {gold}",
                f"- expected: {r['expected']}", f"- 재작성: {r['rewritten']}",
                f"- 실제 답변:\n\n{r['answer']}\n",
                "- 출처: " + (" / ".join(r["sources"]) or "-"),
                "- 인용 검사: " + (", ".join(f"{c['cite']}={'O' if c['ok'] else 'X'}" for c in r["cites"]) or "인용 없음"),
                ""]
    path.write_text("\n".join(out), encoding="utf-8")


# ───────── 출력 ─────────
def show(name, s):
    print(f"[{name}] Recall@5 {s['recall5']:.3f} | MRR {s['mrr']:.3f} | 거절 {s['refuse_ok']}/4 | "
          f"오거절 {sum(s['false_refuse'].values())}/16 (out_of_scope {s['false_refuse']['out_of_scope']}, "
          f"too_far {s['false_refuse']['too_far']}) | 정답 전부 상위5(1·7·8·11번) {s['all_gold_top5']}")
    for k, label in (("dist_answerable", "답할 질문"), ("dist_refuse", "거절할 질문")):
        d = s[k]
        print(f"   1위 거리 {label}: 최소 {d['min']:.3f} / 최대 {d['max']:.3f} / 평균 {d['mean']:.3f}")


def main():
    questions = json.load(open(HERE / "questions.json", encoding="utf-8"))
    answerable = [q for q in questions if q["answerable"]]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        log_before = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]
        result = {"max_distance": rag.MAX_DISTANCE}
        for name, rewrite in (("v1", False), ("v2", True)):
            rows = eval_search(conn, questions, rewrite)
            result[name] = {"summary": summarize(rows), "per_question": rows}
        ans = eval_answers(conn, answerable)
        result["answers_v2"] = ans
        log_after = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]

    print(f"MAX_DISTANCE = {rag.MAX_DISTANCE}\n")
    for name in ("v1", "v2"):
        show(name, result[name]["summary"])
    print()
    for name in ("v1", "v2"):                     # 틀린 질문
        for r in result[name]["per_question"]:
            if r["answerable"] and not r["hit"]:
                print(f"놓침[{name}]: #{r['id']} {r['question']} → " + ", ".join(r["top3"]))
            if not r["answerable"] and r["reason"] is None:
                print(f"거절 실패[{name}]: #{r['id']} {r['question']} → " + ", ".join(r["top3"]))
            if r["answerable"] and r["reason"]:
                print(f"오거절[{name}]({r['reason']}): #{r['id']} {r['question']} → 1위 거리 {r['top1']}")
    print(f"\n[답변 v2] 인용 정확도 {ans['cites_correct']}/{ans['cites_total']} = {ans['accuracy']} | "
          f"인용 없는 답변 {ans['no_cite_answers']}개 | 거절된 답변 {ans['refused']}개")
    for r in ans["per_question"]:
        for c in r["cites"]:
            if not c["ok"]:
                print(f"   틀린 인용: #{r['id']} {c['cite']}")
    print(f"query_log 행 수: 평가 전 {log_before} → 평가 후 {log_after}")

    (HERE / "results_v2.2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_answers_md(ans["per_question"], HERE / "answers_v2.2.md")


if __name__ == "__main__":
    main()
