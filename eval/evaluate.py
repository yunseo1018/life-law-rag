"""평가: 검색(v1/v2) → 거절 → 답변 출처 정확도
  python eval/evaluate.py --set dev    # 검증 셋: MAX_DISTANCE 후보 비교 (여기서만 값을 고른다)
  python eval/evaluate.py --set test   # 평가 셋: 고정한 값으로 최종 점수 (값을 고르는 데 쓰지 않는다)
결과: eval/results_dev.json 또는 eval/results_v2.2.json + eval/answers_v2.2.md"""
import argparse, json, os, re, sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # 상위 폴더의 rag.py를 불러오기 위해

import psycopg
from pgvector.psycopg import register_vector
import rag

rag.save_log = lambda *a, **k: None           # 평가 실행이 query_log에 섞이지 않게 로그 저장을 끈다

NOTE = "MAX_DISTANCE는 dev 셋에서 선택, test는 최종 값으로 1회 측정(dev 선택 이전에 같은 값으로 탐색 실행 1회가 있었고, 그때 test의 거리 분포를 본 상태)"
CANDIDATES = [0.40, 0.45, 0.50, 0.55]         # MAX_DISTANCE 후보 (dev에서만 비교)

# 답변 속 [법령명 제N조(제목) 제N항] 인용을 뽑는 정규식
LAWS = "최저임금법 시행령|근로자퇴직급여 보장법|근로기준법|주택임대차보호법|최저임금법"
CITE = re.compile(rf"(?:(?P<law>{LAWS})\s*)?(?P<art>제\d+조(?:의\d+)?)(?:\([^)]*\))?(?:\s*제(?P<hang>\d+)항)?")


# ───────── 검색 평가 ─────────
def retrieve(conn, question, rewrite):
    # answer()와 같은 검색·거절 규칙. 거절 여부와 상관없이 검색 품질을 보려고 항상 검색한다
    rw = rag.rewrite_query(question) if rewrite else {"in_scope": True, "query": question}
    # RRF 후보 전체(문장마다 상위 10개 → 최대 20개)의 순위를 본다. MRR은 이 안에서만 계산된다
    ranked, closest = rag.search_multi(conn, rag.search_texts(question, rw["query"], rewrite), k=20)
    if not rw["in_scope"]:
        reason = "out_of_scope"
    elif closest > rag.MAX_DISTANCE:
        reason = "too_far"
    else:
        reason = None
    return rw, ranked, closest, reason


def eval_search(conn, questions, rewrite, retrieve_fn=retrieve):
    # retrieve_fn: 다른 버전의 검색 코드를 같은 지표로 재려고 바꿔 끼울 수 있다
    rows = []
    for q in questions:
        rw, ranked, closest, reason = retrieve_fn(conn, q["question"], rewrite)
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
            "n_gold": len(gold), "rewritten": rw["query"] if rewrite else None,
            "in_scope": rw["in_scope"], "reason": reason, "top1": round(closest, 4),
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
        "refuse_ok": f"{sum(r['reason'] is not None for r in ref)}/{len(ref)}",
        "false_refuse": {"out_of_scope": sum(r["reason"] == "out_of_scope" for r in ans),
                         "too_far": sum(r["reason"] == "too_far" for r in ans), "n": len(ans)},
        "all_gold_top5": f"{sum(r['all_hit'] for r in multi)}/{len(multi)}",
        "dist_answerable": dist_stats(ans), "dist_refuse": dist_stats(ref),
    }


def is_refused(r, t):
    # 범위 밖 판정은 그대로, 거리 기준(MAX_DISTANCE)만 t로 바꿔서 본다
    return (not r["in_scope"]) or r["top1"] > t


def sweep(rows):
    # dev 전용: 후보별 거절 정확도·오거절, 균형 = (거절 정확도 + 통과율) / 2
    ans = [r for r in rows if r["answerable"]]
    ref = [r for r in rows if not r["answerable"]]
    out = []
    for t in CANDIDATES:
        ok = sum(is_refused(r, t) for r in ref)
        false = sum(is_refused(r, t) for r in ans)
        out.append({"t": t, "refuse_ok": f"{ok}/{len(ref)}", "false_refuse": f"{false}/{len(ans)}",
                    "balance": round((ok / len(ref) + 1 - false / len(ans)) / 2, 3)})
    return out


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
            checked = []
            for law, art, hang, raw in parse_cites(res["answer"]):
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
    f = s["false_refuse"]
    print(f"[{name}] Recall@5 {s['recall5']:.3f} | MRR {s['mrr']:.3f} | 거절 {s['refuse_ok']} | "
          f"오거절 {f['out_of_scope'] + f['too_far']}/{f['n']} (out_of_scope {f['out_of_scope']}, "
          f"too_far {f['too_far']}) | 정답 전부 상위5 {s['all_gold_top5']}")
    for k, label in (("dist_answerable", "답할 질문"), ("dist_refuse", "거절할 질문")):
        d = s[k]
        print(f"   1위 거리 {label}: 최소 {d['min']:.3f} / 최대 {d['max']:.3f} / 평균 {d['mean']:.3f}")


def show_misses(result):
    for name in ("v1", "v2"):                     # 틀린 질문
        for r in result[name]["per_question"]:
            if r["answerable"] and not r["hit"]:
                print(f"놓침[{name}]: #{r['id']} {r['question']} → " + ", ".join(r["top3"]))
            if not r["answerable"] and r["reason"] is None:
                print(f"거절 실패[{name}]: #{r['id']} {r['question']} → " + ", ".join(r["top3"]))
            if r["answerable"] and r["reason"]:
                print(f"오거절[{name}]({r['reason']}): #{r['id']} {r['question']} → 1위 거리 {r['top1']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="test")
    args = ap.parse_args()
    fname = "dev.json" if args.set == "dev" else "questions.json"
    questions = json.load(open(HERE / fname, encoding="utf-8"))

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        log_before = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]
        result = {"set": args.set, "max_distance": rag.MAX_DISTANCE, "note": NOTE}
        for name, rewrite in (("v1", False), ("v2", True)):
            rows = eval_search(conn, questions, rewrite)
            result[name] = {"summary": summarize(rows), "per_question": rows}
            if args.set == "dev":                 # 후보 비교는 dev에서만
                result[name]["sweep"] = sweep(rows)
        if args.set == "test":                    # 답변 생성은 test에서만
            result["answers_v2"] = eval_answers(conn, [q for q in questions if q["answerable"]])
        log_after = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]

    print(f"평가 셋: {args.set} ({len(questions)}개) | MAX_DISTANCE = {rag.MAX_DISTANCE}\n{NOTE}\n")
    for name in ("v1", "v2"):
        show(name, result[name]["summary"])
    print()
    show_misses(result)
    if args.set == "dev":
        for name in ("v1", "v2"):
            print(f"\n[dev 후보 비교 {name}] MAX_DISTANCE | 거절 정확도 | 오거절 | 균형")
            for s in result[name]["sweep"]:
                print(f"   {s['t']:.2f} | {s['refuse_ok']} | {s['false_refuse']} | {s['balance']}")
        out = HERE / "results_dev.json"
    else:
        ans = result["answers_v2"]
        print(f"\n[답변 v2] 인용 정확도 {ans['cites_correct']}/{ans['cites_total']} = {ans['accuracy']} | "
              f"인용 없는 답변 {ans['no_cite_answers']}개 | 거절된 답변 {ans['refused']}개")
        for r in ans["per_question"]:
            for c in r["cites"]:
                if not c["ok"]:
                    print(f"   틀린 인용: #{r['id']} {c['cite']}")
        write_answers_md(ans["per_question"], HERE / "answers_v2.2.md")
        out = HERE / "results_v2.2.json"
    print(f"query_log 행 수: 평가 전 {log_before} → 평가 후 {log_after}")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
