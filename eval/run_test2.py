"""test2 측정 (1회): v1 / v2.2 / v2.3 검색 비교 + v2.2·v2.3 답변을 블라인드 파일로 저장
  python eval/run_test2.py <v2.2 코드 폴더(git worktree)>
결과: results_test2.json(검색만), answers_test2_blind.md(버전 표시 없음), answers_test2_key.json(A/B 정체)"""
import importlib.util, json, os, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import psycopg
from pgvector.psycopg import register_vector
import evaluate as ev                       # 현재 코드(v1·v2.3)와 같은 지표 함수를 재사용
rag = ev.rag
SEED = 2025                                 # A/B 섞기용 고정 시드

# v2.2 코드는 따로 꺼낸 폴더에서 불러온다 (현재 작업 폴더는 건드리지 않음)
spec = importlib.util.spec_from_file_location("rag22", Path(sys.argv[1]) / "rag.py")
rag22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag22)
rag22.save_log = lambda *a, **k: None       # 평가가 query_log에 섞이지 않게


def retrieve_v22(conn, question, rewrite):
    # v2.2: 거리 기준 합치기, 가장 가까운 거리 = 1위 조각 거리
    rw = rag22.rewrite_query(question)
    ranked = rag22.search_multi(conn, rag22.search_texts(question, rw["query"], True), k=20)
    reason = "out_of_scope" if not rw["in_scope"] else ("too_far" if ranked[0]["distance"] > rag22.MAX_DISTANCE else None)
    return rw, ranked, ranked[0]["distance"], reason


def run_answer(conn, mod, q):
    # 답변 한 개 + 출처 + 인용 검사 (평가 스크립트와 같은 규칙)
    res = mod.answer(q["question"], rewrite=True)
    src = sorted(f"{s['law']} {s['article']}{s['paragraph_no'] or ''} ({s['distance']})" for s in res["sources"])
    retrieved = {(s["law"], re.match(r"제\d+조(?:의\d+)?", s["article"]).group()) for s in res["sources"]}
    cites = []
    for law, art, hang, raw in ev.parse_cites(res["answer"]):
        ok = (law, art) in retrieved and (hang is None or ev.has_paragraph(conn, law, art, hang))
        cites.append({"cite": raw, "ok": ok})
    return {"answer": res["answer"], "sources": src, "cites": cites, "refuse_reason": res["refuse_reason"]}


def cite_line(cites):
    return ", ".join(f"{c['cite']}={'O' if c['ok'] else 'X'}" for c in cites) or "인용 없음"


def main():
    questions = json.load(open(HERE / "test2.json", encoding="utf-8"))
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        before = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]

        # 1) 검색 평가 (MAX_DISTANCE 0.45 고정)
        result = {"set": "test2", "max_distance": rag.MAX_DISTANCE}
        for name, fn, rewrite in (("v1", ev.retrieve, False), ("v2.2", retrieve_v22, True), ("v2.3", ev.retrieve, True)):
            rows = ev.eval_search(conn, questions, rewrite, retrieve_fn=fn)
            result[name] = {"summary": ev.summarize(rows), "per_question": rows}

        # 2) 답변 생성: 답할 질문 16개, 두 버전
        answers = {}
        for q in (q for q in questions if q["answerable"]):
            answers[q["id"]] = {"v2.2": run_answer(conn, rag22, q), "v2.3": run_answer(conn, rag, q)}
        after = conn.execute("SELECT count(*) FROM query_log").fetchone()[0]

    # 3) 블라인드 파일: 질문마다 A/B에 어느 버전을 넣을지 섞는다
    rng = random.Random(SEED)
    md = ["# test2 답변 비교 (블라인드) — 질문마다 답변 A/B는 같은 버전이 아닐 수 있음\n"]
    key = {"seed": SEED, "map": {}, "answers": {}}
    for q in questions:
        if not q["answerable"]:
            continue
        order = ["v2.2", "v2.3"]
        rng.shuffle(order)
        key["map"][q["id"]] = {"A": order[0], "B": order[1]}
        key["answers"][q["id"]] = answers[q["id"]]
        gold = ", ".join(f"{g[0]} {g[1]}" for g in q["gold"])
        md += [f"## {q['id']}. {q['question']}", f"- 정답 조문: {gold}", f"- expected: {q['expected']}", ""]
        for label, ver in zip("AB", order):
            a = answers[q["id"]][ver]
            md += [f"### 답변 {label}", a["answer"], "",
                   "- 출처: " + (" / ".join(a["sources"]) or "-"),
                   "- 인용 검사: " + cite_line(a["cites"]), ""]
    (HERE / "answers_test2_blind.md").write_text("\n".join(md), encoding="utf-8")
    (HERE / "answers_test2_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "results_test2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in ("v1", "v2.2", "v2.3"):
        ev.show(name, result[name]["summary"])
    print(f"query_log 행 수: 평가 전 {before} → 평가 후 {after}")


if __name__ == "__main__":
    main()
