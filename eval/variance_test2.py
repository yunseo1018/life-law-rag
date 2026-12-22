"""측정 변동 확인: 같은 데이터·같은 코드(rag v2.3)로 test2 검색 평가를 여러 번 돌려 실행별 값을 비교한다 (튜닝 아님)
  python eval/variance_test2.py <반복 횟수> <결과 파일 이름> "<메모>"
앞선 측정(results_test2_notices.json)을 1회차로 함께 표에 넣는다."""
import json, os, sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import psycopg
from pgvector.psycopg import register_vector
import evaluate as ev

n, out, note = int(sys.argv[1]), sys.argv[2], sys.argv[3]
questions = json.load(open(HERE / "test2.json", encoding="utf-8"))
first = json.load(open(HERE / "results_test2_notices.json", encoding="utf-8"))["v2.3_after"]["per_question"]
runs = [first]                                   # 1회차 = 앞선 측정
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)
    for _ in range(n):
        runs.append(ev.eval_search(conn, questions, True))

sums = [ev.summarize(r) for r in runs]
fr = lambda s: s["false_refuse"]["out_of_scope"] + s["false_refuse"]["too_far"]
table = [{"run": i + 1, "recall5": s["recall5"], "mrr": s["mrr"], "refuse_ok": s["refuse_ok"], "false_refuse": fr(s)}
         for i, s in enumerate(sums)]
stat = {k: {"mean": round(mean(t[k] for t in table), 3), "min": min(t[k] for t in table), "max": max(t[k] for t in table)}
        for k in ("recall5", "mrr", "false_refuse")}
q15 = [{"run": i + 1, "rank": next(r["rank"] for r in rows if r["id"] == 15),
        "rewritten": next(r["rewritten"] for r in rows if r["id"] == 15)} for i, rows in enumerate(runs)]
# 실행마다 재작성 문장이 달라진 질문 수
diff = [q["id"] for j, q in enumerate(questions)
        if len({rows[j]["rewritten"] for rows in runs}) > 1]
rank_diff = [q["id"] for j, q in enumerate(questions)
             if len({rows[j]["rank"] for rows in runs}) > 1]
result = {"set": "test2", "code": "rag v2.3 (변경 없음)", "note": note, "runs": table, "stat": stat, "q15": q15,
          "rewrite_changed_ids": diff, "rank_changed_ids": rank_diff,
          "per_run": [{"summary": s, "per_question": r} for s, r in zip(sums, runs)]}
(HERE / out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

for t in table: print(t)
print(json.dumps(stat, ensure_ascii=False))
for q in q15: print(q)
print("재작성 문장이 실행마다 달라진 질문:", diff, "| 순위가 달라진 질문:", rank_diff)
