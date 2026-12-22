"""데이터 추가 후 회귀 확인: test2로 현재 코드(v2.3) 검색 지표를 한 번 다시 잰다 (튜닝 아님)
  python eval/recheck_test2.py <결과 파일 이름> "<메모>"
기존 값은 eval/results_test2.json의 v2.3 과 비교한다."""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import psycopg
from pgvector.psycopg import register_vector
import evaluate as ev

out, note = sys.argv[1], sys.argv[2]
questions = json.load(open(HERE / "test2.json", encoding="utf-8"))
old = json.load(open(HERE / "results_test2.json", encoding="utf-8"))["v2.3"]
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)
    rows = ev.eval_search(conn, questions, True)
new = ev.summarize(rows)
result = {"set": "test2", "code": "rag (코드 버전은 note 참고)", "max_distance": ev.rag.MAX_DISTANCE, "note": note,
          "v2.3_before": old["summary"], "v2.3_after": {"summary": new, "per_question": rows}}
(HERE / out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

fr = new["false_refuse"]
print(f"Recall@5 {new['recall5']} | MRR {new['mrr']} | 거절 {new['refuse_ok']} | 오거절 {fr['out_of_scope'] + fr['too_far']}/{fr['n']} | 정답 전부 상위5 {new['all_gold_top5']}")
for a, b in zip(old["per_question"], rows):          # 바뀐 질문만 출력
    if (a["hit"], a["rank"], a["reason"]) != (b["hit"], b["rank"], b["reason"]):
        print(f"변화 #{a['id']} {a['question'][:30]}: hit {a['hit']}→{b['hit']}, 순위 {a['rank']}→{b['rank']}, 거절 {a['reason']}→{b['reason']} | {b['top3']}")
