"""v2.3 프롬프트 / v2.4 프롬프트 답변을 블라인드(A/B 무작위 배정) 파일로 만든다.
대상: 같은 DB·같은 재작성 문장에서 인용 조문이 달라진 질문. 배정 정보는 key 파일에만 저장한다."""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = [4, 5, 6, 8, 9, 11, 14, 16]
rows = {r["id"]: r for r in json.load(open(HERE / "answers_test2_v24.json", encoding="utf-8"))["rows"]}
exp = {q["id"]: q.get("expected") for q in json.load(open(HERE / "test2.json", encoding="utf-8"))}

rng = random.Random()                                   # 질문마다 무작위 배정
key, L = {}, ["# v2.3 프롬프트 vs v2.4 프롬프트 블라인드 답변 (질문 8개)", "",
              "같은 DB·같은 검색 문장에서 만든 답변이다. 어느 쪽이 어느 프롬프트인지는 알려 주지 않는다. 판정은 사람이 한다.", ""]
for i in IDS:
    r = rows[i]
    assert [s.split(" (")[0] for s in r["v2.3_now"]["sources"]] == [s.split(" (")[0] for s in r["v2.4"]["sources"]], i   # 출처 같은지 확인
    pair = [("v2.3", r["v2.3_now"]), ("v2.4", r["v2.4"])]
    rng.shuffle(pair)
    key[str(i)] = {"A": pair[0][0], "B": pair[1][0]}
    L += [f"## {i}. {r['question']}", "", f"**기대 결론**: {exp[i]}", "", "**출처**", ""]
    L += [f"- {s}" for s in r["v2.4"]["sources"]]
    for tag, (_, v) in zip("AB", pair):
        L += ["", f"### 답변 {tag}", "", "```", v["answer"], "```"]
    L.append("")
(HERE / "answers_v24_blind.md").write_text("\n".join(L), encoding="utf-8")
json.dump(key, open(HERE / "answers_v24_blind_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장 완료:", len(IDS), "개")
