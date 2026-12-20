"""ingest.py의 순수 함수 테스트: 작은 가짜 법령 JSON만 쓴다 (data/raw, DB, Ollama 불필요)"""
import json

import ingest

TODAY = "20261220"
INFO = {"법령명_한글": "테스트법", "공포일자": "20260609", "시행일자": "20270610", "조문시행일자문자열": ""}


def test_as_list_통일():
    assert ingest.as_list(None) == []
    assert ingest.as_list({"a": 1}) == [{"a": 1}]          # dict 하나 → 리스트
    assert ingest.as_list([1, 2]) == [1, 2]                # 리스트는 그대로


def test_text_개정_꼬리표_제거와_중첩_리스트():
    assert ingest.text("① 내용 <개정 2020.5.26>") == "① 내용"
    assert ingest.text("가 <신설 2019.1.1>") == "가"
    assert ingest.text(["가", ["나", "다"]]) == "가 나 다"


def test_article_no_가지번호():
    assert ingest.article_no({"조문번호": "26"}) == "제26조"
    assert ingest.article_no({"조문번호": "43", "조문가지번호": "2"}) == "제43조의2"


def test_pending_info_조문별_시행일_파싱():
    info = {**INFO, "조문시행일자문자열": "20260918:제43조ㆍ제44조,20270610:제50조"}
    promul, early, eff_all = ingest.pending_info(info)
    assert promul == "2026.6.9"
    assert early == {"제43조": "20260918", "제44조": "20260918", "제50조": "20270610"}
    assert eff_all == "20270610"


def test_is_pending_시행_전만_참():
    args = ("2026.6.9", {}, "20270610")
    assert ingest.is_pending("제1조", "<개정 2026.6.9>", *args, TODAY) == (True, "20270610")   # 이번 개정 + 시행 전
    assert ingest.is_pending("제1조", "<개정 2026.6.9>", *args, "20270610")[0] is False        # 시행일 당일은 시행 중
    assert ingest.is_pending("제1조", "<개정 2020.1.1>", *args, TODAY)[0] is False             # 이번 개정이 아님
    assert ingest.is_pending("제1조", None, *args, TODAY)[0] is False


def test_is_pending_조문별_예외_시행일이_우선():
    early = {"제43조": "20260918"}
    pending, eff = ingest.is_pending("제43조", "<개정 2026.6.9>", "2026.6.9", early, "20270610", TODAY)
    assert eff == "20260918" and pending is False            # 이미 지난 예외 시행일


def test_flatten_hang_호_목_들여쓰기와_삭제_줄_제거():
    hang = [
        {"항내용": "① 첫째", "호": {"호내용": "1. 호", "목": [{"목내용": "가. 목"}]}},   # 호가 dict 하나
        {"항내용": "② 삭제 <2017.11.28>"},
    ]
    lines = ingest.flatten_hang(hang, "제1조", ingest.pending_info(INFO), TODAY)
    assert lines == ["① 첫째", "  1. 호", "    가. 목"]


def test_flatten_hang_시행_전_항에_표시():
    hang = {"항내용": "① 새 규정", "항제개정일자문자열": "<개정 2026.6.9>"}
    lines = ingest.flatten_hang(hang, "제1조", ingest.pending_info(INFO), TODAY)
    assert lines == ["① 새 규정 [※ 2027.06.10 시행 예정, 현재 미시행]"]


def make_law(tmp_path, articles):
    path = tmp_path / "테스트법.json"
    path.write_text(json.dumps({"법령": {"기본정보": INFO, "조문": {"조문단위": articles}}}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def test_parse_law_장제목_삭제조문_제외와_항_정리(tmp_path):
    articles = [
        {"조문여부": "전문", "조문내용": "제1장 총칙"},                                    # 장 제목 → 제외
        {"조문여부": "조문", "조문번호": "1", "조문제목": "목적", "조문내용": "제1조(목적) 이 법은 …"},
        {"조문여부": "조문", "조문번호": "2", "조문내용": "제2조 삭제 <2020.1.1>"},          # 삭제 → 제외
        {"조문여부": "조문", "조문번호": "3", "조문가지번호": "2", "조문제목": "가지",
         "조문내용": "제3조의2(가지)", "항": {"항내용": "① 하나뿐인 항"}},                  # 항이 dict 하나
    ]
    info, chunks = ingest.parse_law(make_law(tmp_path, articles), TODAY)
    assert info["법령명_한글"] == "테스트법"
    assert [c["article_no"] for c in chunks] == ["제1조", "제3조의2"]
    assert chunks[0]["content"].startswith("테스트법 제1조(목적)")        # 머리말: 법령명 + 조문
    assert chunks[1]["content"] == "테스트법 제3조의2(가지)\n① 하나뿐인 항"


def test_parse_law_시행_예정_조문_표시(tmp_path):
    articles = [{"조문여부": "조문", "조문번호": "5", "조문내용": "제5조(신설)", "조문제개정일자문자열": "<개정 2026.6.9>"}]
    _, chunks = ingest.parse_law(make_law(tmp_path, articles), TODAY)
    assert "[※ 2027.06.10 시행 예정, 현재 미시행]" in chunks[0]["content"]
    _, chunks = ingest.parse_law(make_law(tmp_path, articles), "20270610")    # 시행일이 지나면 표시 없음
    assert "시행 예정" not in chunks[0]["content"]


def long_article(tmp_path, n_hang, each=300):
    hangs = [{"항번호": chr(0x2460 + i), "항내용": chr(0x2460 + i) + "가" * each} for i in range(n_hang)]
    articles = [{"조문여부": "조문", "조문번호": "9", "조문제목": "긴조문", "조문내용": "제9조(긴조문)", "항": hangs}]
    _, chunks = ingest.parse_law(make_law(tmp_path, articles), TODAY)
    return chunks[0], articles[0]


def test_split_long_800자_넘으면_항_단위로_분할(tmp_path):
    chunk, unit = long_article(tmp_path, n_hang=3)                 # 300자 × 3 = 900자 초과
    assert len(chunk["content"]) > ingest.MAX_LEN
    pieces = ingest.split_long(chunk, unit, ingest.pending_info(INFO), TODAY)
    assert [p["paragraph_no"] for p in pieces] == ["①", "②", "③"]
    assert pieces[0]["content"].startswith("테스트법 제9조(긴조문) ①\n")


def test_split_long_짧거나_항이_하나면_분할_안_함(tmp_path):
    chunk, unit = long_article(tmp_path, n_hang=2, each=100)       # 800자 이하
    assert ingest.split_long(chunk, unit, ingest.pending_info(INFO), TODAY) == [chunk]
    chunk, unit = long_article(tmp_path, n_hang=1, each=900)       # 길지만 항이 1개
    assert ingest.split_long(chunk, unit, ingest.pending_info(INFO), TODAY) == [chunk]
