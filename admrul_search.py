"""행정규칙(최저임금 고시) 검색·수집: 국가법령정보 Open API
실행: python admrul_search.py "최저임금 고시"   (검색만: 목록 출력, 저장 없음)
      python admrul_search.py --save            ("YYYY년 적용 최저임금 고시"를 받아 data/raw/에 저장)
오류 구분
- IP 미등록   : JSON으로 "사용자 정보 검증에 실패" → 등록된 IP의 네트워크에서 실행
- 권한 미신청 : HTML로 "공동활용 미신청" → Open API 신청에서 법령종류 '행정규칙' 체크
확인된 사실
- 고시 본문 API의 조문내용은 비어 있고, 금액은 첨부 PDF에만 있다 → PDF를 받아 pypdf로 텍스트를 뽑는다.
- 저장: data/raw/최저임금 고시(2026년 적용).pdf (원본) + .json (API 기본정보 + 추출한 금액). ingest.py는 .json을 읽는다.
"""
import io, json, os, re, sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
OC = os.environ["LAW_OC"]                       # 인증키: 코드에 쓰지 않고, 출력도 하지 않는다
BASE = "http://www.law.go.kr/DRF"
OUT = Path("data/raw")
TITLE = re.compile(r"^(\d{4})년 적용 최저임금 고시$")   # "최저임금안 고시"(확정 전 안)는 제외


def mask(s):
    # 응답의 상세링크 등에 OC가 들어 있어서 출력 전에 가린다
    return s.replace(OC, "***")


def call(page, **params):
    # API 호출 후 JSON 반환. IP 오류·권한 오류를 구분해서 안내하고 종료
    try:
        res = requests.get(f"{BASE}/{page}", params={"OC": OC, "target": "admrul", "type": "JSON", **params}, timeout=30)
    except Exception as e:
        sys.exit(f"요청 실패: {type(e).__name__} (네트워크 확인)")  # 오류 메시지에 키가 섞일 수 있어 종류만 출력
    if "공동활용 미신청" in res.text:                # 권한 오류는 JSON이 아니라 HTML로 온다
        sys.exit("권한 오류: 행정규칙 공동활용이 신청되지 않았습니다.\n"
                 "Open API 로그인 → [OPEN API 신청]에서 법령종류 '행정규칙'을 체크하고 승인을 기다리세요.")
    try:
        data = res.json()
    except ValueError:
        sys.exit(f"JSON이 아닌 응답입니다 (HTTP {res.status_code}). 권한·IP 설정을 확인하세요.")
    if "사용자 정보 검증에 실패" in str(data.get("result", "")):
        sys.exit("IP 오류: 이 컴퓨터의 IP가 국가법령정보 Open API에 등록되어 있지 않습니다.\n"
                 "등록된 IP의 네트워크에서 실행하세요.")
    if "result" in data:                             # 그 밖의 오류: result, msg만 출력
        sys.exit(f"오류: {data.get('result')} | {data.get('msg')}")
    return data


def search(query):
    # 행정규칙 검색 결과 목록 (항목이 1개여도 리스트로)
    root = call("lawSearch.do", query=query, display=100)
    root = root.get("AdmRulSearch", root)
    items = root.get("admrul", [])
    return items if isinstance(items, list) else [items]


def extract(pdf_bytes):
    # 고시 PDF 텍스트에서 시간급·월 환산액·적용 기간 추출 (못 찾으면 종료)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    body = "\n".join(page.extract_text() or "" for page in reader.pages)
    wage = re.search(r"모\s*든\s*산\s*업\s*([\d,]+)원", body)
    month = re.search(r"월 환산액\s*([\d,]+)원", body)
    period = re.search(r"적용 기간:\s*(\d{4})\. (\d+)\. (\d+)\. ~ (\d{4})\. (\d+)\. (\d+)\.", body)
    if not (wage and month and period):
        sys.exit("PDF에서 금액·기간을 찾지 못했습니다 (스캔 이미지이거나 형식이 바뀐 경우).")
    y1, m1, d1, y2, m2, d2 = map(int, period.groups())
    return {"본문": body, "시간급": int(wage.group(1).replace(",", "")), "월환산액": int(month.group(1).replace(",", "")),
            "적용시작": f"{y1:04d}{m1:02d}{d1:02d}", "적용종료": f"{y2:04d}{m2:02d}{d2:02d}"}


def save(item):
    # 고시 하나: 본문 API로 기본정보·첨부 PDF 링크 → PDF 저장 → 금액 추출 → JSON 저장
    info = call("lawService.do", ID=item["행정규칙일련번호"])["AdmRulService"]
    files = info["첨부파일"]
    links, names = files["첨부파일링크"], files["첨부파일명"]
    links = links if isinstance(links, list) else [links]
    names = names if isinstance(names, list) else [names]
    link = next(l for l, n in zip(links, names) if "이유서" not in n)   # 재개정 이유서 PDF는 제외
    pdf = requests.get(link, timeout=60).content
    name = f"최저임금 고시({TITLE.match(item['행정규칙명']).group(1)}년 적용)"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.pdf").write_bytes(pdf)
    data = {"고시": {"기본정보": info["행정규칙기본정보"], **extract(pdf)}}
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    g = data["고시"]
    print(f"{name}: 고시번호 {g['기본정보']['발령번호']}, 시간급 {g['시간급']:,}원, 월환산액 {g['월환산액']:,}원, "
          f"적용 {g['적용시작']}~{g['적용종료']}")


def main():
    if len(sys.argv) < 2:
        sys.exit('사용법: python admrul_search.py "검색어"  또는  python admrul_search.py --save')
    if sys.argv[1] == "--save":
        for it in search("최저임금 고시"):
            if TITLE.match(it["행정규칙명"]):
                save(it)
        return
    items = search(sys.argv[1])
    print(f"검색 결과 {len(items)}건")
    for it in items:
        print(mask(json.dumps(it, ensure_ascii=False)))


if __name__ == "__main__":
    main()
