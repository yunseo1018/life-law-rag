"""법령 수집: 국가법령정보 Open API에서 법령 5개 본문 JSON을 받아 data/raw/에 저장한다.
실행: python fetch_laws.py                       (이미 받은 파일은 건너뜀)
      python fetch_laws.py --force               (다시 받아서 덮어씀)
      python fetch_laws.py --out data/raw_check  (저장 폴더 바꾸기: 기존 파일과 비교할 때)
주의: API는 서버 IP를 등록한 곳에서만 호출된다 (등록 IP 환경에서만 실행).

확인된 사실 (본문 API)
- 본문 API는 공포됐지만 아직 시행 전인 조항까지 함께 내려준다.
- 시행일 기준 조회 옵션(efYd)을 써도 시행 전 조항은 걸러지지 않는다.
  → 여기서는 걸러내지 않고 받은 그대로 저장하고, ingest.py에서 "시행 예정" 표시(is_pending)로 처리한다.
"""
import json, os, sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
OC = os.environ["LAW_OC"]                       # 인증키: 코드에 쓰지 않고, 출력도 하지 않는다
BASE = "http://www.law.go.kr/DRF"
OUT = Path(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "data/raw")
LAWS = [("근로기준법", "법률"), ("근로자퇴직급여 보장법", "법률"), ("주택임대차보호법", "법률"),
        ("최저임금법", "법률"), ("최저임금법 시행령", "대통령령"),
        ("근로기준법 시행령", "대통령령"), ("주택임대차보호법 시행령", "대통령령")]   # (법령명, 법령 종류)


def call(page, **params):
    # API 호출 후 JSON 반환. 사용자 검증 실패(IP 미등록)면 안내하고 종료
    try:
        res = requests.get(f"{BASE}/{page}", params={"OC": OC, "type": "JSON", **params}, timeout=30)
        data = res.json()
    except Exception as e:
        sys.exit(f"요청 실패: {type(e).__name__} (네트워크 확인)")  # 오류 메시지에 키가 섞일 수 있어 종류만 출력
    if "사용자 정보 검증에 실패" in str(data.get("result", "")):
        sys.exit("사용자 정보 검증 실패: 이 컴퓨터의 IP가 국가법령정보 Open API에 등록되어 있지 않습니다.\n"
                 "Open API 신청 페이지에서 서버 IP를 등록하거나, 등록된 IP의 네트워크에서 실행하세요.")
    return data


def find_mst(name, kind):
    # 이름·종류가 정확히 같은 법령의 MST(법령일련번호)만 고른다 (비슷한 이름 제외)
    data = call("lawSearch.do", target="law", query=name, display=100)
    items = data.get("LawSearch", {}).get("law", [])
    for item in items if isinstance(items, list) else [items]:     # 결과가 1개면 list가 아닌 dict
        if item.get("법령명한글") == name and item.get("법령구분명") == kind:
            return item["법령일련번호"]
    sys.exit(f"'{name}'({kind})을(를) 검색 결과에서 찾지 못했습니다.")


def main():
    force = "--force" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    for name, kind in LAWS:
        path = OUT / f"{name}.json"
        if path.exists() and not force:
            print(f"건너뜀(이미 있음): {name}")
            continue
        mst = find_mst(name, kind)
        data = call("lawService.do", target="law", MST=mst)
        if "법령" not in data:
            sys.exit(f"'{name}' 본문을 받지 못했습니다: {str(data)[:200]}")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장: {path} (MST {mst})")


if __name__ == "__main__":
    main()
