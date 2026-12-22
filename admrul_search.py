"""행정규칙 검색(검색만, 저장 없음): 국가법령정보 Open API에서 행정규칙 목록을 조회한다.
실행: python admrul_search.py "최저임금 고시"
용도: 행정규칙 API 권한이 승인됐는지, 최저임금 고시가 목록에 나오는지 확인한다.
오류 구분
- IP 미등록   : JSON으로 "사용자 정보 검증에 실패" → 등록된 IP의 네트워크에서 실행
- 권한 미신청 : HTML로 "공동활용 미신청" → Open API 신청에서 법령종류 '행정규칙' 체크
"""
import json, os, sys

import requests
from dotenv import load_dotenv

load_dotenv()
OC = os.environ["LAW_OC"]                       # 인증키: 코드에 쓰지 않고, 출력도 하지 않는다
URL = "http://www.law.go.kr/DRF/lawSearch.do"


def mask(s):
    # 응답의 상세링크 등에 OC가 들어 있어서 출력 전에 가린다
    return s.replace(OC, "***")


def search(query):
    # 행정규칙(target=admrul) 검색 결과 응답 반환. 오류 메시지에 키가 섞일 수 있어 종류만 출력
    try:
        return requests.get(URL, params={"OC": OC, "target": "admrul", "type": "JSON",
                                         "query": query, "display": 100}, timeout=30)
    except Exception as e:
        sys.exit(f"요청 실패: {type(e).__name__} (네트워크 확인)")


def main():
    if len(sys.argv) < 2:
        sys.exit('사용법: python admrul_search.py "검색어"')
    res = search(sys.argv[1])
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
    root = data.get("AdmRulSearch", data)
    items = root.get("admrul", [])
    items = items if isinstance(items, list) else [items]
    print(f"검색 결과 {len(items)}건")
    for it in items:
        print(mask(json.dumps(it, ensure_ascii=False)))


if __name__ == "__main__":
    main()
