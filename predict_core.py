"""예보를 받아 발전량을 예측하는 핵심 로직.

학습(build_dataset.py)과 똑같은 방식으로 입력 변수를 만드는 것이 가장 중요하다.
한 군데라도 다르면 예측이 조용히 틀어진다.
"""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import requests
from xgboost import XGBRegressor

# ── 발전소 설정 (학습 때와 같아야 한다) ──
LAT, LON = 34.78, 126.45      # 영암군 삼호읍 부근
CAPACITY_KW = 1491.6          # 영암1차 설비용량
NX, NY = 51, 65               # 단기예보 격자 좌표

# 학습 때와 완전히 같은 순서. 순서가 틀리면 오류 없이 틀린 답이 나온다.
FEATURES = ["하늘상태", "기온", "습도", "풍속", "강수여부",
            "이론일사", "태양고도", "월", "시"]

KST = timezone(timedelta(hours=9))
BASE_HOURS = [2, 5, 8, 11, 14, 17, 20, 23]   # 단기예보 발표 시각
URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"

HERE = Path(__file__).parent


def 인증키():
    """인증키를 찾는다. 코드에도 GitHub 에도 키를 쓰지 않기 위한 장치.

    찾는 순서:
      1) Streamlit 의 Secrets  — 인터넷에 배포했을 때
      2) 환경변수 KMA_KEY      — 터미널에서 임시로 줄 때
      3) key.txt 파일          — 내 컴퓨터에서 돌릴 때
    """
    key = None

    # 1) 배포 환경 (Streamlit Community Cloud 의 Secrets 에 넣어둔 값)
    try:
        import streamlit as st
        key = st.secrets.get("KMA_KEY")
    except Exception:
        pass            # streamlit 이 없거나 Secrets 가 비어 있으면 그냥 넘어간다

    # 2) 환경변수
    if not key:
        key = os.environ.get("KMA_KEY")

    # 3) 내 컴퓨터의 key.txt
    if not key:
        p = HERE / "key.txt"
        if p.exists():
            key = p.read_text(encoding="utf-8").strip()

    if not key:
        raise SystemExit(
            "인증키를 찾을 수 없습니다.\n"
            "  · 내 컴퓨터에서 돌릴 때 : 이 폴더에 key.txt 를 만들고 키 한 줄만 넣으세요\n"
            "  · 배포했을 때           : Streamlit Cloud 의 Settings → Secrets 에\n"
            '                            KMA_KEY = "키값" 을 넣으세요')
    if "%" in key:
        raise SystemExit("Encoding 키로 보입니다. Decoding 키를 넣어주세요.")
    return key.strip()


def 발표분(now=None):
    """지금 받을 수 있는 가장 최근 발표분을 고른다."""
    now = now or datetime.now(KST)
    t = now - timedelta(minutes=15)          # 자료가 올라올 때까지 여유
    지난발표 = [h for h in BASE_HOURS if h <= t.hour]
    if 지난발표:
        base = t.replace(hour=지난발표[-1], minute=0, second=0, microsecond=0)
    else:
        # 0~2시에는 오늘 발표가 없으므로 어제 23시 발표를 쓴다
        base = (t - timedelta(days=1)).replace(hour=23, minute=0, second=0, microsecond=0)
    return base.strftime("%Y%m%d"), base.strftime("%H00")


def 예보받기(대상날짜=None):
    """단기예보를 받아 '한 줄이 한 시간'인 표로 돌려준다."""
    base_date, base_time = 발표분()
    대상 = 대상날짜 or (datetime.now(KST) + timedelta(days=1)).strftime("%Y%m%d")

    res = requests.get(URL, timeout=20, params={
        "serviceKey": 인증키(),      # requests 가 알아서 인코딩한다
        "pageNo": 1, "numOfRows": 1000, "dataType": "JSON",
        "base_date": base_date, "base_time": base_time, "nx": NX, "ny": NY,
    })

    try:
        body = res.json()["response"]
    except Exception:
        raise SystemExit(f"응답을 읽을 수 없습니다 (HTTP {res.status_code}):\n{res.text[:300]}")

    코드 = body["header"]["resultCode"]
    if 코드 != "00":
        raise SystemExit(f"[{코드}] {body['header']['resultMsg']}  "
                         f"(03=해당 발표분 없음, 30=키 오류, 22=호출 한도 초과)")

    raw = pd.DataFrame(body["body"]["items"]["item"])
    쓸항목 = ["TMP", "REH", "WSD", "SKY", "PTY"]
    fc = raw[raw["category"].isin(쓸항목) & (raw["fcstDate"] == 대상)]
    if fc.empty:
        raise SystemExit(f"{대상} 예보가 응답에 없습니다. 발표분({base_date} {base_time})을 확인하세요.")

    # 세로(한 줄에 항목 하나) → 가로(한 줄에 한 시간)
    wide = fc.pivot_table(index=["fcstDate", "fcstTime"], columns="category",
                          values="fcstValue", aggfunc="first").reset_index()
    wide["datetime"] = pd.to_datetime(wide["fcstDate"] + wide["fcstTime"], format="%Y%m%d%H%M")
    wide = wide.set_index("datetime").sort_index()
    for c in 쓸항목:
        wide[c] = pd.to_numeric(wide[c], errors="coerce")

    return wide, 대상, f"{base_date} {base_time}"


def 입력만들기(wide):
    """학습(build_dataset.py)과 똑같은 방식으로 입력 변수 9개를 만든다."""
    df = wide.copy()
    df["하늘상태"] = df["SKY"].astype(int)          # 예보 코드 1·3·4 를 그대로 사용
    df["기온"] = df["TMP"]
    df["습도"] = df["REH"]
    df["풍속"] = df["WSD"]
    df["강수여부"] = (df["PTY"] > 0).astype(int)    # 0=없음, 1비 2비눈 3눈 4소나기

    # 예보에 없는 일사량 대신 '구름 없을 때 이론값'을 계산해 넣는다
    site = pvlib.location.Location(LAT, LON, tz="Asia/Seoul")
    idx = df.index.tz_localize("Asia/Seoul", ambiguous="NaT", nonexistent="NaT")
    mid = idx + pd.Timedelta(minutes=30)            # 구간 중앙 시각 — 학습 때와 동일
    df["태양고도"] = site.get_solarposition(mid)["elevation"].values
    df["이론일사"] = site.get_clearsky(mid)["ghi"].values
    df["월"] = df.index.month
    df["시"] = df.index.hour

    return df[df["태양고도"] > 0].copy()            # 밤 제외 — 학습 때와 동일


def 모델불러오기():
    p = HERE / "solar_model.json"
    if not p.exists():
        raise SystemExit("solar_model.json 이 없습니다. 이 폴더에 넣어주세요.")
    m = XGBRegressor()
    m.load_model(str(p))
    return m


def 예측하기(대상날짜=None):
    """예보 수신부터 예측까지 한 번에. (낮 시간 표, 대상날짜, 발표분) 을 돌려준다."""
    wide, 대상, 발표 = 예보받기(대상날짜)
    낮 = 입력만들기(wide)
    비율 = np.clip(모델불러오기().predict(낮[FEATURES]), 0, 1)
    낮["예측kWh"] = 비율 * CAPACITY_KW
    return 낮, 대상, 발표


def 급변구간(예측, 기준비율=0.20):
    """인접한 두 시간의 차이가 설비용량의 일정 비율을 넘는 구간을 찾는다."""
    기준 = CAPACITY_KW * 기준비율
    변화 = 예측["예측kWh"].diff()
    걸린것 = 변화[변화.abs() > 기준]
    return [{"시각": t, "변화량": v, "방향": "급증" if v > 0 else "급감"}
            for t, v in 걸린것.items()], 기준
