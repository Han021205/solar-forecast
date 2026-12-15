"""하루 한 번 실행 — 내일 예보를 받아 예측하고 SQLite 에 저장한다.

실측 발전량은 1년에 한 번 공개되므로, 지금부터 예보와 예측을 쌓아둬야
나중에 실측이 나왔을 때 대조할 수 있다.

    python collect.py            → 내일 예측을 저장
    python collect.py 20261201   → 특정 날짜를 저장
"""
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from predict_core import KST, 예측하기

DB = Path(__file__).parent / "solar.db"

# 같은 대상시각이라도 발표분이 다르면 다른 기록으로 남긴다.
# 나중에 "몇 시간 전 예보가 더 정확했나"를 볼 수 있다.
스키마 = """
CREATE TABLE IF NOT EXISTS 예측 (
    대상시각 TEXT NOT NULL,
    발표분   TEXT NOT NULL,
    수집시각 TEXT NOT NULL,
    하늘상태 INTEGER, 기온 REAL, 습도 REAL, 풍속 REAL, 강수여부 INTEGER,
    이론일사 REAL, 태양고도 REAL,
    예측kWh  REAL,
    실측kWh  REAL,
    PRIMARY KEY (대상시각, 발표분)
);
"""


def 저장(예측, 발표):
    con = sqlite3.connect(DB)
    con.execute(스키마)
    지금 = datetime.now(KST).strftime("%Y-%m-%d %H:%M")

    행 = [(t.strftime("%Y-%m-%d %H:%M"), 발표, 지금,
           int(r["하늘상태"]), float(r["기온"]), float(r["습도"]), float(r["풍속"]),
           int(r["강수여부"]), float(r["이론일사"]), float(r["태양고도"]),
           float(r["예측kWh"]))
          for t, r in 예측.iterrows()]

    # 같은 (대상시각, 발표분) 이 이미 있으면 덮어쓴다. 실측kWh 는 건드리지 않는다.
    con.executemany("""
        INSERT INTO 예측 (대상시각,발표분,수집시각,하늘상태,기온,습도,풍속,
                          강수여부,이론일사,태양고도,예측kWh)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(대상시각,발표분) DO UPDATE SET
            수집시각=excluded.수집시각, 하늘상태=excluded.하늘상태,
            기온=excluded.기온, 습도=excluded.습도, 풍속=excluded.풍속,
            강수여부=excluded.강수여부, 이론일사=excluded.이론일사,
            태양고도=excluded.태양고도, 예측kWh=excluded.예측kWh
    """, 행)
    con.commit()
    con.close()
    return len(행)


if __name__ == "__main__":
    날짜 = sys.argv[1] if len(sys.argv) > 1 else None
    예측, 대상, 발표 = 예측하기(날짜)
    개수 = 저장(예측, 발표)

    합계 = 예측["예측kWh"].sum()
    최대 = 예측["예측kWh"].max()
    최대시각 = 예측["예측kWh"].idxmax().strftime("%H시")
    print(f"저장 완료 · {대상} · {개수}시간 · 발표분 {발표}")
    print(f"하루 합계 {합계:,.0f} kWh | 최대 {최대시각} {최대:,.0f} kWh")
    print(f"→ {DB}")
