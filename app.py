"""태양광 발전량 예측 대시보드.

실행:  streamlit run app.py   →  브라우저에 http://localhost:8501

탭 1 · 내일 예측      : 기상청 예보를 받아 예측한 결과
탭 2 · 모델 정확도    : 2025년 실측과 비교해 모델이 얼마나 맞는지
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predict_core import CAPACITY_KW, FEATURES, 급변구간, 모델불러오기, 예측하기

HERE = Path(__file__).parent
DB = HERE / "solar.db"
하늘이름 = {1: "맑음", 3: "구름많음", 4: "흐림"}
색 = {1: "#E8A33D", 3: "#9AA8BC", 4: "#5A6473"}

st.set_page_config(page_title="영암1차 발전량 예측", layout="wide")


# ────────────────────── 저장된 예측 읽기 ──────────────────────
def 저장된날짜():
    if not DB.exists():
        return []
    con = sqlite3.connect(DB)
    try:
        d = pd.read_sql("SELECT DISTINCT substr(대상시각,1,10) AS 날짜 "
                        "FROM 예측 ORDER BY 날짜 DESC", con)["날짜"].tolist()
    except Exception:
        d = []
    con.close()
    return d


def 하루읽기(날짜):
    """그 날짜에서 가장 최근 발표분만 골라 돌려준다."""
    con = sqlite3.connect(DB)
    df = pd.read_sql("""
        SELECT * FROM 예측
        WHERE substr(대상시각,1,10) = ?
          AND 발표분 = (SELECT MAX(발표분) FROM 예측 WHERE substr(대상시각,1,10) = ?)
        ORDER BY 대상시각
    """, con, params=[날짜, 날짜])
    con.close()
    df["대상시각"] = pd.to_datetime(df["대상시각"])
    return df.set_index("대상시각")


# ──────────────── 2025년 시험 구간 되돌려보기 ────────────────
def 자료찾기():
    """dataset.csv 를 이 폴더에서, 없으면 상위 폴더에서 찾는다."""
    for p in (HERE / "dataset.csv", HERE.parent / "dataset.csv"):
        if p.exists():
            return p
    raise FileNotFoundError("dataset.csv 를 찾을 수 없습니다.")


@st.cache_data(show_spinner="2025년 시험 구간을 다시 계산하는 중...")
def 시험구간():
    """학습에 쓰지 않은 2025년 자료로 예측해 실측과 나란히 둔다.

    주의: 여기 들어가는 날씨는 '그날 실제로 관측된 값'이다. 예보가 아니다.
    2025년에 발표됐던 예보는 공개 보관소가 없어서 구할 수 없다.
    따라서 이 숫자는 '모델 자체의 실력'이고, 실제 운영에서는
    예보가 틀리는 몫이 여기에 더 얹힌다.
    """
    d = pd.read_csv(자료찾기(), index_col=0, parse_dates=True)
    t = d[d.index >= "2025-01-01"].copy()

    m = 모델불러오기()
    t["예측"] = np.clip(m.predict(t[FEATURES]), 0, 1) * CAPACITY_KW
    t["실측"] = t["비율"] * CAPACITY_KW
    t["기준"] = t["어제비율"] * CAPACITY_KW      # 전일 같은 시각 — 비교용 단순 방법
    t["오차"] = (t["예측"] - t["실측"]).abs()
    t["의심일"] = t.index.normalize().isin(설비사건일(t))
    return t


def 설비사건일(t):
    """날씨로 설명되지 않는 날을 찾는다 — 설비 정지나 출력제어로 추정되는 날.

    두 가지로 걸러낸다.
      (1) 해가 떠 있는데 발전량이 정확히 0 → 정지
      (2) 하루 종일 맑았는데 예측의 60%도 못 냄 → 출력제어나 인버터 일부 정지
    """
    정지 = t[(t["실측"] == 0) & (t["일조"] >= 0.5) & (t["태양고도"] > 10)]
    일별 = t.groupby(t.index.normalize()).agg(실측=("실측", "sum"),
                                              예측=("예측", "sum"),
                                              일조=("일조", "mean"))
    억제 = 일별[(일별["실측"] / 일별["예측"] < 0.6) & (일별["일조"] >= 0.7)]
    return set(정지.index.normalize()) | set(억제.index)


def 성적(t):
    mae = t["오차"].mean()
    rmse = float(np.sqrt(((t["예측"] - t["실측"]) ** 2).mean()))
    mae_기준 = (t["기준"] - t["실측"]).abs().mean()
    return mae, rmse, mae_기준, (1 - mae / mae_기준) * 100


# ────────────────────────── 사이드바 ──────────────────────────
st.sidebar.title("영암1차 태양광")
st.sidebar.caption(f"설비용량 {CAPACITY_KW:,.1f} kW")

if st.sidebar.button("지금 예보 받아 예측", type="primary", width="stretch"):
    with st.spinner("기상청 예보를 받는 중..."):
        try:
            from collect import 저장
            예측, 대상, 발표 = 예측하기()
            저장(예측, 발표)
            st.sidebar.success(f"{대상} 저장 완료 ({발표} 발표분)")
        except SystemExit as e:
            st.sidebar.error(str(e))
        except Exception as e:
            st.sidebar.error(f"실패: {e}")

탭예측, 탭정확도 = st.tabs(["내일 예측", "모델 정확도 (관측 날씨 기준)"])


# ═══════════════════ 탭 1 · 내일 예측 ═══════════════════
with 탭예측:
    날짜목록 = 저장된날짜()
    if not 날짜목록:
        st.subheader("저장된 예측이 없습니다")
        st.info("왼쪽의 **지금 예보 받아 예측** 을 눌러주세요.")
    else:
        c왼, c오 = st.columns([3, 2])
        선택 = c왼.selectbox("날짜", 날짜목록)
        기준pct = c오.slider("급변 경보 기준 (설비용량 대비 %)", 5, 50, 20, 5)
        st.caption(f"경보 기준 = 한 시간 사이 변화 {CAPACITY_KW * 기준pct / 100:,.0f} kWh 초과")

        df = 하루읽기(선택)
        st.header(f"{선택} 예측 발전량")
        st.caption(f"발표분 {df['발표분'].iloc[0]} · 수집 {df['수집시각'].iloc[0]}")

        합계, 최대 = df["예측kWh"].sum(), df["예측kWh"].max()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("하루 합계", f"{합계:,.0f} kWh")
        c2.metric("최대 발전", f"{최대:,.0f} kWh", df["예측kWh"].idxmax().strftime("%H시"))
        c3.metric("이용률", f"{합계 / (CAPACITY_KW * 24) * 100:.1f}%")
        c4.metric("주요 하늘상태", df["하늘상태"].map(하늘이름).mode().iloc[0])

        fig = go.Figure()
        fig.add_bar(x=df.index, y=df["예측kWh"],
                    marker_color=[색[s] for s in df["하늘상태"]],
                    hovertemplate="%{x|%H시}<br>%{y:,.0f} kWh<extra></extra>")
        fig.add_hline(y=CAPACITY_KW, line_dash="dash", line_color="#B03A2E",
                      annotation_text=f"설비용량 {CAPACITY_KW:,.0f} kW")
        fig.update_layout(height=360, margin=dict(t=10, b=10, l=10, r=10),
                          yaxis_title="예측 발전량 (kWh)", showlegend=False,
                          plot_bgcolor="#FAFAF7")
        st.plotly_chart(fig, width="stretch")
        st.caption("막대 색: 노랑 맑음 · 회색 구름많음 · 진회색 흐림")

        구간, 기준값 = 급변구간(df, 기준pct / 100)
        st.subheader("급변 구간 경보")
        st.caption(
            "한 시간 사이 발전량이 크게 변하는 구간. 방향에 따라 대응이 다르다. "
            "**급감**은 줄어든 만큼 다른 발전원이 출력을 올려 메워야 하고, "
            "**급증**은 반대로 다른 발전원을 내려야 한다. "
            "내릴 여유가 없으면 태양광에 출력제어가 걸린다.")
        if not 구간:
            st.success(f"없음 — 시간당 변화가 모두 {기준값:,.0f} kWh 이내입니다.")
        else:
            # 방향마다 필요한 조치가 다르므로 함께 표시한다
            조치 = {"급증": "다른 발전원 하향 또는 출력제어 가능",
                    "급감": "다른 발전원이 메워야 함"}
            for g in 구간:
                화살 = "▲" if g["방향"] == "급증" else "▼"
                st.warning(f"{화살} **{g['시각']:%H시}** · {g['방향']} "
                           f"{abs(g['변화량']):,.0f} kWh — {조치[g['방향']]}")

        st.subheader("시간대별 예측")
        st.dataframe(pd.DataFrame({
            "시각": df.index.strftime("%H시"),
            "하늘": df["하늘상태"].map(하늘이름),
            "기온(℃)": df["기온"].round(1),
            "습도(%)": df["습도"].round(0),
            "이론일사": df["이론일사"].round(0),
            "예측(kWh)": df["예측kWh"].round(1),
        }), width="stretch", hide_index=True)

        with st.expander("실측 발전량은 왜 같이 안 나오나요?"):
            st.markdown("""
            영암 발전소의 실측 발전량은 공공데이터포털에 **1년에 한 번** 공개됩니다.
            2026년 자료는 2027년 1월에나 나옵니다.

            그래서 지금은 **예보와 예측값을 매일 저장**해 두고 있습니다
            (`python collect.py`). 실측이 공개되면 `실측kWh` 칸을 채워
            한꺼번에 대조할 수 있습니다.

            그 전까지 모델 실력을 보려면 옆의 **모델 정확도** 탭을 보세요.
            """)


# ═══════════════════ 탭 2 · 모델 정확도 ═══════════════════
with 탭정확도:
    st.header("모델이 실측을 얼마나 따라가나")
    st.caption("2025년 한 해는 학습에 쓰지 않고 남겨둔 시험 구간이다. "
               "그 기간의 날씨를 모델에 넣어 예측하고, 실제 발전량과 비교했다.")
    st.info("여기 들어간 날씨는 **예보가 아니라 실제로 관측된 값**입니다. "
            "2025년에 발표됐던 예보는 공개 보관소가 없어 구할 수 없기 때문입니다. "
            "즉 이 숫자는 **모델 자체의 실력**이고, 실제 운영에서는 "
            "예보가 틀리는 몫이 여기에 더 얹힙니다.", icon="ℹ️")

    try:
        t = 시험구간()
    except Exception as e:
        st.error(f"시험 구간을 계산하지 못했습니다: {e}")
        st.stop()

    의심일수 = t[t["의심일"]].index.normalize().nunique()
    전체일수 = t.index.normalize().nunique()
    빼기 = st.checkbox(
        f"설비 사건 의심일 {의심일수}일 제외하고 보기",
        help="해가 떠 있는데 발전량이 0이거나, 맑은 날 하루 종일 예측의 60%도 "
             "못 낸 날. 날씨로 설명되지 않으므로 기상 모델이 맞출 수 없다.")
    if 빼기:
        t = t[~t["의심일"]]
        st.caption(f"{전체일수}일 중 {의심일수}일({의심일수/전체일수*100:.1f}%)을 뺐습니다.")

    mae, rmse, mae_기준, 개선 = 성적(t)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("기준 방법 오차", f"{mae_기준:,.1f} kWh",
              help="전일 같은 시각 발전량을 그대로 쓰는 단순 방법(지속성 모델)의 평균 오차")
    c2.metric("제안 모델 오차", f"{mae:,.1f} kWh", help="평균절대오차(MAE)")
    c3.metric("개선율", f"{개선:.1f}%", help="기준 방법보다 오차가 이만큼 줄었다")
    c4.metric("시험 구간", f"{len(t):,}시간", help="2025년 중 해가 떠 있던 시간")
    st.caption(f"RMSE {rmse:,.1f} kWh — 큰 오차에 더 민감한 지표. "
               f"MAE보다 크면 드물게 크게 틀리는 날이 있다는 뜻이다.")

    st.divider()

    # ── 하루 골라서 겹쳐 보기 ──
    st.subheader("하루 골라 보기")
    st.caption("실측(남색 실선)과 예측(노란 점선)을 같은 그래프에 겹쳐 그렸다.")
    날짜들 = sorted({d.date() for d in t.index})
    고른날 = st.select_slider("날짜", options=날짜들, value=날짜들[len(날짜들) // 2],
                             format_func=lambda d: d.strftime("%Y-%m-%d"))
    하루 = t[t.index.date == 고른날]

    f2 = go.Figure()
    f2.add_scatter(x=하루.index, y=하루["실측"], name="실측", mode="lines+markers",
                   line=dict(color="#16233A", width=3),
                   hovertemplate="%{x|%H시} 실측 %{y:,.0f}<extra></extra>")
    f2.add_scatter(x=하루.index, y=하루["예측"], name="예측", mode="lines+markers",
                   line=dict(color="#E8A33D", width=3, dash="dot"),
                   hovertemplate="%{x|%H시} 예측 %{y:,.0f}<extra></extra>")
    f2.update_layout(height=340, margin=dict(t=10, b=10, l=10, r=10),
                     yaxis_title="발전량 (kWh)", plot_bgcolor="#FAFAF7",
                     legend=dict(orientation="h", y=1.12), hovermode="x unified")
    st.plotly_chart(f2, width="stretch")

    g1, g2, g3 = st.columns(3)
    g1.metric("그날 실측 합계", f"{하루['실측'].sum():,.0f} kWh")
    g2.metric("그날 예측 합계", f"{하루['예측'].sum():,.0f} kWh",
              f"{하루['예측'].sum() - 하루['실측'].sum():+,.0f} kWh")
    g3.metric("그날 평균 오차", f"{하루['오차'].mean():,.1f} kWh")

    st.divider()

    # ── 전체 흩뿌림 ──
    st.subheader("예측과 실측이 얼마나 붙어 있나")
    st.caption("점 하나가 한 시간. 대각선 위에 있으면 과대예측, 아래면 과소예측이다. "
               "보기 편하도록 2,000시간만 골라 그렸다.")
    표본 = t.sample(min(2000, len(t)), random_state=42)
    끝 = float(max(t["실측"].max(), t["예측"].max()))
    f3 = go.Figure()
    f3.add_scatter(x=[0, 끝], y=[0, 끝], mode="lines", name="정확히 맞은 선",
                   line=dict(color="#16233A", dash="dash"))
    f3.add_scatter(x=표본["실측"], y=표본["예측"], mode="markers", name="시간별 결과",
                   marker=dict(size=4, color="#E8A33D", opacity=0.45),
                   hovertemplate="실측 %{x:,.0f}<br>예측 %{y:,.0f}<extra></extra>")
    f3.update_layout(height=460, margin=dict(t=10, b=10, l=10, r=10),
                     xaxis_title="실측 발전량 (kWh)", yaxis_title="예측 발전량 (kWh)",
                     plot_bgcolor="#FAFAF7", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(f3, width="stretch")

    st.divider()

    # ── 하늘상태별 ──
    st.subheader("하늘상태별 오차")
    st.caption("절대 오차만 보면 발전량 자체가 작은 흐림에서 작아 보인다. "
               "그래서 평균 발전량으로 나눈 상대 오차를 함께 본다.")
    g = t.groupby("하늘상태").agg(시간=("실측", "size"), 평균실측=("실측", "mean"),
                                 평균오차=("오차", "mean"))
    g["상대오차"] = g["평균오차"] / g["평균실측"] * 100
    st.dataframe(pd.DataFrame({
        "하늘상태": [하늘이름.get(i, i) for i in g.index],
        "시간 수": g["시간"].map("{:,}".format).values,
        "평균 실측(kWh)": g["평균실측"].round(1).values,
        "평균 오차(kWh)": g["평균오차"].round(1).values,
        "상대 오차(%)": g["상대오차"].round(1).values,
    }), width="stretch", hide_index=True)
