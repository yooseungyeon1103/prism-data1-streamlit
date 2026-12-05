from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" if (ROOT / "data").is_dir() else ROOT
BLUE = "#2463A6"
COLORS = {"인기 상위": "#e76f66", "중간 그룹": "#6b9df8", "인기 하위": "#13ad55"}
FEATURES = {
    "lowlevel.average_loudness": "평균 음량",
    "rhythm.danceability": "춤추기 좋은 리듬",
    "rhythm.bpm": "빠르기 (BPM)",
    "lowlevel.spectral_centroid.mean": "소리의 밝기",
    "lowlevel.spectral_entropy.mean": "소리의 복잡성",
    "lowlevel.spectral_flux.mean": "소리 변화량",
    "lowlevel.spectral_rolloff.mean": "고음역 비중",
    "lowlevel.zerocrossingrate.mean": "고주파 변화",
    "rhythm.onset_rate": "소리 시작 빈도",
    "tonal.chords_changes_rate": "화음 변화 빈도",
    "tonal.tuning_diatonic_strength": "조성 강도",
}


@st.cache_data(show_spinner=False)
def load_data():
    return {
        "songs": pd.read_csv(DATA / "songs.csv.gz"),
        "artist": pd.read_csv(DATA / "artist_dist.csv"),
        "variance": pd.read_csv(DATA / "variance.csv"),
        "global": pd.read_csv(DATA / "global_feature_results.csv"),
        "effect": pd.read_csv(DATA / "global_effect.csv"),
        "expansion": pd.read_csv(DATA / "expansion_regression.csv"),
    }


def style_figure(fig, height=390):
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=14),
        margin=dict(l=20, r=20, t=35, b=40),
        legend_title_text="",
    )
    return fig


def draw_variance(variance):
    k = int(variance.loc[variance["cumulative"].ge(.90), "pc"].iloc[0])
    retained = variance.loc[variance["pc"].eq(k), "cumulative"].iloc[0]
    fig = go.Figure(go.Scatter(
        x=variance["pc"], y=variance["cumulative"] * 100,
        mode="lines", line=dict(color=BLUE, width=2), hovertemplate="PC %{x}개 · %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=90, line_dash="dash", line_color="#d34a43")
    fig.add_vline(x=k, line_dash="dash", line_color="#555")
    fig.add_trace(go.Scatter(x=[k], y=[retained * 100], mode="markers+text",
        text=[f"PC {k}개 · {retained * 100:.1f}%"], textposition="top right",
        marker=dict(color="#d34a43", size=9), showlegend=False,
        hovertemplate=f"PC {k}개 · {retained * 100:.1f}%<extra></extra>"))
    fig.update_xaxes(title="주성분 수", tickvals=sorted(set([0, k, 200, 400, 600, 800])))
    fig.update_yaxes(title="누적 설명 분산 (%)", range=[0, 102])
    return style_figure(fig, 280), k, retained


def artist_tab(songs, artist_dist):
    st.subheader("같은 아티스트의 인기곡은 음향적으로 비슷할까?")
    st.caption("음향 데이터와 매칭된 곡이 5곡 이상이고 인기 상·하위 곡을 구분할 수 있는 아티스트 26명")
    choices = artist_dist[["artist", "artist_name"]].drop_duplicates().sort_values("artist_name")
    names = dict(zip(choices["artist"], choices["artist_name"]))
    artist = st.selectbox("아티스트 선택", choices["artist"].tolist(), format_func=lambda x: names[x])
    chosen = songs.loc[songs["artist"].eq(artist)].copy()
    chosen["Global 90일 스트리밍"] = chosen["global_streams_90d"].map("{:,.0f}".format)
    fig = px.scatter(chosen, x="PC1", y="PC2", color="artist_hit_label",
        color_discrete_map=COLORS,
        category_orders={"artist_hit_label": ["인기 상위", "중간 그룹", "인기 하위"]},
        hover_name="track_name",
        hover_data={"Global 90일 스트리밍": True, "new_countries_8_90": True,
                    "PC1": ":.2f", "PC2": ":.2f"},
        labels={"artist_hit_label": "인기 그룹", "new_countries_8_90": "추가 국가"})
    fig.update_traces(marker_size=11)
    st.plotly_chart(style_figure(fig), width="stretch")

    long = artist_dist.melt(id_vars=["artist", "artist_name"], value_vars=["hh", "hl", "ll"],
        var_name="group", value_name="distance")
    labels = {"hh": "인기–인기", "hl": "인기–비인기", "ll": "비인기–비인기"}
    long["group"] = long["group"].map(labels)
    box = px.box(long, x="group", y="distance", points="all", hover_name="artist_name",
        category_orders={"group": list(labels.values())},
        labels={"group": "", "distance": "아티스트별 평균 PCA 거리"})
    box.update_traces(marker=dict(color="#333", size=6), line_color=BLUE)
    st.plotly_chart(style_figure(box, 350), width="stretch")


def global_tab(songs, results, effect):
    st.subheader("글로벌 차트 인기와 관련된 음향 특성은 무엇일까?")
    st.caption("Global 차트 진입곡 257곡 · 대표 음향 특성 11개")
    shown = results.copy()
    shown["음향 특성"] = shown["feature"].map(FEATURES)
    shown["스트리밍 변화 (%)"] = (np.expm1(shown["estimate"]) * 100).round(1)
    shown["보정 q값"] = shown["q"].round(3)
    shown = shown.sort_values(["q", "p"])
    st.dataframe(shown[["음향 특성", "스트리밍 변화 (%)", "보정 q값"]],
        hide_index=True, width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=effect["x"], y=effect["high"], mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=effect["x"], y=effect["low"], mode="lines",
        line=dict(width=0), fill="tonexty", fillcolor="rgba(36,99,166,.18)",
        showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=effect["x"], y=effect["y"], mode="lines",
        line=dict(color=BLUE, width=3), showlegend=False,
        hovertemplate="표준화 값 %{x:.2f}<br>예상 스트리밍 %{y:,.0f}<extra></extra>"))
    fig.update_xaxes(title="소리 시작 빈도 (표준화 값)")
    fig.update_yaxes(title="예상 Global 90일 차트 스트리밍", tickformat=",")
    st.plotly_chart(style_figure(fig), width="stretch")


def expansion_tab(songs, regression):
    st.subheader("많이 들리는 소리가 더 많은 국가로 퍼질까?")
    groups = pd.cut(songs["new_countries_8_90"], bins=[-1, 0, 3, 10, np.inf],
                    labels=["0", "1–3", "4–10", "11+"])
    matrix = []
    for feature in FEATURES:
        col = "z_" + feature.replace(".", "_")
        matrix.append(songs.groupby(groups, observed=False)[col].mean().tolist())
    heat = go.Figure(go.Heatmap(z=matrix, x=["0", "1–3", "4–10", "11+"],
        y=list(FEATURES.values()), colorscale="RdBu", reversescale=True,
        zmid=0, zmin=-.5, zmax=.5,
        colorbar=dict(title="표준화<br>평균 차이"),
        hovertemplate="추가 국가 %{x}<br>%{y}: %{z:.2f}<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    heat.update_xaxes(title="8–90일 새 진입 국가 수")
    st.plotly_chart(style_figure(heat, 420), width="stretch")
    st.caption("색은 각 확산 그룹의 음향 변수 평균을 전체 표본의 표준화 기준으로 나타냅니다.")

    stage = st.selectbox("결과", ["진입 여부", "진입 후 국가 수"])
    rows = regression.loc[regression["adjusted"].eq(True) & regression["type"].eq(stage)].copy()
    rows = rows.sort_values("ratio")
    if rows.empty:
        st.error("표시할 회귀 결과가 없습니다.")
        return
    fig = go.Figure(go.Scatter(
        x=rows["ratio"], y=rows["feature"], mode="markers",
        marker=dict(size=10, color=np.where(rows["q"].lt(.05), "#c62828", BLUE)),
        error_x=dict(type="data", symmetric=False,
                     array=rows["high"] - rows["ratio"],
                     arrayminus=rows["ratio"] - rows["low"]),
        customdata=np.column_stack([rows["q"], rows["low"], rows["high"]]),
        hovertemplate="%{y}<br>배율 %{x:.2f}<br>95% 구간 %{customdata[1]:.2f}–%{customdata[2]:.2f}<br>q %{customdata[0]:.3f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dash", line_color="#666")
    fig.update_xaxes(title="배율")
    fig.update_yaxes(title="")
    st.plotly_chart(style_figure(fig, 470), width="stretch")


st.set_page_config(page_title="Data 1 | 음향 특성과 글로벌 확산", layout="wide")
st.title("음향 특성과 글로벌 확산")
st.caption("2017-01-01부터 2018-12-31까지 · Spotify Daily Charts × Music4All-Onion Essentia")

data = load_data()
songs = data["songs"]
variance_chart, n_pc, retained = draw_variance(data["variance"])
cols = st.columns(4)
cols[0].metric("분석 곡", f"{len(songs):,}곡")
cols[1].metric("아티스트", f"{songs['artist'].nunique():,}명")
cols[2].metric("원본 음향 변수", "1,024개")
cols[3].metric("90% 보존 주성분", f"{n_pc}개")

st.subheader("공통 음향 PCA")
st.plotly_chart(variance_chart, width="stretch")
tab1, tab2, tab3 = st.tabs([
    "1. 같은 아티스트의 인기곡", "2. 글로벌 인기와 음향 특성", "3. 음향 특성과 국가 확산"])
with tab1:
    artist_tab(songs, data["artist"])
with tab2:
    global_tab(songs, data["global"], data["effect"])
with tab3:
    expansion_tab(songs, data["expansion"])
