"""2017–2018 Spotify × Music4All 음향 분석 대시보드."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA=Path(__file__).resolve().parent/"data"
GREEN="#166345"; DARK="#0D3D2D"; LIGHT="#A8CDBB"; GOLD="#E5AA24"
FEATURES={"lowlevel.average_loudness":"평균 음량","rhythm.danceability":"춤추기 좋은 리듬",
"rhythm.bpm":"빠르기 (BPM)","lowlevel.spectral_centroid.mean":"소리의 밝기",
"lowlevel.spectral_entropy.mean":"스펙트럼 복잡성","lowlevel.spectral_flux.mean":"소리 변화량",
"lowlevel.spectral_rolloff.mean":"고음역 비중","lowlevel.zerocrossingrate.mean":"영교차율",
"rhythm.onset_rate":"소리 시작 빈도","tonal.chords_changes_rate":"화음 변화 빈도",
"tonal.tuning_diatonic_strength":"조성 강도"}
GROUP_COLORS={"인기 상위":GOLD,"중간":LIGHT,"인기 하위":GREEN}
GLOBAL_COLORS={"Global 미진입":"#ABB6AF","하위 25%":"#A8CDBB","25–50%":"#74A58A","50–75%":"#368266","상위 25%":GOLD}
st.set_page_config(page_title="Data 1 | 음향과 글로벌 확산",layout="wide")
st.markdown("""<style>.stApp{background:#fff;color:#183C2D}h1,h2,h3{color:#0D3D2D!important}
[data-testid="stMetric"]{background:#F5F8F6;border:1px solid #E3EBE6;border-radius:10px;padding:12px}
div[data-baseweb="tab-list"]{gap:12px}div[data-baseweb="tab"]{font-weight:600}</style>""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load():
    required=["songs_v2.csv.gz","loadings_v2.csv.gz","artist_dist_v2.csv","cv_results_v2.csv","forest_v2.csv","summary_v2.json","variance.csv","cv_results_single_v2.csv","forest_single_v2.csv","count_forest_v2.csv","count_forest_single_v2.csv"]
    missing=[f for f in required if not (DATA/f).exists()]
    if missing: raise FileNotFoundError(", ".join(missing))
    return (pd.read_csv(DATA/required[0]),pd.read_csv(DATA/required[1]),pd.read_csv(DATA/required[2]),
            pd.read_csv(DATA/required[3]),pd.read_csv(DATA/required[4]),
            json.loads((DATA/required[5]).read_text(encoding="utf-8")),pd.read_csv(DATA/required[6]),
            pd.read_csv(DATA/required[7]),pd.read_csv(DATA/required[8]),
            pd.read_csv(DATA/required[9]),pd.read_csv(DATA/required[10]))

def finish(fig,height=400):
    fig.update_layout(height=height,template="plotly_white",font=dict(family="Arial",size=13,color=DARK),
        margin=dict(l=16,r=18,t=42,b=25),paper_bgcolor="white",plot_bgcolor="white",legend_title_text="")
    fig.update_xaxes(gridcolor="#E9EFEB",zeroline=False)
    fig.update_yaxes(gridcolor="#E9EFEB",zeroline=False)
    return fig

def pcs(df): return sorted([c for c in df if c.startswith("PC") and c[2:].isdigit()],key=lambda c:int(c[2:]))

def pca_section(loadings,variance):
    st.subheader("공통 음향 PCA")
    k=int(variance.loc[variance.cumulative.ge(.9),"pc"].iloc[0])
    retained=float(variance.loc[variance.pc.eq(k),"cumulative"].iloc[0])
    left,right=st.columns([1.8,1])
    with left:
        fig=go.Figure()
        fig.add_trace(go.Bar(x=variance.pc,y=variance.cumulative.diff().fillna(variance.cumulative)*100,
            name="PC별 설명 분산",marker_color=LIGHT,opacity=.75,yaxis="y2"))
        fig.add_trace(go.Scatter(x=variance.pc,y=variance.cumulative*100,name="누적 설명 분산",line=dict(color=GREEN,width=3)))
        fig.add_hline(y=90,line_dash="dash",line_color=GOLD)
        fig.add_vline(x=k,line_dash="dot",line_color=DARK)
        fig.add_annotation(x=k,y=90,text=f"{k}개 · {retained:.1%}",showarrow=True,ax=65,ay=22)
        fig.update_layout(yaxis=dict(title="누적 설명 분산 (%)",range=[0,102]),
            yaxis2=dict(title="PC별 (%)",overlaying="y",side="right",showgrid=False),showlegend=False)
        fig.update_xaxes(title="주성분 수",tickvals=sorted(set([1,k,200,400,600,800])))
        st.plotly_chart(finish(fig,330),width="stretch")
    with right:
        selected=st.selectbox("Loading 확인",[f"PC{i}" for i in range(1,min(k,20)+1)])
        g=loadings[["feature",selected]].copy().assign(absvalue=lambda x:x[selected].abs()).nlargest(12,"absvalue")
        g["label"]=g.feature.map(FEATURES).fillna(g.feature)
        bar=px.bar(g.sort_values(selected),x=selected,y="label",orientation="h",color=selected,
            color_continuous_scale=[[0,LIGHT],[.5,"#E9EFEB"],[1,GREEN]],labels={selected:"Loading","label":""})
        bar.update_coloraxes(showscale=False)
        st.plotly_chart(finish(bar,330),width="stretch")
    st.caption(f"원본 음향 열 1,024개 가운데 이 표본에서 분석 가능한 {len(loadings)}개를 표준화해 PCA에 사용했습니다. {k}개 주성분이 음향 분산의 {retained:.1%}를 설명합니다. Loading은 PC에 기여하는 변수와 방향입니다.")

def artist_tab(songs,dist,summary):
    st.subheader("같은 아티스트의 인기곡은 비슷한 소리일까?")
    result=summary["artist_test"]
    st.caption(f"Global 90일 차트 스트리밍으로 아티스트 내부 상·하위 구분 · {result['artists']}명 · 거리는 전체 PC에서 계산")
    names=dist[["artist","artist_name"]].drop_duplicates().sort_values("artist_name")
    selected=st.selectbox("아티스트",names.artist.tolist(),format_func=lambda x:names.loc[names.artist.eq(x),"artist_name"].iloc[0])
    c1,c2=st.columns(2)
    x=c1.selectbox("가로축",pcs(songs),index=0,key="artist_x")
    y=c2.selectbox("세로축",pcs(songs),index=1,key="artist_y")
    chosen=songs[songs.artist.eq(selected)].copy()
    chosen["Global 스트리밍"]=chosen.global_streams_90d.map(lambda v:f"{v:,.0f}")
    fig=px.scatter(chosen,x=x,y=y,color="artist_group",hover_name="track_name",
        hover_data={"Global 스트리밍":True,"new_countries_8_90":True,x:":.2f",y:":.2f"},
        color_discrete_map=GROUP_COLORS,category_orders={"artist_group":["인기 상위","중간","인기 하위"]},
        labels={"artist_group":"인기 그룹","new_countries_8_90":"추가 국가"})
    fig.update_traces(marker=dict(size=12,line=dict(color="white",width=1)))
    st.plotly_chart(finish(fig,420),width="stretch")
    st.caption("점 하나가 곡 하나입니다. 산점도는 선택한 PC 두 개만, 아래 거리 비교는 선택된 PC 전체를 사용합니다.")
    labels={"hh":"인기–인기","hl":"인기–비인기","ll":"비인기–비인기"}
    long=dist.melt(id_vars=["artist","artist_name"],value_vars=list(labels),var_name="type",value_name="distance")
    long.type=long.type.map(labels)
    box=px.box(long,x="type",y="distance",points="all",hover_name="artist_name",
        category_orders={"type":list(labels.values())},labels={"type":"곡 조합","distance":"아티스트별 평균 음향 거리"})
    box.update_traces(marker_color=GREEN,line_color=DARK)
    st.plotly_chart(finish(box,355),width="stretch")
    direction="가까웠습니다" if result["estimate"]<0 else "멀었습니다"
    st.caption(f"인기–인기 거리는 인기–비인기보다 평균 {abs(result['estimate']):.2f}만큼 {direction} 95% bootstrap 구간 {result['ci_low']:.2f}~{result['ci_high']:.2f}, 아티스트 내 순열검정 p={result['p']:.3f}. 거리가 작을수록 소리가 비슷합니다.")
    with st.expander("분석 기준"):
        st.write("Global 차트에서 관측된 90일 스트리밍으로 아티스트 안의 순위를 매겼습니다. 매칭 곡 5곡 이상이며 상·하위 각 2곡 이상인 아티스트를 포함합니다. 미진입곡의 관측 스트리밍 0은 실제 전체 재생 수 0을 뜻하지 않습니다. 곡 쌍이 아니라 아티스트를 검정 단위로 사용했습니다.")

def global_tab(songs,summary):
    st.subheader("글로벌 인기곡은 같은 소리를 공유할까?")
    g=songs[songs.global_group.ne("Global 미진입")]
    groups=["하위 25%","25–50%","50–75%","상위 25%"]
    st.caption(f"Global 차트 진입 {len(g)}곡의 관측 스트리밍 순위로 4등분 · 미진입 {len(songs)-len(g)}곡은 별도")
    matrix=[[g.loc[g.global_group.eq(x),"z_"+f.replace(".","_")].mean() for x in groups] for f in FEATURES]
    heat=go.Figure(go.Heatmap(z=matrix,x=groups,y=list(FEATURES.values()),zmid=0,
        colorscale=[[0,LIGHT],[.5,"#F7F9F7"],[1,GOLD]],colorbar=dict(title="표준화<br>평균"),
        hovertemplate="%{x}<br>%{y}: %{z:.2f}<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    st.plotly_chart(finish(heat,470),width="stretch")
    st.caption("열은 Global 스트리밍 순위, 행은 음향 변수입니다. 그룹별 곡 수: "+" · ".join(f"{x} {sum(g.global_group.eq(x))}곡" for x in groups))
    c1,c2=st.columns(2)
    x=c1.selectbox("가로축",pcs(songs),index=0,key="global_x")
    y=c2.selectbox("세로축",pcs(songs),index=1,key="global_y")
    fig=px.scatter(songs,x=x,y=y,color="global_group",hover_name="track_name",
        hover_data={"artist_name":True,"global_streams_90d":":,.0f",x:":.2f",y:":.2f"},
        color_discrete_map=GLOBAL_COLORS,category_orders={"global_group":["Global 미진입"]+groups},
        labels={"global_group":"Global 성과","artist_name":"아티스트","global_streams_90d":"90일 Global 스트리밍"})
    fig.update_traces(marker=dict(size=7,opacity=.65))
    st.plotly_chart(finish(fig,430),width="stretch")
    r=summary["global_test"]
    st.caption(f"PC 산점도와 별개로, 전체 주성분에서 서로 다른 아티스트의 곡만 비교했습니다. 상위–상위 거리 {r['hh']:.2f}, 상위–하위 {r['hl']:.2f}, 차이 {r['delta']:+.2f}. 작을수록 비슷합니다. 두 그룹에 모두 속한 아티스트가 적어 그룹 차이의 통계 검정은 결론에 사용하지 않았습니다.")
    with st.expander("분석 기준"):
        st.write("인기는 Global 차트에서 실제 관측된 90일 누적 스트리밍입니다. 국가 진입 수는 인기 순위에 쓰지 않습니다. 동점은 곡 ID 순서로 나눴습니다. Global 미진입곡은 하위 25%가 아닙니다.")

def expansion_tab(songs,cv_full,forest_full,cv_single,forest_single,count_full,count_single,summary):
    st.subheader("음향 정보가 새 국가 진입을 설명할까?")
    sample=st.selectbox("분석 표본",["전체 곡","첫 주 1개국 차트 곡"])
    limited=sample!="전체 곡"
    cv=cv_single if limited else cv_full
    outcome=st.radio("결과",["새 국가 진입 여부","진입곡의 추가 국가 수"],horizontal=True)
    count_outcome=outcome=="진입곡의 추가 국가 수"
    forest=(count_single if limited else count_full) if count_outcome else (forest_single if limited else forest_full)
    subset=songs[songs.countries_first_7d.eq(1)] if limited else songs
    ci=summary["single_market_cv_delta_ci"] if limited else summary["cv_delta_ci"]
    positive=subset.loc[subset.new_countries_8_90.gt(0),"new_countries_8_90"]
    st.caption(f"8–90일 새 국가 진입 {len(positive)} / {len(subset)}곡 · 진입곡의 추가 국가 수 중앙값 {positive.median():.0f}개 · Global은 국가 수에서 제외")
    stage=st.radio("보정 수준",["배경 보정","첫 주 반응 추가"],horizontal=True)
    f=forest[forest.stage.eq(stage)].copy()
    label_map={"z_"+key.replace(".","_"):value for key,value in FEATURES.items()}
    f["label"]=f.feature.map(label_map).fillna(f.feature)
    valid=f.dropna(subset=["or","low","high"]).sort_values("or")
    if len(valid):
        fig=go.Figure(go.Scatter(x=valid["or"],y=valid.label,mode="markers",
            marker=dict(size=10,color=np.where(valid.q.lt(.05),GOLD,GREEN)),
            error_x=dict(type="data",symmetric=False,array=valid.high-valid["or"],arrayminus=valid["or"]-valid.low),
            customdata=np.stack([valid.q,valid.low,valid.high],axis=1),
            hovertemplate="%{y}<br>OR %{x:.2f}<br>95% 구간 %{customdata[1]:.2f}–%{customdata[2]:.2f}<br>q %{customdata[0]:.3f}<extra></extra>"))
        fig.add_vline(x=1,line_dash="dash",line_color="#888")
        fig.update_xaxes(title=("진입곡의 추가 국가 수 배율 (IRR)" if count_outcome else "새 국가 진입 오즈비 (OR)")+" · 음향 변수 1 표준편차 증가")
        st.plotly_chart(finish(fig,470),width="stretch")
        st.caption(f"점은 {'추가 국가 수 배율(IRR)' if count_outcome else '진입 오즈비(OR)'}, 가로선은 95% 구간입니다. 황금색은 11개 변수의 FDR 보정 q<0.05입니다. 유효한 모형 {len(valid)}/11개.")
        significant=valid.loc[valid.q.lt(.05)].sort_values("q")
        if len(significant):
            first=significant.iloc[0]
            st.caption(f"이 조건에서 가장 뚜렷한 관련성: {first.label} · 배율 {first['or']:.2f} (95% 구간 {first.low:.2f}–{first.high:.2f}, q={first.q:.3f}). 음향 특성이 결과의 원인이라는 뜻은 아닙니다.")
    else: st.warning("이 표본에서는 음향 변수 회귀가 수렴하지 않았습니다.")
    st.markdown("**새 국가 진입 여부 예측 성능**")
    fig=go.Figure()
    for col,label,color,symbol in [("roc_auc","ROC-AUC",GREEN,"circle"),("pr_auc","PR-AUC",GOLD,"diamond")]:
        fig.add_trace(go.Scatter(x=cv[col],y=cv.model,mode="markers",name=label,marker=dict(color=color,size=13,symbol=symbol),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="아티스트 분리 5-fold 교차검증 점수",range=[0,1])
    fig.update_yaxes(title="",autorange="reversed")
    st.plotly_chart(finish(fig,330),width="stretch")
    base=cv.set_index("model").loc["B · 배경+첫 주"]
    named=cv.set_index("model").loc["C · B+대표 음향"]
    pca=cv.set_index("model").loc["D · B+전체 음향 PCA"]
    st.caption(f"대표 음향 추가: ROC-AUC {named.roc_auc-base.roc_auc:+.3f} (95% 구간 {ci['representative']['low']:+.3f}~{ci['representative']['high']:+.3f}), PR-AUC {named.pr_auc-base.pr_auc:+.3f}. 전체 PCA 추가: ROC-AUC {pca.roc_auc-base.roc_auc:+.3f} (95% 구간 {ci['pca']['low']:+.3f}~{ci['pca']['high']:+.3f}), PR-AUC {pca.pr_auc-base.pr_auc:+.3f}. 같은 곡과 분할, 아티스트 단위 재표집을 사용했습니다.")
    with st.expander("모형과 한계"):
        st.write("진입 여부는 로지스틱 회귀 OR, 진입곡의 추가 국가 수는 진입한 곡만 대상으로 한 과산포 강건 포아송 평균 모형 IRR입니다. 후자는 0개국 곡에 대한 결과가 아닙니다. A=진입 연도·최초 시장, B=A+첫 7일 스트리밍·국가 수·활동일, C=B+대표 음향 11개, D=B+학습 폴드에서 새로 계산한 전체 음향 PCA입니다. 예측 성능은 진입 여부에 대해서만 계산했습니다. 첫 주 1개국 표본은 첫 주에 여러 국가로 확산된 곡을 제외한 비교입니다. 회귀 신뢰구간은 아티스트 군집을 보정하지 않은 일반 구간입니다. 아티스트의 이전 차트 성과와 레이블은 현재 앱 표본에 없어 보정하지 않았습니다. 관계는 인과효과를 뜻하지 않습니다.")

st.title("음향 특성과 글로벌 인기·확산")
st.caption("2017-01-01 ~ 2018-12-31 · Spotify Daily Charts × Music4All-Onion Essentia")
try: songs,loadings,dist,cv,forest,summary,variance,cv_single,forest_single,count_full,count_single=load()
except Exception as e:
    st.error(f"분석 파일을 읽을 수 없습니다: {e}")
    st.stop()
metrics=st.columns(5)
values=[len(songs),songs.artist.nunique(),1024,len(loadings),int(variance.loc[variance.cumulative.ge(.9),"pc"].iloc[0])]
for box,label,value in zip(metrics,["분석 곡","아티스트","원본 음향 열","PCA 사용 열","90% 보존 PC"],values):
    box.metric(label,f"{value:,}")
if "chart_tracks" in summary:
    st.caption(f"2017–2018 차트 곡 {summary['chart_tracks']:,}곡 중 음향 ID 매칭 {summary['matched_tracks']:,}곡 ({summary['matched_tracks']/summary['chart_tracks']:.1%}); 90일 관측·분석 조건 적용 후 {len(songs):,}곡")
pca_section(loadings,variance)
t1,t2,t3=st.tabs(["1. 아티스트 안의 인기곡","2. 글로벌 인기곡의 소리","3. 새 국가로의 확산"])
with t1: artist_tab(songs,dist,summary)
with t2: global_tab(songs,summary)
with t3: expansion_tab(songs,cv,forest,cv_single,forest_single,count_full,count_single,summary)
st.caption("차트·음향 데이터에 모두 매칭되고 90일 관측 조건을 만족한 곡만 포함합니다. 이 결과를 전체 차트 곡이나 최근 음악 전체로 일반화할 수 없습니다.")
