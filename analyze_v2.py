"""실제 매칭 표본에서 앱용 분석 결과를 한 번 계산한다.

실행: python analyze_v2.py
학습/평가 분리는 아티스트 단위이며 PCA는 학습 폴드에서만 적합한다.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.special import expit
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCE = ROOT.parent / "essentia_analysis_2017_2024.csv.gz"
SEED = 20261205
rng = np.random.default_rng(SEED)
FEATURE_LABELS = {
    "lowlevel.average_loudness": "평균 음량", "rhythm.danceability": "춤추기 좋은 리듬",
    "rhythm.bpm": "빠르기 (BPM)", "lowlevel.spectral_centroid.mean": "소리의 밝기",
    "lowlevel.spectral_entropy.mean": "스펙트럼 복잡성", "lowlevel.spectral_flux.mean": "소리 변화량",
    "lowlevel.spectral_rolloff.mean": "고음역 비중", "lowlevel.zerocrossingrate.mean": "영교차율",
    "rhythm.onset_rate": "소리 시작 빈도", "tonal.chords_changes_rate": "화음 변화 빈도",
    "tonal.tuning_diatonic_strength": "조성 강도",
}


def artist_groups(df):
    out = pd.Series("대상 밖", index=df.index)
    eligible = []
    for artist, g in df.groupby("artist"):
        if len(g) < 5:
            continue
        ordered = g.sort_values(["global_streams_90d", "spotify_id"])
        n = max(2, int(np.floor(.3 * len(g))))
        if n * 2 >= len(g):
            continue
        # Global 성과가 전부 0이면 곡 ID 순서로 나뉠 뿐 인기 순위가 아니다.
        if ordered.global_streams_90d.iloc[-n] <= ordered.global_streams_90d.iloc[n-1]:
            continue
        out.loc[ordered.index] = "중간"
        out.loc[ordered.index[:n]] = "인기 하위"
        out.loc[ordered.index[-n:]] = "인기 상위"
        eligible.append(artist)
    return out, eligible


def artist_distances(df, pc, artists):
    rows = []
    details = {}
    for artist in artists:
        g = df[df.artist.eq(artist)]
        ix = g.index.to_numpy()
        x = df.loc[ix, pc].to_numpy(float)
        D = squareform(pdist(x))
        labels = g["artist_group"].to_numpy()
        def means(lbl):
            hi = np.where(lbl == "인기 상위")[0]
            lo = np.where(lbl == "인기 하위")[0]
            return (D[np.ix_(hi,hi)][np.triu_indices(len(hi),1)].mean(),
                    D[np.ix_(hi,lo)].mean(),
                    D[np.ix_(lo,lo)][np.triu_indices(len(lo),1)].mean())
        hh, hl, ll = means(labels)
        rows.append({"artist":artist,"artist_name":g.artist_name.iloc[0],"hh":hh,"hl":hl,"ll":ll,
                     "n_songs":len(g)})
        details[artist]=(D, labels, means)
    out = pd.DataFrame(rows)
    observed = (out.hh-out.hl).mean()
    boot = np.array([(out.hh-out.hl).iloc[rng.integers(len(out),size=len(out))].mean() for _ in range(3000)])
    null=[]
    for _ in range(5000):
        deltas=[]
        for D, labels, means in details.values():
            h, m, _ = means(rng.permutation(labels))
            deltas.append(h-m)
        null.append(np.mean(deltas))
    return out, {"estimate":float(observed),"ci_low":float(np.quantile(boot,.025)),
                 "ci_high":float(np.quantile(boot,.975)),
                 "p":float((1+np.sum(np.array(null)<=observed))/(len(null)+1)),
                 "artists":len(out)}


def global_groups(df):
    group = pd.Series("Global 미진입", index=df.index)
    eligible = df[df.global_chart_entered.astype(str).str.lower().eq("true")].copy()
    # 동일 스트리밍 값은 곡 ID로 안정적으로 정렬하여 네 그룹의 크기를 비슷하게 맞춘다.
    ordered = eligible.sort_values(["global_streams_90d","spotify_id"])
    n=len(ordered)
    for i, idx in enumerate(np.array_split(ordered.index.to_numpy(),4)):
        group.loc[idx]=["하위 25%","25–50%","50–75%","상위 25%"][i]
    return group


def global_distance(df, pc):
    g=df[df.global_group.isin(["하위 25%","상위 25%"])]
    ix=g.index.to_numpy()
    x=df.loc[ix,pc].to_numpy(float)
    D=squareform(pdist(x))
    art=g.artist.to_numpy()
    lab=g.global_group.to_numpy()
    different=art[:,None]!=art[None,:]
    upper=np.triu(np.ones_like(D,dtype=bool),1)&different
    high=lab=="상위 25%"; low=lab=="하위 25%"
    def calc(lbl):
        hi=lbl=="상위 25%"; lo=lbl=="하위 25%"
        hh=D[upper&hi[:,None]&hi[None,:]].mean()
        hl=D[upper&((hi[:,None]&lo[None,:])|(lo[:,None]&hi[None,:]))].mean()
        ll=D[upper&lo[:,None]&lo[None,:]].mean()
        return hh,hl,ll
    hh,hl,ll=calc(lab)
    # 아티스트 구성에 따른 차이를 줄이기 위해 아티스트 안에서 라벨을 섞는다.
    null=[]
    ids=np.unique(art)
    for _ in range(2000):
        z=lab.copy()
        for a in ids:
            pos=np.where(art==a)[0]
            z[pos]=rng.permutation(z[pos])
        a,b,_=calc(z)
        null.append(a-b)
    obs=hh-hl
    return {"hh":float(hh),"hl":float(hl),"ll":float(ll),"delta":float(obs),
            "p":float((1+np.sum(np.array(null)<=obs))/(len(null)+1)),"n":len(g)}


def score_cv(df, raw, named, suffix=""):
    y=(df.new_countries_8_90>0).astype(int).to_numpy()
    # 같은 아티스트의 곡은 학습과 평가에 동시에 두지 않는다.
    splits=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(df,y,df.artist))
    output=[]
    for fold,(tr,te) in enumerate(splits,1):
        train,test=df.iloc[tr],df.iloc[te]
        cat=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
        a=cat.fit_transform(train[["chart_entry_year","first_observed_country"]].astype(str))
        b=cat.transform(test[["chart_entry_year","first_observed_country"]].astype(str))
        early_cols=["streams_first_7d","countries_first_7d","active_days_first_7d"]
        et=np.log1p(train[early_cols].to_numpy(float)); ev=np.log1p(test[early_cols].to_numpy(float))
        es=StandardScaler().fit(et); et,ev=es.transform(et),es.transform(ev)
        nt=train[named].to_numpy(float); nv=test[named].to_numpy(float)
        ni=SimpleImputer(strategy="median").fit(nt); nt,nv=ni.transform(nt),ni.transform(nv)
        ns=StandardScaler().fit(nt); nt,nv=ns.transform(nt),ns.transform(nv)
        # PCA 입력은 원본 830개 음향 열이다. 평가 폴드는 학습 변환만 적용한다.
        rt=raw.iloc[tr].to_numpy(float); rv=raw.iloc[te].to_numpy(float)
        imp=SimpleImputer(strategy="median").fit(rt); rt,rv=imp.transform(rt),imp.transform(rv)
        scale=StandardScaler().fit(rt); rt,rv=scale.transform(rt),scale.transform(rv)
        keep=scale.var_>0; rt,rv=rt[:,keep],rv[:,keep]
        pca=PCA(n_components=.90,svd_solver="full").fit(rt)
        pt,pv=pca.transform(rt),pca.transform(rv)
        ps=StandardScaler().fit(pt); pt,pv=ps.transform(pt),ps.transform(pv)
        matrices={
            "A · 배경":(a,b),
            "B · 배경+첫 주":(np.column_stack([a,et]),np.column_stack([b,ev])),
            "C · B+대표 음향":(np.column_stack([a,et,nt]),np.column_stack([b,ev,nv])),
            "D · B+전체 음향 PCA":(np.column_stack([a,et,pt]),np.column_stack([b,ev,pv])),
        }
        for name,(xt,xv) in matrices.items():
            model=LogisticRegression(C=1,max_iter=2000,solver="lbfgs").fit(xt,y[tr])
            pred=model.predict_proba(xv)[:,1]
            output.extend({"fold":fold,"model":name,"row":int(i),"actual":int(y[i]),"pred":float(p)}
                          for i,p in zip(te,pred))
        print(f"fold {fold}: train {len(tr)}, test {len(te)}, PCs {pca.n_components_}",flush=True)
    pred=pd.DataFrame(output)
    pred.to_csv(DATA/f"cv_predictions{suffix}_v2.csv.gz",index=False,compression="gzip")
    summary=[]
    for model,g in pred.groupby("model",sort=False):
        summary.append({"model":model,"roc_auc":roc_auc_score(g.actual,g.pred),
                        "pr_auc":average_precision_score(g.actual,g.pred),"n":len(g)})
    return pd.DataFrame(summary)


def cv_deltas(df, suffix=""):
    """같은 예측 곡을 아티스트 단위로 재표집한 성능 차이 구간."""
    pred=pd.read_csv(DATA/f"cv_predictions{suffix}_v2.csv.gz")
    table=pred.pivot(index="row",columns="model",values="pred")
    actual=pred[pred.model.eq("B · 배경+첫 주")].set_index("row").actual.loc[table.index].to_numpy()
    artists=df.artist.iloc[table.index].to_numpy()
    ids=np.unique(artists)
    groups={a:np.where(artists==a)[0] for a in ids}
    names=["B · 배경+첫 주","C · B+대표 음향","D · B+전체 음향 PCA"]
    scores=table[names].to_numpy()
    out={}
    for target,label in [(1,"representative"),(2,"pca")]:
        diffs=[]
        for _ in range(1000):
            chosen=rng.choice(ids,size=len(ids),replace=True)
            ix=np.concatenate([groups[a] for a in chosen])
            if len(np.unique(actual[ix]))<2: continue
            diffs.append(roc_auc_score(actual[ix],scores[ix,target])-roc_auc_score(actual[ix],scores[ix,0]))
        out[label]={"low":float(np.quantile(diffs,.025)),"high":float(np.quantile(diffs,.975))}
    return out


def forest(df,named):
    rows=[]; y=(df.new_countries_8_90>0).astype(int).to_numpy()
    base=pd.get_dummies(df[["chart_entry_year","first_observed_country"]].astype(str),drop_first=True,dtype=float)
    early=np.log1p(df[["streams_first_7d","countries_first_7d","active_days_first_7d"]].astype(float))
    early=early.loc[:,early.std().gt(1e-10)]
    early=(early-early.mean())/early.std()
    for stage,control in [("배경 보정",base),("첫 주 반응 추가",pd.concat([base,early],axis=1))]:
        for feature in named:
            x=pd.concat([control,df[[feature]].reset_index(drop=True)],axis=1)
            x=sm.add_constant(x,has_constant="add")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    fit=sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=200)
                beta=float(fit.params[feature]); se=float(fit.bse[feature])
                rows.append({"stage":stage,"feature":feature,"or":float(np.exp(beta)),
                             "low":float(np.exp(beta-1.96*se)),"high":float(np.exp(beta+1.96*se)),
                             "p":float(fit.pvalues[feature]),"error":""})
            except Exception as e:
                rows.append({"stage":stage,"feature":feature,"or":np.nan,"low":np.nan,
                             "high":np.nan,"p":np.nan,"error":str(e)[:120]})
    out=pd.DataFrame(rows)
    for stage,g in out.groupby("stage"):
        ix=g.index[g.p.notna()]; p=out.loc[ix,"p"].to_numpy()
        order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum.accumulate((p[order]*len(p)/(np.arange(len(p))+1))[::-1])[::-1]
        out.loc[ix,"q"]=np.minimum(q,1)
    return out


def count_forest(df,named):
    """이미 새 국가에 진입한 곡의 추가 국가 수: 과산포 강건 Poisson 평균 모형.

    이 모형은 0곡을 제외한 조건부 평균의 관련성을 표시한다.
    """
    df=df.loc[df.new_countries_8_90.gt(0)].reset_index(drop=True)
    y=df.new_countries_8_90.to_numpy(float)
    top=df.first_observed_country.value_counts().head(5).index
    market=df.first_observed_country.where(df.first_observed_country.isin(top),"기타")
    base=pd.get_dummies(pd.DataFrame({"year":df.chart_entry_year.astype(str),"market":market}),drop_first=True,dtype=float)
    early=np.log1p(df[["streams_first_7d","countries_first_7d","active_days_first_7d"]].astype(float))
    early=early.loc[:,early.std().gt(1e-10)]
    early=(early-early.mean())/early.std()
    rows=[]
    for stage,control in [("배경 보정",base),("첫 주 반응 추가",pd.concat([base,early],axis=1))]:
        for feature in named:
            x=sm.add_constant(pd.concat([control,df[[feature]]],axis=1),has_constant="add")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",RuntimeWarning)
                    fit=sm.GLM(y,x,family=sm.families.Poisson()).fit(cov_type="HC3",maxiter=200)
                beta=float(fit.params[feature]); se=float(fit.bse[feature])
                rows.append({"stage":stage,"feature":feature,"or":float(np.exp(beta)),
                             "low":float(np.exp(beta-1.96*se)),"high":float(np.exp(beta+1.96*se)),
                             "p":float(fit.pvalues[feature]),"error":""})
            except Exception as e:
                rows.append({"stage":stage,"feature":feature,"or":np.nan,"low":np.nan,
                             "high":np.nan,"p":np.nan,"error":str(e)[:120]})
    out=pd.DataFrame(rows)
    for stage,g in out.groupby("stage"):
        ix=g.index[g.p.notna()]; p=out.loc[ix,"p"].to_numpy()
        order=np.argsort(p); q=np.empty(len(p))
        q[order]=np.minimum.accumulate((p[order]*len(p)/(np.arange(len(p))+1))[::-1])[::-1]
        out.loc[ix,"q"]=np.minimum(q,1)
    return out


def main():
    df=pd.read_csv(DATA/"songs_v2.csv.gz")
    loads=pd.read_csv(DATA/"loadings_v2.csv.gz")
    pc=[c for c in df if c.startswith("PC") and c[2:].isdigit()]
    pc.sort(key=lambda v:int(v[2:]))
    named=["z_"+f.replace(".","_") for f in FEATURE_LABELS]
    assert df.spotify_id.is_unique and len(df)==1037 and len(loads)==830 and len(pc)==108
    assert df.chart_entry_date.between("2017-01-01","2018-12-31").all()
    df["artist_group"],artists=artist_groups(df)
    df["global_group"]=global_groups(df)
    artist,artist_result=artist_distances(df,pc,artists)
    artist.to_csv(DATA/"artist_dist_v2.csv",index=False)
    global_result=global_distance(df,pc)
    df.to_csv(DATA/"songs_v2.csv.gz",index=False,compression="gzip")
    raw=pd.read_csv(SOURCE,usecols=["spotify_id"]+loads.feature.tolist())
    assert raw.spotify_id.is_unique
    raw=df[["spotify_id"]].merge(raw,on="spotify_id",how="left",validate="one_to_one")
    assert raw[loads.feature].notna().any(axis=1).all()
    raw=raw[loads.feature].replace([np.inf,-np.inf],np.nan)
    raw.to_parquet(DATA/"raw_audio_v2.parquet",index=False)
    cv=score_cv(df,raw,named)
    cv.to_csv(DATA/"cv_results_v2.csv",index=False)
    deltas=cv_deltas(df)
    fr=forest(df,named); fr.to_csv(DATA/"forest_v2.csv",index=False)
    single=df.countries_first_7d.eq(1)
    sub_df=df.loc[single].reset_index(drop=True)
    sub_raw=raw.loc[single].reset_index(drop=True)
    sub_cv=score_cv(sub_df,sub_raw,named,"_single_market")
    sub_cv.to_csv(DATA/"cv_results_single_v2.csv",index=False)
    sub_deltas=cv_deltas(sub_df,"_single_market")
    sub_forest=forest(sub_df,named)
    sub_forest.to_csv(DATA/"forest_single_v2.csv",index=False)
    count_forest(df,named).to_csv(DATA/"count_forest_v2.csv",index=False)
    count_forest(sub_df,named).to_csv(DATA/"count_forest_single_v2.csv",index=False)
    info={"n":len(df),"artists":df.artist.nunique(),"artist_test":artist_result,
          "global_test":global_result,"global_entered":int(df.global_chart_entered.sum()),
          "expanded":int(df.expanded.sum()),"raw_features":len(loads),
          "cv":cv.to_dict(orient="records"),"forest_errors":fr.error.ne("").sum(),
          "raw_missing_cells":int(raw.isna().sum().sum()),"cv_delta_ci":deltas,
          "single_market_n":len(sub_df),"single_market_expanded":int(sub_df.expanded.sum()),
          "single_market_cv_delta_ci":sub_deltas,"single_market_forest_errors":int(sub_forest.error.ne("").sum())}
    match_file=ROOT.parent/"match_rate_by_first_entry_year_2017_2024.csv"
    if match_file.exists():
        match=pd.read_csv(match_file)
        match=match[match.first_entry_year.isin([2017,2018])]
        info["chart_tracks"]=int(match.chart_tracks.sum())
        info["matched_tracks"]=int(match.matched_tracks.sum())
    encode=lambda value: value.item() if isinstance(value,np.generic) else str(value)
    (DATA/"summary_v2.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,default=encode),encoding="utf-8")
    print(json.dumps(info,ensure_ascii=False,indent=2,default=encode),flush=True)


if __name__=="__main__": main()
