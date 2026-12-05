"""Global 차트 인기와 대표 음향 변수 11개의 관계를 실제 표본에서 계산한다."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
FEATURES={
    "lowlevel.average_loudness":"평균 음량", "rhythm.danceability":"춤추기 좋은 리듬",
    "rhythm.bpm":"빠르기 (BPM)", "lowlevel.spectral_centroid.mean":"소리의 밝기",
    "lowlevel.spectral_entropy.mean":"스펙트럼 복잡성", "lowlevel.spectral_flux.mean":"소리 변화량",
    "lowlevel.spectral_rolloff.mean":"고음역 비중", "lowlevel.zerocrossingrate.mean":"영교차율",
    "rhythm.onset_rate":"소리 시작 빈도", "tonal.chords_changes_rate":"화음 변화 빈도",
    "tonal.tuning_diatonic_strength":"조성 강도",
}

def main():
    d=pd.read_csv(DATA/"songs_v2.csv.gz")
    global_songs=d.loc[d.global_chart_entered.astype(str).str.lower().eq("true")].copy()
    assert len(global_songs)==257 and global_songs.spotify_id.is_unique
    global_songs["log_streams"]=np.log1p(global_songs.global_streams_90d)
    global_songs["year"]=global_songs.chart_entry_year.astype(str)
    global_songs["market"]=global_songs.first_observed_country.astype(str)
    rows=[]
    models={}
    for original,label in FEATURES.items():
        feature="z_"+original.replace(".","_")
        fit=smf.ols(f"log_streams ~ {feature} + C(year) + C(market)",data=global_songs).fit()
        beta=float(fit.params[feature]); ci=fit.conf_int().loc[feature]
        rows.append({"feature":original,"label":label,"beta":beta,"low_beta":float(ci.iloc[0]),
                     "high_beta":float(ci.iloc[1]),"percent":100*np.expm1(beta),
                     "low_percent":100*np.expm1(ci.iloc[0]),"high_percent":100*np.expm1(ci.iloc[1]),
                     "p":float(fit.pvalues[feature]),"n":int(fit.nobs)})
        models[original]=fit
    results=pd.DataFrame(rows)
    results["q"]=multipletests(results.p,method="fdr_bh")[1]
    results.to_csv(DATA/"global_feature_results_v2.csv",index=False)

    original="rhythm.onset_rate"
    feature="z_"+original.replace(".","_")
    values=np.linspace(*global_songs[feature].quantile([.05,.95]).to_numpy(),80)
    fit=models[original]
    beta=float(fit.params[feature]); se=float(fit.bse[feature])
    # x=0(표본 평균 수준)과 비교한 상대적 변화다. 절대 스트리밍 평균으로 해석하지 않는다.
    effect=pd.DataFrame({"x":values,"relative":100*np.expm1(beta*values),
                         "low":100*np.expm1(beta*values-1.96*se*np.abs(values)),
                         "high":100*np.expm1(beta*values+1.96*se*np.abs(values))})
    effect.to_csv(DATA/"global_onset_effect_v2.csv",index=False)
    print(results[["label","percent","low_percent","high_percent","q"]].sort_values("q").to_string(index=False))
    print("n",len(global_songs),"relative reference: onset z=0")

if __name__=="__main__": main()
