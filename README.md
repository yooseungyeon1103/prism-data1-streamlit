# Data 1 Streamlit 앱 (2017–2018)

이 폴더는 기존 Streamlit 앱을 개정한 버전입니다. 바로 이전 버전은 `../streamlit_data1_v1_2026-12-05/`에 보관했습니다. R Shiny 원본은 `../shiny_app/releases/shiny_2026-12-05/`에 있습니다.

## 앱 실행

```powershell
cd outputs/audio_feature_analysis/streamlit_data1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

앱은 `data/`의 사전 계산 파일만 읽으므로 원본 11GB 차트 파일을 앱 실행 시 다시 읽지 않습니다. GitHub와 Streamlit Community Cloud에는 `app.py`, `requirements.txt`, `data/`의 앱 전용 파일만 올리면 됩니다. `raw_audio_v2.parquet`와 `cv_predictions_v2.csv.gz`는 분석 재현 및 검증용이며 앱 배포에는 필요하지 않습니다.

## 분석 결과를 다시 계산할 때

R에서 `export_v2.R`을 실행해 기존 RDS의 전체 PCA 점수와 loading을 내보냅니다. 그다음 `python analyze_v2.py`와 `python export_global_v2.py`를 실행합니다. 분석 스크립트에는 `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `pyarrow`가 필요합니다. 기존 차트–음향 매칭 및 90일 표본은 그대로 사용하고, 원본 음향 830개 열은 교차검증의 학습 폴드에서 다시 표준화하고 PCA를 적합합니다.

## 분석 기준과 한계

- 2017–2018 최초 차트 진입 곡 중 차트·음향 매칭과 90일 관측 조건을 만족한 1,037곡을 분석합니다.
- 원본 음향 열은 1,024개이며 현재 표본에서 유효한 열은 830개입니다. 전체 표본 PCA에서 90% 설명 분산은 108개 PC입니다. 교차검증에서는 학습 폴드에 맞춰 PC 수가 달라질 수 있습니다.
- PCA 구성 그래프의 비율은 각 변수의 loading 제곱을 소리 특성 종류별로 합한 값입니다. 종류별 변수 개수가 달라서 구성 비율이 크다는 것만으로 해당 소리가 중요하거나 인기에 영향을 준다고 해석하지 않습니다.
- Global 차트 진입곡 257곡에서는 11개 대표 음향 변수와 90일 차트 스트리밍의 관계를 각각 회귀분석했습니다. 연도와 최초 진입 시장을 고려하고, 11개 검정의 q값은 BH 방식으로 보정했습니다. `rhythm.onset_rate`는 곡의 빠르기(BPM)가 아니라 새 소리·박자 시작 빈도입니다.
- Global 인기 지표는 90일 Global 차트의 관측 누적 스트리밍입니다. Global 미진입은 실제 전체 스트리밍 0을 뜻하지 않습니다.
- 새 국가 진입은 최초 차트 진입 뒤 8–90일에 처음 들어간 국가 차트를 뜻하며 Global 차트는 국가에서 제외합니다.
- 세 번째 탭에서 첫 7일에 1개국 차트에만 있었던 곡 495개를 별도로 선택할 수 있습니다. 이 표본에서 이후 새 국가에 진입한 곡은 63개입니다.
- 진입곡의 추가 국가 수는 0개국 곡을 제외한 과산포 강건 포아송 평균 모형으로 보조 분석합니다. 이때 그래프의 배율은 IRR이며 진입 여부의 OR과 구분합니다.
- 현재 앱 표본에는 아티스트의 진입 이전 차트 성과와 레이블이 없어 해당 변수를 보정하지 않습니다. 로지스틱 회귀의 일반 신뢰구간은 아티스트 군집을 보정하지 않았습니다. 그룹별 분석과 예측 성능은 관계를 보여주며 인과효과를 뜻하지 않습니다.
