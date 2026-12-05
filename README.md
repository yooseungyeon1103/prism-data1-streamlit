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

R에서 `export_v2.R`을 실행해 기존 RDS의 전체 PCA 점수와 loading을 내보냅니다. 그다음 `python analyze_v2.py`를 실행합니다. 분석 스크립트에는 `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `pyarrow`가 필요합니다. 기존 차트–음향 매칭 및 90일 표본은 그대로 사용하고, 원본 음향 830개 열은 교차검증의 학습 폴드에서 다시 표준화하고 PCA를 적합합니다.

## 분석 기준과 한계

- 2017–2018 최초 차트 진입 곡 중 차트·음향 매칭과 90일 관측 조건을 만족한 1,037곡을 분석합니다.
- 원본 음향 열은 1,024개이며 현재 표본에서 유효한 열은 830개입니다. 전체 표본 PCA에서 90% 설명 분산은 108개 PC입니다. 교차검증에서는 학습 폴드에 맞춰 PC 수가 달라질 수 있습니다.
- Global 인기 지표는 90일 Global 차트의 관측 누적 스트리밍입니다. Global 미진입은 실제 전체 스트리밍 0을 뜻하지 않습니다.
- 새 국가 진입은 최초 차트 진입 뒤 8–90일에 처음 들어간 국가 차트를 뜻하며 Global 차트는 국가에서 제외합니다.
- 세 번째 탭에서 첫 7일에 1개국 차트에만 있었던 곡 495개를 별도로 선택할 수 있습니다. 이 표본에서 이후 새 국가에 진입한 곡은 63개입니다.
- 진입곡의 추가 국가 수는 0개국 곡을 제외한 과산포 강건 포아송 평균 모형으로 보조 분석합니다. 이때 그래프의 배율은 IRR이며 진입 여부의 OR과 구분합니다.
- 현재 앱 표본에는 아티스트의 진입 이전 차트 성과와 레이블이 없어 해당 변수를 보정하지 않습니다. 로지스틱 회귀의 일반 신뢰구간은 아티스트 군집을 보정하지 않았습니다. 그룹별 분석과 예측 성능은 관계를 보여주며 인과효과를 뜻하지 않습니다.
