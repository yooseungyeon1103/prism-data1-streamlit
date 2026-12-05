# Data 1 Streamlit 앱

현재 R Shiny Data 1의 세 분석 화면을 팀원 공유용으로 옮긴 별도 앱입니다. R Shiny 원본은 `../shiny_app/releases/shiny_2026-12-05/`에 보관했습니다.

## 로컬 실행

```powershell
cd outputs/audio_feature_analysis/streamlit_data1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 링크로 공유하기

이 폴더의 `app.py`, `requirements.txt`, 데이터 파일을 GitHub 저장소에 올린 뒤 Streamlit Community Cloud에서 앱 파일을 `app.py`로 지정해 배포합니다. GitHub 업로드 화면에서 파일을 한꺼번에 선택하여 데이터 파일이 저장소 최상위에 놓여도 앱이 읽습니다. 공유할 때는 배포된 URL을 팀원에게 전달합니다. `127.0.0.1` 주소는 실행한 컴퓨터에서만 열립니다.

`data/`는 R Shiny에서 실제 사용한 2017–2018년 분석 결과를 내보낸 파일입니다. 원본 데이터나 분석 결과를 갱신한 경우 Windows의 R 4.6.1에서 `Rscript export_data.R`을 실행해 다시 만듭니다. 앱 실행 중에는 PCA와 회귀를 재계산하지 않습니다.
