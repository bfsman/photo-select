# Wedding Smart Select — AI photo selection MVP

Python · Streamlit · OpenCV · pretrained YuNet · NumPy · Pandas

This project ranks photo candidates using manually designed sharpness, exposure, contrast and face-presence/relative-size scores. It does **not** infer beauty, eyes closed, emotion, relationships or artistic quality. The **atmosphere** scoring mode is a quality-weighting preset, not an emotion recognition model.

## Deploy on Streamlit Community Cloud
- Go to https://share.streamlit.io → Create app → Yup, I have an app.
- Repository: `bfsman/photo-select`
- Branch: `main`
- Main file path: `app.py`
- **Advanced settings: Python 3.11** (important for pinned dependencies).
- Click Deploy, then test the generated .streamlit.app URL with 2–5 non-sensitive, personally owned images.

No model binary is committed. On first analysis, the app downloads the official MIT-licensed OpenCV Zoo YuNet 2023mar model to a temporary file and verifies its SHA-256 digest. Internet connectivity is needed for the initial download.

## Safety and limitations
- This is a proof-of-concept, not a production photo processing service. Up to 500 candidate photos (2 GiB total, unique filenames). Reference photos remain limited to 50 (100 MiB total). Available RAM and hosting limits may reduce the practical size.
- Uploading photos sends them to the Streamlit backend for analysis. Don't upload other people's photos without permission.
- The app itself doesn't write uploaded images to a database or disk. Cloud hosting privacy, uptime, authentication and data handling must be evaluated before collecting real customer data.
- Face-count matching previously measured on a limited synthetic dataset (Haar 7/19, YuNet 17/19) does not imply performance on arbitrary real wedding photos.
- AI-assisted software development was used; the developer performed design decisions, debugging, model integration and local checks.


## 인스타 감성 모드 (실험 기능)

1. 선별 목적에서 **인스타 감성**을 선택합니다. 화이트톤 청순, 필름·빈티지, 호텔 웨딩, 자연광 야외, 시네마틱, 흑백 화보 중 하나를 고르면 참고 사진 없이 바로 추천합니다. 색감과 명암, 화면 배치를 이용한 규칙이며 실제 장소를 인식하거나 사진을 보정하지 않습니다. 직접 취향을 지정하려면 **내 참고 사진**을 선택하고 학습에 사용 가능한 참고 사진을 1~50장(합계 100MB 이하) 올립니다. 후보와 별도로 받습니다.
2. 원하면 스타일 프로필을 JSON으로 저장합니다. 다음 실행 시 참고 사진 대신 업로드합니다. 원본과 파일명은 포함하지 않지만 구도와 얼굴 위치 요약이 포함되므로 비공개로 보관하세요.
3. 후보 사진을 올리고 추천 수와 중복 제외 강도를 지정합니다. 비슷한 컷이 많이 남으면 강하게, 별개 장면까지 묶이면 약하게 바꾸세요. 대표 컷 아래에서 제외 후보를 확인할 수 있습니다.
4. ZIP에는 추천 원본과 전체 결과 CSV가 포함됩니다. representative 열은 같은 그룹에서 채택한 대표 파일명입니다. 그룹 수가 부족하면 요청량을 채우지 않습니다.

인스타그램 수집이나 사전 학습 데이터는 포함하지 않습니다. 사용자가 제공한 예시를 저장하는 최근접 이웃 방식입니다. Lab 색 분포, 명암 배치, 화면비, 윤곽 강도, 최대 두 얼굴 위치와 크기를 사용합니다. 가장 가까운 예시의 유사도와 최대 3개 이웃 평균을 7 대 3으로 합산합니다. 최종 점수는 스타일 80%, 기존 분위기 모드 품질 20%입니다. 높은 점수 순서로 이미 고른 대표들과 명암·윤곽·얼굴 배치를 비교합니다. 큰 크롭, 시점 변화, 유사 배경은 오판할 수 있습니다. 실제 웨딩 데이터에 대한 검증은 아직 필요합니다.

로컬 실행은 Python 3.11에서 `pip install -r requirements.txt` 후 `streamlit run app.py`, 단위 검사는 `python -m unittest test_insta`로 진행합니다.

## 감성 비율로 앨범 구성하기

개발 브랜치에서 requirements.txt를 다시 설치하고 app.py와 함께 mixer/index.html을 배포합니다. 인스타 감성 → 비율 조절에서 추천 조합, 골고루, 야외 중심, 영화처럼 중 하나를 선택하거나 6개 막대를 직접 움직이세요. 자물쇠를 누르면 해당 비율이 고정됩니다. 조합 버튼은 고정을 초기화합니다.

- 추천 조합 50장은 화이트톤 청순 20장, 필름·빈티지 15장, 시네마틱 10장, 흑백 화보 5장입니다. 장수는 정수 부분을 먼저 채운 뒤 소수점이 큰 순서대로 남은 장수를 더합니다.
- 비율 모드는 서로 유사한 사진이 연쇄적으로 이어지면 하나로 묶습니다. 서로 다른 그룹이 모자라면 그룹 수에 맞춰 재배분합니다. 과도하게 묶이면 제외 강도를 낮춰보세요.
- 그룹마다 감성별 최고점 원본을 구하고, 전체 점수 합이 최대가 되도록 그룹을 감성별 자리에 배정합니다. 단일 감성 모드와 달리 그룹 간 배정까지 고려합니다. 비율은 선별 목표이며 실제 장면의 종류를 보장하지 않습니다. CSV의 preset 열에서 배정 감성을 확인할 수 있습니다.
