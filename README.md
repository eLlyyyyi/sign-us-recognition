# Sign-us Recognition

한국수어(KSL)와 미국수어(ASL) 영상의 손·포즈·얼굴 움직임으로 수어 글로스를 분류하는 팀 프로젝트입니다. 최종 후속 연구의 144차원 특징 처리·추론 코드와 기존 캡스톤 학습 코드를 공개합니다.

이 저장소는 포트폴리오용 **source-only 공개본**입니다. 학습에 사용한 원본 영상과 좌표 데이터, 모델 가중치, 개인 환경설정 및 API 키는 포함하지 않습니다.

## 최종 후속 연구 · KSL 및 ASL

프레임마다 61개 랜드마크에서 관절각 34개와 상대 XY 좌표 110개를 계산했습니다. 상체는 어깨 중심, 얼굴은 코, 손은 각 손목을 기준으로 삼고 상대좌표를 어깨 너비로 나눕니다. 유효한 어깨 너비가 없는 프레임은 영상의 중앙값을 쓰고, 영상 전체에서 유효한 너비가 없으면 각 fold의 학습 데이터에서 계산한 중앙값을 사용합니다.

언어별로 Dense → Conv1D 3계층 → BiLSTM → softmax 모델을 학습했습니다. 수어자 단위로 분리한 4개 fold 모델의 확률을 평균해, 학습에 참여하지 않은 수어자의 클립을 평가했습니다.

| 팀 평가 결과 | KSL | ASL |
| --- | ---: | ---: |
| 분류 글로스 | 182 | 103 |
| 테스트 수어자 / 클립 | 2명 / 1,820개 | 4명 / 461개 |
| 테스트 Top-1 정확도 | **97.91%** | **89.59%** |
| 테스트 Macro F1 | 0.9783 | 0.8902 |

수치는 최종 rel144 실험 로그의 클립 단위 글로스 분류 결과입니다. 학습에만 증강을 적용했고, 최종 테스트는 입력 원본의 4개 fold 예측을 평균했습니다.

팀장으로 특징 사양과 어깨 너비 예외 처리를 설계하고, 강건성 검토와 최종 모델의 데모 연동을 맡았습니다. 데모는 KSL 웹캠과 ASL 영상 업로드를 사용했습니다. 최종 학습·평가는 팀원이 실행했습니다.

## 저장소 구성

```text
src/
├── rel144/                   # 최종 KSL·ASL 공통 특징 처리와 앙상블 추론
│   ├── features.py
│   └── infer.py
├── asl/
│   ├── extract_keypoints.py  # 영상에서 랜드마크 시퀀스 추출
│   ├── train_final.py        # 캡스톤 10배 증강·사람 단위 4-fold 학습
│   ├── evaluate_ensemble.py  # 캡스톤 4-fold 앙상블 평가
│   └── experiments/          # 260차원 비교 실험 기록
└── ksl/
    ├── train.py              # 64차원 hybrid feature 기반 학습·튜닝
    └── realtime_demo.py      # 웹캠 기반 실시간 추론
```

캡스톤 보고치인 KSL 검증 정확도 90.47%와 ASL 4-fold 앙상블 테스트 정확도 82.86%는 위 후속 연구 표와 평가 방식이 다릅니다.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

저장소 루트에서 최종 모델의 단일 클립 추론을 실행할 수 있습니다.

```bash
python -m src.rel144.infer --model-dir artifacts/rel144/KSL --landmarks data/ksl_clip.npy
python -m src.rel144.infer --model-dir artifacts/rel144/ASL --landmarks data/asl_clip.npy
```

- `--model-dir`에 해당 언어의 `*_meta.json`, 메타데이터에 지정된 4개 `.h5` 파일과 클래스 순서를 담은 JSON 배열을 준비합니다. 클래스 파일이 메타데이터에서 `.pkl`로 지정된 경우 확장자를 `.json`으로 바꾼 이름을 사용합니다.
- `--landmarks`에 글로스 단위로 잘라낸 클립의 배열을 넣습니다. 지원하는 순서는 선택된 61개 XYZ 좌표(`T × 183`) 또는 양손 42개·포즈 33개·얼굴 22개 XYZ 좌표(`T × 291`)입니다. 얼굴 22개 점의 순서는 기존 [랜드마크 추출 코드](src/asl/extract_keypoints.py), 선택된 좌표의 순서는 [`features.py`](src/rel144/features.py)를 참고하세요.
- MediaPipe Holistic 결과를 직접 연결할 때는 `from_holistic`으로 프레임을 변환할 수 있습니다. CLI는 구간이 지정된 클립을 받아 상위 3개 글로스를 출력합니다.
- 기존 캡스톤 학습·평가 경로 설정은 `.env.example`을 참고하세요.

## Data and model policy

- `data/`와 `artifacts/`는 Git에서 제외됩니다.
- 원본 영상, 추출 좌표, 학습된 가중치는 재배포하지 않습니다.
- 데이터셋을 재현에 사용할 경우 각 원본 제공처의 이용 조건과 라이선스를 먼저 확인해야 합니다.
- 모델 가중치가 없어도 코드 구조를 통해 전처리, 특징 설계, 학습, 검증 및 추론 과정을 확인할 수 있습니다.

## Current limitation

최종 후속 연구의 공개 범위는 상대좌표 특징 처리·추론과 집계 결과입니다. 추론에는 별도로 확보한 모델 파일과 클립 입력이 필요합니다.

## Tech stack

Python · TensorFlow/Keras · MediaPipe · OpenCV · NumPy · scikit-learn · Optuna
