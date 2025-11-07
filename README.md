# Hand Gesture Recognition (MediaPipe + LSTM)

간단한 손 동작 인식 예제 프로젝트입니다. MediaPipe로 손 랜드마크를 추출하고, 각 관절 사이의 각도를 특징으로 하여 LSTM 모델로 시퀀스 기반 동작(come / away / spin)을 분류합니다.

---

## 목차
- 개요
- 요구사항
- 설치
- 데이터 수집 (create_dataset.py)
- 추론 (inference.py)
- 파일 설명
- 데이터 형식
- 모델 준비
- 사용 팁 & 문제 해결

---

## 개요
이 저장소에는 실시간 웹캠으로부터 손 랜드마크를 추출해 시퀀스 형태의 특징(관절 좌표 + 각도)을 만들고, 학습된 LSTM 모델로 손 동작을 인식하는 예제가 포함되어 있습니다.

동작 레이블:
- come
- away
- spin

시퀀스 길이:
- seq_length = 30 (프레임 단위)

---

## 요구사항
- Python 3.8+
- pip
- 웹캠 접근 권한

필요한 파이썬 패키지 예:
- opencv-python
- mediapipe
- numpy
- tensorflow (또는 tensorflow-cpu)

설치 예:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install opencv-python mediapipe numpy tensorflow
```

원한다면 requirements.txt 파일을 만들어 다음을 넣고:
```
opencv-python
mediapipe
numpy
tensorflow
```
그리고 `pip install -r requirements.txt`로 설치하세요.

---

## 설치
1. 레포지토리 클론 또는 파일 복사
2. 의존성 설치 (위 참조)
3. 웹캠이 연결되어 있는지 확인

---

## 데이터 수집 (create_dataset.py)
목적: 각 동작에 대해 일정 시간 동안 손 랜드마크와 관절 각도 정보를 수집하여 .npy 파일로 저장합니다.

사용법:
```bash
python create_dataset.py
```

동작별로 순서대로 화면에 안내가 나옵니다. 각 동작에 대해 `secs_for_action` (기본 30초) 동안 데이터가 수집됩니다. 생성된 파일:
- dataset/raw_{action}_{timestamp}.npy  # 각 프레임(관절+각도) 단위의 원시 데이터
- dataset/seq_{action}_{timestamp}.npy  # seq_length(30) 길이의 시퀀스 데이터들

수집 시 유의사항:
- 충분히 다양한 자세/거리/조명에서 수집하면 좋습니다.
- 손이 화면에서 사라지거나 가려지지 않도록 주의하세요.
- actions 리스트를 바꾸면 새로운 레이블을 수집할 수 있습니다.

---

## 추론 (inference.py)
목적: 실시간 웹캠 피드를 받아 MediaPipe로 랜드마크 추출, 시퀀스 누적 후 학습된 LSTM 모델로 동작 예측 후 화면에 표시합니다.

사용법:
1. 학습된 모델 파일(`lstm_hand_model.h5`)을 프로젝트 루트에 위치시킵니다.
2. 실행:
```bash
python inference.py
```

동작 원리:
- 프레임에서 랜드마크 추출 → 각도 계산 → seq에 추가
- 마지막 30프레임을 모델 입력으로 예측
- 연속으로 같은 예측이 3번 나오면 화면에 해당 액션 표시

옵션/조정:
- actions, seq_length 값을 스크립트 상단에서 일치시켜야 합니다.
- confidence 임계값(현재 0.9)은 필요에 따라 낮출 수 있습니다.

종료: 창 활성화 상태에서 `q` 키를 눌러 종료합니다.

---

## 파일 설명
- create_dataset.py : 웹캠으로부터 데이터(랜드마크+각도) 수집 스크립트
- inference.py : 학습된 LSTM 모델을 사용한 실시간 추론 스크립트
- dataset/ : create_dataset.py 실행 시 생성되는 데이터 파일(.npy)
- lstm_hand_model.h5 : 학습된 모델(레포에 포함되어 있지 않으면 직접 학습 필요)

---

## 데이터 형식
각 프레임별로 저장되는 벡터 구조는 다음과 같습니다:
- joint.flatten(): 21개 랜드마크 × 4 (x, y, z, visibility) = 84개의 값
- angle: 15개의 각도값
- (create_dataset.py에서는 angle에 레이블 idx를 추가해 저장)
따라서 프레임당 배열 길이는 84 + 15 (+ 1 label in raw saved angle_label 경우) 입니다.
시퀀스 데이터는 seq_length × frame_vector 길이를 갖습니다.

---

## 모델 준비 (학습 참고)
이 저장소에는 학습 스크립트가 포함되어 있지 않습니다. 일반적인 학습 과정:
1. dataset/seq_{action}_{timestamp}.npy 파일들을 불러와서 합칩니다.
2. X: 시퀀스 배열 (samples, seq_length, features)
3. y: 원-핫 또는 정수 라벨
4. LSTM 기반 모델 구성 (예: 여러 LSTM 레이어 + Dense 출력)
5. 모델 학습 → `model.save('lstm_hand_model.h5')`
6. inference.py와 동일한 feature 순서/정규화 사용을 권장합니다.

간단한 예시(의사 코드):
```python
# 불러오기
# X = np.vstack([...])  # seq 파일들
# y = ...               # 각각의 레이블 생성
# 모델 구성 및 학습 (TensorFlow / Keras)
```

---

## 사용 팁 & 문제 해결
- 카메라 인덱스가 0이 아닐 경우 cv2.VideoCapture(장치번호)를 조정하세요.
- MediaPipe 신뢰도 설정(min_detection_confidence, min_tracking_confidence)을 조절하면 감지 안정성이 변합니다.
- 모델 예측이 불안정하면 더 많은 데이터(여러 사용자/다양한 조명)로 재수집 후 재학습하세요.
- TensorFlow GPU 사용 시 호환되는 버전과 드라이버를 확인하세요.
- macOS M1/ARM 환경에서는 TensorFlow 설치 방법이 다를 수 있습니다.
