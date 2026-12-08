<a id="top"></a>

# AI프로그래밍 기말 코딩테스트 코드 백과사전 (13~24강)

> 중간고사 버전(1~14강)은 [MIDTERM.md](MIDTERM.md), 실습 노트북(L14~L24)을 그대로 옮긴 실습별 원본 코드는 [LABS.md](LABS.md)에 있습니다.

> 교수님 노트북(L14~L24)과 교안(Lab3, Lab4) 코드를 **단계별로 정리하고, 문제 조건에 맞춰 바꾸는 자리를 `# ◀`로 표시**했습니다. 데이터 종류(이미지, 텍스트, 시계열, 표)와 과제(이진 분류, 다중 분류, 회귀)를 정하고 각 단계 코드를 이어 붙이면 됩니다. 이 문서를 만든 환경에는 TensorFlow가 없어 **파이썬 문법 검사만** 했습니다. 처음 쓰는 코드는 `epochs=1`로 한 번 돌려 확인하세요.

## 사용법

- `Ctrl+F`(Mac은 `Cmd+F`)로 **키워드**(예: `Drive`, `윈도우`, `pad_sequences`, `Conv2D`, `LSTM`, `Transformer`, `혼동행렬`, `inverse_transform`)를 검색합니다. 검색창에서 `Enter` 다음 결과, `Shift+Enter` 이전 결과.
- 코드 블록 오른쪽 위의 **복사 버튼**으로 복사합니다.
- 변수 이름은 문서 전체에서 통일했습니다: `df`, `X`, `y`, `X_train`, `X_val`, `X_test`, `y_train`, `y_val`, `y_test`, `model`, `history`
- 모델 코드는 **교수님 노트북 코드 그대로**이고, 문제 조건에 맞춰 바꾸는 자리에 `# ◀` 주석이 있습니다.
- 처음부터 끝까지 한 번에 돌아가는 코드는 [9. 유형별 완성 템플릿](#9-유형별-완성-템플릿-교수님-노트북-흐름-그대로)에 있습니다. 유형에 맞는 템플릿을 붙여 넣고 `◀` 자리만 고칩니다.
- 문제에 실습 이름이 그대로 나오면(예: "L19_01처럼") [LABS.md](LABS.md)에서 그 실습 원본 코드를 찾습니다.

**문제 푸는 순서**

1. 데이터 종류와 과제 판단 → [4-1 라벨, 출력층, loss 짝](#4-1-라벨-출력층-loss-짝-가장-중요)
2. import → [0](#0-기본-import-세트)
3. 불러오기 → [1](#1-데이터-불러오기)
4. 나누기 → [3](#3-데이터-분할)
5. 전처리 → [4](#4-전처리-데이터-종류별)
6. 모델 → [5](#5-모델-구성-교수님-노트북-코드--바꾸는-자리)
7. 컴파일, 학습 → [6](#6-컴파일-콜백-학습)
8. 평가, 그래프 → [7](#7-평가-예측), [8](#8-시각화)

**Colab 단축키**

| 동작 | 단축키 |
|---|---|
| 셀 실행 후 다음 셀로 | `Shift + Enter` |
| 아래에 코드 셀 추가 | `Ctrl + M`, `B` |
| 셀 삭제 | `Ctrl + M`, `D` |
| 선택 줄 주석 처리/해제 | `Ctrl + /` |
| 실행 중단 | `Ctrl + M`, `I` |
| 함수 도움말 | 함수 이름 뒤에 `?` 실행 (예: `layers.LSTM?`) |
| GPU 켜기 | 런타임 → 런타임 유형 변경 → T4 GPU |

## 목차

- **[0. 기본 import 세트](#0-기본-import-세트)**
- **[1. 데이터 불러오기](#1-데이터-불러오기)**
  - [1-1. Google Drive 마운트 후 파일 읽기](#1-1-google-drive-마운트-후-파일-읽기)
  - [1-2. URL에서 바로 읽기, 내 컴퓨터에서 업로드](#1-2-url에서-바로-읽기-내-컴퓨터에서-업로드)
  - [1-3. Keras 내장 데이터셋 (이미지, 텍스트)](#1-3-keras-내장-데이터셋-이미지-텍스트)
  - [1-4. 이미지 폴더, zip, npy](#1-4-이미지-폴더-zip-npy)
- **[2. 데이터 확인](#2-데이터-확인)**
- **[3. 데이터 분할](#3-데이터-분할)**
  - [3-1. 랜덤 분할 (표, 이미지, 텍스트)](#3-1-랜덤-분할-표-이미지-텍스트)
  - [3-2. 시간 순서 분할 (시계열)](#3-2-시간-순서-분할-시계열)
  - [3-3. validation_data vs validation_split](#3-3-validation_data-vs-validation_split)
- **[4. 전처리 (데이터 종류별)](#4-전처리-데이터-종류별)**
  - [4-1. 라벨, 출력층, loss 짝 (가장 중요)](#4-1-라벨-출력층-loss-짝-가장-중요)
  - [4-2. 표 데이터 (결측, 범주형, 스케일링)](#4-2-표-데이터-결측-범주형-스케일링)
  - [4-3. 이미지 (0~1, 채널 축, 크기, 증강)](#4-3-이미지-01-채널-축-크기-증강)
  - [4-4. 텍스트 (길이 맞추기)](#4-4-텍스트-길이-맞추기)
  - [4-5. 시계열 윈도우 (교수님 노트북 함수)](#4-5-시계열-윈도우-교수님-노트북-함수)
- **[5. 모델 구성 (교수님 노트북 코드 + 바꾸는 자리)](#5-모델-구성-교수님-노트북-코드--바꾸는-자리)**
  - [5-1. FC (MLP) (L14_01)](#5-1-fc-mlp-l14_01)
  - [5-2. CNN (L14_01 Basic CNN, Deeper CNN)](#5-2-cnn-l14_01-basic-cnn-deeper-cnn)
  - [5-3. LSTM 텍스트 분류 (L16)](#5-3-lstm-텍스트-분류-l16)
  - [5-4. Transformer Encoder 텍스트 분류 (L19_01, Lab4 6~8쪽)](#5-4-transformer-encoder-텍스트-분류-l19_01-lab4-68쪽)
  - [5-5. Transformer Encoder 회귀 (L19_03 IK, Lab4 16~17쪽)](#5-5-transformer-encoder-회귀-l19_03-ik-lab4-1617쪽)
  - [5-6. Transformer Decoder-only 시계열 (L19_04a, Lab4)](#5-6-transformer-decoder-only-시계열-l19_04a-lab4)
  - [5-7. Transformer Encoder-Decoder 시계열 (L19_05, Lab4)](#5-7-transformer-encoder-decoder-시계열-l19_05-lab4)
  - [5-8. 파라미터 수, 출력 크기 계산](#5-8-파라미터-수-출력-크기-계산)
- **[6. 컴파일, 콜백, 학습](#6-컴파일-콜백-학습)**
  - [6-1. compile](#6-1-compile)
  - [6-2. 콜백](#6-2-콜백)
  - [6-3. fit](#6-3-fit)
  - [6-4. 모델 저장, 불러오기](#6-4-모델-저장-불러오기)
- **[7. 평가, 예측](#7-평가-예측)**
  - [7-1. 분류 (이진, 다중 공통)](#7-1-분류-이진-다중-공통)
  - [7-2. 회귀 (원래 단위로 되돌려 평가)](#7-2-회귀-원래-단위로-되돌려-평가)
  - [7-3. 한 개 예측](#7-3-한-개-예측)
- **[8. 시각화](#8-시각화)**
  - [8-1. 학습곡선](#8-1-학습곡선)
  - [8-2. 틀린 이미지 보기 (분류)](#8-2-틀린-이미지-보기-분류)
  - [8-3. 예측 vs 실제 (회귀, 시계열)](#8-3-예측-vs-실제-회귀-시계열)
- **[9. 유형별 완성 템플릿 (교수님 노트북 흐름 그대로)](#9-유형별-완성-템플릿-교수님-노트북-흐름-그대로)**
  - [9-A. CNN 이미지 분류 (L14_01 Deeper CNN)](#9-a-cnn-이미지-분류-l14_01-deeper-cnn)
  - [9-B. LSTM 텍스트 분류 (L16)](#9-b-lstm-텍스트-분류-l16)
  - [9-C. Transformer Encoder 텍스트 분류 (L19_01)](#9-c-transformer-encoder-텍스트-분류-l19_01)
  - [9-D. Transformer Encoder 회귀 (L19_03 IK)](#9-d-transformer-encoder-회귀-l19_03-ik)
  - [9-E. 나머지 유형 (원본 전체 코드)](#9-e-나머지-유형-원본-전체-코드)
- **[10. 자주 나는 오류와 해결](#10-자주-나는-오류와-해결)**
- **[11. 시험 전 체크리스트](#11-시험-전-체크리스트)**
- **[12. 실습별 원본 코드 (LABS.md)](#12-실습별-원본-코드-labsmd)**

[⬆ 맨 위로](#top)

## 0. 기본 import 세트

**사용처:** 시험 시작하자마자 첫 셀에 붙여 넣고 실행. 이 문서의 모든 코드는 이 셀을 실행했다고 가정합니다.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os, glob

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Flatten, Reshape,
    Conv2D, MaxPooling2D, GlobalAveragePooling2D, BatchNormalization, ReLU, LeakyReLU,
    Embedding, SimpleRNN, LSTM, GRU, Bidirectional,
    GlobalAveragePooling1D, GlobalMaxPooling1D, LayerNormalization, MultiHeadAttention,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.optimizers import Adam, AdamW, SGD
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)

keras.utils.set_random_seed(42)          # numpy, random, tf 시드를 한 번에 고정
print(tf.__version__, keras.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))
```

[⬆ 맨 위로](#top)

## 1. 데이터 불러오기

### 1-1. Google Drive 마운트 후 파일 읽기

**사용처:** 문제에서 데이터 파일을 Drive에 올려두라고 하거나, 파일을 받았을 때.
**바꿀 곳:** `DATA_DIR`, 파일 이름

```python
from google.colab import drive
drive.mount('/content/drive')                       # 팝업에서 계정 선택, 허용

DATA_DIR = '/content/drive/MyDrive/Colab Notebooks/data'   # ← 내 Drive 폴더
print(os.listdir(DATA_DIR))                         # 경로가 맞는지 먼저 확인

df = pd.read_csv(f'{DATA_DIR}/data.csv')
# df = pd.read_csv(f'{DATA_DIR}/data.csv', encoding='cp949')   # 한글 깨질 때
# df = pd.read_csv(f'{DATA_DIR}/data.csv', header=None)        # 첫 줄이 열 이름이 아닐 때
# df = pd.read_csv(f'{DATA_DIR}/data.tsv', sep='\t')           # 탭 구분
# df = pd.read_excel(f'{DATA_DIR}/data.xlsx')                  # 엑셀
print(df.shape); df.head()
```

> 경로 찾기: 왼쪽 폴더 아이콘 → `drive/MyDrive/...` 에서 파일 우클릭 → **경로 복사**.

[⬆ 맨 위로](#top)

### 1-2. URL에서 바로 읽기, 내 컴퓨터에서 업로드

```python
# URL (GitHub는 raw 주소)
BASE = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/"
df = pd.read_csv(BASE + "ETTh1.csv")                 # 수업 시계열 데이터
# df = pd.read_csv(BASE + "datasetIRB2400.csv")      # 수업 로봇팔 데이터

# 업로드
from google.colab import files
uploaded = files.upload()                            # 파일 선택 창
fname = next(iter(uploaded)); df = pd.read_csv(fname)
```

[⬆ 맨 위로](#top)

### 1-3. Keras 내장 데이터셋 (이미지, 텍스트)

**사용처:** 문제에서 MNIST, Fashion-MNIST, CIFAR-10/100, IMDB, Reuters를 쓰라고 할 때. 이미 train/test로 나뉘어 나옵니다.

| 데이터 | 불러오기 | X shape | y | 과제 |
|---|---|---|---|---|
| MNIST | `keras.datasets.mnist.load_data()` | (60000, 28, 28) 흑백 0~255 | 0~9 정수 | 10클래스 |
| Fashion-MNIST | `keras.datasets.fashion_mnist.load_data()` | (60000, 28, 28) | 0~9 | 10클래스 |
| CIFAR-10 | `keras.datasets.cifar10.load_data()` | (50000, 32, 32, 3) 컬러 | **(N, 1)** 0~9 | 10클래스 |
| CIFAR-100 | `keras.datasets.cifar100.load_data()` | (50000, 32, 32, 3) | (N, 1) 0~99 | 100클래스 |
| IMDB | `keras.datasets.imdb.load_data(num_words=V)` | 25000개 리스트(길이 제각각 단어 번호) | 0/1 | 이진 |
| Reuters | `keras.datasets.reuters.load_data(num_words=V)` | 8982개 리스트 | 0~45 | 46클래스 |

```python
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
y_train, y_test = y_train.ravel(), y_test.ravel()     # (N,1) → (N,) (CIFAR만 필요)

# 텍스트: num_words = 자주 나오는 상위 V개 단어만 사용 (나머지는 OOV 번호 2)
VOCAB_SIZE = 20000
(X_train, y_train), (X_test, y_test) = keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)

# 클래스 이름 (그래프 제목용)
CLASS_NAMES = {
    'mnist': [str(i) for i in range(10)],
    'fashion': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot'],
    'cifar10': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
}
```

[⬆ 맨 위로](#top)

### 1-4. 이미지 폴더, zip, npy

**사용처:** 클래스별 하위 폴더로 된 이미지(`train/cat/*.jpg`, `train/dog/*.jpg`), 압축 파일, numpy 배열 파일.

```python
# zip이면 먼저 로컬로 풀기 (Drive에서 바로 읽는 것보다 빠름)
!unzip -q "/content/drive/MyDrive/Colab Notebooks/data/images.zip" -d /content/data

# 폴더 → numpy 배열 (데이터가 작을 때. 이후 코드를 그대로 쓸 수 있어 편함)
IMG_SIZE = (64, 64)
ds = keras.utils.image_dataset_from_directory(
    '/content/data/train', image_size=IMG_SIZE, batch_size=64,
    label_mode='int', shuffle=False)                  # label_mode='int' → 정수 라벨
class_names = ds.class_names; print(class_names)
X = np.concatenate([x.numpy() for x, _ in ds]).astype('float32')   # (N, 64, 64, 3) 0~255
y = np.concatenate([t.numpy() for _, t in ds])                      # (N,)

# numpy 파일
# X = np.load(f'{DATA_DIR}/X.npy'); y = np.load(f'{DATA_DIR}/y.npy')
# d = np.load(f'{DATA_DIR}/data.npz'); print(d.files); X, y = d['x'], d['y']
```

[⬆ 맨 위로](#top)

## 2. 데이터 확인

**사용처:** 불러온 직후. shape, 라벨 종류, 값 범위를 보고 어떤 전처리, 어떤 출력층이 필요한지 정합니다.

```python
# 공통: 모양과 라벨
print(X_train.shape, X_train.dtype, X_train.min(), X_train.max())
print(np.unique(y_train, return_counts=True))        # 클래스 수, 불균형 여부

# 표
df.info(); print(df.describe()); print(df.isna().sum())

# 이미지 몇 장
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].squeeze(), cmap='gray' if X_train.ndim == 3 or X_train.shape[-1] == 1 else None)
    plt.title(str(y_train[i])); plt.axis('off')
plt.tight_layout(); plt.show()

# 텍스트 길이 분포 → maxlen 정할 때
lens = [len(s) for s in X_train]
print('평균 길이', np.mean(lens), '90% 길이', np.percentile(lens, 90))

# 시계열 한 열 그리기
df['OT'].plot(figsize=(12, 3)); plt.show()
```

[⬆ 맨 위로](#top)

## 3. 데이터 분할

### 3-1. 랜덤 분할 (표, 이미지, 텍스트)

**사용처:** 시계열이 아닌 모든 데이터. 비율은 문제 조건대로.
**바꿀 곳:** `TEST`, `VAL` 비율

```python
TEST, VAL = 0.2, 0.2                     # 전체 중 test 비율, val 비율
strat = y if len(np.unique(y)) < 50 else None   # 분류면 클래스 비율 유지

X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=TEST, random_state=42, stratify=strat)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=VAL / (1 - TEST), random_state=42,      # 남은 것 중 val 비율로 환산
    stratify=y_tmp if strat is not None else None)
print(len(X_train), len(X_val), len(X_test))
```

**이미 train/test로 나뉜 데이터(내장 데이터셋)에서 val만 떼기**

```python
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
```

**합쳐서 다시 나누라고 할 때**

```python
X = np.concatenate([X_train, X_test]); y = np.concatenate([y_train, y_test])   # 그다음 위 랜덤 분할
```

> 텍스트(IMDB 등)는 X가 길이 제각각 리스트라서 **pad_sequences를 먼저** 하고 나누면 편합니다.

[⬆ 맨 위로](#top)

### 3-2. 시간 순서 분할 (시계열)

**사용처:** 시계열. 섞으면 미래 정보가 학습에 들어가므로 앞부분 train, 중간 val, 뒷부분 test.

```python
data = df.drop(columns=['date']).values.astype('float32')   # 날짜 열은 빼기
n = len(data)
n_train, n_val = int(n * 0.7), int(n * 0.15)                # 비율은 문제대로
train_raw = data[:n_train]
val_raw   = data[n_train:n_train + n_val]
test_raw  = data[n_train + n_val:]
```

[⬆ 맨 위로](#top)

### 3-3. validation_data vs validation_split

| 방법 | 검증에 쓰는 데이터 | 언제 |
|---|---|---|
| `validation_data=(X_val, y_val)` | 직접 나눈 val | val을 따로 나눴을 때 |
| `validation_split=0.2` | train 배열의 **뒤쪽** 20% (섞기 전에 자름) | val을 따로 안 나눴을 때 |

[⬆ 맨 위로](#top)

## 4. 전처리 (데이터 종류별)

### 4-1. 라벨, 출력층, loss 짝 (가장 중요)

**사용처:** 모델을 만들기 전에 항상. 이 표 한 줄만 맞으면 나머지 코드는 데이터 종류와 상관없이 같습니다.

| 과제 | y 형태 | 마지막 층 | loss | metrics | 예측값 만들기 |
|---|---|---|---|---|---|
| 이진 분류 | 0/1 정수 `(N,)` | `Dense(1, activation='sigmoid')` | `'binary_crossentropy'` | `['accuracy']` | `(prob >= 0.5).astype(int)` |
| 다중 분류 (정수 라벨) | 0..K−1 정수 `(N,)` | `Dense(K, activation='softmax')` | `'sparse_categorical_crossentropy'` | `['accuracy']` | `prob.argmax(axis=1)` |
| 다중 분류 (원핫 라벨) | `to_categorical(y, K)` `(N, K)` | `Dense(K, activation='softmax')` | `'categorical_crossentropy'` | `['accuracy']` | `prob.argmax(axis=1)` |
| 회귀 (값 1개) | 실수 `(N,)` | `Dense(1)` (활성화 없음) | `'mse'` | `['mae']` | 그대로 (스케일링했으면 `inverse_transform`) |
| 회귀 (값 여러 개, 시계열 H스텝) | 실수 `(N, H)` | `Dense(H)` | `'mse'` | `['mae']` | 그대로 |

- 분류 라벨은 스케일링하지 않습니다. 문자열 라벨이면 `LabelEncoder`로 정수로.
- 마지막 층 크기를 데이터에서 자동으로 정하려면: `K = len(np.unique(y_train))`

[⬆ 맨 위로](#top)

### 4-2. 표 데이터 (결측, 범주형, 스케일링)

**바꿀 곳:** `TARGET`, `DROP_COLS`, `CAT_COLS`

```python
TARGET = 'strength'                 # 맞힐 열
DROP_COLS = []                      # id, 날짜 등 필요 없는 열
CAT_COLS = []                       # 문자열 범주형 입력 열 (예: ['sex', 'region'])

df = df.dropna(subset=[TARGET])                         # 목표가 비어 있는 행 제거
X = df.drop(columns=[TARGET] + DROP_COLS)
X = pd.get_dummies(X, columns=CAT_COLS).astype('float32')   # 범주형 → 원핫
X = X.fillna(X.mean())                                  # 남은 결측은 평균 (분할 후 train 평균이 더 정확)
y = df[TARGET].values
# 분류인데 라벨이 문자열이면: le = LabelEncoder(); y = le.fit_transform(y); print(le.classes_)

# (3-1로 분할한 뒤) 입력 표준화: train으로만 fit
x_scaler = StandardScaler()
X_train = x_scaler.fit_transform(X_train)
X_val   = x_scaler.transform(X_val)
X_test  = x_scaler.transform(X_test)

# 회귀일 때만 y 표준화 (선택). 평가 전에 꼭 되돌림 → 7-2
y_scaler = StandardScaler()
y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
y_val_s   = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
```

[⬆ 맨 위로](#top)

### 4-3. 이미지 (0~1, 채널 축, 크기, 증강)

```python
# 0~255 → 0~1
X_train = X_train.astype('float32') / 255.0
X_val   = X_val.astype('float32') / 255.0
X_test  = X_test.astype('float32') / 255.0

# 흑백 (N, 28, 28) → (N, 28, 28, 1): Conv2D는 채널 축이 꼭 있어야 함
if X_train.ndim == 3:
    X_train, X_val, X_test = X_train[..., None], X_val[..., None], X_test[..., None]

# MLP에 넣을 때는 한 줄로 펴기: (N, 28, 28, 1) → (N, 784)
# X_train_flat = X_train.reshape(len(X_train), -1)

# 원핫이 필요하면 (categorical_crossentropy를 쓰라고 할 때)
# y_train_oh = to_categorical(y_train, K)

INPUT_SHAPE = X_train.shape[1:]       # 모델 Input에 그대로 사용
print(INPUT_SHAPE)
```

**크기 바꾸기, 흑백 ↔ 컬러 (사전학습 모델에 넣을 때)**

```python
X_rs = tf.image.resize(X_train, (96, 96)).numpy()             # 가로세로 변경
X_rgb = np.repeat(X_train, 3, axis=-1)                         # 흑백 1채널 → 3채널
```

**데이터 증강 (모델 맨 앞에 층으로 넣음, 학습 때만 동작)**

```python
augment = keras.Sequential([
    layers.RandomFlip('horizontal'),       # 좌우 뒤집기 (숫자 데이터엔 쓰지 않기)
    layers.RandomRotation(0.1),            # ±10% 회전
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
])
# 모델: Input → augment → Conv...
```

[⬆ 맨 위로](#top)

### 4-4. 텍스트 (길이 맞추기)

**정수 시퀀스(IMDB, Reuters처럼 이미 단어 번호로 된 데이터)**

```python
MAX_LEN = 200                                   # 문장 길이 (2장 길이 분포 보고 정하기)
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding='post', truncating='post')
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding='post', truncating='post')
print(X_train.shape)                            # (N, 200), 빈 칸은 0 (PAD)
# padding: 'pre'(기본) 앞에 0 채움 / 'post' 뒤에 0 채움. truncating도 같은 의미
```

**원문 문자열(CSV의 문장 열 등) → 정수 시퀀스**

```python
VOCAB_SIZE, MAX_LEN = 20000, 200
vectorizer = layers.TextVectorization(max_tokens=VOCAB_SIZE, output_sequence_length=MAX_LEN)
vectorizer.adapt(train_texts)                   # train 문장으로 단어 사전 만들기 (리스트/배열)
X_train = vectorizer(np.array(train_texts)).numpy()    # (N, 200) 정수, 0은 PAD, 1은 OOV
X_test  = vectorizer(np.array(test_texts)).numpy()
print(vectorizer.get_vocabulary()[:20])
```

**번호를 단어로 되돌리기 (IMDB 리뷰 내용 확인)**

```python
word_index = keras.datasets.imdb.get_word_index()
inv = {i + 3: w for w, i in word_index.items()}            # 0 PAD, 1 시작, 2 OOV 때문에 3칸 밀림
print(' '.join(inv.get(i, '?') for i in X_train[0] if i > 2))
```

[⬆ 맨 위로](#top)

### 4-5. 시계열 윈도우 (교수님 노트북 함수)

**① 과거 N개 → 마지막 시점 값 (many-to-one, L19_03 IK)**

```python
TIME_STEPS = 30                              # ◀ 윈도우 길이

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []

    for i in range(len(X) - time_steps + 1):
        Xs.append(X[i:i + time_steps])       # (time_steps, 입력 열 수)
        Ys.append(Y[i + time_steps - 1])     # 윈도우 마지막 시점의 정답

    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)
```

- ◀ **윈도우 다음 값(미래)을 맞히라고 하면** `Ys.append(Y[i + time_steps])`로 바꾸고 `range(len(X) - time_steps)`
- ◀ **미래 H개를 맞히라고 하면** `Ys.append(Y[i + time_steps:i + time_steps + H])`, `range(len(X) - time_steps - H + 1)`, 출력층 `Dense(H)` (Y가 열 1개면 끝에 `.ravel()`)

**② Decoder-only 학습용 (teacher forcing, L19_04a)**

```python
CONTEXT_LEN = 96                             # ◀ 과거 길이
PRED_LEN = 24                                # ◀ 미래 길이

def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        X.append(window[:-1])                # 입력: 과거 96 + 미래 앞 23 (한 칸 민 정답)
        Y.append(window[context_len:])       # 정답: 미래 24

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)
```

> 분할과 스케일링은 [3-2](#3-2-시간-순서-분할-시계열)와 [4-2](#4-2-표-데이터-결측-범주형-스케일링)처럼 **시간 순서로 나눈 뒤 train으로만 fit**. Encoder-Decoder용 `create_sequences(aux, ot, ...)` → [LABS.md 4-23](LABS.md#4-23-시계열-enc-dec-윈도우-생성-create_sequences-x_enc-x_dec-y-y_res)

[⬆ 맨 위로](#top)

## 5. 모델 구성 (교수님 노트북 코드 + 바꾸는 자리)

> 모델 코드는 **교수님 노트북(L14, L16, L19) 그대로**입니다. `# ◀` 주석이 붙은 줄이 문제 조건에 맞춰 바꾸는 자리입니다. 마지막 층과 loss는 [4-1 표](#4-1-라벨-출력층-loss-짝-가장-중요)대로 바꿉니다.

### 5-1. FC (MLP) (L14_01)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential([
    Input(shape=(784,)),                    # ◀ 입력 특성 수: 이미지면 28*28=784(펴서 넣기), 표 데이터면 X_train.shape[1]
    Dense(512, activation="relu"),          # ◀ 은닉층: 유닛 수 바꾸기, 층 추가는 이 줄 복사 (Dropout(0.2) 사이에 넣기 가능)
    Dense(10, activation="softmax")         # ◀ 출력층: 4-1 표 (이진 Dense(1,'sigmoid'), 회귀 Dense(1))
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",        # ◀ 원핫 라벨. 정수 라벨이면 sparse_categorical_crossentropy, 회귀면 'mse'
    metrics=["accuracy"]                    # ◀ 회귀면 ['mae']
)

model.summary()
```

[⬆ 맨 위로](#top)

### 5-2. CNN (L14_01 Basic CNN, Deeper CNN)

**Basic CNN** (교안 Lab3 15쪽)

```python
from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    ReLU,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

K.clear_session()

model = Sequential([
    Input(shape=(28, 28, 1)),               # ◀ 이미지 크기: MNIST/Fashion (28, 28, 1), CIFAR-10 (32, 32, 3) → X_train.shape[1:]

    Conv2D(32, kernel_size=(3, 3)),         # ◀ 필터 수, kernel_size. padding 없음 → 28→26
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3)),         # ◀ 26→24
    BatchNormalization(),
    ReLU(),

    MaxPooling2D(pool_size=(2, 2)),         # 24→12

    Flatten(),
    Dense(128, activation="relu"),          # ◀ 유닛 수
    Dropout(0.3),                           # ◀ dropout 비율

    Dense(10, activation="softmax")         # ◀ 클래스 수 (CIFAR-100이면 100)
])

model.summary()
```

**Deeper CNN** (교안 Lab3 20쪽)

```python
model = Sequential([
    Input(shape=(28, 28, 1)),               # ◀ 이미지 크기

    Conv2D(
        32,                                 # ◀ 필터 수
        kernel_size=(3, 3),
        padding="same",                     # 크기 유지 (28→28)
        use_bias=False                      # 바로 뒤 BN이 bias 역할
    ),
    BatchNormalization(),
    ReLU(),

    Conv2D(
        64,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
    ),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),         # 28→14

    Conv2D(
        128,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
    ),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),         # 14→7
    # ◀ 블록 추가: Conv2D(...) / BatchNormalization() / ReLU() / MaxPooling2D(...) 네 줄을 복사해 여기에
    #   (28×28이면 MaxPooling 3번까지: 7→3. 더 하면 크기가 1 이하가 되어 에러)

    Flatten(),                              # ◀ 파라미터를 줄이라고 하면 GlobalAveragePooling2D()로 교체
    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(10, activation="softmax")
])
model.summary()
```

- BN을 빼라고 하면 `BatchNormalization()` 줄을 지우고 `use_bias=False`도 지웁니다.
- 활성화를 층으로 쓰지 않고 `Conv2D(32, (3, 3), activation='relu')`로 써도 같습니다(BN 없을 때).

[⬆ 맨 위로](#top)

### 5-3. LSTM 텍스트 분류 (L16)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense
)

VOCAB_SIZE = 10_000                         # ◀ imdb.load_data(num_words=...)와 같게
MAX_LEN = 200                               # ◀ pad_sequences maxlen과 같게
EMBED_DIM = 32                              # ◀ 단어 벡터 길이
LSTM_UNITS = 32                             # ◀ hidden 크기

lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(LSTM_UNITS),                       # ◀ 아래 '바꾸는 법' 참고
    Dense(1, activation="sigmoid")          # ◀ Reuters(46클래스)면 Dense(46, activation="softmax")
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",             # ◀ Reuters면 "sparse_categorical_crossentropy"
    metrics=["accuracy"]
)

lstm_model.summary()
```

**`LSTM(LSTM_UNITS)` 줄을 바꾸는 법**

| 요구 | 바꿀 줄 |
|---|---|
| GRU로 | `GRU(LSTM_UNITS)` (import에 `GRU` 추가) |
| SimpleRNN으로 | `SimpleRNN(LSTM_UNITS)` |
| 2층으로 쌓기 | `LSTM(64, return_sequences=True),` 다음 줄 `LSTM(32),` (아래층은 모든 시점 출력) |
| 양방향 | `Bidirectional(LSTM(LSTM_UNITS)),` (import에 `Bidirectional` 추가) |
| dropout | `LSTM(LSTM_UNITS, dropout=0.2),` 또는 다음 줄에 `Dropout(0.3),` |

[⬆ 맨 위로](#top)

### 5-4. Transformer Encoder 텍스트 분류 (L19_01, Lab4 6~8쪽)

**① 클래스 정의 셀 (그대로 붙여 넣고 실행)**

```python
from tensorflow import keras
from tensorflow.keras import layers

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.supports_masking = True

        self.token_embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.position_embedding = layers.Embedding(max_len, embed_dim)

    def call(self, inputs):
        positions = keras.ops.arange(0, keras.ops.shape(inputs)[1], 1)
        return self.token_embedding(inputs) + self.position_embedding(positions)

    def compute_mask(self, inputs, mask=None):
        return keras.ops.not_equal(inputs, 0)


class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.supports_masking = True

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, mask=None):
        attention_mask = None
        if mask is not None:
            attention_mask = keras.ops.expand_dims(mask, axis=1)

        attention_output = self.attention(inputs, inputs, attention_mask=attention_mask)
        x = self.norm1(inputs + self.dropout1(attention_output))

        ffn_output = self.ffn(x)
        return self.norm2(x + self.dropout2(ffn_output))

    def compute_mask(self, inputs, mask=None):
        return mask


class MaskedGlobalMaxPooling1D(layers.Layer):
    def call(self, inputs, mask=None):
        if mask is not None:
            mask = keras.ops.expand_dims(mask, axis=-1)
            inputs = keras.ops.where(mask, inputs, keras.ops.cast(-1e9, inputs.dtype))

        return keras.ops.max(inputs, axis=1)
```

**② 모델 (교안 8쪽 그대로)**

```python
VOCAB_SIZE = 10000                          # ◀
MAX_LEN = 200                               # ◀
EMBED_DIM = 32                              # ◀ NUM_HEADS로 나누어떨어져야 함
NUM_HEADS = 2                               # ◀
FF_DIM = 64                                 # ◀

inputs = keras.Input(
    shape=(MAX_LEN,), dtype="int32"
)

embedding_layer = TokenAndPositionEmbedding(
    MAX_LEN, VOCAB_SIZE, EMBED_DIM
)
x = embedding_layer(inputs)

encoder_layer = TransformerEncoder(
    EMBED_DIM, NUM_HEADS, FF_DIM
)
x = encoder_layer(x)
# ◀ encoder 층 추가: 위 두 줄을 한 번 더 (encoder_layer2 = TransformerEncoder(...); x = encoder_layer2(x))

pooling_layer = MaskedGlobalMaxPooling1D()   # ◀ 평균 풀링이면 layers.GlobalAveragePooling1D()
x = pooling_layer(x)

dropout_layer = layers.Dropout(0.2)
x = dropout_layer(x)

# IMDB
output_layer = layers.Dense(1, activation="sigmoid")
# Reuters
# output_layer = layers.Dense(46, activation="softmax")     # ◀ 다중 분류면 이 줄로
outputs = output_layer(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",             # ◀ Reuters면 "sparse_categorical_crossentropy"
    metrics=["accuracy"]
)

model.summary()
```

[⬆ 맨 위로](#top)

### 5-5. Transformer Encoder 회귀 (L19_03 IK, Lab4 16~17쪽)

**① 클래스 정의 셀**

```python
class SinusoidalPositionalEncoding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()

        positions = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(
            np.arange(0, embed_dim, 2) * (-np.log(10000.0) / embed_dim)
        )

        pe = np.zeros((max_len, embed_dim), dtype="float32")
        pe[:, 0::2] = np.sin(positions * div_term)
        pe[:, 1::2] = np.cos(positions * div_term)

        self.pe = keras.ops.convert_to_tensor(pe[np.newaxis, ...])

    def call(self, inputs):
        return inputs + self.pe


class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation="relu")
        self.dense2 = layers.Dense(embed_dim)

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs):
        attention_output = self.attention(inputs, inputs)
        x = self.norm1(inputs + self.dropout1(attention_output))

        ffn_output = self.dense2(self.dense1(x))
        return self.norm2(x + self.dropout2(ffn_output))
```

**② 모델**

```python
EMBED_DIM = 64                              # ◀
NUM_HEADS = 4                               # ◀
FF_DIM = 128                                # ◀

inputs = keras.Input(shape=(TIME_STEPS, 6))  # ◀ (윈도우 길이, 입력 열 수) → X_train.shape[1:]

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)
x = position_layer(x)

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder1(x)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder2(x)
# ◀ encoder 수: 위 두 줄 단위로 추가/삭제

last_token_layer = layers.Lambda(lambda x: x[:, -1, :])   # ◀ 마지막 시점만 (평균이면 layers.GlobalAveragePooling1D())
x = last_token_layer(x)

dense_layer = layers.Dense(64, activation="relu")
x = dense_layer(x)

dropout_layer = layers.Dropout(0.1)
x = dropout_layer(x)

output_layer = layers.Dense(6)               # ◀ 출력 개수 = 맞힐 열 수 (Y_train.shape[1])
outputs = output_layer(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀ 학습률
    loss="mse",
    metrics=["mae"]
)

model.summary()
```

**같은 입력으로 LSTM을 쓰라고 하면** (②를 이걸로 교체)

```python
model = keras.Sequential([
    keras.Input(shape=(TIME_STEPS, 6)),      # ◀
    layers.LSTM(64),                         # ◀ GRU, 2층(return_sequences=True) 등 5-3 표대로
    layers.Dense(64, activation="relu"),
    layers.Dense(6)                          # ◀
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
```

[⬆ 맨 위로](#top)

### 5-6. Transformer Decoder-only 시계열 (L19_04a, Lab4)

**① 클래스 정의 셀**

```python
class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(
            input_dim=max_len,
            output_dim=embed_dim
        )

    def call(self, inputs):
        positions = keras.ops.arange(
            0, keras.ops.shape(inputs)[1], 1
        )
        position_embeddings = self.position_embedding(positions)
        return inputs + position_embeddings


class DecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(
            inputs,
            inputs,
            use_causal_mask=True,              # 미래 가림 (Encoder와 다른 유일한 부분)
            training=training
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)
        )
```

**② 모델**

```python
EMBED_DIM = 64                               # ◀
NUM_HEADS = 4                                # ◀
FF_DIM = 128                                 # ◀
DROPOUT = 0.1

inputs = keras.Input(shape=(MODEL_LEN, 1))   # MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1 (96 + 24 - 1 = 119)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(
    MODEL_LEN, EMBED_DIM
)
x = position_layer(x)

decoder1 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = decoder1(x)

decoder2 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = decoder2(x)

prediction_layer = layers.Dense(1)
all_predictions = prediction_layer(x)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]           # 마지막 PRED_LEN개 위치만 예측으로 사용
)
forecast_outputs = forecast_layer(all_predictions)

model = keras.Model(
    inputs,
    forecast_outputs,
    name='decoder_only_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='mse',
    metrics=['mae']
)

model.summary()
```

> 입력 만들기(`create_decoder_sequences`, teacher forcing)와 예측(`autoregressive_forecast_batch`, 한 칸씩 생성)은 [4-5](#4-5-시계열-윈도우-교수님-노트북-함수)와 [LABS.md 9-9](LABS.md#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지) 전체 코드를 그대로 씁니다.

[⬆ 맨 위로](#top)

### 5-7. Transformer Encoder-Decoder 시계열 (L19_05, Lab4)

**① 클래스 정의 셀** (`LearnedPositionalEmbedding`은 5-6과 같음)

```python
class EncoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(
            inputs,
            inputs,
            training=training
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)
        )


class DecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.self_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.dropout3 = layers.Dropout(dropout)

    def call(self, inputs, encoder_outputs, training=None):
        self_attention_output = self.self_attention(
            inputs,
            inputs,
            use_causal_mask=True,
            training=training
        )

        x = self.norm1(
            inputs
            + self.dropout1(self_attention_output, training=training)
        )

        cross_attention_output = self.cross_attention(
            query=x,                           # Q: 디코더
            value=encoder_outputs,             # K, V: 인코더 출력
            key=encoder_outputs,
            training=training
        )

        x = self.norm2(
            x
            + self.dropout2(cross_attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm3(
            x + self.dropout3(ffn_output, training=training)
        )
```

**② 모델**

```python
EMBED_DIM = 64                               # ◀
NUM_HEADS = 4                                # ◀
FF_DIM = 128                                 # ◀
DROPOUT = 0.1

# ----- Encoder -----
encoder_inputs = keras.Input(
    shape=(CONTEXT_LEN, len(aux_columns)),   # ◀ (과거 길이, 인코더 입력 열 수)
    name='encoder_inputs'
)

encoder_projection = layers.Dense(EMBED_DIM)
enc = encoder_projection(encoder_inputs)

encoder_position = LearnedPositionalEmbedding(
    CONTEXT_LEN, EMBED_DIM
)
enc = encoder_position(enc)

encoder1 = EncoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
enc = encoder1(enc)

encoder2 = EncoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
encoder_outputs = encoder2(enc)

# ----- Decoder -----
decoder_inputs = keras.Input(
    shape=(DECODER_LEN, 1),                  # DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1
    name='decoder_inputs'
)

decoder_projection = layers.Dense(EMBED_DIM)
dec = decoder_projection(decoder_inputs)

decoder_position = LearnedPositionalEmbedding(
    DECODER_LEN, EMBED_DIM
)
dec = decoder_position(dec)

decoder1 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
dec = decoder1(dec, encoder_outputs)

decoder2 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
dec = decoder2(dec, encoder_outputs)

residual_head = layers.Dense(1)
all_residuals = residual_head(dec)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)

model = keras.Model(
    [encoder_inputs, decoder_inputs],        # 입력 2개 → fit([X_enc, X_dec], y)
    forecast_residuals,
    name='encoder_decoder_residual_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='mse',
    metrics=['mae']
)

model.summary()
```

> 데이터 만들기(`create_sequences`: X_enc, X_dec, Y, Y_res)와 추론용 모델 분리, 자기회귀 예측 → [LABS.md 9-11](LABS.md#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지)

**Encoder만 / Decoder만 / Encoder-Decoder**

| 구조 | 블록 | 차이 |
|---|---|---|
| Encoder만 | `TransformerEncoder`, `EncoderBlock` | self-attention이 앞뒤 전부 봄 (분류, IK) |
| Decoder만 | 5-6 `DecoderBlock` | `use_causal_mask=True` 하나 (미래 가림) |
| Encoder-Decoder | `EncoderBlock` + 5-7 `DecoderBlock` | 디코더에 cross-attention 추가, 입력 2개 |

[⬆ 맨 위로](#top)

### 5-8. 파라미터 수, 출력 크기 계산

| 층 | 파라미터 수 | 출력 |
|---|---|---|
| `Dense(u)` 입력 n | (n + 1) × u | u |
| `Conv2D(f, k)` 입력 채널 c | (k × k × c + 1) × f (`use_bias=False`면 +1 없음) | `'valid'`: (H − k)/s + 1, `'same'`: H/s |
| `MaxPooling2D(2)` | 0 | H / 2 (내림) |
| `Embedding(V, d)` | V × d | (T, d) |
| `SimpleRNN(h)` 입력 d | h × (d + h + 1) | h |
| `LSTM(h)` | 4 × h × (d + h + 1) | h |
| `GRU(h)` (Keras 기본) | 3 × h × (d + h + 2) | h |
| `BatchNormalization` | 4 × 채널 (학습 2, 비학습 2) | 그대로 |
| `LayerNormalization` | 2 × d | 그대로 |
| `MultiHeadAttention` (key_dim = d / heads) | 4 × d × d + 4 × d | (T, d) |

```python
model.summary()                                  # 층별 출력 shape, 파라미터 수
```

[⬆ 맨 위로](#top)

## 6. 컴파일, 콜백, 학습

### 6-1. compile

```python
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])   # ◀ loss, metrics는 4-1 표대로
# 학습률 지정: optimizer=keras.optimizers.Adam(learning_rate=1e-4)
# optimizer 바꾸라고 하면: 'adam' / AdamW(1e-3, weight_decay=1e-4) / SGD(0.01, momentum=0.9)
```

[⬆ 맨 위로](#top)

### 6-2. 콜백

| 콜백 | 하는 일 | 주요 인자 |
|---|---|---|
| `EarlyStopping` | 지켜보는 값이 `patience` epoch 연속 안 좋아지면 학습 중단 | `monitor`, `patience`, `restore_best_weights=True`(최고 시점 가중치로 되돌림) |
| `ModelCheckpoint` | 지켜보는 값이 가장 좋을 때 모델 파일 저장 | 파일명 `.keras`, `save_best_only=True` |
| `ReduceLROnPlateau` | 정체되면 학습률에 `factor`를 곱해 줄임 | `factor=0.5`, `patience`, `min_lr` |
| `TensorBoard` | 학습 기록을 폴더에 저장, 웹 화면으로 곡선 확인 | `log_dir`, `histogram_freq` |

```python
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best.keras', monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5, verbose=1),
]
# accuracy를 보라고 하면 monitor='val_accuracy', mode='max'

# TensorBoard를 쓰라고 할 때
import datetime
log_dir = 'logs/fit/' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1))
# 학습 후 셀에서:  %load_ext tensorboard   →   %tensorboard --logdir logs/fit
```

[⬆ 맨 위로](#top)

### 6-3. fit

```python
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),      # 또는 validation_split=0.2
    epochs=100,                          # EarlyStopping이 알아서 멈춤
    batch_size=64,
    callbacks=callbacks,
    verbose=1,
)
# 회귀에서 y를 표준화했다면 y_train_s, y_val_s를 넣기
# 시간이 부족하면: epochs를 줄이거나 X_train[:10000]처럼 일부만
```

[⬆ 맨 위로](#top)

### 6-4. 모델 저장, 불러오기

```python
model.save('final.keras')
best = keras.models.load_model('best.keras')
# 커스텀 층(5-4 ~ 5-7 클래스)이 있으면 쓴 클래스 이름을 넣기:
# best = keras.models.load_model('best.keras', custom_objects={
#     'TokenAndPositionEmbedding': TokenAndPositionEmbedding, 'TransformerEncoder': TransformerEncoder,
#     'MaskedGlobalMaxPooling1D': MaskedGlobalMaxPooling1D})
# 커스텀 층 저장이 말썽이면 ModelCheckpoint(..., save_weights_only=True)와 파일명 '.weights.h5' 사용
```

[⬆ 맨 위로](#top)

## 7. 평가, 예측

### 7-1. 분류 (이진, 다중 공통)

```python
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')

prob = model.predict(X_test, verbose=0)
if prob.shape[1] == 1:                       # 이진: (N,1) 확률
    y_pred = (prob.ravel() >= 0.5).astype(int)
else:                                        # 다중: (N,K) 확률
    y_pred = prob.argmax(axis=1)
y_true = y_test if y_test.ndim == 1 else y_test.argmax(axis=1)    # 원핫이면 정수로

print(classification_report(y_true, y_pred, digits=4))
cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm).plot(cmap='Blues', xticks_rotation=45); plt.show()
```

[⬆ 맨 위로](#top)

### 7-2. 회귀 (원래 단위로 되돌려 평가)

```python
pred = model.predict(X_test, verbose=0)                   # y를 표준화했다면 표준화된 값
# y 스케일링을 했으면 원래 단위로
pred_orig = y_scaler.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
true_orig = y_scaler.inverse_transform(np.asarray(y_test).reshape(-1, 1)).reshape(pred.shape)
# 안 했으면: pred_orig, true_orig = pred, np.asarray(y_test).reshape(pred.shape)

print('MAE :', mean_absolute_error(true_orig.ravel(), pred_orig.ravel()))
print('MSE :', mean_squared_error(true_orig.ravel(), pred_orig.ravel()))
print('RMSE:', np.sqrt(mean_squared_error(true_orig.ravel(), pred_orig.ravel())))
print('R2  :', r2_score(true_orig.ravel(), pred_orig.ravel()))

# 시계열 H스텝이면 스텝별 MAE도
if pred_orig.ndim == 2 and pred_orig.shape[1] > 1:
    print('스텝별 MAE:', np.abs(true_orig - pred_orig).mean(axis=0).round(3))
```

> 시계열 Last-Value baseline(마지막 값을 그대로 예측한 MAE와 비교) → [LABS.md 7-9](LABS.md#7-9-시계열-decoder-평가-표준화-단위--c-last-value-baseline)

[⬆ 맨 위로](#top)

### 7-3. 한 개 예측

```python
i = 0
p = model.predict(X_test[i:i + 1], verbose=0)[0]          # 배치 축을 유지하려고 [i:i+1]
print('예측:', p, '정답:', y_test[i])
```

[⬆ 맨 위로](#top)

## 8. 시각화

### 8-1. 학습곡선

```python
keys = [k for k in history.history if not k.startswith('val_') and k != 'learning_rate']   # loss, accuracy/mae
fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4))
axes = np.atleast_1d(axes)
for ax, k in zip(axes, keys):
    ax.plot(history.history[k], 'o-', ms=3, label='Train')               # 'o-': 점 + 선 (epoch 1개여도 보임)
    ax.plot(history.history['val_' + k], 'o-', ms=3, label='Validation')
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
# loss만 그리라고 하면 keys = ['loss']
```

[⬆ 맨 위로](#top)

### 8-2. 틀린 이미지 보기 (분류)

```python
wrong = np.where(y_pred != y_true)[0]
print('틀린 개수:', len(wrong))
plt.figure(figsize=(12, 6))
for j, idx in enumerate(wrong[:20]):
    plt.subplot(4, 5, j + 1)
    plt.imshow(X_test[idx].squeeze(), cmap='gray' if X_test.shape[-1] == 1 else None)
    plt.title(f'T:{y_true[idx]} P:{y_pred[idx]}', fontsize=9); plt.axis('off')
plt.tight_layout(); plt.show()
```

[⬆ 맨 위로](#top)

### 8-3. 예측 vs 실제 (회귀, 시계열)

```python
# 회귀: 산점도
plt.scatter(true_orig.ravel(), pred_orig.ravel(), s=5, alpha=0.5)
lim = [true_orig.min(), true_orig.max()]; plt.plot(lim, lim, 'r--')
plt.xlabel('True'); plt.ylabel('Pred'); plt.show()

# 시계열 (L19_03 방식): 테스트 샘플 순서대로 한 열 그리기
col = 0                                               # ◀ 그릴 열 번호
plt.figure(figsize=(12, 4))
plt.plot(true_orig.reshape(len(true_orig), -1)[:, col], label='True')
plt.plot(pred_orig.reshape(len(pred_orig), -1)[:, col], label='Predicted')
plt.xlabel('Test sample'); plt.legend(); plt.show()
# Decoder 시계열의 '과거 96 + 정답 24 + 예측 24' 그림 → LABS.md 8-2
```

[⬆ 맨 위로](#top)

## 9. 유형별 완성 템플릿 (교수님 노트북 흐름 그대로)

> 교수님 노트북 셀을 순서대로 이어 붙인 것입니다. **[0. 기본 import 세트](#0-기본-import-세트)를 실행한 뒤** 셀 하나에 붙여 넣으면 처음부터 끝까지 돌아갑니다.
> `# ◀` 주석이 문제 조건에 맞춰 바꾸는 자리입니다.

### 9-A. CNN 이미지 분류 (L14_01 Deeper CNN)

```python
from tensorflow.keras.datasets import mnist                # ◀ fashion_mnist, cifar10, cifar100
(X_train, y_train), (X_test, y_test) = mnist.load_data()   # ◀ 위와 같은 이름으로
print(X_train.shape, X_test.shape)

NUM_CLASSES = 10                             # ◀ CIFAR-100이면 100

# 전처리
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

from tensorflow.keras.utils import to_categorical
y_train_onehot = to_categorical(y_train, NUM_CLASSES)
y_test_onehot = to_categorical(y_test, NUM_CLASSES)

X_train = X_train.reshape(-1, 28, 28, 1)    # ◀ 흑백만. CIFAR(컬러)는 이 두 줄 지우기
X_test = X_test.reshape(-1, 28, 28, 1)

# 모델 (Deeper CNN)
model = Sequential([
    Input(shape=X_train.shape[1:]),          # (28, 28, 1) 또는 (32, 32, 3) 자동

    Conv2D(32, kernel_size=(3, 3), padding="same", use_bias=False),   # ◀ 필터 수
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, kernel_size=(3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),
    # ◀ 블록 추가/삭제는 Conv2D, BatchNormalization, ReLU, MaxPooling2D 단위로

    Flatten(),
    Dense(128, activation="relu"),           # ◀
    Dropout(0.3),                            # ◀

    Dense(NUM_CLASSES, activation="softmax")
])
model.summary()

model.compile(
    optimizer="adam",                        # ◀
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1)   # ◀ patience
checkpoint = ModelCheckpoint("cnn_best.keras", monitor="val_loss", save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,                   # ◀ val을 직접 나눴으면 validation_data=(X_val, y_val_onehot)
    epochs=30,                               # ◀
    batch_size=128,                          # ◀
    callbacks=[early_stopping, checkpoint, reduce_lr],
    verbose=1
)

# 평가
test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

# 학습곡선
plt.plot(history.history["loss"], 'o-', label="Training Loss")
plt.plot(history.history["val_loss"], 'o-', label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(); plt.show()

# 혼동행렬, 틀린 이미지
y_true = y_test.ravel()
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print(classification_report(y_true, y_pred, digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred)).plot(cmap="Blues"); plt.show()

incorrect_indices = np.where(y_pred != y_true)[0]
plt.figure(figsize=(12, 10))
for i, idx in enumerate(incorrect_indices[:20]):
    plt.subplot(4, 5, i + 1)
    plt.imshow(X_test[idx].squeeze(), cmap="gray" if X_test.shape[-1] == 1 else None)
    plt.title(f"True: {y_true[idx]}, Pred: {y_pred[idx]}")
    plt.axis("off")
plt.tight_layout(); plt.show()
```

> Basic CNN이나 FC로 하라고 하면 모델 부분만 [5-1](#5-1-fc-mlp-l14_01), [5-2](#5-2-cnn-l14_01-basic-cnn-deeper-cnn) 코드로 바꿉니다. FC는 `reshape(-1, 28 * 28)`.

[⬆ 맨 위로](#top)

### 9-B. LSTM 텍스트 분류 (L16)

```python
from tensorflow.keras.datasets import imdb    # ◀ reuters (46클래스)

VOCAB_SIZE = 10_000                           # ◀
MAX_LEN = 200                                 # ◀
EMBED_DIM = 32                                # ◀
LSTM_UNITS = 32                               # ◀

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test = pad_sequences(X_test, maxlen=MAX_LEN, padding="post", truncating="post")
print("X_train:", X_train.shape, "X_test:", X_test.shape)

lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(LSTM_UNITS),                         # ◀ GRU / SimpleRNN / Bidirectional / 2층 → 5-3 표
    Dense(1, activation="sigmoid")            # ◀ Reuters: Dense(46, activation="softmax")
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",               # ◀ Reuters: "sparse_categorical_crossentropy"
    metrics=["accuracy"]
)
lstm_model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,                               # ◀
    restore_best_weights=True
)

history_lstm = lstm_model.fit(
    X_train,
    y_train,
    validation_split=0.2,                     # ◀
    epochs=10,                                # ◀
    batch_size=128,                           # ◀
    callbacks=[early_stopping],
    verbose=1
)

lstm_loss, lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {lstm_loss:.4f}")
print(f"Test accuracy: {lstm_acc:.4f}")

plt.plot(history_lstm.history["loss"], 'o-', label="Training Loss")
plt.plot(history_lstm.history["val_loss"], 'o-', label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(); plt.show()

# 예측 하나
sample_id = 0                                 # ◀
probability = lstm_model.predict(X_test[sample_id:sample_id + 1], verbose=0)[0, 0]
prediction = int(probability >= 0.5)
print("True label:", "Positive" if y_test[sample_id] == 1 else "Negative")
print("Prediction:", "Positive" if prediction == 1 else "Negative")
print(f"Positive probability: {probability:.4f}")
# Reuters면: pred = lstm_model.predict(X_test, verbose=0).argmax(axis=1)
```

[⬆ 맨 위로](#top)

### 9-C. Transformer Encoder 텍스트 분류 (L19_01)

**[5-4 ① 클래스 정의 셀](#5-4-transformer-encoder-텍스트-분류-l19_01-lab4-68쪽)을 먼저 실행**한 뒤:

```python
from tensorflow.keras.datasets import imdb, reuters

VOCAB_SIZE = 10000                            # ◀
MAX_LEN = 200                                 # ◀
EMBED_DIM = 32                                # ◀
NUM_HEADS = 2                                 # ◀
FF_DIM = 64                                   # ◀

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)   # ◀ reuters
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test = pad_sequences(X_test, maxlen=MAX_LEN, padding="post", truncating="post")
NUM_CLASSES = int(np.max(y_train)) + 1
print("Train:", X_train.shape, y_train.shape, "Classes:", NUM_CLASSES)

inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")

embedding_layer = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)
x = embedding_layer(inputs)

encoder_layer = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder_layer(x)
# ◀ encoder 추가: encoder_layer2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM); x = encoder_layer2(x)

pooling_layer = MaskedGlobalMaxPooling1D()
x = pooling_layer(x)

dropout_layer = layers.Dropout(0.2)           # ◀
x = dropout_layer(x)

if NUM_CLASSES == 2:
    output_layer = layers.Dense(1, activation="sigmoid")              # IMDB
    loss = "binary_crossentropy"
else:
    output_layer = layers.Dense(NUM_CLASSES, activation="softmax")    # Reuters
    loss = "sparse_categorical_crossentropy"
outputs = output_layer(x)

model = keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,                               # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,                     # ◀
    epochs=10,                                # ◀
    batch_size=128,                           # ◀
    callbacks=[early_stopping],
    verbose=1
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

plt.plot(history.history["loss"], 'o-', label="Train")
plt.plot(history.history["val_loss"], 'o-', label="Validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.show()
```

> 교안 결과: IMDB 0.8482, Reuters 0.7729

[⬆ 맨 위로](#top)

### 9-D. Transformer Encoder 회귀 (L19_03 IK)

**[5-5 ① 클래스 정의 셀](#5-5-transformer-encoder-회귀-l19_03-ik-lab4-1617쪽)을 먼저 실행**한 뒤:

```python
# 데이터
csv_path = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/datasetIRB2400.csv"
# csv_path = "/content/drive/MyDrive/Colab Notebooks/data/datasetIRB2400.csv"   # Drive (drive.mount 먼저)
df = pd.read_csv(csv_path)                    # ◀ 파일
print("Data shape:", df.shape)

pose_columns = ["x", "y", "z", "yaw", "pitch", "roll"]                          # ◀ 입력 열
joint_columns = ["q1_out", "q2_out", "q3_out", "q4_out", "q5_out", "q6_out"]    # ◀ 맞힐 열

X = df[pose_columns].values.astype("float32")
Y = df[joint_columns].values.astype("float32")

# 시간 순서 분할 70 / 15 / 15
n = len(X)
train_end = int(n * 0.70)                     # ◀
val_end = int(n * 0.85)                       # ◀

X_train_raw, Y_train_raw = X[:train_end], Y[:train_end]
X_val_raw, Y_val_raw = X[train_end:val_end], Y[train_end:val_end]
X_test_raw, Y_test_raw = X[val_end:], Y[val_end:]

# 표준화: train으로만 fit
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train_raw).astype("float32")
Y_train = scaler_Y.fit_transform(Y_train_raw).astype("float32")
X_val = scaler_X.transform(X_val_raw).astype("float32")
Y_val = scaler_Y.transform(Y_val_raw).astype("float32")
X_test = scaler_X.transform(X_test_raw).astype("float32")
Y_test = scaler_Y.transform(Y_test_raw).astype("float32")

# 윈도우
TIME_STEPS = 30                               # ◀

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []
    for i in range(len(X) - time_steps + 1):
        Xs.append(X[i:i + time_steps])
        Ys.append(Y[i + time_steps - 1])      # ◀ 미래 값이면 4-5 참고
    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)
print("Train:", X_train.shape, Y_train.shape)

# 모델
EMBED_DIM = 64                                # ◀
NUM_HEADS = 4                                 # ◀
FF_DIM = 128                                  # ◀

inputs = keras.Input(shape=(TIME_STEPS, len(pose_columns)))

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)
x = position_layer(x)

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder1(x)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder2(x)

last_token_layer = layers.Lambda(lambda x: x[:, -1, :])
x = last_token_layer(x)

dense_layer = layers.Dense(64, activation="relu")
x = dense_layer(x)

dropout_layer = layers.Dropout(0.1)
x = dropout_layer(x)

output_layer = layers.Dense(len(joint_columns))
outputs = output_layer(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss="mse",
    metrics=["mae"]
)
model.summary()

# 학습
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,                              # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    epochs=100,                               # ◀
    batch_size=64,                            # ◀
    callbacks=[early_stopping],
    verbose=1
)

plt.plot(history.history["loss"], 'o-', label="Train")
plt.plot(history.history["val_loss"], 'o-', label="Validation")
plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.legend(); plt.show()

# 원래 단위로 평가
Y_pred_scaled = model.predict(X_test, verbose=0)
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
Y_true = scaler_Y.inverse_transform(Y_test)

mae = mean_absolute_error(Y_true, Y_pred)
print(f"Overall MAE: {mae:.4f}")

mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)
for name, value in zip(joint_columns, mae_each):
    print(f"{name}: {value:.4f}")

joint_index = 0                               # ◀
plt.plot(Y_true[:, joint_index], label="True")
plt.plot(Y_pred[:, joint_index], label="Predicted")
plt.xlabel("Test sample"); plt.ylabel(joint_columns[joint_index]); plt.legend(); plt.show()
```

> 다른 CSV 시계열(예: ETTh1의 OT 예측)도 `csv_path`, `pose_columns`(입력 열), `joint_columns`(맞힐 열)만 바꾸면 같은 코드로 됩니다. LSTM으로 하라고 하면 모델 부분만 [5-5 아래 LSTM 코드](#5-5-transformer-encoder-회귀-l19_03-ik-lab4-1617쪽)로 교체.
> 교안 결과: Overall MAE 1.2858

[⬆ 맨 위로](#top)

### 9-E. 나머지 유형 (원본 전체 코드)

| 유형 | 전체 코드 |
|---|---|
| 시계열 Decoder-only (teacher forcing, 자기회귀 예측) L19_04a/b | [LABS 9-9](LABS.md#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지), [9-10](LABS.md#9-10-시계열-decoder-l19_04b-전체-코드-residual-prediction-처음부터-끝까지) |
| 시계열 Encoder-Decoder L19_05 | [LABS 9-11](LABS.md#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지) |
| CIFAR-10 CNN + TensorBoard L14_02 | [LABS 9-4](LABS.md#9-4-cifar-10-tensorboard-전체-코드-cifar-10-cnn--tensorboard-l14_02-full-code) |
| CLIP, SigLIP zero-shot L21_01 | [LABS 9-16](LABS.md#9-16-vlm-lab-1-clip--siglip-전체-코드-zero-shot-classification-최종본) |
| VAE L22 | [LABS 9-19](LABS.md#9-19-vae-전체-코드-vae-mnist-완성본-한-번에-실행) |
| DCGAN L23 | [LABS 9-20](LABS.md#9-20-gan-dcgan-전체-코드-mnist-한-번에-실행) |
| 표 데이터 분류, 회귀 (중간고사 유형) | [LABS 1-2](LABS.md#1-2-이진-분류-정답-코드-q1-breast-cancer-binary-classification), [1-3](LABS.md#1-3-회귀-정답-코드-q2-concrete-regression-원래-단위-mae), [MIDTERM.md 14장](MIDTERM.md#14-기출-유형별-완성-템플릿) |

[⬆ 맨 위로](#top)

## 10. 자주 나는 오류와 해결

| 오류 메시지 (일부) | 원인 | 해결 |
|---|---|---|
| `expected min_ndim=4, found ndim=3` (Conv2D) | 흑백 이미지에 채널 축 없음 | `X = X[..., None]` |
| `logits and labels must have the same shape ((None, 10) vs (None, 1))` | 정수 라벨에 `categorical_crossentropy` | `sparse_categorical_crossentropy` 또는 `to_categorical` |
| `Shapes (None, 10) and (None, 10, 10)` 비슷한 것 | 원핫 라벨에 sparse loss | `categorical_crossentropy` |
| loss가 음수, accuracy 0 근처 (이진) | 라벨이 0/1이 아님(스케일링, 원핫) | 라벨은 0/1 정수 그대로 |
| `Received a label value of 10 which is outside the valid range of [0, 10)` | 출력 개수 < 클래스 수 | `Dense(len(np.unique(y)))` |
| `Input 0 of layer ... is incompatible: expected shape=(None, 784), found (None, 28, 28)` | MLP에 이미지를 안 펴서 넣음 | `reshape(len(X), -1)` 또는 `Flatten()` 먼저 |
| `Negative dimension size` / 출력 크기 0 | Conv, Pool로 너무 작아짐 | 블록 수 줄이기, `padding='same'` |
| `ValueError: setting an array element with a sequence` (텍스트) | 길이 제각각 리스트 | `pad_sequences` 먼저 |
| `indices[...] = 20000 is not in [0, 20000)` (Embedding) | vocab보다 큰 번호 | `num_words`와 `Embedding(input_dim)`을 같게 |
| `ValueError: Input contains NaN` | 결측치 | `dropna()` / `fillna()` |
| `could not convert string to float` | 문자열 열이 남음 | `pd.get_dummies` 또는 `drop` |
| `Unknown layer: 'TransformerEncoder'` (load_model) | 커스텀 층 | `custom_objects={...}` (6-4) |
| `embed_dim must be divisible by num_heads` 비슷한 shape 오류 | head 수로 안 나눠짐 | `EMBED_DIM % NUM_HEADS == 0` |
| GPU 메모리 부족 (`ResourceExhausted`, OOM) | 배치나 이미지가 큼 | `batch_size` 줄이기, 이미지 작게 |
| 너무 느림 | CPU 런타임 | 런타임 → T4 GPU, `epochs`/데이터 줄이기 |

[⬆ 맨 위로](#top)

## 11. 시험 전 체크리스트

- [ ] 첫 셀 import 실행, GPU 켜기
- [ ] 문제의 데이터 종류, 과제(이진/다중/회귀) 확인 → 4-1 표로 마지막 층과 loss 결정
- [ ] 분할 비율 문제대로, 시계열은 섞지 않기
- [ ] 스케일러는 train으로만 fit
- [ ] 이미지 `/255`, 흑백 채널 축 / 텍스트 `pad_sequences` / 시계열 윈도우
- [ ] 문제에서 지정한 층 구성, epoch, batch, patience, optimizer, 학습률 그대로
- [ ] `validation_data=(X_val, y_val)` (val을 직접 나눴으면)
- [ ] 출력 요구대로: test loss/accuracy, 혼동행렬, report, MAE(원래 단위), 학습곡선
- [ ] 결과 셀이 다 실행된 상태로 ipynb 저장, 제출

[⬆ 맨 위로](#top)

## 12. 실습별 원본 코드 (LABS.md)

문제가 실습과 거의 같게 나오거나, 실습의 특정 함수(teacher forcing 윈도우, 자기회귀 추론, VAE train_step 등)가 필요하면 [LABS.md](LABS.md)에서 찾습니다. 실습 노트북(L14~L24)과 교안(Lab3, Lab4) 코드를 단계별, 실습별로 전부 옮겨 둔 문서입니다.

| 실습 | 전체 코드 |
|---|---|
| CNN MNIST FC → Basic → Deeper (L14_01, Lab3) | [LABS 9-1](LABS.md#9-1-cnn-전체-코드-mnist-fc--basic-cnn--deeper-cnn--오분류-l14_01-full-code) |
| CIFAR-10 CNN + TensorBoard (L14_02) | [LABS 9-4](LABS.md#9-4-cifar-10-tensorboard-전체-코드-cifar-10-cnn--tensorboard-l14_02-full-code) |
| LSTM IMDB (L16) | [LABS 9-5](LABS.md#9-5-lstm-텍스트-전체-코드-imdb-lstm-최종본-한-번에-실행) |
| Transformer Encoder 텍스트 분류 (L19_01, Lab4) | [LABS 9-6](LABS.md#9-6-transformer-텍스트-전체-코드-l19_01-최종본-imdb--reuters-한-번에-실행) |
| Transformer 역기구학 IK (L19_03) | [LABS 9-8](LABS.md#9-8-ik-transformer-전체-코드-l19_03-최종본-한-번에-실행) |
| 시계열 Decoder-only (L19_04a, 04b) | [LABS 9-9](LABS.md#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지), [9-10](LABS.md#9-10-시계열-decoder-l19_04b-전체-코드-residual-prediction-처음부터-끝까지) |
| 시계열 Encoder-Decoder (L19_05) | [LABS 9-11](LABS.md#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지) |
| VLM CLIP, SigLIP, BLIP, Florence-2 (L21) | [LABS 9-16](LABS.md#9-16-vlm-lab-1-clip--siglip-전체-코드-zero-shot-classification-최종본) |
| VAE (L22) | [LABS 9-19](LABS.md#9-19-vae-전체-코드-vae-mnist-완성본-한-번에-실행) |
| DCGAN (L23) | [LABS 9-20](LABS.md#9-20-gan-dcgan-전체-코드-mnist-한-번에-실행) |

[⬆ 맨 위로](#top)
