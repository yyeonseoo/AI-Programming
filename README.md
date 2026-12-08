<a id="top"></a>

# AI프로그래밍 기말 코딩테스트 코드 백과사전 (13~24강)

> 중간고사 버전(1~14강)은 [MIDTERM.md](MIDTERM.md), 실습 노트북(L14~L24)을 그대로 옮긴 실습별 원본 코드는 [LABS.md](LABS.md)에 있습니다.

> 이 문서는 **어떤 데이터, 어떤 조건이 나와도 바로 쓸 수 있는 범용 코드**를 단계별로 모았습니다. 실습(Lab)과 똑같은 문제가 아니어도 데이터 종류(표, 이미지, 텍스트, 시계열)와 과제(이진 분류, 다중 분류, 회귀)만 정하면 각 단계에서 블록 하나씩 골라 이어 붙이면 됩니다.
> **사용처(언제) → 바꿀 곳 → 코드(복붙)** 순서입니다. 이 문서를 만든 환경에는 TensorFlow가 없어 **파이썬 문법 검사만** 했습니다. 처음 쓰는 코드는 `epochs=1`로 한 번 돌려 확인하세요.

## 사용법

- `Ctrl+F`(Mac은 `Cmd+F`)로 **키워드**(예: `Drive`, `윈도우`, `pad_sequences`, `Conv2D`, `LSTM`, `Transformer`, `혼동행렬`, `inverse_transform`)를 검색합니다. 검색창에서 `Enter` 다음 결과, `Shift+Enter` 이전 결과.
- 코드 블록 오른쪽 위의 **복사 버튼**으로 복사합니다.
- 변수 이름은 문서 전체에서 통일했습니다: `df`, `X`, `y`, `X_train`, `X_val`, `X_test`, `y_train`, `y_val`, `y_test`, `model`, `history`
- 처음부터 끝까지 한 번에 돌아가는 범용 코드는 [9. 유형별 완성 템플릿](#9-유형별-완성-템플릿)에 있습니다. 문제를 받으면 유형에 맞는 템플릿을 붙여 넣고 `바꿀 곳`만 고치는 게 가장 빠릅니다.
- 문제에 실습 이름이 그대로 나오면(예: "L19_01처럼") [LABS.md](LABS.md)에서 그 실습 원본 코드를 찾습니다.

**문제 푸는 순서**

1. 데이터 종류와 과제 판단 → [4-1 라벨, 출력층, loss 짝](#4-1-라벨-출력층-loss-짝-가장-중요)
2. import → [0](#0-기본-import-세트)
3. 불러오기 → [1](#1-데이터-불러오기)
4. 나누기 → [3](#3-데이터-분할)
5. 전처리 → [4](#4-전처리-데이터-종류별)
6. 모델 → [5](#5-모델-구성)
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
  - [4-5. 시계열 (스케일링, 윈도우)](#4-5-시계열-스케일링-윈도우)
- **[5. 모델 구성](#5-모델-구성)**
  - [5-1. MLP (표 데이터, 펴진 이미지)](#5-1-mlp-표-데이터-펴진-이미지)
  - [5-2. CNN (이미지 분류)](#5-2-cnn-이미지-분류)
  - [5-3. RNN (텍스트 분류: SimpleRNN, LSTM, GRU)](#5-3-rnn-텍스트-분류-simplernn-lstm-gru)
  - [5-4. RNN (시계열 회귀)](#5-4-rnn-시계열-회귀)
  - [5-5. Transformer 부품 (텍스트, 시계열 공통)](#5-5-transformer-부품-텍스트-시계열-공통)
  - [5-6. Transformer 텍스트 분류](#5-6-transformer-텍스트-분류)
  - [5-7. Transformer 시계열 회귀](#5-7-transformer-시계열-회귀)
  - [5-8. 사전학습 CNN 전이학습 (짧게 학습하는 버전)](#5-8-사전학습-cnn-전이학습-짧게-학습하는-버전)
  - [5-9. 파라미터 수, 출력 크기 계산](#5-9-파라미터-수-출력-크기-계산)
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
- **[9. 유형별 완성 템플릿](#9-유형별-완성-템플릿)**
  - [9-A. 이미지 분류 (CNN, 어떤 이미지 데이터든)](#9-a-이미지-분류-cnn-어떤-이미지-데이터든)
  - [9-B. 텍스트 분류 (LSTM, GRU, SimpleRNN, Transformer 중 선택)](#9-b-텍스트-분류-lstm-gru-simplernn-transformer-중-선택)
  - [9-C. 시계열 회귀 (LSTM, GRU, Transformer 중 선택)](#9-c-시계열-회귀-lstm-gru-transformer-중-선택)
  - [9-D. 표 데이터 분류, 회귀 (MLP)](#9-d-표-데이터-분류-회귀-mlp)
  - [9-E. CLIP zero-shot 분류 (학습 없음)](#9-e-clip-zero-shot-분류-학습-없음)
  - [9-F. 생성 모델 (VAE, DCGAN)](#9-f-생성-모델-vae-dcgan)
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

**자동으로 고르는 함수 (아래 모든 모델 함수가 이걸 씀)**

```python
def output_setup(task, num_classes=None, out_dim=1):
    """task: 'binary' | 'multi' | 'regression'. 반환: (마지막 층, loss, metrics)"""
    if task == 'binary':
        return layers.Dense(1, activation='sigmoid'), 'binary_crossentropy', ['accuracy']
    if task == 'multi':
        return layers.Dense(num_classes, activation='softmax'), 'sparse_categorical_crossentropy', ['accuracy']
    return layers.Dense(out_dim), 'mse', ['mae']
```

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

### 4-5. 시계열 (스케일링, 윈도우)

**사용처:** 과거 `LOOKBACK`개 시점을 보고 미래 `HORIZON`개(1이면 다음 한 개)를 맞히는 문제.
**바꿀 곳:** `FEATURES`(입력 열), `TARGET`(맞힐 열), `LOOKBACK`, `HORIZON`

```python
FEATURES = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']   # 입력에 쓸 열 (목표 열 포함 가능)
TARGET = 'OT'
LOOKBACK, HORIZON = 96, 24

# 1) 시간 순서 분할 (3-2)
n = len(df); n_tr, n_va = int(n * 0.7), int(n * 0.15)
tr, va, te = df[:n_tr], df[n_tr:n_tr + n_va], df[n_tr + n_va:]

# 2) 스케일러는 train으로만 fit. 목표 열은 따로 스케일러를 둬야 나중에 원래 단위로 되돌리기 쉬움
x_scaler = StandardScaler().fit(tr[FEATURES])
y_scaler = StandardScaler().fit(tr[[TARGET]])
def scale(part):
    return x_scaler.transform(part[FEATURES]).astype('float32'), y_scaler.transform(part[[TARGET]]).astype('float32').ravel()
Xtr, ytr = scale(tr); Xva, yva = scale(va); Xte, yte = scale(te)

# 3) 슬라이딩 윈도우: 한 칸씩 밀며 (과거 LOOKBACK개 입력, 바로 뒤 HORIZON개 정답) 쌍 만들기
def make_windows(X, y, lookback, horizon):
    xs, ys = [], []
    for i in range(len(X) - lookback - horizon + 1):
        xs.append(X[i:i + lookback])                       # (lookback, 특성 수)
        ys.append(y[i + lookback:i + lookback + horizon])  # (horizon,)
    return np.array(xs), np.array(ys)

X_train, y_train = make_windows(Xtr, ytr, LOOKBACK, HORIZON)
X_val,   y_val   = make_windows(Xva, yva, LOOKBACK, HORIZON)
X_test,  y_test  = make_windows(Xte, yte, LOOKBACK, HORIZON)
print(X_train.shape, y_train.shape)     # (샘플, 96, 7), (샘플, 24)
# HORIZON=1이면 y는 (샘플, 1) → 출력층 Dense(1)
```

- 입력이 목표 열 하나뿐이면 `FEATURES = [TARGET]` → 입력 shape `(LOOKBACK, 1)`
- 입력과 목표가 다른 열(예: 로봇팔 자세 → 관절 각도)이면 `TARGET`을 열 리스트로 두고 `scale`의 `.ravel()`을 빼고, `ys.append(y[i + lookback - 1])`처럼 **윈도우 마지막 시점의 목표**를 정답으로 씁니다(many-to-one).

[⬆ 맨 위로](#top)

## 5. 모델 구성

> 아래 함수들은 모두 **모델만 만들어 돌려주고**, 마지막 층은 [4-1의 `output_setup`](#4-1-라벨-출력층-loss-짝-가장-중요)으로 과제에 맞게 붙입니다. 층 수, 필터 수, 유닛 수, dropout 같은 숫자는 인자로 바꿉니다. 문제에서 층 구성을 정확히 지정하면 함수 안의 리스트만 그대로 바꿔 쓰면 됩니다.

### 5-1. MLP (표 데이터, 펴진 이미지)

```python
def build_mlp(input_dim, task, num_classes=None, out_dim=1, hidden=(64, 32), dropout=0.2):
    out_layer, loss, metrics = output_setup(task, num_classes, out_dim)
    model = Sequential([Input(shape=(input_dim,))])
    for units in hidden:
        model.add(Dense(units, activation='relu'))
        if dropout: model.add(Dropout(dropout))
    model.add(out_layer)
    return model, loss, metrics

model, loss, metrics = build_mlp(X_train.shape[1], task='regression')
```

[⬆ 맨 위로](#top)

### 5-2. CNN (이미지 분류)

**구조:** [Conv → BN → ReLU] × `convs_per_block` → MaxPool 을 블록마다 반복 → Flatten 또는 GAP → Dense → 출력

| 인자 | 의미 | 바꾸는 예 |
|---|---|---|
| `filters` | 블록별 필터 수. 길이 = 블록 수 | `(32, 64)` 얕게, `(32, 64, 128)` 깊게 |
| `convs_per_block` | 블록 안 Conv 수 | VGG식이면 2 |
| `padding` | `'same'` 크기 유지, `'valid'` 매번 2씩 줄어듦 | 교안 Basic CNN은 `'valid'` |
| `use_bn` | BatchNormalization 사용 | 없애라고 하면 False |
| `head` | `'flatten'` 또는 `'gap'` (GlobalAveragePooling2D) | 파라미터 줄이기는 `'gap'` |
| `dense`, `dropout` | 마지막 Dense 유닛, dropout 비율 | 교안 128, 0.3 |
| `augment` | 증강 층 (4-3) | 없으면 None |

```python
def build_cnn(input_shape, task, num_classes=None, filters=(32, 64, 128), convs_per_block=1,
              kernel=3, padding='same', use_bn=True, head='flatten', dense=128, dropout=0.3, augment=None):
    out_layer, loss, metrics = output_setup(task, num_classes)
    inputs = Input(shape=input_shape)
    x = augment(inputs) if augment is not None else inputs
    for f in filters:
        for _ in range(convs_per_block):
            x = Conv2D(f, kernel, padding=padding, use_bias=not use_bn)(x)   # BN이 있으면 bias 불필요
            if use_bn: x = BatchNormalization()(x)
            x = ReLU()(x)
        x = MaxPooling2D(2)(x)                                                # 가로세로 절반
    x = Flatten()(x) if head == 'flatten' else GlobalAveragePooling2D()(x)
    if dense: x = Dense(dense, activation='relu')(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

model, loss, metrics = build_cnn(INPUT_SHAPE, task='multi', num_classes=10)
model.summary()
```

- 크기가 너무 작아지면(28×28에 블록 4개 이상) 에러가 나니 블록 수를 줄이거나 `padding='same'`.
- 교안 Basic CNN과 똑같이: `filters=(32, 64)`, `padding='valid'`인데 교안은 MaxPool이 마지막에 한 번뿐이라 아래처럼 직접 씁니다.

```python
model = Sequential([
    Input(shape=INPUT_SHAPE),
    Conv2D(32, 3), BatchNormalization(), ReLU(),
    Conv2D(64, 3), BatchNormalization(), ReLU(),
    MaxPooling2D(2), Flatten(),
    Dense(128, activation='relu'), Dropout(0.3),
    Dense(10, activation='softmax'),
])
```

[⬆ 맨 위로](#top)

### 5-3. RNN (텍스트 분류: SimpleRNN, LSTM, GRU)

**구조:** Embedding → RNN 층(여러 개 쌓기 가능) → 출력

| 인자 | 의미 |
|---|---|
| `cell` | `'lstm'`, `'gru'`, `'rnn'` (SimpleRNN) |
| `units` | 층별 hidden 크기. 길이 = 쌓는 층 수. 예 `(64,)`, `(64, 32)` |
| `bidirectional` | 양방향 (출력 크기 2배) |
| `embed_dim` | 단어 벡터 길이 |

```python
def build_rnn_text(vocab_size, max_len, task, num_classes=None, embed_dim=64,
                   cell='lstm', units=(64,), bidirectional=False, dropout=0.3):
    out_layer, loss, metrics = output_setup(task, num_classes)
    RNN = {'lstm': LSTM, 'gru': GRU, 'rnn': SimpleRNN}[cell]
    inputs = Input(shape=(max_len,), dtype='int32')
    x = Embedding(vocab_size, embed_dim, mask_zero=True)(inputs)    # 0(PAD) 무시
    for i, u in enumerate(units):
        last = (i == len(units) - 1)
        rnn = RNN(u, return_sequences=not last)                       # 위에 또 쌓으면 전체 시점 출력
        x = Bidirectional(rnn)(x) if bidirectional else rnn(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

model, loss, metrics = build_rnn_text(VOCAB_SIZE, MAX_LEN, task='binary')            # IMDB
# model, loss, metrics = build_rnn_text(VOCAB_SIZE, MAX_LEN, 'multi', num_classes=46, cell='gru', units=(64, 32))
```

[⬆ 맨 위로](#top)

### 5-4. RNN (시계열 회귀)

**입력:** 4-5의 윈도우 `(LOOKBACK, 특성 수)` → **출력:** `HORIZON`개 값

```python
def build_rnn_ts(lookback, n_features, out_dim, cell='lstm', units=(64,), dropout=0.2):
    RNN = {'lstm': LSTM, 'gru': GRU, 'rnn': SimpleRNN}[cell]
    inputs = Input(shape=(lookback, n_features))
    x = inputs
    for i, u in enumerate(units):
        x = RNN(u, return_sequences=(i < len(units) - 1))(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = Dense(out_dim)(x)
    return keras.Model(inputs, outputs), 'mse', ['mae']

model, loss, metrics = build_rnn_ts(LOOKBACK, X_train.shape[2], y_train.shape[1])
```

[⬆ 맨 위로](#top)

### 5-5. Transformer 부품 (텍스트, 시계열 공통)

**사용처:** Transformer 모델을 만들기 전에 이 셀을 한 번 실행. 클래스 4개가 텍스트, 시계열, 분류, 회귀에 모두 쓰입니다.

| 클래스 | 입력 → 출력 | 하는 일 |
|---|---|---|
| `TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)` | 단어 번호 `(B, T)` → `(B, T, d)` | 단어 임베딩 + 학습형 위치 임베딩. PAD(0) mask 생성 |
| `ValueAndPositionEmbedding(max_len, embed_dim)` | 실수 `(B, T, F)` → `(B, T, d)` | 시계열 값을 `Dense(d)`로 투영 + 학습형 위치 임베딩 |
| `SinusoidalPositionalEncoding(max_len, embed_dim)` | `(B, T, d)` → `(B, T, d)` | sin/cos 고정 위치값을 더함(학습 없음). `Dense(d)` 투영 뒤에 사용 |
| `TransformerBlock(embed_dim, num_heads, ff_dim, dropout, causal)` | `(B, T, d)` → `(B, T, d)` | self-attention → Add & Norm → FFN → Add & Norm. `causal=True`면 미래를 가림(decoder) |
| `TransformerDecoderBlock(embed_dim, num_heads, ff_dim)` | `(B, T_dec, d)`, 인코더 출력 `(B, T_enc, d)` → `(B, T_dec, d)` | Encoder-Decoder의 디코더. 호출 `blk(x_dec, enc_out)` |
| `MaskedGlobalMaxPooling1D()` | `(B, T, d)` → `(B, d)` | PAD를 뺀 최댓값으로 문장 하나를 벡터 하나로 |

```python
class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.token_emb = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)        # [0, 1, ..., T-1]
        return self.token_emb(x) + self.pos_emb(positions)
    def compute_mask(self, x, mask=None):
        return keras.ops.not_equal(x, 0)                                 # PAD(0) 위치 False, 다음 층 call(mask=)로 전달


class ValueAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        self.proj = layers.Dense(embed_dim)                              # 특성 F개 → d
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)
        return self.proj(x) + self.pos_emb(positions)


class SinusoidalPositionalEncoding(layers.Layer):
    """(B, T, d)에 sin/cos 고정 위치값을 더함. 학습 파라미터 없음 (교안 IK)"""
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        pos = np.arange(max_len)[:, None]
        i = np.arange(embed_dim)[None, :]
        angle = pos / np.power(10000, (2 * (i // 2)) / embed_dim)
        pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle)).astype('float32')   # 짝수 sin, 홀수 cos
        self.pe = keras.ops.convert_to_tensor(pe[None])                              # (1, max_len, d)
    def call(self, x):
        return x + self.pe[:, :keras.ops.shape(x)[1], :]


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, causal=False, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.causal = causal
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim)])
        self.norm1, self.norm2 = layers.LayerNormalization(), layers.LayerNormalization()
        self.drop1, self.drop2 = layers.Dropout(dropout), layers.Dropout(dropout)
    def call(self, x, mask=None):
        att_mask = keras.ops.expand_dims(mask, 1) if mask is not None else None   # (B,T) → (B,1,T): PAD 열 가림
        a = self.att(x, x, attention_mask=att_mask, use_causal_mask=self.causal)
        x = self.norm1(x + self.drop1(a))                                # Add & Norm
        return self.norm2(x + self.drop2(self.ffn(x)))                   # FFN → Add & Norm
    def compute_mask(self, x, mask=None):
        return mask


class TransformerDecoderBlock(layers.Layer):
    """Encoder-Decoder용 디코더 블록: causal self-attention → cross-attention(인코더 출력 참조) → FFN, 각각 Add & Norm"""
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kw):
        super().__init__(**kw)
        self.self_att  = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.cross_att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim)])
        self.n1, self.n2, self.n3 = layers.LayerNormalization(), layers.LayerNormalization(), layers.LayerNormalization()
        self.d1, self.d2, self.d3 = layers.Dropout(dropout), layers.Dropout(dropout), layers.Dropout(dropout)
    def call(self, x, enc_out):
        a = self.self_att(x, x, use_causal_mask=True)          # 디코더 입력끼리, 미래 가림
        x = self.n1(x + self.d1(a))
        c = self.cross_att(x, enc_out)                          # Q = 디코더, K, V = 인코더 출력
        x = self.n2(x + self.d2(c))
        return self.n3(x + self.d3(self.ffn(x)))


class MaskedGlobalMaxPooling1D(layers.Layer):
    def call(self, x, mask=None):
        if mask is not None:
            m = keras.ops.expand_dims(mask, -1)                          # (B,T,1)
            x = keras.ops.where(m, x, keras.ops.cast(-1e9, x.dtype))    # PAD는 최댓값 후보에서 제외
        return keras.ops.max(x, axis=1)
    def compute_mask(self, x, mask=None):
        return None
```

- `embed_dim`은 `num_heads`로 나누어떨어져야 합니다(head당 `key_dim = embed_dim // num_heads`).
- 평균 풀링을 쓰라고 하면 `MaskedGlobalMaxPooling1D()` 대신 `layers.GlobalAveragePooling1D()`(mask를 자동 반영).

**구조 고르기**

| 구조 | 쓰는 블록 | 예 |
|---|---|---|
| Encoder만 | `TransformerBlock(..., causal=False)` (기본) | 텍스트 분류(Lab4 L19_01), IK(L19_03), BERT, ViT |
| Decoder만 | `TransformerBlock(..., causal=True)` | 시계열 Decoder-only(L19_04), GPT |
| Encoder-Decoder | 인코더 `TransformerBlock` × N + 디코더 `TransformerDecoderBlock` × N | 번역, 시계열 Enc-Dec(L19_05) |

```python
# Encoder-Decoder 시계열 예: 과거 LOOKBACK개(인코더) + 디코더 입력 HORIZON개 → 미래 HORIZON개
enc_in = Input(shape=(LOOKBACK, N_FEATURES))
dec_in = Input(shape=(HORIZON, 1))                     # teacher forcing: 정답을 한 칸 민 값 (학습 때)
e = ValueAndPositionEmbedding(LOOKBACK, 64)(enc_in)
e = TransformerBlock(64, 4, 128)(e)                    # 인코더 (미래 가림 없음)
d = ValueAndPositionEmbedding(HORIZON, 64)(dec_in)
d = TransformerDecoderBlock(64, 4, 128)(d, e)          # 디코더 (causal + cross-attention)
out = Dense(1)(d)                                      # (B, HORIZON, 1)
model = keras.Model([enc_in, dec_in], out)
# fit: model.fit([X_enc, X_dec], Y, ...)   디코더 입력 만드는 법, 자기회귀 추론 → LABS.md 4-23, 7-14
```

[⬆ 맨 위로](#top)

### 5-6. Transformer 텍스트 분류

**구조:** 단어 번호 → TokenAndPositionEmbedding → TransformerBlock × `num_layers` → 풀링 → Dropout → 출력 (Encoder만 사용)

```python
def build_transformer_text(vocab_size, max_len, task, num_classes=None, embed_dim=32,
                           num_heads=2, ff_dim=64, num_layers=1, dropout=0.1, head_dropout=0.2):
    out_layer, loss, metrics = output_setup(task, num_classes)
    inputs = Input(shape=(max_len,), dtype='int32')
    x = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)(inputs)     # (B, T, d) + mask
    for _ in range(num_layers):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout)(x)        # mask 자동 전달
    x = MaskedGlobalMaxPooling1D()(x)                                         # (B, d)
    x = Dropout(head_dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

model, loss, metrics = build_transformer_text(VOCAB_SIZE, MAX_LEN, task='binary')          # IMDB (교안 설정)
# model, loss, metrics = build_transformer_text(VOCAB_SIZE, MAX_LEN, 'multi', num_classes=46)  # Reuters
```

[⬆ 맨 위로](#top)

### 5-7. Transformer 시계열 회귀

**구조:** 윈도우 `(LOOKBACK, F)` → ValueAndPositionEmbedding → TransformerBlock × `num_layers` → 요약 → `Dense(HORIZON)`

| `summary` | 요약 방법 |
|---|---|
| `'last'` | 마지막 시점 벡터 `x[:, -1, :]` (교안 IK, 시계열 decoder 방식) |
| `'avg'` | 모든 시점 평균 |
| `'flatten'` | 전부 펴기 |

```python
def build_transformer_ts(lookback, n_features, out_dim, embed_dim=64, num_heads=4, ff_dim=128,
                         num_layers=2, dropout=0.1, causal=False, summary='last', pos='learned', head_dense=0):
    inputs = Input(shape=(lookback, n_features))
    if pos == 'sinusoidal':                                   # 교안 IK: Dense 투영 + sin/cos 고정 위치
        x = layers.Dense(embed_dim)(inputs)
        x = SinusoidalPositionalEncoding(lookback, embed_dim)(x)
    else:                                                     # 학습형 위치 임베딩 (교안 시계열 decoder)
        x = ValueAndPositionEmbedding(lookback, embed_dim)(inputs)
    for _ in range(num_layers):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout, causal=causal)(x)
    if summary == 'last':
        x = layers.Lambda(lambda t: t[:, -1, :])(x)
    elif summary == 'avg':
        x = GlobalAveragePooling1D()(x)
    else:
        x = Flatten()(x)
    if head_dense: x = Dense(head_dense, activation='relu')(x)   # 교안 IK: Dense(64, relu)
    outputs = Dense(out_dim)(x)
    return keras.Model(inputs, outputs), 'mse', ['mae']

model, loss, metrics = build_transformer_ts(LOOKBACK, X_train.shape[2], y_train.shape[1])
# Decoder-only(미래를 못 보게)로 하라고 하면 causal=True
```

[⬆ 맨 위로](#top)

### 5-8. 사전학습 CNN 전이학습 (짧게 학습하는 버전)

**사용처:** "사전학습 모델(ResNet, EfficientNet, MobileNet)을 써서 분류하라". 백본은 얼리고 위에 분류기만 학습하면 몇 epoch면 됩니다.

```python
IMG = 96                                                    # 작게 키우면 빠름 (원래 224)
def build_transfer(input_shape, task, num_classes=None, base='mobilenet'):
    out_layer, loss, metrics = output_setup(task, num_classes)
    Base, prep = {
        'mobilenet':    (keras.applications.MobileNetV2,    keras.applications.mobilenet_v2.preprocess_input),
        'resnet':       (keras.applications.ResNet50,       keras.applications.resnet50.preprocess_input),
        'efficientnet': (keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
    }[base]
    backbone = Base(include_top=False, weights='imagenet', input_shape=(IMG, IMG, 3))
    backbone.trainable = False                              # 백본 동결
    inputs = Input(shape=input_shape)                       # 원래 이미지 (0~255, 아무 크기)
    x = layers.Resizing(IMG, IMG)(inputs)
    if input_shape[-1] == 1: x = layers.Concatenate()([x, x, x])    # 흑백 → 3채널
    x = prep(x)                                             # 모델별 전처리 (/255 하지 말고 0~255 그대로 넣기)
    x = backbone(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics, backbone

model, loss, metrics, backbone = build_transfer(X_train.shape[1:], 'multi', num_classes=10)
# 미세조정(fine-tuning) 2단계: 위로 학습한 뒤 backbone.trainable = True, 작은 학습률(1e-5)로 다시 compile, fit
```

[⬆ 맨 위로](#top)

### 5-9. 파라미터 수, 출력 크기 계산

| 층 | 파라미터 수 | 출력 |
|---|---|---|
| `Dense(u)` 입력 n | (n + 1) × u | u |
| `Conv2D(f, k)` 입력 채널 c | (k × k × c + 1) × f | `'valid'`: (H − k)/s + 1, `'same'`: H/s |
| `MaxPooling2D(2)` | 0 | H / 2 |
| `Embedding(V, d)` | V × d | (T, d) |
| `SimpleRNN(h)` 입력 d | h × (d + h + 1) | h |
| `LSTM(h)` | 4 × h × (d + h + 1) | h |
| `GRU(h)` (Keras 기본) | 3 × h × (d + h + 2) | h |
| `BatchNormalization` | 4 × 채널 (학습 2, 비학습 2) | 그대로 |
| `LayerNormalization` | 2 × d | 그대로 |
| `MultiHeadAttention(heads, key_dim)` 입력 d | 4 × d × d + 4 × d (key_dim = d / heads일 때) | (T, d) |

```python
model.summary()                                  # 층별 출력 shape, 파라미터 수
print(model.count_params())
```

[⬆ 맨 위로](#top)

## 6. 컴파일, 콜백, 학습

### 6-1. compile

```python
model.compile(optimizer=Adam(learning_rate=1e-3), loss=loss, metrics=metrics)   # loss, metrics는 5장 함수가 돌려준 값
# 직접 쓰기 예: loss='sparse_categorical_crossentropy', metrics=['accuracy']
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
# 커스텀 층(5-5 Transformer 부품)이 있으면:
# best = keras.models.load_model('best.keras', custom_objects={
#     'TokenAndPositionEmbedding': TokenAndPositionEmbedding, 'ValueAndPositionEmbedding': ValueAndPositionEmbedding,
#     'TransformerBlock': TransformerBlock, 'MaskedGlobalMaxPooling1D': MaskedGlobalMaxPooling1D})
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

**비교 기준(baseline): 마지막 값 그대로 예측 (시계열)**

```python
last = X_test[:, -1, FEATURES.index(TARGET)]              # 입력 윈도우의 마지막 목표값 (표준화 단위)
base = np.repeat(last[:, None], y_test.shape[1], axis=1)
base_orig = y_scaler.inverse_transform(base.reshape(-1, 1)).reshape(base.shape)
print('Last-value MAE:', mean_absolute_error(true_orig.ravel(), base_orig.ravel()))
```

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

# 시계열: 샘플 하나의 과거 + 정답 + 예측
i = 0
past = y_scaler.inverse_transform(X_test[i, :, FEATURES.index(TARGET)].reshape(-1, 1)).ravel()
t_past = np.arange(LOOKBACK); t_fut = np.arange(LOOKBACK, LOOKBACK + HORIZON)
plt.figure(figsize=(12, 4))
plt.plot(t_past, past, label='Past')
plt.plot(t_fut, true_orig[i], label='True')
plt.plot(t_fut, pred_orig[i], '--', label='Pred')
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

[⬆ 맨 위로](#top)

## 9. 유형별 완성 템플릿

> 각 템플릿은 **[0. 기본 import 세트](#0-기본-import-세트)를 실행한 뒤** 셀 하나에 붙여 넣으면 처음부터 끝까지 돌아갑니다. 필요한 함수(출력층 설정, 모델 함수, Transformer 부품)는 템플릿 안에 다 들어 있습니다.
> 맨 위 `바꿀 곳`만 문제 조건대로 고칩니다. 층 구성을 정확히 지정하면 템플릿 안 모델 함수의 인자(필터 수, 유닛 수, 층 수)를 바꿉니다.

### 9-A. 이미지 분류 (CNN, 어떤 이미지 데이터든)

**사용처:** MNIST, Fashion-MNIST, CIFAR-10/100, 폴더 이미지 분류. 흑백/컬러, 클래스 수 자동 처리.
**바꿀 곳:** `DATASET`, CNN 설정(`FILTERS` 등), `EPOCHS`, 분할 비율

```python
# ===== 바꿀 곳 =====
DATASET = 'fashion_mnist'          # 'mnist' | 'fashion_mnist' | 'cifar10' | 'cifar100' | 'folder'
FOLDER = '/content/data/train'     # DATASET='folder'일 때 (클래스별 하위 폴더)
FILTERS, CONVS_PER_BLOCK, PADDING, HEAD = (32, 64, 128), 1, 'same', 'flatten'
DENSE, DROPOUT = 128, 0.3
EPOCHS, BATCH, PATIENCE = 30, 128, 5
VAL_RATIO = 0.2                    # train에서 떼어낼 검증 비율
# ===================

# [1] 불러오기
if DATASET == 'folder':
    ds = keras.utils.image_dataset_from_directory(FOLDER, image_size=(64, 64), batch_size=64, label_mode='int', shuffle=False)
    X = np.concatenate([x.numpy() for x, _ in ds]); y = np.concatenate([t.numpy() for _, t in ds])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
else:
    (X_train, y_train), (X_test, y_test) = getattr(keras.datasets, DATASET).load_data()
y_train, y_test = y_train.ravel(), y_test.ravel()

# [2] 나누기, 전처리
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=VAL_RATIO, random_state=42, stratify=y_train)
X_train, X_val, X_test = [a.astype('float32') / 255.0 for a in (X_train, X_val, X_test)]
if X_train.ndim == 3:                                               # 흑백 → 채널 축
    X_train, X_val, X_test = X_train[..., None], X_val[..., None], X_test[..., None]
NUM_CLASSES = len(np.unique(y_train))
TASK = 'binary' if NUM_CLASSES == 2 else 'multi'
print(X_train.shape, X_val.shape, X_test.shape, NUM_CLASSES)

# [3] 모델
def output_setup(task, num_classes=None, out_dim=1):
    """task: 'binary' | 'multi' | 'regression'. 반환: (마지막 층, loss, metrics)"""
    if task == 'binary':
        return layers.Dense(1, activation='sigmoid'), 'binary_crossentropy', ['accuracy']
    if task == 'multi':
        return layers.Dense(num_classes, activation='softmax'), 'sparse_categorical_crossentropy', ['accuracy']
    return layers.Dense(out_dim), 'mse', ['mae']

def build_cnn(input_shape, task, num_classes=None, filters=(32, 64, 128), convs_per_block=1,
              kernel=3, padding='same', use_bn=True, head='flatten', dense=128, dropout=0.3, augment=None):
    out_layer, loss, metrics = output_setup(task, num_classes)
    inputs = Input(shape=input_shape)
    x = augment(inputs) if augment is not None else inputs
    for f in filters:
        for _ in range(convs_per_block):
            x = Conv2D(f, kernel, padding=padding, use_bias=not use_bn)(x)   # BN이 있으면 bias 불필요
            if use_bn: x = BatchNormalization()(x)
            x = ReLU()(x)
        x = MaxPooling2D(2)(x)                                                # 가로세로 절반
    x = Flatten()(x) if head == 'flatten' else GlobalAveragePooling2D()(x)
    if dense: x = Dense(dense, activation='relu')(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

model, loss, metrics = build_cnn(X_train.shape[1:], TASK, NUM_CLASSES, filters=FILTERS, convs_per_block=CONVS_PER_BLOCK,
                                 padding=PADDING, head=HEAD, dense=DENSE, dropout=DROPOUT)
model.compile(optimizer='adam', loss=loss, metrics=metrics)
model.summary()

# [4] 학습
callbacks = [
    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, PATIENCE // 3), min_lr=1e-5, verbose=1),
]
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks, verbose=1)

# [5] 평가
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')
prob = model.predict(X_test, verbose=0)
y_pred = (prob.ravel() >= 0.5).astype(int) if TASK == 'binary' else prob.argmax(axis=1)
print(classification_report(y_test, y_pred, digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(cmap='Blues', xticks_rotation=45); plt.show()

# [6] 학습곡선
keys = [k for k in history.history if not k.startswith('val_') and k != 'learning_rate']
fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4)); axes = np.atleast_1d(axes)
for ax, k in zip(axes, keys):
    ax.plot(history.history[k], 'o-', ms=3, label='Train'); ax.plot(history.history['val_' + k], 'o-', ms=3, label='Validation')
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

> 교안(Lab3) 설정 그대로: MNIST, `validation_split=0.25`, 원핫 + `categorical_crossentropy` → [LABS.md 9-1](LABS.md#9-1-cnn-전체-코드-mnist-fc--basic-cnn--deeper-cnn--오분류-l14_01-full-code)

[⬆ 맨 위로](#top)

### 9-B. 텍스트 분류 (LSTM, GRU, SimpleRNN, Transformer 중 선택)

**사용처:** IMDB(이진), Reuters(다중), 또는 CSV 문장 열 분류. 이진/다중 자동.
**바꿀 곳:** `DATASET`, `MODEL`, `VOCAB_SIZE`, `MAX_LEN`, 모델 크기

```python
# ===== 바꿀 곳 =====
DATASET = 'imdb'                   # 'imdb' | 'reuters' | 'csv'
CSV_PATH, TEXT_COL, LABEL_COL = '/content/drive/MyDrive/data.csv', 'text', 'label'   # DATASET='csv'일 때
MODEL = 'transformer'              # 'transformer' | 'lstm' | 'gru' | 'rnn'
VOCAB_SIZE, MAX_LEN = 20000, 200
EMBED_DIM, NUM_HEADS, FF_DIM, NUM_LAYERS = 32, 2, 64, 1      # transformer
RNN_UNITS, BIDIRECTIONAL = (64,), False                       # rnn 계열
EPOCHS, BATCH, PATIENCE = 20, 64, 3
VAL_RATIO = 0.2
# ===================

# [1] 불러오기 → 단어 번호 시퀀스
if DATASET in ('imdb', 'reuters'):
    (X_train, y_train), (X_test, y_test) = getattr(keras.datasets, DATASET).load_data(num_words=VOCAB_SIZE)
    X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding='post', truncating='post')
    X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding='post', truncating='post')
else:
    df = pd.read_csv(CSV_PATH).dropna(subset=[TEXT_COL, LABEL_COL])
    y_all = LabelEncoder().fit_transform(df[LABEL_COL])
    tr_txt, te_txt, y_train, y_test = train_test_split(df[TEXT_COL].astype(str).values, y_all, test_size=0.2,
                                                       random_state=42, stratify=y_all)
    vec = layers.TextVectorization(max_tokens=VOCAB_SIZE, output_sequence_length=MAX_LEN)
    vec.adapt(tr_txt)
    X_train, X_test = vec(tr_txt).numpy(), vec(te_txt).numpy()

# [2] 검증 분할
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=VAL_RATIO, random_state=42, stratify=y_train)
NUM_CLASSES = len(np.unique(y_train))
TASK = 'binary' if NUM_CLASSES == 2 else 'multi'
print(X_train.shape, X_val.shape, X_test.shape, NUM_CLASSES, TASK)

# [3] 모델
def output_setup(task, num_classes=None, out_dim=1):
    """task: 'binary' | 'multi' | 'regression'. 반환: (마지막 층, loss, metrics)"""
    if task == 'binary':
        return layers.Dense(1, activation='sigmoid'), 'binary_crossentropy', ['accuracy']
    if task == 'multi':
        return layers.Dense(num_classes, activation='softmax'), 'sparse_categorical_crossentropy', ['accuracy']
    return layers.Dense(out_dim), 'mse', ['mae']

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.token_emb = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)        # [0, 1, ..., T-1]
        return self.token_emb(x) + self.pos_emb(positions)
    def compute_mask(self, x, mask=None):
        return keras.ops.not_equal(x, 0)                                 # PAD(0) 위치 False, 다음 층 call(mask=)로 전달


class ValueAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        self.proj = layers.Dense(embed_dim)                              # 특성 F개 → d
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)
        return self.proj(x) + self.pos_emb(positions)


class SinusoidalPositionalEncoding(layers.Layer):
    """(B, T, d)에 sin/cos 고정 위치값을 더함. 학습 파라미터 없음 (교안 IK)"""
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        pos = np.arange(max_len)[:, None]
        i = np.arange(embed_dim)[None, :]
        angle = pos / np.power(10000, (2 * (i // 2)) / embed_dim)
        pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle)).astype('float32')   # 짝수 sin, 홀수 cos
        self.pe = keras.ops.convert_to_tensor(pe[None])                              # (1, max_len, d)
    def call(self, x):
        return x + self.pe[:, :keras.ops.shape(x)[1], :]


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, causal=False, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.causal = causal
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim)])
        self.norm1, self.norm2 = layers.LayerNormalization(), layers.LayerNormalization()
        self.drop1, self.drop2 = layers.Dropout(dropout), layers.Dropout(dropout)
    def call(self, x, mask=None):
        att_mask = keras.ops.expand_dims(mask, 1) if mask is not None else None   # (B,T) → (B,1,T): PAD 열 가림
        a = self.att(x, x, attention_mask=att_mask, use_causal_mask=self.causal)
        x = self.norm1(x + self.drop1(a))                                # Add & Norm
        return self.norm2(x + self.drop2(self.ffn(x)))                   # FFN → Add & Norm
    def compute_mask(self, x, mask=None):
        return mask


class MaskedGlobalMaxPooling1D(layers.Layer):
    def call(self, x, mask=None):
        if mask is not None:
            m = keras.ops.expand_dims(mask, -1)                          # (B,T,1)
            x = keras.ops.where(m, x, keras.ops.cast(-1e9, x.dtype))    # PAD는 최댓값 후보에서 제외
        return keras.ops.max(x, axis=1)
    def compute_mask(self, x, mask=None):
        return None

def build_transformer_text(vocab_size, max_len, task, num_classes=None, embed_dim=32,
                           num_heads=2, ff_dim=64, num_layers=1, dropout=0.1, head_dropout=0.2):
    out_layer, loss, metrics = output_setup(task, num_classes)
    inputs = Input(shape=(max_len,), dtype='int32')
    x = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)(inputs)     # (B, T, d) + mask
    for _ in range(num_layers):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout)(x)        # mask 자동 전달
    x = MaskedGlobalMaxPooling1D()(x)                                         # (B, d)
    x = Dropout(head_dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

def build_rnn_text(vocab_size, max_len, task, num_classes=None, embed_dim=64,
                   cell='lstm', units=(64,), bidirectional=False, dropout=0.3):
    out_layer, loss, metrics = output_setup(task, num_classes)
    RNN = {'lstm': LSTM, 'gru': GRU, 'rnn': SimpleRNN}[cell]
    inputs = Input(shape=(max_len,), dtype='int32')
    x = Embedding(vocab_size, embed_dim, mask_zero=True)(inputs)    # 0(PAD) 무시
    for i, u in enumerate(units):
        last = (i == len(units) - 1)
        rnn = RNN(u, return_sequences=not last)                       # 위에 또 쌓으면 전체 시점 출력
        x = Bidirectional(rnn)(x) if bidirectional else rnn(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = out_layer(x)
    return keras.Model(inputs, outputs), loss, metrics

if MODEL == 'transformer':
    model, loss, metrics = build_transformer_text(VOCAB_SIZE, MAX_LEN, TASK, NUM_CLASSES, EMBED_DIM, NUM_HEADS, FF_DIM, NUM_LAYERS)
else:
    model, loss, metrics = build_rnn_text(VOCAB_SIZE, MAX_LEN, TASK, NUM_CLASSES, cell=MODEL,
                                          units=RNN_UNITS, bidirectional=BIDIRECTIONAL)
model.compile(optimizer='adam', loss=loss, metrics=metrics)
model.summary()

# [4] 학습
callbacks = [
    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, PATIENCE // 3), min_lr=1e-5, verbose=1),
]
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks, verbose=1)

# [5] 평가
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')
prob = model.predict(X_test, verbose=0)
y_pred = (prob.ravel() >= 0.5).astype(int) if TASK == 'binary' else prob.argmax(axis=1)
print(classification_report(y_test, y_pred, digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(cmap='Blues', xticks_rotation=45); plt.show()

# [6] 학습곡선
keys = [k for k in history.history if not k.startswith('val_') and k != 'learning_rate']
fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4)); axes = np.atleast_1d(axes)
for ax, k in zip(axes, keys):
    ax.plot(history.history[k], 'o-', ms=3, label='Train'); ax.plot(history.history['val_' + k], 'o-', ms=3, label='Validation')
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

> 교안(Lab4 L19_01) 설정: `MAX_LEN=200, EMBED_DIM=32, NUM_HEADS=2, FF_DIM=64`, encoder 1개, max pooling, Dropout 0.2. 결과 IMDB 0.8482, Reuters 0.7729. 원본 → [LABS.md 9-6](LABS.md#9-6-transformer-텍스트-전체-코드-l19_01-최종본-imdb--reuters-한-번에-실행)

[⬆ 맨 위로](#top)

### 9-C. 시계열 회귀 (LSTM, GRU, Transformer 중 선택)

**사용처:** CSV 시계열에서 과거 N개로 미래 H개 예측(ETTh1 등), 또는 입력 열 → 목표 열 예측(로봇팔 IK 등).
**바꿀 곳:** `CSV`, `FEATURES`, `TARGET`, `LOOKBACK`, `HORIZON`, `MODEL`, 분할 비율

```python
# ===== 바꿀 곳 =====
CSV = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'
FEATURES = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']   # 입력 열
TARGET = ['OT']                    # 맞힐 열 (여러 개 가능)
LOOKBACK, HORIZON = 96, 24         # 과거 몇 개 → 미래 몇 개
MODE = 'future'                    # 'future': 윈도우 뒤 HORIZON개 예측 / 'last': 윈도우 마지막 시점의 TARGET 예측(IK 방식)
MODEL = 'transformer'              # 'transformer' | 'lstm' | 'gru' | 'rnn'
CAUSAL = False                     # Decoder-only처럼 미래를 가리려면 True
POS, HEAD_DENSE = 'learned', 0     # 교안 IK처럼: 'sinusoidal', 64
SPLIT = (0.7, 0.15)                # train, val 비율 (나머지 test)
EPOCHS, BATCH, PATIENCE = 50, 64, 5
# ===================

# [1] 불러오기, 시간 순서 분할
df = pd.read_csv(CSV)
n = len(df); n_tr, n_va = int(n * SPLIT[0]), int(n * SPLIT[1])
tr, va, te = df[:n_tr], df[n_tr:n_tr + n_va], df[n_tr + n_va:]

# [2] 스케일링 (train으로만 fit)
x_scaler = StandardScaler().fit(tr[FEATURES]); y_scaler = StandardScaler().fit(tr[TARGET])
def scale(part):
    return x_scaler.transform(part[FEATURES]).astype('float32'), y_scaler.transform(part[TARGET]).astype('float32')

# [3] 윈도우
def make_windows(X, Y, lookback, horizon, mode):
    xs, ys = [], []
    if mode == 'future':
        for i in range(len(X) - lookback - horizon + 1):
            xs.append(X[i:i + lookback]); ys.append(Y[i + lookback:i + lookback + horizon].ravel())
    else:
        for i in range(len(X) - lookback + 1):
            xs.append(X[i:i + lookback]); ys.append(Y[i + lookback - 1])
    return np.array(xs), np.array(ys)

X_train, y_train = make_windows(*scale(tr), LOOKBACK, HORIZON, MODE)
X_val,   y_val   = make_windows(*scale(va), LOOKBACK, HORIZON, MODE)
X_test,  y_test  = make_windows(*scale(te), LOOKBACK, HORIZON, MODE)
print(X_train.shape, y_train.shape, X_test.shape)      # (샘플, LOOKBACK, 입력 열 수), (샘플, 출력 수)

# [4] 모델
class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.token_emb = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)        # [0, 1, ..., T-1]
        return self.token_emb(x) + self.pos_emb(positions)
    def compute_mask(self, x, mask=None):
        return keras.ops.not_equal(x, 0)                                 # PAD(0) 위치 False, 다음 층 call(mask=)로 전달


class ValueAndPositionEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        self.proj = layers.Dense(embed_dim)                              # 특성 F개 → d
        self.pos_emb = layers.Embedding(max_len, embed_dim)
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)
        return self.proj(x) + self.pos_emb(positions)


class SinusoidalPositionalEncoding(layers.Layer):
    """(B, T, d)에 sin/cos 고정 위치값을 더함. 학습 파라미터 없음 (교안 IK)"""
    def __init__(self, max_len, embed_dim, **kw):
        super().__init__(**kw)
        pos = np.arange(max_len)[:, None]
        i = np.arange(embed_dim)[None, :]
        angle = pos / np.power(10000, (2 * (i // 2)) / embed_dim)
        pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle)).astype('float32')   # 짝수 sin, 홀수 cos
        self.pe = keras.ops.convert_to_tensor(pe[None])                              # (1, max_len, d)
    def call(self, x):
        return x + self.pe[:, :keras.ops.shape(x)[1], :]


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, causal=False, **kw):
        super().__init__(**kw)
        self.supports_masking = True
        self.causal = causal
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(embed_dim)])
        self.norm1, self.norm2 = layers.LayerNormalization(), layers.LayerNormalization()
        self.drop1, self.drop2 = layers.Dropout(dropout), layers.Dropout(dropout)
    def call(self, x, mask=None):
        att_mask = keras.ops.expand_dims(mask, 1) if mask is not None else None   # (B,T) → (B,1,T): PAD 열 가림
        a = self.att(x, x, attention_mask=att_mask, use_causal_mask=self.causal)
        x = self.norm1(x + self.drop1(a))                                # Add & Norm
        return self.norm2(x + self.drop2(self.ffn(x)))                   # FFN → Add & Norm
    def compute_mask(self, x, mask=None):
        return mask


class MaskedGlobalMaxPooling1D(layers.Layer):
    def call(self, x, mask=None):
        if mask is not None:
            m = keras.ops.expand_dims(mask, -1)                          # (B,T,1)
            x = keras.ops.where(m, x, keras.ops.cast(-1e9, x.dtype))    # PAD는 최댓값 후보에서 제외
        return keras.ops.max(x, axis=1)
    def compute_mask(self, x, mask=None):
        return None

def build_transformer_ts(lookback, n_features, out_dim, embed_dim=64, num_heads=4, ff_dim=128,
                         num_layers=2, dropout=0.1, causal=False, summary='last', pos='learned', head_dense=0):
    inputs = Input(shape=(lookback, n_features))
    if pos == 'sinusoidal':                                   # 교안 IK: Dense 투영 + sin/cos 고정 위치
        x = layers.Dense(embed_dim)(inputs)
        x = SinusoidalPositionalEncoding(lookback, embed_dim)(x)
    else:                                                     # 학습형 위치 임베딩 (교안 시계열 decoder)
        x = ValueAndPositionEmbedding(lookback, embed_dim)(inputs)
    for _ in range(num_layers):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout, causal=causal)(x)
    if summary == 'last':
        x = layers.Lambda(lambda t: t[:, -1, :])(x)
    elif summary == 'avg':
        x = GlobalAveragePooling1D()(x)
    else:
        x = Flatten()(x)
    if head_dense: x = Dense(head_dense, activation='relu')(x)   # 교안 IK: Dense(64, relu)
    outputs = Dense(out_dim)(x)
    return keras.Model(inputs, outputs), 'mse', ['mae']

def build_rnn_ts(lookback, n_features, out_dim, cell='lstm', units=(64,), dropout=0.2):
    RNN = {'lstm': LSTM, 'gru': GRU, 'rnn': SimpleRNN}[cell]
    inputs = Input(shape=(lookback, n_features))
    x = inputs
    for i, u in enumerate(units):
        x = RNN(u, return_sequences=(i < len(units) - 1))(x)
    if dropout: x = Dropout(dropout)(x)
    outputs = Dense(out_dim)(x)
    return keras.Model(inputs, outputs), 'mse', ['mae']

if MODEL == 'transformer':
    model, loss, metrics = build_transformer_ts(LOOKBACK, X_train.shape[2], y_train.shape[1], causal=CAUSAL,
                                                pos=POS, head_dense=HEAD_DENSE)
else:
    model, loss, metrics = build_rnn_ts(LOOKBACK, X_train.shape[2], y_train.shape[1], cell=MODEL)
model.compile(optimizer=Adam(1e-3), loss=loss, metrics=metrics)
model.summary()

# [5] 학습
callbacks = [
    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, PATIENCE // 3), min_lr=1e-5, verbose=1),
]
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks, verbose=1)

# [6] 평가: 표준화 단위 + 원래 단위
print('Test (scaled) [mse, mae]:', model.evaluate(X_test, y_test, verbose=0))
pred = model.predict(X_test, verbose=0)
k = len(TARGET)
inv = lambda a: y_scaler.inverse_transform(a.reshape(-1, k)).reshape(a.shape)
pred_o, true_o = inv(pred), inv(y_test)
print('MAE (원래 단위):', mean_absolute_error(true_o.ravel(), pred_o.ravel()))
print('RMSE(원래 단위):', np.sqrt(mean_squared_error(true_o.ravel(), pred_o.ravel())))
if MODE == 'last' and k > 1:
    print('열별 MAE:', dict(zip(TARGET, np.abs(true_o - pred_o).mean(axis=0).round(4))))

# [7] 학습곡선
keys = [k for k in history.history if not k.startswith('val_') and k != 'learning_rate']
fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4)); axes = np.atleast_1d(axes)
for ax, k in zip(axes, keys):
    ax.plot(history.history[k], 'o-', ms=3, label='Train'); ax.plot(history.history['val_' + k], 'o-', ms=3, label='Validation')
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# [8] 예측 그림 (샘플 0)
plt.figure(figsize=(12, 4))
plt.plot(true_o[:300, 0] if MODE == 'last' else true_o[0], label='True')
plt.plot(pred_o[:300, 0] if MODE == 'last' else pred_o[0], '--', label='Pred')
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

> **교안 IK(L19_03) 설정으로 바꾸기:** `CSV = BASE + 'datasetIRB2400.csv'` (1-2의 BASE), `FEATURES = ['x', 'y', 'z', 'yaw', 'pitch', 'roll']`, `TARGET = ['q1_out', 'q2_out', 'q3_out', 'q4_out', 'q5_out', 'q6_out']`, `LOOKBACK = 30`, `MODE = 'last'`, `POS, HEAD_DENSE = 'sinusoidal', 64`. 열 이름이 다르면 `df.columns`로 확인. (교안 결과: 전체 MAE 1.2858, 과적합 경향)
>
> 교안 원본: IK Transformer → [LABS.md 9-8](LABS.md#9-8-ik-transformer-전체-코드-l19_03-최종본-한-번에-실행), Decoder-only 시계열(teacher forcing, 자기회귀 추론) → [LABS.md 9-9](LABS.md#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지), Encoder-Decoder → [LABS.md 9-11](LABS.md#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지)

[⬆ 맨 위로](#top)

### 9-D. 표 데이터 분류, 회귀 (MLP)

**사용처:** CSV 표 데이터. 목표 열이 정수 몇 종류면 분류, 실수면 회귀로 자동 판단(직접 지정 가능).
**바꿀 곳:** `CSV`, `TARGET`, `DROP_COLS`, `CAT_COLS`, `TASK`

```python
# ===== 바꿀 곳 =====
CSV = None                         # 내 파일 경로. None이면 확인용으로 sklearn breast cancer 사용
TARGET, DROP_COLS, CAT_COLS = 'target', [], []
TASK = 'auto'                      # 'auto' | 'binary' | 'multi' | 'regression'
HIDDEN, DROPOUT = (64, 32), 0.2
TEST, VAL = 0.2, 0.2
EPOCHS, BATCH, PATIENCE = 100, 32, 10
# ===================

if CSV is None:
    from sklearn.datasets import load_breast_cancer
    _d = load_breast_cancer(as_frame=True); df = _d.frame          # 열 30개 + 'target'
else:
    df = pd.read_csv(CSV)
df = df.dropna(subset=[TARGET])
X = pd.get_dummies(df.drop(columns=[TARGET] + DROP_COLS), columns=CAT_COLS).astype('float32')
y = df[TARGET].values
if TASK == 'auto':
    is_cls = df[TARGET].dtype == object or (np.issubdtype(y.dtype, np.integer) and len(np.unique(y)) <= 20)
    TASK = ('binary' if len(np.unique(y)) == 2 else 'multi') if is_cls else 'regression'
if TASK != 'regression':
    y = LabelEncoder().fit_transform(y)
print('TASK =', TASK)

strat = y if TASK != 'regression' else None
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=TEST, random_state=42, stratify=strat)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=VAL / (1 - TEST), random_state=42,
                                                  stratify=y_tmp if strat is not None else None)
X_train = X_train.fillna(X_train.mean()); X_val = X_val.fillna(X_train.mean()); X_test = X_test.fillna(X_train.mean())
x_scaler = StandardScaler(); X_train = x_scaler.fit_transform(X_train); X_val = x_scaler.transform(X_val); X_test = x_scaler.transform(X_test)
if TASK == 'regression':
    y_scaler = StandardScaler(); y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
else:
    y_train_s, y_val_s = y_train, y_val

def output_setup(task, num_classes=None, out_dim=1):
    """task: 'binary' | 'multi' | 'regression'. 반환: (마지막 층, loss, metrics)"""
    if task == 'binary':
        return layers.Dense(1, activation='sigmoid'), 'binary_crossentropy', ['accuracy']
    if task == 'multi':
        return layers.Dense(num_classes, activation='softmax'), 'sparse_categorical_crossentropy', ['accuracy']
    return layers.Dense(out_dim), 'mse', ['mae']

def build_mlp(input_dim, task, num_classes=None, out_dim=1, hidden=(64, 32), dropout=0.2):
    out_layer, loss, metrics = output_setup(task, num_classes, out_dim)
    model = Sequential([Input(shape=(input_dim,))])
    for units in hidden:
        model.add(Dense(units, activation='relu'))
        if dropout: model.add(Dropout(dropout))
    model.add(out_layer)
    return model, loss, metrics

NUM_CLASSES = len(np.unique(y_train)) if TASK != 'regression' else None
model, loss, metrics = build_mlp(X_train.shape[1], TASK, NUM_CLASSES, hidden=HIDDEN, dropout=DROPOUT)
model.compile(optimizer='adam', loss=loss, metrics=metrics)
callbacks = [
    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, PATIENCE // 3), min_lr=1e-5, verbose=1),
]
history = model.fit(X_train, y_train_s, validation_data=(X_val, y_val_s),
                    epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks, verbose=1)

if TASK == 'regression':
    pred = y_scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
    print('MAE:', mean_absolute_error(y_test, pred), 'RMSE:', np.sqrt(mean_squared_error(y_test, pred)), 'R2:', r2_score(y_test, pred))
else:
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')
    prob = model.predict(X_test, verbose=0)
    y_pred = (prob.ravel() >= 0.5).astype(int) if TASK == 'binary' else prob.argmax(axis=1)
    print(classification_report(y_test, y_pred, digits=4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(cmap='Blues', xticks_rotation=45); plt.show()
keys = [k for k in history.history if not k.startswith('val_') and k != 'learning_rate']
fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4)); axes = np.atleast_1d(axes)
for ax, k in zip(axes, keys):
    ax.plot(history.history[k], 'o-', ms=3, label='Train'); ax.plot(history.history['val_' + k], 'o-', ms=3, label='Validation')
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

> 중간고사 기출(이진 분류 breast cancer, 회귀 concrete)도 이 템플릿으로 풀립니다. 원래 정답 코드 → [LABS.md 1장](LABS.md#1-중간고사-기출-문제-분석-문제-구성-조건-정답-코드)

[⬆ 맨 위로](#top)

### 9-E. CLIP zero-shot 분류 (학습 없음)

**사용처:** "CLIP으로 이미지를 분류하라", "프롬프트를 바꿔 비교하라". 학습이 없어 빠릅니다.
**바꿀 곳:** `IMAGES`(경로 또는 URL), `CLASSES`, `TEMPLATE`

```python
# !pip install -q transformers     (Colab에는 보통 설치돼 있음)
import torch, requests
from io import BytesIO
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ===== 바꿀 곳 =====
IMAGES = ['https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg']   # 경로 또는 URL
CLASSES = ['cat', 'dog', 'car']
TEMPLATE = 'a photo of a {}.'
# ===================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

def load(p):
    if p.startswith('http'):
        return Image.open(BytesIO(requests.get(p, headers={'User-Agent': 'Mozilla/5.0'}).content)).convert('RGB')
    return Image.open(p).convert('RGB')
imgs = [load(p) for p in IMAGES]
texts = [TEMPLATE.format(c) for c in CLASSES]

inputs = proc(text=texts, images=imgs, return_tensors='pt', padding=True).to(device)
with torch.no_grad():
    out = model(**inputs)
probs = out.logits_per_image.softmax(dim=-1).cpu().numpy()     # (이미지 수, 클래스 수)
# logits = logit_scale.exp() × cos(이미지, 텍스트). 직접 보려면:
# img_e = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True); txt_e = out.text_embeds / ...; cos = img_e @ txt_e.T

for i, p in enumerate(probs):
    order = p.argsort()[::-1]
    print(IMAGES[i], [(CLASSES[j], round(float(p[j]), 4)) for j in order])
    plt.imshow(imgs[i]); plt.title(f'{CLASSES[order[0]]} ({p[order[0]]:.2f})'); plt.axis('off'); plt.show()
```

> SigLIP, BLIP 캡션, Florence-2 등 다른 VLM 원본 코드 → [LABS.md 9-16 ~ 9-18](LABS.md#9-16-vlm-lab-1-clip--siglip-전체-코드-zero-shot-classification-최종본)

[⬆ 맨 위로](#top)

### 9-F. 생성 모델 (VAE, DCGAN)

**사용처:** VAE, GAN을 직접 학습하라는 문제. 커스텀 `train_step`이 필요해 실습 원본을 그대로 쓰는 게 안전합니다. 바꿀 곳은 데이터셋(`mnist` → `fashion_mnist`), `LATENT_DIM`, `EPOCHS` 정도입니다.

| 모델 | 원본 전체 코드 | 변형 대비 |
|---|---|---|
| VAE (MNIST) | [LABS.md 9-19](LABS.md#9-19-vae-전체-코드-vae-mnist-완성본-한-번에-실행) | [LABS.md 10-14](LABS.md#10-14-vae-변형-출제-대비-fashion-mnist-latent_dim-β-vae-conv-vae-cvae) |
| DCGAN (MNIST) | [LABS.md 9-20](LABS.md#9-20-gan-dcgan-전체-코드-mnist-한-번에-실행) | [LABS.md 10-15](LABS.md#10-15-gan-dcgan-변형-출제-대비-fashion-mnist-cifar-10-latent_dim-label-smoothing-keras-model-gan-cgan-latent-arithmetic) |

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
| `Unknown layer: 'TransformerBlock'` (load_model) | 커스텀 층 | `custom_objects={...}` (6-4) |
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
