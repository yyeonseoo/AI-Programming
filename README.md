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
- **기말 범위 실습 노트북 20개 전체 코드**는 [10장](#10-실습-코드-전체-교수님-노트북-그대로-부분별로-골라-쓰기)에 소제목 단위로 있습니다(데이터, 클래스, 학습, 평가를 골라 복사).
- 실습별 상세 설명, 변형 대비, 직접 해보기 정답은 [LABS.md](LABS.md)에 있습니다.
- 기출 대비 문제 풀이는 [14장](#14-기출-대비)에 있습니다.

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
  - [2-1. 공통 (shape, 자료형, 값 범위, 라벨 분포)](#2-1-공통-shape-자료형-값-범위-라벨-분포)
  - [2-2. 이미지 데이터](#2-2-이미지-데이터)
  - [2-3. 텍스트 데이터 (IMDB, Reuters)](#2-3-텍스트-데이터-imdb-reuters)
  - [2-4. 표 데이터 (CSV)](#2-4-표-데이터-csv)
  - [2-5. 시계열 데이터 (ETTh1 등)](#2-5-시계열-데이터-etth1-등)
- **[3. 데이터 분할](#3-데이터-분할)**
  - [3-1. 랜덤 분할 (표, 이미지, 텍스트)](#3-1-랜덤-분할-표-이미지-텍스트)
  - [3-2. 시간 순서 분할 (시계열)](#3-2-시간-순서-분할-시계열)
  - [3-3. validation_data vs validation_split](#3-3-validation_data-vs-validation_split)
  - [3-4. 중간고사 방식 분할 (8:2, 6:2:2 두 번 분할, 비율 표)](#3-4-중간고사-방식-분할-82-622-두-번-분할-비율-표)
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
  - [9-E. 나머지 유형 (10장 실습 코드로)](#9-e-나머지-유형-10장-실습-코드로)
- **[10. 실습 코드 전체 (교수님 노트북 그대로, 부분별로 골라 쓰기)](#10-실습-코드-전체-교수님-노트북-그대로-부분별로-골라-쓰기)**
  - [10-1. L14_01 MNIST FC → Basic CNN → Deeper CNN (Lab3)](#10-1-l14_01-mnist-fc--basic-cnn--deeper-cnn-lab3)
  - [10-2. L14_02 CIFAR-10 CNN + TensorBoard (Lab3)](#10-2-l14_02-cifar-10-cnn--tensorboard-lab3)
  - [10-3. L16 IMDB LSTM 감정 분류](#10-3-l16-imdb-lstm-감정-분류)
  - [10-4. L19_01 Transformer Encoder 텍스트 분류 IMDB, Reuters (Lab4)](#10-4-l19_01-transformer-encoder-텍스트-분류-imdb-reuters-lab4)
  - [10-5. L19_02 ViT 전이학습 CIFAR-10 (Lab4)](#10-5-l19_02-vit-전이학습-cifar-10-lab4)
  - [10-6. L19_03 Transformer Encoder 역기구학 IK (Lab4)](#10-6-l19_03-transformer-encoder-역기구학-ik-lab4)
  - [10-7. L19_04a Transformer Decoder-only 시계열 Direct (Lab4)](#10-7-l19_04a-transformer-decoder-only-시계열-direct-lab4)
  - [10-8. L19_04b Transformer Decoder-only 시계열 Residual (Lab4)](#10-8-l19_04b-transformer-decoder-only-시계열-residual-lab4)
  - [10-9. L19_05 Transformer Encoder-Decoder 시계열 (Lab4)](#10-9-l19_05-transformer-encoder-decoder-시계열-lab4)
  - [10-10. L19_FS_01 Patch Transformer 단변량 (Lab4 Further Study)](#10-10-l19_fs_01-patch-transformer-단변량-lab4-further-study)
  - [10-11. L19_FS_02 Patch Transformer 다변량 Channel Independence](#10-11-l19_fs_02-patch-transformer-다변량-channel-independence)
  - [10-12. L19_FS_03 Patch Transformer 다변량 CI + RevIN](#10-12-l19_fs_03-patch-transformer-다변량-ci--revin)
  - [10-13. L20 I-JEPA 자기지도학습 CIFAR-10](#10-13-l20-i-jepa-자기지도학습-cifar-10)
  - [10-14. L21_01 CLIP, SigLIP zero-shot 분류](#10-14-l21_01-clip-siglip-zero-shot-분류)
  - [10-15. L21_02 BLIP 캡션, VQA](#10-15-l21_02-blip-캡션-vqa)
  - [10-16. L21_03 Florence-2 캡션, 객체 검출, grounding](#10-16-l21_03-florence-2-캡션-객체-검출-grounding)
  - [10-17. L22 VAE MNIST](#10-17-l22-vae-mnist)
  - [10-18. L23_01 DCGAN MNIST](#10-18-l23_01-dcgan-mnist)
  - [10-19. L23_02 ProGAN 사전학습 모델](#10-19-l23_02-progan-사전학습-모델)
  - [10-20. L24 VQ-VAE 이미지 토큰](#10-20-l24-vq-vae-이미지-토큰)
- **[11. 자주 나는 오류와 해결](#11-자주-나는-오류와-해결)**
- **[12. 시험 전 체크리스트](#12-시험-전-체크리스트)**
- **[13. 실습 설명, 변형 대비 (LABS.md)](#13-실습-설명-변형-대비-labsmd)**
- **[14. 기출 대비](#14-기출-대비)**
  - [14-1. Fashion-MNIST CNN (실시간 증강, Weight decay, 과적합 억제, 혼동행렬)](#14-1-fashion-mnist-cnn-실시간-증강-weight-decay-과적합-억제-혼동행렬)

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

**사용처:** 불러온 직후. shape, 라벨 종류, 값 범위를 보고 어떤 전처리, 어떤 출력층이 필요한지 정합니다. 문제에서 "데이터를 확인/시각화하라"고 하면 아래에서 데이터 종류에 맞는 블록을 고릅니다.

> 셀에서 여러 줄을 쓰면 **마지막 줄만** 화면에 출력됩니다. 다 보고 싶으면 `print()`로 감싸세요.

### 2-1. 공통 (shape, 자료형, 값 범위, 라벨 분포)

```python
print('X_train:', X_train.shape, X_train.dtype)            # (개수, ...) 모양과 자료형 (uint8 = 0~255 정수)
print('X_test :', X_test.shape)
print('값 범위:', X_train.min(), '~', X_train.max())         # 0~255면 /255 필요, 0~1이면 이미 정규화됨
print('라벨 예시:', y_train[:10])                           # 정수면 sparse loss, 원핫이면 categorical
classes, counts = np.unique(y_train, return_counts=True)    # 라벨 종류와 개수
print('클래스 수:', len(classes))                           # → 마지막 Dense 유닛 수
print(dict(zip(classes, counts)))                           # 클래스별 개수 (불균형 확인)

# 라벨 분포 막대그래프
plt.figure(figsize=(8, 3))
plt.bar(classes, counts)                                    # x: 클래스 번호, y: 개수
plt.xticks(classes)                                         # x축에 모든 클래스 번호 표시
plt.xlabel('Class'); plt.ylabel('Count'); plt.title('Label distribution')
plt.show()
```

[⬆ 맨 위로](#top)

### 2-2. 이미지 데이터

**① 앞 N장 격자로 보기 (2×5)**

```python
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',       # ◀ Fashion-MNIST 이름
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
# MNIST: [str(i) for i in range(10)]
# CIFAR-10: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

plt.figure(figsize=(12, 5))                       # 그림 전체 크기
for i in range(10):                               # ◀ 앞 10장 (개수 바꾸면 subplot 행열도 같이)
    plt.subplot(2, 5, i + 1)                      # 2행 5열 격자의 i+1번째 칸
    img = X_train[i].squeeze()                    # (28,28,1) → (28,28). 컬러 (32,32,3)은 그대로
    plt.imshow(img, cmap='gray' if img.ndim == 2 else None)   # 흑백이면 회색조, 컬러면 원래 색
    plt.title(f'{y_train[i]}: {CLASS_NAMES[int(y_train[i])]}', fontsize=9)   # 라벨 번호와 이름
    plt.axis('off')                               # 눈금 숨기기
plt.tight_layout(); plt.show()
```

**② 클래스마다 한 장씩 보기**

```python
plt.figure(figsize=(12, 5))
for c in range(len(CLASS_NAMES)):                 # 클래스 0~9
    idx = np.where(y_train.ravel() == c)[0][0]    # 라벨이 c인 첫 번째 이미지 위치
    plt.subplot(2, 5, c + 1)
    img = X_train[idx].squeeze()
    plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
    plt.title(CLASS_NAMES[c], fontsize=9); plt.axis('off')
plt.tight_layout(); plt.show()
```

**③ 클래스마다 여러 장 (행 = 클래스, 열 = 샘플)**

```python
N_PER_CLASS = 5                                           # ◀ 클래스당 장수
plt.figure(figsize=(N_PER_CLASS * 1.5, len(CLASS_NAMES) * 1.5))
for c in range(len(CLASS_NAMES)):
    idxs = np.where(y_train.ravel() == c)[0][:N_PER_CLASS] # 라벨이 c인 이미지 앞 5개
    for j, idx in enumerate(idxs):
        plt.subplot(len(CLASS_NAMES), N_PER_CLASS, c * N_PER_CLASS + j + 1)
        img = X_train[idx].squeeze()
        plt.imshow(img, cmap='gray' if img.ndim == 2 else None); plt.axis('off')
        if j == 0: plt.title(CLASS_NAMES[c], fontsize=8, loc='left')   # 줄 첫 칸에 클래스 이름
plt.tight_layout(); plt.show()
```

**④ 이미지 한 장의 픽셀 값 숫자로 보기 (L14_01)**

```python
image = X_train[0].squeeze()                  # 첫 이미지 (28, 28)
for row in image:                             # 한 행씩
    print(" ".join(f"{int(value):3d}" for value in row))   # 0~255를 3칸 폭으로 (정규화 후면 value*255)
```

**⑤ 픽셀 값 분포 히스토그램 (정규화 전후 확인)**

```python
plt.figure(figsize=(6, 3))
plt.hist(X_train[:1000].ravel(), bins=50)     # 앞 1000장의 모든 픽셀을 한 줄로 펴서 분포
plt.xlabel('Pixel value'); plt.ylabel('Count'); plt.title('Pixel value distribution')
plt.show()
print('평균:', X_train.mean(), '표준편차:', X_train.std())
```

**⑥ 클래스별 평균 이미지**

```python
plt.figure(figsize=(12, 5))
for c in range(len(CLASS_NAMES)):
    mean_img = X_train[y_train.ravel() == c].mean(axis=0).squeeze()   # 클래스 c 이미지들의 픽셀 평균
    plt.subplot(2, 5, c + 1)
    plt.imshow(mean_img, cmap='gray' if mean_img.ndim == 2 else None)
    plt.title(f'mean: {CLASS_NAMES[c]}', fontsize=9); plt.axis('off')
plt.tight_layout(); plt.show()
```

**⑦ 컬러 이미지 채널별 평균 (CIFAR)**

```python
print('채널별 평균 (R, G, B):', X_train.mean(axis=(0, 1, 2)))   # 개수, 가로, 세로 축으로 평균 → 채널 3개
print('채널별 표준편차:', X_train.std(axis=(0, 1, 2)))
```

[⬆ 맨 위로](#top)

### 2-3. 텍스트 데이터 (IMDB, Reuters)

```python
# ① 기본 정보 (L16): pad_sequences 전 원본 리스트 상태에서
print("Train samples:", len(X_train))
print("Test samples:", len(X_test))
print("First label:", y_train[0])                          # IMDB: 0 부정, 1 긍정
print("First review length:", len(X_train[0]))             # 리뷰마다 길이가 다름
print("First 20 word indices:", X_train[0][:20])           # 단어가 번호로 되어 있음

# ② 리뷰 길이 분포 → MAX_LEN 정할 때
lens = np.array([len(s) for s in X_train])                 # 리뷰마다 단어 수
print('평균:', lens.mean(), '중앙값:', np.median(lens), '최대:', lens.max())
print('90% 길이:', np.percentile(lens, 90))                 # 90%의 리뷰가 이 길이 이하
print('MAX_LEN=200보다 긴 비율:', (lens > 200).mean())      # 잘리는 리뷰 비율
plt.figure(figsize=(8, 3))
plt.hist(lens, bins=50)                                     # 길이 히스토그램
plt.axvline(200, color='r', linestyle='--', label='MAX_LEN=200')   # ◀ 정한 길이 표시
plt.xlabel('Review length (words)'); plt.ylabel('Count'); plt.legend(); plt.show()

# ③ 라벨 분포 (Reuters는 46개 클래스, 불균형 큼)
classes, counts = np.unique(y_train, return_counts=True)
print('클래스 수:', len(classes))
plt.figure(figsize=(12, 3)); plt.bar(classes, counts); plt.xlabel('Class'); plt.ylabel('Count'); plt.show()

# ④ 번호를 단어로 되돌려 실제 문장 보기 (IMDB)
word_index = keras.datasets.imdb.get_word_index()           # 단어 → 번호 (reuters면 reuters.get_word_index())
inv = {i + 3: w for w, i in word_index.items()}             # 번호 → 단어 (0 PAD, 1 시작, 2 OOV 때문에 3칸 밀림)
print(' '.join(inv.get(i, '?') for i in X_train[0] if i > 2))   # 특수 번호(0,1,2) 빼고 출력

# ⑤ 클래스별 평균 길이 (긍정/부정 리뷰 길이 차이)
for c in np.unique(y_train):
    print(c, '평균 길이:', lens[y_train == c].mean())
```

[⬆ 맨 위로](#top)

### 2-4. 표 데이터 (CSV)

**① 기본 정보**

```python
print(df.shape)                       # (행, 열)
df.head()                             # 앞 5행 (df.tail() 뒤 5행)
df.info()                             # 열별 자료형, 결측 아닌 개수 (Non-Null < 행 수면 결측 있음)
print(df.describe())                  # 수치 열 통계: 평균, 표준편차, 최소, 최대, 사분위
print(df.columns.tolist())            # 열 이름 목록
print(df.dtypes)                      # 자료형 (object = 문자열 → 원핫이나 LabelEncoder 필요)
print(df.isnull().sum())              # 열별 결측치 개수
print(df.duplicated().sum())          # 완전히 같은 행 개수
print(df.nunique())                   # 열별 고유값 개수 (적으면 범주형일 가능성)
TARGET = 'target'                     # ◀ 목표 열
print(df[TARGET].value_counts())                  # 라벨 분포 (분류)
print(df[TARGET].value_counts(normalize=True))    # 비율로
```

**② 상관관계 히트맵**

```python
corr = df.corr(numeric_only=True)                 # 수치 열끼리 상관계수 (-1~1). 문자열 열은 자동 제외
print(corr[TARGET].sort_values(ascending=False))  # 목표 열과 관련 큰 순서
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)   # 칸에 숫자, 음수 파랑 양수 빨강
plt.show()
```

**③ 열별 분포 히스토그램 (전체 열 한 번에)**

```python
df.hist(figsize=(14, 10), bins=30)                # 수치 열마다 히스토그램 하나씩
plt.tight_layout(); plt.show()
```

**④ 클래스별 분포 비교 (분류)**

```python
COL = 'plasma'                                    # ◀ 비교할 열
plt.figure(figsize=(6, 4))
for c in sorted(df[TARGET].unique()):             # 클래스마다
    plt.hist(df[df[TARGET] == c][COL], bins=30, histtype='step', linewidth=2, label=f'class {c}')   # 선으로 겹쳐 그림
plt.xlabel(COL); plt.legend(); plt.show()

# 박스플롯: 클래스별 중앙값, 범위, 이상치
sns.boxplot(data=df, x=TARGET, y=COL); plt.show()
```

**⑤ 산점도 행렬, 산점도**

```python
sns.pairplot(df, hue=TARGET)                      # 모든 수치 열 쌍의 산점도, 대각선은 분포. hue: 클래스별 색
plt.show()
# 회귀에서 입력 하나와 목표의 관계
plt.scatter(df['cement'], df[TARGET], s=5, alpha=0.5)   # ◀ x 열
plt.xlabel('cement'); plt.ylabel(TARGET); plt.show()
```

**⑥ 회귀 목표값 분포**

```python
plt.hist(df[TARGET], bins=50); plt.xlabel(TARGET); plt.title('Target distribution'); plt.show()
print(df[TARGET].describe())                      # 평균, 범위 → MAE가 어느 정도면 괜찮은지 감 잡기
```

[⬆ 맨 위로](#top)

### 2-5. 시계열 데이터 (ETTh1 등)

```python
df = pd.read_csv("https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv")   # ◀
df['date'] = pd.to_datetime(df['date'])           # 문자열 날짜 → 날짜 자료형
print(df.shape); print(df.head())
print('기간:', df['date'].min(), '~', df['date'].max())   # 시작, 끝
print(df.describe())

TARGET = 'OT'                                     # ◀ 예측할 열

# ① 목표 열 전체 그래프
plt.figure(figsize=(14, 3))
plt.plot(df['date'], df[TARGET], linewidth=0.5)
plt.title(f'{TARGET} over time'); plt.xlabel('Date'); plt.show()

# ② 앞부분 일부만 확대 (패턴, 주기 보기)
plt.figure(figsize=(14, 3))
plt.plot(df['date'][:24 * 14], df[TARGET][:24 * 14])   # ◀ 1시간 단위면 24*14 = 2주
plt.title(f'{TARGET} (first 2 weeks)'); plt.show()

# ③ 모든 열을 칸마다 따로
cols = [c for c in df.columns if c != 'date']
fig, axes = plt.subplots(len(cols), 1, figsize=(14, 2 * len(cols)), sharex=True)
for ax, c in zip(axes, cols):
    ax.plot(df['date'], df[c], linewidth=0.5); ax.set_ylabel(c)
plt.tight_layout(); plt.show()

# ④ 이동평균 (추세 보기)
plt.figure(figsize=(14, 3))
plt.plot(df['date'], df[TARGET], linewidth=0.3, alpha=0.5, label='raw')
plt.plot(df['date'], df[TARGET].rolling(24 * 7).mean(), label='7-day mean')   # ◀ 창 크기
plt.legend(); plt.show()

# ⑤ train / val / test 구간 색으로 표시 (시간 순서 분할 확인)
n = len(df); train_end, val_end = int(n * 0.70), int(n * 0.85)   # ◀ 비율
plt.figure(figsize=(14, 3))
plt.plot(df['date'][:train_end], df[TARGET][:train_end], label='train')
plt.plot(df['date'][train_end:val_end], df[TARGET][train_end:val_end], label='val')
plt.plot(df['date'][val_end:], df[TARGET][val_end:], label='test')
plt.legend(); plt.show()

# ⑥ 열끼리 상관관계
sns.heatmap(df[cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1); plt.show()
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

### 3-4. 중간고사 방식 분할 (8:2, 6:2:2 두 번 분할, 비율 표)

**사용처:** "train / val / test로 나누시오", "검증 데이터를 따로 두시오". 중간고사 문서(MIDTERM.md 6장)와 같은 코드입니다.

#### ① train : test = 8 : 2

**사용처:** "학습/테스트 데이터를 8:2로 나누시오"
**목적:** 학습에 쓰지 않은 데이터로 일반화 성능 평가
**검색 키워드:** 분할, train_test_split, 8:2, test_size, stratify, random_state, shuffle, 학습 테스트 나누기

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # test 비율 (정수를 주면 개수, 예: test_size=10000)
    shuffle=True,         # 기본값 True (섞은 뒤 분할)
    random_state=42,      # 재현성 (같은 숫자면 매번 같은 분할)
    stratify=y            # 분류 문제: 클래스 비율 유지 (회귀에서는 빼기)
)
print(X_train.shape, X_test.shape)
```

> **반환 순서:** `X_train, X_test, y_train, y_test` (X 두 개 먼저, y 두 개 나중)


#### ② train : val : test = 6 : 2 : 2 (두 번 분할)

**사용처:** "검증 데이터를 따로 두시오", 11강 Ames
**목적:** val로 모델/하이퍼파라미터 선택, test는 마지막 평가에 한 번만 사용
**검색 키워드:** 검증 분리, validation, 6:2:2, 두 번 분할, train val test, 64:16:20, 70:15:15

```python
# 1차: 전체의 20%를 test로
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    # stratify=y,            # 분류 문제면 주석 해제 (클래스 비율 유지)
)
# 2차: 남은 80% 중 25% = 전체의 20%를 val로
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,          # 0.2 / 0.8
    random_state=42,
    # stratify=y_train_val,  # 분류 문제면 주석 해제
)

print(len(X_train), len(X_val), len(X_test))
# 실제 비율 확인 (:.0% → 백분율, 소수점 없이)
print(f'{len(X_train)/len(X):.0%} : {len(X_val)/len(X):.0%} : {len(X_test)/len(X):.0%}')
```

**두 번째 test_size 계산법:** `val비율 / (1 - test비율)`

| 원하는 비율 | 1차 test_size | 2차 test_size |
|---|---|---|
| 60 : 20 : 20 | 0.2 | 0.2 / 0.8 = **0.25** |
| 64 : 16 : 20 (11강 기구학) | 0.2 | **0.2** (남은 80%의 20% = 16%) |
| 70 : 15 : 15 | 0.15 | 0.15 / 0.85 ≈ **0.1765** |
| 80 : 10 : 10 | 0.1 | 0.1 / 0.9 ≈ **0.1111** |

분류 문제라면 두 번 모두 `stratify=y`, `stratify=y_train_val`을 넣습니다.


#### ③ 이미 train / test가 나뉜 데이터에서 val만 떼기 (Keras 내장 데이터셋)

```python
# load_data()가 이미 train / test로 나눠서 줌 → train만 다시 둘로
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,        # train의 20%를 val로 (Fashion-MNIST: 60000 → 48000 / 12000)
    random_state=42,
    stratify=y_train,     # 분류: 클래스 비율 유지
)
# 주의: X_train에 덮어쓰므로 이 셀을 두 번 실행하면 또 나뉨. 다시 하려면 불러오기 셀부터
print(len(X_train), len(X_val), len(X_test))
```

#### ④ fit에서 자동으로 떼기 (validation_split)

```python
# 따로 나누지 않고 fit이 train의 '마지막' 25%를 val로 사용 (14강 CNN, 16강 LSTM, 19강 텍스트 방식)
history = model.fit(X_train, y_train, validation_split=0.25, epochs=30, batch_size=128)
# 8:2로 나눈 뒤 validation_split=0.25면 최종 6:2:2
```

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

### 9-E. 나머지 유형 (10장 실습 코드로)

| 유형 | 실습 코드 |
|---|---|
| CIFAR-10 CNN + TensorBoard | [10-2](#10-2-l14_02-cifar-10-cnn--tensorboard-lab3) |
| ViT 전이학습 | [10-5](#10-5-l19_02-vit-전이학습-cifar-10-lab4) |
| 시계열 Decoder-only (teacher forcing, 자기회귀 예측) | [10-7](#10-7-l19_04a-transformer-decoder-only-시계열-direct-lab4) Direct, [10-8](#10-8-l19_04b-transformer-decoder-only-시계열-residual-lab4) Residual |
| 시계열 Encoder-Decoder | [10-9](#10-9-l19_05-transformer-encoder-decoder-시계열-lab4) |
| Patch Transformer | [10-10](#10-10-l19_fs_01-patch-transformer-단변량-lab4-further-study), [10-11](#10-11-l19_fs_02-patch-transformer-다변량-channel-independence), [10-12](#10-12-l19_fs_03-patch-transformer-다변량-ci--revin) |
| I-JEPA | [10-13](#10-13-l20-i-jepa-자기지도학습-cifar-10) |
| CLIP, SigLIP / BLIP / Florence-2 | [10-14](#10-14-l21_01-clip-siglip-zero-shot-분류), [10-15](#10-15-l21_02-blip-캡션-vqa), [10-16](#10-16-l21_03-florence-2-캡션-객체-검출-grounding) |
| VAE | [10-17](#10-17-l22-vae-mnist) |
| DCGAN / ProGAN | [10-18](#10-18-l23_01-dcgan-mnist), [10-19](#10-19-l23_02-progan-사전학습-모델) |
| VQ-VAE | [10-20](#10-20-l24-vq-vae-이미지-토큰) |
| 표 데이터 분류, 회귀 (중간고사 유형) | [LABS 1-2](LABS.md#1-2-이진-분류-정답-코드-q1-breast-cancer-binary-classification), [1-3](LABS.md#1-3-회귀-정답-코드-q2-concrete-regression-원래-단위-mae), [MIDTERM.md 14장](MIDTERM.md#14-기출-유형별-완성-템플릿) |

[⬆ 맨 위로](#top)

## 10. 실습 코드 전체 (교수님 노트북 그대로, 부분별로 골라 쓰기)

> 기말 범위 노트북 전부를 **교수님 코드 그대로** 옮겼습니다. 노트북의 소제목 단위로 나눠 두었으니 필요한 부분만 복사해 씁니다(데이터만, 클래스만, 학습만 등).
> 문제 조건에 맞춰 바꾸는 자리(상수, 데이터, 입력 shape, 출력층, epochs, batch, patience, 학습률, 프롬프트 등)에 `# ◀` 표시를 붙였습니다.
> 셀은 위에서부터 순서대로 실행해야 앞에서 만든 변수를 뒤에서 씁니다. 각 실습의 상세 설명, 변형 대비, 직접 해보기 정답은 [LABS.md](LABS.md)에 있습니다.

### 10-1. L14_01 MNIST FC → Basic CNN → Deeper CNN (Lab3)

노트북: `L14_01_CNN.ipynb`

#### 1.1 Dataset 불러오기

```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()   # ◀

print('Train size:', X_train.shape[0])
print('Test size:', X_test.shape[0])
print(X_train.shape)
print(X_test.shape)
```

#### 1.2 Pixel 값 확인

```python
image = X_train[0]

for row in image:
    print(" ".join(f"{value:3d}" for value in row))
```

#### 1.3 Input Scaling

```python
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
```

#### 1.4 Label Encoding

```python
from tensorflow.keras.utils import to_categorical

y_train_onehot = to_categorical(y_train, 10)
y_test_onehot = to_categorical(y_test, 10)

print("Original label:", y_train[0])
print("One-hot label:", y_train_onehot[0])
```

#### 2.1 Image Flattening

```python
X_train = X_train.reshape(-1, 28 * 28)
X_test = X_test.reshape(-1, 28 * 28)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
```

#### 2.2 FC Network 구성

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential([
    Input(shape=(784,)),   # ◀
    Dense(512, activation="relu"),   # ◀
    Dense(10, activation="softmax")   # ◀
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

#### 2.3 FC Network 학습

```python
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,   # ◀
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "mnist_fc_best.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=200,   # ◀
    callbacks=[early_stopping, checkpoint],
    verbose=1
)
```

#### 2.4 FC Network 평가

```python
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
```

#### 2.5 Learning Curve

```python
import matplotlib.pyplot as plt

plt.plot(history.history["loss"],
         label="Training Loss")   # ◀
plt.plot(history.history["val_loss"],
         label="Validation Loss")   # ◀

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
```

#### 3.1 Image Shape 복원

```python
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
```

#### 3.2 Basic CNN 구성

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
    Input(shape=(28, 28, 1)),   # ◀

    Conv2D(32, kernel_size=(3, 3)),   # ◀
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3)),   # ◀
    BatchNormalization(),
    ReLU(),

    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.3),   # ◀

    Dense(10, activation="softmax")   # ◀
])

model.summary()
```

#### 3.3 Basic CNN Compile 및 Training

```python
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,   # ◀
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "mnist_cnn1_best.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=200,   # ◀
    callbacks=[early_stopping, checkpoint],
    verbose=1
)
```

#### 3.4 Basic CNN 평가

```python
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
```

#### 3.5 Learning Curve

```python
import matplotlib.pyplot as plt

plt.plot(
    history.history["loss"],
    label="Training Loss"   # ◀
)
plt.plot(
    history.history["val_loss"],
    label="Validation Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
```

#### 4.1 Deeper CNN 구성

```python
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

model = Sequential([
    Input(shape=(28, 28, 1)),   # ◀

    Conv2D(
        32,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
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
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(
        128,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
    ),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.3),   # ◀

    Dense(10, activation="softmax")   # ◀
])
model.summary()
```

#### 4.2 Model Compile

```python
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
```

#### 4.3 Training Callbacks

```python
from tensorflow.keras.callbacks import ReduceLROnPlateau

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,   # ◀
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "mnist_cnn2_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,   # ◀
    min_lr=1e-5,
    verbose=1
)
```

#### 4.4 Deeper CNN 학습

```python
history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=128,   # ◀
    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],
    verbose=1
)
```

#### 4.5 Deeper CNN 평가

```python
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
```

#### 4.6 Learning Curve

```python
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
```

#### 5.1 잘못 분류된 Sample 확인

```python
import numpy as np
import matplotlib.pyplot as plt

# Predict test samples
y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
y_true = np.argmax(y_test_onehot, axis=1)

# Find incorrect predictions
incorrect_indices = np.where(y_pred != y_true)[0]

print("Number of incorrect predictions:",
      len(incorrect_indices))

# Randomly select 20 incorrect samples
rng = np.random.default_rng(42)
sample_indices = rng.choice(
    incorrect_indices,
    size=min(20, len(incorrect_indices)),
    replace=False
)

# Visualize incorrect samples
fig, axes = plt.subplots(4, 5, figsize=(10, 8))

for ax, idx in zip(axes.ravel(), sample_indices):
    ax.imshow(X_test[idx].squeeze(), cmap="gray")
    ax.set_title(
        f"True: {y_true[idx]} | Pred: {y_pred[idx]}",
        fontsize=10
    )
    ax.axis("off")

plt.suptitle(
    "Examples of Incorrect Predictions",
    fontsize=16
)
plt.tight_layout()
plt.show()
```

#### 6.1 Dataset 교체

```python
from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()   # ◀

print('Train size:', X_train.shape[0])
print('Test size:', X_test.shape[0])
print(X_train.shape)
print(X_test.shape)

plt.imshow(X_train[0], cmap = 'gray')
plt.show()
plt.imshow(X_train[59999], cmap = 'gray')
plt.show()
```

#### L14_01 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()   # ◀

print('Train size:', X_train.shape[0])
print('Test size:', X_test.shape[0])
print(X_train.shape)
print(X_test.shape)

image = X_train[0]

for row in image:
    print(" ".join(f"{value:3d}" for value in row))

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

from tensorflow.keras.utils import to_categorical

y_train_onehot = to_categorical(y_train, 10)
y_test_onehot = to_categorical(y_test, 10)

print("Original label:", y_train[0])
print("One-hot label:", y_train_onehot[0])

X_train = X_train.reshape(-1, 28 * 28)
X_test = X_test.reshape(-1, 28 * 28)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential([
    Input(shape=(784,)),   # ◀
    Dense(512, activation="relu"),   # ◀
    Dense(10, activation="softmax")   # ◀
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,   # ◀
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "mnist_fc_best.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=200,   # ◀
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

import matplotlib.pyplot as plt

plt.plot(history.history["loss"],
         label="Training Loss")   # ◀
plt.plot(history.history["val_loss"],
         label="Validation Loss")   # ◀

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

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
    Input(shape=(28, 28, 1)),   # ◀

    Conv2D(32, kernel_size=(3, 3)),   # ◀
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3)),   # ◀
    BatchNormalization(),
    ReLU(),

    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.3),   # ◀

    Dense(10, activation="softmax")   # ◀
])

model.summary()

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,   # ◀
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "mnist_cnn1_best.keras",
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=200,   # ◀
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

import matplotlib.pyplot as plt

plt.plot(
    history.history["loss"],
    label="Training Loss"   # ◀
)
plt.plot(
    history.history["val_loss"],
    label="Validation Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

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

model = Sequential([
    Input(shape=(28, 28, 1)),   # ◀

    Conv2D(
        32,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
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
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(
        128,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False
    ),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.3),   # ◀

    Dense(10, activation="softmax")   # ◀
])
model.summary()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

from tensorflow.keras.callbacks import ReduceLROnPlateau

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,   # ◀
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "mnist_cnn2_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,   # ◀
    min_lr=1e-5,
    verbose=1
)

history = model.fit(
    X_train,
    y_train_onehot,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=128,   # ◀
    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test_onehot,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# Predict test samples
y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
y_true = np.argmax(y_test_onehot, axis=1)

# Find incorrect predictions
incorrect_indices = np.where(y_pred != y_true)[0]

print("Number of incorrect predictions:",
      len(incorrect_indices))

# Randomly select 20 incorrect samples
rng = np.random.default_rng(42)
sample_indices = rng.choice(
    incorrect_indices,
    size=min(20, len(incorrect_indices)),
    replace=False
)

# Visualize incorrect samples
fig, axes = plt.subplots(4, 5, figsize=(10, 8))

for ax, idx in zip(axes.ravel(), sample_indices):
    ax.imshow(X_test[idx].squeeze(), cmap="gray")
    ax.set_title(
        f"True: {y_true[idx]} | Pred: {y_pred[idx]}",
        fontsize=10
    )
    ax.axis("off")

plt.suptitle(
    "Examples of Incorrect Predictions",
    fontsize=16
)
plt.tight_layout()
plt.show()

from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()   # ◀

print('Train size:', X_train.shape[0])
print('Test size:', X_test.shape[0])
print(X_train.shape)
print(X_test.shape)

plt.imshow(X_train[0], cmap = 'gray')
plt.show()
plt.imshow(X_train[59999], cmap = 'gray')
plt.show()
```

[⬆ 맨 위로](#top)

### 10-2. L14_02 CIFAR-10 CNN + TensorBoard (Lab3)

노트북: `L14_02_TensorBoard.ipynb`

#### Lab 3: CIFAR-10 CNN Training with TensorBoard

```python
import datetime
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, ReLU,
    MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.callbacks import (
    TensorBoard, EarlyStopping, ModelCheckpoint
)
from tensorflow.keras.utils import to_categorical

tf.keras.utils.set_random_seed(42)
print("TensorFlow version:", tf.__version__)
```

#### 1. CIFAR-10 Dataset 불러오기

```python
(X_train, y_train), (X_test, y_test) = cifar10.load_data()   # ◀

class_names = [   # ◀
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("Train size:", X_train.shape[0])
print("Test size:", X_test.shape[0])
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))

for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i])
    ax.set_title(class_names[int(y_train[i, 0])])
    ax.axis("off")

plt.tight_layout()
plt.show()
```

#### 2. Dataset Preprocessing

```python
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
```

#### 3. CNN 구성

```python
model = Sequential([
    Input(shape=(32, 32, 3)),   # ◀

    Conv2D(32, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    Conv2D(32, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),   # ◀

    Conv2D(64, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),   # ◀

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.5),   # ◀
    Dense(10, activation="softmax")   # ◀
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

#### 4. TensorBoard 추가

```python
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

tensorboard_cb = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,   # ◀
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "cifar10_cnn_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

print("TensorBoard log directory:", log_dir)
```

#### 5. Model Training

```python
history = model.fit(
    X_train,
    y_train,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=128,   # ◀
    callbacks=[
        tensorboard_cb,
        early_stopping,
        checkpoint
    ],
    verbose=1
)
```

#### 6. Model 평가

```python
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
```

#### 7. TensorBoard 실행

```python
%load_ext tensorboard
%tensorboard --logdir logs/fit
```

#### L14_02 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import datetime
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, ReLU,
    MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.callbacks import (
    TensorBoard, EarlyStopping, ModelCheckpoint
)
from tensorflow.keras.utils import to_categorical

tf.keras.utils.set_random_seed(42)
print("TensorFlow version:", tf.__version__)

(X_train, y_train), (X_test, y_test) = cifar10.load_data()   # ◀

class_names = [   # ◀
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("Train size:", X_train.shape[0])
print("Test size:", X_test.shape[0])
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))

for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i])
    ax.set_title(class_names[int(y_train[i, 0])])
    ax.axis("off")

plt.tight_layout()
plt.show()

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

model = Sequential([
    Input(shape=(32, 32, 3)),   # ◀

    Conv2D(32, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    Conv2D(32, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),   # ◀

    Conv2D(64, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False),   # ◀
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),
    Dropout(0.25),   # ◀

    Flatten(),
    Dense(128, activation="relu"),   # ◀
    Dropout(0.5),   # ◀
    Dense(10, activation="softmax")   # ◀
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

tensorboard_cb = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,   # ◀
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "cifar10_cnn_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

print("TensorBoard log directory:", log_dir)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.25,   # ◀
    epochs=30,   # ◀
    batch_size=128,   # ◀
    callbacks=[
        tensorboard_cb,
        early_stopping,
        checkpoint
    ],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

%load_ext tensorboard
%tensorboard --logdir logs/fit
```

[⬆ 맨 위로](#top)

### 10-3. L16 IMDB LSTM 감정 분류

노트북: `L16_IMDB_LSTM.ipynb`

#### 1. 라이브러리와 기본 설정

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense
)

tf.keras.utils.set_random_seed(42)

VOCAB_SIZE = 10_000   # ◀
MAX_LEN = 200   # ◀
EMBED_DIM = 32   # ◀
LSTM_UNITS = 32   # ◀
```

#### 2. IMDB Dataset 불러오기

```python
(X_train, y_train), (X_test, y_test) = imdb.load_data(   # ◀
    num_words=VOCAB_SIZE   # ◀
)

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))
print("First label:", y_train[0])
print("First review length:", len(X_train[0]))
print("First 20 word indices:", X_train[0][:20])
```

#### 3. Sequence 길이 맞추기

```python
X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
```

#### 4. Basic LSTM Classifier

```python
lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),   # ◀
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(LSTM_UNITS),   # ◀
    Dense(1, activation="sigmoid")   # ◀
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

lstm_model.summary()
```

#### 5. Model Training

```python
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

history_lstm = lstm_model.fit(
    X_train,
    y_train,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[early_stopping],
    verbose=1
)
```

#### 6. Test Set 평가

```python
lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test loss: {lstm_loss:.4f}")
print(f"Test accuracy: {lstm_acc:.4f}")
```

#### 7. Learning Curve

```python
plt.plot(history_lstm.history["loss"], label="Training Loss")
plt.plot(history_lstm.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
```

#### 8. Review 하나의 Prediction 확인

```python
sample_id = 0
sample = X_test[sample_id:sample_id + 1]

probability = lstm_model.predict(
    sample,
    verbose=0
)[0, 0]

prediction = int(probability >= 0.5)

print(
    "True label:",
    "Positive" if y_test[sample_id] == 1 else "Negative"
)

print(
    "Prediction:",
    "Positive" if prediction == 1 else "Negative"
)

print(f"Positive probability: {probability:.4f}")
```

#### L16 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense
)

tf.keras.utils.set_random_seed(42)

VOCAB_SIZE = 10_000   # ◀
MAX_LEN = 200   # ◀
EMBED_DIM = 32   # ◀
LSTM_UNITS = 32   # ◀

(X_train, y_train), (X_test, y_test) = imdb.load_data(   # ◀
    num_words=VOCAB_SIZE   # ◀
)

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))
print("First label:", y_train[0])
print("First review length:", len(X_train[0]))
print("First 20 word indices:", X_train[0][:20])

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),   # ◀
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(LSTM_UNITS),   # ◀
    Dense(1, activation="sigmoid")   # ◀
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

lstm_model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

history_lstm = lstm_model.fit(
    X_train,
    y_train,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[early_stopping],
    verbose=1
)

lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test loss: {lstm_loss:.4f}")
print(f"Test accuracy: {lstm_acc:.4f}")

plt.plot(history_lstm.history["loss"], label="Training Loss")
plt.plot(history_lstm.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

sample_id = 0
sample = X_test[sample_id:sample_id + 1]

probability = lstm_model.predict(
    sample,
    verbose=0
)[0, 0]

prediction = int(probability >= 0.5)

print(
    "True label:",
    "Positive" if y_test[sample_id] == 1 else "Negative"
)

print(
    "Prediction:",
    "Positive" if prediction == 1 else "Negative"
)

print(f"Positive probability: {probability:.4f}")
```

[⬆ 맨 위로](#top)

### 10-4. L19_01 Transformer Encoder 텍스트 분류 IMDB, Reuters (Lab4)

노트북: `L19_01_Transformer_Encoder_Text.ipynb`

#### 1. 실습 환경 설정

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb, reuters
from tensorflow.keras.preprocessing.sequence import pad_sequences

tf.keras.utils.set_random_seed(42)

VOCAB_SIZE = 10000   # ◀
MAX_LEN = 200   # ◀
EMBED_DIM = 32   # ◀
NUM_HEADS = 2   # ◀
FF_DIM = 64   # ◀
```

#### 2. Transformer Encoder 구성

```python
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

#### Classification Model

```python
def build_classifier(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")   # ◀

    embedding_layer = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)
    x = embedding_layer(inputs)

    encoder_layer = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
    x = encoder_layer(x)

    pooling_layer = MaskedGlobalMaxPooling1D()
    x = pooling_layer(x)

    dropout_layer = layers.Dropout(0.2)   # ◀
    x = dropout_layer(x)

    if num_classes == 2:
        output_layer = layers.Dense(1, activation="sigmoid")   # ◀
    else:
        output_layer = layers.Dense(num_classes, activation="softmax")

    outputs = output_layer(x)

    model = keras.Model(inputs, outputs)
    return model
```

#### 3. IMDB — Binary Classification

```python
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)   # ◀

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

print("Train:", X_train.shape, y_train.shape)
print("Test :", X_test.shape, y_test.shape)

imdb_model = build_classifier(num_classes=2)

imdb_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

imdb_model.summary()

imdb_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

imdb_history = imdb_model.fit(
    X_train,
    y_train,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[imdb_early_stopping],
    verbose=1
)

test_loss, test_acc = imdb_model.evaluate(
    X_test, y_test, verbose=0
)

print(f"IMDB Test Accuracy: {test_acc:.4f}")
```

#### Learning Curve

```python
plt.plot(imdb_history.history["loss"], label="Train")
plt.plot(imdb_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
```

#### 4. Reuters — Multiclass Classification

```python
(X_train_r, y_train_r), (X_test_r, y_test_r) = reuters.load_data(num_words=VOCAB_SIZE)   # ◀

X_train_r = pad_sequences(
    X_train_r,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test_r = pad_sequences(
    X_test_r,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

NUM_CLASSES = int(np.max(y_train_r)) + 1   # ◀

print("Train:", X_train_r.shape, y_train_r.shape)
print("Test :", X_test_r.shape, y_test_r.shape)
print("Classes:", NUM_CLASSES)

reuters_model = build_classifier(num_classes=NUM_CLASSES)

reuters_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

reuters_model.summary()

reuters_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

reuters_history = reuters_model.fit(
    X_train_r,
    y_train_r,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[reuters_early_stopping],
    verbose=1
)

test_loss, test_acc = reuters_model.evaluate(
    X_test_r, y_test_r, verbose=0
)

print(f"Reuters Test Accuracy: {test_acc:.4f}")

plt.plot(reuters_history.history["loss"], label="Train")
plt.plot(reuters_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
```

#### L19_01 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb, reuters
from tensorflow.keras.preprocessing.sequence import pad_sequences

tf.keras.utils.set_random_seed(42)

VOCAB_SIZE = 10000   # ◀
MAX_LEN = 200   # ◀
EMBED_DIM = 32   # ◀
NUM_HEADS = 2   # ◀
FF_DIM = 64   # ◀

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

def build_classifier(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")   # ◀

    embedding_layer = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)
    x = embedding_layer(inputs)

    encoder_layer = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
    x = encoder_layer(x)

    pooling_layer = MaskedGlobalMaxPooling1D()
    x = pooling_layer(x)

    dropout_layer = layers.Dropout(0.2)   # ◀
    x = dropout_layer(x)

    if num_classes == 2:
        output_layer = layers.Dense(1, activation="sigmoid")   # ◀
    else:
        output_layer = layers.Dense(num_classes, activation="softmax")

    outputs = output_layer(x)

    model = keras.Model(inputs, outputs)
    return model

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)   # ◀

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

print("Train:", X_train.shape, y_train.shape)
print("Test :", X_test.shape, y_test.shape)

imdb_model = build_classifier(num_classes=2)

imdb_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

imdb_model.summary()

imdb_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

imdb_history = imdb_model.fit(
    X_train,
    y_train,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[imdb_early_stopping],
    verbose=1
)

test_loss, test_acc = imdb_model.evaluate(
    X_test, y_test, verbose=0
)

print(f"IMDB Test Accuracy: {test_acc:.4f}")

plt.plot(imdb_history.history["loss"], label="Train")
plt.plot(imdb_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

(X_train_r, y_train_r), (X_test_r, y_test_r) = reuters.load_data(num_words=VOCAB_SIZE)   # ◀

X_train_r = pad_sequences(
    X_train_r,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

X_test_r = pad_sequences(
    X_test_r,
    maxlen=MAX_LEN,   # ◀
    padding="post",
    truncating="post"
)

NUM_CLASSES = int(np.max(y_train_r)) + 1   # ◀

print("Train:", X_train_r.shape, y_train_r.shape)
print("Test :", X_test_r.shape, y_test_r.shape)
print("Classes:", NUM_CLASSES)

reuters_model = build_classifier(num_classes=NUM_CLASSES)

reuters_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

reuters_model.summary()

reuters_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,   # ◀
    restore_best_weights=True
)

reuters_history = reuters_model.fit(
    X_train_r,
    y_train_r,
    validation_split=0.2,   # ◀
    epochs=10,   # ◀
    batch_size=128,   # ◀
    callbacks=[reuters_early_stopping],
    verbose=1
)

test_loss, test_acc = reuters_model.evaluate(
    X_test_r, y_test_r, verbose=0
)

print(f"Reuters Test Accuracy: {test_acc:.4f}")

plt.plot(reuters_history.history["loss"], label="Train")
plt.plot(reuters_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
```

[⬆ 맨 위로](#top)

### 10-5. L19_02 ViT 전이학습 CIFAR-10 (Lab4)

노트북: `L19_02_ViT_CIFAR10_Transfer_Learning_fixed_v2.ipynb`

#### AI Programming — Lecture 19

```python
# TensorFlow용 Hugging Face ViT 호환 버전 설치
%pip install -q "tensorflow==2.21.0" "tf-keras==2.21.0" "transformers==4.57.1" "datasets>=4.0,<5.0" "fsspec"

print("설치 완료. 처음 설치한 경우 import 오류가 계속되면 Runtime → Restart session 후 이 셀부터 다시 실행하세요.")
```

#### 1. Pretrained ViT Fine-Tuning

```python
# Hugging Face Transformers 4.x의 TensorFlow 모델이 legacy TF-Keras를 사용하도록 설정
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
from transformers import TFViTForImageClassification, ViTImageProcessor
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow:", tf.__version__)
print("Note: TensorFlow deprecation warning from Transformers 4.x can be ignored for this lab.")

# 1. 데이터셋 로드
dataset = load_dataset("cifar10")

# 2. Image processor
checkpoint = "google/vit-base-patch16-224-in21k"   # ◀
processor = ViTImageProcessor.from_pretrained(checkpoint)   # ◀

# 3. 전처리 함수 정의
def transform(example):
    inputs = processor(images=example["img"], return_tensors="np")
    inputs["label"] = example["label"]
    return inputs

# 4. 소규모 샘플 데이터 변환 (속도를 위해 일부만 사용)
train_data = dataset["train"].select(range(1000)).map(transform)   # ◀
val_data = dataset["test"].select(range(200)).map(transform)   # ◀

# 5. TensorFlow Dataset 변환
def to_tf_dataset(data):
    pixel_values = np.stack([x["pixel_values"][0] for x in data])
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)

    return (
        tf.data.Dataset.from_tensor_slices(
            ({"pixel_values": pixel_values}, labels)
        )
        .shuffle(len(labels), seed=42)
        .batch(16)   # ◀
        .prefetch(tf.data.AUTOTUNE)
    )

train_tfds = to_tf_dataset(train_data)
val_tfds = to_tf_dataset(val_data)

# 6. Pretrained ViT 모델 로드
# ImageNet-21K의 기존 classification head와 CIFAR-10의 10-class head 크기가 다르므로
# ignore_mismatched_sizes=True로 새 classification head를 초기화합니다.
model = TFViTForImageClassification.from_pretrained(   # ◀
    checkpoint,
    num_labels=10,   # ◀
    ignore_mismatched_sizes=True,
    use_safetensors=False,  # TF용 tf_model.h5를 사용하여 safetensors 변환 오류 회피
)

# 7. 컴파일 및 fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),   # ◀
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

history = model.fit(
    train_tfds,
    validation_data=val_tfds,
    epochs=3,   # ◀
)

# 8. 정확도 시각화
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ViT (Hugging Face) on CIFAR-10")
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_02 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
# TensorFlow용 Hugging Face ViT 호환 버전 설치
%pip install -q "tensorflow==2.21.0" "tf-keras==2.21.0" "transformers==4.57.1" "datasets>=4.0,<5.0" "fsspec"

print("설치 완료. 처음 설치한 경우 import 오류가 계속되면 Runtime → Restart session 후 이 셀부터 다시 실행하세요.")

# Hugging Face Transformers 4.x의 TensorFlow 모델이 legacy TF-Keras를 사용하도록 설정
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
from transformers import TFViTForImageClassification, ViTImageProcessor
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow:", tf.__version__)
print("Note: TensorFlow deprecation warning from Transformers 4.x can be ignored for this lab.")

# 1. 데이터셋 로드
dataset = load_dataset("cifar10")

# 2. Image processor
checkpoint = "google/vit-base-patch16-224-in21k"   # ◀
processor = ViTImageProcessor.from_pretrained(checkpoint)   # ◀

# 3. 전처리 함수 정의
def transform(example):
    inputs = processor(images=example["img"], return_tensors="np")
    inputs["label"] = example["label"]
    return inputs

# 4. 소규모 샘플 데이터 변환 (속도를 위해 일부만 사용)
train_data = dataset["train"].select(range(1000)).map(transform)   # ◀
val_data = dataset["test"].select(range(200)).map(transform)   # ◀

# 5. TensorFlow Dataset 변환
def to_tf_dataset(data):
    pixel_values = np.stack([x["pixel_values"][0] for x in data])
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)

    return (
        tf.data.Dataset.from_tensor_slices(
            ({"pixel_values": pixel_values}, labels)
        )
        .shuffle(len(labels), seed=42)
        .batch(16)   # ◀
        .prefetch(tf.data.AUTOTUNE)
    )

train_tfds = to_tf_dataset(train_data)
val_tfds = to_tf_dataset(val_data)

# 6. Pretrained ViT 모델 로드
# ImageNet-21K의 기존 classification head와 CIFAR-10의 10-class head 크기가 다르므로
# ignore_mismatched_sizes=True로 새 classification head를 초기화합니다.
model = TFViTForImageClassification.from_pretrained(   # ◀
    checkpoint,
    num_labels=10,   # ◀
    ignore_mismatched_sizes=True,
    use_safetensors=False,  # TF용 tf_model.h5를 사용하여 safetensors 변환 오류 회피
)

# 7. 컴파일 및 fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),   # ◀
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

history = model.fit(
    train_tfds,
    validation_data=val_tfds,
    epochs=3,   # ◀
)

# 8. 정확도 시각화
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ViT (Hugging Face) on CIFAR-10")
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-6. L19_03 Transformer Encoder 역기구학 IK (Lab4)

노트북: `L19_03_Transformer_Encoder_IK.ipynb`

#### AI Programming — Lecture 19

```python
# 1. Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
keras.utils.set_random_seed(42)

# 2. Load robot data
from google.colab import drive
drive.mount("/content/drive")

csv_path = "/content/drive/MyDrive/Colab Notebooks/data/datasetIRB2400.csv"   # ◀
df = pd.read_csv(csv_path)   # ◀

print("Data shape:", df.shape)
df.head()

# 3. Input and target
pose_columns = ["x", "y", "z", "yaw", "pitch", "roll"]   # ◀
joint_columns = ["q1_out", "q2_out", "q3_out", "q4_out", "q5_out", "q6_out"]   # ◀

X = df[pose_columns].values.astype("float32")   # ◀
Y = df[joint_columns].values.astype("float32")   # ◀

print("X:", X.shape)
print("Y:", Y.shape)
```

#### Chronological Split

```python
# 4. Chronological split: 70% / 15% / 15%
n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train_raw, Y_train_raw = X[:train_end], Y[:train_end]
X_val_raw, Y_val_raw = X[train_end:val_end], Y[train_end:val_end]
X_test_raw, Y_test_raw = X[val_end:], Y[val_end:]

print(len(X_train_raw), len(X_val_raw), len(X_test_raw))

# 5. Standardization: fit on training data only
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train_raw).astype("float32")
Y_train = scaler_Y.fit_transform(Y_train_raw).astype("float32")

X_val = scaler_X.transform(X_val_raw).astype("float32")
Y_val = scaler_Y.transform(Y_val_raw).astype("float32")

X_test = scaler_X.transform(X_test_raw).astype("float32")
Y_test = scaler_Y.transform(Y_test_raw).astype("float32")

# 6. Create pose sequences
TIME_STEPS = 30   # ◀

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []

    for i in range(len(X) - time_steps + 1):
        Xs.append(X[i:i + time_steps])
        Ys.append(Y[i + time_steps - 1])

    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)

print("Train:", X_train.shape, Y_train.shape)
print("Val  :", X_val.shape, Y_val.shape)
print("Test :", X_test.shape, Y_test.shape)
```

#### Sinusoidal Positional Encoding

```python
# 7. Sinusoidal positional encoding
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
```

#### Transformer Encoder

```python
# 8. Transformer Encoder block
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

# 9. Build model
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀

inputs = keras.Input(shape=(TIME_STEPS, 6))   # ◀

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

dense_layer = layers.Dense(64, activation="relu")   # ◀
x = dense_layer(x)

dropout_layer = layers.Dropout(0.1)   # ◀
x = dropout_layer(x)

output_layer = layers.Dense(6)   # ◀
outputs = output_layer(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 10. Train
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    callbacks=[early_stopping],
    verbose=1
)

# 11. Learning curve
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# 12. Test prediction in original joint-angle scale
Y_pred_scaled = model.predict(X_test, verbose=0)

Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
Y_true = scaler_Y.inverse_transform(Y_test)

mae = mean_absolute_error(Y_true, Y_pred)
print(f"Overall MAE: {mae:.4f}")

mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)
for name, value in zip(joint_columns, mae_each):
    print(f"{name}: {value:.4f}")

# 13. Example: q1 prediction
joint_index = 0

plt.plot(Y_true[:, joint_index], label="True")
plt.plot(Y_pred[:, joint_index], label="Predicted")
plt.xlabel("Test sample")
plt.ylabel(joint_columns[joint_index])
plt.legend()
plt.show()
```

#### L19_03 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
# 1. Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
keras.utils.set_random_seed(42)

# 2. Load robot data
from google.colab import drive
drive.mount("/content/drive")

csv_path = "/content/drive/MyDrive/Colab Notebooks/data/datasetIRB2400.csv"   # ◀
df = pd.read_csv(csv_path)   # ◀

print("Data shape:", df.shape)
df.head()

# 3. Input and target
pose_columns = ["x", "y", "z", "yaw", "pitch", "roll"]   # ◀
joint_columns = ["q1_out", "q2_out", "q3_out", "q4_out", "q5_out", "q6_out"]   # ◀

X = df[pose_columns].values.astype("float32")   # ◀
Y = df[joint_columns].values.astype("float32")   # ◀

print("X:", X.shape)
print("Y:", Y.shape)

# 4. Chronological split: 70% / 15% / 15%
n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train_raw, Y_train_raw = X[:train_end], Y[:train_end]
X_val_raw, Y_val_raw = X[train_end:val_end], Y[train_end:val_end]
X_test_raw, Y_test_raw = X[val_end:], Y[val_end:]

print(len(X_train_raw), len(X_val_raw), len(X_test_raw))

# 5. Standardization: fit on training data only
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train_raw).astype("float32")
Y_train = scaler_Y.fit_transform(Y_train_raw).astype("float32")

X_val = scaler_X.transform(X_val_raw).astype("float32")
Y_val = scaler_Y.transform(Y_val_raw).astype("float32")

X_test = scaler_X.transform(X_test_raw).astype("float32")
Y_test = scaler_Y.transform(Y_test_raw).astype("float32")

# 6. Create pose sequences
TIME_STEPS = 30   # ◀

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []

    for i in range(len(X) - time_steps + 1):
        Xs.append(X[i:i + time_steps])
        Ys.append(Y[i + time_steps - 1])

    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)

print("Train:", X_train.shape, Y_train.shape)
print("Val  :", X_val.shape, Y_val.shape)
print("Test :", X_test.shape, Y_test.shape)

# 7. Sinusoidal positional encoding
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

# 8. Transformer Encoder block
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

# 9. Build model
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀

inputs = keras.Input(shape=(TIME_STEPS, 6))   # ◀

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

dense_layer = layers.Dense(64, activation="relu")   # ◀
x = dense_layer(x)

dropout_layer = layers.Dropout(0.1)   # ◀
x = dropout_layer(x)

output_layer = layers.Dense(6)   # ◀
outputs = output_layer(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 10. Train
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    callbacks=[early_stopping],
    verbose=1
)

# 11. Learning curve
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# 12. Test prediction in original joint-angle scale
Y_pred_scaled = model.predict(X_test, verbose=0)

Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
Y_true = scaler_Y.inverse_transform(Y_test)

mae = mean_absolute_error(Y_true, Y_pred)
print(f"Overall MAE: {mae:.4f}")

mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)
for name, value in zip(joint_columns, mae_each):
    print(f"{name}: {value:.4f}")

# 13. Example: q1 prediction
joint_index = 0

plt.plot(Y_true[:, joint_index], label="True")
plt.plot(Y_pred[:, joint_index], label="Predicted")
plt.xlabel("Test sample")
plt.ylabel(joint_columns[joint_index])
plt.legend()
plt.show()
```

[⬆ 맨 위로](#top)

### 10-7. L19_04a Transformer Decoder-only 시계열 Direct (Lab4)

노트북: `L19_04a_Transformer_Decoder_ETTh1_Direct.ipynb`

#### AI Programming — Lecture 19

```python
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from google.colab import drive

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))
print("GPU:", gpus)

drive.mount('/content/drive')
```

#### 1. ETTh1 데이터 불러오기

```python
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print(df.shape)
print(df.head())
print(df.isna().sum())

ot = df[['OT']].values.astype('float32')
```

#### 2. Chronological Split과 Standardization

```python
CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print('Train:', train_raw.shape)
print('Validation:', val_raw.shape)
print('Test:', test_raw.shape)
```

#### 3. Teacher-Forcing Sequence 구성

```python
def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        X.append(window[:-1])
        Y.append(window[context_len:])

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_val  :', X_val.shape)
print('y_val  :', y_val.shape)
print('X_test :', X_test.shape)
print('y_test :', y_test.shape)
```

#### 4. Learned Positional Embedding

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
```

#### 5. Decoder-only Transformer Block

```python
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
            use_causal_mask=True,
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

#### 6. Decoder-only Model 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(MODEL_LEN, 1))   # ◀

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

prediction_layer = layers.Dense(1)   # ◀
all_predictions = prediction_layer(x)

backbone = keras.Model(
    inputs,
    all_predictions,
    name='decoder_only_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_outputs = forecast_layer(all_predictions)

model = keras.Model(
    inputs,
    forecast_outputs,
    name='decoder_only_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 7. Teacher Forcing으로 학습

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 8. Batched Autoregressive Inference

```python
@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(past_batch):
    past_batch = tf.cast(past_batch, tf.float32)
    batch_size = tf.shape(past_batch)[0]   # ◀

    buffer = tf.concat(
        [
            past_batch,
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),
                dtype=tf.float32
            )
        ],
        axis=1
    )

    predictions = []

    for step in range(PRED_LEN):
        outputs = backbone(buffer, training=False)

        output_position = CONTEXT_LEN - 1 + step
        next_value = outputs[
            :,
            output_position:output_position + 1,
            :
        ]

        predictions.append(next_value)

        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step

            buffer = tf.concat(
                [
                    buffer[:, :input_position, :],
                    next_value,
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)
```

#### 9. Test Set 평가

```python
EVAL_BATCH_SIZE = 512   # ◀

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = tf.convert_to_tensor(
        X_test[start:end, :CONTEXT_LEN, :],
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        past_batch
    ).numpy()

    pred_batches.append(pred_batch[..., 0])

y_pred_ar = np.concatenate(pred_batches, axis=0)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred_ar.reshape(-1, 1)
).reshape(y_pred_ar.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')
```

#### 10. Last-Value Baseline

```python
last_value_pred = np.repeat(
    X_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')
```

#### 11. Forecast Example

```python
sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Decoder-only Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Forecast Example')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_04a 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from google.colab import drive

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))
print("GPU:", gpus)

drive.mount('/content/drive')

DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print(df.shape)
print(df.head())
print(df.isna().sum())

ot = df[['OT']].values.astype('float32')

CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print('Train:', train_raw.shape)
print('Validation:', val_raw.shape)
print('Test:', test_raw.shape)

def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        X.append(window[:-1])
        Y.append(window[context_len:])

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_val  :', X_val.shape)
print('y_val  :', y_val.shape)
print('X_test :', X_test.shape)
print('y_test :', y_test.shape)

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
            use_causal_mask=True,
            training=training
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)
        )

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(MODEL_LEN, 1))   # ◀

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

prediction_layer = layers.Dense(1)   # ◀
all_predictions = prediction_layer(x)

backbone = keras.Model(
    inputs,
    all_predictions,
    name='decoder_only_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_outputs = forecast_layer(all_predictions)

model = keras.Model(
    inputs,
    forecast_outputs,
    name='decoder_only_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(past_batch):
    past_batch = tf.cast(past_batch, tf.float32)
    batch_size = tf.shape(past_batch)[0]   # ◀

    buffer = tf.concat(
        [
            past_batch,
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),
                dtype=tf.float32
            )
        ],
        axis=1
    )

    predictions = []

    for step in range(PRED_LEN):
        outputs = backbone(buffer, training=False)

        output_position = CONTEXT_LEN - 1 + step
        next_value = outputs[
            :,
            output_position:output_position + 1,
            :
        ]

        predictions.append(next_value)

        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step

            buffer = tf.concat(
                [
                    buffer[:, :input_position, :],
                    next_value,
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)

EVAL_BATCH_SIZE = 512   # ◀

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = tf.convert_to_tensor(
        X_test[start:end, :CONTEXT_LEN, :],
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        past_batch
    ).numpy()

    pred_batches.append(pred_batch[..., 0])

y_pred_ar = np.concatenate(pred_batches, axis=0)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred_ar.reshape(-1, 1)
).reshape(y_pred_ar.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')

last_value_pred = np.repeat(
    X_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')

sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Decoder-only Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Forecast Example')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-8. L19_04b Transformer Decoder-only 시계열 Residual (Lab4)

노트북: `L19_04b_Transformer_Decoder_ETTh1_Residual.ipynb`

#### AI Programming — Lecture 19

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from google.colab import drive

SEED = 42   # ◀
np.random.seed(SEED)
tf.random.set_seed(SEED)

drive.mount('/content/drive')
```

#### 1. ETTh1 데이터 불러오기

```python
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print(df.shape)
print(df.head())
print(df.isna().sum())

ot = df[['OT']].values.astype('float32')
```

#### 2. Chronological Split과 Standardization

```python
CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print('Train:', train_raw.shape)
print('Validation:', val_raw.shape)
print('Test:', test_raw.shape)
```

#### 3. Teacher-Forcing Sequence 구성

```python
def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        # Past 96 + first 23 future values
        X.append(window[:-1])

        # Next 24 absolute future values
        Y.append(window[context_len:])

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_val  :', X_val.shape)
print('y_val  :', y_val.shape)
print('X_test :', X_test.shape)
print('y_test :', y_test.shape)
```

#### 4. Residual Prediction Target

```python
train_base = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
val_base = X_val[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
test_base = X_test[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]

y_train_res = y_train - train_base
y_val_res = y_val - val_base
y_test_res = y_test - test_base

print('Residual target shape:', y_train_res.shape)
print('Residual mean:', y_train_res.mean())
print('Residual std :', y_train_res.std())
```

#### 5. Learned Positional Embedding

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
        return inputs + self.position_embedding(positions)
```

#### 6. Decoder-only Transformer Block

```python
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

    def call(self, inputs):
        attention_output = self.attention(
            inputs,
            inputs,
            use_causal_mask=True
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output)
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x + self.dropout2(ffn_output)
        )
```

#### 7. Residual Decoder-only Model 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(MODEL_LEN, 1))   # ◀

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

residual_layer = layers.Dense(1)   # ◀
all_residuals = residual_layer(x)

backbone = keras.Model(
    inputs,
    all_residuals,
    name='residual_decoder_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)

model = keras.Model(
    inputs,
    forecast_residuals,
    name='residual_decoder_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 8. Model Training

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train_res,
    validation_data=(X_val, y_val_res),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 9. Batched Autoregressive Residual Inference

```python
def autoregressive_residual_forecast_batch(
    backbone,
    past_batch,
    context_len=96,
    pred_len=24
):
    batch_size = past_batch.shape[0]   # ◀

    buffer = np.zeros(
        (batch_size, context_len + pred_len - 1, 1),
        dtype='float32'
    )

    buffer[:, :context_len, :] = past_batch

    # Fixed baseline for the whole forecast horizon
    baseline = past_batch[:, -1, 0]

    predictions = np.zeros(
        (batch_size, pred_len),
        dtype='float32'
    )

    for step in range(pred_len):
        outputs = backbone(buffer, training=False).numpy()

        output_position = context_len - 1 + step
        residual = outputs[:, output_position, 0]

        next_value = baseline + residual
        predictions[:, step] = next_value

        if step < pred_len - 1:
            input_position = context_len + step
            buffer[:, input_position, 0] = next_value

    return predictions
```

#### 10. Test Set 평가

```python
EVAL_BATCH_SIZE = 256   # ◀

pred_batches = []

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = X_test[
        start:end,
        :CONTEXT_LEN,
        :
    ]

    pred_batch = autoregressive_residual_forecast_batch(
        backbone,
        past_batch,
        CONTEXT_LEN,
        PRED_LEN
    )

    pred_batches.append(pred_batch)

y_pred_ar = np.concatenate(pred_batches, axis=0)

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred_ar.reshape(-1, 1)
).reshape(y_pred_ar.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')
```

#### 11. Last-Value Baseline

```python
last_value_pred = np.repeat(
    X_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')
```

#### 12. Direct Prediction과 비교

```python
previous_direct_mse = 14.2468
previous_direct_mae = 3.1329

print('Previous direct prediction')
print(f'MSE (°C²): {previous_direct_mse:.4f}')
print(f'MAE (°C) : {previous_direct_mae:.4f}')

print()
print('Residual + learned PE')
print(f'MSE (°C²): {real_mse:.4f}')
print(f'MAE (°C) : {real_mae:.4f}')

print()
print('Last-value baseline')
print(f'MSE (°C²): {baseline_real_mse:.4f}')
print(f'MAE (°C) : {baseline_real_mae:.4f}')
```

#### 13. Forecast Example

```python
sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Residual Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Residual Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_04b 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from google.colab import drive

SEED = 42   # ◀
np.random.seed(SEED)
tf.random.set_seed(SEED)

drive.mount('/content/drive')

DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print(df.shape)
print(df.head())
print(df.isna().sum())

ot = df[['OT']].values.astype('float32')

CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print('Train:', train_raw.shape)
print('Validation:', val_raw.shape)
print('Test:', test_raw.shape)

def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        # Past 96 + first 23 future values
        X.append(window[:-1])

        # Next 24 absolute future values
        Y.append(window[context_len:])

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_val  :', X_val.shape)
print('y_val  :', y_val.shape)
print('X_test :', X_test.shape)
print('y_test :', y_test.shape)

train_base = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
val_base = X_val[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
test_base = X_test[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]

y_train_res = y_train - train_base
y_val_res = y_val - val_base
y_test_res = y_test - test_base

print('Residual target shape:', y_train_res.shape)
print('Residual mean:', y_train_res.mean())
print('Residual std :', y_train_res.std())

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
        return inputs + self.position_embedding(positions)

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

    def call(self, inputs):
        attention_output = self.attention(
            inputs,
            inputs,
            use_causal_mask=True
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output)
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x + self.dropout2(ffn_output)
        )

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(MODEL_LEN, 1))   # ◀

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

residual_layer = layers.Dense(1)   # ◀
all_residuals = residual_layer(x)

backbone = keras.Model(
    inputs,
    all_residuals,
    name='residual_decoder_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)

model = keras.Model(
    inputs,
    forecast_residuals,
    name='residual_decoder_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train_res,
    validation_data=(X_val, y_val_res),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

def autoregressive_residual_forecast_batch(
    backbone,
    past_batch,
    context_len=96,
    pred_len=24
):
    batch_size = past_batch.shape[0]   # ◀

    buffer = np.zeros(
        (batch_size, context_len + pred_len - 1, 1),
        dtype='float32'
    )

    buffer[:, :context_len, :] = past_batch

    # Fixed baseline for the whole forecast horizon
    baseline = past_batch[:, -1, 0]

    predictions = np.zeros(
        (batch_size, pred_len),
        dtype='float32'
    )

    for step in range(pred_len):
        outputs = backbone(buffer, training=False).numpy()

        output_position = context_len - 1 + step
        residual = outputs[:, output_position, 0]

        next_value = baseline + residual
        predictions[:, step] = next_value

        if step < pred_len - 1:
            input_position = context_len + step
            buffer[:, input_position, 0] = next_value

    return predictions

EVAL_BATCH_SIZE = 256   # ◀

pred_batches = []

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = X_test[
        start:end,
        :CONTEXT_LEN,
        :
    ]

    pred_batch = autoregressive_residual_forecast_batch(
        backbone,
        past_batch,
        CONTEXT_LEN,
        PRED_LEN
    )

    pred_batches.append(pred_batch)

y_pred_ar = np.concatenate(pred_batches, axis=0)

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred_ar.reshape(-1, 1)
).reshape(y_pred_ar.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')

last_value_pred = np.repeat(
    X_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')

previous_direct_mse = 14.2468
previous_direct_mae = 3.1329

print('Previous direct prediction')
print(f'MSE (°C²): {previous_direct_mse:.4f}')
print(f'MAE (°C) : {previous_direct_mae:.4f}')

print()
print('Residual + learned PE')
print(f'MSE (°C²): {real_mse:.4f}')
print(f'MAE (°C) : {real_mae:.4f}')

print()
print('Last-value baseline')
print(f'MSE (°C²): {baseline_real_mse:.4f}')
print(f'MAE (°C) : {baseline_real_mae:.4f}')

sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Residual Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Residual Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-9. L19_05 Transformer Encoder-Decoder 시계열 (Lab4)

노트북: `L19_05_Transformer_Encoder_Decoder_ETTh1.ipynb`

#### AI Programming — Lecture 19

```python
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))
print("GPU:", gpus)
from google.colab import drive

drive.mount('/content/drive')
```

#### 1. ETTh1 데이터 불러오기

```python
# Colab example:
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

target_column = 'OT'
aux_columns = [   # ◀
    c for c in df.columns
    if c not in ['date', target_column]
]

print("Shape:", df.shape)
print("Auxiliary columns:", aux_columns)
print(df.head())

ot = df[[target_column]].values.astype('float32')
aux = df[aux_columns].values.astype('float32')
```

#### 2. Chronological Split과 Standardization

```python
CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

ot_train_raw = ot[:train_end]
ot_val_raw = ot[train_end:val_end]
ot_test_raw = ot[val_end:]

aux_train_raw = aux[:train_end]
aux_val_raw = aux[train_end:val_end]
aux_test_raw = aux[val_end:]

ot_scaler = StandardScaler()
aux_scaler = StandardScaler()

ot_train = ot_scaler.fit_transform(ot_train_raw)
ot_val = ot_scaler.transform(ot_val_raw)
ot_test = ot_scaler.transform(ot_test_raw)

aux_train = aux_scaler.fit_transform(aux_train_raw)
aux_val = aux_scaler.transform(aux_val_raw)
aux_test = aux_scaler.transform(aux_test_raw)

print("Train:", ot_train.shape, aux_train.shape)
print("Validation:", ot_val.shape, aux_val.shape)
print("Test:", ot_test.shape, aux_test.shape)
```

#### 3. Encoder–Decoder Sequence 구성

```python
def create_sequences(aux_values, ot_values, context_len=96, pred_len=24):
    total_len = context_len + pred_len

    X_enc, X_dec, Y, Y_res = [], [], [], []

    for i in range(len(ot_values) - total_len + 1):
        ot_window = ot_values[i:i + total_len]

        # Encoder: auxiliary variables from past 96 steps only
        X_enc.append(
            aux_values[i:i + context_len]
        )

        # Decoder: past 96 OT + first 23 future OT values
        X_dec.append(
            ot_window[:-1]
        )

        # Absolute future OT
        future = ot_window[context_len:]
        Y.append(future)

        # Fixed residual baseline = last observed OT
        baseline = ot_window[context_len - 1]
        Y_res.append(future - baseline)

    return (
        np.array(X_enc, dtype='float32'),
        np.array(X_dec, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(
    aux_train, ot_train, CONTEXT_LEN, PRED_LEN
)
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(
    aux_val, ot_val, CONTEXT_LEN, PRED_LEN
)
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(
    aux_test, ot_test, CONTEXT_LEN, PRED_LEN
)

print("Encoder train:", X_enc_train.shape)
print("Decoder train:", X_dec_train.shape)
print("Target train :", y_train_res.shape)
print("Encoder val  :", X_enc_val.shape)
print("Encoder test :", X_enc_test.shape)
```

#### 4. Learned Positional Embedding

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
        return inputs + self.position_embedding(positions)
```

#### 5. Transformer Encoder Block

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
```

#### 6. Transformer Decoder Block

```python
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
            query=x,
            value=encoder_outputs,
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

#### 7. Encoder–Decoder Transformer 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

# ----- Encoder -----
encoder_inputs = keras.Input(   # ◀
    shape=(CONTEXT_LEN, len(aux_columns)),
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
decoder_inputs = keras.Input(   # ◀
    shape=(DECODER_LEN, 1),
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

residual_head = layers.Dense(1)   # ◀
all_residuals = residual_head(dec)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)

model = keras.Model(
    [encoder_inputs, decoder_inputs],
    forecast_residuals,
    name='encoder_decoder_residual_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 8. Teacher Forcing으로 학습

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    [X_enc_train, X_dec_train],
    y_train_res,
    validation_data=(
        [X_enc_val, X_dec_val],
        y_val_res
    ),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 9. 빠른 Inference용 Encoder / Decoder Model 구성

```python
# Encoder model
encoder_model = keras.Model(
    encoder_inputs,
    encoder_outputs,
    name='encoder_model'
)

# Reuse trained decoder layers with a precomputed encoder context
decoder_sequence_input = keras.Input(   # ◀
    shape=(DECODER_LEN, 1),
    name='decoder_sequence_input'
)

encoded_context_input = keras.Input(   # ◀
    shape=(CONTEXT_LEN, EMBED_DIM),
    name='encoded_context_input'
)

dec_inf = decoder_projection(decoder_sequence_input)
dec_inf = decoder_position(dec_inf)
dec_inf = decoder1(dec_inf, encoded_context_input)
dec_inf = decoder2(dec_inf, encoded_context_input)
residuals_inf = residual_head(dec_inf)

decoder_model = keras.Model(
    [decoder_sequence_input, encoded_context_input],
    residuals_inf,
    name='decoder_inference_model'
)

@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(aux_past, ot_past):
    aux_past = tf.cast(aux_past, tf.float32)
    ot_past = tf.cast(ot_past, tf.float32)

    # Encoder context is computed once.
    encoded_context = encoder_model(
        aux_past,
        training=False
    )

    batch_size = tf.shape(ot_past)[0]   # ◀

    buffer = tf.concat(
        [
            ot_past,
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),
                dtype=tf.float32
            )
        ],
        axis=1
    )

    # Fixed residual baseline: last observed OT
    baseline = ot_past[:, -1:, 0:1]

    predictions = []

    for step in range(PRED_LEN):
        residual_outputs = decoder_model(
            [buffer, encoded_context],
            training=False
        )

        output_position = CONTEXT_LEN - 1 + step

        residual = residual_outputs[
            :,
            output_position:output_position + 1,
            :
        ]

        next_value = baseline + residual
        predictions.append(next_value)

        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step

            buffer = tf.concat(
                [
                    buffer[:, :input_position, :],
                    next_value,
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)
```

#### 10. Test Set 평가

```python
EVAL_BATCH_SIZE = 512   # ◀

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_enc_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_enc_test))

    aux_batch = tf.convert_to_tensor(
        X_enc_test[start:end],
        dtype=tf.float32
    )

    ot_past_batch = tf.convert_to_tensor(
        X_dec_test[start:end, :CONTEXT_LEN, :],
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        aux_batch,
        ot_past_batch
    ).numpy()

    pred_batches.append(pred_batch[..., 0])

y_pred = np.concatenate(pred_batches, axis=0)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)

y_test_real = ot_scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = ot_scaler.inverse_transform(
    y_pred.reshape(-1, 1)
).reshape(y_pred.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')
```

#### 11. Last-Value Baseline

```python
last_value_pred = np.repeat(
    X_dec_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = ot_scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')
```

#### 12. Decoder-only Residual과 비교

```python
decoder_only_norm_mse = 0.1070
decoder_only_norm_mae = 0.2551
decoder_only_real_mse = 7.4608
decoder_only_real_mae = 2.1297

print('Decoder-only Residual')
print(f'Normalized MSE : {decoder_only_norm_mse:.4f}')
print(f'Normalized MAE : {decoder_only_norm_mae:.4f}')
print(f'MSE (°C²)      : {decoder_only_real_mse:.4f}')
print(f'MAE (°C)       : {decoder_only_real_mae:.4f}')

print()
print('Encoder-Decoder Residual')
print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')
```

#### 13. Forecast Example

```python
sample_idx = 0

past_real = ot_scaler.inverse_transform(
    X_dec_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Encoder-Decoder Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Residual Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_05 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))
print("GPU:", gpus)
from google.colab import drive

drive.mount('/content/drive')

# Colab example:
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

target_column = 'OT'
aux_columns = [   # ◀
    c for c in df.columns
    if c not in ['date', target_column]
]

print("Shape:", df.shape)
print("Auxiliary columns:", aux_columns)
print(df.head())

ot = df[[target_column]].values.astype('float32')
aux = df[aux_columns].values.astype('float32')

CONTEXT_LEN = 96   # ◀
PRED_LEN = 24   # ◀
DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1   # ◀ 119

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

ot_train_raw = ot[:train_end]
ot_val_raw = ot[train_end:val_end]
ot_test_raw = ot[val_end:]

aux_train_raw = aux[:train_end]
aux_val_raw = aux[train_end:val_end]
aux_test_raw = aux[val_end:]

ot_scaler = StandardScaler()
aux_scaler = StandardScaler()

ot_train = ot_scaler.fit_transform(ot_train_raw)
ot_val = ot_scaler.transform(ot_val_raw)
ot_test = ot_scaler.transform(ot_test_raw)

aux_train = aux_scaler.fit_transform(aux_train_raw)
aux_val = aux_scaler.transform(aux_val_raw)
aux_test = aux_scaler.transform(aux_test_raw)

print("Train:", ot_train.shape, aux_train.shape)
print("Validation:", ot_val.shape, aux_val.shape)
print("Test:", ot_test.shape, aux_test.shape)

def create_sequences(aux_values, ot_values, context_len=96, pred_len=24):
    total_len = context_len + pred_len

    X_enc, X_dec, Y, Y_res = [], [], [], []

    for i in range(len(ot_values) - total_len + 1):
        ot_window = ot_values[i:i + total_len]

        # Encoder: auxiliary variables from past 96 steps only
        X_enc.append(
            aux_values[i:i + context_len]
        )

        # Decoder: past 96 OT + first 23 future OT values
        X_dec.append(
            ot_window[:-1]
        )

        # Absolute future OT
        future = ot_window[context_len:]
        Y.append(future)

        # Fixed residual baseline = last observed OT
        baseline = ot_window[context_len - 1]
        Y_res.append(future - baseline)

    return (
        np.array(X_enc, dtype='float32'),
        np.array(X_dec, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(
    aux_train, ot_train, CONTEXT_LEN, PRED_LEN
)
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(
    aux_val, ot_val, CONTEXT_LEN, PRED_LEN
)
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(
    aux_test, ot_test, CONTEXT_LEN, PRED_LEN
)

print("Encoder train:", X_enc_train.shape)
print("Decoder train:", X_dec_train.shape)
print("Target train :", y_train_res.shape)
print("Encoder val  :", X_enc_val.shape)
print("Encoder test :", X_enc_test.shape)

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
        return inputs + self.position_embedding(positions)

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
            query=x,
            value=encoder_outputs,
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

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

# ----- Encoder -----
encoder_inputs = keras.Input(   # ◀
    shape=(CONTEXT_LEN, len(aux_columns)),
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
decoder_inputs = keras.Input(   # ◀
    shape=(DECODER_LEN, 1),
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

residual_head = layers.Dense(1)   # ◀
all_residuals = residual_head(dec)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)

model = keras.Model(
    [encoder_inputs, decoder_inputs],
    forecast_residuals,
    name='encoder_decoder_residual_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    [X_enc_train, X_dec_train],
    y_train_res,
    validation_data=(
        [X_enc_val, X_dec_val],
        y_val_res
    ),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# Encoder model
encoder_model = keras.Model(
    encoder_inputs,
    encoder_outputs,
    name='encoder_model'
)

# Reuse trained decoder layers with a precomputed encoder context
decoder_sequence_input = keras.Input(   # ◀
    shape=(DECODER_LEN, 1),
    name='decoder_sequence_input'
)

encoded_context_input = keras.Input(   # ◀
    shape=(CONTEXT_LEN, EMBED_DIM),
    name='encoded_context_input'
)

dec_inf = decoder_projection(decoder_sequence_input)
dec_inf = decoder_position(dec_inf)
dec_inf = decoder1(dec_inf, encoded_context_input)
dec_inf = decoder2(dec_inf, encoded_context_input)
residuals_inf = residual_head(dec_inf)

decoder_model = keras.Model(
    [decoder_sequence_input, encoded_context_input],
    residuals_inf,
    name='decoder_inference_model'
)

@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(aux_past, ot_past):
    aux_past = tf.cast(aux_past, tf.float32)
    ot_past = tf.cast(ot_past, tf.float32)

    # Encoder context is computed once.
    encoded_context = encoder_model(
        aux_past,
        training=False
    )

    batch_size = tf.shape(ot_past)[0]   # ◀

    buffer = tf.concat(
        [
            ot_past,
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),
                dtype=tf.float32
            )
        ],
        axis=1
    )

    # Fixed residual baseline: last observed OT
    baseline = ot_past[:, -1:, 0:1]

    predictions = []

    for step in range(PRED_LEN):
        residual_outputs = decoder_model(
            [buffer, encoded_context],
            training=False
        )

        output_position = CONTEXT_LEN - 1 + step

        residual = residual_outputs[
            :,
            output_position:output_position + 1,
            :
        ]

        next_value = baseline + residual
        predictions.append(next_value)

        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step

            buffer = tf.concat(
                [
                    buffer[:, :input_position, :],
                    next_value,
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)

EVAL_BATCH_SIZE = 512   # ◀

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_enc_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_enc_test))

    aux_batch = tf.convert_to_tensor(
        X_enc_test[start:end],
        dtype=tf.float32
    )

    ot_past_batch = tf.convert_to_tensor(
        X_dec_test[start:end, :CONTEXT_LEN, :],
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        aux_batch,
        ot_past_batch
    ).numpy()

    pred_batches.append(pred_batch[..., 0])

y_pred = np.concatenate(pred_batches, axis=0)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)

y_test_real = ot_scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = ot_scaler.inverse_transform(
    y_pred.reshape(-1, 1)
).reshape(y_pred.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')

last_value_pred = np.repeat(
    X_dec_test[:, CONTEXT_LEN - 1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = ot_scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')

decoder_only_norm_mse = 0.1070
decoder_only_norm_mae = 0.2551
decoder_only_real_mse = 7.4608
decoder_only_real_mae = 2.1297

print('Decoder-only Residual')
print(f'Normalized MSE : {decoder_only_norm_mse:.4f}')
print(f'Normalized MAE : {decoder_only_norm_mae:.4f}')
print(f'MSE (°C²)      : {decoder_only_real_mse:.4f}')
print(f'MAE (°C)       : {decoder_only_real_mae:.4f}')

print()
print('Encoder-Decoder Residual')
print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')

sample_idx = 0

past_real = ot_scaler.inverse_transform(
    X_dec_test[sample_idx, :CONTEXT_LEN]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Encoder-Decoder Forecast')

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Residual Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-10. L19_FS_01 Patch Transformer 단변량 (Lab4 Further Study)

노트북: `L19_FS_01_Univariate_Patch_Transformer_ETTh1.ipynb`

#### AI Programming — Lecture 19

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)
```

#### 1. ETTh1 데이터 불러오기

```python
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print(df.head())

ot = df[['OT']].values.astype('float32')
```

#### 2. Chronological Split과 Standardization

```python
LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)
print("Validation:", val_scaled.shape)
print("Test:", test_scaled.shape)
```

#### 3. Forecasting Window 생성

```python
def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        past = window[:lookback]
        future = window[lookback:]
        baseline = past[-1]

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_train, y_train, y_train_res = create_windows(train_scaled, LOOKBACK, PRED_LEN)
X_val, y_val, y_val_res = create_windows(val_scaled, LOOKBACK, PRED_LEN)
X_test, y_test, y_test_res = create_windows(test_scaled, LOOKBACK, PRED_LEN)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)
```

#### 4. Overlapping Patches

```python
PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_patches(X, patch_len=16, stride=8):
    patches = []

    for start in range(0, LOOKBACK - patch_len + 1, stride):
        patch = X[:, start:start + patch_len, 0]
        patches.append(patch)

    return np.stack(patches, axis=1).astype('float32')

X_train_patch = create_patches(X_train, PATCH_LEN, STRIDE)
X_val_patch = create_patches(X_val, PATCH_LEN, STRIDE)
X_test_patch = create_patches(X_test, PATCH_LEN, STRIDE)

print("Number of patches:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)
print("One sample:", X_train_patch[0].shape)
```

#### 5. Learned Positional Embedding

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
        return inputs + self.position_embedding(positions)
```

#### 6. Transformer Encoder Block

```python
class TransformerEncoder(layers.Layer):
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
```

#### 7. Patch Transformer 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(N_PATCHES, PATCH_LEN))   # ◀

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)
x = position_layer(x)

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder1(x)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='univariate_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 8. Model Training

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_patch,
    y_train_res[..., 0],
    validation_data=(X_val_patch, y_val_res[..., 0]),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 9. Direct Multi-Horizon Evaluation

```python
pred_res = model.predict(
    X_test_patch,
    batch_size=512,   # ◀
    verbose=1
)

baseline = X_test[:, -1, 0][:, None]
y_pred = baseline + pred_res

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred.reshape(-1, 1)
).reshape(y_pred.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')
```

#### 10. Last-Value Baseline

```python
last_value_pred = np.repeat(
    X_test[:, -1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')
```

#### 11. Forecast Example

```python
sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-LOOKBACK + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Patch Transformer')
plt.axvline(0, linestyle='--')

plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Direct Multi-Horizon Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_FS_01 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)

from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print(df.head())

ot = df[['OT']].values.astype('float32')

LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀

n = len(ot)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)
print("Validation:", val_scaled.shape)
print("Test:", test_scaled.shape)

def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        past = window[:lookback]
        future = window[lookback:]
        baseline = past[-1]

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_train, y_train, y_train_res = create_windows(train_scaled, LOOKBACK, PRED_LEN)
X_val, y_val, y_val_res = create_windows(val_scaled, LOOKBACK, PRED_LEN)
X_test, y_test, y_test_res = create_windows(test_scaled, LOOKBACK, PRED_LEN)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)

PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_patches(X, patch_len=16, stride=8):
    patches = []

    for start in range(0, LOOKBACK - patch_len + 1, stride):
        patch = X[:, start:start + patch_len, 0]
        patches.append(patch)

    return np.stack(patches, axis=1).astype('float32')

X_train_patch = create_patches(X_train, PATCH_LEN, STRIDE)
X_val_patch = create_patches(X_val, PATCH_LEN, STRIDE)
X_test_patch = create_patches(X_test, PATCH_LEN, STRIDE)

print("Number of patches:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)
print("One sample:", X_train_patch[0].shape)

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
        return inputs + self.position_embedding(positions)

class TransformerEncoder(layers.Layer):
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

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(shape=(N_PATCHES, PATCH_LEN))   # ◀

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)
x = position_layer(x)

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder1(x)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='univariate_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # ◀
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_patch,
    y_train_res[..., 0],
    validation_data=(X_val_patch, y_val_res[..., 0]),
    epochs=100,   # ◀
    batch_size=64,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

pred_res = model.predict(
    X_test_patch,
    batch_size=512,   # ◀
    verbose=1
)

baseline = X_test[:, -1, 0][:, None]
y_pred = baseline + pred_res

y_test_2d = y_test[..., 0]

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)

y_test_real = scaler.inverse_transform(
    y_test_2d.reshape(-1, 1)
).reshape(y_test_2d.shape)

y_pred_real = scaler.inverse_transform(
    y_pred.reshape(-1, 1)
).reshape(y_pred.shape)

real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)
real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    y_pred_real.reshape(-1)
)

print(f'Normalized MSE : {norm_mse:.4f}')
print(f'Normalized MAE : {norm_mae:.4f}')
print(f'MSE (°C²)      : {real_mse:.4f}')
print(f'MAE (°C)       : {real_mae:.4f}')

last_value_pred = np.repeat(
    X_test[:, -1, 0][:, None],
    PRED_LEN,
    axis=1
)

baseline_norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)
baseline_norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    last_value_pred.reshape(-1)
)

last_value_real = scaler.inverse_transform(
    last_value_pred.reshape(-1, 1)
).reshape(last_value_pred.shape)

baseline_real_mse = mean_squared_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)
baseline_real_mae = mean_absolute_error(
    y_test_real.reshape(-1),
    last_value_real.reshape(-1)
)

print('Last-Value Baseline')
print(f'Normalized MSE : {baseline_norm_mse:.4f}')
print(f'Normalized MAE : {baseline_norm_mae:.4f}')
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')
print(f'MAE (°C)       : {baseline_real_mae:.4f}')

sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx]
).reshape(-1)

future_real = y_test_real[sample_idx]
pred_real = y_pred_real[sample_idx]

past_x = np.arange(-LOOKBACK + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Patch Transformer')
plt.axvline(0, linestyle='--')

plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Direct Multi-Horizon Forecast')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-11. L19_FS_02 Patch Transformer 다변량 Channel Independence

노트북: `L19_FS_02_Multivariate_CI_Patch_Transformer_ETTh1.ipynb`

#### AI Programming — Lecture 19

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)
```

#### 1. ETTh1 데이터 불러오기

```python
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

CHANNELS = [   # ◀
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())
```

#### 2. Chronological Split과 Standardization

```python
LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀
NUM_CHANNELS = len(CHANNELS)   # ◀

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]
val_raw = values[train_end:val_end]
test_raw = values[val_end:]

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)
print("Validation:", val_scaled.shape)
print("Test:", test_scaled.shape)
```

#### 3. Multivariate Forecasting Window 생성

```python
def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        past = window[:lookback]
        future = window[lookback:]

        # Last observed value for each channel
        baseline = past[-1]

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_train, y_train, y_train_res = create_windows(
    train_scaled, LOOKBACK, PRED_LEN
)
X_val, y_val, y_val_res = create_windows(
    val_scaled, LOOKBACK, PRED_LEN
)
X_test, y_test, y_test_res = create_windows(
    test_scaled, LOOKBACK, PRED_LEN
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)
```

#### 4. Channel-Independent Overlapping Patches

```python
PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_multivariate_patches(X, patch_len=16, stride=8):
    # X: [B, T, C]
    channel_patches = []

    for c in range(X.shape[2]):
        patches = []

        for start in range(0, LOOKBACK - patch_len + 1, stride):
            patch = X[:, start:start + patch_len, c]
            patches.append(patch)

        # [B, N_PATCHES, PATCH_LEN]
        patches = np.stack(patches, axis=1)
        channel_patches.append(patches)

    # [B, C, N_PATCHES, PATCH_LEN]
    return np.stack(channel_patches, axis=1).astype('float32')

X_train_patch = create_multivariate_patches(
    X_train, PATCH_LEN, STRIDE
)
X_val_patch = create_multivariate_patches(
    X_val, PATCH_LEN, STRIDE
)
X_test_patch = create_multivariate_patches(
    X_test, PATCH_LEN, STRIDE
)

print("Number of patches per channel:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)
```

#### 5. Channel을 Independent Sequence로 변환

```python
def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]   # ◀

    # [B, C, N, P] -> [B*C, N, P]
    X_ci = X_patch.reshape(
        B * NUM_CHANNELS,
        N_PATCHES,
        PATCH_LEN
    )

    # [B, H, C] -> [B, C, H] -> [B*C, H]
    y_ci = np.transpose(
        y_res,
        (0, 2, 1)
    ).reshape(
        B * NUM_CHANNELS,
        PRED_LEN
    )

    return X_ci.astype('float32'), y_ci.astype('float32')

X_train_ci, y_train_ci = to_channel_independent_inputs(
    X_train_patch, y_train_res
)
X_val_ci, y_val_ci = to_channel_independent_inputs(
    X_val_patch, y_val_res
)
X_test_ci, y_test_ci = to_channel_independent_inputs(
    X_test_patch, y_test_res
)

print("Channel-independent train X:", X_train_ci.shape)
print("Channel-independent train y:", y_train_ci.shape)
```

#### 6. Learned Positional Embedding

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

        return inputs + self.position_embedding(positions)
```

#### 7. Transformer Encoder Block

```python
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(
            ff_dim,
            activation='relu'
        )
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
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x
            + self.dropout2(
                ffn_output,
                training=training
            )
        )
```

#### 8. Shared Patch Transformer 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(   # ◀
    shape=(N_PATCHES, PATCH_LEN)
)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(
    N_PATCHES, EMBED_DIM
)
x = position_layer(x)

encoder1 = TransformerEncoder(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = encoder1(x)

encoder2 = TransformerEncoder(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='channel_independent_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4   # ◀
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 9. Model Training

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,
    y_train_ci,
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,   # ◀
    batch_size=128,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'   # ◀
)
plt.plot(
    history.history['val_loss'],
    label='Validation'   # ◀
)

plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 10. OT-Only Evaluation

```python
pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,   # ◀
    verbose=1
)

B_test = X_test.shape[0]

# [B*C, H] -> [B, C, H] -> [B, H, C]
pred_res = pred_res_ci.reshape(
    B_test,
    NUM_CHANNELS,
    PRED_LEN
)
pred_res = np.transpose(
    pred_res,
    (0, 2, 1)
)

# Reconstruct absolute predictions for all channels.
baseline = X_test[:, -1, :][:, None, :]
y_pred = baseline + pred_res

# --------------------------------------------------
# Evaluate OT only
# --------------------------------------------------
OT_IDX = CHANNELS.index('OT')   # ◀

y_test_ot = y_test[:, :, OT_IDX]
y_pred_ot = y_pred[:, :, OT_IDX]

ot_norm_mse = mean_squared_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)
ot_norm_mae = mean_absolute_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)

# Convert OT back to the original scale.
ot_mean = scaler.mean_[OT_IDX]
ot_scale = scaler.scale_[OT_IDX]

y_test_ot_real = (
    y_test_ot * ot_scale + ot_mean
)
y_pred_ot_real = (
    y_pred_ot * ot_scale + ot_mean
)

ot_real_mse = mean_squared_error(
    y_test_ot_real.reshape(-1),
    y_pred_ot_real.reshape(-1)
)
ot_real_mae = mean_absolute_error(
    y_test_ot_real.reshape(-1),
    y_pred_ot_real.reshape(-1)
)

print('OT-Only Performance')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')
```

#### 11. Further Studies 1과 비교

```python
fs1_norm_mse = 0.0507
fs1_norm_mae = 0.1654
fs1_real_mse = 3.5340
fs1_real_mae = 1.3808

print('Further Studies 1: Univariate OT')
print(f'Normalized MSE : {fs1_norm_mse:.4f}')
print(f'Normalized MAE : {fs1_norm_mae:.4f}')
print(f'MSE (°C²)      : {fs1_real_mse:.4f}')
print(f'MAE (°C)       : {fs1_real_mae:.4f}')

print()
print('Further Studies 2: Multivariate Shared Training / OT Evaluation')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')
```

#### 12. OT Forecast Example

```python
sample_idx = 0

past_ot_real = (
    X_test[sample_idx, :, OT_IDX] * ot_scale
    + ot_mean
)

future_ot_real = y_test_ot_real[sample_idx]
pred_ot_real = y_pred_ot_real[sample_idx]

past_x = np.arange(-LOOKBACK + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))

plt.plot(
    past_x,
    past_ot_real,
    label='Past OT'   # ◀
)
plt.plot(
    future_x,
    future_ot_real,
    label='Ground Truth'   # ◀
)
plt.plot(
    future_x,
    pred_ot_real,
    label='Patch Transformer'   # ◀
)

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('OT Forecast: Multivariate Shared Training')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_FS_02 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)

from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

CHANNELS = [   # ◀
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())

LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀
NUM_CHANNELS = len(CHANNELS)   # ◀

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]
val_raw = values[train_end:val_end]
test_raw = values[val_end:]

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)
print("Validation:", val_scaled.shape)
print("Test:", test_scaled.shape)

def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        past = window[:lookback]
        future = window[lookback:]

        # Last observed value for each channel
        baseline = past[-1]

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32'),
        np.array(Y_res, dtype='float32')
    )

X_train, y_train, y_train_res = create_windows(
    train_scaled, LOOKBACK, PRED_LEN
)
X_val, y_val, y_val_res = create_windows(
    val_scaled, LOOKBACK, PRED_LEN
)
X_test, y_test, y_test_res = create_windows(
    test_scaled, LOOKBACK, PRED_LEN
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)

PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_multivariate_patches(X, patch_len=16, stride=8):
    # X: [B, T, C]
    channel_patches = []

    for c in range(X.shape[2]):
        patches = []

        for start in range(0, LOOKBACK - patch_len + 1, stride):
            patch = X[:, start:start + patch_len, c]
            patches.append(patch)

        # [B, N_PATCHES, PATCH_LEN]
        patches = np.stack(patches, axis=1)
        channel_patches.append(patches)

    # [B, C, N_PATCHES, PATCH_LEN]
    return np.stack(channel_patches, axis=1).astype('float32')

X_train_patch = create_multivariate_patches(
    X_train, PATCH_LEN, STRIDE
)
X_val_patch = create_multivariate_patches(
    X_val, PATCH_LEN, STRIDE
)
X_test_patch = create_multivariate_patches(
    X_test, PATCH_LEN, STRIDE
)

print("Number of patches per channel:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)

def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]   # ◀

    # [B, C, N, P] -> [B*C, N, P]
    X_ci = X_patch.reshape(
        B * NUM_CHANNELS,
        N_PATCHES,
        PATCH_LEN
    )

    # [B, H, C] -> [B, C, H] -> [B*C, H]
    y_ci = np.transpose(
        y_res,
        (0, 2, 1)
    ).reshape(
        B * NUM_CHANNELS,
        PRED_LEN
    )

    return X_ci.astype('float32'), y_ci.astype('float32')

X_train_ci, y_train_ci = to_channel_independent_inputs(
    X_train_patch, y_train_res
)
X_val_ci, y_val_ci = to_channel_independent_inputs(
    X_val_patch, y_val_res
)
X_test_ci, y_test_ci = to_channel_independent_inputs(
    X_test_patch, y_test_res
)

print("Channel-independent train X:", X_train_ci.shape)
print("Channel-independent train y:", y_train_ci.shape)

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

        return inputs + self.position_embedding(positions)

class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(
            ff_dim,
            activation='relu'
        )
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
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x
            + self.dropout2(
                ffn_output,
                training=training
            )
        )

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(   # ◀
    shape=(N_PATCHES, PATCH_LEN)
)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(
    N_PATCHES, EMBED_DIM
)
x = position_layer(x)

encoder1 = TransformerEncoder(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = encoder1(x)

encoder2 = TransformerEncoder(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='channel_independent_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4   # ◀
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,
    y_train_ci,
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,   # ◀
    batch_size=128,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'   # ◀
)
plt.plot(
    history.history['val_loss'],
    label='Validation'   # ◀
)

plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,   # ◀
    verbose=1
)

B_test = X_test.shape[0]

# [B*C, H] -> [B, C, H] -> [B, H, C]
pred_res = pred_res_ci.reshape(
    B_test,
    NUM_CHANNELS,
    PRED_LEN
)
pred_res = np.transpose(
    pred_res,
    (0, 2, 1)
)

# Reconstruct absolute predictions for all channels.
baseline = X_test[:, -1, :][:, None, :]
y_pred = baseline + pred_res

# --------------------------------------------------
# Evaluate OT only
# --------------------------------------------------
OT_IDX = CHANNELS.index('OT')   # ◀

y_test_ot = y_test[:, :, OT_IDX]
y_pred_ot = y_pred[:, :, OT_IDX]

ot_norm_mse = mean_squared_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)
ot_norm_mae = mean_absolute_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)

# Convert OT back to the original scale.
ot_mean = scaler.mean_[OT_IDX]
ot_scale = scaler.scale_[OT_IDX]

y_test_ot_real = (
    y_test_ot * ot_scale + ot_mean
)
y_pred_ot_real = (
    y_pred_ot * ot_scale + ot_mean
)

ot_real_mse = mean_squared_error(
    y_test_ot_real.reshape(-1),
    y_pred_ot_real.reshape(-1)
)
ot_real_mae = mean_absolute_error(
    y_test_ot_real.reshape(-1),
    y_pred_ot_real.reshape(-1)
)

print('OT-Only Performance')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')

fs1_norm_mse = 0.0507
fs1_norm_mae = 0.1654
fs1_real_mse = 3.5340
fs1_real_mae = 1.3808

print('Further Studies 1: Univariate OT')
print(f'Normalized MSE : {fs1_norm_mse:.4f}')
print(f'Normalized MAE : {fs1_norm_mae:.4f}')
print(f'MSE (°C²)      : {fs1_real_mse:.4f}')
print(f'MAE (°C)       : {fs1_real_mae:.4f}')

print()
print('Further Studies 2: Multivariate Shared Training / OT Evaluation')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')

sample_idx = 0

past_ot_real = (
    X_test[sample_idx, :, OT_IDX] * ot_scale
    + ot_mean
)

future_ot_real = y_test_ot_real[sample_idx]
pred_ot_real = y_pred_ot_real[sample_idx]

past_x = np.arange(-LOOKBACK + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))

plt.plot(
    past_x,
    past_ot_real,
    label='Past OT'   # ◀
)
plt.plot(
    future_x,
    future_ot_real,
    label='Ground Truth'   # ◀
)
plt.plot(
    future_x,
    pred_ot_real,
    label='Patch Transformer'   # ◀
)

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('OT Forecast: Multivariate Shared Training')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-12. L19_FS_03 Patch Transformer 다변량 CI + RevIN

노트북: `L19_FS_03_Multivariate_CI_Patch_Transformer_RevIN_ETTh1.ipynb`

#### AI Programming — Lecture 19

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)
```

#### 1. ETTh1 데이터 불러오기

```python
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

CHANNELS = [   # ◀
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())
```

#### 2. Chronological Split

```python
LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀
NUM_CHANNELS = len(CHANNELS)   # ◀

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]
val_raw = values[train_end:val_end]
test_raw = values[val_end:]

print("Train:", train_raw.shape)
print("Validation:", val_raw.shape)
print("Test:", test_raw.shape)

# This scaler is used ONLY to report normalized metrics
# comparable with FS1 and FS2.
report_scaler = StandardScaler()
report_scaler.fit(train_raw)
```

#### 3. Multivariate Forecasting Window 생성

```python
def create_windows(values, lookback=96, pred_len=24):
    X, Y = [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        past = window[:lookback]
        future = window[lookback:]

        X.append(past)
        Y.append(future)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train_raw, y_train_raw = create_windows(
    train_raw, LOOKBACK, PRED_LEN
)
X_val_raw, y_val_raw = create_windows(
    val_raw, LOOKBACK, PRED_LEN
)
X_test_raw, y_test_raw = create_windows(
    test_raw, LOOKBACK, PRED_LEN
)

print("X_train:", X_train_raw.shape)
print("y_train:", y_train_raw.shape)
print("X_val  :", X_val_raw.shape)
print("X_test :", X_test_raw.shape)
```

#### 4. RevIN — 각 Input Window를 개별 Normalization

```python
REVIN_EPS = 1e-5   # ◀

def apply_revin(X_raw, y_raw, eps=1e-5):
    # Statistics are computed from the input window only.
    # Shapes: [B, 1, C]
    mean = np.mean(
        X_raw,
        axis=1,
        keepdims=True
    )

    var = np.var(
        X_raw,
        axis=1,
        keepdims=True
    )

    std = np.sqrt(var + eps)

    X_norm = (X_raw - mean) / std
    y_norm = (y_raw - mean) / std

    # Residual target in the RevIN-normalized space.
    baseline_norm = X_norm[:, -1:, :]
    y_res_norm = y_norm - baseline_norm

    return (
        X_norm.astype('float32'),
        y_norm.astype('float32'),
        y_res_norm.astype('float32'),
        mean.astype('float32'),
        std.astype('float32')
    )

(
    X_train,
    y_train,
    y_train_res,
    train_mean,
    train_std
) = apply_revin(
    X_train_raw,
    y_train_raw,
    REVIN_EPS
)

(
    X_val,
    y_val,
    y_val_res,
    val_mean,
    val_std
) = apply_revin(
    X_val_raw,
    y_val_raw,
    REVIN_EPS
)

(
    X_test,
    y_test,
    y_test_res,
    test_mean,
    test_std
) = apply_revin(
    X_test_raw,
    y_test_raw,
    REVIN_EPS
)

print("RevIN input shape:", X_train.shape)
print("RevIN mean shape :", train_mean.shape)
print("RevIN std shape  :", train_std.shape)
```

#### 5. Channel-Independent Overlapping Patches

```python
PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_multivariate_patches(X, patch_len=16, stride=8):
    # X: [B, T, C]
    channel_patches = []

    for c in range(X.shape[2]):
        patches = []

        for start in range(
            0,
            LOOKBACK - patch_len + 1,
            stride
        ):
            patch = X[:, start:start + patch_len, c]
            patches.append(patch)

        # [B, N_PATCHES, PATCH_LEN]
        patches = np.stack(
            patches,
            axis=1
        )
        channel_patches.append(patches)

    # [B, C, N_PATCHES, PATCH_LEN]
    return np.stack(
        channel_patches,
        axis=1
    ).astype('float32')

X_train_patch = create_multivariate_patches(
    X_train, PATCH_LEN, STRIDE
)
X_val_patch = create_multivariate_patches(
    X_val, PATCH_LEN, STRIDE
)
X_test_patch = create_multivariate_patches(
    X_test, PATCH_LEN, STRIDE
)

print("Number of patches per channel:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)
```

#### 6. Channel을 Independent Sequence로 변환

```python
def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]   # ◀

    # [B, C, N, P] -> [B*C, N, P]
    X_ci = X_patch.reshape(
        B * NUM_CHANNELS,
        N_PATCHES,
        PATCH_LEN
    )

    # [B, H, C] -> [B, C, H] -> [B*C, H]
    y_ci = np.transpose(
        y_res,
        (0, 2, 1)
    ).reshape(
        B * NUM_CHANNELS,
        PRED_LEN
    )

    return (
        X_ci.astype('float32'),
        y_ci.astype('float32')
    )

X_train_ci, y_train_ci = to_channel_independent_inputs(
    X_train_patch,
    y_train_res
)
X_val_ci, y_val_ci = to_channel_independent_inputs(
    X_val_patch,
    y_val_res
)
X_test_ci, y_test_ci = to_channel_independent_inputs(
    X_test_patch,
    y_test_res
)

print("Channel-independent train X:", X_train_ci.shape)
print("Channel-independent train y:", y_train_ci.shape)
```

#### 7. Learned Positional Embedding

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
            0,
            keras.ops.shape(inputs)[1],
            1
        )

        return (
            inputs
            + self.position_embedding(positions)
        )
```

#### 8. Transformer Encoder Block

```python
class TransformerEncoder(layers.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim,
        dropout=0.1
    ):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(
            ff_dim,
            activation='relu'
        )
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
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x
            + self.dropout2(
                ffn_output,
                training=training
            )
        )
```

#### 9. Shared Patch Transformer 구성

```python
EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(   # ◀
    shape=(N_PATCHES, PATCH_LEN)
)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(
    N_PATCHES,
    EMBED_DIM
)
x = position_layer(x)

encoder1 = TransformerEncoder(
    EMBED_DIM,
    NUM_HEADS,
    FF_DIM,
    DROPOUT
)
x = encoder1(x)

encoder2 = TransformerEncoder(
    EMBED_DIM,
    NUM_HEADS,
    FF_DIM,
    DROPOUT
)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='channel_independent_patch_transformer_revin'
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4   # ◀
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()
```

#### 10. Model Training

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,
    y_train_ci,
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,   # ◀
    batch_size=128,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'   # ◀
)
plt.plot(
    history.history['val_loss'],
    label='Validation'   # ◀
)

plt.xlabel('Epoch')
plt.ylabel('RevIN-Normalized Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
```

#### 11. RevIN⁻¹로 Forecast 복원

```python
pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,   # ◀
    verbose=1
)

B_test = X_test.shape[0]

# [B*C, H] -> [B, C, H] -> [B, H, C]
pred_res = pred_res_ci.reshape(
    B_test,
    NUM_CHANNELS,
    PRED_LEN
)

pred_res = np.transpose(
    pred_res,
    (0, 2, 1)
)

# Last observed value in the RevIN-normalized space.
baseline_norm = X_test[:, -1, :][:, None, :]

# Normalized absolute prediction.
y_pred_norm = baseline_norm + pred_res

# RevIN inverse transform.
y_pred_raw = (
    y_pred_norm * test_std
    + test_mean
)

print("Prediction shape:", y_pred_raw.shape)
```

#### 12. OT-Only Evaluation

```python
OT_IDX = CHANNELS.index('OT')   # ◀

y_test_ot_raw = y_test_raw[:, :, OT_IDX]
y_pred_ot_raw = y_pred_raw[:, :, OT_IDX]

# Original-scale metrics
ot_real_mse = mean_squared_error(
    y_test_ot_raw.reshape(-1),
    y_pred_ot_raw.reshape(-1)
)

ot_real_mae = mean_absolute_error(
    y_test_ot_raw.reshape(-1),
    y_pred_ot_raw.reshape(-1)
)

# Global train-set scale used only for comparable reporting.
ot_mean_global = report_scaler.mean_[OT_IDX]
ot_scale_global = report_scaler.scale_[OT_IDX]

y_test_ot_report = (
    y_test_ot_raw - ot_mean_global
) / ot_scale_global

y_pred_ot_report = (
    y_pred_ot_raw - ot_mean_global
) / ot_scale_global

ot_norm_mse = mean_squared_error(
    y_test_ot_report.reshape(-1),
    y_pred_ot_report.reshape(-1)
)

ot_norm_mae = mean_absolute_error(
    y_test_ot_report.reshape(-1),
    y_pred_ot_report.reshape(-1)
)

print('FS3: RevIN + Multivariate Shared Training / OT Evaluation')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')
```

#### 13. FS1 / FS2 / FS3 비교

```python
fs1 = {
    'Model': 'FS1: Univariate Patch',
    'Norm MSE': 0.0507,
    'Norm MAE': 0.1654,
    'MSE (°C²)': 3.5340,
    'MAE (°C)': 1.3808
}

fs2 = {
    'Model': 'FS2: Multivariate Shared',
    'Norm MSE': 0.0543,
    'Norm MAE': 0.1627,
    'MSE (°C²)': 3.7878,
    'MAE (°C)': 1.3584
}

fs3 = {
    'Model': 'FS3: Multivariate Shared + RevIN',
    'Norm MSE': ot_norm_mse,
    'Norm MAE': ot_norm_mae,
    'MSE (°C²)': ot_real_mse,
    'MAE (°C)': ot_real_mae
}

results = pd.DataFrame(
    [fs1, fs2, fs3]
)

display(results.round(4))
```

#### 14. OT Forecast Example

```python
sample_idx = 0

past_ot_raw = X_test_raw[
    sample_idx,
    :,
    OT_IDX
]

future_ot_raw = y_test_ot_raw[
    sample_idx
]

pred_ot_raw = y_pred_ot_raw[
    sample_idx
]

past_x = np.arange(
    -LOOKBACK + 1,
    1
)

future_x = np.arange(
    1,
    PRED_LEN + 1
)

plt.figure(figsize=(10, 4))

plt.plot(
    past_x,
    past_ot_raw,
    label='Past OT'   # ◀
)

plt.plot(
    future_x,
    future_ot_raw,
    label='Ground Truth'   # ◀
)

plt.plot(
    future_x,
    pred_ot_raw,
    label='Patch Transformer + RevIN'   # ◀
)

plt.axvline(
    0,
    linestyle='--'
)

plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('OT Forecast with RevIN')
plt.legend()
plt.grid(True)
plt.show()
```

#### L19_FS_03 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42   # ◀
keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("GPU:", gpus)

from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')   # ◀

df = pd.read_csv(DATA_PATH)   # ◀

CHANNELS = [   # ◀
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())

LOOKBACK = 96   # ◀
PRED_LEN = 24   # ◀
NUM_CHANNELS = len(CHANNELS)   # ◀

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]
val_raw = values[train_end:val_end]
test_raw = values[val_end:]

print("Train:", train_raw.shape)
print("Validation:", val_raw.shape)
print("Test:", test_raw.shape)

# This scaler is used ONLY to report normalized metrics
# comparable with FS1 and FS2.
report_scaler = StandardScaler()
report_scaler.fit(train_raw)

def create_windows(values, lookback=96, pred_len=24):
    X, Y = [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        past = window[:lookback]
        future = window[lookback:]

        X.append(past)
        Y.append(future)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train_raw, y_train_raw = create_windows(
    train_raw, LOOKBACK, PRED_LEN
)
X_val_raw, y_val_raw = create_windows(
    val_raw, LOOKBACK, PRED_LEN
)
X_test_raw, y_test_raw = create_windows(
    test_raw, LOOKBACK, PRED_LEN
)

print("X_train:", X_train_raw.shape)
print("y_train:", y_train_raw.shape)
print("X_val  :", X_val_raw.shape)
print("X_test :", X_test_raw.shape)

REVIN_EPS = 1e-5   # ◀

def apply_revin(X_raw, y_raw, eps=1e-5):
    # Statistics are computed from the input window only.
    # Shapes: [B, 1, C]
    mean = np.mean(
        X_raw,
        axis=1,
        keepdims=True
    )

    var = np.var(
        X_raw,
        axis=1,
        keepdims=True
    )

    std = np.sqrt(var + eps)

    X_norm = (X_raw - mean) / std
    y_norm = (y_raw - mean) / std

    # Residual target in the RevIN-normalized space.
    baseline_norm = X_norm[:, -1:, :]
    y_res_norm = y_norm - baseline_norm

    return (
        X_norm.astype('float32'),
        y_norm.astype('float32'),
        y_res_norm.astype('float32'),
        mean.astype('float32'),
        std.astype('float32')
    )

(
    X_train,
    y_train,
    y_train_res,
    train_mean,
    train_std
) = apply_revin(
    X_train_raw,
    y_train_raw,
    REVIN_EPS
)

(
    X_val,
    y_val,
    y_val_res,
    val_mean,
    val_std
) = apply_revin(
    X_val_raw,
    y_val_raw,
    REVIN_EPS
)

(
    X_test,
    y_test,
    y_test_res,
    test_mean,
    test_std
) = apply_revin(
    X_test_raw,
    y_test_raw,
    REVIN_EPS
)

print("RevIN input shape:", X_train.shape)
print("RevIN mean shape :", train_mean.shape)
print("RevIN std shape  :", train_std.shape)

PATCH_LEN = 16   # ◀
STRIDE = 8   # ◀

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1   # ◀

def create_multivariate_patches(X, patch_len=16, stride=8):
    # X: [B, T, C]
    channel_patches = []

    for c in range(X.shape[2]):
        patches = []

        for start in range(
            0,
            LOOKBACK - patch_len + 1,
            stride
        ):
            patch = X[:, start:start + patch_len, c]
            patches.append(patch)

        # [B, N_PATCHES, PATCH_LEN]
        patches = np.stack(
            patches,
            axis=1
        )
        channel_patches.append(patches)

    # [B, C, N_PATCHES, PATCH_LEN]
    return np.stack(
        channel_patches,
        axis=1
    ).astype('float32')

X_train_patch = create_multivariate_patches(
    X_train, PATCH_LEN, STRIDE
)
X_val_patch = create_multivariate_patches(
    X_val, PATCH_LEN, STRIDE
)
X_test_patch = create_multivariate_patches(
    X_test, PATCH_LEN, STRIDE
)

print("Number of patches per channel:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)

def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]   # ◀

    # [B, C, N, P] -> [B*C, N, P]
    X_ci = X_patch.reshape(
        B * NUM_CHANNELS,
        N_PATCHES,
        PATCH_LEN
    )

    # [B, H, C] -> [B, C, H] -> [B*C, H]
    y_ci = np.transpose(
        y_res,
        (0, 2, 1)
    ).reshape(
        B * NUM_CHANNELS,
        PRED_LEN
    )

    return (
        X_ci.astype('float32'),
        y_ci.astype('float32')
    )

X_train_ci, y_train_ci = to_channel_independent_inputs(
    X_train_patch,
    y_train_res
)
X_val_ci, y_val_ci = to_channel_independent_inputs(
    X_val_patch,
    y_val_res
)
X_test_ci, y_test_ci = to_channel_independent_inputs(
    X_test_patch,
    y_test_res
)

print("Channel-independent train X:", X_train_ci.shape)
print("Channel-independent train y:", y_train_ci.shape)

class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()

        self.position_embedding = layers.Embedding(
            input_dim=max_len,
            output_dim=embed_dim
        )

    def call(self, inputs):
        positions = keras.ops.arange(
            0,
            keras.ops.shape(inputs)[1],
            1
        )

        return (
            inputs
            + self.position_embedding(positions)
        )

class TransformerEncoder(layers.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim,
        dropout=0.1
    ):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(
            ff_dim,
            activation='relu'
        )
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
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        ffn_output = self.dense2(
            self.dense1(x)
        )

        return self.norm2(
            x
            + self.dropout2(
                ffn_output,
                training=training
            )
        )

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
DROPOUT = 0.1   # ◀

inputs = keras.Input(   # ◀
    shape=(N_PATCHES, PATCH_LEN)
)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)

position_layer = LearnedPositionalEmbedding(
    N_PATCHES,
    EMBED_DIM
)
x = position_layer(x)

encoder1 = TransformerEncoder(
    EMBED_DIM,
    NUM_HEADS,
    FF_DIM,
    DROPOUT
)
x = encoder1(x)

encoder2 = TransformerEncoder(
    EMBED_DIM,
    NUM_HEADS,
    FF_DIM,
    DROPOUT
)
x = encoder2(x)

flatten_layer = layers.Flatten()
x = flatten_layer(x)

output_layer = layers.Dense(PRED_LEN)
outputs = output_layer(x)

model = keras.Model(
    inputs,
    outputs,
    name='channel_independent_patch_transformer_revin'
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4   # ◀
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,   # ◀
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,
    y_train_ci,
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,   # ◀
    batch_size=128,   # ◀
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'   # ◀
)
plt.plot(
    history.history['val_loss'],
    label='Validation'   # ◀
)

plt.xlabel('Epoch')
plt.ylabel('RevIN-Normalized Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,   # ◀
    verbose=1
)

B_test = X_test.shape[0]

# [B*C, H] -> [B, C, H] -> [B, H, C]
pred_res = pred_res_ci.reshape(
    B_test,
    NUM_CHANNELS,
    PRED_LEN
)

pred_res = np.transpose(
    pred_res,
    (0, 2, 1)
)

# Last observed value in the RevIN-normalized space.
baseline_norm = X_test[:, -1, :][:, None, :]

# Normalized absolute prediction.
y_pred_norm = baseline_norm + pred_res

# RevIN inverse transform.
y_pred_raw = (
    y_pred_norm * test_std
    + test_mean
)

print("Prediction shape:", y_pred_raw.shape)

OT_IDX = CHANNELS.index('OT')   # ◀

y_test_ot_raw = y_test_raw[:, :, OT_IDX]
y_pred_ot_raw = y_pred_raw[:, :, OT_IDX]

# Original-scale metrics
ot_real_mse = mean_squared_error(
    y_test_ot_raw.reshape(-1),
    y_pred_ot_raw.reshape(-1)
)

ot_real_mae = mean_absolute_error(
    y_test_ot_raw.reshape(-1),
    y_pred_ot_raw.reshape(-1)
)

# Global train-set scale used only for comparable reporting.
ot_mean_global = report_scaler.mean_[OT_IDX]
ot_scale_global = report_scaler.scale_[OT_IDX]

y_test_ot_report = (
    y_test_ot_raw - ot_mean_global
) / ot_scale_global

y_pred_ot_report = (
    y_pred_ot_raw - ot_mean_global
) / ot_scale_global

ot_norm_mse = mean_squared_error(
    y_test_ot_report.reshape(-1),
    y_pred_ot_report.reshape(-1)
)

ot_norm_mae = mean_absolute_error(
    y_test_ot_report.reshape(-1),
    y_pred_ot_report.reshape(-1)
)

print('FS3: RevIN + Multivariate Shared Training / OT Evaluation')
print(f'Normalized MSE : {ot_norm_mse:.4f}')
print(f'Normalized MAE : {ot_norm_mae:.4f}')
print(f'MSE (°C²)      : {ot_real_mse:.4f}')
print(f'MAE (°C)       : {ot_real_mae:.4f}')

fs1 = {
    'Model': 'FS1: Univariate Patch',
    'Norm MSE': 0.0507,
    'Norm MAE': 0.1654,
    'MSE (°C²)': 3.5340,
    'MAE (°C)': 1.3808
}

fs2 = {
    'Model': 'FS2: Multivariate Shared',
    'Norm MSE': 0.0543,
    'Norm MAE': 0.1627,
    'MSE (°C²)': 3.7878,
    'MAE (°C)': 1.3584
}

fs3 = {
    'Model': 'FS3: Multivariate Shared + RevIN',
    'Norm MSE': ot_norm_mse,
    'Norm MAE': ot_norm_mae,
    'MSE (°C²)': ot_real_mse,
    'MAE (°C)': ot_real_mae
}

results = pd.DataFrame(
    [fs1, fs2, fs3]
)

display(results.round(4))

sample_idx = 0

past_ot_raw = X_test_raw[
    sample_idx,
    :,
    OT_IDX
]

future_ot_raw = y_test_ot_raw[
    sample_idx
]

pred_ot_raw = y_pred_ot_raw[
    sample_idx
]

past_x = np.arange(
    -LOOKBACK + 1,
    1
)

future_x = np.arange(
    1,
    PRED_LEN + 1
)

plt.figure(figsize=(10, 4))

plt.plot(
    past_x,
    past_ot_raw,
    label='Past OT'   # ◀
)

plt.plot(
    future_x,
    future_ot_raw,
    label='Ground Truth'   # ◀
)

plt.plot(
    future_x,
    pred_ot_raw,
    label='Patch Transformer + RevIN'   # ◀
)

plt.axvline(
    0,
    linestyle='--'
)

plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('OT Forecast with RevIN')
plt.legend()
plt.grid(True)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-13. L20 I-JEPA 자기지도학습 CIFAR-10

노트북: `L20_IJEPA_SSL.ipynb`

#### 0. 실습 환경 설정

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

IMAGE_SIZE = 32   # ◀
PATCH_SIZE = 4   # ◀
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE   # ◀
NUM_PATCHES = GRID_SIZE * GRID_SIZE   # ◀
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3   # ◀

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
ENCODER_DEPTH = 2   # ◀

TARGET_BLOCK = 3   # ◀
EMA_MOMENTUM = 0.99   # ◀

SSL_TRAIN_SAMPLES = 10000   # ◀
SSL_BATCH_SIZE = 128   # ◀
SSL_EPOCHS = 5   # ◀
SSL_LR = 1e-3   # ◀

PROBE_TRAIN_SAMPLES = 10000   # ◀
PROBE_TEST_SAMPLES = 5000   # ◀
PROBE_EPOCHS = 10   # ◀

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "CPU")
print("Patch grid:", GRID_SIZE, "x", GRID_SIZE)
print("Number of patches:", NUM_PATCHES)
```

#### 1. CIFAR-10 불러오기

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()   # ◀

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train = y_train.squeeze()
y_test = y_test.squeeze()

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

#### 2. Image를 Patch로 나누기

```python
def patchify(images):
    patches = tf.image.extract_patches(
        images=images,
        sizes=[1, PATCH_SIZE, PATCH_SIZE, 1],
        strides=[1, PATCH_SIZE, PATCH_SIZE, 1],
        rates=[1, 1, 1, 1],
        padding="VALID",
    )
    b = tf.shape(images)[0]
    return tf.reshape(patches, [b, NUM_PATCHES, PATCH_DIM])

sample_patches = patchify(tf.convert_to_tensor(x_train[:4]))
print("Patch tensor:", sample_patches.shape)
```

#### 3. Context와 Target Block 만들기

```python
def sample_block_indices(grid_size=GRID_SIZE, block_size=TARGET_BLOCK):
    max_start = grid_size - block_size
    row = np.random.randint(0, max_start + 1)
    col = np.random.randint(0, max_start + 1)

    target = []
    for r in range(row, row + block_size):
        for c in range(col, col + block_size):
            target.append(r * grid_size + c)

    target = np.array(target, dtype=np.int32)
    target_set = set(target.tolist())

    context = np.array(
        [i for i in range(grid_size * grid_size) if i not in target_set],
        dtype=np.int32,
    )
    return context, target

context_idx, target_idx = sample_block_indices()
print("Context:", len(context_idx))
print("Target :", len(target_idx))
print("Target indices:", target_idx)
```

#### Target block 시각화

```python
def visualize_mask(image, target_indices):
    masked = image.copy()

    for idx in target_indices:
        r, c = idx // GRID_SIZE, idx % GRID_SIZE
        r0, r1 = r * PATCH_SIZE, (r + 1) * PATCH_SIZE
        c0, c1 = c * PATCH_SIZE, (c + 1) * PATCH_SIZE
        masked[r0:r1, c0:c1] = 0.0

    plt.figure(figsize=(8, 3))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(masked)
    plt.title("Context encoder")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.title("Target encoder: full image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

_, target_example = sample_block_indices()
visualize_mask(x_train[0], target_example)
```

#### 4. Tiny Transformer Block

```python
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

    def call(self, x, training=False):
        a = self.attn(x, x, training=training)
        x = self.norm1(x + a)

        f = self.ffn(x, training=training)
        return self.norm2(x + f)
```

#### 5. Context / Target Encoder

```python
class PatchTransformerEncoder(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim, depth):
        super().__init__()

        self.projection = layers.Dense(embed_dim)

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(1, num_patches, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(depth)
        ]

        self.final_norm = layers.LayerNormalization()

    def call(self, patches, indices, training=False):
        selected = tf.gather(patches, indices, axis=1)
        x = self.projection(selected)

        pos = tf.gather(
            self.position_embedding[0],
            indices,
            axis=0,
        )

        x = x + pos[None, :, :]

        for block in self.blocks:
            x = block(x, training=training)

        return self.final_norm(x)
```

#### 6. Predictor

```python
class JEPAPredictor(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.target_token = self.add_weight(
            name="target_query_token",
            shape=(1, 1, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.target_position_embedding = self.add_weight(
            name="target_position_embedding",
            shape=(1, num_patches, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
        )

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])

    def call(self, context_repr, target_indices, training=False):
        batch_size = tf.shape(context_repr)[0]   # ◀

        target_pos = tf.gather(
            self.target_position_embedding[0],
            target_indices,
            axis=0,
        )

        query = self.target_token + target_pos[None, :, :]
        query = tf.repeat(query, repeats=batch_size, axis=0)

        predicted = self.cross_attention(
            query=query,
            key=context_repr,
            value=context_repr,
            training=training,
        )

        x = self.norm1(query + predicted)
        return self.norm2(x + self.ffn(x, training=training))
```

#### 7. Online / Target Network 초기화

```python
online_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

target_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

predictor = JEPAPredictor(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM
)

all_indices = np.arange(NUM_PATCHES, dtype=np.int32)

dummy_images = tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3))
dummy_patches = patchify(dummy_images)
dummy_context, dummy_target = sample_block_indices()

context_repr = online_encoder(dummy_patches, dummy_context)
_ = target_encoder(dummy_patches, all_indices)
_ = predictor(context_repr, dummy_target)

target_encoder.set_weights(online_encoder.get_weights())
target_encoder.trainable = False

print("Online encoder params:", online_encoder.count_params())
print("Predictor params:", predictor.count_params())
```

#### 8. Latent Prediction Loss

```python
def compute_jepa_loss(images, context_indices, target_indices, training=True):
    patches = patchify(images)

    # Context encoder: visible patches only
    context_repr = online_encoder(
        patches,
        context_indices,
        training=training,
    )

    # Target encoder: FULL image
    target_full = target_encoder(
        patches,
        all_indices,
        training=False,
    )

    # Target 위치 representation만 선택
    target_repr = tf.gather(
        target_full,
        target_indices,
        axis=1,
    )

    target_repr = tf.stop_gradient(target_repr)

    # Predictor: context + target position query
    predicted_repr = predictor(
        context_repr,
        target_indices,
        training=training,
    )

    predicted_norm = tf.math.l2_normalize(predicted_repr, axis=-1)
    target_norm = tf.math.l2_normalize(target_repr, axis=-1)

    loss = tf.reduce_mean(
        tf.square(predicted_norm - target_norm)
    )

    cosine = tf.reduce_mean(
        tf.reduce_sum(predicted_norm * target_norm, axis=-1)
    )

    return loss, cosine
```

#### 9. EMA Target Encoder

```python
def update_target_encoder(
    online_model,
    target_model,
    momentum=EMA_MOMENTUM,
):
    for online_w, target_w in zip(
        online_model.weights,
        target_model.weights,
    ):
        target_w.assign(
            momentum * target_w
            + (1.0 - momentum) * online_w
        )
```

#### 10. Self-Supervised Dataset

```python
x_ssl = x_train[:SSL_TRAIN_SAMPLES]

ssl_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_ssl)
    .shuffle(SSL_TRAIN_SAMPLES, seed=SEED)
    .batch(SSL_BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

print("SSL images:", x_ssl.shape)
```

#### 11. Mini I-JEPA Pretraining

```python
optimizer = keras.optimizers.Adam(learning_rate=SSL_LR)   # ◀

ssl_loss_history = []
ssl_cosine_history = []

for epoch in range(SSL_EPOCHS):
    losses = []
    cosines = []

    for images in ssl_dataset:
        context_indices, target_indices = sample_block_indices()

        with tf.GradientTape() as tape:
            loss, cosine = compute_jepa_loss(
                images,
                context_indices,
                target_indices,
                training=True,
            )

        variables = (
            online_encoder.trainable_variables
            + predictor.trainable_variables
        )

        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))

        update_target_encoder(
            online_encoder,
            target_encoder,
        )

        losses.append(float(loss))
        cosines.append(float(cosine))

    mean_loss = np.mean(losses)
    mean_cosine = np.mean(cosines)

    ssl_loss_history.append(mean_loss)
    ssl_cosine_history.append(mean_cosine)

    print(
        f"Epoch {epoch+1:02d}/{SSL_EPOCHS} | "
        f"loss={mean_loss:.5f} | "
        f"cosine={mean_cosine:.4f}"
    )
```

#### 12. Pretraining 결과 확인

```python
plt.figure(figsize=(6, 4))
plt.plot(ssl_loss_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Latent Prediction Loss")
plt.title("Mini I-JEPA Pretraining Loss")
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(ssl_cosine_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Cosine Similarity")
plt.title("Predicted vs. Target Representation")
plt.grid(alpha=0.3)
plt.show()
```

#### 13. Encoder Feature 추출

```python
def extract_features(encoder, images, batch_size=256):   # ◀
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(batch_size)
    features = []

    for batch in dataset:
        patches = patchify(batch)

        reps = encoder(
            patches,
            all_indices,
            training=False,
        )

        # 전체 patch representation 평균
        image_features = tf.reduce_mean(reps, axis=1)
        features.append(image_features.numpy())

    return np.concatenate(features, axis=0)

probe_x_train = x_train[:PROBE_TRAIN_SAMPLES]
probe_y_train = y_train[:PROBE_TRAIN_SAMPLES]

probe_x_test = x_test[:PROBE_TEST_SAMPLES]
probe_y_test = y_test[:PROBE_TEST_SAMPLES]

jepa_train_features = extract_features(
    online_encoder,
    probe_x_train,
)

jepa_test_features = extract_features(
    online_encoder,
    probe_x_test,
)

print(jepa_train_features.shape)
print(jepa_test_features.shape)
```

#### 14. Random Encoder Baseline

```python
random_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

_ = random_encoder(dummy_patches, all_indices)

random_train_features = extract_features(
    random_encoder,
    probe_x_train,
)

random_test_features = extract_features(
    random_encoder,
    probe_x_test,
)

print(random_train_features.shape)
```

#### 15. Linear Classifier 학습

```python
def train_linear_probe(
    train_features,
    train_labels,
    test_features,
    test_labels,
):
    classifier = keras.Sequential([
        layers.Input(shape=(train_features.shape[1],)),   # ◀
        layers.Dense(10),   # ◀
    ])

    classifier.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),   # ◀
        loss=keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),
        metrics=["accuracy"],
    )

    history = classifier.fit(
        train_features,
        train_labels,
        validation_split=0.2,   # ◀
        epochs=PROBE_EPOCHS,   # ◀
        batch_size=128,   # ◀
        verbose=0,
    )

    _, test_acc = classifier.evaluate(
        test_features,
        test_labels,
        verbose=0,
    )

    return history, test_acc
```

#### 16. Random vs. Mini I-JEPA 비교

```python
random_history, random_acc = train_linear_probe(
    random_train_features,
    probe_y_train,
    random_test_features,
    probe_y_test,
)

jepa_history, jepa_acc = train_linear_probe(
    jepa_train_features,
    probe_y_train,
    jepa_test_features,
    probe_y_test,
)

print(f"Random Encoder Linear Probe: {random_acc:.4f}")
print(f"Mini I-JEPA Linear Probe   : {jepa_acc:.4f}")

plt.figure(figsize=(6, 4))
plt.plot(
    random_history.history["val_accuracy"],
    label="Random Encoder",   # ◀
)
plt.plot(
    jepa_history.history["val_accuracy"],
    label="Mini I-JEPA Encoder",   # ◀
)
plt.xlabel("Linear Probe Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Representation Quality")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

#### L20 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

IMAGE_SIZE = 32   # ◀
PATCH_SIZE = 4   # ◀
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE   # ◀
NUM_PATCHES = GRID_SIZE * GRID_SIZE   # ◀
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3   # ◀

EMBED_DIM = 64   # ◀
NUM_HEADS = 4   # ◀
FF_DIM = 128   # ◀
ENCODER_DEPTH = 2   # ◀

TARGET_BLOCK = 3   # ◀
EMA_MOMENTUM = 0.99   # ◀

SSL_TRAIN_SAMPLES = 10000   # ◀
SSL_BATCH_SIZE = 128   # ◀
SSL_EPOCHS = 5   # ◀
SSL_LR = 1e-3   # ◀

PROBE_TRAIN_SAMPLES = 10000   # ◀
PROBE_TEST_SAMPLES = 5000   # ◀
PROBE_EPOCHS = 10   # ◀

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "CPU")
print("Patch grid:", GRID_SIZE, "x", GRID_SIZE)
print("Number of patches:", NUM_PATCHES)

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()   # ◀

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train = y_train.squeeze()
y_test = y_test.squeeze()

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)

def patchify(images):
    patches = tf.image.extract_patches(
        images=images,
        sizes=[1, PATCH_SIZE, PATCH_SIZE, 1],
        strides=[1, PATCH_SIZE, PATCH_SIZE, 1],
        rates=[1, 1, 1, 1],
        padding="VALID",
    )
    b = tf.shape(images)[0]
    return tf.reshape(patches, [b, NUM_PATCHES, PATCH_DIM])

sample_patches = patchify(tf.convert_to_tensor(x_train[:4]))
print("Patch tensor:", sample_patches.shape)

def sample_block_indices(grid_size=GRID_SIZE, block_size=TARGET_BLOCK):
    max_start = grid_size - block_size
    row = np.random.randint(0, max_start + 1)
    col = np.random.randint(0, max_start + 1)

    target = []
    for r in range(row, row + block_size):
        for c in range(col, col + block_size):
            target.append(r * grid_size + c)

    target = np.array(target, dtype=np.int32)
    target_set = set(target.tolist())

    context = np.array(
        [i for i in range(grid_size * grid_size) if i not in target_set],
        dtype=np.int32,
    )
    return context, target

context_idx, target_idx = sample_block_indices()
print("Context:", len(context_idx))
print("Target :", len(target_idx))
print("Target indices:", target_idx)

def visualize_mask(image, target_indices):
    masked = image.copy()

    for idx in target_indices:
        r, c = idx // GRID_SIZE, idx % GRID_SIZE
        r0, r1 = r * PATCH_SIZE, (r + 1) * PATCH_SIZE
        c0, c1 = c * PATCH_SIZE, (c + 1) * PATCH_SIZE
        masked[r0:r1, c0:c1] = 0.0

    plt.figure(figsize=(8, 3))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(masked)
    plt.title("Context encoder")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.title("Target encoder: full image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

_, target_example = sample_block_indices()
visualize_mask(x_train[0], target_example)

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

    def call(self, x, training=False):
        a = self.attn(x, x, training=training)
        x = self.norm1(x + a)

        f = self.ffn(x, training=training)
        return self.norm2(x + f)

class PatchTransformerEncoder(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim, depth):
        super().__init__()

        self.projection = layers.Dense(embed_dim)

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(1, num_patches, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(depth)
        ]

        self.final_norm = layers.LayerNormalization()

    def call(self, patches, indices, training=False):
        selected = tf.gather(patches, indices, axis=1)
        x = self.projection(selected)

        pos = tf.gather(
            self.position_embedding[0],
            indices,
            axis=0,
        )

        x = x + pos[None, :, :]

        for block in self.blocks:
            x = block(x, training=training)

        return self.final_norm(x)

class JEPAPredictor(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.target_token = self.add_weight(
            name="target_query_token",
            shape=(1, 1, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.target_position_embedding = self.add_weight(
            name="target_position_embedding",
            shape=(1, num_patches, embed_dim),
            initializer="random_normal",
            trainable=True,
        )

        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
        )

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])

    def call(self, context_repr, target_indices, training=False):
        batch_size = tf.shape(context_repr)[0]   # ◀

        target_pos = tf.gather(
            self.target_position_embedding[0],
            target_indices,
            axis=0,
        )

        query = self.target_token + target_pos[None, :, :]
        query = tf.repeat(query, repeats=batch_size, axis=0)

        predicted = self.cross_attention(
            query=query,
            key=context_repr,
            value=context_repr,
            training=training,
        )

        x = self.norm1(query + predicted)
        return self.norm2(x + self.ffn(x, training=training))

online_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

target_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

predictor = JEPAPredictor(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM
)

all_indices = np.arange(NUM_PATCHES, dtype=np.int32)

dummy_images = tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3))
dummy_patches = patchify(dummy_images)
dummy_context, dummy_target = sample_block_indices()

context_repr = online_encoder(dummy_patches, dummy_context)
_ = target_encoder(dummy_patches, all_indices)
_ = predictor(context_repr, dummy_target)

target_encoder.set_weights(online_encoder.get_weights())
target_encoder.trainable = False

print("Online encoder params:", online_encoder.count_params())
print("Predictor params:", predictor.count_params())

def compute_jepa_loss(images, context_indices, target_indices, training=True):
    patches = patchify(images)

    # Context encoder: visible patches only
    context_repr = online_encoder(
        patches,
        context_indices,
        training=training,
    )

    # Target encoder: FULL image
    target_full = target_encoder(
        patches,
        all_indices,
        training=False,
    )

    # Target 위치 representation만 선택
    target_repr = tf.gather(
        target_full,
        target_indices,
        axis=1,
    )

    target_repr = tf.stop_gradient(target_repr)

    # Predictor: context + target position query
    predicted_repr = predictor(
        context_repr,
        target_indices,
        training=training,
    )

    predicted_norm = tf.math.l2_normalize(predicted_repr, axis=-1)
    target_norm = tf.math.l2_normalize(target_repr, axis=-1)

    loss = tf.reduce_mean(
        tf.square(predicted_norm - target_norm)
    )

    cosine = tf.reduce_mean(
        tf.reduce_sum(predicted_norm * target_norm, axis=-1)
    )

    return loss, cosine

def update_target_encoder(
    online_model,
    target_model,
    momentum=EMA_MOMENTUM,
):
    for online_w, target_w in zip(
        online_model.weights,
        target_model.weights,
    ):
        target_w.assign(
            momentum * target_w
            + (1.0 - momentum) * online_w
        )

x_ssl = x_train[:SSL_TRAIN_SAMPLES]

ssl_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_ssl)
    .shuffle(SSL_TRAIN_SAMPLES, seed=SEED)
    .batch(SSL_BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

print("SSL images:", x_ssl.shape)

optimizer = keras.optimizers.Adam(learning_rate=SSL_LR)   # ◀

ssl_loss_history = []
ssl_cosine_history = []

for epoch in range(SSL_EPOCHS):
    losses = []
    cosines = []

    for images in ssl_dataset:
        context_indices, target_indices = sample_block_indices()

        with tf.GradientTape() as tape:
            loss, cosine = compute_jepa_loss(
                images,
                context_indices,
                target_indices,
                training=True,
            )

        variables = (
            online_encoder.trainable_variables
            + predictor.trainable_variables
        )

        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))

        update_target_encoder(
            online_encoder,
            target_encoder,
        )

        losses.append(float(loss))
        cosines.append(float(cosine))

    mean_loss = np.mean(losses)
    mean_cosine = np.mean(cosines)

    ssl_loss_history.append(mean_loss)
    ssl_cosine_history.append(mean_cosine)

    print(
        f"Epoch {epoch+1:02d}/{SSL_EPOCHS} | "
        f"loss={mean_loss:.5f} | "
        f"cosine={mean_cosine:.4f}"
    )

plt.figure(figsize=(6, 4))
plt.plot(ssl_loss_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Latent Prediction Loss")
plt.title("Mini I-JEPA Pretraining Loss")
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(ssl_cosine_history, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Cosine Similarity")
plt.title("Predicted vs. Target Representation")
plt.grid(alpha=0.3)
plt.show()

def extract_features(encoder, images, batch_size=256):   # ◀
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(batch_size)
    features = []

    for batch in dataset:
        patches = patchify(batch)

        reps = encoder(
            patches,
            all_indices,
            training=False,
        )

        # 전체 patch representation 평균
        image_features = tf.reduce_mean(reps, axis=1)
        features.append(image_features.numpy())

    return np.concatenate(features, axis=0)

probe_x_train = x_train[:PROBE_TRAIN_SAMPLES]
probe_y_train = y_train[:PROBE_TRAIN_SAMPLES]

probe_x_test = x_test[:PROBE_TEST_SAMPLES]
probe_y_test = y_test[:PROBE_TEST_SAMPLES]

jepa_train_features = extract_features(
    online_encoder,
    probe_x_train,
)

jepa_test_features = extract_features(
    online_encoder,
    probe_x_test,
)

print(jepa_train_features.shape)
print(jepa_test_features.shape)

random_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)

_ = random_encoder(dummy_patches, all_indices)

random_train_features = extract_features(
    random_encoder,
    probe_x_train,
)

random_test_features = extract_features(
    random_encoder,
    probe_x_test,
)

print(random_train_features.shape)

def train_linear_probe(
    train_features,
    train_labels,
    test_features,
    test_labels,
):
    classifier = keras.Sequential([
        layers.Input(shape=(train_features.shape[1],)),   # ◀
        layers.Dense(10),   # ◀
    ])

    classifier.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),   # ◀
        loss=keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),
        metrics=["accuracy"],
    )

    history = classifier.fit(
        train_features,
        train_labels,
        validation_split=0.2,   # ◀
        epochs=PROBE_EPOCHS,   # ◀
        batch_size=128,   # ◀
        verbose=0,
    )

    _, test_acc = classifier.evaluate(
        test_features,
        test_labels,
        verbose=0,
    )

    return history, test_acc

random_history, random_acc = train_linear_probe(
    random_train_features,
    probe_y_train,
    random_test_features,
    probe_y_test,
)

jepa_history, jepa_acc = train_linear_probe(
    jepa_train_features,
    probe_y_train,
    jepa_test_features,
    probe_y_test,
)

print(f"Random Encoder Linear Probe: {random_acc:.4f}")
print(f"Mini I-JEPA Linear Probe   : {jepa_acc:.4f}")

plt.figure(figsize=(6, 4))
plt.plot(
    random_history.history["val_accuracy"],
    label="Random Encoder",   # ◀
)
plt.plot(
    jepa_history.history["val_accuracy"],
    label="Mini I-JEPA Encoder",   # ◀
)
plt.xlabel("Linear Probe Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Representation Quality")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

[⬆ 맨 위로](#top)

### 10-14. L21_01 CLIP, SigLIP zero-shot 분류

노트북: `L21_01_CLIP_SigLIP_ZeroShot.ipynb`

#### 1. 필요한 패키지 설치

```python
!pip install -q "git+https://github.com/openai/CLIP.git" pillow
!pip install -q -U transformers accelerate
```

#### 2. 이미지 불러오기

```python
import torch
import clip

from PIL import Image
import requests
from io import BytesIO
from IPython.display import display

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 필요하면 URL만 바꾸어 사용하세요.
image_url = "https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg"   # ◀

response = requests.get(image_url)
response.raise_for_status()

image = Image.open(
    BytesIO(response.content)
).convert("RGB")

display(image)
```

#### 3. CLIP Zero-Shot Classification

```python
# 1) CLIP 모델 로드
clip_model, clip_preprocess = clip.load(   # ◀
    "ViT-B/32",
    device=device
)

clip_model.eval()

# 2) 분류 후보
class_names = [   # ◀
    "a cat",
    "a dog",
    "a car",
    "a person",
    "a tree",
]

print("클래스 라벨:", class_names)

# 3) Text tokenization
text_tokens = clip.tokenize(
    class_names
).to(device)

# 4) Image / Text embedding
with torch.no_grad():
    image_input = (
        clip_preprocess(image)
        .unsqueeze(0)
        .to(device)
    )

    image_features = clip_model.encode_image(
        image_input
    )

    text_features = clip_model.encode_text(
        text_tokens
    )

    # L2 normalization
    image_features /= image_features.norm(
        dim=-1,
        keepdim=True
    )

    text_features /= text_features.norm(
        dim=-1,
        keepdim=True
    )

    # cosine similarity
    logits_per_image = (
        image_features
        @ text_features.T
    )

    probs = (
        logits_per_image
        .softmax(dim=-1)
        .cpu()
        .numpy()[0]
    )

print("\n=== CLIP 분류 결과 ===")

for cls, p in sorted(
    zip(class_names, probs),
    key=lambda x: x[1],
    reverse=True,
):
    print(
        f"{cls:15s}: {p*100:5.2f}%"
    )
```

#### 4. Prompt Engineering

```python
prompt_sets = {
    "short": [
        "cat",
        "dog",
        "car",
        "person",
        "tree",
    ],
    "article": [
        "a cat",
        "a dog",
        "a car",
        "a person",
        "a tree",
    ],
    "photo": [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
        "a photo of a person",
        "a photo of a tree",
    ],
}

with torch.no_grad():
    for name, prompts in prompt_sets.items():
        text_tokens = clip.tokenize(
            prompts
        ).to(device)

        text_features = clip_model.encode_text(
            text_tokens
        )

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True
        )

        logits = (
            image_features
            @ text_features.T
        )

        probs = (
            logits
            .softmax(dim=-1)
            .cpu()
            .numpy()[0]
        )

        best_idx = probs.argmax()

        print(
            f"{name:8s} → "
            f"{prompts[best_idx]:20s} "
            f"({probs[best_idx]*100:5.2f}%)"
        )
```

#### 5. SigLIP Zero-Shot Classification

```python
from transformers import (
    AutoModel,
    AutoProcessor,
)

siglip_model_name = (   # ◀
    "google/siglip-base-patch16-224"
)

siglip_processor = (
    AutoProcessor.from_pretrained(   # ◀
        siglip_model_name
    )
)

siglip_model = (
    AutoModel.from_pretrained(   # ◀
        siglip_model_name
    )
    .to(device)
)

siglip_model.eval()

siglip_labels = [
    "cat",
    "dog",
    "car",
    "person",
    "tree",
]

# SigLIP에서 권장되는 형태의 prompt
siglip_prompts = [
    f"This is a photo of {label}."
    for label in siglip_labels
]

inputs = siglip_processor(
    text=siglip_prompts,
    images=image,
    padding="max_length",
    return_tensors="pt",
).to(device)

with torch.no_grad():
    outputs = siglip_model(**inputs)

    # SigLIP은 pairwise sigmoid score 사용
    siglip_probs = (
        torch.sigmoid(
            outputs.logits_per_image
        )
        .cpu()
        .numpy()[0]
    )

print("\n=== SigLIP 분류 결과 ===")

for cls, p in sorted(
    zip(siglip_labels, siglip_probs),
    key=lambda x: x[1],
    reverse=True,
):
    print(
        f"{cls:15s}: {p*100:5.2f}%"
    )
```

#### L21_01 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
!pip install -q "git+https://github.com/openai/CLIP.git" pillow
!pip install -q -U transformers accelerate

import torch
import clip

from PIL import Image
import requests
from io import BytesIO
from IPython.display import display

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 필요하면 URL만 바꾸어 사용하세요.
image_url = "https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg"   # ◀

response = requests.get(image_url)
response.raise_for_status()

image = Image.open(
    BytesIO(response.content)
).convert("RGB")

display(image)

# 1) CLIP 모델 로드
clip_model, clip_preprocess = clip.load(   # ◀
    "ViT-B/32",
    device=device
)

clip_model.eval()

# 2) 분류 후보
class_names = [   # ◀
    "a cat",
    "a dog",
    "a car",
    "a person",
    "a tree",
]

print("클래스 라벨:", class_names)

# 3) Text tokenization
text_tokens = clip.tokenize(
    class_names
).to(device)

# 4) Image / Text embedding
with torch.no_grad():
    image_input = (
        clip_preprocess(image)
        .unsqueeze(0)
        .to(device)
    )

    image_features = clip_model.encode_image(
        image_input
    )

    text_features = clip_model.encode_text(
        text_tokens
    )

    # L2 normalization
    image_features /= image_features.norm(
        dim=-1,
        keepdim=True
    )

    text_features /= text_features.norm(
        dim=-1,
        keepdim=True
    )

    # cosine similarity
    logits_per_image = (
        image_features
        @ text_features.T
    )

    probs = (
        logits_per_image
        .softmax(dim=-1)
        .cpu()
        .numpy()[0]
    )

print("\n=== CLIP 분류 결과 ===")

for cls, p in sorted(
    zip(class_names, probs),
    key=lambda x: x[1],
    reverse=True,
):
    print(
        f"{cls:15s}: {p*100:5.2f}%"
    )

prompt_sets = {
    "short": [
        "cat",
        "dog",
        "car",
        "person",
        "tree",
    ],
    "article": [
        "a cat",
        "a dog",
        "a car",
        "a person",
        "a tree",
    ],
    "photo": [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
        "a photo of a person",
        "a photo of a tree",
    ],
}

with torch.no_grad():
    for name, prompts in prompt_sets.items():
        text_tokens = clip.tokenize(
            prompts
        ).to(device)

        text_features = clip_model.encode_text(
            text_tokens
        )

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True
        )

        logits = (
            image_features
            @ text_features.T
        )

        probs = (
            logits
            .softmax(dim=-1)
            .cpu()
            .numpy()[0]
        )

        best_idx = probs.argmax()

        print(
            f"{name:8s} → "
            f"{prompts[best_idx]:20s} "
            f"({probs[best_idx]*100:5.2f}%)"
        )

from transformers import (
    AutoModel,
    AutoProcessor,
)

siglip_model_name = (   # ◀
    "google/siglip-base-patch16-224"
)

siglip_processor = (
    AutoProcessor.from_pretrained(   # ◀
        siglip_model_name
    )
)

siglip_model = (
    AutoModel.from_pretrained(   # ◀
        siglip_model_name
    )
    .to(device)
)

siglip_model.eval()

siglip_labels = [
    "cat",
    "dog",
    "car",
    "person",
    "tree",
]

# SigLIP에서 권장되는 형태의 prompt
siglip_prompts = [
    f"This is a photo of {label}."
    for label in siglip_labels
]

inputs = siglip_processor(
    text=siglip_prompts,
    images=image,
    padding="max_length",
    return_tensors="pt",
).to(device)

with torch.no_grad():
    outputs = siglip_model(**inputs)

    # SigLIP은 pairwise sigmoid score 사용
    siglip_probs = (
        torch.sigmoid(
            outputs.logits_per_image
        )
        .cpu()
        .numpy()[0]
    )

print("\n=== SigLIP 분류 결과 ===")

for cls, p in sorted(
    zip(siglip_labels, siglip_probs),
    key=lambda x: x[1],
    reverse=True,
):
    print(
        f"{cls:15s}: {p*100:5.2f}%"
    )
```

[⬆ 맨 위로](#top)

### 10-15. L21_02 BLIP 캡션, VQA

노트북: `L21_02_BLIP_Caption_VQA.ipynb`

#### 1. 필요한 패키지 설치

```python
!pip install -q -U transformers pillow requests matplotlib
```

#### 2. 라이브러리와 실행 장치 설정

```python
import requests
from PIL import Image
import matplotlib.pyplot as plt

import torch

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("PyTorch version:", torch.__version__)
print("Device:", device)
```

#### 3. 이미지 불러오기

```python
# 기본 예시 이미지
image_url = (   # ◀
    "https://images.pexels.com/"
    "photos/20620196/pexels-photo-20620196.jpeg"
)

image = Image.open(
    requests.get(
        image_url,
        stream=True
    ).raw
).convert("RGB")

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title("Input image")
plt.show()
```

#### Part I. Image Captioning

```python
caption_model_name = (   # ◀
    "Salesforce/blip-image-captioning-base"
)

caption_processor = (
    BlipProcessor.from_pretrained(   # ◀
        caption_model_name
    )
)

caption_model = (
    BlipForConditionalGeneration
    .from_pretrained(   # ◀
        caption_model_name
    )
    .to(device)
)

caption_model.eval()

print(
    "Loaded captioning model:",
    caption_model_name
)
```

#### 5. Caption 생성

```python
inputs = caption_processor(
    images=image,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    out = caption_model.generate(
        **inputs,
        max_new_tokens=30   # ◀
    )

caption = caption_processor.decode(
    out[0],
    skip_special_tokens=True
)

print("Generated caption:")
print(caption)
```

#### Part II. Visual Question Answering

```python
vqa_model_name = (   # ◀
    "Salesforce/blip-vqa-base"
)

vqa_processor = (
    BlipProcessor.from_pretrained(   # ◀
        vqa_model_name
    )
)

vqa_model = (
    BlipForQuestionAnswering
    .from_pretrained(   # ◀
        vqa_model_name
    )
    .to(device)
)

vqa_model.eval()

print(
    "Loaded VQA model:",
    vqa_model_name
)
```

#### 7. 여러 질문하기

```python
questions = [
    "What is the person doing?",
    "How many dogs are there?",
    "What is on the beach?",
]

for question in questions:
    inputs = vqa_processor(
        images=image,
        text=question,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        out = vqa_model.generate(
            **inputs,
            max_new_tokens=20   # ◀
        )

    answer = vqa_processor.decode(
        out[0],
        skip_special_tokens=True
    )

    print(
        f"Question: {question}"
    )

    print(
        f"Answer  : {answer}"
    )

    print("-" * 50)
```

#### L21_02 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
!pip install -q -U transformers pillow requests matplotlib

import requests
from PIL import Image
import matplotlib.pyplot as plt

import torch

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("PyTorch version:", torch.__version__)
print("Device:", device)

# 기본 예시 이미지
image_url = (   # ◀
    "https://images.pexels.com/"
    "photos/20620196/pexels-photo-20620196.jpeg"
)

image = Image.open(
    requests.get(
        image_url,
        stream=True
    ).raw
).convert("RGB")

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title("Input image")
plt.show()

caption_model_name = (   # ◀
    "Salesforce/blip-image-captioning-base"
)

caption_processor = (
    BlipProcessor.from_pretrained(   # ◀
        caption_model_name
    )
)

caption_model = (
    BlipForConditionalGeneration
    .from_pretrained(   # ◀
        caption_model_name
    )
    .to(device)
)

caption_model.eval()

print(
    "Loaded captioning model:",
    caption_model_name
)

inputs = caption_processor(
    images=image,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    out = caption_model.generate(
        **inputs,
        max_new_tokens=30   # ◀
    )

caption = caption_processor.decode(
    out[0],
    skip_special_tokens=True
)

print("Generated caption:")
print(caption)

vqa_model_name = (   # ◀
    "Salesforce/blip-vqa-base"
)

vqa_processor = (
    BlipProcessor.from_pretrained(   # ◀
        vqa_model_name
    )
)

vqa_model = (
    BlipForQuestionAnswering
    .from_pretrained(   # ◀
        vqa_model_name
    )
    .to(device)
)

vqa_model.eval()

print(
    "Loaded VQA model:",
    vqa_model_name
)

questions = [
    "What is the person doing?",
    "How many dogs are there?",
    "What is on the beach?",
]

for question in questions:
    inputs = vqa_processor(
        images=image,
        text=question,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        out = vqa_model.generate(
            **inputs,
            max_new_tokens=20   # ◀
        )

    answer = vqa_processor.decode(
        out[0],
        skip_special_tokens=True
    )

    print(
        f"Question: {question}"
    )

    print(
        f"Answer  : {answer}"
    )

    print("-" * 50)
```

[⬆ 맨 위로](#top)

### 10-16. L21_03 Florence-2 캡션, 객체 검출, grounding

노트북: `L21_03_Florence2_Multitask.ipynb`

#### 1. 필요한 패키지 설치

```python
!pip install -q -U transformers accelerate pillow requests matplotlib
```

#### 2. 라이브러리와 실행 환경

```python
import requests

from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import transformers

from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
)

print("PyTorch version     :", torch.__version__)
print("Transformers version:", transformers.__version__)
print("CUDA available      :", torch.cuda.is_available())

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)
```

#### 3. 이미지 불러오기

```python
image_url = (   # ◀
    "https://storage.googleapis.com/"
    "sfr-vision-language-research/"
    "BLIP/demo.jpg"
)

image = Image.open(
    requests.get(
        image_url,
        stream=True
    ).raw
).convert("RGB")

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title("Input image")
plt.show()
```

#### 4. Florence-2 Pretrained Model 불러오기

```python
model_name = (   # ◀
    "microsoft/Florence-2-base-ft"
)

processor = (
    AutoProcessor.from_pretrained(   # ◀
        model_name,
        trust_remote_code=True,
    )
)

model = (
    AutoModelForMultimodalLM
    .from_pretrained(   # ◀
        model_name,
        trust_remote_code=True,
        device_map="auto",
    )
)

model.eval()

print("Loaded model:", model_name)
print("Model device:", model.device)
```

#### 5. Florence-2 실행 함수

```python
def run_florence(
    task_prompt,
    image,
    text_input=None,
    max_new_tokens=128,   # ◀
):
    if text_input is None:
        prompt = task_prompt
    else:
        prompt = (
            task_prompt
            + text_input
        )

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,   # ◀
            do_sample=False,
            num_beams=3,   # ◀
        )

    generated_text = (
        processor.batch_decode(
            generated_ids,
            skip_special_tokens=False,
        )[0]
    )

    parsed_answer = (
        processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(
                image.width,
                image.height,
            ),
        )
    )

    return (
        generated_text,
        parsed_answer,
    )
```

#### Part I. Image Captioning

```python
caption_raw, caption_result = (
    run_florence(
        "<CAPTION>",
        image,
        max_new_tokens=50,   # ◀
    )
)

print("Raw model output:")
print(caption_raw)

print("\nParsed result:")
print(caption_result)
```

#### Part II. Object Detection

```python
od_raw, od_result = run_florence(
    "<OD>",
    image,
    max_new_tokens=256,   # ◀
)

print("Raw model output:")
print(od_raw)

print("\nParsed result:")
print(od_result)
```

#### 8. Detection 결과 시각화

```python
fig, ax = plt.subplots(
    figsize=(8, 8)
)

ax.imshow(image)
ax.axis("off")

bboxes = od_result["<OD>"]["bboxes"]
labels = od_result["<OD>"]["labels"]

for bbox, label in zip(
    bboxes,
    labels,
):
    x1, y1, x2, y2 = bbox

    w = x2 - x1
    h = y2 - y1

    rect = patches.Rectangle(
        (x1, y1),
        w,
        h,
        linewidth=2,
        edgecolor="red",
        facecolor="none",
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        max(y1 - 5, 0),
        label,
        fontsize=10,
        bbox=dict(
            facecolor="yellow",
            alpha=0.7,
        ),
    )

plt.title(
    "Florence-2 Object Detection"
)
plt.show()
```

#### Part III. Phrase Grounding

```python
phrase = "dog"   # ◀

ground_raw, ground_result = (
    run_florence(
        "<CAPTION_TO_PHRASE_GROUNDING>",
        image,
        text_input=phrase,
        max_new_tokens=128,   # ◀
    )
)

print("Phrase:", phrase)

print("\nRaw model output:")
print(ground_raw)

print("\nParsed result:")
print(ground_result)
```

#### 10. Grounding 결과 시각화

```python
fig, ax = plt.subplots(
    figsize=(8, 8)
)

ax.imshow(image)
ax.axis("off")

result = ground_result[
    "<CAPTION_TO_PHRASE_GROUNDING>"
]

bboxes = result["bboxes"]
labels = result["labels"]

for bbox, label in zip(
    bboxes,
    labels,
):
    x1, y1, x2, y2 = bbox

    w = x2 - x1
    h = y2 - y1

    rect = patches.Rectangle(
        (x1, y1),
        w,
        h,
        linewidth=2,
        edgecolor="blue",
        facecolor="none",
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        max(y1 - 5, 0),
        label,
        fontsize=10,
        bbox=dict(
            facecolor="cyan",
            alpha=0.7,
        ),
    )

plt.title(
    f"Phrase Grounding: {phrase}"
)

plt.show()
```

#### L21_03 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
!pip install -q -U transformers accelerate pillow requests matplotlib

import requests

from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import transformers

from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
)

print("PyTorch version     :", torch.__version__)
print("Transformers version:", transformers.__version__)
print("CUDA available      :", torch.cuda.is_available())

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

image_url = (   # ◀
    "https://storage.googleapis.com/"
    "sfr-vision-language-research/"
    "BLIP/demo.jpg"
)

image = Image.open(
    requests.get(
        image_url,
        stream=True
    ).raw
).convert("RGB")

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title("Input image")
plt.show()

model_name = (   # ◀
    "microsoft/Florence-2-base-ft"
)

processor = (
    AutoProcessor.from_pretrained(   # ◀
        model_name,
        trust_remote_code=True,
    )
)

model = (
    AutoModelForMultimodalLM
    .from_pretrained(   # ◀
        model_name,
        trust_remote_code=True,
        device_map="auto",
    )
)

model.eval()

print("Loaded model:", model_name)
print("Model device:", model.device)

def run_florence(
    task_prompt,
    image,
    text_input=None,
    max_new_tokens=128,   # ◀
):
    if text_input is None:
        prompt = task_prompt
    else:
        prompt = (
            task_prompt
            + text_input
        )

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,   # ◀
            do_sample=False,
            num_beams=3,   # ◀
        )

    generated_text = (
        processor.batch_decode(
            generated_ids,
            skip_special_tokens=False,
        )[0]
    )

    parsed_answer = (
        processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(
                image.width,
                image.height,
            ),
        )
    )

    return (
        generated_text,
        parsed_answer,
    )

caption_raw, caption_result = (
    run_florence(
        "<CAPTION>",
        image,
        max_new_tokens=50,   # ◀
    )
)

print("Raw model output:")
print(caption_raw)

print("\nParsed result:")
print(caption_result)

od_raw, od_result = run_florence(
    "<OD>",
    image,
    max_new_tokens=256,   # ◀
)

print("Raw model output:")
print(od_raw)

print("\nParsed result:")
print(od_result)

fig, ax = plt.subplots(
    figsize=(8, 8)
)

ax.imshow(image)
ax.axis("off")

bboxes = od_result["<OD>"]["bboxes"]
labels = od_result["<OD>"]["labels"]

for bbox, label in zip(
    bboxes,
    labels,
):
    x1, y1, x2, y2 = bbox

    w = x2 - x1
    h = y2 - y1

    rect = patches.Rectangle(
        (x1, y1),
        w,
        h,
        linewidth=2,
        edgecolor="red",
        facecolor="none",
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        max(y1 - 5, 0),
        label,
        fontsize=10,
        bbox=dict(
            facecolor="yellow",
            alpha=0.7,
        ),
    )

plt.title(
    "Florence-2 Object Detection"
)
plt.show()

phrase = "dog"   # ◀

ground_raw, ground_result = (
    run_florence(
        "<CAPTION_TO_PHRASE_GROUNDING>",
        image,
        text_input=phrase,
        max_new_tokens=128,   # ◀
    )
)

print("Phrase:", phrase)

print("\nRaw model output:")
print(ground_raw)

print("\nParsed result:")
print(ground_result)

fig, ax = plt.subplots(
    figsize=(8, 8)
)

ax.imshow(image)
ax.axis("off")

result = ground_result[
    "<CAPTION_TO_PHRASE_GROUNDING>"
]

bboxes = result["bboxes"]
labels = result["labels"]

for bbox, label in zip(
    bboxes,
    labels,
):
    x1, y1, x2, y2 = bbox

    w = x2 - x1
    h = y2 - y1

    rect = patches.Rectangle(
        (x1, y1),
        w,
        h,
        linewidth=2,
        edgecolor="blue",
        facecolor="none",
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        max(y1 - 5, 0),
        label,
        fontsize=10,
        bbox=dict(
            facecolor="cyan",
            alpha=0.7,
        ),
    )

plt.title(
    f"Phrase Grounding: {phrase}"
)

plt.show()
```

[⬆ 맨 위로](#top)

### 10-17. L22 VAE MNIST

노트북: `L22_VAE_MNIST.ipynb`

#### 0. 실습 환경 설정

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
LATENT_DIM = 2   # ◀
BATCH_SIZE = 128   # ◀
EPOCHS = 15   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
```

#### 1. MNIST Dataset

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()   # ◀

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Channel dimension 추가: (28, 28) → (28, 28, 1)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print("x_train:", x_train.shape)
print("x_test :", x_test.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[i].squeeze(), cmap="gray")
    plt.title(str(y_train[i]))
    plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 3. Reparameterization Trick

```python
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs

        epsilon = tf.random.normal(
            shape=tf.shape(z_mean)
        )

        z = (
            z_mean
            + tf.exp(0.5 * z_log_var) * epsilon
        )

        return z
```

#### 간단한 숫자 예제

```python
z_mean_demo = tf.constant([[1.0, -1.0]])
z_log_var_demo = tf.constant([[0.0, 0.0]])

sampling_layer = Sampling()

for _ in range(3):
    z_demo = sampling_layer(
        [z_mean_demo, z_log_var_demo]
    )
    print(z_demo.numpy())
```

#### 4. Encoder 만들기

```python
encoder_inputs = keras.Input(   # ◀
    shape=(28, 28, 1),
    name="encoder_input"
)

x = layers.Flatten()(encoder_inputs)
x = layers.Dense(
    256,
    activation="relu"
)(x)
x = layers.Dense(
    128,
    activation="relu"
)(x)

z_mean = layers.Dense(
    LATENT_DIM,
    name="z_mean"
)(x)

z_log_var = layers.Dense(
    LATENT_DIM,
    name="z_log_var"
)(x)

z = Sampling()(
    [z_mean, z_log_var]
)

encoder = keras.Model(
    encoder_inputs,
    [z_mean, z_log_var, z],
    name="encoder"
)

encoder.summary()
```

#### 5. Decoder 만들기

```python
latent_inputs = keras.Input(   # ◀
    shape=(LATENT_DIM,),
    name="z_sampling"
)

x = layers.Dense(
    128,
    activation="relu"
)(latent_inputs)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dense(
    28 * 28,
    activation="sigmoid"
)(x)

decoder_outputs = layers.Reshape(
    (28, 28, 1)
)(x)

decoder = keras.Model(
    latent_inputs,
    decoder_outputs,
    name="decoder"
)

decoder.summary()
```

#### 7. VAE Model

```python
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder

        self.total_loss_tracker = keras.metrics.Mean(
            name="total_loss"
        )

        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )

        self.kl_loss_tracker = keras.metrics.Mean(
            name="kl_loss"
        )

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(
            data,
            training=training
        )

        reconstruction = self.decoder(
            z,
            training=training
        )

        # BCE: (batch, 28, 28)
        bce = keras.losses.binary_crossentropy(
            data,
            reconstruction
        )

        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(
                bce,
                axis=(1, 2)
            )
        )

        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1
                + z_log_var
                - tf.square(z_mean)
                - tf.exp(z_log_var),
                axis=1,
            )
        )

        total_loss = (
            reconstruction_loss
            + kl_loss
        )

        return (
            total_loss,
            reconstruction_loss,
            kl_loss,
        )

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        with tf.GradientTape() as tape:
            (
                total_loss,
                reconstruction_loss,
                kl_loss,
            ) = self.compute_losses(
                data,
                training=True
            )

        gradients = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(
                gradients,
                self.trainable_weights
            )
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        (
            total_loss,
            reconstruction_loss,
            kl_loss,
        ) = self.compute_losses(
            data,
            training=False
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
```

#### 8. VAE 학습

```python
vae = VAE(
    encoder,
    decoder,
    name="vae"
)

vae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-3   # ◀
    )
)

history = vae.fit(
    x_train,
    validation_data=x_test,
    epochs=EPOCHS,   # ◀
    batch_size=BATCH_SIZE,   # ◀
)
```

#### 9. Loss 변화 확인

```python
plt.figure(figsize=(7, 4))

plt.plot(
    history.history["reconstruction_loss"],
    label="Reconstruction"   # ◀
)

plt.plot(
    history.history["kl_loss"],
    label="KL"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VAE Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

#### 10. Reconstruction

```python
n = 10

z_mean_test, z_log_var_test, z_test = encoder.predict(
    x_test[:n],
    verbose=0
)

reconstructed = decoder.predict(
    z_mean_test,
    verbose=0
)

plt.figure(figsize=(12, 3))

for i in range(n):
    # Original
    plt.subplot(2, n, i + 1)
    plt.imshow(
        x_test[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    # Reconstruction
    plt.subplot(2, n, n + i + 1)
    plt.imshow(
        reconstructed[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Top: Original | Bottom: Reconstruction"
)

plt.tight_layout()
plt.show()
```

#### 11. 2D Latent Space 시각화

```python
z_mean_all, _, _ = encoder.predict(
    x_test,
    batch_size=256,   # ◀
    verbose=0
)

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    z_mean_all[:, 0],
    z_mean_all[:, 1],
    c=y_test,
    cmap="tab10",
    s=5,
    alpha=0.7,
)

plt.colorbar(
    scatter,
    ticks=range(10)
)

plt.xlabel("z1")
plt.ylabel("z2")
plt.title("MNIST in 2D Latent Space")
plt.grid(alpha=0.2)
plt.show()
```

#### 12. Prior에서 Sampling하여 새로운 숫자 생성

```python
num_samples = 20

z_random = np.random.normal(
    loc=0.0,
    scale=1.0,
    size=(num_samples, LATENT_DIM)
).astype("float32")

generated = decoder.predict(
    z_random,
    verbose=0
)

plt.figure(figsize=(10, 4))

for i in range(num_samples):
    plt.subplot(4, 5, i + 1)
    plt.imshow(
        generated[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Generated Samples: z ~ N(0, I)"
)

plt.tight_layout()
plt.show()
```

#### 13. Latent Space를 Grid로 탐색하기

```python
n = 15
grid_x = np.linspace(-2.5, 2.5, n)
grid_y = np.linspace(2.5, -2.5, n)

z_grid = np.array(
    [
        [xi, yi]
        for yi in grid_y
        for xi in grid_x
    ],
    dtype="float32"
)

decoded_grid = decoder.predict(
    z_grid,
    batch_size=256,   # ◀
    verbose=0
)

digit_size = 28

figure = np.zeros(
    (
        digit_size * n,
        digit_size * n
    )
)

k = 0

for i in range(n):
    for j in range(n):
        digit = decoded_grid[k].squeeze()

        figure[
            i * digit_size:(i + 1) * digit_size,
            j * digit_size:(j + 1) * digit_size
        ] = digit

        k += 1

plt.figure(figsize=(10, 10))
plt.imshow(
    figure,
    cmap="gray"
)

plt.xlabel("z1: -2.5 → 2.5")
plt.ylabel("z2: 2.5 → -2.5")
plt.title("VAE Latent Manifold")
plt.xticks([])
plt.yticks([])
plt.show()
```

#### 14. 선택 실습 — Latent Interpolation

```python
# Test sample 두 개 선택
idx_a = 0
idx_b = 1

z_a = z_mean_all[idx_a]
z_b = z_mean_all[idx_b]

steps = 10

alphas = np.linspace(
    0.0,
    1.0,
    steps
)

z_interp = np.array(
    [
        (1 - a) * z_a + a * z_b
        for a in alphas
    ],
    dtype="float32"
)

interp_images = decoder.predict(
    z_interp,
    verbose=0
)

plt.figure(figsize=(12, 2))

for i in range(steps):
    plt.subplot(1, steps, i + 1)
    plt.imshow(
        interp_images[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    f"Latent Interpolation: "
    f"{y_test[idx_a]} → {y_test[idx_b]}"
)

plt.tight_layout()
plt.show()
```

#### L22 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
LATENT_DIM = 2   # ◀
BATCH_SIZE = 128   # ◀
EPOCHS = 15   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()   # ◀

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Channel dimension 추가: (28, 28) → (28, 28, 1)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print("x_train:", x_train.shape)
print("x_test :", x_test.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[i].squeeze(), cmap="gray")
    plt.title(str(y_train[i]))
    plt.axis("off")

plt.tight_layout()
plt.show()

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs

        epsilon = tf.random.normal(
            shape=tf.shape(z_mean)
        )

        z = (
            z_mean
            + tf.exp(0.5 * z_log_var) * epsilon
        )

        return z

z_mean_demo = tf.constant([[1.0, -1.0]])
z_log_var_demo = tf.constant([[0.0, 0.0]])

sampling_layer = Sampling()

for _ in range(3):
    z_demo = sampling_layer(
        [z_mean_demo, z_log_var_demo]
    )
    print(z_demo.numpy())

encoder_inputs = keras.Input(   # ◀
    shape=(28, 28, 1),
    name="encoder_input"
)

x = layers.Flatten()(encoder_inputs)
x = layers.Dense(
    256,
    activation="relu"
)(x)
x = layers.Dense(
    128,
    activation="relu"
)(x)

z_mean = layers.Dense(
    LATENT_DIM,
    name="z_mean"
)(x)

z_log_var = layers.Dense(
    LATENT_DIM,
    name="z_log_var"
)(x)

z = Sampling()(
    [z_mean, z_log_var]
)

encoder = keras.Model(
    encoder_inputs,
    [z_mean, z_log_var, z],
    name="encoder"
)

encoder.summary()

latent_inputs = keras.Input(   # ◀
    shape=(LATENT_DIM,),
    name="z_sampling"
)

x = layers.Dense(
    128,
    activation="relu"
)(latent_inputs)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dense(
    28 * 28,
    activation="sigmoid"
)(x)

decoder_outputs = layers.Reshape(
    (28, 28, 1)
)(x)

decoder = keras.Model(
    latent_inputs,
    decoder_outputs,
    name="decoder"
)

decoder.summary()

class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder

        self.total_loss_tracker = keras.metrics.Mean(
            name="total_loss"
        )

        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )

        self.kl_loss_tracker = keras.metrics.Mean(
            name="kl_loss"
        )

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(
            data,
            training=training
        )

        reconstruction = self.decoder(
            z,
            training=training
        )

        # BCE: (batch, 28, 28)
        bce = keras.losses.binary_crossentropy(
            data,
            reconstruction
        )

        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(
                bce,
                axis=(1, 2)
            )
        )

        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1
                + z_log_var
                - tf.square(z_mean)
                - tf.exp(z_log_var),
                axis=1,
            )
        )

        total_loss = (
            reconstruction_loss
            + kl_loss
        )

        return (
            total_loss,
            reconstruction_loss,
            kl_loss,
        )

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        with tf.GradientTape() as tape:
            (
                total_loss,
                reconstruction_loss,
                kl_loss,
            ) = self.compute_losses(
                data,
                training=True
            )

        gradients = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(
                gradients,
                self.trainable_weights
            )
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        (
            total_loss,
            reconstruction_loss,
            kl_loss,
        ) = self.compute_losses(
            data,
            training=False
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

vae = VAE(
    encoder,
    decoder,
    name="vae"
)

vae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-3   # ◀
    )
)

history = vae.fit(
    x_train,
    validation_data=x_test,
    epochs=EPOCHS,   # ◀
    batch_size=BATCH_SIZE,   # ◀
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history["reconstruction_loss"],
    label="Reconstruction"   # ◀
)

plt.plot(
    history.history["kl_loss"],
    label="KL"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VAE Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

n = 10

z_mean_test, z_log_var_test, z_test = encoder.predict(
    x_test[:n],
    verbose=0
)

reconstructed = decoder.predict(
    z_mean_test,
    verbose=0
)

plt.figure(figsize=(12, 3))

for i in range(n):
    # Original
    plt.subplot(2, n, i + 1)
    plt.imshow(
        x_test[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    # Reconstruction
    plt.subplot(2, n, n + i + 1)
    plt.imshow(
        reconstructed[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Top: Original | Bottom: Reconstruction"
)

plt.tight_layout()
plt.show()

z_mean_all, _, _ = encoder.predict(
    x_test,
    batch_size=256,   # ◀
    verbose=0
)

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    z_mean_all[:, 0],
    z_mean_all[:, 1],
    c=y_test,
    cmap="tab10",
    s=5,
    alpha=0.7,
)

plt.colorbar(
    scatter,
    ticks=range(10)
)

plt.xlabel("z1")
plt.ylabel("z2")
plt.title("MNIST in 2D Latent Space")
plt.grid(alpha=0.2)
plt.show()

num_samples = 20

z_random = np.random.normal(
    loc=0.0,
    scale=1.0,
    size=(num_samples, LATENT_DIM)
).astype("float32")

generated = decoder.predict(
    z_random,
    verbose=0
)

plt.figure(figsize=(10, 4))

for i in range(num_samples):
    plt.subplot(4, 5, i + 1)
    plt.imshow(
        generated[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Generated Samples: z ~ N(0, I)"
)

plt.tight_layout()
plt.show()

n = 15
grid_x = np.linspace(-2.5, 2.5, n)
grid_y = np.linspace(2.5, -2.5, n)

z_grid = np.array(
    [
        [xi, yi]
        for yi in grid_y
        for xi in grid_x
    ],
    dtype="float32"
)

decoded_grid = decoder.predict(
    z_grid,
    batch_size=256,   # ◀
    verbose=0
)

digit_size = 28

figure = np.zeros(
    (
        digit_size * n,
        digit_size * n
    )
)

k = 0

for i in range(n):
    for j in range(n):
        digit = decoded_grid[k].squeeze()

        figure[
            i * digit_size:(i + 1) * digit_size,
            j * digit_size:(j + 1) * digit_size
        ] = digit

        k += 1

plt.figure(figsize=(10, 10))
plt.imshow(
    figure,
    cmap="gray"
)

plt.xlabel("z1: -2.5 → 2.5")
plt.ylabel("z2: 2.5 → -2.5")
plt.title("VAE Latent Manifold")
plt.xticks([])
plt.yticks([])
plt.show()

# Test sample 두 개 선택
idx_a = 0
idx_b = 1

z_a = z_mean_all[idx_a]
z_b = z_mean_all[idx_b]

steps = 10

alphas = np.linspace(
    0.0,
    1.0,
    steps
)

z_interp = np.array(
    [
        (1 - a) * z_a + a * z_b
        for a in alphas
    ],
    dtype="float32"
)

interp_images = decoder.predict(
    z_interp,
    verbose=0
)

plt.figure(figsize=(12, 2))

for i in range(steps):
    plt.subplot(1, steps, i + 1)
    plt.imshow(
        interp_images[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    f"Latent Interpolation: "
    f"{y_test[idx_a]} → {y_test[idx_b]}"
)

plt.tight_layout()
plt.show()
```

[⬆ 맨 위로](#top)

### 10-18. L23_01 DCGAN MNIST

노트북: `L23_01_DCGAN_MNIST.ipynb`

#### 0. 실습 환경 설정

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
LATENT_DIM = 100   # ◀
BATCH_SIZE = 256   # ◀
EPOCHS = 10   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
```

#### 1. MNIST Dataset

```python
(x_train, _), (_, _) = keras.datasets.mnist.load_data()   # ◀

x_train = x_train.astype("float32")
x_train = (x_train - 127.5) / 127.5
x_train = np.expand_dims(x_train, axis=-1)

print("Training data:", x_train.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

train_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_train)
    .shuffle(len(x_train), seed=SEED)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)
```

#### 2. Generator

```python
def build_generator():
    model = keras.Sequential(name="Generator")

    model.add(layers.Input(shape=(LATENT_DIM,)))   # ◀

    model.add(
        layers.Dense(
            7 * 7 * 128,
            use_bias=False
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Reshape((7, 7, 128)))

    model.add(
        layers.Conv2DTranspose(
            64,
            kernel_size=5,
            strides=2,
            padding="same",
            use_bias=False
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(
        layers.Conv2DTranspose(
            1,
            kernel_size=5,
            strides=2,
            padding="same",
            activation="tanh"
        )
    )

    return model

generator = build_generator()
generator.summary()
```

#### 학습 전 Generator 출력

```python
fixed_noise = tf.random.normal(
    [16, LATENT_DIM],
    seed=SEED
)

generated = generator(
    fixed_noise,
    training=False
)

plt.figure(figsize=(4, 4))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(
        generated[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Before Training")
plt.tight_layout()
plt.show()
```

#### 3. Discriminator

```python
def build_discriminator():
    model = keras.Sequential(name="Discriminator")

    model.add(layers.Input(shape=(28, 28, 1)))   # ◀

    model.add(
        layers.Conv2D(
            64,
            kernel_size=5,
            strides=2,
            padding="same"
        )
    )
    model.add(
        layers.LeakyReLU(
            negative_slope=0.2
        )
    )
    model.add(layers.Dropout(0.3))   # ◀

    model.add(
        layers.Conv2D(
            128,
            kernel_size=5,
            strides=2,
            padding="same"
        )
    )
    model.add(
        layers.LeakyReLU(
            negative_slope=0.2
        )
    )
    model.add(layers.Dropout(0.3))   # ◀

    model.add(layers.Flatten())
    model.add(layers.Dense(1))   # ◀

    return model

discriminator = build_discriminator()
discriminator.summary()
```

#### 4. GAN Loss

```python
cross_entropy = keras.losses.BinaryCrossentropy(
    from_logits=True
)

def discriminator_loss(real_logits, fake_logits):
    real_loss = cross_entropy(
        tf.ones_like(real_logits),
        real_logits
    )

    fake_loss = cross_entropy(
        tf.zeros_like(fake_logits),
        fake_logits
    )

    return real_loss + fake_loss

def generator_loss(fake_logits):
    return cross_entropy(
        tf.ones_like(fake_logits),
        fake_logits
    )
```

#### 5. Optimizer

```python
generator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,   # ◀
    beta_1=0.5
)

discriminator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,   # ◀
    beta_1=0.5
)
```

#### 6. Alternating Training

```python
@tf.function
def train_step(real_images):
    batch_size = tf.shape(real_images)[0]   # ◀

    noise = tf.random.normal(
        [batch_size, LATENT_DIM]
    )

    with tf.GradientTape() as gen_tape,          tf.GradientTape() as disc_tape:

        fake_images = generator(
            noise,
            training=True
        )

        real_logits = discriminator(
            real_images,
            training=True
        )

        fake_logits = discriminator(
            fake_images,
            training=True
        )

        gen_loss = generator_loss(
            fake_logits
        )

        disc_loss = discriminator_loss(
            real_logits,
            fake_logits
        )

    gen_gradients = gen_tape.gradient(
        gen_loss,
        generator.trainable_variables
    )

    disc_gradients = disc_tape.gradient(
        disc_loss,
        discriminator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(
            gen_gradients,
            generator.trainable_variables
        )
    )

    discriminator_optimizer.apply_gradients(
        zip(
            disc_gradients,
            discriminator.trainable_variables
        )
    )

    return gen_loss, disc_loss
```

#### 7. 생성 이미지 시각화 함수

```python
def show_generated_images(model, noise, title):
    predictions = model(
        noise,
        training=False
    )

    plt.figure(figsize=(4, 4))

    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(
            predictions[i, :, :, 0],
            cmap="gray",
            vmin=-1,
            vmax=1
        )
        plt.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
```

#### 8. DCGAN Training

```python
gen_loss_history = []
disc_loss_history = []

for epoch in range(EPOCHS):
    epoch_gen_losses = []
    epoch_disc_losses = []

    for real_images in train_dataset:
        gen_loss, disc_loss = train_step(
            real_images
        )

        epoch_gen_losses.append(
            float(gen_loss)
        )

        epoch_disc_losses.append(
            float(disc_loss)
        )

    mean_gen_loss = np.mean(epoch_gen_losses)
    mean_disc_loss = np.mean(epoch_disc_losses)

    gen_loss_history.append(mean_gen_loss)
    disc_loss_history.append(mean_disc_loss)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"G loss={mean_gen_loss:.4f} | "
        f"D loss={mean_disc_loss:.4f}"
    )

    if (
        epoch == 0
        or (epoch + 1) % 5 == 0
        or epoch == EPOCHS - 1
    ):
        show_generated_images(
            generator,
            fixed_noise,
            title=f"Epoch {epoch + 1}"
        )
```

#### 9. GAN Loss Curve

```python
plt.figure(figsize=(7, 4))

plt.plot(
    gen_loss_history,
    label="Generator Loss"   # ◀
)

plt.plot(
    disc_loss_history,
    label="Discriminator Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DCGAN Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

#### 10. 새로운 이미지 생성

```python
new_noise = tf.random.normal(
    [25, LATENT_DIM],
    seed=123
)

new_images = generator(
    new_noise,
    training=False
)

plt.figure(figsize=(5, 5))

for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.imshow(
        new_images[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Generated MNIST Samples")
plt.tight_layout()
plt.show()
```

#### 11. Latent Space Interpolation

```python
z1 = tf.random.normal(
    [1, LATENT_DIM],
    seed=111
)

z2 = tf.random.normal(
    [1, LATENT_DIM],
    seed=222
)

alphas = np.linspace(
    0.0,
    1.0,
    10
).astype("float32")

z_interp = tf.concat(
    [
        (1.0 - a) * z1 + a * z2
        for a in alphas
    ],
    axis=0
)

interp_images = generator(
    z_interp,
    training=False
)

plt.figure(figsize=(12, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(
        interp_images[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Latent Space Interpolation")
plt.tight_layout()
plt.show()
```

#### L23_01 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀
LATENT_DIM = 100   # ◀
BATCH_SIZE = 256   # ◀
EPOCHS = 10   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")

(x_train, _), (_, _) = keras.datasets.mnist.load_data()   # ◀

x_train = x_train.astype("float32")
x_train = (x_train - 127.5) / 127.5
x_train = np.expand_dims(x_train, axis=-1)

print("Training data:", x_train.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

train_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_train)
    .shuffle(len(x_train), seed=SEED)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

def build_generator():
    model = keras.Sequential(name="Generator")

    model.add(layers.Input(shape=(LATENT_DIM,)))   # ◀

    model.add(
        layers.Dense(
            7 * 7 * 128,
            use_bias=False
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Reshape((7, 7, 128)))

    model.add(
        layers.Conv2DTranspose(
            64,
            kernel_size=5,
            strides=2,
            padding="same",
            use_bias=False
        )
    )
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(
        layers.Conv2DTranspose(
            1,
            kernel_size=5,
            strides=2,
            padding="same",
            activation="tanh"
        )
    )

    return model

generator = build_generator()
generator.summary()

fixed_noise = tf.random.normal(
    [16, LATENT_DIM],
    seed=SEED
)

generated = generator(
    fixed_noise,
    training=False
)

plt.figure(figsize=(4, 4))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(
        generated[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Before Training")
plt.tight_layout()
plt.show()

def build_discriminator():
    model = keras.Sequential(name="Discriminator")

    model.add(layers.Input(shape=(28, 28, 1)))   # ◀

    model.add(
        layers.Conv2D(
            64,
            kernel_size=5,
            strides=2,
            padding="same"
        )
    )
    model.add(
        layers.LeakyReLU(
            negative_slope=0.2
        )
    )
    model.add(layers.Dropout(0.3))   # ◀

    model.add(
        layers.Conv2D(
            128,
            kernel_size=5,
            strides=2,
            padding="same"
        )
    )
    model.add(
        layers.LeakyReLU(
            negative_slope=0.2
        )
    )
    model.add(layers.Dropout(0.3))   # ◀

    model.add(layers.Flatten())
    model.add(layers.Dense(1))   # ◀

    return model

discriminator = build_discriminator()
discriminator.summary()

cross_entropy = keras.losses.BinaryCrossentropy(
    from_logits=True
)

def discriminator_loss(real_logits, fake_logits):
    real_loss = cross_entropy(
        tf.ones_like(real_logits),
        real_logits
    )

    fake_loss = cross_entropy(
        tf.zeros_like(fake_logits),
        fake_logits
    )

    return real_loss + fake_loss

def generator_loss(fake_logits):
    return cross_entropy(
        tf.ones_like(fake_logits),
        fake_logits
    )

generator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,   # ◀
    beta_1=0.5
)

discriminator_optimizer = keras.optimizers.Adam(
    learning_rate=2e-4,   # ◀
    beta_1=0.5
)

@tf.function
def train_step(real_images):
    batch_size = tf.shape(real_images)[0]   # ◀

    noise = tf.random.normal(
        [batch_size, LATENT_DIM]
    )

    with tf.GradientTape() as gen_tape,          tf.GradientTape() as disc_tape:

        fake_images = generator(
            noise,
            training=True
        )

        real_logits = discriminator(
            real_images,
            training=True
        )

        fake_logits = discriminator(
            fake_images,
            training=True
        )

        gen_loss = generator_loss(
            fake_logits
        )

        disc_loss = discriminator_loss(
            real_logits,
            fake_logits
        )

    gen_gradients = gen_tape.gradient(
        gen_loss,
        generator.trainable_variables
    )

    disc_gradients = disc_tape.gradient(
        disc_loss,
        discriminator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(
            gen_gradients,
            generator.trainable_variables
        )
    )

    discriminator_optimizer.apply_gradients(
        zip(
            disc_gradients,
            discriminator.trainable_variables
        )
    )

    return gen_loss, disc_loss

def show_generated_images(model, noise, title):
    predictions = model(
        noise,
        training=False
    )

    plt.figure(figsize=(4, 4))

    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(
            predictions[i, :, :, 0],
            cmap="gray",
            vmin=-1,
            vmax=1
        )
        plt.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

gen_loss_history = []
disc_loss_history = []

for epoch in range(EPOCHS):
    epoch_gen_losses = []
    epoch_disc_losses = []

    for real_images in train_dataset:
        gen_loss, disc_loss = train_step(
            real_images
        )

        epoch_gen_losses.append(
            float(gen_loss)
        )

        epoch_disc_losses.append(
            float(disc_loss)
        )

    mean_gen_loss = np.mean(epoch_gen_losses)
    mean_disc_loss = np.mean(epoch_disc_losses)

    gen_loss_history.append(mean_gen_loss)
    disc_loss_history.append(mean_disc_loss)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"G loss={mean_gen_loss:.4f} | "
        f"D loss={mean_disc_loss:.4f}"
    )

    if (
        epoch == 0
        or (epoch + 1) % 5 == 0
        or epoch == EPOCHS - 1
    ):
        show_generated_images(
            generator,
            fixed_noise,
            title=f"Epoch {epoch + 1}"
        )

plt.figure(figsize=(7, 4))

plt.plot(
    gen_loss_history,
    label="Generator Loss"   # ◀
)

plt.plot(
    disc_loss_history,
    label="Discriminator Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DCGAN Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

new_noise = tf.random.normal(
    [25, LATENT_DIM],
    seed=123
)

new_images = generator(
    new_noise,
    training=False
)

plt.figure(figsize=(5, 5))

for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.imshow(
        new_images[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Generated MNIST Samples")
plt.tight_layout()
plt.show()

z1 = tf.random.normal(
    [1, LATENT_DIM],
    seed=111
)

z2 = tf.random.normal(
    [1, LATENT_DIM],
    seed=222
)

alphas = np.linspace(
    0.0,
    1.0,
    10
).astype("float32")

z_interp = tf.concat(
    [
        (1.0 - a) * z1 + a * z2
        for a in alphas
    ],
    axis=0
)

interp_images = generator(
    z_interp,
    training=False
)

plt.figure(figsize=(12, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(
        interp_images[i, :, :, 0],
        cmap="gray",
        vmin=-1,
        vmax=1
    )
    plt.axis("off")

plt.suptitle("Latent Space Interpolation")
plt.tight_layout()
plt.show()
```

[⬆ 맨 위로](#top)

### 10-19. L23_02 ProGAN 사전학습 모델

노트북: `L23_02_ProGAN_Pretrained.ipynb`

#### 0. 실습 환경 설정

```python
!pip install -q tensorflow-hub

import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
import tensorflow_hub as hub

print("TensorFlow:", tf.__version__)
print("TensorFlow Hub:", hub.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
```

#### 1. Pretrained ProGAN 불러오기

```python
module = hub.KerasLayer(   # ◀
    'https://tfhub.dev/google/progan-128/1'
)

latent_dim = 512

print("Latent dimension:", latent_dim)
```

#### 2. 강의자료의 기본 예제

```python
latent_vector = tf.random.normal(
    [1, latent_dim],
    seed=123456789
)

generated_image = module(
    latent_vector
)

print(
    "Generated tensor shape:",
    generated_image.shape
)

plt.figure(figsize=(4, 4))

plt.imshow(
    generated_image
    .numpy()
    .reshape(128, 128, 3)
)

plt.axis("off")
plt.title("Pretrained ProGAN")
plt.show()
```

#### 3. Seed를 바꾸어 이미지 생성

```python
seeds = [
    12345,
    11111,
    2026,
    77777,
]

plt.figure(figsize=(10, 3))

for i, seed in enumerate(seeds):
    z = tf.random.normal(
        [1, latent_dim],
        seed=seed
    )

    image = module(z)

    plt.subplot(
        1,
        len(seeds),
        i + 1
    )

    plt.imshow(
        image
        .numpy()
        .reshape(128, 128, 3)
    )

    plt.title(
        f"Seed {seed}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 4. Latent Space Interpolation

```python
z_start = tf.random.normal(
    [1, latent_dim],
    seed=12345
)

z_end = tf.random.normal(
    [1, latent_dim],
    seed=11111
)

alphas = np.linspace(
    0.0,
    1.0,
    8
).astype("float32")

z_interp = tf.concat(
    [
        (1.0 - a) * z_start
        + a * z_end
        for a in alphas
    ],
    axis=0
)

interpolated_images = module(
    z_interp
)

print(
    "Interpolated images:",
    interpolated_images.shape
)

plt.figure(figsize=(16, 3))

for i in range(len(alphas)):
    plt.subplot(
        1,
        len(alphas),
        i + 1
    )

    plt.imshow(
        interpolated_images[i]
        .numpy()
        .reshape(128, 128, 3)
    )

    plt.title(
        f"{alphas[i]:.2f}"
    )

    plt.axis("off")

plt.suptitle(
    "ProGAN Latent Space Interpolation"
)

plt.tight_layout()
plt.show()
```

#### L23_02 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
!pip install -q tensorflow-hub

import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
import tensorflow_hub as hub

print("TensorFlow:", tf.__version__)
print("TensorFlow Hub:", hub.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")

module = hub.KerasLayer(   # ◀
    'https://tfhub.dev/google/progan-128/1'
)

latent_dim = 512

print("Latent dimension:", latent_dim)

latent_vector = tf.random.normal(
    [1, latent_dim],
    seed=123456789
)

generated_image = module(
    latent_vector
)

print(
    "Generated tensor shape:",
    generated_image.shape
)

plt.figure(figsize=(4, 4))

plt.imshow(
    generated_image
    .numpy()
    .reshape(128, 128, 3)
)

plt.axis("off")
plt.title("Pretrained ProGAN")
plt.show()

seeds = [
    12345,
    11111,
    2026,
    77777,
]

plt.figure(figsize=(10, 3))

for i, seed in enumerate(seeds):
    z = tf.random.normal(
        [1, latent_dim],
        seed=seed
    )

    image = module(z)

    plt.subplot(
        1,
        len(seeds),
        i + 1
    )

    plt.imshow(
        image
        .numpy()
        .reshape(128, 128, 3)
    )

    plt.title(
        f"Seed {seed}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()

z_start = tf.random.normal(
    [1, latent_dim],
    seed=12345
)

z_end = tf.random.normal(
    [1, latent_dim],
    seed=11111
)

alphas = np.linspace(
    0.0,
    1.0,
    8
).astype("float32")

z_interp = tf.concat(
    [
        (1.0 - a) * z_start
        + a * z_end
        for a in alphas
    ],
    axis=0
)

interpolated_images = module(
    z_interp
)

print(
    "Interpolated images:",
    interpolated_images.shape
)

plt.figure(figsize=(16, 3))

for i in range(len(alphas)):
    plt.subplot(
        1,
        len(alphas),
        i + 1
    )

    plt.imshow(
        interpolated_images[i]
        .numpy()
        .reshape(128, 128, 3)
    )

    plt.title(
        f"{alphas[i]:.2f}"
    )

    plt.axis("off")

plt.suptitle(
    "ProGAN Latent Space Interpolation"
)

plt.tight_layout()
plt.show()
```

[⬆ 맨 위로](#top)

### 10-20. L24 VQ-VAE 이미지 토큰

노트북: `L24_VQVAE_Image_Tokens_Playground.ipynb`

#### 0. 실습 환경 설정

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀

# VQ-VAE 설정
LATENT_DIM = 32   # ◀
NUM_CODES = 64   # ◀
COMMITMENT_COST = 0.25   # ◀

BATCH_SIZE = 128   # ◀
EPOCHS = 10   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
print("Codebook size:", NUM_CODES)
print("Code dimension:", LATENT_DIM)
```

#### 1. Fashion-MNIST Dataset

```python
(x_train, y_train), (x_test, y_test) = (
    keras.datasets.fashion_mnist.load_data()   # ◀
)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

class_names = [   # ◀
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

print("x_train:", x_train.shape)
print("x_test :", x_test.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(
        x_train[i].squeeze(),
        cmap="gray"
    )
    plt.title(
        class_names[y_train[i]],
        fontsize=8
    )
    plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 3. Encoder

```python
def build_encoder():
    inputs = keras.Input(   # ◀
        shape=(28, 28, 1)
    )

    x = layers.Conv2D(
        32,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.Conv2D(
        64,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(x)

    outputs = layers.Conv2D(
        LATENT_DIM,
        kernel_size=1,
        padding="same"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="encoder"
    )


encoder = build_encoder()
encoder.summary()
```

#### 4. Vector Quantizer와 Codebook

```python
class VectorQuantizer(layers.Layer):
    def __init__(
        self,
        num_codes,
        code_dim,
        commitment_cost=0.25,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost

        self.codebook = self.add_weight(
            name="codebook",
            shape=(num_codes, code_dim),
            initializer=keras.initializers.RandomUniform(
                minval=-1.0 / num_codes,
                maxval=1.0 / num_codes
            ),
            trainable=True
        )

    def get_code_indices(self, z_e):
        # (B, H, W, D) → (B*H*W, D)
        flat_z = tf.reshape(
            z_e,
            [-1, self.code_dim]
        )

        # ||z - e||^2
        distances = (
            tf.reduce_sum(
                flat_z ** 2,
                axis=1,
                keepdims=True
            )
            + tf.reduce_sum(
                self.codebook ** 2,
                axis=1
            )
            - 2.0 * tf.matmul(
                flat_z,
                self.codebook,
                transpose_b=True
            )
        )

        indices = tf.argmin(
            distances,
            axis=1
        )

        input_shape = tf.shape(z_e)

        indices = tf.reshape(
            indices,
            [
                input_shape[0],
                input_shape[1],
                input_shape[2],
            ]
        )

        return indices

    def indices_to_embeddings(self, indices):
        return tf.gather(
            self.codebook,
            indices
        )

    def call(self, z_e):
        indices = self.get_code_indices(
            z_e
        )

        z_q = self.indices_to_embeddings(
            indices
        )

        # Codebook loss:
        # codebook은 encoder output을 따라감
        codebook_loss = tf.reduce_mean(
            (
                tf.stop_gradient(z_e)
                - z_q
            ) ** 2
        )

        # Commitment loss:
        # encoder output이 선택한 code 근처에 머물도록 함
        commitment_loss = tf.reduce_mean(
            (
                z_e
                - tf.stop_gradient(z_q)
            ) ** 2
        )

        self.add_loss(
            codebook_loss
            + self.commitment_cost
            * commitment_loss
        )

        # Straight-through estimator
        z_q_st = (
            z_e
            + tf.stop_gradient(
                z_q - z_e
            )
        )

        return z_q_st


quantizer = VectorQuantizer(
    NUM_CODES,
    LATENT_DIM,
    commitment_cost=COMMITMENT_COST,
    name="vector_quantizer"
)
```

#### 5. Decoder

```python
def build_decoder():
    inputs = keras.Input(   # ◀
        shape=(7, 7, LATENT_DIM)
    )

    x = layers.Conv2DTranspose(
        64,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.Conv2DTranspose(
        32,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(x)

    outputs = layers.Conv2D(
        1,
        kernel_size=3,
        padding="same",
        activation="sigmoid"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="decoder"
    )


decoder = build_decoder()
decoder.summary()
```

#### 6. VQ-VAE 연결하기

```python
vqvae_inputs = keras.Input(   # ◀
    shape=(28, 28, 1)
)

z_e = encoder(
    vqvae_inputs
)

z_q = quantizer(
    z_e
)

reconstructed = decoder(
    z_q
)

vqvae = keras.Model(
    vqvae_inputs,
    reconstructed,
    name="vqvae"
)

vqvae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=2e-3   # ◀
    ),
    loss="mse"
)

vqvae.summary()
```

#### 7. VQ-VAE 학습

```python
history = vqvae.fit(
    x_train,
    x_train,
    validation_data=(
        x_test,
        x_test
    ),
    epochs=EPOCHS,   # ◀
    batch_size=BATCH_SIZE,   # ◀
)
```

#### 8. Learning Curve

```python
plt.figure(figsize=(7, 4))

plt.plot(
    history.history["loss"],
    label="Train Loss"   # ◀
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Total Loss")
plt.title("VQ-VAE Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

#### 9. Reconstruction

```python
n = 10

recon = vqvae.predict(
    x_test[:n],
    verbose=0
)

plt.figure(figsize=(12, 3))

for i in range(n):
    plt.subplot(2, n, i + 1)
    plt.imshow(
        x_test[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    plt.subplot(2, n, n + i + 1)
    plt.imshow(
        recon[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Top: Original | Bottom: Reconstruction"
)

plt.tight_layout()
plt.show()
```

#### 10. 이미지를 정말 Token으로 바꾸기

```python
sample_id = 0

sample_image = x_test[
    sample_id:sample_id + 1
]

z_e_sample = encoder.predict(
    sample_image,
    verbose=0
)

token_map = quantizer.get_code_indices(
    z_e_sample
).numpy()[0]

print(
    "Class:",
    class_names[y_test[sample_id]]
)

print(
    "Token map shape:",
    token_map.shape
)

print("\n7 × 7 Image Token Map:")
print(token_map)

plt.figure(figsize=(8, 3))

plt.subplot(1, 3, 1)
plt.imshow(
    sample_image[0].squeeze(),
    cmap="gray"
)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    token_map,
    cmap="tab20"
)
plt.title("7×7 Image Tokens")
plt.colorbar(
    fraction=0.046,
    pad=0.04
)

plt.subplot(1, 3, 3)
plt.imshow(
    recon[sample_id].squeeze(),
    cmap="gray"
)
plt.title("Reconstruction")
plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 11. 여러 이미지의 Token Map 보기

```python
sample_ids = [0, 1, 2, 3, 4]

images = x_test[sample_ids]

z_e_multi = encoder.predict(
    images,
    verbose=0
)

token_maps = quantizer.get_code_indices(
    z_e_multi
).numpy()

plt.figure(figsize=(10, 4))

for i, idx in enumerate(sample_ids):
    plt.subplot(2, 5, i + 1)
    plt.imshow(
        images[i].squeeze(),
        cmap="gray"
    )
    plt.title(
        class_names[y_test[idx]],
        fontsize=8
    )
    plt.axis("off")

    plt.subplot(2, 5, 5 + i + 1)
    plt.imshow(
        token_maps[i],
        cmap="tab20"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 12. Codebook Usage

```python
usage_images = x_train[:5000]

z_e_usage = encoder.predict(
    usage_images,
    batch_size=256,   # ◀
    verbose=0
)

usage_indices = quantizer.get_code_indices(
    z_e_usage
).numpy()

counts = np.bincount(
    usage_indices.ravel(),
    minlength=NUM_CODES
)

used_codes = np.sum(counts > 0)

print(
    f"Used codes: {used_codes} / {NUM_CODES}"
)

plt.figure(figsize=(10, 4))

plt.bar(
    np.arange(NUM_CODES),
    counts
)

plt.xlabel("Code Index")
plt.ylabel("Frequency")
plt.title("Codebook Usage")
plt.grid(
    axis="y",
    alpha=0.2
)
plt.show()
```

#### Part II. Image Tokens Playground

```python
def decode_token_maps(token_maps):
    token_maps = tf.convert_to_tensor(
        token_maps,
        dtype=tf.int32
    )

    quantized = (
        quantizer
        .indices_to_embeddings(
            token_maps
        )
    )

    images = decoder.predict(
        quantized,
        verbose=0
    )

    return images
```

#### 14. Token Edit — 일부 Token 바꿔보기

```python
# 서로 다른 class의 example 찾기
idx_a = np.where(y_test == 7)[0][0]   # Sneaker
idx_b = np.where(y_test == 8)[0][0]   # Bag

images_ab = x_test[
    [idx_a, idx_b]
]

z_e_ab = encoder.predict(
    images_ab,
    verbose=0
)

tokens_ab = quantizer.get_code_indices(
    z_e_ab
).numpy()

tokens_a = tokens_ab[0]
tokens_b = tokens_ab[1]

# 중앙 3×3 영역을 B의 token으로 교체
edited_tokens = tokens_a.copy()

edited_tokens[
    2:5,
    2:5
] = tokens_b[
    2:5,
    2:5
]

edited_image = decode_token_maps(
    edited_tokens[None, ...]
)[0]

plt.figure(figsize=(12, 3))

plt.subplot(1, 4, 1)
plt.imshow(
    images_ab[0].squeeze(),
    cmap="gray"
)
plt.title("A: Sneaker")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(
    tokens_a,
    cmap="tab20"
)
plt.title("A Tokens")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(
    edited_tokens,
    cmap="tab20"
)
plt.title("Edited Tokens")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(
    edited_image.squeeze(),
    cmap="gray"
)
plt.title("Decoded Edit")
plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 15. Token Remix — 두 이미지 섞기

```python
remix_tokens = tokens_a.copy()

# 오른쪽 절반을 B의 token으로 교체
remix_tokens[:, 4:] = (
    tokens_b[:, 4:]
)

remix_image = decode_token_maps(
    remix_tokens[None, ...]
)[0]

plt.figure(figsize=(12, 3))

plt.subplot(1, 4, 1)
plt.imshow(
    images_ab[0].squeeze(),
    cmap="gray"
)
plt.title("A: Sneaker")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(
    images_ab[1].squeeze(),
    cmap="gray"
)
plt.title("B: Bag")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(
    remix_tokens,
    cmap="tab20"
)
plt.title("Remixed Tokens")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(
    remix_image.squeeze(),
    cmap="gray"
)
plt.title("Decoded Remix")
plt.axis("off")

plt.tight_layout()
plt.show()
```

#### 16. Random Tokens → Decode

```python
num_random = 12

random_token_maps = np.random.randint(
    low=0,
    high=NUM_CODES,
    size=(
        num_random,
        7,
        7
    ),
    dtype=np.int32
)

random_images = decode_token_maps(
    random_token_maps
)

plt.figure(figsize=(10, 5))

for i in range(num_random):
    plt.subplot(3, 4, i + 1)
    plt.imshow(
        random_images[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Uniform Random Image Tokens"
)

plt.tight_layout()
plt.show()
```

#### 18. Image Token Map을 Sequence로 바꾸기

```python
token_sequence = token_map.flatten()

print(
    "Token sequence length:",
    len(token_sequence)
)

print(
    "First 20 image tokens:"
)

print(
    token_sequence[:20]
)
```

#### L24 최종 코드 통합본 (노트북 전체 한 번에)

> 위 셀들을 순서대로 이어 붙인 것입니다. 셀 하나에 붙여 넣으면 노트북 전체가 실행됩니다.

```python
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42   # ◀

# VQ-VAE 설정
LATENT_DIM = 32   # ◀
NUM_CODES = 64   # ◀
COMMITMENT_COST = 0.25   # ◀

BATCH_SIZE = 128   # ◀
EPOCHS = 10   # ◀

tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
print("Codebook size:", NUM_CODES)
print("Code dimension:", LATENT_DIM)

(x_train, y_train), (x_test, y_test) = (
    keras.datasets.fashion_mnist.load_data()   # ◀
)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

class_names = [   # ◀
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

print("x_train:", x_train.shape)
print("x_test :", x_test.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())

plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(
        x_train[i].squeeze(),
        cmap="gray"
    )
    plt.title(
        class_names[y_train[i]],
        fontsize=8
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

def build_encoder():
    inputs = keras.Input(   # ◀
        shape=(28, 28, 1)
    )

    x = layers.Conv2D(
        32,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.Conv2D(
        64,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(x)

    outputs = layers.Conv2D(
        LATENT_DIM,
        kernel_size=1,
        padding="same"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="encoder"
    )


encoder = build_encoder()
encoder.summary()

class VectorQuantizer(layers.Layer):
    def __init__(
        self,
        num_codes,
        code_dim,
        commitment_cost=0.25,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost

        self.codebook = self.add_weight(
            name="codebook",
            shape=(num_codes, code_dim),
            initializer=keras.initializers.RandomUniform(
                minval=-1.0 / num_codes,
                maxval=1.0 / num_codes
            ),
            trainable=True
        )

    def get_code_indices(self, z_e):
        # (B, H, W, D) → (B*H*W, D)
        flat_z = tf.reshape(
            z_e,
            [-1, self.code_dim]
        )

        # ||z - e||^2
        distances = (
            tf.reduce_sum(
                flat_z ** 2,
                axis=1,
                keepdims=True
            )
            + tf.reduce_sum(
                self.codebook ** 2,
                axis=1
            )
            - 2.0 * tf.matmul(
                flat_z,
                self.codebook,
                transpose_b=True
            )
        )

        indices = tf.argmin(
            distances,
            axis=1
        )

        input_shape = tf.shape(z_e)

        indices = tf.reshape(
            indices,
            [
                input_shape[0],
                input_shape[1],
                input_shape[2],
            ]
        )

        return indices

    def indices_to_embeddings(self, indices):
        return tf.gather(
            self.codebook,
            indices
        )

    def call(self, z_e):
        indices = self.get_code_indices(
            z_e
        )

        z_q = self.indices_to_embeddings(
            indices
        )

        # Codebook loss:
        # codebook은 encoder output을 따라감
        codebook_loss = tf.reduce_mean(
            (
                tf.stop_gradient(z_e)
                - z_q
            ) ** 2
        )

        # Commitment loss:
        # encoder output이 선택한 code 근처에 머물도록 함
        commitment_loss = tf.reduce_mean(
            (
                z_e
                - tf.stop_gradient(z_q)
            ) ** 2
        )

        self.add_loss(
            codebook_loss
            + self.commitment_cost
            * commitment_loss
        )

        # Straight-through estimator
        z_q_st = (
            z_e
            + tf.stop_gradient(
                z_q - z_e
            )
        )

        return z_q_st


quantizer = VectorQuantizer(
    NUM_CODES,
    LATENT_DIM,
    commitment_cost=COMMITMENT_COST,
    name="vector_quantizer"
)

def build_decoder():
    inputs = keras.Input(   # ◀
        shape=(7, 7, LATENT_DIM)
    )

    x = layers.Conv2DTranspose(
        64,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.Conv2DTranspose(
        32,
        kernel_size=4,
        strides=2,
        padding="same",
        activation="relu"
    )(x)

    outputs = layers.Conv2D(
        1,
        kernel_size=3,
        padding="same",
        activation="sigmoid"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="decoder"
    )


decoder = build_decoder()
decoder.summary()

vqvae_inputs = keras.Input(   # ◀
    shape=(28, 28, 1)
)

z_e = encoder(
    vqvae_inputs
)

z_q = quantizer(
    z_e
)

reconstructed = decoder(
    z_q
)

vqvae = keras.Model(
    vqvae_inputs,
    reconstructed,
    name="vqvae"
)

vqvae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=2e-3   # ◀
    ),
    loss="mse"
)

vqvae.summary()

history = vqvae.fit(
    x_train,
    x_train,
    validation_data=(
        x_test,
        x_test
    ),
    epochs=EPOCHS,   # ◀
    batch_size=BATCH_SIZE,   # ◀
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history["loss"],
    label="Train Loss"   # ◀
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"   # ◀
)

plt.xlabel("Epoch")
plt.ylabel("Total Loss")
plt.title("VQ-VAE Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

n = 10

recon = vqvae.predict(
    x_test[:n],
    verbose=0
)

plt.figure(figsize=(12, 3))

for i in range(n):
    plt.subplot(2, n, i + 1)
    plt.imshow(
        x_test[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    plt.subplot(2, n, n + i + 1)
    plt.imshow(
        recon[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Top: Original | Bottom: Reconstruction"
)

plt.tight_layout()
plt.show()

sample_id = 0

sample_image = x_test[
    sample_id:sample_id + 1
]

z_e_sample = encoder.predict(
    sample_image,
    verbose=0
)

token_map = quantizer.get_code_indices(
    z_e_sample
).numpy()[0]

print(
    "Class:",
    class_names[y_test[sample_id]]
)

print(
    "Token map shape:",
    token_map.shape
)

print("\n7 × 7 Image Token Map:")
print(token_map)

plt.figure(figsize=(8, 3))

plt.subplot(1, 3, 1)
plt.imshow(
    sample_image[0].squeeze(),
    cmap="gray"
)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(
    token_map,
    cmap="tab20"
)
plt.title("7×7 Image Tokens")
plt.colorbar(
    fraction=0.046,
    pad=0.04
)

plt.subplot(1, 3, 3)
plt.imshow(
    recon[sample_id].squeeze(),
    cmap="gray"
)
plt.title("Reconstruction")
plt.axis("off")

plt.tight_layout()
plt.show()

sample_ids = [0, 1, 2, 3, 4]

images = x_test[sample_ids]

z_e_multi = encoder.predict(
    images,
    verbose=0
)

token_maps = quantizer.get_code_indices(
    z_e_multi
).numpy()

plt.figure(figsize=(10, 4))

for i, idx in enumerate(sample_ids):
    plt.subplot(2, 5, i + 1)
    plt.imshow(
        images[i].squeeze(),
        cmap="gray"
    )
    plt.title(
        class_names[y_test[idx]],
        fontsize=8
    )
    plt.axis("off")

    plt.subplot(2, 5, 5 + i + 1)
    plt.imshow(
        token_maps[i],
        cmap="tab20"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

usage_images = x_train[:5000]

z_e_usage = encoder.predict(
    usage_images,
    batch_size=256,   # ◀
    verbose=0
)

usage_indices = quantizer.get_code_indices(
    z_e_usage
).numpy()

counts = np.bincount(
    usage_indices.ravel(),
    minlength=NUM_CODES
)

used_codes = np.sum(counts > 0)

print(
    f"Used codes: {used_codes} / {NUM_CODES}"
)

plt.figure(figsize=(10, 4))

plt.bar(
    np.arange(NUM_CODES),
    counts
)

plt.xlabel("Code Index")
plt.ylabel("Frequency")
plt.title("Codebook Usage")
plt.grid(
    axis="y",
    alpha=0.2
)
plt.show()

def decode_token_maps(token_maps):
    token_maps = tf.convert_to_tensor(
        token_maps,
        dtype=tf.int32
    )

    quantized = (
        quantizer
        .indices_to_embeddings(
            token_maps
        )
    )

    images = decoder.predict(
        quantized,
        verbose=0
    )

    return images

# 서로 다른 class의 example 찾기
idx_a = np.where(y_test == 7)[0][0]   # Sneaker
idx_b = np.where(y_test == 8)[0][0]   # Bag

images_ab = x_test[
    [idx_a, idx_b]
]

z_e_ab = encoder.predict(
    images_ab,
    verbose=0
)

tokens_ab = quantizer.get_code_indices(
    z_e_ab
).numpy()

tokens_a = tokens_ab[0]
tokens_b = tokens_ab[1]

# 중앙 3×3 영역을 B의 token으로 교체
edited_tokens = tokens_a.copy()

edited_tokens[
    2:5,
    2:5
] = tokens_b[
    2:5,
    2:5
]

edited_image = decode_token_maps(
    edited_tokens[None, ...]
)[0]

plt.figure(figsize=(12, 3))

plt.subplot(1, 4, 1)
plt.imshow(
    images_ab[0].squeeze(),
    cmap="gray"
)
plt.title("A: Sneaker")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(
    tokens_a,
    cmap="tab20"
)
plt.title("A Tokens")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(
    edited_tokens,
    cmap="tab20"
)
plt.title("Edited Tokens")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(
    edited_image.squeeze(),
    cmap="gray"
)
plt.title("Decoded Edit")
plt.axis("off")

plt.tight_layout()
plt.show()

remix_tokens = tokens_a.copy()

# 오른쪽 절반을 B의 token으로 교체
remix_tokens[:, 4:] = (
    tokens_b[:, 4:]
)

remix_image = decode_token_maps(
    remix_tokens[None, ...]
)[0]

plt.figure(figsize=(12, 3))

plt.subplot(1, 4, 1)
plt.imshow(
    images_ab[0].squeeze(),
    cmap="gray"
)
plt.title("A: Sneaker")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(
    images_ab[1].squeeze(),
    cmap="gray"
)
plt.title("B: Bag")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(
    remix_tokens,
    cmap="tab20"
)
plt.title("Remixed Tokens")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(
    remix_image.squeeze(),
    cmap="gray"
)
plt.title("Decoded Remix")
plt.axis("off")

plt.tight_layout()
plt.show()

num_random = 12

random_token_maps = np.random.randint(
    low=0,
    high=NUM_CODES,
    size=(
        num_random,
        7,
        7
    ),
    dtype=np.int32
)

random_images = decode_token_maps(
    random_token_maps
)

plt.figure(figsize=(10, 5))

for i in range(num_random):
    plt.subplot(3, 4, i + 1)
    plt.imshow(
        random_images[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

plt.suptitle(
    "Uniform Random Image Tokens"
)

plt.tight_layout()
plt.show()

token_sequence = token_map.flatten()

print(
    "Token sequence length:",
    len(token_sequence)
)

print(
    "First 20 image tokens:"
)

print(
    token_sequence[:20]
)
```

[⬆ 맨 위로](#top)

## 11. 자주 나는 오류와 해결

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

## 12. 시험 전 체크리스트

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

## 13. 실습 설명, 변형 대비 (LABS.md)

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

## 14. 기출 대비

### 14-1. Fashion-MNIST CNN (실시간 증강, Weight decay, 과적합 억제, 혼동행렬)

**문제 조건과 코드 위치**

| 조건 | 코드 |
|---|---|
| Fashion-MNIST 불러온 뒤 0~1 정규화 | [1] `fashion_mnist.load_data()` (업로드한 CSV면 [1] 아래 주석), `/ 255.0` |
| 훈련 데이터에서 검증 데이터 분리 | [2] `train_test_split(..., test_size=0.2, stratify=y_train_full)` |
| 훈련 데이터 앞 10개를 2×5 그리드로 시각화 | [3] `plt.subplot(2, 5, i + 1)` |
| 실시간 증강 2가지 이상 (훈련에만, 검증은 스케일링만) | [4] `RandomFlip`, `RandomTranslation`, `RandomZoom`, `RandomRotation`을 **train tf.data 파이프라인에만** `map`. val/test 파이프라인은 0~1 스케일링된 값 그대로 |
| Conv2D 기반 CNN 자유 설계 | [5] Conv2D-BN-ReLU 블록 3단 + GAP |
| Weight decay 적용 | [6] `AdamW(weight_decay=1e-4)` |
| 과적합 억제 기법 1개 이상 | Dropout, BatchNormalization, EarlyStopping(`restore_best_weights`), ReduceLROnPlateau, 데이터 증강 |
| Confusion matrix 출력 | [9] `confusion_matrix`, `ConfusionMatrixDisplay` (+ classification_report) |

```python
# ===== [0] import, 설정 =====
import numpy as np                       # 배열 계산
import pandas as pd                      # CSV 읽기 (업로드 버전에서 사용)
import matplotlib.pyplot as plt          # 그래프
import tensorflow as tf                  # tf.data 파이프라인
from tensorflow import keras             # 모델, 데이터셋, 옵티마이저
from tensorflow.keras import layers      # 증강 층(RandomFlip 등)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU, MaxPooling2D,
                                     GlobalAveragePooling2D, Dense, Dropout)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split          # train / val 나누기
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

keras.utils.set_random_seed(42)          # numpy, python, tf 랜덤 시드를 한 번에 고정 (실행마다 결과 비슷하게)

BATCH_SIZE = 128        # ◀ 한 번에 학습하는 이미지 수
EPOCHS = 30             # ◀ 전체 데이터를 최대 몇 번 반복할지 (EarlyStopping이 먼저 멈출 수 있음)
VAL_RATIO = 0.2         # ◀ 훈련 데이터 중 검증으로 뗄 비율 (60000 × 0.2 = 12000장)
WEIGHT_DECAY = 1e-4     # ◀ weight decay 세기 (가중치를 매 스텝 조금씩 0 쪽으로 줄임)
LEARNING_RATE = 1e-3    # ◀ 학습률

# Fashion-MNIST 라벨 0~9의 이름 (그림 제목, 혼동행렬 축에 사용)
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# ===== [1] 데이터 불러오기 + 0~1 정규화 =====
# load_data()는 이미 훈련 60000장, 테스트 10000장으로 나뉘어 나옴
#   X_train_full: (60000, 28, 28) 정수 0~255 / y_train_full: (60000,) 라벨 0~9
#   X_test:       (10000, 28, 28)            / y_test:       (10000,)
# 훈련 쪽을 _full로 부르는 이유: [2]에서 이걸 다시 train / val로 나누기 때문 (원본을 덮어쓰지 않으려고)
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

# ◀ 파일을 업로드해서 쓰라고 하면 (Kaggle fashion-mnist_train.csv 형식: label 열 + 픽셀 784열)
# from google.colab import files; files.upload()                     # 파일 선택 창 (또는 drive.mount 후 경로)
# tr = pd.read_csv('fashion-mnist_train.csv')                          # 훈련 CSV
# te = pd.read_csv('fashion-mnist_test.csv')                           # 테스트 CSV
# y_train_full = tr['label'].values                                    # 라벨 열
# X_train_full = tr.drop(columns=['label']).values.reshape(-1, 28, 28) # 픽셀 784개 → 28x28 이미지로
# y_test = te['label'].values
# X_test = te.drop(columns=['label']).values.reshape(-1, 28, 28)

X_train_full = X_train_full.astype('float32') / 255.0     # 정수 0~255 → 실수 0~1 (정규화)
X_test = X_test.astype('float32') / 255.0                 # 테스트도 같은 방식으로
X_train_full = X_train_full[..., np.newaxis]               # (60000, 28, 28) → (60000, 28, 28, 1): Conv2D는 채널 축 필요 (흑백 = 1)
X_test = X_test[..., np.newaxis]                           # (10000, 28, 28, 1)
print('train_full:', X_train_full.shape, 'test:', X_test.shape,
      'range:', X_train_full.min(), '~', X_train_full.max())   # 0.0 ~ 1.0 확인

# ===== [2] 훈련 데이터에서 검증 데이터 분리 =====
# 훈련용 60000장만 다시 둘로 나눔. 테스트 10000장은 건드리지 않음 (마지막 평가용)
# 돌려주는 순서: (첫 묶음 이미지, 둘째 묶음 이미지, 첫 묶음 라벨, 둘째 묶음 라벨)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,      # 나눌 대상: 훈련용 이미지와 라벨
    test_size=VAL_RATIO,             # 둘째 묶음 비율 0.2 → 이 둘째 묶음을 검증(val)으로 사용 (이름만 test_size)
    random_state=42,                 # 섞는 방식 고정 (다시 실행해도 같은 분할)
    stratify=y_train_full            # 클래스 비율 유지: train과 val 모두 클래스마다 10%씩
)
# 결과: X_train 48000장 (학습), X_val 12000장 (검증), X_test 10000장 (테스트)
# 참고: X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
#       처럼 X_train에 덮어쓰는 방식도 결과는 같음. 다만 그 셀을 두 번 실행하면 또 나뉘어 줄어듦
print('train:', X_train.shape, 'val:', X_val.shape, 'test:', X_test.shape)

# ===== [3] 훈련 데이터 앞 10개 2x5 시각화 =====
plt.figure(figsize=(12, 5))                      # 그림 전체 크기 (가로 12, 세로 5 인치)
for i in range(10):                              # 앞 10장
    plt.subplot(2, 5, i + 1)                     # 2행 5열 격자의 i+1번째 칸 (1부터 셈)
    plt.imshow(X_train[i].squeeze(), cmap='gray')                 # (28,28,1) → (28,28)로 줄여서 흑백으로 그림
    plt.title(f'{y_train[i]}: {CLASS_NAMES[y_train[i]]}', fontsize=10)   # 제목: 라벨 번호와 이름
    plt.axis('off')                              # 눈금 숨기기
plt.suptitle('First 10 training images')         # 전체 제목
plt.tight_layout()                               # 칸 간격 자동 정리
plt.show()

# ===== [4] 실시간 증강: 훈련 파이프라인에만 =====
# 증강 층 묶음. training=True로 호출할 때만 랜덤 변환을 하고, 호출할 때마다 결과가 달라짐
augmentation = keras.Sequential([
    layers.RandomFlip('horizontal'),          # ◀ 좌우 뒤집기 (옷은 좌우가 바뀌어도 같은 클래스)
    layers.RandomTranslation(0.1, 0.1),       # ◀ 상하, 좌우로 최대 10% 이동
    layers.RandomZoom(0.1),                   # ◀ 최대 10% 확대/축소
    layers.RandomRotation(0.05),              # ◀ 최대 ±0.05바퀴(±18도) 회전
], name='augmentation')

AUTOTUNE = tf.data.AUTOTUNE                   # 병렬 처리 개수를 TensorFlow가 알아서 정하게

# 훈련 파이프라인: 섞기 → 배치 → 증강 → 미리 준비
train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))   # 배열을 (이미지, 라벨) 한 쌍씩 꺼내는 데이터셋으로
    .shuffle(len(X_train), seed=42)                          # 매 epoch마다 순서 섞기
    .batch(BATCH_SIZE)                                       # 128장씩 묶기
    .map(lambda x, y: (augmentation(x, training=True), y),   # 배치마다 증강 적용 (라벨은 그대로)
         num_parallel_calls=AUTOTUNE)                        #   → 매 epoch 새로 변환되므로 '실시간' 증강
    .prefetch(AUTOTUNE)                                      # GPU가 학습하는 동안 다음 배치를 미리 준비
)
# 검증 파이프라인: 증강 없음. [1]에서 0~1 스케일링만 된 값 그대로
val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)
# 테스트 파이프라인: 검증과 같음 (증강 없음, 섞지 않음 → 라벨 순서가 y_test와 같게 유지됨)
test_ds = (
    tf.data.Dataset.from_tensor_slices((X_test, y_test))
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# 증강이 실제로 되는지 확인: 같은 이미지 1장에 증강을 8번 적용해서 그림
sample = X_train[:1]                                         # (1, 28, 28, 1) 배치 모양 유지
plt.figure(figsize=(12, 2.5))
for i in range(8):
    plt.subplot(1, 8, i + 1)
    plt.imshow(augmentation(sample, training=True)[0].numpy().squeeze(), cmap='gray')   # 매번 다르게 변환됨
    plt.axis('off')
plt.suptitle('Augmentation examples')
plt.show()

# ===== [5] Conv2D 기반 CNN =====
model = Sequential([
    Input(shape=(28, 28, 1)),                 # 입력: 28x28 흑백

    # 블록 1: Conv → BN → ReLU 두 번, 그다음 MaxPool, Dropout
    Conv2D(32, (3, 3), padding='same', use_bias=False),   # ◀ 3x3 필터 32개. same: 크기 유지(28). BN이 있어서 bias 불필요
    BatchNormalization(),                     # 배치 정규화: 학습 안정화 (과적합 억제 효과도 있음)
    ReLU(),                                   # 활성화 함수 (음수 → 0)
    Conv2D(32, (3, 3), padding='same', use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                     # 2x2 중 최댓값만 → 28 → 14
    Dropout(0.25),                            # ◀ 학습 때 25%를 랜덤으로 꺼서 과적합 억제

    # 블록 2: 필터 64개
    Conv2D(64, (3, 3), padding='same', use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding='same', use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                     # 14 → 7
    Dropout(0.25),

    # 블록 3: 필터 128개
    Conv2D(128, (3, 3), padding='same', use_bias=False), BatchNormalization(), ReLU(),   # 7x7x128
    GlobalAveragePooling2D(),                 # 채널마다 평균 → 128개 (Flatten 6272개보다 파라미터 훨씬 적음)

    # 분류기
    Dense(128, activation='relu'),            # ◀ 은닉 유닛 수
    Dropout(0.4),                             # ◀ 과적합 억제
    Dense(10, activation='softmax'),          # 출력: 클래스 10개 확률 (합 1)
])
model.summary()                               # 층별 출력 shape, 파라미터 수 출력

# ===== [6] Weight decay 적용: AdamW =====
model.compile(
    optimizer=keras.optimizers.AdamW(         # AdamW = Adam + weight decay
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY),           # 매 업데이트마다 가중치를 조금씩 줄여 큰 가중치를 막음 (과적합 억제)
    loss='sparse_categorical_crossentropy',   # 라벨이 정수 0~9라서 sparse (원핫이면 categorical_crossentropy)
    metrics=['accuracy'],                     # 학습 중 정확도도 기록
)
# (L2 규제로 하라고 하면: 각 Conv2D에 kernel_regularizer=keras.regularizers.l2(1e-4)를 넣고 optimizer='adam')

# ===== [7] 학습 (과적합 억제 콜백) =====
callbacks = [
    # val_loss가 5 epoch 연속 안 좋아지면 학습 중단, 가장 좋았던 epoch의 가중치로 되돌림
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),   # ◀ patience
    # val_loss가 2 epoch 연속 정체되면 학습률을 절반으로 (최소 1e-5)
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    # val_loss가 가장 좋을 때 모델을 파일로 저장
    ModelCheckpoint('fashion_cnn_best.keras', monitor='val_loss', save_best_only=True),
]

history = model.fit(
    train_ds,                     # 증강된 훈련 데이터 (라벨 포함, 배치로 이미 묶여 있어서 batch_size 안 씀)
    validation_data=val_ds,       # 검증 데이터 (증강 없음). 매 epoch 끝에 val_loss, val_accuracy 계산
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,                    # 진행 막대 출력
)

# 학습곡선: 왼쪽 loss, 오른쪽 accuracy (train과 val을 같이 그려 과적합 확인)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, k in zip(axes, ['loss', 'accuracy']):
    ax.plot(history.history[k], 'o-', label='Train')               # 훈련 값 (점 + 선)
    ax.plot(history.history['val_' + k], 'o-', label='Validation') # 검증 값
    ax.set_title(k); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# ===== [8] 테스트 평가 =====
test_loss, test_acc = model.evaluate(test_ds, verbose=0)   # 테스트 10000장으로 loss, accuracy 계산
print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')

# ===== [9] Confusion matrix =====
y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)  # (10000, 10) 확률 → 가장 큰 칸 번호 = 예측 클래스
cm = confusion_matrix(y_test, y_pred)                      # 10x10 표: 행 = 실제 클래스, 열 = 예측 클래스, 값 = 개수
print(cm)                                                  # 숫자로 출력

fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(   # 그림으로 출력 (축에 클래스 이름)
    ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)
plt.title('Confusion Matrix (Test)')
plt.tight_layout(); plt.show()

# 클래스별 precision(예측한 것 중 맞은 비율), recall(실제 중 찾은 비율), f1, 개수
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))
```

- 증강을 모델 안에 넣는 방법도 있습니다: 모델 맨 앞에 `augmentation`을 층으로 넣으면 `fit` 때만 동작하고 `evaluate`, `predict` 때는 꺼집니다. 문제에서 "훈련 파이프라인"이라고 했으니 위처럼 `tf.data`의 train에만 `map`하는 쪽이 조건에 더 정확히 맞습니다.
- 처음 실행 확인은 `EPOCHS = 1`. GPU(T4)에서 epoch당 약 10~20초.

[⬆ 맨 위로](#top)
