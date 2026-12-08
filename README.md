<a id="top"></a>

# AI프로그래밍 기말 코딩테스트 코드 백과사전 (13~24강)

> 13~24강 범위의 [수업 GitHub labs](https://github.com/dearyonghoon/course-ai-programming-2026/tree/main/labs) 실습 노트북(L14~L24) 전부와 실습 교안(Lab3 CNN, Lab4 Transformer) 내용을 **중간고사 버전과 같은 순서**로 정리했습니다.
> **데이터 불러오기 → 전처리 → 모델 만들기 → 컴파일, 학습 → 평가 → 시각화** 순서이고, 각 단계 안에 실습별 코드가 `[CNN]`, `[LSTM 텍스트]`, `[시계열 Decoder]` 처럼 태그가 붙어 들어 있습니다.
> 처음부터 끝까지 한 번에 돌아가는 실습 완성본은 [9장](#9-실습별-전체-코드-처음부터-끝까지-한-번에), 문제 조건이 바뀌었을 때 쓰는 코드는 [10장](#10-변형-출제-대비)에 있습니다.
> 이 문서를 만든 환경에는 TensorFlow/PyTorch가 없어 **파이썬 문법 검사만** 했습니다. 처음 쓰는 코드는 `epochs=1`로 한 번 돌려 확인하세요.
>
> 중간고사 버전(1~14강)은 **[MIDTERM.md](MIDTERM.md)** 에 그대로 있습니다.

## 사용법

- `Ctrl+F`(또는 `F2`)로 **키워드**를 검색합니다. 소제목에 한글과 영어를 같이 적었습니다.
  - 예: `Conv2D`, `전이학습`, `EfficientNet`, `TensorBoard`, `pad_sequences`, `LSTM`, `MultiHeadAttention`, `causal`, `ViT`, `역기구학`, `ETTh1`, `윈도우`, `RevIN`, `patch`, `I-JEPA`, `CLIP`, `BLIP`, `Florence`, `VAE`, `KL`, `DCGAN`, `train_step`, `ProGAN`, `VQ-VAE`, `codebook`, `inverse_transform`, `혼동행렬`
- 실습 이름으로 찾으려면 대괄호 태그를 검색합니다: `[CNN]`, `[CIFAR-10 TensorBoard]`, `[LSTM 텍스트]`, `[Transformer 텍스트]`, `[ViT 전이학습]`, `[IK Transformer]`, `[시계열 Decoder]`, `[시계열 Enc-Dec]`, `[시계열 Patch]`, `[I-JEPA]`, `[VLM]`, `[VAE]`, `[GAN]`, `[VQ-VAE]`
- 코드 블록 오른쪽 위 **복사 버튼**으로 복사합니다.

**시험 문제 푸는 순서 (중간고사 형식 기준)**

1. 문제 형식과 감점 포인트 확인: [1장](#1-중간고사-기출-형식과-정답-실제-문제-92점-답안-수정본) (6:2:2 분할, `validation_data`, 분류는 y 스케일링 금지, loss 곡선만, Test MSE/MAE, 원래 단위 MAE)
2. import 붙여 넣기: [2장](#2-시작-세팅-gpu-import-시드-설치-저장)
3. 데이터 불러오기: [3-0 범용 불러오기](#3-0-범용-데이터-불러오기-google-drive-마운트-csv-excel-이미지-폴더-zip-npy-업로드-x-y-나누기) (Drive 마운트, CSV, 이미지 폴더, zip 전부)
4. 전처리: [4장](#4-전처리-분할-스케일링-원핫-패딩-윈도우-patch)
5. 모델 만들기: [5장](#5-모델-만들기-출력층-cnn-rnn-transformer-생성-모델-사전학습-모델)
6. 컴파일, 학습: [6장](#6-컴파일-학습-콜백-tensorboard-custom-train_step)
7. 평가: [7장](#7-평가-예측-추론)
8. 그래프: [8장](#8-시각화-학습곡선-예측-그래프-생성-이미지)

막히면 그 실습의 **전체 코드**([9장](#9-실습별-전체-코드-처음부터-끝까지-한-번에))를 통째로 붙여 넣고 바뀐 부분만 고칩니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

## 실습별 바로가기

숫자를 누르면 그 실습의 해당 단계 코드로 이동합니다.

| 실습 | 불러오기 | 전처리 | 모델 | 학습 | 평가/추론 | 시각화 | 전체 코드 | 변형 | 과제 | 개념/shape/결과 | 오류 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN 이미지 분류, 전이학습 (L13, L14_01) | [3-4](#3-4-cnn-데이터-준비-mnist-load_data-픽셀-값-확인-imshow) | [4-5](#4-5-cnn-전처리-스케일링-255-원핫-to_categorical-reshape-flatten--channel) | [5-2](#5-2-cnn-모델-정의-fc-baseline-dense-78451210) [5-3](#5-3-cnn-모델-정의-basic-cnn-conv2d-batchnormalization-relu-maxpooling2d) [5-4](#5-4-cnn-모델-정의-deeper-cnn-padding-same-use_bias-false-3-conv--2-pool) [5-5](#5-5-cnn-핵심-블록-직접-구현-conv-bn-relu-residual-block-inception-module-helper-functions) [5-6](#5-6-cnn-전이학습-단계별-코드-tfdata-resize-globalaveragepooling2d-동결-freeze-미세조정-fine-tuning) | [6-1](#6-1-cnn-컴파일-학습-earlystopping-modelcheckpoint-reducelronplateau-validation_split) | [7-1](#7-1-cnn-평가-학습곡선-evaluate-learning-curve-accuracy-curve) [7-2](#7-2-cnn-오분류-샘플-확인-error-analysis-incorrect-predictions-4x5-grid) |  | [9-1](#9-1-cnn-전체-코드-mnist-fc--basic-cnn--deeper-cnn--오분류-l14_01-full-code) [9-2](#9-2-cnn-fashion-mnist로-확장-전체-코드-직접-해보기-15-정답) [9-3](#9-3-cnn-전이학습-전체-코드-cifar-10-stage-1-freeze--stage-2-fine-tuning) | [10-1](#10-1-cnn-전이학습-변형-다른-사전학습-모델-fashion-mnist-흑백3채널-미세조정-층-수) [10-2](#10-2-cnn-변형-출제-대비-cnn-실습-dataset-layers-epochs-loss-optimizer-augmentation) | [11-1](#11-1-cnn-실습-과제와-정답-코드-lab3-pdf-슬라이드별) | [12-1](#12-1-cnn-실습-소개와-자료-출처-cnn-이미지-분류-l13l14-lab3) [12-2](#12-2-cnn-한눈에-보기-l14_01-mnist-fc-vs-cnn-overview) [12-3](#12-3-cnn-shape-추적표와-파라미터-수-modelsummary-parameter-count) [12-4](#12-4-cnn-결과-수치-lab3-pdf-출력-test-accuracy) [12-5](#12-5-cnn-전이학습-한눈에-보기와-슬라이드-원문-transfer-learning-efficientnetb3-l13-p25) | [13-2](#13-2-cnn-자주-나는-오류와-해결-cnn-transfer-learning-errors) |
| CIFAR-10 CNN, TensorBoard (L14_02) | [3-5](#3-5-cifar-10-tensorboard-데이터-준비-cifar10load_data-class_names-2x5-샘플-시각화) | [4-6](#4-6-cifar-10-tensorboard-전처리-스케일링-255-to_categorical-라벨-덮어쓰기) | [5-7](#5-7-cifar-10-tensorboard-모델-정의-conv-bn-relu-2-블록-dropout-025--05) | [6-2](#6-2-cifar-10-tensorboard-tensorboard-콜백-log_dir-timestamp-histogram_freq-earlystopping-modelcheckpoint) [6-3](#6-3-cifar-10-tensorboard-학습-평가-fit-with-callbacks-evaluate) [6-4](#6-4-cifar-10-tensorboard-tensorboard-실행과-탭-읽기-load_ext-tensorboard-scalars-graphs-histograms-time-series) [6-5](#6-5-cifar-10-tensorboard-핵심-함수-직접-구현-run-이름-붙이기-여러-run-비교-tfsummary-로그-파일-읽기) |  |  | [9-4](#9-4-cifar-10-tensorboard-전체-코드-cifar-10-cnn--tensorboard-l14_02-full-code) | [10-3](#10-3-cifar-10-tensorboard-변형-출제-대비-tensorboard-옵션-reducelronplateau-증강-다른-데이터셋) | [11-2](#11-2-cifar-10-tensorboard-실습-과제와-정답-코드-확인할-내용-14-lab3-pdf-2830쪽) | [12-6](#12-6-cifar-10-tensorboard-실습-소개와-자료-출처-tensorboard로-학습-기록-보기-l14_02) [12-7](#12-7-cifar-10-tensorboard-한눈에-보기-l14_02-cifar-10-cnn--tensorboard-overview) [12-8](#12-8-cifar-10-tensorboard-shape-추적표와-파라미터-수-cifar-10-cnn-summary) [12-9](#12-9-cifar-10-tensorboard-결과-수치-노트북pdf-출력) | [13-3](#13-3-cifar-10-tensorboard-자주-나는-오류와-해결-tensorboard-colab) |
| LSTM 텍스트 분류 IMDB (L15, L16) | [3-6](#3-6-lstm-텍스트-데이터-준비-imdbload_data-num_words) | [4-7](#4-7-lstm-텍스트-id--단어로-되돌리기-get_word_index-decode) [4-8](#4-8-lstm-텍스트-전처리-pad_sequences-옵션-정리) | [5-8](#5-8-lstm-텍스트-모델-정의-embedding--lstm--dense) [5-9](#5-9-lstm-텍스트-embedding--원핫--e--행-조회-embedding-lookup-textvectorization) | [6-6](#6-6-lstm-텍스트-컴파일-학습-compile-earlystopping-fit) | [7-3](#7-3-lstm-텍스트-평가-시각화-단일-예측-evaluate-learning-curve-predict) |  | [9-5](#9-5-lstm-텍스트-전체-코드-imdb-lstm-최종본-한-번에-실행) | [10-4](#10-4-lstm-텍스트-변형-출제-대비-simplernn-gru-bidirectional-stacked-reuters-새-문장-예측) | [11-3](#11-3-lstm-텍스트-실습-과제와-정답-코드-직접-해보기-생각해-보기) | [12-10](#12-10-lstm-텍스트-실습-소개와-자료-출처-rnnlstm-텍스트-분류-l15l16-imdb) [12-11](#12-11-lstm-텍스트-한눈에-보기-imdb-lstm-overview) [12-12](#12-12-lstm-텍스트-simplernn-한-스텝-직접-계산-hₜ--tanhxₜwₓ--hₜ₁wₕ--b) [12-13](#12-13-lstm-텍스트-lstm-한-스텝-직접-계산-gate-순서-i-f-c-o) [12-14](#12-14-lstm-텍스트-파라미터-수-공식-embedding-simplernn-lstm-gru-bidirectional) [12-15](#12-15-lstm-텍스트-shape-추적표-imdb-lstm) [12-16](#12-16-lstm-텍스트-결과-수치-imdb-lstm) | [13-4](#13-4-lstm-텍스트-자주-나는-오류와-해결-imdb-lstm) |
| Transformer Encoder 텍스트 분류 (L17, L19_01) |  | [4-9](#4-9-transformer-텍스트-데이터-준비-전처리-imdb--reuters-pad_sequences) | [5-10](#5-10-transformer-텍스트-모델-정의-tokenandpositionembedding--transformerencoder--maskedglobalmaxpooling1d) [5-11](#5-11-transformer-텍스트-tokenandpositionembedding-토큰--학습형-위치-임베딩-compute_mask) [5-12](#5-12-transformer-텍스트-transformerencoder-mhsa--ffn-post-ln-attention_mask) [5-13](#5-13-transformer-텍스트-maskedglobalmaxpooling1d-pad를-1e9로-바꾼-뒤-최대값) | [6-7](#6-7-transformer-텍스트-컴파일-학습-binary-vs-sparse-categorical) | [7-4](#7-4-transformer-텍스트-평가-시각화-evaluate-두-학습곡선-나란히-예측) |  | [9-6](#9-6-transformer-텍스트-전체-코드-l19_01-최종본-imdb--reuters-한-번에-실행) | [10-5](#10-5-transformer-텍스트-변형-출제-대비-층헤드차원-sinusoidal-cls-attention-시각화-다른-데이터) | [11-4](#11-4-transformer-텍스트-실습-과제와-정답-코드-확인할-내용-14) | [12-17](#12-17-transformer-텍스트-실습-소개와-자료-출처-transformer-encoder-텍스트-분류-l17-l19_01) [12-18](#12-18-transformer-텍스트-한눈에-보기-transformer-encoder-text-classification-overview) [12-19](#12-19-transformer-텍스트-shape-추적표-transformer-text) [12-20](#12-20-transformer-텍스트-결과-수치-lab4-pdf-9쪽) | [13-5](#13-5-transformer-텍스트-자주-나는-오류와-해결-transformer-text) |
| ViT 전이학습 CIFAR-10 (L19_02) | [3-7](#3-7-vit-전이학습-데이터-준비-load_dataset-cifar10-select-라벨-이름) | [4-10](#4-10-vit-전이학습-전처리-vitimageprocessor-map-to_tf_dataset) [4-11](#4-11-vit-전이학습-transformexample-processor를-샘플마다-적용) [4-12](#4-12-vit-전이학습-to_tf_datasetdata-dict-입력--정수-라벨) | [5-14](#5-14-vit-전이학습-모델-정의-from_pretrained-num_labels-ignore_mismatched_sizes) [5-15](#5-15-vit-전이학습-vit-내부-patch-embedding-cls-position-encoder-와-keras로-직접-구현) | [6-8](#6-8-vit-전이학습-컴파일-학습-from_logitstrue-lr-5e-5) | [7-5](#7-5-vit-전이학습-평가-시각화-예측-이미지-evaluate-logits--argmax) |  | [9-7](#9-7-vit-전이학습-전체-코드-l19_02-fixed_v2-최종본-한-번에-실행) | [10-6](#10-6-vit-전이학습-변형-출제-대비-데이터-양-백본-고정-다른-체크포인트-다른-데이터셋) | [11-5](#11-5-vit-전이학습-실습-과제와-정답-확인할-내용-생각해-보기-lab4-pdf-key-details) | [12-21](#12-21-vit-전이학습-실습-소개와-자료-출처-vit-전이학습-cifar-10-l18-l19_02) [12-22](#12-22-vit-전이학습-한눈에-보기-vit-cifar-10-transfer-learning-overview) [12-23](#12-23-vit-전이학습-원본-vs-fixed_v2-차이-무엇을-고쳤나) [12-24](#12-24-vit-전이학습-shape-추적표-vit-base16-cifar-10-head) [12-25](#12-25-vit-전이학습-결과-수치-vit) | [13-6](#13-6-vit-전이학습-자주-나는-오류와-해결-vit-hugging-face-keras-3) |
| Transformer 역기구학 IK (L19_03) | [3-8](#3-8-ik-transformer-데이터-준비-drive-마운트--url-입력과-목표-열) | [4-13](#4-13-ik-transformer-전처리-시간-순서-분할-train에만-fit한-standardscaler) [4-14](#4-14-ik-transformer-슬라이딩-윈도우-create_sequences-time_steps30) [4-15](#4-15-ik-transformer-create_sequencesx-y-time_steps-many-to-one-윈도우) | [5-16](#5-16-ik-transformer-모델-정의-dense-projection--pe--encoder2--last-token--head) [5-17](#5-17-ik-transformer-sinusoidalpositionalencodingmax_len-embed_dim) [5-18](#5-18-ik-transformer-transformerencoder-ik-버전-mask-없음) [5-19](#5-19-ik-transformer-마지막-토큰-꺼내기-lambda-x--1-) | [6-9](#6-9-ik-transformer-컴파일-학습-mse-adam-1e-4-patience-10) | [7-6](#7-6-ik-transformer-평가-시각화-inverse_transform-관절별-mae-6개-관절-그래프) |  | [9-8](#9-8-ik-transformer-전체-코드-l19_03-최종본-한-번에-실행) | [10-7](#10-7-ik-transformer-변형-출제-대비-time_steps-층헤드-학습형-위치-lstmmlp-비교-q_in-입력-추가) | [11-6](#11-6-ik-transformer-실습-과제와-정답-코드-확인할-내용-14-pdf-체크-항목) | [12-26](#12-26-ik-transformer-실습-소개와-자료-출처-transformer-encoder로-역기구학-l19_03-ik) [12-27](#12-27-ik-transformer-한눈에-보기-transformer-encoder-ik-overview) [12-28](#12-28-ik-transformer-shape-추적표-transformer-ik) [12-29](#12-29-ik-transformer-결과-수치-lab4-pdf-18쪽) | [13-7](#13-7-ik-transformer-자주-나는-오류와-해결-transformer-ik) |
| 시계열 Decoder-only ETTh1 (L19_04a, 04b) | [3-9](#3-9-시계열-decoder-데이터-준비-etth1-로드-ot-열) | [4-16](#4-16-시계열-decoder-look-back-window와-horizon-lookback-96-prediction-length-24) [4-17](#4-17-시계열-decoder-chronological-split-시간-순서-분할과-split별-윈도우) [4-18](#4-18-시계열-decoder-teacher-forcing-입력-구성-decoder-input-shifted-target) [4-19](#4-19-시계열-decoder-전처리-chronological-split-701515--train에만-standardscaler-fit) [4-20](#4-20-시계열-decoder-teacher-forcing-윈도우-create_decoder_sequences) [4-21](#4-21-시계열-decoder-residual만-residual-target-만들기) | [5-20](#5-20-시계열-decoder-causal-mask-use_causal_masktrue-하삼각-마스크) [5-21](#5-21-시계열-decoder-모델-정의-projection--learned-pe--decoderblock--2--dense1--마지막-24) [5-22](#5-22-시계열-decoder-learnedpositionalembedding-학습되는-위치-임베딩) [5-23](#5-23-시계열-decoder-decoderblock-causal-self-attention--ffn-post-ln) [5-24](#5-24-시계열-decoder-causal-mask를-직접-만들어-넘기기-attention_mask-tril) | [6-10](#6-10-시계열-decoder-컴파일-학습-teacher-forcing-earlystopping) | [7-7](#7-7-시계열-decoder-자기회귀-추론-autoregressive-inference과-exposure-bias) [7-8](#7-8-시계열-decoder-자기회귀-추론-autoregressive-inference-24-step-반복) [7-9](#7-9-시계열-decoder-평가-표준화-단위--c-last-value-baseline) [7-10](#7-10-시계열-decoder-autoregressive_forecast_batch-direct-tffunction-버전) [7-11](#7-11-시계열-decoder-autoregressive_residual_forecast_batch-residual-numpy-버전) | [8-2](#8-2-시계열-decoder-시각화-과거-96--정답-24--예측-24) | [9-9](#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지) [9-10](#9-10-시계열-decoder-l19_04b-전체-코드-residual-prediction-처음부터-끝까지) | [10-8](#10-8-시계열-decoder-변형-출제-대비-lookbackhorizon-변경-create_all_windows-분할-seasonal-baseline-등) | [11-7](#11-7-시계열-decoder-실습-과제와-정답-코드-lab4-pdf-decoder-only-transformer-time-series-forecasting) | [12-30](#12-30-시계열-decoder-실습-소개와-자료-출처-transformer-decoder-시계열-예측-etth1-l19_04a-direct-l19_04b-residual) [12-31](#12-31-시계열-decoder-한눈에-보기-decoder-only-transformer-etth1-ot-예측) [12-32](#12-32-시계열-decoder-direct-vs-residual-rtk--xtk--xt) [12-33](#12-33-시계열-decoder-direct와-residual-차이-나란히-보기-l19_04a-vs-l19_04b-side-by-side) [12-34](#12-34-시계열-decoder-shape-추적표와-파라미터-수-decoder-only-modelsummary) [12-35](#12-35-시계열-decoder-노트북교안-결과-수치-direct-vs-residual-vs-last-value) | [13-8](#13-8-시계열-decoder-자주-나는-오류와-해결-decoder-only-시계열) |
| 시계열 Encoder-Decoder (L19_05) | [3-10](#3-10-시계열-enc-dec-데이터-준비-target-ot와-보조변수-6개-분리) | [4-22](#4-22-시계열-enc-dec-전처리-chronological-split--scaler-2개) [4-23](#4-23-시계열-enc-dec-윈도우-생성-create_sequences-x_enc-x_dec-y-y_res) | [5-25](#5-25-시계열-enc-dec-모델-정의-encoder-스택--decoder-스택--residual-head) [5-26](#5-26-시계열-enc-dec-encoderblock-마스크-없는-self-attention--ffn) [5-27](#5-27-시계열-enc-dec-decoderblock-causal-self-attention--cross-attention--ffn-layernorm-3개) | [6-11](#6-11-시계열-enc-dec-컴파일-학습-입력-리스트-x_enc-x_dec) | [7-12](#7-12-시계열-enc-dec-추론용-모델-분리-encoder_model-decoder_model) [7-13](#7-13-시계열-enc-dec-자기회귀-추론과-평가-baseline) [7-14](#7-14-시계열-enc-dec-추론-함수-autoregressive_forecast_batch-encoder-1번--decoder-24번) | [8-3](#8-3-시계열-enc-dec-세-모델-비교-표--그래프-enc-dec--dec-only--last-value) [8-4](#8-4-시계열-enc-dec-cross-attention-가중치-꺼내-보기-return_attention_scores) | [9-11](#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지) | [10-9](#10-9-시계열-enc-dec-변형-출제-대비-보조변수-바꾸기-ot-포함-direct-버전-층-수-시간-특성) | [11-8](#11-8-시계열-enc-dec-실습-과제와-정답-코드-lab4-pdf-encoder-decoder-transformer-with-auxiliary-context) | [12-36](#12-36-시계열-enc-dec-실습-소개와-자료-출처-transformer-encoder-decoder-시계열-예측-l19_05) [12-37](#12-37-시계열-enc-dec-한눈에-보기-encoder-decoder-보조변수-context--ot-residual-자기회귀) [12-38](#12-38-시계열-enc-dec-shape-추적표와-파라미터-수-encoder-decoder) [12-39](#12-39-시계열-enc-dec-노트북교안-결과-수치-enc-dec-vs-dec-only-vs-last-value) | [13-9](#13-9-시계열-enc-dec-자주-나는-오류와-해결-encoder-decoder) |
| 시계열 Patch Transformer (L19_FS_01~03) | [3-11](#3-11-시계열-patch-데이터-준비-chronological-split-스케일링) | [4-24](#4-24-시계열-patch-윈도우--residual-target-create_windows) [4-25](#4-25-시계열-patch-patching-create_patches--create_multivariate_patches) [4-26](#4-26-시계열-patch-channel-independence-변환-to_channel_independent_inputs) [4-27](#4-27-시계열-patch-revin-정규화-apply_revin) [4-28](#4-28-시계열-patch-create_patches-단변량-patch) [4-29](#4-29-시계열-patch-create_multivariate_patches-채널별-patch) [4-30](#4-30-시계열-patch-to_channel_independent_inputs-channel-independence) [4-31](#4-31-시계열-patch-revin-apply_revin과-역변환-reversible-instance-normalization) | [5-28](#5-28-시계열-patch-모델-정의-학습) [5-29](#5-29-시계열-patch-transformerencoder-patch-token용-마스크-없음) |  | [7-15](#7-15-시계열-patch-예측-되돌리기-ci--원래-배열-residual--절대값--c) [7-16](#7-16-시계열-patch-평가-baseline-시각화) |  | [9-12](#9-12-시계열-patch-fs_01-전체-코드-univariate-patch-transformer) [9-13](#9-13-시계열-patch-fs_02-전체-코드-multivariate-channel-independent-patch-transformer) [9-14](#9-14-시계열-patch-fs_03-전체-코드-ci-patch-transformer--revin) | [10-10](#10-10-시계열-patch-변형-출제-대비-patch_lenstride-비채널독립-direct-target-revin-레이어-등) | [11-9](#11-9-시계열-patch-실습-과제와-정답-코드-lab4-pdf-further-studies--노트북-직접-해보기-discussion) | [12-40](#12-40-시계열-patch-실습-소개와-자료-출처-patch-transformer-시계열-l19_fs_01-단변량-fs_02-다변량-channel-independence-fs_03-revin) [12-41](#12-41-시계열-patch-한눈에-보기-patch-transformer-3종-공통-설정) [12-42](#12-42-시계열-patch-fs1--fs2--fs3-차이-나란히-보기-side-by-side) [12-43](#12-43-시계열-patch-shape-추적표와-파라미터-수-patch-transformer) [12-44](#12-44-시계열-patch-노트북교안-결과-수치-fs1--fs2--fs3--last-value) | [13-10](#13-10-시계열-patch-자주-나는-오류와-해결-patch-transformer) |
| I-JEPA 자기지도학습 (L20) | [3-12](#3-12-i-jepa-데이터-준비-cifar-10-load-정규화-라벨-squeeze) | [4-32](#4-32-i-jepa-이미지-patch-분할-patchify-tfimageextract_patches) [4-33](#4-33-i-jepa-마스크-블록-샘플링-i-jepa-contexttarget-mask) | [5-30](#5-30-i-jepa-모델-정의-transformerblock-patchtransformerencoder-jepapredictor) | [6-12](#6-12-i-jepa-손실과-ema-latent-loss-stop_gradient-ema-target-update) [6-13](#6-13-i-jepa-사전학습-루프-gradienttape-custom-training-loop) | [7-17](#7-17-i-jepa-평가-linear-probe-random-encoder-baseline-val_accuracy-곡선) |  | [9-15](#9-15-i-jepa-전체-코드-mini-i-jepa-최종본-cifar-10-사전학습--linear-probe) | [10-11](#10-11-i-jepa-변형-출제-대비-데이터셋-mask-비율-차원-다중-target-mae-fine-tuning-sklearn-probe) | [11-10](#11-10-i-jepa-실습-과제직접-해보기-17와-정답-코드) | [12-45](#12-45-i-jepa-실습-소개와-자료-출처-자기지도학습-i-jepa-l20) [12-46](#12-46-i-jepa-한눈에-보기-i-jepa-overview-데이터-shape-손실-지표) [12-47](#12-47-i-jepa-핵심-함수-클래스-직접-구현-해설-인자-반환-shape-수식) [12-48](#12-48-i-jepa-shape-추적표-i-jepa-레이어별-입력출력-파라미터-수) [12-49](#12-49-i-jepa-노트북-결과-수치-i-jepa-출력값) | [13-11](#13-11-i-jepa-자주-나는-오류와-해결-i-jepa) |
| VLM CLIP, SigLIP, BLIP, Florence-2 (L21) | [3-13](#3-13-vlm-이미지-불러오기-모음-url-업로드-google-drive-여러-장-pil) [3-14](#3-14-vlm-clip-로드와-이미지-전처리-clipload-clip_preprocess) [3-15](#3-15-vlm-모델-로드-기본--fp16--large) |  |  |  | [7-18](#7-18-vlm-텍스트-토큰화와-임베딩-정규화-cliptokenize-encode_text-l2-norm) [7-19](#7-19-vlm-유사도와-확률-결과-정렬-출력-cosine-similarity-softmax-sorted) [7-20](#7-20-vlm-prompt-표현-비교-prompt-engineering-short--article--photo) [7-21](#7-21-vlm-siglip-로드와-추론-automodel-autoprocessor-sigmoid) [7-22](#7-22-vlm-clip-zero-shot-함수-재사용용) [7-23](#7-23-vlm-siglip-zero-shot-함수) [7-24](#7-24-vlm-프롬프트-앙상블-prompt-ensembling-clip-논문-방식) [7-25](#7-25-vlm-여러-이미지-한-번에-batch) [7-26](#7-26-vlm-캡션-함수-unconditional--conditional-caption) [7-27](#7-27-vlm-vqa-함수) [7-28](#7-28-vlm-generate-인자-정리-blip-florence-2-공통-시험-변형-단골) [7-29](#7-29-vlm-여러-이미지-배치-캡션) [7-30](#7-30-vlm-task-token과-출력-dict-형식) | [8-5](#8-5-vlm-캡션을-이미지-제목으로-표시-그래프-추가) [8-6](#8-6-vlm-bounding-box-그리기-함수-od-grounding-dense-caption-공용) [8-7](#8-7-vlm-다각형segmentation-그리기) | [9-16](#9-16-vlm-lab-1-clip--siglip-전체-코드-zero-shot-classification-최종본) [9-17](#9-17-vlm-lab-2-blip-캡션--vqa-전체-코드-blipforconditionalgeneration-blipforquestionanswering) [9-18](#9-18-vlm-lab-3-florence-2-전체-코드-caption-object-detection-phrase-grounding) | [10-12](#10-12-vlm-변형-출제-대비-1-clipsiglip-hf-clip-pipeline-cifar-10-zero-shot-정확도-다른-모델-top-k) [10-13](#10-13-vlm-변형-출제-대비-2-blip-florence-2-large-모델-fp16-itm-blip-2-ocr-검출-필터링) | [11-11](#11-11-vlm-lab-1-실습-과제직접-해보기-15와-정답-코드) [11-12](#11-12-vlm-lab-2-실습-과제직접-해보기와-정답-코드-질문-유형-비교) [11-13](#11-13-vlm-lab-3-실습-과제직접-해보기와-정답-코드-자세한-캡션-phrase-바꾸기-생각해-보기) | [12-50](#12-50-vlm-실습-소개와-자료-출처-비전-언어-모델-clipsiglip-제로샷-blip-캡션-vqa-florence-2-l21) [12-51](#12-51-vlm-한눈에-보기-l21-세-실습-비교-clip-siglip-blip-florence-2) [12-52](#12-52-vlm-numpy로-softmax-vs-sigmoid-logit-scale-효과-직접-계산) [12-53](#12-53-vlm-lab-1-shape-추적표-clip-vit-b32-siglip-base) [12-54](#12-54-vlm-florence-2-shape-정리) [12-55](#12-55-vlm-노트북-결과-수치-l21-출력-형식) | [13-12](#13-12-vlm-자주-나는-오류와-해결-huggingface-로딩-cuda-dtype-florence-후처리) |
| VAE MNIST (L22) |  | [4-34](#4-34-vae-데이터-준비와-전처리-mnist-01-스케일-채널-추가) | [5-31](#5-31-vae-모델-정의-sampling-encoder-decoder) [5-32](#5-32-vae-sampling-레이어-reparameterization-trick) | [6-14](#6-14-vae-vae-클래스-컴파일-학습-custom-train_step-fit) [6-15](#6-15-vae-vae-클래스-custom-train_step-test_step) | [7-31](#7-31-vae-평가-시각화-reconstruction-latent-scatter-generation-grid-interpolation) | [8-8](#8-8-vae-학습-곡선-reconstruction-loss-kl-loss) | [9-19](#9-19-vae-전체-코드-vae-mnist-완성본-한-번에-실행) | [10-14](#10-14-vae-변형-출제-대비-fashion-mnist-latent_dim-β-vae-conv-vae-cvae) | [11-14](#11-14-vae-직접-해보기-정답-l22-노트북-15절) | [12-56](#12-56-vae-실습-소개와-자료-출처-vae-mnist-l22) [12-57](#12-57-vae-한눈에-보기-vae-overview-입력출력-shape) [12-58](#12-58-vae-손실-수식-reconstruction-bce-kl-divergence-elbo) [12-59](#12-59-vae-shape-추적표-encoder-decoder-summary) [12-60](#12-60-vae-노트북-결과-수치-vae-결과) | [13-13](#13-13-vae-자주-나는-오류와-해결-vae) |
| GAN: DCGAN, ProGAN (L23) |  | [4-35](#4-35-gan-데이터-준비와-전처리--1-1-스케일-tfdata-파이프라인) | [5-33](#5-33-gan-모델-정의-generator-discriminator) [5-34](#5-34-gan-progan-모델-불러오기-tensorflow-hub-hubkeraslayer) | [6-16](#6-16-gan-손실-옵티마이저-train_step-alternating-training) [6-17](#6-17-gan-학습-루프-epoch-루프-fixed_noise로-진행-관찰) [6-18](#6-18-gan-train_step-구조-gradienttape-두-개) | [7-32](#7-32-gan-평가-시각화-loss-곡선-새-이미지-latent-interpolation) [7-33](#7-33-gan-생성-표시-헬퍼-노트북에는-없음-변형-문제에서-반복을-줄임) |  | [9-20](#9-20-gan-dcgan-전체-코드-mnist-한-번에-실행) [9-21](#9-21-gan-progan-전체-코드-한-번에-실행) | [10-15](#10-15-gan-dcgan-변형-출제-대비-fashion-mnist-cifar-10-latent_dim-label-smoothing-keras-model-gan-cgan-latent-arithmetic) [10-16](#10-16-gan-progan-변형-출제-대비-hubload-재현-가능한-seed-slerp-latent-arithmetic-저장) | [11-15](#11-15-gan-dcgan-직접-해보기-정답-l23_01-노트북-12절) [11-16](#11-16-gan-progan-직접-해보기-정답-l23_02-노트북-6절) | [12-61](#12-61-gan-실습-소개와-자료-출처-gan-dcgan-mnist-progan-사전학습-모델-l23) [12-62](#12-62-gan-dcgan-한눈에-보기-dcgan-overview-입력출력-shape) [12-63](#12-63-gan-gan-손실-수식-minimax-non-saturating) [12-64](#12-64-gan-conv2dtranspose--conv2d-출력-크기-계산) [12-65](#12-65-gan-dcgan-shape-추적표-generator-discriminator-summary) [12-66](#12-66-gan-dcgan-노트북-결과-수치) [12-67](#12-67-gan-progan-한눈에-보기-pretrained-progan-tensorflow-hub) [12-68](#12-68-gan-shape-추적표-progan) [12-69](#12-69-gan-노트북-결과-수치-progan) | [13-14](#13-14-gan-자주-나는-오류와-해결-dcgan-progan) |
| VQ-VAE 이미지 토큰 (L24) | [3-16](#3-16-vq-vae-데이터-준비-fashion-mnist-expand_dims-class_names) |  | [5-35](#5-35-vq-vae-encoder--decoder-정의-conv2d-stride-2-conv2dtranspose) [5-36](#5-36-vq-vae-vector-quantizer-codebook-nearest-neighbor-vq-손실-straight-through) [5-37](#5-37-vq-vae-핵심-함수-클래스-정리-인자-반환-shape) | [6-19](#6-19-vq-vae-vq-vae-연결-컴파일-학습-학습-곡선-functional-model-add_loss-fit) | [7-34](#7-34-vq-vae-복원과-image-token-추출-reconstruction-get_code_indices-token-map-출력) [7-35](#7-35-vq-vae-codebook-사용량-codebook-usage-bincount-perplexity) [7-36](#7-36-vq-vae-image-tokens-playground-decode_token_maps-token-edit-remix-random-tokens-sequence) |  | [9-22](#9-22-vq-vae-전체-코드-vq-vae-image-tokens-playground-최종본) | [10-17](#10-17-vq-vae-변형-출제-대비-codebook-크기-차원-β-mnist-cifar-10-token-해상도-codebook-시각화-transformer-prior) | [11-17](#11-17-vq-vae-실습-과제직접-해보기-110와-정답-코드) | [12-70](#12-70-vq-vae-실습-소개와-자료-출처-vq-vae-이미지-토큰-l24) [12-71](#12-71-vq-vae-한눈에-보기-vq-vae-overview-데이터-shape-손실) [12-72](#12-72-vq-vae-shape-추적표-vq-vae-레이어별-입력출력-파라미터-수) [12-73](#12-73-vq-vae-노트북-결과-수치-vq-vae-출력값) [12-74](#12-74-vq-vae-vq-vae--vqgan--dall-e-연결-정리-노트북-17절-20절) | [13-15](#13-15-vq-vae-자주-나는-오류와-해결-vq-vae) |

**Colab 단축키**

| 동작 | 단축키 |
|---|---|
| 셀 실행 후 다음 셀로 | `Shift + Enter` |
| 아래에 코드 셀 추가 | `Ctrl + M`, `B` |
| 셀 삭제 | `Ctrl + M`, `D` |
| 선택 줄 주석 처리/해제 | `Ctrl + /` |
| 실행 중단 | `Ctrl + M`, `I` |
| 함수 도움말 | 함수 이름 뒤에 `?` 실행 (예: `layers.MultiHeadAttention?`) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

## 목차

- **[1. 중간고사 기출 형식과 정답 (실제 문제, 92점 답안 수정본)](#1-중간고사-기출-형식과-정답-실제-문제-92점-답안-수정본)**
  - [1-1. 92점 답안에서 고칠 점 (감점 포인트, validation_data, y 스케일링)](#1-1-92점-답안에서-고칠-점-감점-포인트-validation_data-y-스케일링)
  - [1-2. 이진 분류 정답 템플릿 (Q1 breast cancer 수정본, binary classification)](#1-2-이진-분류-정답-템플릿-q1-breast-cancer-수정본-binary-classification)
  - [1-3. 회귀 정답 템플릿 (Q2 concrete 수정본, regression, 원래 단위 MAE)](#1-3-회귀-정답-템플릿-q2-concrete-수정본-regression-원래-단위-mae)
  - [1-4. 다중 분류 템플릿 (softmax, sparse_categorical_crossentropy)](#1-4-다중-분류-템플릿-softmax-sparse_categorical_crossentropy)
- **[2. 시작 세팅 (GPU, import, 시드, 설치, 저장)](#2-시작-세팅-gpu-import-시드-설치-저장)**
  - [2-1. 기말 import 한 번에 (Keras 3, tensorflow.keras, layers 전부)](#2-1-기말-import-한-번에-keras-3-tensorflowkeras-layers-전부)
  - [2-2. Colab 런타임을 GPU로 바꾸기 (GPU, T4, 런타임 유형)](#2-2-colab-런타임을-gpu로-바꾸기-gpu-t4-런타임-유형)
  - [2-3. 기본 import 세트 (Keras / TensorFlow 실습 공통)](#2-3-기본-import-세트-keras--tensorflow-실습-공통)
  - [2-4. 재현성을 위한 시드 고정 (seed, set_random_seed)](#2-4-재현성을-위한-시드-고정-seed-set_random_seed)
  - [2-5. HuggingFace transformers 설치, 확인 (CLIP, SigLIP, BLIP, Florence-2, ViT)](#2-5-huggingface-transformers-설치-확인-clip-siglip-blip-florence-2-vit)
  - [2-6. 모델 저장, 불러오기 (.keras, save, load_model, custom_objects)](#2-6-모델-저장-불러오기-keras-save-load_model-custom_objects)
  - [2-7. [ViT 전이학습] 설치와 Keras 설정 (pip, TF_USE_LEGACY_KERAS, 런타임 재시작)](#2-7-vit-전이학습-설치와-keras-설정-pip-tf_use_legacy_keras-런타임-재시작)
  - [2-8. [VLM] 설치와 import (pip install CLIP, transformers)](#2-8-vlm-설치와-import-pip-install-clip-transformers)
  - [2-9. [VAE] 환경 설정 (import, seed)](#2-9-vae-환경-설정-import-seed)
  - [2-10. [GAN] 환경 설정](#2-10-gan-환경-설정)
- **[3. 데이터 불러오기](#3-데이터-불러오기)**
  - [3-0. 범용 데이터 불러오기 (Google Drive 마운트, CSV, Excel, 이미지 폴더, zip, npy, 업로드, X y 나누기)](#3-0-범용-데이터-불러오기-google-drive-마운트-csv-excel-이미지-폴더-zip-npy-업로드-x-y-나누기)
  - [3-1. Keras 내장 데이터셋 불러오기 (mnist, fashion_mnist, cifar10, cifar100, imdb, reuters)](#3-1-keras-내장-데이터셋-불러오기-mnist-fashion_mnist-cifar10-cifar100-imdb-reuters)
  - [3-2. CSV 불러오기 (수업 GitHub URL, Google Drive, 업로드)](#3-2-csv-불러오기-수업-github-url-google-drive-업로드)
  - [3-3. 수업 데이터 URL (ETTh1, IRB2400 등)](#3-3-수업-데이터-url-etth1-irb2400-등)
  - [3-4. [CNN] 데이터 준비 (MNIST load_data, 픽셀 값 확인, imshow)](#3-4-cnn-데이터-준비-mnist-load_data-픽셀-값-확인-imshow)
  - [3-5. [CIFAR-10 TensorBoard] 데이터 준비 (cifar10.load_data, class_names, 2x5 샘플 시각화)](#3-5-cifar-10-tensorboard-데이터-준비-cifar10load_data-class_names-2x5-샘플-시각화)
  - [3-6. [LSTM 텍스트] 데이터 준비 (imdb.load_data, num_words)](#3-6-lstm-텍스트-데이터-준비-imdbload_data-num_words)
  - [3-7. [ViT 전이학습] 데이터 준비 (load_dataset cifar10, select, 라벨 이름)](#3-7-vit-전이학습-데이터-준비-load_dataset-cifar10-select-라벨-이름)
  - [3-8. [IK Transformer] 데이터 준비 (Drive 마운트 / URL, 입력과 목표 열)](#3-8-ik-transformer-데이터-준비-drive-마운트--url-입력과-목표-열)
  - [3-9. [시계열 Decoder] 데이터 준비 (ETTh1 로드, OT 열)](#3-9-시계열-decoder-데이터-준비-etth1-로드-ot-열)
  - [3-10. [시계열 Enc-Dec] 데이터 준비 (target OT와 보조변수 6개 분리)](#3-10-시계열-enc-dec-데이터-준비-target-ot와-보조변수-6개-분리)
  - [3-11. [시계열 Patch] 데이터 준비, chronological split, 스케일링](#3-11-시계열-patch-데이터-준비-chronological-split-스케일링)
  - [3-12. [I-JEPA] 데이터 준비 (CIFAR-10 load, 정규화, 라벨 squeeze)](#3-12-i-jepa-데이터-준비-cifar-10-load-정규화-라벨-squeeze)
  - [3-13. [VLM] 이미지 불러오기 모음 (URL, 업로드, Google Drive, 여러 장, PIL)](#3-13-vlm-이미지-불러오기-모음-url-업로드-google-drive-여러-장-pil)
  - [3-14. [VLM] CLIP 로드와 이미지 전처리 (clip.load, clip_preprocess)](#3-14-vlm-clip-로드와-이미지-전처리-clipload-clip_preprocess)
  - [3-15. [VLM] 모델 로드 (기본 / fp16 / large)](#3-15-vlm-모델-로드-기본--fp16--large)
  - [3-16. [VQ-VAE] 데이터 준비 (Fashion-MNIST, expand_dims, class_names)](#3-16-vq-vae-데이터-준비-fashion-mnist-expand_dims-class_names)
- **[4. 전처리 (분할, 스케일링, 원핫, 패딩, 윈도우, patch)](#4-전처리-분할-스케일링-원핫-패딩-윈도우-patch)**
  - [4-1. 랜덤 6:2:2 분할 (train_test_split 두 번, 표/이미지/텍스트)](#4-1-랜덤-622-분할-train_test_split-두-번-표이미지텍스트)
  - [4-2. 시간 순서 분할 (시계열, chronological split, shuffle 금지)](#4-2-시간-순서-분할-시계열-chronological-split-shuffle-금지)
  - [4-3. validation_data vs validation_split (중간고사 감점 포인트)](#4-3-validation_data-vs-validation_split-중간고사-감점-포인트)
  - [4-4. 스케일링 규칙 (StandardScaler, MinMaxScaler, 이미지 /255)](#4-4-스케일링-규칙-standardscaler-minmaxscaler-이미지-255)
  - [4-5. [CNN] 전처리 (스케일링 /255, 원핫 to_categorical, reshape flatten / channel)](#4-5-cnn-전처리-스케일링-255-원핫-to_categorical-reshape-flatten--channel)
  - [4-6. [CIFAR-10 TensorBoard] 전처리 (스케일링 /255, to_categorical, 라벨 덮어쓰기)](#4-6-cifar-10-tensorboard-전처리-스케일링-255-to_categorical-라벨-덮어쓰기)
  - [4-7. [LSTM 텍스트] ID → 단어로 되돌리기 (get_word_index, decode)](#4-7-lstm-텍스트-id--단어로-되돌리기-get_word_index-decode)
  - [4-8. [LSTM 텍스트] 전처리 (pad_sequences 옵션 정리)](#4-8-lstm-텍스트-전처리-pad_sequences-옵션-정리)
  - [4-9. [Transformer 텍스트] 데이터 준비, 전처리 (IMDB / Reuters pad_sequences)](#4-9-transformer-텍스트-데이터-준비-전처리-imdb--reuters-pad_sequences)
  - [4-10. [ViT 전이학습] 전처리 (ViTImageProcessor, map, to_tf_dataset)](#4-10-vit-전이학습-전처리-vitimageprocessor-map-to_tf_dataset)
  - [4-11. [ViT 전이학습] transform(example) (processor를 샘플마다 적용)](#4-11-vit-전이학습-transformexample-processor를-샘플마다-적용)
  - [4-12. [ViT 전이학습] to_tf_dataset(data) (dict 입력 + 정수 라벨)](#4-12-vit-전이학습-to_tf_datasetdata-dict-입력--정수-라벨)
  - [4-13. [IK Transformer] 전처리 (시간 순서 분할, train에만 fit한 StandardScaler)](#4-13-ik-transformer-전처리-시간-순서-분할-train에만-fit한-standardscaler)
  - [4-14. [IK Transformer] 슬라이딩 윈도우 (create_sequences, TIME_STEPS=30)](#4-14-ik-transformer-슬라이딩-윈도우-create_sequences-time_steps30)
  - [4-15. [IK Transformer] create_sequences(X, Y, time_steps) (many-to-one 윈도우)](#4-15-ik-transformer-create_sequencesx-y-time_steps-many-to-one-윈도우)
  - [4-16. [시계열 Decoder] Look-back window와 horizon (lookback 96, prediction length 24)](#4-16-시계열-decoder-look-back-window와-horizon-lookback-96-prediction-length-24)
  - [4-17. [시계열 Decoder] Chronological split (시간 순서 분할)과 split별 윈도우](#4-17-시계열-decoder-chronological-split-시간-순서-분할과-split별-윈도우)
  - [4-18. [시계열 Decoder] Teacher forcing 입력 구성 (decoder input, shifted target)](#4-18-시계열-decoder-teacher-forcing-입력-구성-decoder-input-shifted-target)
  - [4-19. [시계열 Decoder] 전처리 (chronological split 70/15/15 + train에만 StandardScaler fit)](#4-19-시계열-decoder-전처리-chronological-split-701515--train에만-standardscaler-fit)
  - [4-20. [시계열 Decoder] Teacher forcing 윈도우 (create_decoder_sequences)](#4-20-시계열-decoder-teacher-forcing-윈도우-create_decoder_sequences)
  - [4-21. [시계열 Decoder] (Residual만) residual target 만들기](#4-21-시계열-decoder-residual만-residual-target-만들기)
  - [4-22. [시계열 Enc-Dec] 전처리 (chronological split + scaler 2개)](#4-22-시계열-enc-dec-전처리-chronological-split--scaler-2개)
  - [4-23. [시계열 Enc-Dec] 윈도우 생성 (create_sequences: X_enc, X_dec, Y, Y_res)](#4-23-시계열-enc-dec-윈도우-생성-create_sequences-x_enc-x_dec-y-y_res)
  - [4-24. [시계열 Patch] 윈도우 + residual target (create_windows)](#4-24-시계열-patch-윈도우--residual-target-create_windows)
  - [4-25. [시계열 Patch] Patching (create_patches / create_multivariate_patches)](#4-25-시계열-patch-patching-create_patches--create_multivariate_patches)
  - [4-26. [시계열 Patch] Channel Independence 변환 (to_channel_independent_inputs)](#4-26-시계열-patch-channel-independence-변환-to_channel_independent_inputs)
  - [4-27. [시계열 Patch] RevIN 정규화 (apply_revin)](#4-27-시계열-patch-revin-정규화-apply_revin)
  - [4-28. [시계열 Patch] create_patches (단변량 patch)](#4-28-시계열-patch-create_patches-단변량-patch)
  - [4-29. [시계열 Patch] create_multivariate_patches (채널별 patch)](#4-29-시계열-patch-create_multivariate_patches-채널별-patch)
  - [4-30. [시계열 Patch] to_channel_independent_inputs (Channel Independence)](#4-30-시계열-patch-to_channel_independent_inputs-channel-independence)
  - [4-31. [시계열 Patch] RevIN (apply_revin과 역변환, Reversible Instance Normalization)](#4-31-시계열-patch-revin-apply_revin과-역변환-reversible-instance-normalization)
  - [4-32. [I-JEPA] 이미지 patch 분할 (patchify, tf.image.extract_patches)](#4-32-i-jepa-이미지-patch-분할-patchify-tfimageextract_patches)
  - [4-33. [I-JEPA] 마스크 블록 샘플링 (I-JEPA context/target mask)](#4-33-i-jepa-마스크-블록-샘플링-i-jepa-contexttarget-mask)
  - [4-34. [VAE] 데이터 준비와 전처리 (MNIST [0,1] 스케일, 채널 추가)](#4-34-vae-데이터-준비와-전처리-mnist-01-스케일-채널-추가)
  - [4-35. [GAN] 데이터 준비와 전처리 ([-1, 1] 스케일, tf.data 파이프라인)](#4-35-gan-데이터-준비와-전처리--1-1-스케일-tfdata-파이프라인)
- **[5. 모델 만들기 (출력층, CNN, RNN, Transformer, 생성 모델, 사전학습 모델)](#5-모델-만들기-출력층-cnn-rnn-transformer-생성-모델-사전학습-모델)**
  - [5-1. 출력층, 손실, 라벨 짝 표 (sigmoid, softmax, sparse, mse)](#5-1-출력층-손실-라벨-짝-표-sigmoid-softmax-sparse-mse)
  - [5-2. [CNN] 모델 정의: FC baseline (Dense 784→512→10)](#5-2-cnn-모델-정의-fc-baseline-dense-78451210)
  - [5-3. [CNN] 모델 정의: Basic CNN (Conv2D, BatchNormalization, ReLU, MaxPooling2D)](#5-3-cnn-모델-정의-basic-cnn-conv2d-batchnormalization-relu-maxpooling2d)
  - [5-4. [CNN] 모델 정의: Deeper CNN (padding same, use_bias False, 3 conv + 2 pool)](#5-4-cnn-모델-정의-deeper-cnn-padding-same-use_bias-false-3-conv--2-pool)
  - [5-5. [CNN] 핵심 블록 직접 구현 (Conv-BN-ReLU, Residual block, Inception module, helper functions)](#5-5-cnn-핵심-블록-직접-구현-conv-bn-relu-residual-block-inception-module-helper-functions)
  - [5-6. [CNN] 전이학습 단계별 코드 (tf.data resize, GlobalAveragePooling2D, 동결 freeze, 미세조정 fine-tuning)](#5-6-cnn-전이학습-단계별-코드-tfdata-resize-globalaveragepooling2d-동결-freeze-미세조정-fine-tuning)
  - [5-7. [CIFAR-10 TensorBoard] 모델 정의 (Conv-BN-ReLU ×2 블록, Dropout 0.25 / 0.5)](#5-7-cifar-10-tensorboard-모델-정의-conv-bn-relu-2-블록-dropout-025--05)
  - [5-8. [LSTM 텍스트] 모델 정의 (Embedding + LSTM + Dense)](#5-8-lstm-텍스트-모델-정의-embedding--lstm--dense)
  - [5-9. [LSTM 텍스트] Embedding = 원핫 × E = 행 조회 (Embedding lookup, TextVectorization)](#5-9-lstm-텍스트-embedding--원핫--e--행-조회-embedding-lookup-textvectorization)
  - [5-10. [Transformer 텍스트] 모델 정의 (TokenAndPositionEmbedding → TransformerEncoder → MaskedGlobalMaxPooling1D)](#5-10-transformer-텍스트-모델-정의-tokenandpositionembedding--transformerencoder--maskedglobalmaxpooling1d)
  - [5-11. [Transformer 텍스트] TokenAndPositionEmbedding (토큰 + 학습형 위치 임베딩, compute_mask)](#5-11-transformer-텍스트-tokenandpositionembedding-토큰--학습형-위치-임베딩-compute_mask)
  - [5-12. [Transformer 텍스트] TransformerEncoder (MHSA + FFN, Post-LN, attention_mask)](#5-12-transformer-텍스트-transformerencoder-mhsa--ffn-post-ln-attention_mask)
  - [5-13. [Transformer 텍스트] MaskedGlobalMaxPooling1D (PAD를 −1e9로 바꾼 뒤 최대값)](#5-13-transformer-텍스트-maskedglobalmaxpooling1d-pad를-1e9로-바꾼-뒤-최대값)
  - [5-14. [ViT 전이학습] 모델 정의 (from_pretrained, num_labels, ignore_mismatched_sizes)](#5-14-vit-전이학습-모델-정의-from_pretrained-num_labels-ignore_mismatched_sizes)
  - [5-15. [ViT 전이학습] ViT 내부 (patch embedding, CLS, position, encoder) 와 Keras로 직접 구현](#5-15-vit-전이학습-vit-내부-patch-embedding-cls-position-encoder-와-keras로-직접-구현)
  - [5-16. [IK Transformer] 모델 정의 (Dense projection → PE → Encoder×2 → last token → head)](#5-16-ik-transformer-모델-정의-dense-projection--pe--encoder2--last-token--head)
  - [5-17. [IK Transformer] SinusoidalPositionalEncoding(max_len, embed_dim)](#5-17-ik-transformer-sinusoidalpositionalencodingmax_len-embed_dim)
  - [5-18. [IK Transformer] TransformerEncoder (IK 버전, mask 없음)](#5-18-ik-transformer-transformerencoder-ik-버전-mask-없음)
  - [5-19. [IK Transformer] 마지막 토큰 꺼내기 (Lambda x[:, -1, :])](#5-19-ik-transformer-마지막-토큰-꺼내기-lambda-x--1-)
  - [5-20. [시계열 Decoder] Causal mask (use_causal_mask=True, 하삼각 마스크)](#5-20-시계열-decoder-causal-mask-use_causal_masktrue-하삼각-마스크)
  - [5-21. [시계열 Decoder] 모델 정의 (projection → learned PE → DecoderBlock × 2 → Dense(1) → 마지막 24)](#5-21-시계열-decoder-모델-정의-projection--learned-pe--decoderblock--2--dense1--마지막-24)
  - [5-22. [시계열 Decoder] LearnedPositionalEmbedding (학습되는 위치 임베딩)](#5-22-시계열-decoder-learnedpositionalembedding-학습되는-위치-임베딩)
  - [5-23. [시계열 Decoder] DecoderBlock (causal self-attention + FFN, Post-LN)](#5-23-시계열-decoder-decoderblock-causal-self-attention--ffn-post-ln)
  - [5-24. [시계열 Decoder] causal mask를 직접 만들어 넘기기 (attention_mask, tril)](#5-24-시계열-decoder-causal-mask를-직접-만들어-넘기기-attention_mask-tril)
  - [5-25. [시계열 Enc-Dec] 모델 정의 (Encoder 스택 + Decoder 스택 + residual head)](#5-25-시계열-enc-dec-모델-정의-encoder-스택--decoder-스택--residual-head)
  - [5-26. [시계열 Enc-Dec] EncoderBlock (마스크 없는 self-attention + FFN)](#5-26-시계열-enc-dec-encoderblock-마스크-없는-self-attention--ffn)
  - [5-27. [시계열 Enc-Dec] DecoderBlock (causal self-attention → cross-attention → FFN, LayerNorm 3개)](#5-27-시계열-enc-dec-decoderblock-causal-self-attention--cross-attention--ffn-layernorm-3개)
  - [5-28. [시계열 Patch] 모델 정의, 학습](#5-28-시계열-patch-모델-정의-학습)
  - [5-29. [시계열 Patch] TransformerEncoder (patch token용, 마스크 없음)](#5-29-시계열-patch-transformerencoder-patch-token용-마스크-없음)
  - [5-30. [I-JEPA] 모델 정의 (TransformerBlock, PatchTransformerEncoder, JEPAPredictor)](#5-30-i-jepa-모델-정의-transformerblock-patchtransformerencoder-jepapredictor)
  - [5-31. [VAE] 모델 정의 (Sampling, Encoder, Decoder)](#5-31-vae-모델-정의-sampling-encoder-decoder)
  - [5-32. [VAE] Sampling 레이어 (reparameterization trick)](#5-32-vae-sampling-레이어-reparameterization-trick)
  - [5-33. [GAN] 모델 정의 (Generator, Discriminator)](#5-33-gan-모델-정의-generator-discriminator)
  - [5-34. [GAN] ProGAN 모델 불러오기 (TensorFlow Hub, hub.KerasLayer)](#5-34-gan-progan-모델-불러오기-tensorflow-hub-hubkeraslayer)
  - [5-35. [VQ-VAE] Encoder / Decoder 정의 (Conv2D stride 2, Conv2DTranspose)](#5-35-vq-vae-encoder--decoder-정의-conv2d-stride-2-conv2dtranspose)
  - [5-36. [VQ-VAE] Vector Quantizer (codebook, nearest neighbor, VQ 손실, straight-through)](#5-36-vq-vae-vector-quantizer-codebook-nearest-neighbor-vq-손실-straight-through)
  - [5-37. [VQ-VAE] 핵심 함수, 클래스 정리 (인자, 반환 shape)](#5-37-vq-vae-핵심-함수-클래스-정리-인자-반환-shape)
- **[6. 컴파일, 학습 (콜백, TensorBoard, custom train_step)](#6-컴파일-학습-콜백-tensorboard-custom-train_step)**
  - [6-1. [CNN] 컴파일, 학습 (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, validation_split)](#6-1-cnn-컴파일-학습-earlystopping-modelcheckpoint-reducelronplateau-validation_split)
  - [6-2. [CIFAR-10 TensorBoard] TensorBoard 콜백 (log_dir timestamp, histogram_freq, EarlyStopping, ModelCheckpoint)](#6-2-cifar-10-tensorboard-tensorboard-콜백-log_dir-timestamp-histogram_freq-earlystopping-modelcheckpoint)
  - [6-3. [CIFAR-10 TensorBoard] 학습, 평가 (fit with callbacks, evaluate)](#6-3-cifar-10-tensorboard-학습-평가-fit-with-callbacks-evaluate)
  - [6-4. [CIFAR-10 TensorBoard] TensorBoard 실행과 탭 읽기 (%load_ext tensorboard, Scalars, Graphs, Histograms, Time Series)](#6-4-cifar-10-tensorboard-tensorboard-실행과-탭-읽기-load_ext-tensorboard-scalars-graphs-histograms-time-series)
  - [6-5. [CIFAR-10 TensorBoard] 핵심 함수 직접 구현 (run 이름 붙이기, 여러 run 비교, tf.summary, 로그 파일 읽기)](#6-5-cifar-10-tensorboard-핵심-함수-직접-구현-run-이름-붙이기-여러-run-비교-tfsummary-로그-파일-읽기)
  - [6-6. [LSTM 텍스트] 컴파일, 학습 (compile, EarlyStopping, fit)](#6-6-lstm-텍스트-컴파일-학습-compile-earlystopping-fit)
  - [6-7. [Transformer 텍스트] 컴파일, 학습 (binary vs sparse categorical)](#6-7-transformer-텍스트-컴파일-학습-binary-vs-sparse-categorical)
  - [6-8. [ViT 전이학습] 컴파일, 학습 (from_logits=True, lr 5e-5)](#6-8-vit-전이학습-컴파일-학습-from_logitstrue-lr-5e-5)
  - [6-9. [IK Transformer] 컴파일, 학습 (mse, Adam 1e-4, patience 10)](#6-9-ik-transformer-컴파일-학습-mse-adam-1e-4-patience-10)
  - [6-10. [시계열 Decoder] 컴파일, 학습 (teacher forcing, EarlyStopping)](#6-10-시계열-decoder-컴파일-학습-teacher-forcing-earlystopping)
  - [6-11. [시계열 Enc-Dec] 컴파일, 학습 (입력 리스트 [X_enc, X_dec])](#6-11-시계열-enc-dec-컴파일-학습-입력-리스트-x_enc-x_dec)
  - [6-12. [I-JEPA] 손실과 EMA (latent loss, stop_gradient, EMA target update)](#6-12-i-jepa-손실과-ema-latent-loss-stop_gradient-ema-target-update)
  - [6-13. [I-JEPA] 사전학습 루프 (GradientTape, custom training loop)](#6-13-i-jepa-사전학습-루프-gradienttape-custom-training-loop)
  - [6-14. [VAE] VAE 클래스, 컴파일, 학습 (custom train_step, fit)](#6-14-vae-vae-클래스-컴파일-학습-custom-train_step-fit)
  - [6-15. [VAE] VAE 클래스 (custom train_step, test_step)](#6-15-vae-vae-클래스-custom-train_step-test_step)
  - [6-16. [GAN] 손실, 옵티마이저, train_step (alternating training)](#6-16-gan-손실-옵티마이저-train_step-alternating-training)
  - [6-17. [GAN] 학습 루프 (epoch 루프, fixed_noise로 진행 관찰)](#6-17-gan-학습-루프-epoch-루프-fixed_noise로-진행-관찰)
  - [6-18. [GAN] train_step 구조 (GradientTape 두 개)](#6-18-gan-train_step-구조-gradienttape-두-개)
  - [6-19. [VQ-VAE] VQ-VAE 연결, 컴파일, 학습, 학습 곡선 (functional model, add_loss, fit)](#6-19-vq-vae-vq-vae-연결-컴파일-학습-학습-곡선-functional-model-add_loss-fit)
- **[7. 평가, 예측, 추론](#7-평가-예측-추론)**
  - [7-1. [CNN] 평가, 학습곡선 (evaluate, learning curve, accuracy curve)](#7-1-cnn-평가-학습곡선-evaluate-learning-curve-accuracy-curve)
  - [7-2. [CNN] 오분류 샘플 확인 (error analysis, incorrect predictions, 4x5 grid)](#7-2-cnn-오분류-샘플-확인-error-analysis-incorrect-predictions-4x5-grid)
  - [7-3. [LSTM 텍스트] 평가, 시각화, 단일 예측 (evaluate, learning curve, predict)](#7-3-lstm-텍스트-평가-시각화-단일-예측-evaluate-learning-curve-predict)
  - [7-4. [Transformer 텍스트] 평가, 시각화 (evaluate, 두 학습곡선 나란히, 예측)](#7-4-transformer-텍스트-평가-시각화-evaluate-두-학습곡선-나란히-예측)
  - [7-5. [ViT 전이학습] 평가, 시각화, 예측 이미지 (evaluate, logits → argmax)](#7-5-vit-전이학습-평가-시각화-예측-이미지-evaluate-logits--argmax)
  - [7-6. [IK Transformer] 평가, 시각화 (inverse_transform, 관절별 MAE, 6개 관절 그래프)](#7-6-ik-transformer-평가-시각화-inverse_transform-관절별-mae-6개-관절-그래프)
  - [7-7. [시계열 Decoder] 자기회귀 추론 (autoregressive inference)과 exposure bias](#7-7-시계열-decoder-자기회귀-추론-autoregressive-inference과-exposure-bias)
  - [7-8. [시계열 Decoder] 자기회귀 추론 (autoregressive inference, 24 step 반복)](#7-8-시계열-decoder-자기회귀-추론-autoregressive-inference-24-step-반복)
  - [7-9. [시계열 Decoder] 평가 (표준화 단위 + °C, Last-Value baseline)](#7-9-시계열-decoder-평가-표준화-단위--c-last-value-baseline)
  - [7-10. [시계열 Decoder] autoregressive_forecast_batch (Direct, tf.function 버전)](#7-10-시계열-decoder-autoregressive_forecast_batch-direct-tffunction-버전)
  - [7-11. [시계열 Decoder] autoregressive_residual_forecast_batch (Residual, NumPy 버전)](#7-11-시계열-decoder-autoregressive_residual_forecast_batch-residual-numpy-버전)
  - [7-12. [시계열 Enc-Dec] 추론용 모델 분리 (encoder_model, decoder_model)](#7-12-시계열-enc-dec-추론용-모델-분리-encoder_model-decoder_model)
  - [7-13. [시계열 Enc-Dec] 자기회귀 추론과 평가, baseline](#7-13-시계열-enc-dec-자기회귀-추론과-평가-baseline)
  - [7-14. [시계열 Enc-Dec] 추론 함수 autoregressive_forecast_batch (encoder 1번 + decoder 24번)](#7-14-시계열-enc-dec-추론-함수-autoregressive_forecast_batch-encoder-1번--decoder-24번)
  - [7-15. [시계열 Patch] 예측 되돌리기 (CI → 원래 배열, residual → 절대값 → °C)](#7-15-시계열-patch-예측-되돌리기-ci--원래-배열-residual--절대값--c)
  - [7-16. [시계열 Patch] 평가, baseline, 시각화](#7-16-시계열-patch-평가-baseline-시각화)
  - [7-17. [I-JEPA] 평가 (Linear Probe, Random encoder baseline, val_accuracy 곡선)](#7-17-i-jepa-평가-linear-probe-random-encoder-baseline-val_accuracy-곡선)
  - [7-18. [VLM] 텍스트 토큰화와 임베딩, 정규화 (clip.tokenize, encode_text, L2 norm)](#7-18-vlm-텍스트-토큰화와-임베딩-정규화-cliptokenize-encode_text-l2-norm)
  - [7-19. [VLM] 유사도와 확률, 결과 정렬 출력 (cosine similarity, softmax, sorted)](#7-19-vlm-유사도와-확률-결과-정렬-출력-cosine-similarity-softmax-sorted)
  - [7-20. [VLM] Prompt 표현 비교 (prompt engineering: short / article / photo)](#7-20-vlm-prompt-표현-비교-prompt-engineering-short--article--photo)
  - [7-21. [VLM] SigLIP 로드와 추론 (AutoModel, AutoProcessor, sigmoid)](#7-21-vlm-siglip-로드와-추론-automodel-autoprocessor-sigmoid)
  - [7-22. [VLM] CLIP zero-shot 함수 (재사용용)](#7-22-vlm-clip-zero-shot-함수-재사용용)
  - [7-23. [VLM] SigLIP zero-shot 함수](#7-23-vlm-siglip-zero-shot-함수)
  - [7-24. [VLM] 프롬프트 앙상블 (prompt ensembling, CLIP 논문 방식)](#7-24-vlm-프롬프트-앙상블-prompt-ensembling-clip-논문-방식)
  - [7-25. [VLM] 여러 이미지 한 번에 (batch)](#7-25-vlm-여러-이미지-한-번에-batch)
  - [7-26. [VLM] 캡션 함수 (unconditional / conditional caption)](#7-26-vlm-캡션-함수-unconditional--conditional-caption)
  - [7-27. [VLM] VQA 함수](#7-27-vlm-vqa-함수)
  - [7-28. [VLM] `generate()` 인자 정리 (BLIP, Florence-2 공통, 시험 변형 단골)](#7-28-vlm-generate-인자-정리-blip-florence-2-공통-시험-변형-단골)
  - [7-29. [VLM] 여러 이미지 배치 캡션](#7-29-vlm-여러-이미지-배치-캡션)
  - [7-30. [VLM] task token과 출력 dict 형식](#7-30-vlm-task-token과-출력-dict-형식)
  - [7-31. [VAE] 평가, 시각화 (reconstruction, latent scatter, generation, grid, interpolation)](#7-31-vae-평가-시각화-reconstruction-latent-scatter-generation-grid-interpolation)
  - [7-32. [GAN] 평가, 시각화 (loss 곡선, 새 이미지, latent interpolation)](#7-32-gan-평가-시각화-loss-곡선-새-이미지-latent-interpolation)
  - [7-33. [GAN] 생성, 표시 헬퍼 (노트북에는 없음, 변형 문제에서 반복을 줄임)](#7-33-gan-생성-표시-헬퍼-노트북에는-없음-변형-문제에서-반복을-줄임)
  - [7-34. [VQ-VAE] 복원과 image token 추출 (reconstruction, get_code_indices, token map 출력)](#7-34-vq-vae-복원과-image-token-추출-reconstruction-get_code_indices-token-map-출력)
  - [7-35. [VQ-VAE] codebook 사용량 (codebook usage, bincount, perplexity)](#7-35-vq-vae-codebook-사용량-codebook-usage-bincount-perplexity)
  - [7-36. [VQ-VAE] Image Tokens Playground (decode_token_maps, token edit, remix, random tokens, sequence)](#7-36-vq-vae-image-tokens-playground-decode_token_maps-token-edit-remix-random-tokens-sequence)
- **[8. 시각화 (학습곡선, 예측 그래프, 생성 이미지)](#8-시각화-학습곡선-예측-그래프-생성-이미지)**
  - [8-1. 학습 곡선 그리기 (history, loss, val_loss, accuracy)](#8-1-학습-곡선-그리기-history-loss-val_loss-accuracy)
  - [8-2. [시계열 Decoder] 시각화 (과거 96 + 정답 24 + 예측 24)](#8-2-시계열-decoder-시각화-과거-96--정답-24--예측-24)
  - [8-3. [시계열 Enc-Dec] 세 모델 비교 표 + 그래프 (Enc-Dec / Dec-only / Last Value)](#8-3-시계열-enc-dec-세-모델-비교-표--그래프-enc-dec--dec-only--last-value)
  - [8-4. [시계열 Enc-Dec] Cross-attention 가중치 꺼내 보기 (return_attention_scores)](#8-4-시계열-enc-dec-cross-attention-가중치-꺼내-보기-return_attention_scores)
  - [8-5. [VLM] 캡션을 이미지 제목으로 표시 (그래프 추가)](#8-5-vlm-캡션을-이미지-제목으로-표시-그래프-추가)
  - [8-6. [VLM] bounding box 그리기 함수 (OD, grounding, dense caption 공용)](#8-6-vlm-bounding-box-그리기-함수-od-grounding-dense-caption-공용)
  - [8-7. [VLM] 다각형(segmentation) 그리기](#8-7-vlm-다각형segmentation-그리기)
  - [8-8. [VAE] 학습 곡선 (reconstruction loss, KL loss)](#8-8-vae-학습-곡선-reconstruction-loss-kl-loss)
- **[9. 실습별 전체 코드 (처음부터 끝까지 한 번에)](#9-실습별-전체-코드-처음부터-끝까지-한-번에)**
  - [9-1. [CNN] 전체 코드: MNIST FC → Basic CNN → Deeper CNN → 오분류 (L14_01 full code)](#9-1-cnn-전체-코드-mnist-fc--basic-cnn--deeper-cnn--오분류-l14_01-full-code)
  - [9-2. [CNN] Fashion-MNIST로 확장 전체 코드 (직접 해보기 1~5 정답)](#9-2-cnn-fashion-mnist로-확장-전체-코드-직접-해보기-15-정답)
  - [9-3. [CNN] 전이학습 전체 코드 (CIFAR-10, stage 1 freeze → stage 2 fine-tuning)](#9-3-cnn-전이학습-전체-코드-cifar-10-stage-1-freeze--stage-2-fine-tuning)
  - [9-4. [CIFAR-10 TensorBoard] 전체 코드: CIFAR-10 CNN + TensorBoard (L14_02 full code)](#9-4-cifar-10-tensorboard-전체-코드-cifar-10-cnn--tensorboard-l14_02-full-code)
  - [9-5. [LSTM 텍스트] 전체 코드 (IMDB LSTM 최종본, 한 번에 실행)](#9-5-lstm-텍스트-전체-코드-imdb-lstm-최종본-한-번에-실행)
  - [9-6. [Transformer 텍스트] 전체 코드 (L19_01 최종본, IMDB + Reuters 한 번에 실행)](#9-6-transformer-텍스트-전체-코드-l19_01-최종본-imdb--reuters-한-번에-실행)
  - [9-7. [ViT 전이학습] 전체 코드 (L19_02 fixed_v2 최종본, 한 번에 실행)](#9-7-vit-전이학습-전체-코드-l19_02-fixed_v2-최종본-한-번에-실행)
  - [9-8. [IK Transformer] 전체 코드 (L19_03 최종본, 한 번에 실행)](#9-8-ik-transformer-전체-코드-l19_03-최종본-한-번에-실행)
  - [9-9. [시계열 Decoder] L19_04a 전체 코드 (Direct prediction, 처음부터 끝까지)](#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지)
  - [9-10. [시계열 Decoder] L19_04b 전체 코드 (Residual prediction, 처음부터 끝까지)](#9-10-시계열-decoder-l19_04b-전체-코드-residual-prediction-처음부터-끝까지)
  - [9-11. [시계열 Enc-Dec] 전체 코드 (L19_05, 처음부터 끝까지)](#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지)
  - [9-12. [시계열 Patch] FS_01 전체 코드 (Univariate Patch Transformer)](#9-12-시계열-patch-fs_01-전체-코드-univariate-patch-transformer)
  - [9-13. [시계열 Patch] FS_02 전체 코드 (Multivariate Channel-Independent Patch Transformer)](#9-13-시계열-patch-fs_02-전체-코드-multivariate-channel-independent-patch-transformer)
  - [9-14. [시계열 Patch] FS_03 전체 코드 (CI Patch Transformer + RevIN)](#9-14-시계열-patch-fs_03-전체-코드-ci-patch-transformer--revin)
  - [9-15. [I-JEPA] 전체 코드 (Mini I-JEPA 최종본, CIFAR-10, 사전학습 + Linear Probe)](#9-15-i-jepa-전체-코드-mini-i-jepa-최종본-cifar-10-사전학습--linear-probe)
  - [9-16. [VLM] [Lab 1] CLIP / SigLIP 전체 코드 (zero-shot classification 최종본)](#9-16-vlm-lab-1-clip--siglip-전체-코드-zero-shot-classification-최종본)
  - [9-17. [VLM] [Lab 2] BLIP 캡션 + VQA 전체 코드 (BlipForConditionalGeneration, BlipForQuestionAnswering)](#9-17-vlm-lab-2-blip-캡션--vqa-전체-코드-blipforconditionalgeneration-blipforquestionanswering)
  - [9-18. [VLM] [Lab 3] Florence-2 전체 코드 (Caption, Object Detection, Phrase Grounding)](#9-18-vlm-lab-3-florence-2-전체-코드-caption-object-detection-phrase-grounding)
  - [9-19. [VAE] 전체 코드 (VAE MNIST 완성본, 한 번에 실행)](#9-19-vae-전체-코드-vae-mnist-완성본-한-번에-실행)
  - [9-20. [GAN] DCGAN 전체 코드 (MNIST, 한 번에 실행)](#9-20-gan-dcgan-전체-코드-mnist-한-번에-실행)
  - [9-21. [GAN] ProGAN 전체 코드 (한 번에 실행)](#9-21-gan-progan-전체-코드-한-번에-실행)
  - [9-22. [VQ-VAE] 전체 코드 (VQ-VAE Image Tokens Playground 최종본)](#9-22-vq-vae-전체-코드-vq-vae-image-tokens-playground-최종본)
- **[10. 변형 출제 대비](#10-변형-출제-대비)**
  - [10-1. [CNN] 전이학습 변형 (다른 사전학습 모델, Fashion-MNIST 흑백→3채널, 미세조정 층 수)](#10-1-cnn-전이학습-변형-다른-사전학습-모델-fashion-mnist-흑백3채널-미세조정-층-수)
  - [10-2. [CNN] 변형 출제 대비 (CNN 실습: dataset, layers, epochs, loss, optimizer, augmentation)](#10-2-cnn-변형-출제-대비-cnn-실습-dataset-layers-epochs-loss-optimizer-augmentation)
  - [10-3. [CIFAR-10 TensorBoard] 변형 출제 대비 (TensorBoard 옵션, ReduceLROnPlateau, 증강, 다른 데이터셋)](#10-3-cifar-10-tensorboard-변형-출제-대비-tensorboard-옵션-reducelronplateau-증강-다른-데이터셋)
  - [10-4. [LSTM 텍스트] 변형 출제 대비 (SimpleRNN, GRU, Bidirectional, stacked, Reuters, 새 문장 예측)](#10-4-lstm-텍스트-변형-출제-대비-simplernn-gru-bidirectional-stacked-reuters-새-문장-예측)
  - [10-5. [Transformer 텍스트] 변형 출제 대비 (층/헤드/차원, Sinusoidal, CLS, attention 시각화, 다른 데이터)](#10-5-transformer-텍스트-변형-출제-대비-층헤드차원-sinusoidal-cls-attention-시각화-다른-데이터)
  - [10-6. [ViT 전이학습] 변형 출제 대비 (데이터 양, 백본 고정, 다른 체크포인트, 다른 데이터셋)](#10-6-vit-전이학습-변형-출제-대비-데이터-양-백본-고정-다른-체크포인트-다른-데이터셋)
  - [10-7. [IK Transformer] 변형 출제 대비 (TIME_STEPS, 층/헤드, 학습형 위치, LSTM/MLP 비교, q_in 입력 추가)](#10-7-ik-transformer-변형-출제-대비-time_steps-층헤드-학습형-위치-lstmmlp-비교-q_in-입력-추가)
  - [10-8. [시계열 Decoder] 변형 출제 대비 (lookback/horizon 변경, create_all_windows 분할, seasonal baseline 등)](#10-8-시계열-decoder-변형-출제-대비-lookbackhorizon-변경-create_all_windows-분할-seasonal-baseline-등)
  - [10-9. [시계열 Enc-Dec] 변형 출제 대비 (보조변수 바꾸기, OT 포함, Direct 버전, 층 수, 시간 특성)](#10-9-시계열-enc-dec-변형-출제-대비-보조변수-바꾸기-ot-포함-direct-버전-층-수-시간-특성)
  - [10-10. [시계열 Patch] 변형 출제 대비 (PATCH_LEN/STRIDE, 비채널독립, Direct target, RevIN 레이어 등)](#10-10-시계열-patch-변형-출제-대비-patch_lenstride-비채널독립-direct-target-revin-레이어-등)
  - [10-11. [I-JEPA] 변형 출제 대비 (데이터셋, mask 비율, 차원, 다중 target, MAE, fine-tuning, sklearn probe)](#10-11-i-jepa-변형-출제-대비-데이터셋-mask-비율-차원-다중-target-mae-fine-tuning-sklearn-probe)
  - [10-12. [VLM] 변형 출제 대비 1: CLIP/SigLIP (HF CLIP, pipeline, CIFAR-10 zero-shot 정확도, 다른 모델, top-k)](#10-12-vlm-변형-출제-대비-1-clipsiglip-hf-clip-pipeline-cifar-10-zero-shot-정확도-다른-모델-top-k)
  - [10-13. [VLM] 변형 출제 대비 2: BLIP, Florence-2 (large 모델, fp16, ITM, BLIP-2, OCR, 검출 필터링)](#10-13-vlm-변형-출제-대비-2-blip-florence-2-large-모델-fp16-itm-blip-2-ocr-검출-필터링)
  - [10-14. [VAE] 변형 출제 대비 (Fashion-MNIST, latent_dim, β-VAE, Conv VAE, CVAE)](#10-14-vae-변형-출제-대비-fashion-mnist-latent_dim-β-vae-conv-vae-cvae)
  - [10-15. [GAN] DCGAN 변형 출제 대비 (Fashion-MNIST, CIFAR-10, latent_dim, label smoothing, Keras Model GAN, cGAN, latent arithmetic)](#10-15-gan-dcgan-변형-출제-대비-fashion-mnist-cifar-10-latent_dim-label-smoothing-keras-model-gan-cgan-latent-arithmetic)
  - [10-16. [GAN] ProGAN 변형 출제 대비 (hub.load, 재현 가능한 seed, slerp, latent arithmetic, 저장)](#10-16-gan-progan-변형-출제-대비-hubload-재현-가능한-seed-slerp-latent-arithmetic-저장)
  - [10-17. [VQ-VAE] 변형 출제 대비 (codebook 크기, 차원, β, MNIST, CIFAR-10, token 해상도, codebook 시각화, Transformer prior)](#10-17-vq-vae-변형-출제-대비-codebook-크기-차원-β-mnist-cifar-10-token-해상도-codebook-시각화-transformer-prior)
- **[11. 실습 과제, 직접 해보기 정답](#11-실습-과제-직접-해보기-정답)**
  - [11-1. [CNN] 실습 과제와 정답 코드 (Lab3 PDF 슬라이드별)](#11-1-cnn-실습-과제와-정답-코드-lab3-pdf-슬라이드별)
  - [11-2. [CIFAR-10 TensorBoard] 실습 과제와 정답 코드 (확인할 내용 1~4, Lab3 PDF 28~30쪽)](#11-2-cifar-10-tensorboard-실습-과제와-정답-코드-확인할-내용-14-lab3-pdf-2830쪽)
  - [11-3. [LSTM 텍스트] 실습 과제와 정답 코드 (직접 해보기, 생각해 보기)](#11-3-lstm-텍스트-실습-과제와-정답-코드-직접-해보기-생각해-보기)
  - [11-4. [Transformer 텍스트] 실습 과제와 정답 코드 (확인할 내용 1~4)](#11-4-transformer-텍스트-실습-과제와-정답-코드-확인할-내용-14)
  - [11-5. [ViT 전이학습] 실습 과제와 정답 (확인할 내용, 생각해 보기, Lab4 PDF Key Details)](#11-5-vit-전이학습-실습-과제와-정답-확인할-내용-생각해-보기-lab4-pdf-key-details)
  - [11-6. [IK Transformer] 실습 과제와 정답 코드 (확인할 내용 1~4, PDF 체크 항목)](#11-6-ik-transformer-실습-과제와-정답-코드-확인할-내용-14-pdf-체크-항목)
  - [11-7. [시계열 Decoder] 실습 과제와 정답 코드 (Lab4 PDF: Decoder-only Transformer Time Series Forecasting)](#11-7-시계열-decoder-실습-과제와-정답-코드-lab4-pdf-decoder-only-transformer-time-series-forecasting)
  - [11-8. [시계열 Enc-Dec] 실습 과제와 정답 코드 (Lab4 PDF: Encoder-Decoder Transformer with Auxiliary Context)](#11-8-시계열-enc-dec-실습-과제와-정답-코드-lab4-pdf-encoder-decoder-transformer-with-auxiliary-context)
  - [11-9. [시계열 Patch] 실습 과제와 정답 코드 (Lab4 PDF Further Studies + 노트북 "직접 해보기", "Discussion")](#11-9-시계열-patch-실습-과제와-정답-코드-lab4-pdf-further-studies--노트북-직접-해보기-discussion)
  - [11-10. [I-JEPA] 실습 과제(직접 해보기 1~7)와 정답 코드](#11-10-i-jepa-실습-과제직접-해보기-17와-정답-코드)
  - [11-11. [VLM] [Lab 1] 실습 과제(직접 해보기 1~5)와 정답 코드](#11-11-vlm-lab-1-실습-과제직접-해보기-15와-정답-코드)
  - [11-12. [VLM] [Lab 2] 실습 과제(직접 해보기)와 정답 코드 (질문 유형 비교)](#11-12-vlm-lab-2-실습-과제직접-해보기와-정답-코드-질문-유형-비교)
  - [11-13. [VLM] [Lab 3] 실습 과제(직접 해보기)와 정답 코드 (자세한 캡션, phrase 바꾸기, 생각해 보기)](#11-13-vlm-lab-3-실습-과제직접-해보기와-정답-코드-자세한-캡션-phrase-바꾸기-생각해-보기)
  - [11-14. [VAE] 직접 해보기 정답 (L22 노트북 15절)](#11-14-vae-직접-해보기-정답-l22-노트북-15절)
  - [11-15. [GAN] DCGAN 직접 해보기 정답 (L23_01 노트북 12절)](#11-15-gan-dcgan-직접-해보기-정답-l23_01-노트북-12절)
  - [11-16. [GAN] ProGAN 직접 해보기 정답 (L23_02 노트북 6절)](#11-16-gan-progan-직접-해보기-정답-l23_02-노트북-6절)
  - [11-17. [VQ-VAE] 실습 과제(직접 해보기 1~10)와 정답 코드](#11-17-vq-vae-실습-과제직접-해보기-110와-정답-코드)
- **[12. 개념 정리, shape 추적, 파라미터 수, 결과 수치](#12-개념-정리-shape-추적-파라미터-수-결과-수치)**
  - [12-1. [CNN] 실습 소개와 자료 출처 (CNN 이미지 분류 (L13~L14, Lab3))](#12-1-cnn-실습-소개와-자료-출처-cnn-이미지-분류-l13l14-lab3)
  - [12-2. [CNN] 한눈에 보기 (L14_01 MNIST FC vs CNN overview)](#12-2-cnn-한눈에-보기-l14_01-mnist-fc-vs-cnn-overview)
  - [12-3. [CNN] shape 추적표와 파라미터 수 (model.summary, parameter count)](#12-3-cnn-shape-추적표와-파라미터-수-modelsummary-parameter-count)
  - [12-4. [CNN] 결과 수치 (Lab3 PDF 출력, test accuracy)](#12-4-cnn-결과-수치-lab3-pdf-출력-test-accuracy)
  - [12-5. [CNN] 전이학습 한눈에 보기와 슬라이드 원문 (Transfer Learning, EfficientNetB3, L13 p.25)](#12-5-cnn-전이학습-한눈에-보기와-슬라이드-원문-transfer-learning-efficientnetb3-l13-p25)
  - [12-6. [CIFAR-10 TensorBoard] 실습 소개와 자료 출처 (TensorBoard로 학습 기록 보기 (L14_02))](#12-6-cifar-10-tensorboard-실습-소개와-자료-출처-tensorboard로-학습-기록-보기-l14_02)
  - [12-7. [CIFAR-10 TensorBoard] 한눈에 보기 (L14_02 CIFAR-10 CNN + TensorBoard overview)](#12-7-cifar-10-tensorboard-한눈에-보기-l14_02-cifar-10-cnn--tensorboard-overview)
  - [12-8. [CIFAR-10 TensorBoard] shape 추적표와 파라미터 수 (CIFAR-10 CNN summary)](#12-8-cifar-10-tensorboard-shape-추적표와-파라미터-수-cifar-10-cnn-summary)
  - [12-9. [CIFAR-10 TensorBoard] 결과 수치 (노트북/PDF 출력)](#12-9-cifar-10-tensorboard-결과-수치-노트북pdf-출력)
  - [12-10. [LSTM 텍스트] 실습 소개와 자료 출처 (RNN/LSTM 텍스트 분류 (L15~L16, IMDB))](#12-10-lstm-텍스트-실습-소개와-자료-출처-rnnlstm-텍스트-분류-l15l16-imdb)
  - [12-11. [LSTM 텍스트] 한눈에 보기 (IMDB LSTM overview)](#12-11-lstm-텍스트-한눈에-보기-imdb-lstm-overview)
  - [12-12. [LSTM 텍스트] SimpleRNN 한 스텝 직접 계산 (hₜ = tanh(xₜWₓ + hₜ₋₁Wₕ + b))](#12-12-lstm-텍스트-simplernn-한-스텝-직접-계산-hₜ--tanhxₜwₓ--hₜ₁wₕ--b)
  - [12-13. [LSTM 텍스트] LSTM 한 스텝 직접 계산 (gate 순서 i, f, c, o)](#12-13-lstm-텍스트-lstm-한-스텝-직접-계산-gate-순서-i-f-c-o)
  - [12-14. [LSTM 텍스트] 파라미터 수 공식 (Embedding, SimpleRNN, LSTM, GRU, Bidirectional)](#12-14-lstm-텍스트-파라미터-수-공식-embedding-simplernn-lstm-gru-bidirectional)
  - [12-15. [LSTM 텍스트] shape 추적표 (IMDB LSTM)](#12-15-lstm-텍스트-shape-추적표-imdb-lstm)
  - [12-16. [LSTM 텍스트] 결과 수치 (IMDB LSTM)](#12-16-lstm-텍스트-결과-수치-imdb-lstm)
  - [12-17. [Transformer 텍스트] 실습 소개와 자료 출처 (Transformer Encoder 텍스트 분류 (L17, L19_01))](#12-17-transformer-텍스트-실습-소개와-자료-출처-transformer-encoder-텍스트-분류-l17-l19_01)
  - [12-18. [Transformer 텍스트] 한눈에 보기 (Transformer Encoder text classification overview)](#12-18-transformer-텍스트-한눈에-보기-transformer-encoder-text-classification-overview)
  - [12-19. [Transformer 텍스트] shape 추적표 (Transformer text)](#12-19-transformer-텍스트-shape-추적표-transformer-text)
  - [12-20. [Transformer 텍스트] 결과 수치 (Lab4 PDF 9쪽)](#12-20-transformer-텍스트-결과-수치-lab4-pdf-9쪽)
  - [12-21. [ViT 전이학습] 실습 소개와 자료 출처 (ViT 전이학습 CIFAR-10 (L18, L19_02))](#12-21-vit-전이학습-실습-소개와-자료-출처-vit-전이학습-cifar-10-l18-l19_02)
  - [12-22. [ViT 전이학습] 한눈에 보기 (ViT CIFAR-10 transfer learning overview)](#12-22-vit-전이학습-한눈에-보기-vit-cifar-10-transfer-learning-overview)
  - [12-23. [ViT 전이학습] 원본 vs fixed_v2 차이 (무엇을 고쳤나)](#12-23-vit-전이학습-원본-vs-fixed_v2-차이-무엇을-고쳤나)
  - [12-24. [ViT 전이학습] shape 추적표 (ViT-Base/16, CIFAR-10 head)](#12-24-vit-전이학습-shape-추적표-vit-base16-cifar-10-head)
  - [12-25. [ViT 전이학습] 결과 수치 (ViT)](#12-25-vit-전이학습-결과-수치-vit)
  - [12-26. [IK Transformer] 실습 소개와 자료 출처 (Transformer Encoder로 역기구학 (L19_03, IK))](#12-26-ik-transformer-실습-소개와-자료-출처-transformer-encoder로-역기구학-l19_03-ik)
  - [12-27. [IK Transformer] 한눈에 보기 (Transformer Encoder IK overview)](#12-27-ik-transformer-한눈에-보기-transformer-encoder-ik-overview)
  - [12-28. [IK Transformer] shape 추적표 (Transformer IK)](#12-28-ik-transformer-shape-추적표-transformer-ik)
  - [12-29. [IK Transformer] 결과 수치 (Lab4 PDF 18쪽)](#12-29-ik-transformer-결과-수치-lab4-pdf-18쪽)
  - [12-30. [시계열 Decoder] 실습 소개와 자료 출처 (Transformer Decoder 시계열 예측 ETTh1 (L19_04a Direct, L19_04b Residual))](#12-30-시계열-decoder-실습-소개와-자료-출처-transformer-decoder-시계열-예측-etth1-l19_04a-direct-l19_04b-residual)
  - [12-31. [시계열 Decoder] 한눈에 보기 (Decoder-only Transformer, ETTh1 OT 예측)](#12-31-시계열-decoder-한눈에-보기-decoder-only-transformer-etth1-ot-예측)
  - [12-32. [시계열 Decoder] Direct vs Residual (r(t+k) = x(t+k) − x(t))](#12-32-시계열-decoder-direct-vs-residual-rtk--xtk--xt)
  - [12-33. [시계열 Decoder] Direct와 Residual 차이 나란히 보기 (L19_04a vs L19_04b side-by-side)](#12-33-시계열-decoder-direct와-residual-차이-나란히-보기-l19_04a-vs-l19_04b-side-by-side)
  - [12-34. [시계열 Decoder] shape 추적표와 파라미터 수 (decoder-only, model.summary)](#12-34-시계열-decoder-shape-추적표와-파라미터-수-decoder-only-modelsummary)
  - [12-35. [시계열 Decoder] 노트북/교안 결과 수치 (Direct vs Residual vs Last-Value)](#12-35-시계열-decoder-노트북교안-결과-수치-direct-vs-residual-vs-last-value)
  - [12-36. [시계열 Enc-Dec] 실습 소개와 자료 출처 (Transformer Encoder-Decoder 시계열 예측 (L19_05))](#12-36-시계열-enc-dec-실습-소개와-자료-출처-transformer-encoder-decoder-시계열-예측-l19_05)
  - [12-37. [시계열 Enc-Dec] 한눈에 보기 (Encoder-Decoder, 보조변수 context + OT residual 자기회귀)](#12-37-시계열-enc-dec-한눈에-보기-encoder-decoder-보조변수-context--ot-residual-자기회귀)
  - [12-38. [시계열 Enc-Dec] shape 추적표와 파라미터 수 (Encoder-Decoder)](#12-38-시계열-enc-dec-shape-추적표와-파라미터-수-encoder-decoder)
  - [12-39. [시계열 Enc-Dec] 노트북/교안 결과 수치 (Enc-Dec vs Dec-only vs Last Value)](#12-39-시계열-enc-dec-노트북교안-결과-수치-enc-dec-vs-dec-only-vs-last-value)
  - [12-40. [시계열 Patch] 실습 소개와 자료 출처 (Patch Transformer 시계열 (L19_FS_01 단변량, FS_02 다변량 Channel Independence, FS_03 RevIN))](#12-40-시계열-patch-실습-소개와-자료-출처-patch-transformer-시계열-l19_fs_01-단변량-fs_02-다변량-channel-independence-fs_03-revin)
  - [12-41. [시계열 Patch] 한눈에 보기 (Patch Transformer 3종 공통 설정)](#12-41-시계열-patch-한눈에-보기-patch-transformer-3종-공통-설정)
  - [12-42. [시계열 Patch] FS1 / FS2 / FS3 차이 나란히 보기 (side-by-side)](#12-42-시계열-patch-fs1--fs2--fs3-차이-나란히-보기-side-by-side)
  - [12-43. [시계열 Patch] shape 추적표와 파라미터 수 (Patch Transformer)](#12-43-시계열-patch-shape-추적표와-파라미터-수-patch-transformer)
  - [12-44. [시계열 Patch] 노트북/교안 결과 수치 (FS1 / FS2 / FS3 / Last Value)](#12-44-시계열-patch-노트북교안-결과-수치-fs1--fs2--fs3--last-value)
  - [12-45. [I-JEPA] 실습 소개와 자료 출처 (자기지도학습 I-JEPA (L20))](#12-45-i-jepa-실습-소개와-자료-출처-자기지도학습-i-jepa-l20)
  - [12-46. [I-JEPA] 한눈에 보기 (I-JEPA overview, 데이터, shape, 손실, 지표)](#12-46-i-jepa-한눈에-보기-i-jepa-overview-데이터-shape-손실-지표)
  - [12-47. [I-JEPA] 핵심 함수, 클래스 직접 구현 해설 (인자, 반환 shape, 수식)](#12-47-i-jepa-핵심-함수-클래스-직접-구현-해설-인자-반환-shape-수식)
  - [12-48. [I-JEPA] shape 추적표 (I-JEPA 레이어별 입력/출력, 파라미터 수)](#12-48-i-jepa-shape-추적표-i-jepa-레이어별-입력출력-파라미터-수)
  - [12-49. [I-JEPA] 노트북 결과 수치 (I-JEPA 출력값)](#12-49-i-jepa-노트북-결과-수치-i-jepa-출력값)
  - [12-50. [VLM] 실습 소개와 자료 출처 (비전-언어 모델: CLIP/SigLIP 제로샷, BLIP 캡션, VQA, Florence-2 (L21))](#12-50-vlm-실습-소개와-자료-출처-비전-언어-모델-clipsiglip-제로샷-blip-캡션-vqa-florence-2-l21)
  - [12-51. [VLM] 한눈에 보기 (L21 세 실습 비교: CLIP, SigLIP, BLIP, Florence-2)](#12-51-vlm-한눈에-보기-l21-세-실습-비교-clip-siglip-blip-florence-2)
  - [12-52. [VLM] NumPy로 softmax vs sigmoid, logit scale 효과 직접 계산](#12-52-vlm-numpy로-softmax-vs-sigmoid-logit-scale-효과-직접-계산)
  - [12-53. [VLM] [Lab 1] shape 추적표 (CLIP ViT-B/32, SigLIP base)](#12-53-vlm-lab-1-shape-추적표-clip-vit-b32-siglip-base)
  - [12-54. [VLM] Florence-2 shape 정리](#12-54-vlm-florence-2-shape-정리)
  - [12-55. [VLM] 노트북 결과 수치 (L21 출력 형식)](#12-55-vlm-노트북-결과-수치-l21-출력-형식)
  - [12-56. [VAE] 실습 소개와 자료 출처 (VAE MNIST (L22))](#12-56-vae-실습-소개와-자료-출처-vae-mnist-l22)
  - [12-57. [VAE] 한눈에 보기 (VAE overview, 입력→출력 shape)](#12-57-vae-한눈에-보기-vae-overview-입력출력-shape)
  - [12-58. [VAE] 손실 수식 (reconstruction BCE, KL divergence, ELBO)](#12-58-vae-손실-수식-reconstruction-bce-kl-divergence-elbo)
  - [12-59. [VAE] shape 추적표 (encoder, decoder summary)](#12-59-vae-shape-추적표-encoder-decoder-summary)
  - [12-60. [VAE] 노트북 결과 수치 (VAE 결과)](#12-60-vae-노트북-결과-수치-vae-결과)
  - [12-61. [GAN] 실습 소개와 자료 출처 (GAN: DCGAN MNIST, ProGAN 사전학습 모델 (L23))](#12-61-gan-실습-소개와-자료-출처-gan-dcgan-mnist-progan-사전학습-모델-l23)
  - [12-62. [GAN] DCGAN 한눈에 보기 (DCGAN overview, 입력→출력 shape)](#12-62-gan-dcgan-한눈에-보기-dcgan-overview-입력출력-shape)
  - [12-63. [GAN] GAN 손실 수식 (minimax, non-saturating)](#12-63-gan-gan-손실-수식-minimax-non-saturating)
  - [12-64. [GAN] Conv2DTranspose / Conv2D 출력 크기 계산](#12-64-gan-conv2dtranspose--conv2d-출력-크기-계산)
  - [12-65. [GAN] DCGAN shape 추적표 (Generator, Discriminator summary)](#12-65-gan-dcgan-shape-추적표-generator-discriminator-summary)
  - [12-66. [GAN] DCGAN 노트북 결과 수치](#12-66-gan-dcgan-노트북-결과-수치)
  - [12-67. [GAN] ProGAN 한눈에 보기 (Pretrained ProGAN, TensorFlow Hub)](#12-67-gan-progan-한눈에-보기-pretrained-progan-tensorflow-hub)
  - [12-68. [GAN] shape 추적표 (ProGAN)](#12-68-gan-shape-추적표-progan)
  - [12-69. [GAN] 노트북 결과 수치 (ProGAN)](#12-69-gan-노트북-결과-수치-progan)
  - [12-70. [VQ-VAE] 실습 소개와 자료 출처 (VQ-VAE 이미지 토큰 (L24))](#12-70-vq-vae-실습-소개와-자료-출처-vq-vae-이미지-토큰-l24)
  - [12-71. [VQ-VAE] 한눈에 보기 (VQ-VAE overview, 데이터, shape, 손실)](#12-71-vq-vae-한눈에-보기-vq-vae-overview-데이터-shape-손실)
  - [12-72. [VQ-VAE] shape 추적표 (VQ-VAE 레이어별 입력/출력, 파라미터 수)](#12-72-vq-vae-shape-추적표-vq-vae-레이어별-입력출력-파라미터-수)
  - [12-73. [VQ-VAE] 노트북 결과 수치 (VQ-VAE 출력값)](#12-73-vq-vae-노트북-결과-수치-vq-vae-출력값)
  - [12-74. [VQ-VAE] VQ-VAE → VQGAN → DALL-E 연결 정리 (노트북 17절, 20절)](#12-74-vq-vae-vq-vae--vqgan--dall-e-연결-정리-노트북-17절-20절)
- **[13. 자주 나는 오류와 해결](#13-자주-나는-오류와-해결)**
  - [13-1. 자주 나는 오류와 해결 (기말 범위 공통)](#13-1-자주-나는-오류와-해결-기말-범위-공통)
  - [13-2. [CNN] 자주 나는 오류와 해결 (CNN, transfer learning errors)](#13-2-cnn-자주-나는-오류와-해결-cnn-transfer-learning-errors)
  - [13-3. [CIFAR-10 TensorBoard] 자주 나는 오류와 해결 (TensorBoard, Colab)](#13-3-cifar-10-tensorboard-자주-나는-오류와-해결-tensorboard-colab)
  - [13-4. [LSTM 텍스트] 자주 나는 오류와 해결 (IMDB LSTM)](#13-4-lstm-텍스트-자주-나는-오류와-해결-imdb-lstm)
  - [13-5. [Transformer 텍스트] 자주 나는 오류와 해결 (Transformer text)](#13-5-transformer-텍스트-자주-나는-오류와-해결-transformer-text)
  - [13-6. [ViT 전이학습] 자주 나는 오류와 해결 (ViT, Hugging Face, Keras 3)](#13-6-vit-전이학습-자주-나는-오류와-해결-vit-hugging-face-keras-3)
  - [13-7. [IK Transformer] 자주 나는 오류와 해결 (Transformer IK)](#13-7-ik-transformer-자주-나는-오류와-해결-transformer-ik)
  - [13-8. [시계열 Decoder] 자주 나는 오류와 해결 (Decoder-only 시계열)](#13-8-시계열-decoder-자주-나는-오류와-해결-decoder-only-시계열)
  - [13-9. [시계열 Enc-Dec] 자주 나는 오류와 해결 (Encoder-Decoder)](#13-9-시계열-enc-dec-자주-나는-오류와-해결-encoder-decoder)
  - [13-10. [시계열 Patch] 자주 나는 오류와 해결 (Patch Transformer)](#13-10-시계열-patch-자주-나는-오류와-해결-patch-transformer)
  - [13-11. [I-JEPA] 자주 나는 오류와 해결 (I-JEPA)](#13-11-i-jepa-자주-나는-오류와-해결-i-jepa)
  - [13-12. [VLM] 자주 나는 오류와 해결 (HuggingFace 로딩, CUDA, dtype, Florence 후처리)](#13-12-vlm-자주-나는-오류와-해결-huggingface-로딩-cuda-dtype-florence-후처리)
  - [13-13. [VAE] 자주 나는 오류와 해결 (VAE)](#13-13-vae-자주-나는-오류와-해결-vae)
  - [13-14. [GAN] 자주 나는 오류와 해결 (DCGAN, ProGAN)](#13-14-gan-자주-나는-오류와-해결-dcgan-progan)
  - [13-15. [VQ-VAE] 자주 나는 오류와 해결 (VQ-VAE)](#13-15-vq-vae-자주-나는-오류와-해결-vq-vae)
- **[14. 꼭 기억할 것, 시험 전 체크리스트](#14-꼭-기억할-것-시험-전-체크리스트)**
  - [14-1. 시험 전 체크리스트 (기말)](#14-1-시험-전-체크리스트-기말)
  - [14-2. [CNN] 꼭 기억할 것 (CNN, transfer learning summary)](#14-2-cnn-꼭-기억할-것-cnn-transfer-learning-summary)
  - [14-3. [CIFAR-10 TensorBoard] 꼭 기억할 것 (TensorBoard)](#14-3-cifar-10-tensorboard-꼭-기억할-것-tensorboard)
  - [14-4. [LSTM 텍스트] 꼭 기억할 것 (IMDB LSTM)](#14-4-lstm-텍스트-꼭-기억할-것-imdb-lstm)
  - [14-5. [Transformer 텍스트] 꼭 기억할 것 (Transformer text)](#14-5-transformer-텍스트-꼭-기억할-것-transformer-text)
  - [14-6. [ViT 전이학습] 꼭 기억할 것 (ViT 전이학습)](#14-6-vit-전이학습-꼭-기억할-것-vit-전이학습)
  - [14-7. [IK Transformer] 꼭 기억할 것 (Transformer IK)](#14-7-ik-transformer-꼭-기억할-것-transformer-ik)
  - [14-8. [시계열 Decoder] 꼭 기억할 것 (Decoder-only 시계열)](#14-8-시계열-decoder-꼭-기억할-것-decoder-only-시계열)
  - [14-9. [시계열 Enc-Dec] 꼭 기억할 것 (Encoder-Decoder)](#14-9-시계열-enc-dec-꼭-기억할-것-encoder-decoder)
  - [14-10. [시계열 Patch] 꼭 기억할 것 (Patch Transformer)](#14-10-시계열-patch-꼭-기억할-것-patch-transformer)
  - [14-11. [I-JEPA] 꼭 기억할 것 (I-JEPA)](#14-11-i-jepa-꼭-기억할-것-i-jepa)
  - [14-12. [VLM] 꼭 기억할 것 (L21 VLM)](#14-12-vlm-꼭-기억할-것-l21-vlm)
  - [14-13. [VAE] 꼭 기억할 것 (VAE)](#14-13-vae-꼭-기억할-것-vae)
  - [14-14. [GAN] 꼭 기억할 것 (GAN, DCGAN, ProGAN)](#14-14-gan-꼭-기억할-것-gan-dcgan-progan)
  - [14-15. [VQ-VAE] 꼭 기억할 것 (VQ-VAE)](#14-15-vq-vae-꼭-기억할-것-vq-vae)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 1. 중간고사 기출 형식과 정답 (실제 문제, 92점 답안 수정본)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 1-1. 92점 답안에서 고칠 점 (감점 포인트, validation_data, y 스케일링)

중간고사 코딩테스트는 종이로 문제를 받고, Colab에서 풀어 ipynb로 제출했습니다. 문제 조건은 아래와 같았습니다.

- 데이터를 train : val : test = **6 : 2 : 2** 로 나누기
- 입력 표준화(StandardScaler, train으로만 fit)
- epochs는 **최대 100**, EarlyStopping 사용 가능
- 학습 곡선은 **loss만** 그리기
- **Test MSE, Test MAE** 출력, 회귀는 **원래 단위 MAE** 출력

기말도 같은 형식(모델만 CNN, LSTM, Transformer 등으로 바뀜)일 가능성이 높으니, 이 장의 흐름을 모든 유형의 뼈대로 씁니다.


| 내 답안 | 문제 | 고친 방법 |
|---|---|---|
| `model.fit(..., validation_split=0.2)` | 이미 나눈 `X_val, y_val`(전체의 20%)을 안 쓰고 train의 뒤 20%를 다시 잘라 검증에 씀. 실제 비율이 48 : 12 : 20 이 되고, 만들어 둔 val은 버려짐 | `validation_data=(X_val, y_val)` |
| Q1(이진 분류)에서 `y_train_s = y_scaler.fit_transform(y)` 로 라벨까지 표준화 | 라벨 0/1이 -1.3, 0.77 같은 실수가 되어 `binary_crossentropy`가 음수가 되고 accuracy가 0에 가깝게 나옴 | **분류는 y를 절대 스케일링하지 않음.** 0/1 정수 그대로 |
| Q1 `y = pd.DataFrame(data['target'])` | 동작은 하지만 (N, 1) DataFrame이라 나중에 `confusion_matrix` 등에 넣을 때 헷갈림 | `y = data.target` (N,) 정수 배열 |
| Q2 `y_scaler`로 표준화한 값으로 학습, `inverse_transform`으로 원래 단위 MAE | 정답. 회귀는 y 스케일링을 해도 되고, 하면 반드시 복원해서 원래 단위 지표를 냄 | 그대로 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 1-2. 이진 분류 정답 템플릿 (Q1 breast cancer 수정본, binary classification)

**사용처:** 표 데이터 이진 분류. `load_breast_cancer`, Pima, Wine 등.
**목적:** 6:2:2 분할 → X만 표준화 → sigmoid 출력 → loss 곡선 → Test 지표, 혼동행렬.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

tf.keras.utils.set_random_seed(42)

# 1) 데이터
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)   # (569, 30)
y = data.target                                           # (569,) 0/1 정수. 스케일링하지 않음

# 2) 6 : 2 : 2 분할 (stratify로 클래스 비율 유지)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)  # 0.25 × 0.8 = 0.2
print(len(X_train), len(X_val), len(X_test))              # 341 114 114

# 3) X만 표준화 (train으로 fit, val/test는 transform만)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 4) 모델 (이진 분류: Dense(1, sigmoid) + binary_crossentropy)
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid'),
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 5) 학습 (validation_data로 미리 나눈 val 사용, epochs 최대 100)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[early_stopping], verbose=0,
)

# 6) loss 곡선만
plt.plot(history.history['loss'], label='Train loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Learning Curve')
plt.legend(); plt.grid(alpha=0.3); plt.show()

# 7) Test 평가
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}')

y_prob = model.predict(X_test, verbose=0).ravel()          # (114,) 확률
y_pred = (y_prob >= 0.5).astype(int)                       # 0.5 기준으로 0/1
cm = confusion_matrix(y_test, y_pred)
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f'TN={tn}, FP={fp}, FN={fn}, TP={tp}')
ConfusionMatrixDisplay(cm, display_labels=data.target_names).plot(cmap='Blues'); plt.show()
print(classification_report(y_test, y_pred, digits=4))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 1-3. 회귀 정답 템플릿 (Q2 concrete 수정본, regression, 원래 단위 MAE)

**사용처:** 표 데이터 회귀. concrete strength, 집값, 연비 등.
**목적:** X, y 모두 표준화 → Dense(1) 선형 출력 → Test MSE/MAE(표준화 단위) → `inverse_transform`으로 원래 단위 MAE.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import EarlyStopping

tf.keras.utils.set_random_seed(42)

# 1) 데이터 (Drive 또는 URL)
# from google.colab import drive; drive.mount('/content/drive')
df = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/data/concrete.csv')
X = df.drop(columns=['strength'])                          # 입력 8열
y = df[['strength']]                                       # 대괄호 2개 → (N, 1), scaler에 바로 넣을 수 있음

# 2) 6 : 2 : 2 분할
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)
print(len(X_train), len(X_val), len(X_test))              # 618 206 206

# 3) X, y 표준화 (둘 다 train으로만 fit)
X_scaler = StandardScaler()
X_train = X_scaler.fit_transform(X_train)
X_val = X_scaler.transform(X_val)
X_test = X_scaler.transform(X_test)

y_scaler = StandardScaler()
y_train_s = y_scaler.fit_transform(y_train)                # (618, 1)
y_val_s = y_scaler.transform(y_val)
y_test_s = y_scaler.transform(y_test)

# 4) 모델 (회귀: 마지막 Dense(1) 활성화 없음 + mse)
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1),
])
model.compile(loss='mse', optimizer=AdamW(learning_rate=1e-3, weight_decay=1e-4), metrics=['mae'])
model.summary()

# 5) 학습
early_stopping = EarlyStopping(monitor='val_loss', patience=10, mode='min', restore_best_weights=True, verbose=1)
history = model.fit(
    X_train, y_train_s,
    validation_data=(X_val, y_val_s),
    epochs=100, batch_size=32,
    callbacks=[early_stopping], verbose=0,
)

# 6) loss 곡선만
plt.plot(history.history['loss'], label='Train loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.title('Learning Curve')
plt.legend(); plt.grid(alpha=0.3); plt.show()

# 7) Test MSE, MAE (표준화 단위) → evaluate는 [loss, metric1, ...] 순서
test_mse, test_mae = model.evaluate(X_test, y_test_s, verbose=0)
print('Test MSE:', test_mse, 'Test MAE:', test_mae)

# 8) 원래 단위로 복원한 MAE
y_pred = y_scaler.inverse_transform(model.predict(X_test, verbose=0))   # (206, 1) 원래 단위
print('MAE (원래 단위):', mean_absolute_error(y_test, y_pred))
print('RMSE (원래 단위):', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R2:', r2_score(y_test, y_pred))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 1-4. 다중 분류 템플릿 (softmax, sparse_categorical_crossentropy)

**사용처:** 클래스가 3개 이상인 표 데이터(Iris, Wine 3클래스 등).

```python
from sklearn.datasets import load_iris
data = load_iris()
X, y = data.data, data.target                              # y: 0, 1, 2 정수
NUM_CLASSES = len(np.unique(y))

# 분할, X 표준화는 1-2와 같음 (stratify=y 권장)

model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax'),              # 클래스 수만큼, softmax
])
model.compile(loss='sparse_categorical_crossentropy',      # 라벨이 정수면 sparse
              optimizer='adam', metrics=['accuracy'])

# 예측: 확률 (N, C) → argmax로 클래스 번호
# y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
```

> 원핫 라벨(`to_categorical(y)`)을 쓰면 loss를 `categorical_crossentropy`로 바꿉니다. 둘 중 하나로 통일합니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 2. 시작 세팅 (GPU, import, 시드, 설치, 저장)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-1. 기말 import 한 번에 (Keras 3, tensorflow.keras, layers 전부)

**사용처:** 모든 문제 첫 셀. 이 블록 하나면 이 문서의 템플릿이 다 돌아갑니다.

```python
import os, time, math, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras                                       # Colab의 TF 2.16 이상은 tf.keras == Keras 3
from keras import layers, ops
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Flatten, Reshape, Activation, ReLU, LeakyReLU,
    BatchNormalization, LayerNormalization,
    Conv2D, Conv2DTranspose, MaxPooling2D, AveragePooling2D,
    GlobalAveragePooling2D, GlobalMaxPooling2D, GlobalAveragePooling1D, GlobalMaxPooling1D,
    Embedding, SimpleRNN, LSTM, GRU, Bidirectional, TimeDistributed, RepeatVector,
    MultiHeadAttention, Concatenate, Add,
    RandomFlip, RandomRotation, RandomZoom, RandomTranslation, Rescaling, Resizing,
)
from tensorflow.keras.optimizers import SGD, Adam, AdamW, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report,
    precision_score, recall_score, f1_score,
)

SEED = 42
keras.utils.set_random_seed(SEED)                  # random, numpy, tf 시드 한 번에
np.set_printoptions(precision=4, suppress=True)
print('TF', tf.__version__, '/ Keras', keras.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
```

> 이 문서의 코드는 `keras.xxx`, `layers.xxx`, `tf.keras.xxx`, `from tensorflow.keras...` 가 섞여 있어도 TF 2.16 이상(Colab 기본)에서는 모두 같은 Keras 3를 가리키므로 함께 써도 됩니다. ViT(HuggingFace TF 모델) 문제만 예외입니다(ViT 전이학습 설치 절 참고).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-2. Colab 런타임을 GPU로 바꾸기 (GPU, T4, 런타임 유형)

**사용처**: CNN, Transformer, ViT, VAE, GAN, HuggingFace 모델을 돌리기 전에 항상.
**목적**: CPU로 돌리면 ViT·CLIP·GAN 학습이 수십 배 느립니다.

1. 메뉴 **런타임 → 런타임 유형 변경 → 하드웨어 가속기: T4 GPU** → 저장
2. 아래 코드로 GPU가 잡혔는지 확인합니다.

```python
import tensorflow as tf
print(tf.__version__)                          # 텐서플로 버전
print(tf.config.list_physical_devices('GPU'))  # [PhysicalDevice(name='/physical_device:GPU:0', ...)] 이면 성공, [] 이면 CPU
```

```python
# PyTorch를 쓰는 실습(CLIP, BLIP, Florence-2, ProGAN 일부)에서 GPU 확인
import torch
print(torch.__version__)
print(torch.cuda.is_available())               # True 이면 GPU 사용 가능
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-3. 기본 import 세트 (Keras / TensorFlow 실습 공통)

**사용처**: L14 CNN, L16 LSTM, L19 Transformer, L20 I-JEPA, L22 VAE, L23 DCGAN, L24 VQ-VAE 등 Keras로 모델을 만드는 모든 실습의 첫 셀.

```python
# ── 셀 1: 공통 import ──
import os, time, math, random                    # 파일 경로, 시간 측정, 수학 함수, 난수
import numpy as np                               # 배열 계산
import pandas as pd                              # 표 데이터(CSV) 읽기
import matplotlib.pyplot as plt                  # 그래프

import tensorflow as tf                          # 텐서플로
import keras                                     # Keras 3 (Colab 기본)
from keras import layers                         # Dense, Conv2D, LSTM, MultiHeadAttention 등 레이어
from keras import ops                            # Keras 3 연산(ops.mean, ops.exp 등). tf.* 연산을 써도 됨

print("TF", tf.__version__, "/ Keras", keras.__version__)
```

> **Keras 3와 tf.keras 섞지 않기**: 실습 노트북은 `import keras` / `from keras import layers`를 쓰는 것과 `from tensorflow import keras` / `from tensorflow.keras import layers`를 쓰는 것이 섞여 있습니다. 한 노트북 안에서는 **한쪽으로 통일**하세요. 섞으면 `isinstance` 오류, `ValueError: ... is not a Keras tensor` 같은 오류가 납니다. 이 문서는 각 실습 노트북이 쓴 방식을 그대로 따릅니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-4. 재현성을 위한 시드 고정 (seed, set_random_seed)

**사용처**: 결과 수치를 비교하거나 "같은 결과가 나오게 하라"는 조건이 있을 때.

```python
SEED = 42
keras.utils.set_random_seed(SEED)     # Python random, NumPy, TensorFlow(Keras 백엔드) 시드를 한 번에 고정
# tf.config.experimental.enable_op_determinism()   # GPU 연산까지 완전히 같게 하려면 (느려질 수 있음)
```

```python
# PyTorch 실습에서 시드 고정
import torch, random, numpy as np
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-5. HuggingFace transformers 설치, 확인 (CLIP, SigLIP, BLIP, Florence-2, ViT)

**사용처**: L19_02 ViT, L21 VLM 실습. Colab에는 `transformers`가 기본 설치되어 있지만 버전 문제로 설치 셀이 있는 경우가 많습니다.

```python
!pip install -q transformers           # 이미 있으면 건너뛰어도 됨
import transformers
print(transformers.__version__)
```

> 오픈 인터넷 시험이라 HuggingFace Hub에서 모델을 내려받을 수 있습니다. 처음 다운로드는 수백 MB~수 GB라 몇 분 걸릴 수 있으니 **시험 시작하자마자 모델 로딩 셀부터 실행**해 두세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-6. 모델 저장, 불러오기 (.keras, save, load_model, custom_objects)

**사용처**: 학습한 모델을 다시 쓰거나 제출해야 할 때. **직접 만든 레이어가 있으면** 불러올 때 `custom_objects`가 필요합니다.

```python
model.save("my_model.keras")                                   # Keras 3 권장 형식
loaded = keras.models.load_model("my_model.keras")             # 기본 레이어만 쓴 모델

# 사용자 정의 레이어(TransformerBlock, PositionalEmbedding, Sampling 등)가 있는 모델
loaded = keras.models.load_model(
    "my_model.keras",
    custom_objects={"TransformerBlock": TransformerBlock, "PositionalEmbedding": PositionalEmbedding},
)
```

```python
# 가중치만 저장/불러오기 (모델 구조는 코드로 다시 만든 뒤)
model.save_weights("my.weights.h5")      # Keras 3에서는 파일 이름이 .weights.h5 로 끝나야 함
model.load_weights("my.weights.h5")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-7. [ViT 전이학습] 설치와 Keras 설정 (pip, TF_USE_LEGACY_KERAS, 런타임 재시작)

**검색 키워드:** transformers 설치, tf-keras 설치, TF_USE_LEGACY_KERAS, Restart session, 버전 확인

**사용처:** Hugging Face **TensorFlow** 모델을 쓸 때 맨 처음 → **목적:** Transformers 4.x TF 모델이 요구하는 Keras 2(tf_keras) 환경 만들기

```python
# ── 셀 A ── 설치 (끝나면 Runtime → Restart session)
%pip install -q "tensorflow==2.21.0" "tf-keras==2.21.0" "transformers==4.57.1" "datasets>=4.0,<5.0" "fsspec"
```

```python
# ── 셀 B ── 재시작 후 첫 셀. tensorflow import 전에 환경변수 설정
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import transformers, datasets
print(tf.__version__, transformers.__version__, datasets.__version__)   # 2.21.0 4.57.1 4.x
import tf_keras
print(tf_keras.__version__)       # 2.21.0 (tf-keras 설치 확인, TF 버전과 같아야 함)
print(tf.config.list_physical_devices("GPU"))   # [] 이면 Runtime → Change runtime type → GPU
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-8. [VLM] 설치와 import (pip install CLIP, transformers)

**검색 키워드:** clip.tokenize, clip_preprocess, encode_image, encode_text, norm, softmax, sigmoid, padding max_length, SigLIP processor


**사용처:** 노트북 첫 셀 → **목적:** OpenAI CLIP은 PyPI가 아니라 GitHub에서 설치

```python
!pip install -q "git+https://github.com/openai/CLIP.git" pillow
!pip install -q -U transformers accelerate
# SigLIP 토크나이저에서 sentencepiece 오류가 나면:
# !pip install -q sentencepiece protobuf

import torch
import clip
from PIL import Image
import requests
from io import BytesIO
from IPython.display import display

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
print(clip.available_models())   # 사용 가능한 CLIP 이름 목록
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-9. [VAE] 환경 설정 (import, seed)

**검색 키워드:** VAE 데이터 준비, VAE 전처리, VAE encoder, VAE decoder, VAE compile, VAE fit, VAE 시각화

아래 블록들은 12-2를 단계별로 나눈 것입니다. 위에서부터 순서대로 실행하면 9-19와 같습니다. 필요한 단계만 찾아 쓰세요.


**사용처:** 노트북 첫 셀. **목적:** 라이브러리 import와 시드, 하이퍼파라미터를 한 곳에 모아 변형 문제에서 숫자만 바꾸게 합니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
LATENT_DIM = 2       # 2D 시각화용. 10, 20으로 바꾸면 12-8-2 참고
BATCH_SIZE = 128
EPOCHS = 15

tf.keras.utils.set_random_seed(SEED)   # random, numpy, tf 시드 한 번에
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 2-10. [GAN] 환경 설정

**검색 키워드:** DCGAN 데이터 준비, tf.data, Generator 정의, Discriminator 정의, GAN 학습 루프, GAN 시각화

위에서부터 순서대로 실행하면 9-20와 같습니다.


**사용처:** 첫 셀. **목적:** 하이퍼파라미터를 한 곳에 모아 변형 문제에서 숫자만 바꿉니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
LATENT_DIM = 100
BATCH_SIZE = 256
EPOCHS = 10
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 3. 데이터 불러오기

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-0. 범용 데이터 불러오기 (Google Drive 마운트, CSV, Excel, 이미지 폴더, zip, npy, 업로드, X y 나누기)

**사용처:** 어떤 문제든 데이터를 처음 불러올 때. 파일 형식만 보고 아래 블록 하나를 골라 씁니다.
**검색 키워드:** drive.mount, 구글 드라이브, 마운트, read_csv, read_excel, image_dataset_from_directory, 이미지 폴더, unzip, np.load, files.upload, 데이터 불러오기

**① Google Drive 마운트 (Drive에 있는 파일이면 항상 먼저)**

```python
from google.colab import drive
drive.mount('/content/drive')                       # 팝업에서 계정 선택, 허용

import os
DATA_DIR = '/content/drive/MyDrive/Colab Notebooks/data'   # ← 내 Drive 폴더 경로로 수정
print(os.listdir(DATA_DIR))                         # 폴더 안 파일 이름 확인 (경로 틀리면 여기서 에러)
```

> 경로 찾기: 왼쪽 파일 아이콘 → `drive/MyDrive/...` 에서 파일 우클릭 → **경로 복사**. 공백이 있는 폴더명도 따옴표 안이면 그대로 됩니다.

**② 표 데이터 (CSV, Excel, TSV)**

```python
import pandas as pd
df = pd.read_csv(f'{DATA_DIR}/data.csv')            # CSV
# df = pd.read_csv(f'{DATA_DIR}/data.csv', encoding='cp949')   # 한글 깨지면 (또는 'euc-kr')
# df = pd.read_csv(f'{DATA_DIR}/data.tsv', sep='\t')            # 탭 구분
# df = pd.read_csv(f'{DATA_DIR}/data.csv', header=None)         # 첫 줄이 열 이름이 아닐 때
# df = pd.read_excel(f'{DATA_DIR}/data.xlsx')                   # Excel (sheet_name=0)
# df = pd.read_csv('https://raw.githubusercontent.com/.../data.csv')  # URL

print(df.shape)
print(df.head())
print(df.dtypes)                 # 숫자/문자 열 확인 (object = 문자열 → 인코딩 필요)
print(df.isna().sum())           # 결측치 확인
```

**③ X, y 나누기 (표 데이터 공통)**

```python
TARGET = 'strength'                                  # ← 문제에서 맞히라는 열 이름
X = df.drop(columns=[TARGET])
y = df[TARGET].values                                # (N,) 1차원

# 필요 없는 열 제거 (id, 날짜 등)
# X = X.drop(columns=['id', 'date'])

# 결측치
# df = df.dropna()                                   # 행 삭제 (X, y 나누기 전에)
# X = X.fillna(X.mean(numeric_only=True))            # 평균으로 채우기

# 문자열 범주형 입력 열 → 원핫
# X = pd.get_dummies(X, columns=['sex', 'region'], drop_first=False).astype('float32')

# 분류 라벨이 문자열이면 → 정수 0..K-1
# from sklearn.preprocessing import LabelEncoder
# le = LabelEncoder(); y = le.fit_transform(df[TARGET]); print(le.classes_)

print(X.shape, y.shape, pd.Series(y).value_counts() if y.dtype != float else '')
```

**④ 이미지 폴더 (클래스별 하위 폴더: `train/cat/*.jpg`, `train/dog/*.jpg`)**

```python
import tensorflow as tf
IMG_SIZE = (128, 128)
train_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATA_DIR}/train',
    validation_split=0.2, subset='training', seed=42,   # 폴더가 train 하나뿐일 때 val 자르기
    image_size=IMG_SIZE, batch_size=32,
    label_mode='int',                                    # 'int' → sparse_categorical_crossentropy, 'categorical' → 원핫
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f'{DATA_DIR}/train',
    validation_split=0.2, subset='validation', seed=42,
    image_size=IMG_SIZE, batch_size=32, label_mode='int',
)
class_names = train_ds.class_names; print(class_names)

# 픽셀 0~255 → 0~1 (전이학습 모델은 각 모델 preprocess_input 사용)
norm = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (norm(x), y)).prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.map(lambda x, y: (norm(x), y)).prefetch(tf.data.AUTOTUNE)

# numpy 배열이 필요하면 (데이터가 작을 때만)
# X = np.concatenate([x for x, y in train_ds]); y = np.concatenate([y for x, y in train_ds])
```

**⑤ zip 파일 (Drive에 압축 파일로 있을 때)**

```python
!unzip -q "/content/drive/MyDrive/Colab Notebooks/data/images.zip" -d /content/data   # 로컬로 풀기 (Drive에서 바로 읽는 것보다 빠름)
import os; print(os.listdir('/content/data'))
# 이후 ④에서 경로를 '/content/data/...' 로
```

**⑥ numpy 파일 (.npy, .npz)**

```python
import numpy as np
X = np.load(f'{DATA_DIR}/X.npy'); y = np.load(f'{DATA_DIR}/y.npy')
# d = np.load(f'{DATA_DIR}/data.npz'); print(d.files); X, y = d['x'], d['y']
print(X.shape, X.dtype, y.shape)
```

**⑦ 이미지 한 장 / 여러 장 직접 읽기 (VLM, 예측용)**

```python
from PIL import Image
import glob
img = Image.open(f'{DATA_DIR}/cat.jpg').convert('RGB')          # 한 장
paths = sorted(glob.glob(f'{DATA_DIR}/images/*.jpg'))           # 여러 장
imgs = [Image.open(p).convert('RGB') for p in paths]
arr = np.stack([np.array(i.resize((128, 128))) for i in imgs])  # (N, 128, 128, 3) 배열로
```

**⑧ 내 컴퓨터에서 업로드 (Drive 안 쓸 때)**

```python
from google.colab import files
uploaded = files.upload()                    # 파일 선택 창
fname = next(iter(uploaded)); print(fname)
df = pd.read_csv(fname)                      # 이미지면 Image.open(fname), zip이면 !unzip -q {fname}
```

**⑨ 내장 데이터셋 (파일 없이 바로)**

```python
from tensorflow.keras.datasets import mnist, fashion_mnist, cifar10, cifar100, imdb, reuters
(X_train, y_train), (X_test, y_test) = cifar10.load_data()     # 이미 train/test로 나뉘어 있음
y_train, y_test = y_train.ravel(), y_test.ravel()              # cifar는 (N,1) → (N,)
# (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)

from sklearn.datasets import load_breast_cancer, load_iris, load_wine, load_diabetes, fetch_california_housing
data = load_breast_cancer(); X, y = data.data, data.target; print(data.feature_names, data.target_names)
```

> 불러온 다음 나누기는 [4-1](#4-1-랜덤-622-분할-train_test_split-두-번-표이미지텍스트) (랜덤), 시계열은 [4-2](#4-2-시간-순서-분할-시계열-chronological-split-shuffle-금지) (시간 순서).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>


### 3-1. Keras 내장 데이터셋 불러오기 (mnist, fashion_mnist, cifar10, cifar100, imdb, reuters)

| 데이터 | 코드 | x shape | y |
|---|---|---|---|
| MNIST 손글씨 | `keras.datasets.mnist.load_data()` | (60000, 28, 28) uint8 | (60000,) 0~9 |
| Fashion-MNIST | `keras.datasets.fashion_mnist.load_data()` | (60000, 28, 28) | (60000,) 0~9 |
| CIFAR-10 | `keras.datasets.cifar10.load_data()` | (50000, 32, 32, 3) | **(50000, 1)** 0~9 |
| CIFAR-100 | `keras.datasets.cifar100.load_data(label_mode='fine')` | (50000, 32, 32, 3) | (50000, 1) 0~99 |
| IMDB 리뷰 | `keras.datasets.imdb.load_data(num_words=10000)` | 길이 다른 정수 리스트 25000개 | (25000,) 0/1 |
| Reuters 뉴스 | `keras.datasets.reuters.load_data(num_words=10000)` | 정수 리스트 8982개 | (8982,) 0~45 |

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train = y_train.squeeze()      # CIFAR 라벨은 (N, 1) → (N,) 로 펴 두면 편함
y_test = y_test.squeeze()
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

class_names_mnist = [str(i) for i in range(10)]
class_names_fashion = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
class_names_cifar10 = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-2. CSV 불러오기 (수업 GitHub URL, Google Drive, 업로드)

```python
# 수업 GitHub raw 주소 (Drive 없이 바로)
BASE = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/"
df = pd.read_csv(BASE + "ETTh1.csv")              # 시계열: date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT (17420행)
# df = pd.read_csv(BASE + "datasetIRB2400.csv")   # 로봇팔 역기구학

# Google Drive
from google.colab import drive
drive.mount('/content/drive')
df = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/data/concrete.csv')

# 내 컴퓨터에서 업로드
from google.colab import files
uploaded = files.upload()                          # 파일 선택 창
df = pd.read_csv(next(iter(uploaded)))             # 올린 첫 파일 이름으로 읽기

print(df.shape); print(df.head()); print(df.isna().sum())
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-3. 수업 데이터 URL (ETTh1, IRB2400 등)

**사용처**: 시계열(ETTh1), 역기구학(IRB2400) 실습. Drive 마운트 없이 GitHub raw 주소로 바로 읽습니다.

```python
BASE = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/"
df_etth1 = pd.read_csv(BASE + "ETTh1.csv")            # 전력 변압기 시계열 (date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT)
df_irb   = pd.read_csv(BASE + "datasetIRB2400.csv")   # 로봇팔 IRB2400 (x,y,z,yaw,pitch,roll, q1~q6)
print(df_etth1.shape, df_irb.shape)
```

```python
# Google Drive에 있는 파일을 쓸 때
from google.colab import drive
drive.mount('/content/drive')
df = pd.read_csv('/content/drive/MyDrive/파일이름.csv')
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-4. [CNN] 데이터 준비 (MNIST load_data, 픽셀 값 확인, imshow)

**검색 키워드:** mnist.load_data, 데이터 불러오기, 픽셀 출력, imshow, cmap gray, Greys, X_train[59999]

**사용처:** 실습 시작, 데이터 크기와 모양을 확인할 때 → **목적:** shape `(60000, 28, 28)`, dtype `uint8`, 값 범위 0~255를 눈으로 확인해 이후 전처리를 결정합니다.

```python
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

(X_train, y_train), (X_test, y_test) = mnist.load_data()   # NumPy 배열 4개 반환

print('Train size:', X_train.shape[0])     # 60000
print('Test size:', X_test.shape[0])       # 10000
print(X_train.shape)                       # (60000, 28, 28)
print(X_test.shape)                        # (10000, 28, 28)
print(X_train.dtype, X_train.min(), X_train.max())   # uint8 0 255
print(np.bincount(y_train))                # 클래스별 개수 (대략 6000개씩)

# 첫 번째, 마지막 학습 이미지 (Lab3 PDF 5쪽)
plt.imshow(X_train[0], cmap='gray')        # 검은 배경에 흰 글씨 (값이 클수록 흰색)
plt.show()
plt.imshow(X_train[59999], cmap='Greys')   # 'Greys'는 반대: 값이 클수록 검은색 → 흰 배경에 검은 글씨
plt.show()

# 픽셀 값 행렬로 보기 (PDF 6쪽, 노트북 1.2)
image = X_train[0]
for row in image:
    print(" ".join(f"{value:3d}" for value in row))   # :3d → 3칸 폭 정수
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-5. [CIFAR-10 TensorBoard] 데이터 준비 (cifar10.load_data, class_names, 2x5 샘플 시각화)

**검색 키워드:** cifar10, load_data, class_names, 샘플 이미지, subplots(2, 5), y_train[i, 0]

**사용처:** 실습 시작 → **목적:** CIFAR-10이 MNIST와 다른 점(RGB 3채널, 32×32, 라벨 shape `(N, 1)`)을 확인합니다.

```python
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10

(X_train, y_train), (X_test, y_test) = cifar10.load_data()
class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

print("X_train:", X_train.shape, X_train.dtype)   # (50000, 32, 32, 3) uint8
print("y_train:", y_train.shape)                  # (50000, 1)
print(np.bincount(y_train.ravel()))               # 클래스마다 5000장 (균형)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i])
    ax.set_title(class_names[int(y_train[i, 0])])
    ax.axis("off")
plt.tight_layout()
plt.show()

# PDF 26쪽: 첫 장과 마지막 장
plt.imshow(X_train[0]); plt.show()
plt.imshow(X_train[49999]); plt.show()
```

보충: 클래스마다 한 장씩

```python
fig, axes = plt.subplots(1, 10, figsize=(15, 2))
for c, ax in enumerate(axes):
    idx = np.where(y_train.ravel() == c)[0][0]       # 클래스 c의 첫 샘플
    ax.imshow(X_train[idx]); ax.set_title(class_names[c], fontsize=8); ax.axis("off")
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-6. [LSTM 텍스트] 데이터 준비 (imdb.load_data, num_words)

**검색 키워드:** imdb.load_data, num_words, start_char, oov_char, index_from, 리뷰 길이

**사용처:** Keras 내장 IMDB로 시작할 때 → **목적:** 정수 ID 시퀀스와 0/1 라벨을 받고, 리뷰 길이 분포를 확인해 `MAX_LEN`을 정함

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb

VOCAB_SIZE = 10_000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

print(type(X_train), X_train.shape, X_train.dtype)   # numpy.ndarray (25000,) object (리스트들의 배열)
print(y_train.shape, np.bincount(y_train))           # (25000,) [12500 12500] 긍정/부정 반반
lengths = np.array([len(r) for r in X_train])        # 리뷰마다 토큰 수
print("mean:", lengths.mean(), "median:", np.median(lengths), "max:", lengths.max())
print("200 이하 비율:", (lengths <= 200).mean())       # MAX_LEN=200이 몇 %를 자르지 않고 담는지
# load_data 기본값: start_char=1 (리뷰 시작), oov_char=2 (어휘 밖 단어), index_from=3 (실제 단어는 3부터)
# 그래서 0=PAD, 1=START, 2=OOV, 3 이상이 실제 단어
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-7. [ViT 전이학습] 데이터 준비 (load_dataset cifar10, select, 라벨 이름)

**검색 키워드:** load_dataset cifar10, select range, features names, CIFAR-10 클래스 이름

**사용처:** HF 데이터셋에서 일부만 쓸 때 → **목적:** 데이터 구조와 라벨 이름 확인

```python
from datasets import load_dataset
dataset = load_dataset("cifar10")
print(dataset)                                   # train 50000, test 10000 / features: img, label
label_names = dataset["train"].features["label"].names
print(label_names)   # ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

ex = dataset["train"][0]
print(type(ex["img"]), ex["img"].size, ex["label"])   # PIL.Image (32, 32) 정수
small_train = dataset["train"].select(range(1000))    # 앞 1,000개만
small_val = dataset["test"].select(range(200))
print(np.bincount(small_train["label"], minlength=10))   # 클래스별 개수 (대략 100개씩)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-8. [IK Transformer] 데이터 준비 (Drive 마운트 / URL, 입력과 목표 열)

**검색 키워드:** datasetIRB2400 불러오기, drive.mount, raw.githubusercontent, pose_columns, joint_columns

**사용처:** 실습 시작 → **목적:** CSV를 읽고 입력 6열, 목표 6열을 float32 배열로

```python
import numpy as np
import pandas as pd

# 방법 1: Drive
# from google.colab import drive
# drive.mount("/content/drive")
# csv_path = "/content/drive/MyDrive/Colab Notebooks/data/datasetIRB2400.csv"
# 방법 2: 수업 GitHub (Drive 없이)
csv_path = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/datasetIRB2400.csv"
df = pd.read_csv(csv_path)
print(df.shape)                       # (300000, 18)
print(df.columns.tolist())            # x..roll, q1_in..q6_in, q1_out..q6_out

pose_columns = ["x", "y", "z", "yaw", "pitch", "roll"]
joint_columns = ["q1_out", "q2_out", "q3_out", "q4_out", "q5_out", "q6_out"]
X = df[pose_columns].values.astype("float32")
Y = df[joint_columns].values.astype("float32")
print(df[joint_columns].describe().loc[["mean", "std", "min", "max"]].round(3))
# 직접 확인한 값: std q1 1.816, q2 1.055, q3 0.629, q4 2.020, q5 1.209, q6 4.028
#                범위 q6 −6.98 ~ 6.98 (≈ ±2π), q4 −3.49 ~ 3.49, q3 −1.13 ~ 1.05

# 같은 pose가 20행씩 반복되는지 확인
same_as_prev = np.all(X[1:] == X[:-1], axis=1)
print("직전 행과 pose가 같은 비율:", same_as_prev.mean())      # 약 0.95 (20행 중 19행)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-9. [시계열 Decoder] 데이터 준비 (ETTh1 로드, OT 열)

**사용처:** 셀 1. **목적:** OT를 `(N, 1)` 2차원 float32로 꺼냅니다(StandardScaler는 2차원 입력 필요).

```python
import numpy as np
import pandas as pd

DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'
# Drive 사용 시: from google.colab import drive; drive.mount('/content/drive')
# DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)
print(df.shape)                                        # (17420, 8)
print(df.isna().sum())                                 # 결측 없음
ot = df[['OT']].values.astype('float32')               # (17420, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-10. [시계열 Enc-Dec] 데이터 준비 (target OT와 보조변수 6개 분리)

**사용처:** 셀 2. **목적:** encoder 입력(보조변수)과 decoder 입력(OT)을 따로 꺼냅니다. `date`는 문자열이라 반드시 뺍니다.

```python
import numpy as np
import pandas as pd

DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'
df = pd.read_csv(DATA_PATH)

target_column = 'OT'
aux_columns = [c for c in df.columns if c not in ['date', target_column]]
print(aux_columns)                                     # ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL']

ot = df[[target_column]].values.astype('float32')      # (17420, 1)
aux = df[aux_columns].values.astype('float32')         # (17420, 6)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-11. [시계열 Patch] 데이터 준비, chronological split, 스케일링

**사용처:** 셀 2~3. **목적:** FS1은 OT 1열, FS2는 7열을 train 통계로 표준화합니다(FS3는 하지 않음).

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'
df = pd.read_csv(DATA_PATH)

CHANNELS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']   # FS1이면 ['OT']
values = df[CHANNELS].values.astype('float32')
LOOKBACK, PRED_LEN, NUM_CHANNELS = 96, 24, len(CHANNELS)

n = len(values)
train_end, val_end = int(n * 0.70), int(n * 0.85)
scaler = StandardScaler()
train_scaled = scaler.fit_transform(values[:train_end])
val_scaled = scaler.transform(values[train_end:val_end])
test_scaled = scaler.transform(values[val_end:])
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-12. [I-JEPA] 데이터 준비 (CIFAR-10 load, 정규화, 라벨 squeeze)

**사용처:** 셀 0~1. 시험에서 데이터셋만 바꿀 때 이 블록만 고칩니다.
**목적:** 사전학습은 이미지만, Linear Probe는 이미지+라벨을 쓰므로 둘 다 준비합니다.
**검색 키워드:** cifar10 load_data, squeeze, 정규화, 255, 하이퍼파라미터, 설정값

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
tf.keras.utils.set_random_seed(SEED)       # 시드 고정
np.random.seed(SEED)

IMAGE_SIZE = 32                            # 이미지 한 변
PATCH_SIZE = 4                             # patch 한 변
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE       # 8
NUM_PATCHES = GRID_SIZE * GRID_SIZE        # 64
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3    # 48 (채널 3)

EMBED_DIM = 64                             # D
NUM_HEADS = 4                              # head 수
FF_DIM = 128                               # FFN 은닉
ENCODER_DEPTH = 2                          # 블록 수

TARGET_BLOCK = 3                           # target block 한 변
EMA_MOMENTUM = 0.99                        # EMA m

SSL_TRAIN_SAMPLES = 10000
SSL_BATCH_SIZE = 128
SSL_EPOCHS = 5
SSL_LR = 1e-3

PROBE_TRAIN_SAMPLES = 10000
PROBE_TEST_SAMPLES = 5000
PROBE_EPOCHS = 10

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
x_train = x_train.astype("float32") / 255.0   # (50000, 32, 32, 3) float32 0~1
x_test = x_test.astype("float32") / 255.0     # (10000, 32, 32, 3)
y_train = y_train.squeeze()                   # (50000,)
y_test = y_test.squeeze()                     # (10000,)

# 사전학습용 tf.data (이미지만)
x_ssl = x_train[:SSL_TRAIN_SAMPLES]
ssl_dataset = (
    tf.data.Dataset.from_tensor_slices(x_ssl)
    .shuffle(SSL_TRAIN_SAMPLES, seed=SEED)
    .batch(SSL_BATCH_SIZE, drop_remainder=True)   # 10000 // 128 = 78 배치
    .prefetch(tf.data.AUTOTUNE)
)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-13. [VLM] 이미지 불러오기 모음 (URL, 업로드, Google Drive, 여러 장, PIL)

**사용처:** 세 실습 모두 첫 단계. 시험에서 "주어진 이미지/URL로 해 보라"면 여기서 골라 씁니다.
**목적:** 어떤 방법이든 최종적으로 **`PIL.Image` RGB 객체 `image`** 를 만들면 이후 코드가 그대로 동작합니다.
**검색 키워드:** 이미지 불러오기, image_url, requests, BytesIO, Image.open, convert RGB, files.upload, 업로드, drive.mount, 구글 드라이브, 여러 장, display

**(a) URL에서 불러오기: 노트북 방식 두 가지**

```python
import requests
from io import BytesIO
from PIL import Image
from IPython.display import display

# 방식 1 (Lab 1): 응답 전체를 받아 BytesIO로 열기
image_url = "https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg"   # Lab 1 기본 이미지
response = requests.get(image_url)                    # HTTP GET
response.raise_for_status()                           # 404/403이면 여기서 바로 예외 → 원인 확인 쉬움
image = Image.open(BytesIO(response.content)).convert("RGB")   # bytes → PIL, RGBA/흑백도 RGB 3채널로 통일
display(image)                                        # 노트북에 이미지 표시

# 방식 2 (Lab 2, Lab 3): stream=True 로 받아 raw 파일 객체를 바로 열기
image_url = "https://images.pexels.com/photos/20620196/pexels-photo-20620196.jpeg"   # Lab 2 기본 이미지
image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
```

노트북별 기본 이미지 URL

| 노트북 | `image_url` |
|---|---|
| L21_01 CLIP/SigLIP | `https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg` |
| L21_02 BLIP | `https://images.pexels.com/photos/20620196/pexels-photo-20620196.jpeg` |
| L21_03 Florence-2 | `https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg` |

**(b) URL 불러오기: 차단(403)이나 HTML 응답에 대비한 안전한 함수**

```python
import requests
from io import BytesIO
from PIL import Image

def load_image_from_url(url, timeout=20):
    headers = {"User-Agent": "Mozilla/5.0"}                      # 일부 사이트는 python-requests 기본 UA를 403으로 막음
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()                                         # 4xx/5xx면 예외
    ctype = r.headers.get("content-type", "")
    if "image" not in ctype:                                     # 이미지가 아니라 HTML 페이지 주소를 넣은 경우
        raise ValueError(f"이미지가 아닌 응답입니다: {ctype}. 이미지 파일 주소(.jpg/.png)를 넣으세요.")
    return Image.open(BytesIO(r.content)).convert("RGB")

image = load_image_from_url("https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg")
print(image.size)                                                # (가로, 세로) 순서
```

**(c) 내 컴퓨터에서 업로드 (Colab)**

```python
from google.colab import files
from io import BytesIO
from PIL import Image

uploaded = files.upload()                              # 파일 선택 창 → {파일이름: bytes}
fname = next(iter(uploaded))                           # 첫 번째 파일 이름
image = Image.open(BytesIO(uploaded[fname])).convert("RGB")
print(fname, image.size)

# 여러 장 업로드했으면
images = [Image.open(BytesIO(b)).convert("RGB") for b in uploaded.values()]
```

**(d) Google Drive에서 불러오기**

```python
from google.colab import drive
from PIL import Image

drive.mount("/content/drive")                          # 처음 한 번 권한 허용
image = Image.open("/content/drive/MyDrive/images/test.jpg").convert("RGB")   # 경로는 본인 Drive에 맞게

# 폴더 안의 jpg/png 전부
import glob
paths = sorted(glob.glob("/content/drive/MyDrive/images/*.jpg") + glob.glob("/content/drive/MyDrive/images/*.png"))
images = [Image.open(p).convert("RGB") for p in paths]
```

**(e) 여러 URL 한 번에 + 격자 표시**

```python
import matplotlib.pyplot as plt

urls = [
    "https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg",
    "https://images.pexels.com/photos/20620196/pexels-photo-20620196.jpeg",
    "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg",
]
images = [load_image_from_url(u) for u in urls]       # (b)의 함수 사용

plt.figure(figsize=(4 * len(images), 4))
for i, im in enumerate(images):
    plt.subplot(1, len(images), i + 1)
    plt.imshow(im); plt.axis("off"); plt.title(f"image {i}")
plt.show()
```

**(f) numpy 배열 / Keras 데이터셋 이미지를 PIL로 (CIFAR-10 등)**

```python
import numpy as np
from PIL import Image

arr = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)   # 예: x_test[0] (uint8, 0~255)
image = Image.fromarray(arr).convert("RGB")                     # float(0~1)이면 (arr * 255).astype(np.uint8) 먼저
image = image.resize((224, 224))                                # 보기용 확대 (processor가 알아서 resize하므로 필수 아님)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-14. [VLM] CLIP 로드와 이미지 전처리 (clip.load, clip_preprocess)

**사용처:** CLIP으로 무엇이든 하기 전 → **목적:** 모델과 그 모델 전용 전처리 함수를 함께 받음

```python
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

image_input = clip_preprocess(image).unsqueeze(0).to(device)   # (1, 3, 224, 224)
print(image_input.shape)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-15. [VLM] 모델 로드 (기본 / fp16 / large)

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM

model_name = "microsoft/Florence-2-base-ft"        # large: "microsoft/Florence-2-large-ft"
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(model_name, trust_remote_code=True, device_map="auto")
model.eval()

# 참고: GPU 메모리를 아끼려면 fp16으로 (이때 입력도 fp16으로 바꿔야 함)
# model = AutoModelForMultimodalLM.from_pretrained(model_name, trust_remote_code=True,
#                                                  device_map="auto", torch_dtype=torch.float16)
# inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device, torch.float16)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 3-16. [VQ-VAE] 데이터 준비 (Fashion-MNIST, expand_dims, class_names)

**사용처:** 셀 0~1. 데이터셋을 바꿀 때 이 블록만 고칩니다.
**목적:** Conv2D 입력은 4차원 (N, H, W, C)이어야 해서 흑백 이미지에 채널 축을 붙입니다.
**검색 키워드:** fashion_mnist load_data, expand_dims, class_names, 샘플 이미지 보기

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
LATENT_DIM = 32
NUM_CODES = 64
COMMITMENT_COST = 0.25
BATCH_SIZE = 128
EPOCHS = 10
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)   # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)     # (10000, 28, 28, 1)

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

plt.figure(figsize=(10, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[i].squeeze(), cmap="gray")
    plt.title(class_names[y_train[i]], fontsize=8)
    plt.axis("off")
plt.tight_layout(); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 4. 전처리 (분할, 스케일링, 원핫, 패딩, 윈도우, patch)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-1. 랜덤 6:2:2 분할 (train_test_split 두 번, 표/이미지/텍스트)

```python
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)
print(f'{len(X_train)/len(X):.0%} : {len(X_val)/len(X):.0%} : {len(X_test)/len(X):.0%}')   # 60% : 20% : 20%
```

- 분류면 두 번 모두 `stratify=` 를 넣어 클래스 비율을 유지합니다(`stratify=y`, `stratify=y_train_val`).
- 이미지 데이터셋처럼 **train/test가 이미 나뉘어 있으면** train에서 val만 떼어 냅니다.

```python
# Keras 내장 데이터: test는 그대로 두고 train을 8:2로 → train/val
x_tr, x_val, y_tr, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-2. 시간 순서 분할 (시계열, chronological split, shuffle 금지)

```python
n = len(values)
train_end = int(n * 0.7)                   # 수업 시계열 실습은 70 : 15 : 15
val_end = int(n * 0.85)
train_raw = values[:train_end]
val_raw = values[train_end:val_end]
test_raw = values[val_end:]
# 6:2:2 를 요구하면 0.6, 0.8 로 바꿈
```

시계열은 `train_test_split`을 쓰지 않습니다(섞이면 미래 정보가 학습에 들어감). 분할 **후에** 윈도우를 만들고, 스케일러는 train 구간으로만 fit 합니다. 시계열 윈도우 만들기는 이 장 아래쪽 [시계열] 절들을 보세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-3. validation_data vs validation_split (중간고사 감점 포인트)

| 방법 | 검증에 쓰이는 데이터 | 언제 |
|---|---|---|
| `validation_data=(X_val, y_val)` | 직접 나눈 val | **문제에서 6:2:2 등 val을 나누라고 하면 항상 이것** |
| `validation_split=0.2` | train 배열의 **뒤쪽 20%** (섞기 전에 자름) | val을 따로 안 나눴을 때 (수업 CNN, LSTM 노트북) |

수업 노트북 완성 예시에 `validation_split`이 있어도, 문제에서 val을 나누라고 하면 `validation_data`로 바꿉니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-4. 스케일링 규칙 (StandardScaler, MinMaxScaler, 이미지 /255)

| 데이터 | 방법 | y 스케일링 |
|---|---|---|
| 표 데이터 X | `StandardScaler` train fit → val/test transform | 회귀만 선택(하면 복원 필수), **분류는 절대 안 함** |
| 이미지 | `x.astype('float32') / 255.0` (0~1). GAN tanh 출력이면 `(x - 127.5) / 127.5` (-1~1) | 분류 라벨 그대로 |
| 텍스트 정수 시퀀스 | 스케일링 안 함 (정수 인덱스 그대로 Embedding에) | 그대로 |
| 시계열 | train 구간으로 fit, 2차원 입력 `(N, 특성수)` | 같은 scaler 또는 target 전용 scaler로 복원 |

```python
# 열 하나만 스케일링할 때 2차원 유지가 핵심
ot = df[['OT']].values.astype('float32')          # (N, 1)  대괄호 2개
scaler = StandardScaler().fit(ot[:train_end])

# 3차원 배열(N, T, F)을 특성별로 스케일링
N, T, F = X_train.shape
sc = StandardScaler().fit(X_train.reshape(-1, F))
X_train = sc.transform(X_train.reshape(-1, F)).reshape(N, T, F)
X_test = sc.transform(X_test.reshape(-1, F)).reshape(X_test.shape)

# 예측값 복원: (N, H) → (N*H, 1) → inverse → (N, H)
y_pred_real = scaler.inverse_transform(y_pred.reshape(-1, 1)).reshape(y_pred.shape)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-5. [CNN] 전처리 (스케일링 /255, 원핫 to_categorical, reshape flatten / channel)

**검색 키워드:** 정규화, scaling, /255, astype float32, to_categorical, 원핫, one-hot, reshape(-1, 784), reshape(-1, 28, 28, 1), 채널 축, expand_dims

**사용처:** 모델에 넣기 직전 → **목적:** (1) 0~1 스케일로 학습 안정화, (2) `categorical_crossentropy`에 맞게 라벨을 원핫으로, (3) FC는 1차원, CNN은 채널 축이 있는 4차원으로 모양 맞추기.

```python
from tensorflow.keras.utils import to_categorical

# 1) 입력 스케일링: 0~255 → 0~1
X_train = X_train.astype("float32") / 255.0          # uint8로 나누면 float64가 되므로 먼저 float32
X_test = X_test.astype("float32") / 255.0

# 2) 라벨 원핫
y_train_onehot = to_categorical(y_train, 10)         # (60000, 10)
y_test_onehot = to_categorical(y_test, 10)           # (10000, 10)
print("Original label:", y_train[0])                 # 5
print("One-hot label:", y_train_onehot[0])           # [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]

# 3-a) FC용: 펼치기 28×28 → 784
X_train_fc = X_train.reshape(-1, 28 * 28)            # (60000, 784)
X_test_fc = X_test.reshape(-1, 28 * 28)              # (10000, 784)

# 3-b) CNN용: 채널 축 추가 (28, 28) → (28, 28, 1)
X_train_cnn = X_train.reshape(-1, 28, 28, 1)         # (60000, 28, 28, 1)
X_test_cnn = X_test.reshape(-1, 28, 28, 1)
# 같은 결과: X_train[..., np.newaxis] 또는 np.expand_dims(X_train, -1)
```

> 노트북은 변수 이름을 나누지 않고 `X_train`을 `(60000,784)` → `(60000,28,28,1)` 로 **덮어씁니다**. 셀을 순서 없이 다시 실행하면 shape가 꼬이니, 위처럼 `_fc`, `_cnn` 으로 나눠 두면 안전합니다.

**라벨 형태와 손실 짝**

| 라벨 형태 | shape | 손실 |
|---|---|---|
| 원핫 (노트북 방식) | `(N, 10)` | `categorical_crossentropy` |
| 정수 그대로 | `(N,)` 또는 `(N, 1)` | `sparse_categorical_crossentropy` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-6. [CIFAR-10 TensorBoard] 전처리 (스케일링 /255, to_categorical, 라벨 덮어쓰기)

**검색 키워드:** CIFAR 전처리, /255, to_categorical (N,1), 원핫, 라벨 덮어쓰기

**사용처:** 모델 학습 전 → **목적:** 0~1 스케일, 원핫 라벨. CIFAR-10은 이미 채널 축이 있어 reshape가 필요 없습니다.

```python
from tensorflow.keras.utils import to_categorical

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

y_train = to_categorical(y_train, 10)       # (50000, 1) → (50000, 10)
y_test = to_categorical(y_test, 10)         # (10000, 1) → (10000, 10)

print("X_train:", X_train.shape)            # (50000, 32, 32, 3)
print("y_train:", y_train.shape)            # (50000, 10)
```

> 주의: 노트북은 `y_train`, `y_test`를 원핫으로 **덮어씁니다**. 이 셀을 두 번 실행하면 `(50000, 10, 10)`이 되어 학습 때 shape 오류가 납니다. 정수 라벨이 다시 필요하면 `y_true = np.argmax(y_test, axis=1)`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-7. [LSTM 텍스트] ID → 단어로 되돌리기 (get_word_index, decode)

**검색 키워드:** get_word_index, 리뷰 복원, decode review, 단어 사전, word_index

**사용처:** "첫 리뷰를 단어로 출력하시오" → **목적:** `index_from=3` 오프셋을 반영해 ID를 단어로 바꿈

```python
from tensorflow.keras.datasets import imdb

word_index = imdb.get_word_index()                    # {'the': 1, 'and': 2, ...} (오프셋 적용 전)
index_word = {i + 3: w for w, i in word_index.items()}  # load_data가 3을 더했으므로 +3
index_word[0] = "<PAD>"
index_word[1] = "<START>"
index_word[2] = "<OOV>"

def decode_review(ids):
    # ids: 정수 시퀀스 (패딩 전/후 모두 가능)
    return " ".join(index_word.get(int(i), "?") for i in ids if int(i) != 0)

print(decode_review(X_train[0])[:300])               # 첫 리뷰 앞부분
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-8. [LSTM 텍스트] 전처리 (pad_sequences 옵션 정리)

**검색 키워드:** pad_sequences, padding post pre, truncating, maxlen, value, 패딩, 자르기

**사용처:** 길이가 다른 시퀀스로 배치를 만들어야 할 때 → **목적:** `(N, MAX_LEN)` 정수 행렬로 통일

```python
from tensorflow.keras.preprocessing.sequence import pad_sequences
# Keras 3에서는 from keras.utils import pad_sequences 도 같은 함수

MAX_LEN = 200
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")
print(X_train.shape, X_train.dtype)                  # (25000, 200) int32

# 옵션 비교 (작은 예)
demo = [[5, 6, 7], [1, 2, 3, 4, 5, 6]]
print(pad_sequences(demo, maxlen=4))                                     # 기본값 pre/pre
# [[0 5 6 7]   ← 앞에 0
#  [3 4 5 6]]  ← 앞을 잘라냄
print(pad_sequences(demo, maxlen=4, padding="post", truncating="post"))  # 노트북 설정
# [[5 6 7 0]   ← 뒤에 0
#  [1 2 3 4]]  ← 뒤를 잘라냄
print(pad_sequences(demo, maxlen=4, value=-1))                           # 0 대신 -1로 채우기
```

| 옵션 | 기본값 | 노트북 | 의미 |
|---|---|---|---|
| `maxlen` | 가장 긴 시퀀스 | 200 | 출력 길이 |
| `padding` | `"pre"` | `"post"` | 0을 앞(pre) / 뒤(post)에 채움 |
| `truncating` | `"pre"` | `"post"` | 긴 시퀀스의 앞(pre) / 뒤(post)를 자름 |
| `value` | 0 | 0 | 채우는 값 (`mask_zero=True`면 반드시 0) |
| `dtype` | `"int32"` | 기본 | 출력 dtype |

> `padding="post"`인데 `mask_zero=False`이면 LSTM이 리뷰 뒤의 0을 수십~백여 번 읽고 나서 마지막 hidden state를 냅니다. 그래서 post padding에는 `mask_zero=True`가 짝입니다. mask를 안 쓸 거면 `padding="pre"`가 유리합니다 (실제 단어가 마지막에 위치).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-9. [Transformer 텍스트] 데이터 준비, 전처리 (IMDB / Reuters pad_sequences)

**검색 키워드:** reuters.load_data, imdb.load_data, NUM_CLASSES, 46 classes, 클래스 분포

**사용처:** 두 데이터셋을 같은 형식 `(N, 200)`으로 만들 때 → **목적:** 같은 모델에 넣기 위해 길이와 어휘를 통일

```python
import numpy as np
from tensorflow.keras.datasets import imdb, reuters
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE, MAX_LEN = 10000, 200

def load_text(dataset):
    # dataset: imdb 또는 reuters 모듈. 같은 전처리로 (N, MAX_LEN) 반환
    (Xtr, ytr), (Xte, yte) = dataset.load_data(num_words=VOCAB_SIZE)
    Xtr = pad_sequences(Xtr, maxlen=MAX_LEN, padding="post", truncating="post")
    Xte = pad_sequences(Xte, maxlen=MAX_LEN, padding="post", truncating="post")
    return Xtr, ytr, Xte, yte

X_train, y_train, X_test, y_test = load_text(imdb)
X_train_r, y_train_r, X_test_r, y_test_r = load_text(reuters)
NUM_CLASSES = int(np.max(y_train_r)) + 1
print(X_train.shape, X_train_r.shape, NUM_CLASSES)        # (25000, 200) (8982, 200) 46

# Reuters는 클래스 불균형이 큼 → 정확도만 보지 말고 분포도 확인
counts = np.bincount(y_train_r, minlength=NUM_CLASSES)
print("가장 많은 클래스:", counts.argmax(), counts.max(), "/", len(y_train_r))
print("다수 클래스만 찍었을 때 test 정확도:", np.mean(y_test_r == counts.argmax()))
print("PAD 비율(IMDB):", np.mean(X_train == 0))           # 0이 차지하는 비율 → mask가 중요한 이유
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-10. [ViT 전이학습] 전처리 (ViTImageProcessor, map, to_tf_dataset)

**검색 키워드:** ViTImageProcessor, processor 출력 shape, pixel_values, map transform, tf.data from_tensor_slices

**사용처:** 사전학습 모델에 넣기 전 → **목적:** 사전학습 때와 **같은 크기, 같은 정규화**로 변환하고, 채널 우선 `(3, 224, 224)` 배열로 tf.data 구성

```python
from transformers import ViTImageProcessor
checkpoint = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(checkpoint)
print(processor.size, processor.image_mean, processor.image_std)   # {'height':224,'width':224} [0.5,0.5,0.5] [0.5,0.5,0.5]

one = processor(images=dataset["train"][0]["img"], return_tensors="np")
print(one["pixel_values"].shape, one["pixel_values"].min(), one["pixel_values"].max())  # (1, 3, 224, 224) 약 -1 ~ 1

def transform(example):
    inputs = processor(images=example["img"], return_tensors="np")
    inputs["label"] = example["label"]
    return inputs

train_data = dataset["train"].select(range(1000)).map(transform)
val_data = dataset["test"].select(range(200)).map(transform)

def to_tf_dataset(data):
    pixel_values = np.stack([x["pixel_values"][0] for x in data])
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)
    return (tf.data.Dataset.from_tensor_slices(({"pixel_values": pixel_values}, labels))
            .shuffle(len(labels), seed=42).batch(16).prefetch(tf.data.AUTOTUNE))

train_tfds = to_tf_dataset(train_data)
val_tfds = to_tf_dataset(val_data)
xb, yb = next(iter(train_tfds))
print(xb["pixel_values"].shape, yb.shape)        # (16, 3, 224, 224) (16,)
# 메모리: 1,000장 × 3×224×224 × 4바이트 ≈ 0.6GB. 장수를 늘리면 5-8-3의 on-the-fly 전처리 사용
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-11. [ViT 전이학습] transform(example) (processor를 샘플마다 적용)

**검색 키워드:** transform 함수, processor return_tensors np, datasets map

| 항목 | 내용 |
|---|---|
| 인자 | `example`: HF 데이터셋의 샘플 하나 `{"img": PIL.Image(32×32), "label": int}` |
| 반환 | `{"pixel_values": (1, 3, 224, 224) 배열, "label": int}` |
| 내부 | resize(224×224, bilinear) → x/255 → (x − 0.5)/0.5 → HWC를 CHW로 |
| 수식 | pixel' = (pixel/255 − 0.5) / 0.5 = 2·pixel/255 − 1 ∈ [−1, 1] |

`map(transform)`은 반환한 dict를 새 열로 저장합니다. 저장될 때 numpy 배열이 중첩 리스트로 바뀌므로 `to_tf_dataset`에서 `np.stack`으로 다시 배열로 만듭니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-12. [ViT 전이학습] to_tf_dataset(data) (dict 입력 + 정수 라벨)

**검색 키워드:** to_tf_dataset, from_tensor_slices dict, pixel_values 키, shuffle batch prefetch

| 항목 | 내용 |
|---|---|
| 인자 | `data`: `map(transform)`이 끝난 HF Dataset |
| 반환 | `tf.data.Dataset`, 원소 `({"pixel_values": (16, 3, 224, 224)}, (16,))` |
| 키 이름 | `"pixel_values"`는 `TFViTForImageClassification.call`의 인자 이름. 다르면 오류 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-13. [IK Transformer] 전처리 (시간 순서 분할, train에만 fit한 StandardScaler)

**검색 키워드:** chronological split, 시간순 분할, 70 15 15, StandardScaler train fit, 누수 방지

**사용처:** 윈도우를 만들기 전에 → **목적:** 섞지 않고 순서대로 나누고, 통계는 train에서만 계산

```python
from sklearn.preprocessing import StandardScaler

n = len(X)
train_end, val_end = int(n * 0.70), int(n * 0.85)
X_train_raw, Y_train_raw = X[:train_end], Y[:train_end]
X_val_raw, Y_val_raw = X[train_end:val_end], Y[train_end:val_end]
X_test_raw, Y_test_raw = X[val_end:], Y[val_end:]

scaler_X, scaler_Y = StandardScaler(), StandardScaler()
X_train = scaler_X.fit_transform(X_train_raw).astype("float32")
Y_train = scaler_Y.fit_transform(Y_train_raw).astype("float32")
X_val, Y_val = scaler_X.transform(X_val_raw).astype("float32"), scaler_Y.transform(Y_val_raw).astype("float32")
X_test, Y_test = scaler_X.transform(X_test_raw).astype("float32"), scaler_Y.transform(Y_test_raw).astype("float32")
print(X_train.mean(0).round(3), X_train.std(0).round(3))    # 약 0, 1
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-14. [IK Transformer] 슬라이딩 윈도우 (create_sequences, TIME_STEPS=30)

**검색 키워드:** create_sequences, sliding window, 윈도우 만들기, TIME_STEPS, many-to-one 타깃

**사용처:** 표준화 후 → **목적:** `(N, 6)` → `(N−29, 30, 6)` 입력과 `(N−29, 6)` 목표

```python
TIME_STEPS = 30

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []
    for i in range(len(X) - time_steps + 1):
        Xs.append(X[i:i + time_steps])
        Ys.append(Y[i + time_steps - 1])
    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)
print(X_train.shape, Y_train.shape)        # (209971, 30, 6) (209971, 6)
# 메모리: 209,971 × 30 × 6 × 4바이트 ≈ 151MB (문제 없음)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-15. [IK Transformer] create_sequences(X, Y, time_steps) (many-to-one 윈도우)

**검색 키워드:** create_sequences 설명, 윈도우 개수, N - T + 1

| 항목 | 내용 |
|---|---|
| 인자 | `X (N, F)`, `Y (N, J)`, `time_steps T` |
| 반환 | `Xs (N−T+1, T, F)`, `Ys (N−T+1, J)` float32 |
| 규칙 | i번째 샘플: 입력 X[i : i+T], 목표 Y[i+T−1] (윈도우의 **마지막 시점** 정답) |
| PDF 15쪽 | p₁..p₃₀ → y₃₀, p₂..p₃₁ → y₃₁, p₃..p₃₂ → y₃₂ (window 30, stride 1) |
| 분할마다 따로 | 윈도우가 train/val/test 경계를 넘지 않음 → **train과 test 윈도우가 겹치지 않음** |

```python
# 작은 예로 규칙 확인 (TensorFlow 불필요)
Xd = np.arange(10, dtype="float32").reshape(5, 2)        # 5시점, 특성 2
Yd = np.arange(5, dtype="float32").reshape(5, 1) * 100   # 5시점 정답 0,100,...,400
xs, ys = create_sequences(Xd, Yd, 3)
print(xs.shape, ys.shape)          # (3, 3, 2) (3, 1)
print(xs[0].ravel(), ys[0])        # [0 1 2 3 4 5] [200.]  ← 0~2시점 입력, 2시점 정답
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-16. [시계열 Decoder] Look-back window와 horizon (lookback 96, prediction length 24)

- **Look-back(= context, lookback)**: 예측에 쓰는 과거 길이. 이 실습은 96시간입니다.
- **Horizon(= prediction length)**: 한 번에 예측할 미래 길이. 이 실습은 24시간입니다.
- 한 샘플에 필요한 연속 구간 길이 = `total_len = CONTEXT_LEN + PRED_LEN = 120`.
- 길이 L인 구간에서 만들 수 있는 윈도우 수 = `L − total_len + 1` (stride 1, 겹치는 윈도우).
  - train: 12,194 − 120 + 1 = **12,075**
  - val, test: 2,613 − 120 + 1 = **2,494**

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-17. [시계열 Decoder] Chronological split (시간 순서 분할)과 split별 윈도우

시계열은 `train_test_split`으로 섞으면 미래 정보가 학습에 들어갑니다(정보 누수). 그래서 앞 70%를 train, 다음 15%를 val, 마지막 15%를 test로 **잘라서** 씁니다. 스케일러도 train 구간 통계만 씁니다.

이 노트북은 **분할을 먼저 하고, 각 split 안에서 따로 윈도우를 만듭니다.** 그래서 split 경계를 넘는 윈도우가 처음부터 생기지 않습니다. 반대로 전체 시계열에서 윈도우를 한 번에 다 만든 뒤(`create_all_windows` 방식) **정답 구간이 각 split 안에 완전히 들어가는 윈도우만 골라 쓰는** 방법도 있습니다. 두 방법 모두 누수가 없고, 후자는 val/test 윈도우의 입력 부분이 앞 split 값을 쓸 수 있어 윈도우 수가 조금 더 많습니다. 후자 코드는 [7-11 변형 B](#10-8-시계열-decoder-변형-출제-대비-lookbackhorizon-변경-create_all_windows-분할-seasonal-baseline-등)에 있습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-18. [시계열 Decoder] Teacher forcing 입력 구성 (decoder input, shifted target)

교안 Lab4 슬라이드 "Data Preparation and Teacher Forcing":

```text
Decoder input : [x(t−95), …, x(t), x(t+1), …, x(t+23)]   길이 119
Target        : [x(t+1), x(t+2), …, x(t+24)]              길이 24
```

- 학습할 때는 미래 칸에 **실제 정답값(ground truth)** 을 넣어 줍니다(teacher forcing).
- 모델은 119개 위치 모두에서 "다음 값"을 출력하지만, 손실은 **마지막 24개 위치**(위치 95 ~ 118)에서만 계산합니다.
  - 위치 95의 입력은 x(t) → 출력은 x(t+1)을 맞혀야 함
  - 위치 96의 입력은 x(t+1) → 출력은 x(t+2)
  - …
  - 위치 118의 입력은 x(t+23) → 출력은 x(t+24)
- causal mask 덕분에 위치 i의 출력은 위치 0~i 입력만 봅니다. 그래서 미래 정답을 입력에 넣어도 **자기보다 뒤의 정답은 볼 수 없어** 부정행위가 되지 않습니다.
- 24개 예측 위치를 **한 번의 forward로 병렬 학습**할 수 있다는 것이 teacher forcing의 장점입니다.

작은 숫자로 확인 (context 4, pred 3, 값 0~9):

```python
import numpy as np

def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len                 # 한 샘플이 차지하는 연속 길이
    X, Y = [], []
    for i in range(len(values) - total_len + 1):       # stride 1로 한 칸씩 이동
        window = values[i:i + total_len]               # (total_len, 1)
        X.append(window[:-1])                          # 마지막 1개를 뺀 것 = 과거 + 미래 앞부분 (decoder input)
        Y.append(window[context_len:])                 # 미래 pred_len개 (target)
    return np.array(X, dtype='float32'), np.array(Y, dtype='float32')

v = np.arange(10, dtype='float32').reshape(-1, 1)      # 0,1,...,9 를 (10, 1)로
X, Y = create_decoder_sequences(v, context_len=4, pred_len=3)
print(X.shape, Y.shape)                                # (4, 6, 1) (4, 3, 1)
print('X[0] =', X[0, :, 0])                            # [0 1 2 3 4 5]
print('Y[0] =', Y[0, :, 0])                            # [4 5 6]
print('마지막 3개 입력:', X[0, -3:, 0], '→ 정답', Y[0, :, 0])   # [3 4 5] → [4 5 6]  (한 칸씩 밀림)
```

```text
(4, 6, 1) (4, 3, 1)
X[0] = [0. 1. 2. 3. 4. 5.]
Y[0] = [4. 5. 6.]
마지막 3개 입력: [3. 4. 5.] → 정답 [4. 5. 6.]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-19. [시계열 Decoder] 전처리 (chronological split 70/15/15 + train에만 StandardScaler fit)

**사용처:** 모든 시계열 실습 공통. **목적:** 미래 정보 누수 없이 학습/검증/평가 구간을 나누고 표준화합니다.

```python
from sklearn.preprocessing import StandardScaler

CONTEXT_LEN = 96
PRED_LEN = 24
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1                 # 119

n = len(ot)
train_end = int(n * 0.70)                              # 12194
val_end = int(n * 0.85)                                # 14807

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)         # fit은 train에만
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)
print(scaler.mean_, scaler.scale_)                     # [16.2947] [8.3485]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-20. [시계열 Decoder] Teacher forcing 윈도우 (create_decoder_sequences)

**사용처:** decoder-only / encoder-decoder 학습 데이터 만들 때. **목적:** 입력을 한 칸 밀린 target과 짝지어 24개 위치를 병렬 학습합니다.

```python
def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []
    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        X.append(window[:-1])                          # (context_len + pred_len − 1, 1)
        Y.append(window[context_len:])                 # (pred_len, 1)
    return np.array(X, dtype='float32'), np.array(Y, dtype='float32')

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)   # (12075,119,1) (12075,24,1)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)         # (2494,119,1) (2494,24,1)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)      # (2494,119,1) (2494,24,1)

# 정합성 확인: 입력 위치 96~118 = 정답 앞 23개
assert np.allclose(X_train[:, CONTEXT_LEN:, :], y_train[:, :-1, :])
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-21. [시계열 Decoder] (Residual만) residual target 만들기

**사용처:** L19_04b, L19_05, FS 실습. **목적:** 마지막 관측값에서의 변화량을 target으로 바꿉니다.

```python
train_base = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]   # (N, 1, 1)
val_base = X_val[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
test_base = X_test[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]

y_train_res = y_train - train_base                     # (N, 24, 1)
y_val_res = y_val - val_base
y_test_res = y_test - test_base

print('|direct| 평균  :', np.abs(y_train).mean())       # 0.78 (직접 계산)
print('|residual| 평균:', np.abs(y_train_res).mean())   # 0.26 → 학습할 범위가 훨씬 작음
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-22. [시계열 Enc-Dec] 전처리 (chronological split + scaler 2개)

**사용처:** 셀 3. **목적:** OT와 보조변수의 단위가 달라 scaler를 따로 둡니다. OT scaler는 °C 복원에 그대로 쓸 수 있습니다(1열이라 `inverse_transform`이 간단).

```python
from sklearn.preprocessing import StandardScaler

CONTEXT_LEN, PRED_LEN = 96, 24
DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1               # 119

n = len(df)
train_end, val_end = int(n * 0.70), int(n * 0.85)

ot_scaler = StandardScaler().fit(ot[:train_end])
aux_scaler = StandardScaler().fit(aux[:train_end])

ot_train, ot_val, ot_test = (ot_scaler.transform(ot[:train_end]),
                             ot_scaler.transform(ot[train_end:val_end]),
                             ot_scaler.transform(ot[val_end:]))
aux_train, aux_val, aux_test = (aux_scaler.transform(aux[:train_end]),
                                aux_scaler.transform(aux[train_end:val_end]),
                                aux_scaler.transform(aux[val_end:]))
```

참고: 노트북은 `fit_transform`/`transform`을 줄마다 따로 씁니다. 위 코드는 같은 결과를 짧게 쓴 것입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-23. [시계열 Enc-Dec] 윈도우 생성 (create_sequences: X_enc, X_dec, Y, Y_res)

**사용처:** 셀 4. **목적:** 같은 시작점 i에서 encoder 입력(과거 보조변수 96), decoder 입력(OT 119), 절대값 정답, residual 정답을 함께 만듭니다.

```python
def create_sequences(aux_values, ot_values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X_enc, X_dec, Y, Y_res = [], [], [], []
    for i in range(len(ot_values) - total_len + 1):
        ot_window = ot_values[i:i + total_len]
        X_enc.append(aux_values[i:i + context_len])    # (96, 6)
        X_dec.append(ot_window[:-1])                   # (119, 1)
        future = ot_window[context_len:]               # (24, 1)
        Y.append(future)
        baseline = ot_window[context_len - 1]          # x(t)
        Y_res.append(future - baseline)                # (24, 1)
    return (np.array(X_enc, dtype='float32'), np.array(X_dec, dtype='float32'),
            np.array(Y, dtype='float32'), np.array(Y_res, dtype='float32'))

X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(aux_train, ot_train, CONTEXT_LEN, PRED_LEN)
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(aux_val, ot_val, CONTEXT_LEN, PRED_LEN)
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(aux_test, ot_test, CONTEXT_LEN, PRED_LEN)
print(X_enc_train.shape, X_dec_train.shape, y_train_res.shape)   # (12075, 96, 6) (12075, 119, 1) (12075, 24, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-24. [시계열 Patch] 윈도우 + residual target (create_windows)

**사용처:** 셀 4. **목적:** 과거 96 / 미래 24 / 채널별 residual. `past[-1]`이 `(C,)`라 `future − baseline`이 채널별로 브로드캐스팅됩니다.

```python
def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len
    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]
        past, future = window[:lookback], window[lookback:]
        X.append(past); Y.append(future); Y_res.append(future - past[-1])
    return np.array(X, dtype='float32'), np.array(Y, dtype='float32'), np.array(Y_res, dtype='float32')

X_train, y_train, y_train_res = create_windows(train_scaled, LOOKBACK, PRED_LEN)   # (12075, 96, C) ...
X_val, y_val, y_val_res = create_windows(val_scaled, LOOKBACK, PRED_LEN)
X_test, y_test, y_test_res = create_windows(test_scaled, LOOKBACK, PRED_LEN)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-25. [시계열 Patch] Patching (create_patches / create_multivariate_patches)

**사용처:** 셀 5. **목적:** 96 step을 16 길이, 8 간격의 겹치는 patch 11개로 자릅니다.

```python
PATCH_LEN, STRIDE = 16, 8
N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1       # 11

def create_multivariate_patches(X, patch_len=16, stride=8):   # X: (B, T, C)
    channel_patches = []
    for c in range(X.shape[2]):
        patches = [X[:, s:s + patch_len, c] for s in range(0, LOOKBACK - patch_len + 1, stride)]
        channel_patches.append(np.stack(patches, axis=1))     # (B, N, P)
    return np.stack(channel_patches, axis=1).astype('float32') # (B, C, N, P)

X_train_patch = create_multivariate_patches(X_train, PATCH_LEN, STRIDE)
print(X_train_patch.shape)                             # (12075, 7, 11, 16)
```

참고: 같은 결과를 반복문 없이 만드는 NumPy 방법(실행 확인함, FS1의 `create_patches`와 값이 같음):

```python
import numpy as np

def create_patches_fast(X, patch_len=16, stride=8):    # X: (B, T, 1) → (B, N, P)
    win = np.lib.stride_tricks.sliding_window_view(X[:, :, 0], patch_len, axis=1)   # (B, T−P+1, P)
    return win[:, ::stride, :].astype('float32')       # 시작점을 stride 간격으로 골라냄 → (B, 11, 16)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-26. [시계열 Patch] Channel Independence 변환 (to_channel_independent_inputs)

**사용처:** FS2/FS3 셀 6. **목적:** 채널 축을 배치 축에 합쳐 "채널 1개짜리 시퀀스 B·C개"로 만듭니다. 모델은 채널 개수를 모르고, 모든 채널이 **같은 가중치**를 씁니다.

```python
def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]
    X_ci = X_patch.reshape(B * NUM_CHANNELS, N_PATCHES, PATCH_LEN)            # (B·C, N, P)
    y_ci = np.transpose(y_res, (0, 2, 1)).reshape(B * NUM_CHANNELS, PRED_LEN) # (B, H, C) → (B, C, H) → (B·C, H)
    return X_ci.astype('float32'), y_ci.astype('float32')

X_train_ci, y_train_ci = to_channel_independent_inputs(X_train_patch, y_train_res)   # (84525, 11, 16), (84525, 24)
```

`y_res`를 transpose 없이 바로 reshape하면 X와 y의 짝이 어긋납니다(실행 확인: 결과가 다름). X는 `(B, C, ...)` 순서이므로 y도 `(B, C, H)`로 바꾼 뒤 reshape해야 행 `b·C + c`가 같은 (샘플 b, 채널 c)를 가리킵니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-27. [시계열 Patch] RevIN 정규화 (apply_revin)

**사용처:** FS3 셀 5. **목적:** 윈도우마다 수준(level)과 크기(scale)가 다른 것을 없애고, 예측 후 되돌립니다. 코드는 [9-7-4](#4-31-시계열-patch-revin-apply_revin과-역변환-reversible-instance-normalization).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-28. [시계열 Patch] create_patches (단변량 patch)

- 인자: `X (B, 96, 1)`, `patch_len=16`, `stride=8` (함수 안에서 전역 `LOOKBACK` 사용)
- 반환: `(B, N_PATCHES, patch_len)` = `(B, 11, 16)`
- patch k = X[:, 8k : 8k + 16, 0], k = 0 … 10
- 공식: N = ⌊(L − P) / S⌋ + 1. 나누어떨어지지 않으면 뒤쪽 일부 step이 어느 patch에도 안 들어갑니다(예: L=96, P=16, S=12이면 N=7, 마지막 patch 끝 = 72+16 = 88 → 88~95가 빠짐).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-29. [시계열 Patch] create_multivariate_patches (채널별 patch)

- 인자: `X (B, T, C)` → 반환 `(B, C, N, P)` = `(B, 7, 11, 16)`
- 채널마다 `create_patches`를 하고 채널 축(axis=1)으로 쌓은 것과 같습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-30. [시계열 Patch] to_channel_independent_inputs (Channel Independence)

- 인자: `X_patch (B, C, N, P)`, `y_res (B, H, C)`
- 반환: `X_ci (B·C, N, P)`, `y_ci (B·C, H)`
- 되돌리기: `pred_ci (B·C, H)` → `reshape(B, C, H)` → `transpose(0, 2, 1)` → `(B, H, C)`
- 의미: 채널 사이 attention(직접 상호작용)은 **없음**. 대신 7개 채널이 **같은 Transformer 파라미터를 공유**하면서 각 채널의 시간 패턴을 독립적으로 학습합니다. 학습 샘플이 7배(84,525)로 늘어나는 효과가 있습니다.

NumPy로 왕복 확인 (실행 확인함):

```python
import numpy as np
B, C, N, P, H = 2, 3, 11, 16, 24
Xp = np.random.randn(B, C, N, P)
yr = np.random.randn(B, H, C)
X_ci = Xp.reshape(B * C, N, P)
y_ci = np.transpose(yr, (0, 2, 1)).reshape(B * C, H)
back = np.transpose(y_ci.reshape(B, C, H), (0, 2, 1))
print(np.allclose(back, yr))                           # True: 원래 (B, H, C)로 정확히 복원
print(np.allclose(X_ci[1 * C + 2], Xp[1, 2]))          # True: 행 b·C + c = 샘플 b의 채널 c
print(np.allclose(yr.reshape(B * C, H), y_ci))         # False: transpose 없이 reshape하면 짝이 틀림
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-31. [시계열 Patch] RevIN (apply_revin과 역변환, Reversible Instance Normalization)

- 인자: `X_raw (B, 96, C)`, `y_raw (B, 24, C)`, `eps=1e-5`
- 반환: `X_norm (B, 96, C)`, `y_norm (B, 24, C)`, `y_res_norm (B, 24, C)`, `mean (B, 1, C)`, `std (B, 1, C)`
- 수식 (샘플 b, 채널 c마다):
  - μ = (1/96) Σₜ x_t, σ = √(Var(x) + ε)
  - 정규화: x̃_t = (x_t − μ) / σ, ỹ = (y − μ) / σ (정답도 **입력 윈도우의** μ, σ 사용)
  - residual target: r̃ = ỹ − x̃_last
  - 예측 복원(RevIN⁻¹): ŷ = (x̃_last + r̂) · σ + μ
- 미래 구간 통계는 쓰지 않으므로 누수가 없습니다.
- 노트북의 RevIN은 학습 파라미터가 없는 NumPy 전처리입니다. 원 논문 RevIN은 정규화 뒤에 채널별 학습 가능한 γ, β(affine)를 곱하고 더하는데, 이 버전은 [9-10 변형 F](#10-10-시계열-patch-변형-출제-대비-patch_lenstride-비채널독립-direct-target-revin-레이어-등)에 Keras 레이어로 넣었습니다.

| | Global Standardization (FS1, FS2) | RevIN (FS3) |
|---|---|---|
| 통계 | train 전체의 채널별 μ, σ (상수 7쌍) | **각 윈도우**의 채널별 μ, σ (샘플마다 다름) |
| shape | `scaler.mean_` (7,) | `mean` (B, 1, 7) |
| 역변환 | `z·σ + μ` (모든 샘플 같은 값) | `z·σ_b + μ_b` (샘플 b의 값) |
| 효과 | 전체 단위만 맞춤 | 윈도우마다 다른 수준(level)과 크기(scale) 변화를 제거 → 시간에 따라 분포가 바뀌는 문제(local distribution shift) 완화 |

작은 예로 확인 (실행 가능):

```python
import numpy as np

X_raw = np.array([[[10.], [12.], [14.]],               # 샘플 0: 평균 12
                  [[100.], [101.], [102.]]],           # 샘플 1: 평균 101 (수준이 매우 다름)
                 dtype='float32')                      # (B=2, T=3, C=1)
y_raw = np.array([[[16.]], [[103.]]], dtype='float32') # (2, 1, 1)

mean = X_raw.mean(axis=1, keepdims=True)               # [[12], [101]]
std = np.sqrt(X_raw.var(axis=1, keepdims=True) + 1e-5) # [[1.633], [0.8165]]
X_norm = (X_raw - mean) / std
y_norm = (y_raw - mean) / std
print(X_norm[..., 0].round(3))                         # 두 샘플 모두 [-1.225, 0, 1.225] → 같은 모양으로 정렬됨
print(y_norm[..., 0].round(3))                         # [[2.449], [2.449]]
y_back = y_norm * std + mean                           # RevIN⁻¹
print(y_back[..., 0])                                  # [[16.], [103.]] 원래 값 복원
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-32. [I-JEPA] 이미지 patch 분할 (patchify, tf.image.extract_patches)

**사용처:** ViT, MAE, JEPA처럼 이미지를 token 시퀀스로 바꿔야 할 때
**목적:** (B, 32, 32, 3) → (B, 64, 48). 각 patch를 행 우선 순서(왼→오, 위→아래)로 번호 0~63을 붙입니다.
**검색 키워드:** patchify, extract_patches, patch token, 패치 분할, (B, 64, 48)

```python
def patchify(images):
    # images: (B, H, W, C) 4차원이어야 함 (3차원이면 오류)
    patches = tf.image.extract_patches(
        images=images,
        sizes=[1, PATCH_SIZE, PATCH_SIZE, 1],     # 창 크기
        strides=[1, PATCH_SIZE, PATCH_SIZE, 1],   # 이동 간격 = 창 크기 → 겹침 없음
        rates=[1, 1, 1, 1],
        padding="VALID",
    )                                             # (B, GRID, GRID, PATCH_DIM) = (B, 8, 8, 48)
    b = tf.shape(images)[0]
    return tf.reshape(patches, [b, NUM_PATCHES, PATCH_DIM])   # (B, 64, 48)

sample_patches = patchify(tf.convert_to_tensor(x_train[:4]))
print("Patch tensor:", sample_patches.shape)      # (4, 64, 48)
```

**patch 번호 ↔ grid 위치 ↔ pixel 범위**

```text
patch 번호 idx = r * GRID_SIZE + c        (r, c는 0~7)
r = idx // GRID_SIZE,  c = idx % GRID_SIZE
pixel 행: r*4 ~ r*4+3,  pixel 열: c*4 ~ c*4+3
예) idx = 10 → r = 1, c = 2 → pixel [4:8, 8:12]
```

**참고: NumPy로 같은 결과 만들기 (검산용)**

```python
import numpy as np

def patchify_numpy(images, patch=4):
    # images: (B, H, W, C) numpy
    B, H, W, C = images.shape
    g = H // patch                                   # grid 한 변
    x = images.reshape(B, g, patch, g, patch, C)     # (B, 8, 4, 8, 4, 3): 행 grid, 행 내부, 열 grid, 열 내부
    x = x.transpose(0, 1, 3, 2, 4, 5)                # (B, 8, 8, 4, 4, 3): grid 축을 앞으로
    return x.reshape(B, g * g, patch * patch * C)    # (B, 64, 48)

# 검산: tf 결과와 같은지
# np.allclose(patchify_numpy(x_train[:4]), patchify(tf.convert_to_tensor(x_train[:4])).numpy())  → True
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-33. [I-JEPA] 마스크 블록 샘플링 (I-JEPA context/target mask)

**사용처:** 배치마다 새 target block을 뽑을 때 (`sample_block_indices`)
**목적:** 8×8 grid에서 3×3 블록 위치를 무작위로 고르고, 블록 안 9개는 target, 나머지 55개는 context로 나눕니다.
**검색 키워드:** sample_block_indices, 마스크, mask, target block, context index, 블록 마스킹, block masking

```python
def sample_block_indices(grid_size=GRID_SIZE, block_size=TARGET_BLOCK):
    max_start = grid_size - block_size               # 시작 위치 최대 5 (블록이 grid 밖으로 안 나가게)
    row = np.random.randint(0, max_start + 1)        # randint는 high 미포함 → 0~5
    col = np.random.randint(0, max_start + 1)

    target = []
    for r in range(row, row + block_size):
        for c in range(col, col + block_size):
            target.append(r * grid_size + c)         # 2D → 1D 번호

    target = np.array(target, dtype=np.int32)        # (9,)
    target_set = set(target.tolist())

    context = np.array(
        [i for i in range(grid_size * grid_size) if i not in target_set],
        dtype=np.int32,
    )                                                # (55,)
    return context, target

context_idx, target_idx = sample_block_indices()
print("Context:", len(context_idx))                  # 55
print("Target :", len(target_idx))                   # 9
```

**마스크를 8×8 격자로 출력해서 확인 (시험에서 "마스크를 출력하라"면 이 코드)**

```python
def print_mask_grid(target_indices, grid_size=GRID_SIZE):
    grid = np.zeros((grid_size, grid_size), dtype=int)   # 0 = context
    grid.flat[target_indices] = 1                        # 1 = target (flat은 행 우선 1D 인덱스)
    print(grid)
    return grid

np.random.seed(0)                                        # 같은 결과를 보고 싶을 때
ctx, tgt = sample_block_indices()
print("target:", tgt)
print_mask_grid(tgt)
```

**시각화 (검은 칸 = target 위치, 실제 context encoder 입력은 token 제거 방식)**

```python
def visualize_mask(image, target_indices):
    masked = image.copy()
    for idx in target_indices:
        r, c = idx // GRID_SIZE, idx % GRID_SIZE
        r0, r1 = r * PATCH_SIZE, (r + 1) * PATCH_SIZE
        c0, c1 = c * PATCH_SIZE, (c + 1) * PATCH_SIZE
        masked[r0:r1, c0:c1] = 0.0

    plt.figure(figsize=(8, 3))
    plt.subplot(1, 3, 1); plt.imshow(image);  plt.title("Original"); plt.axis("off")
    plt.subplot(1, 3, 2); plt.imshow(masked); plt.title("Context encoder"); plt.axis("off")
    plt.subplot(1, 3, 3); plt.imshow(image);  plt.title("Target encoder: full image"); plt.axis("off")
    plt.tight_layout()
    plt.show()

_, target_example = sample_block_indices()
visualize_mask(x_train[0], target_example)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-34. [VAE] 데이터 준비와 전처리 (MNIST [0,1] 스케일, 채널 추가)

**사용처:** 모델 만들기 전. **목적:** decoder가 sigmoid(0~1)를 내고 BCE로 비교하므로 입력도 0~1이어야 합니다. Dense 모델이지만 `Input(shape=(28,28,1))`에 맞추려고 채널 축을 붙입니다.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0    # [0, 1]
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, axis=-1)     # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, axis=-1)       # (10000, 28, 28, 1)
print("x_train:", x_train.shape, " x_test:", x_test.shape)
print("Pixel range:", x_train.min(), "~", x_train.max())   # 0.0 ~ 1.0

# 데이터 10장 확인
plt.figure(figsize=(10, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[i].squeeze(), cmap="gray")
    plt.title(str(y_train[i]))
    plt.axis("off")
plt.tight_layout()
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 4-35. [GAN] 데이터 준비와 전처리 ([-1, 1] 스케일, tf.data 파이프라인)

**사용처:** 모델 정의 전. **목적:** G 출력이 tanh(-1~1)이므로 진짜 이미지도 같은 범위여야 D가 "범위" 차이로 구별하지 못합니다. 직접 쓰는 학습 루프라 `tf.data`로 배치를 만듭니다.

```python
(x_train, _), (_, _) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32")
x_train = (x_train - 127.5) / 127.5                 # [-1, 1]
x_train = np.expand_dims(x_train, axis=-1)          # (60000, 28, 28, 1)
print("Training data:", x_train.shape, " range:", x_train.min(), "~", x_train.max())

train_dataset = (
    tf.data.Dataset.from_tensor_slices(x_train)
    .shuffle(len(x_train), seed=SEED)
    .batch(BATCH_SIZE, drop_remainder=True)          # 모든 배치를 256으로 → tf.function 재추적 방지
    .prefetch(tf.data.AUTOTUNE)
)
print("steps/epoch:", len(train_dataset))           # 234
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 5. 모델 만들기 (출력층, CNN, RNN, Transformer, 생성 모델, 사전학습 모델)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-1. 출력층, 손실, 라벨 짝 표 (sigmoid, softmax, sparse, mse)

| 문제 | 라벨 형태 | 마지막 층 | loss | metrics | 예측 → 클래스 |
|---|---|---|---|---|---|
| 이진 분류 | (N,) 0/1 | `Dense(1, activation='sigmoid')` | `'binary_crossentropy'` | `['accuracy']` | `(p >= 0.5).astype(int)` |
| 다중 분류 (정수 라벨) | (N,) 0~C-1 | `Dense(C, activation='softmax')` | `'sparse_categorical_crossentropy'` | `['accuracy']` | `np.argmax(p, axis=1)` |
| 다중 분류 (원핫) | (N, C) | `Dense(C, activation='softmax')` | `'categorical_crossentropy'` | `['accuracy']` | `np.argmax(p, axis=1)` |
| 다중 라벨 | (N, C) 0/1 여러 개 | `Dense(C, activation='sigmoid')` | `'binary_crossentropy'` | `['accuracy']` | `(p >= 0.5)` |
| 회귀 1개 | (N,) 또는 (N, 1) | `Dense(1)` | `'mse'` | `['mae']` | 그대로 |
| 회귀 k개 (관절 6개, 미래 24시점) | (N, k) | `Dense(k)` | `'mse'` | `['mae']` | 그대로 |
| 시퀀스 출력 (시점마다 값) | (N, T, 1) | 시퀀스 출력 뒤 `Dense(1)` | `'mse'` | `['mae']` | 그대로 |
| 이미지 복원 (0~1) | 입력과 같음 | `sigmoid` | `'binary_crossentropy'` 또는 `'mse'` | | |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-2. [CNN] 모델 정의: FC baseline (Dense 784→512→10)

**검색 키워드:** Fully Connected, FC network, MLP, Dense 512, baseline, 784

**사용처:** CNN과 비교할 기준 모델이 필요할 때 → **목적:** 공간 구조 없이 픽셀만으로 얼마나 분류되는지 확인합니다(PDF: test accuracy 0.9798).

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

model = Sequential([
    Input(shape=(784,)),                 # 펼친 이미지
    Dense(512, activation="relu"),       # 은닉층 1개
    Dense(10, activation="softmax"),     # 10 클래스
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()                          # 401,920 + 5,130 = 407,050 params
```

> 참고: 입력을 `(28, 28)` 그대로 두고 `Sequential([Input(shape=(28, 28)), Flatten(), Dense(512, ...)...])` 처럼 모델 안에서 펼쳐도 같습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-3. [CNN] 모델 정의: Basic CNN (Conv2D, BatchNormalization, ReLU, MaxPooling2D)

**검색 키워드:** Basic CNN, CNN1, Conv2D 32 64, valid padding, BatchNormalization, ReLU 층, MaxPooling2D, Flatten, Dropout 0.3, K.clear_session

**사용처:** 가장 기본적인 CNN 분류기 → **목적:** Conv 두 번 + Pool 한 번으로 local feature를 학습합니다. padding이 기본값 `'valid'`라서 3×3 conv마다 크기가 2씩 줄어듭니다(28→26→24).

```python
from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)

K.clear_session()                                  # 이전 모델 정리 (층 이름 번호 초기화)

model = Sequential([
    Input(shape=(28, 28, 1)),

    Conv2D(32, kernel_size=(3, 3)),                # (26, 26, 32)
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3)),                # (24, 24, 64)
    BatchNormalization(),
    ReLU(),

    MaxPooling2D(pool_size=(2, 2)),                # (12, 12, 64)

    Flatten(),                                     # (9216,)
    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(10, activation="softmax"),
])
model.summary()                                    # Trainable params: 1,200,074
```

**왜 Conv → BN → ReLU 순서인가:** Conv 출력(선형)을 BN으로 정규화한 뒤 비선형 ReLU를 거칩니다. 그래서 Conv에 `activation`을 주지 않고 `ReLU()` 층을 따로 둡니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-4. [CNN] 모델 정의: Deeper CNN (padding same, use_bias False, 3 conv + 2 pool)

**검색 키워드:** Deeper CNN, CNN2, padding same, use_bias=False, Conv2D 128, 두 번째 MaxPooling, 7x7x128, 6272

**사용처:** Basic CNN보다 성능을 올릴 때, 노트북의 최종 모델 → **목적:** (1) `padding="same"`으로 conv 중 크기 유지, (2) 세 번째 conv(128)로 더 깊은 feature, (3) 두 번째 pooling으로 Flatten 크기를 9216 → 6272로 줄여 **파라미터가 오히려 감소**(1,200,074 → 897,130), (4) BN 다음이라 conv bias가 쓸모없어 `use_bias=False`.

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)

model = Sequential([
    Input(shape=(28, 28, 1)),

    Conv2D(32, kernel_size=(3, 3), padding="same", use_bias=False),   # (28, 28, 32)
    BatchNormalization(),
    ReLU(),

    Conv2D(64, kernel_size=(3, 3), padding="same", use_bias=False),   # (28, 28, 64)
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),                                   # (14, 14, 64)

    Conv2D(128, kernel_size=(3, 3), padding="same", use_bias=False),  # (14, 14, 128)
    BatchNormalization(),
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),                                   # (7, 7, 128)

    Flatten(),                                                        # (6272,)
    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(10, activation="softmax"),
])
model.summary()                                                       # Trainable params: 897,130
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
```

**왜 BN 앞의 conv bias가 필요 없나:** BN은 y = γ×(x − μ)/√(σ² + ε) + β 입니다. conv 출력에 상수 b를 더해도 평균 μ에 b가 그대로 더해져 (x + b − (μ + b)) 로 상쇄됩니다. 이동은 β가 대신 맡습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-5. [CNN] 핵심 블록 직접 구현 (Conv-BN-ReLU, Residual block, Inception module, helper functions)

**검색 키워드:** 함수로 만들기, conv_bn_relu, 블록, residual block, ResNet basic block, bottleneck, projection shortcut, Inception module, GoogLeNet, GlobalAveragePooling2D, GAP, plot_history, show_incorrect, 출력 크기 공식, 파라미터 공식

L14_01 노트북에는 사용자 정의 클래스가 없습니다. 대신 시험에서 "층을 늘려라", "ResNet 블록을 넣어라" 같은 변형이 나오면 바로 쓸 수 있게 **블록 함수**와 L13 교안의 ResNet, Inception 블록을 Functional API로 구현했습니다. (L13 블록은 교안 그림 기반 구현, 노트북에 없음)

**(1) 출력 크기, 파라미터 수 공식**

- Conv 출력 크기: O = ⌊(I + 2P − K) / S⌋ + 1 (I 입력 크기, K 커널, P 패딩, S stride)
  - `padding='valid'`: P = 0 → 28, K=3, S=1 이면 26
  - `padding='same'`, S=1: O = I (크기 유지), S=2면 O = ⌈I/2⌉
- MaxPooling2D(2×2): O = ⌊I / 2⌋
- Conv 파라미터: K_h × K_w × C_in × C_out + C_out(bias) → `use_bias=False`면 뒤 항 없음
- BatchNormalization 파라미터: 4 × C (γ, β 학습 / moving_mean, moving_variance 비학습)
- Dense 파라미터: N_in × N_out + N_out

```python
import numpy as np

def conv_out(I, K=3, P=0, S=1):
    """Conv/Pool 출력 한 변 크기: floor((I + 2P - K)/S) + 1"""
    return (I + 2 * P - K) // S + 1

def conv_params(K, C_in, C_out, bias=True):
    return K * K * C_in * C_out + (C_out if bias else 0)

def dense_params(n_in, n_out):
    return n_in * n_out + n_out

# Basic CNN 검산
h = conv_out(28)            # 26
h = conv_out(h)             # 24
h = h // 2                  # 12 (MaxPool)
print(h, h * h * 64)        # 12 9216
total = (conv_params(3, 1, 32) + 4 * 32 + conv_params(3, 32, 64) + 4 * 64
         + dense_params(9216, 128) + dense_params(128, 10))
print(total, total - 2 * (32 + 64))     # 1200266 (Total), 1200074 (Trainable)
```

**(2) Conv-BN-ReLU 블록 함수 (Deeper CNN을 짧게)**

```python
import tensorflow as tf
from tensorflow.keras import layers, models

def conv_bn_relu(filters, kernel_size=(3, 3)):
    """Conv2D(same, bias 없음) → BN → ReLU 를 층 리스트로 반환"""
    return [layers.Conv2D(filters, kernel_size, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU()]

def build_cnn(input_shape=(28, 28, 1), num_classes=10,
              filters=(32, 64, 128), pool_after=(1, 2), dense=128, dropout=0.3):
    """filters[i] 뒤에 i가 pool_after에 있으면 MaxPooling. 기본값 = 노트북 Deeper CNN"""
    seq = [layers.Input(shape=input_shape)]
    for i, f in enumerate(filters):
        seq += conv_bn_relu(f)
        if i in pool_after:
            seq.append(layers.MaxPooling2D((2, 2)))
    seq += [layers.Flatten(),
            layers.Dense(dense, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(num_classes, activation="softmax")]
    return models.Sequential(seq)

model = build_cnn()                                  # 노트북 Deeper CNN과 같은 구조
model.summary()                                      # Trainable 897,130
# CIFAR-10: build_cnn((32, 32, 3)), 4블록: build_cnn(filters=(32, 64, 128, 256), pool_after=(1, 2, 3))
```

**(3) ResNet basic block (L13 21~22쪽: H(x) = F(x) + x, projection shortcut 1×1 conv stride 2)**

- 수식: H(x) = F(x) + x, ∂H/∂x = ∂F/∂x + I (shortcut이 기울기에 항등 항을 더함)
- 더하려면 shape가 같아야 하므로, 채널이 바뀌거나 stride=2로 줄 때는 shortcut에 1×1 conv(stride 2) + BN

```python
import tensorflow as tf
from tensorflow.keras import layers, models

def residual_block(x, filters, stride=1):
    """ResNet basic block: 3x3 conv-BN-ReLU → 3x3 conv-BN → (+ shortcut) → ReLU"""
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or x.shape[-1] != filters:                      # 크기나 채널이 바뀌면
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(x)   # projection
        shortcut = layers.BatchNormalization()(shortcut)
    y = layers.Add()([y, shortcut])                                # F(x) + x
    return layers.ReLU()(y)

def bottleneck_block(x, filters, stride=1):
    """ResNet-50 bottleneck: 1x1(filters) → 3x3(filters) → 1x1(4*filters)"""
    shortcut = x
    y = layers.Conv2D(filters, 1, use_bias=False)(x)
    y = layers.ReLU()(layers.BatchNormalization()(y))
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(y)
    y = layers.ReLU()(layers.BatchNormalization()(y))
    y = layers.Conv2D(4 * filters, 1, use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or x.shape[-1] != 4 * filters:
        shortcut = layers.Conv2D(4 * filters, 1, strides=stride, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.ReLU()(layers.Add()([y, shortcut]))

# 작은 ResNet (CIFAR-10용 예시): stage마다 채널 2배, 크기 절반
inputs = layers.Input(shape=(32, 32, 3))
x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)   # stem
x = layers.ReLU()(layers.BatchNormalization()(x))                  # (32, 32, 32)
x = residual_block(x, 32)                                          # (32, 32, 32)
x = residual_block(x, 64, stride=2)                                # (16, 16, 64)
x = residual_block(x, 128, stride=2)                               # (8, 8, 128)
x = layers.GlobalAveragePooling2D()(x)                             # (128,)
outputs = layers.Dense(10, activation="softmax")(x)
resnet_small = models.Model(inputs, outputs, name="small_resnet")
resnet_small.summary()
```

**(4) Inception module (L13 16쪽, 3a 설정: 1×1 64 / 1×1 96 → 3×3 128 / 1×1 16 → 5×5 32 / 3×3 maxpool → 1×1 32)**

```python
import tensorflow as tf
from tensorflow.keras import layers

def inception_module(x, f1=64, f3r=96, f3=128, f5r=16, f5=32, fp=32):
    """4개 가지를 병렬로 계산해 채널 축으로 이어붙임. 출력 채널 = f1 + f3 + f5 + fp"""
    b1 = layers.Conv2D(f1, 1, padding="same", activation="relu")(x)          # 1x1
    b2 = layers.Conv2D(f3r, 1, padding="same", activation="relu")(x)         # 1x1 축소
    b2 = layers.Conv2D(f3, 3, padding="same", activation="relu")(b2)         # 3x3
    b3 = layers.Conv2D(f5r, 1, padding="same", activation="relu")(x)         # 1x1 축소
    b3 = layers.Conv2D(f5, 5, padding="same", activation="relu")(b3)         # 5x5
    b4 = layers.MaxPooling2D(3, strides=1, padding="same")(x)                # 3x3 maxpool (크기 유지)
    b4 = layers.Conv2D(fp, 1, padding="same", activation="relu")(b4)         # 1x1 투영
    return layers.Concatenate(axis=-1)([b1, b2, b3, b4])                     # 64+128+32+32 = 256

inp = layers.Input(shape=(28, 28, 192))
out = inception_module(inp)
print(out.shape)          # (None, 28, 28, 256)
```

**(5) GAP (Global Average Pooling) 헤드: Flatten 대신 (L13 17쪽)**

```python
from tensorflow.keras import layers
# Flatten: (7, 7, 128) → 6272개 → Dense(128) 파라미터 802,944
# GAP    : (7, 7, 128) → 채널마다 평균 → 128개 → Dense(10) 파라미터 1,290
head_gap = [layers.GlobalAveragePooling2D(), layers.Dropout(0.3), layers.Dense(10, activation="softmax")]
```

**(6) 학습곡선, 오분류 헬퍼 함수**

```python
import numpy as np
import matplotlib.pyplot as plt

def plot_history(history, title=""):
    """loss, accuracy 학습곡선 두 칸"""
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ["loss", "accuracy"]):
        ax.plot(h[key], label="Train")
        if "val_" + key in h:
            ax.plot(h["val_" + key], label="Validation")
        ax.set_title(f"{title} {key}"); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()

def show_incorrect(model, X, y_true, class_names=None, n=20, seed=42):
    """틀린 샘플 n개를 4x5 격자로. y_true는 정수 라벨 (원핫이면 argmax 먼저)"""
    y_pred = np.argmax(model.predict(X, verbose=0), axis=1)
    wrong = np.where(y_pred != y_true)[0]
    print("Number of incorrect predictions:", len(wrong))
    sel = np.random.default_rng(seed).choice(wrong, size=min(n, len(wrong)), replace=False)
    name = (lambda k: class_names[k]) if class_names else (lambda k: k)
    rows = int(np.ceil(len(sel) / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(10, 2 * rows + 1))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), sel):
        img = X[i].squeeze()
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(f"True: {name(y_true[i])} | Pred: {name(y_pred[i])}", fontsize=8)
    plt.suptitle("Examples of Incorrect Predictions"); plt.tight_layout(); plt.show()
    return wrong

# 사용 예: plot_history(history, "Deeper CNN"); show_incorrect(model, X_test, y_test)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-6. [CNN] 전이학습 단계별 코드 (tf.data resize, GlobalAveragePooling2D, 동결 freeze, 미세조정 fine-tuning)

**검색 키워드:** 전이학습 단계별, resize, preprocess_input, 동결 확인, trainable_weights, fine-tune, 재컴파일, initial_epoch, training=False

**(1) 데이터: 리사이즈와 입력 범위**

사용처: 32×32 이미지를 사전학습 모델 크기로 키울 때 → 목적: 사전학습 해상도와 비슷하게 맞춰 feature가 잘 나오게 합니다. 50,000장을 한 번에 224로 키우면 50000×224×224×3×4바이트 ≈ 30GB라 Colab RAM이 터지므로 `tf.data`에서 배치마다 리사이즈합니다.

```python
import tensorflow as tf

IMG_SIZE, BATCH_SIZE = 224, 64
def resize(x, y):
    return tf.image.resize(tf.cast(x, tf.float32), (IMG_SIZE, IMG_SIZE)), y

train_ds = (tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
            .shuffle(10000).map(resize, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
xb, yb = next(iter(train_ds))
print(xb.shape, yb.shape, float(tf.reduce_max(xb)))   # (64, 224, 224, 3) (64,) 255 근처
```

대안: 리사이즈를 모델 안의 층으로 넣기 (입력은 32×32 그대로)

```python
from tensorflow.keras import layers, models
inputs = layers.Input(shape=(32, 32, 3))
x = layers.Resizing(224, 224)(inputs)          # 모델 안에서 리사이즈 → model.fit(X_tr, y_tr, ...) 가능
# x = base(x, training=False) ... 이후 동일
```

**(2) base와 동결 확인 (슬라이드 코드)**

```python
import tensorflow as tf

base = tf.keras.applications.EfficientNetB3(weights="imagenet", include_top=False,
                                            input_shape=(224, 224, 3))   # input_shape만 보충
base.trainable = False                          # stage-1 freeze (슬라이드)

print(len(base.trainable_weights))              # 0 → 동결 성공
print(len(base.non_trainable_weights))          # 전부 비학습
print(base.output.shape)                        # (None, 7, 7, 1536)
```

`include_top`의 의미

| 설정 | 출력 | 용도 |
|---|---|---|
| `include_top=True` | (1000,) ImageNet 확률, 입력 크기 고정(B3: 300×300) | ImageNet 클래스 그대로 예측 |
| `include_top=False` | (H/32, W/32, 1536) feature map | **내 클래스 수에 맞는 헤드를 새로 붙일 때** |
| `include_top=False, pooling="avg"` | (1536,) | GAP를 base 안에서 처리 (헤드에서 GAP 생략) |

**(3) 헤드 붙이기**

```python
from tensorflow.keras import layers, models

inputs = layers.Input(shape=(224, 224, 3))
x = base(inputs, training=False)                # base 안의 BN을 항상 추론 모드로
x = layers.GlobalAveragePooling2D()(x)          # (1536,)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(10, activation="softmax")(x)
model = models.Model(inputs, outputs)
```

Sequential로 쓰고 싶으면:

```python
from tensorflow.keras import layers, models
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    base,                                       # base.trainable=False 상태
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),
])
```

**(4) stage 1: 헤드만 학습**

```python
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history1 = model.fit(train_ds, validation_data=val_ds, epochs=5)
```

**(5) stage 2: 미세조정 (fine-tuning)**

사용처: stage 1이 수렴한 뒤 → 목적: base 뒤쪽(고수준 feature) 층을 내 데이터에 맞게 조금 조정해 정확도를 더 올립니다. 순서가 중요합니다: **헤드를 먼저 학습**하지 않고 바로 풀면, 무작위 헤드의 큰 기울기가 사전학습 가중치를 망가뜨립니다.

```python
base.trainable = True
for layer in base.layers[:-30]:                 # 마지막 30개 층만 학습
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False                 # BN 동결 유지

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),     # 1e-3의 1/100
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])   # 재컴파일 필수
start = len(history1.history["loss"])
history2 = model.fit(train_ds, validation_data=val_ds,
                     epochs=start + 5, initial_epoch=start)
```

**두 단계 비교**

| | stage 1 (feature extraction) | stage 2 (fine-tuning) |
|---|---|---|
| base | `trainable = False` 전체 동결 | 마지막 N개 층만 `True`, BN은 `False` |
| 학습되는 것 | 새 헤드(Dense) | 새 헤드 + base 뒤쪽 |
| 학습률 | 1e-3 | 1e-5 (아주 작게) |
| compile | 처음 1번 | trainable 바꾼 뒤 **다시** |
| 목적 | 새 헤드를 사전학습 feature에 맞춤 | feature를 내 데이터에 맞게 조금 수정 |

**(6) 동결 상태 확인 함수**

```python
def count_trainable(model):
    import numpy as np
    tr = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    ntr = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    print(f"trainable: {tr:,}  non-trainable: {ntr:,}")

count_trainable(model)                          # stage 1: trainable 15,370 (Dense만)
for l in base.layers[-5:]:
    print(l.name, l.trainable)                  # 뒤쪽 층 상태
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-7. [CIFAR-10 TensorBoard] 모델 정의 (Conv-BN-ReLU ×2 블록, Dropout 0.25 / 0.5)

**검색 키워드:** CIFAR CNN, VGG 스타일, Conv 두 번 쌓기, Dropout 0.25, Dropout 0.5, 32 32 64 64

**사용처:** 컬러 이미지 분류 CNN → **목적:** 각 블록에서 `Conv2D → BN → ReLU`를 두 번 쌓고, MaxPooling으로 크기를 절반, Dropout으로 과적합을 억제합니다(노트북 설명: "Max Pooling과 Dropout으로 spatial dimension과 overfitting을 제어").

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)

model = Sequential([
    Input(shape=(32, 32, 3)),

    Conv2D(32, (3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    Conv2D(32, (3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),          # 32 → 16
    Dropout(0.25),

    Conv2D(64, (3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False),
    BatchNormalization(),
    ReLU(),
    MaxPooling2D((2, 2)),          # 16 → 8
    Dropout(0.25),

    Flatten(),                     # 8*8*64 = 4096
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()
```

**L14_01 Deeper CNN과 비교**

| | L14_01 Deeper CNN (MNIST) | L14_02 CNN (CIFAR-10) |
|---|---|---|
| 입력 | (28, 28, 1) | (32, 32, 3) |
| conv 배치 | 32 → 64 → pool → 128 → pool | 32, 32 → pool → 64, 64 → pool |
| 블록 뒤 Dropout | 없음 | 0.25 (각 pool 뒤) |
| 분류기 Dropout | 0.3 | 0.5 |
| Flatten 크기 | 6272 | 4096 |
| ReduceLROnPlateau | 있음 | 없음 (TensorBoard 사용) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-8. [LSTM 텍스트] 모델 정의 (Embedding + LSTM + Dense)

**검색 키워드:** Sequential LSTM, Embedding mask_zero, LSTM(32), Dense sigmoid

**사용처:** 텍스트 이진 분류 모델 → **목적:** 토큰 표현(Embedding) → 시퀀스 요약(LSTM) → 확률(sigmoid)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense

VOCAB_SIZE, MAX_LEN, EMBED_DIM, LSTM_UNITS = 10_000, 200, 32, 32

lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),                            # (batch, 200)
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),   # (batch, 200, 32) + mask (batch, 200)
    LSTM(LSTM_UNITS),                                   # (batch, 32)  return_sequences=False가 기본
    Dense(1, activation="sigmoid")                      # (batch, 1)
])
lstm_model.summary()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-9. [LSTM 텍스트] Embedding = 원핫 × E = 행 조회 (Embedding lookup, TextVectorization)

노트북에는 사용자 정의 레이어가 없습니다. 대신 시험에서 "직접 계산하시오"로 나올 만한 Embedding 조회, RNN/LSTM 한 스텝을 NumPy로 구현하고 Keras 가중치로 검증하는 코드를 둡니다.



**검색 키워드:** Embedding 직접 계산, one-hot, 원핫 곱, embedding matrix, get_weights, TextVectorization

**사용처:** "Embedding 출력이 원핫 × 가중치 행렬과 같음을 보이시오" → **목적:** E ∈ ℝ^(V×d)에서 토큰 ID 행을 꺼내는 것이 전부임을 확인

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Embedding, TextVectorization

# 15강 슬라이드 예제: 문장 → 토큰 → ID → 원핫 → Embedding
text = ["최고가 될 때까지 끊임 없이 노력하고 최고가 되어서 떠나라."]
vectorizer = TextVectorization()                 # 표준화(소문자, 구두점 제거) → 공백 분리 → 정수 ID
vectorizer.adapt(text)                           # 어휘 사전 만들기 (0=PAD '', 1=[UNK])
token_ids = vectorizer(text)                     # (1, 9) 정수
vocab = vectorizer.get_vocabulary()
vocab_size = len(vocab)                          # 8개 고유 토큰 + PAD + UNK = 10
print("Tokens:", [vocab[i] for i in token_ids.numpy()[0]])
print("Token IDs:", token_ids.numpy())           # 교안 출력: [[2 6 5 9 3 8 2 7 4]]

embedding = Embedding(vocab_size, 4)             # E: (10, 4)
emb_out = embedding(token_ids).numpy()           # (1, 9, 4)
E = embedding.get_weights()[0]                   # (10, 4) 학습 가능한 행렬

one_hot = np.eye(vocab_size)[token_ids.numpy()]  # (1, 9, 10) 원핫
manual = one_hot @ E                             # (1, 9, 10) @ (10, 4) = (1, 9, 4)
lookup = E[token_ids.numpy()]                    # 행 조회 (같은 결과, 훨씬 빠름)
print(np.allclose(emb_out, manual), np.allclose(emb_out, lookup))   # True True
# '최고가'(ID 2)가 두 번 나오면 두 위치의 벡터가 완전히 같음 (위치 정보 없음)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-10. [Transformer 텍스트] 모델 정의 (TokenAndPositionEmbedding → TransformerEncoder → MaskedGlobalMaxPooling1D)

**검색 키워드:** build_classifier, Functional API Transformer, num_classes 분기, sigmoid softmax 분기

**사용처:** 9-6의 셀 2 클래스들을 정의한 뒤 → **목적:** `num_classes`만 바꿔 이진/다중 모델을 만듦

```python
# 4-2의 셀 1, 셀 2(클래스 3개), 셀 3(build_classifier)을 먼저 실행
imdb_model = build_classifier(num_classes=2)              # Dense(1, sigmoid)
reuters_model = build_classifier(num_classes=46)          # Dense(46, softmax)
print(imdb_model.output_shape, reuters_model.output_shape) # (None, 1) (None, 46)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-11. [Transformer 텍스트] TokenAndPositionEmbedding (토큰 + 학습형 위치 임베딩, compute_mask)

**검색 키워드:** TokenAndPositionEmbedding, position_embedding, keras.ops.arange, compute_mask, not_equal, supports_masking

| 인자 | 의미 |
|---|---|
| `max_len` | 위치 임베딩 표의 행 수 (입력 길이 T ≤ max_len이어야 함) |
| `vocab_size` | 토큰 임베딩 표의 행 수 |
| `embed_dim` | 벡터 차원 d |

- 입력 `(B, T)` int → 출력 `(B, T, d)` float, 출력 mask `(B, T)` bool
- 수식: zₚ = E_tok[xₚ] + E_pos[p],  p = 0..T−1
- 파라미터: vocab_size·d + max_len·d = 10000·32 + 200·32 = **326,400**
- `compute_mask`가 `inputs != 0`을 돌려주므로, Functional 모델에서 다음 층의 `call(..., mask=...)`에 자동으로 들어갑니다. `supports_masking = True`는 mask 전달을 허용하는 표시입니다.
- 위치 임베딩이 없으면 self-attention은 **순서를 모릅니다** (입력 순서를 바꾸면 출력도 같은 방식으로 바뀌기만 하는 permutation-equivariant 연산, 풀링 후에는 순서 무관).

```python
# 단독 확인: 작은 입력으로 shape과 mask 보기 (4-2 셀 1, 2 실행 후)
emb = TokenAndPositionEmbedding(max_len=6, vocab_size=20, embed_dim=4)
toy = np.array([[5, 7, 9, 0, 0, 0],
                [3, 0, 0, 0, 0, 0]], dtype="int32")             # (2, 6), 0 = PAD
out = emb(toy)
print(out.shape)                                               # (2, 6, 4)
print(emb.compute_mask(toy))                                   # [[T T T F F F] [T F F F F F]]
# 같은 토큰이라도 위치가 다르면 벡터가 다름을 확인
toy2 = np.array([[5, 5, 0, 0, 0, 0]], dtype="int32")
o2 = emb(toy2).numpy()
print(np.allclose(o2[0, 0], o2[0, 1]))                         # False (위치 벡터가 다르게 더해짐)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-12. [Transformer 텍스트] TransformerEncoder (MHSA + FFN, Post-LN, attention_mask)

**검색 키워드:** TransformerEncoder, MultiHeadAttention key_dim, attention_mask expand_dims, Add & Norm, residual, Post-LN, FFN

| 인자 | 노트북 값 | 의미 |
|---|---|---|
| `embed_dim` | 32 | d_model, 입출력 차원 |
| `num_heads` | 2 | head 수 |
| `ff_dim` | 64 | FFN 은닉 차원 |
| `dropout` | 0.1 | attention 가중치, residual 앞 dropout |

- 입력 `(B, T, d)` + mask `(B, T)` → 출력 `(B, T, d)`, mask 그대로 전달
- `key_dim = embed_dim // num_heads = 16`: head마다 Q, K, V를 16차원으로 투영, 2개 head를 concat하면 32
- `attention_mask = expand_dims(mask, 1)` → `(B, 1, T)`: 행(query)은 전부, 열(key) 중 PAD인 열만 가림 → softmax(QKᵀ/√16 + M), M은 PAD 열에서 −∞
- 수식 (Post-LN): x = LN(X + Drop(MHA(X))),  y = LN(x + Drop(W₂ ReLU(W₁x + b₁) + b₂))
- 파라미터 (계산값): MHA 4,224 (Q, K, V 각 32·2·16 + 2·16 = 1,056, 출력 2·16·32 + 32 = 1,056) + FFN 4,192 (32·64+64 = 2,112, 64·32+32 = 2,080) + LN 2개 128 = **8,544**
- PDF 7쪽 코드에는 MHA에 `dropout=` 인자가 없지만, 노트북은 `dropout=dropout`(0.1)을 넣었습니다. 노트북이 최종본입니다.

```python
# attention_mask가 실제로 PAD를 가리는지 attention score로 확인 (4-2 셀 1, 2 실행 후)
enc = TransformerEncoder(embed_dim=4, num_heads=2, ff_dim=8)
x = emb(toy)                                                   # (2, 6, 4), 4-4-1의 emb, toy
mask = emb.compute_mask(toy)                                   # (2, 6)
_ = enc(x, mask=mask)                                          # 한 번 호출해서 가중치 생성
_, scores = enc.attention(x, x, attention_mask=keras.ops.expand_dims(mask, 1),
                          return_attention_scores=True)
print(scores.shape)                                            # (2, 2, 6, 6) = (B, heads, T_q, T_k)
print(np.round(keras.ops.convert_to_numpy(scores)[1, 0], 3))   # 둘째 샘플: key 1~5열(PAD)은 0
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-13. [Transformer 텍스트] MaskedGlobalMaxPooling1D (PAD를 −1e9로 바꾼 뒤 최대값)

**검색 키워드:** MaskedGlobalMaxPooling1D, masked max pooling, keras.ops.where, -1e9, 풀링

- 입력 `(B, T, d)` + mask `(B, T)` → 출력 `(B, d)`
- 수식: out[b, j] = max_{t : mask[b,t] = True} x[b, t, j]
- PAD 위치를 −1e9(매우 작은 값)로 바꾸면 최대값으로 절대 뽑히지 않습니다. 0으로 바꾸면 실제 값이 모두 음수인 차원에서 0이 뽑히는 오류가 생깁니다.
- 파라미터 0
- 참고: Keras 내장 `layers.GlobalMaxPooling1D`는 mask를 무시합니다. 반면 `layers.GlobalAveragePooling1D`는 mask를 반영합니다.

```python
pool = MaskedGlobalMaxPooling1D()
xx = keras.ops.convert_to_tensor(np.array([[[1., -5.], [3., -2.], [100., 100.]]], dtype="float32"))  # (1, 3, 2)
mm = keras.ops.convert_to_tensor(np.array([[True, True, False]]))                                  # 3번째는 PAD
print(pool(xx, mask=mm))      # [[3. -2.]]  ← PAD의 100이 무시됨
print(pool(xx))               # [[100. 100.]] ← mask가 없으면 PAD 값이 뽑힘
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-14. [ViT 전이학습] 모델 정의 (from_pretrained, num_labels, ignore_mismatched_sizes)

**검색 키워드:** TFViTForImageClassification from_pretrained, num_labels, 새 헤드, classification head 교체

**사용처:** 사전학습 백본 + 새 분류 헤드 → **목적:** 백본 가중치는 불러오고 헤드만 클래스 수에 맞게 새로 만듦

```python
from transformers import TFViTForImageClassification

model = TFViTForImageClassification.from_pretrained(
    checkpoint,
    num_labels=10,
    ignore_mismatched_sizes=True,
    use_safetensors=False,
)
# 로드할 때 "Some weights ... were not initialized from the model checkpoint ... ['classifier']" 경고는 정상
# (새 헤드가 무작위 초기화되었다는 뜻 → 그래서 fine-tuning이 필요)
print(model.config.num_labels, model.config.hidden_size, model.config.num_hidden_layers,
      model.config.num_attention_heads, model.config.patch_size, model.config.image_size)
# 10 768 12 12 16 224
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-15. [ViT 전이학습] ViT 내부 (patch embedding, CLS, position, encoder) 와 Keras로 직접 구현

**검색 키워드:** ViT 직접 구현, PatchEmbedding, Patches, CLS token, ViT from scratch, Keras ViT

**사용처:** "ViT 구조를 직접 구현하시오" 또는 사전학습 없이 비교할 때 (참고: 노트북에는 없는 코드, 18강 ViT 구조를 Keras 3로 옮긴 것) → **목적:** 패치화 → 선형 투영 → CLS → 위치 임베딩 → 인코더 → CLS 분류

> **주의:** 이 블록은 **Keras 3** 코드입니다. 위 ViT 노트북처럼 `TF_USE_LEGACY_KERAS=1`을 설정한 런타임에서는 `keras.ops`가 없어 실패합니다. **새 런타임**에서 실행하세요.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers

keras.utils.set_random_seed(42)

IMG, PATCH, D, HEADS, MLP, DEPTH, NUM_CLASSES = 32, 4, 64, 4, 128, 4, 10
NUM_PATCHES = (IMG // PATCH) ** 2          # (32/4)² = 64개 패치

class PatchEmbedding(layers.Layer):
    """(B, H, W, 3) → (B, N+1, D): 패치 선형 투영 + [CLS] + 학습형 위치 임베딩"""
    def __init__(self, patch_size, embed_dim, num_patches, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        # kernel=stride=patch 인 Conv2D = '패치를 펼쳐 같은 Dense를 적용'과 같은 연산
        self.proj = layers.Conv2D(embed_dim, kernel_size=patch_size, strides=patch_size)
        self.pos = layers.Embedding(num_patches + 1, embed_dim)          # CLS 자리 포함

    def build(self, input_shape):
        self.cls = self.add_weight(shape=(1, 1, self.embed_dim), initializer="zeros",
                                   trainable=True, name="cls_token")

    def call(self, x):
        x = self.proj(x)                                                 # (B, 8, 8, D)
        x = keras.ops.reshape(x, (-1, self.num_patches, self.embed_dim)) # (B, 64, D)
        b = keras.ops.shape(x)[0]
        cls = keras.ops.broadcast_to(self.cls, (b, 1, self.embed_dim))   # (B, 1, D)
        x = keras.ops.concatenate([cls, x], axis=1)                      # (B, 65, D)
        return x + self.pos(keras.ops.arange(self.num_patches + 1))      # 위치 임베딩 더하기

def vit_block(x, dim, heads, mlp_dim, dropout=0.1):
    # ViT는 Pre-LN: x + MHA(LN(x)), x + MLP(LN(x)), 활성화 GELU
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(h, h)
    x = layers.Add()([x, h])
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.Dense(mlp_dim, activation="gelu")(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(dim)(h)
    return layers.Add()([x, h])

def build_vit():
    inputs = keras.Input(shape=(IMG, IMG, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)                         # 0~1
    x = PatchEmbedding(PATCH, D, NUM_PATCHES)(x)                    # (B, 65, 64)
    for _ in range(DEPTH):
        x = vit_block(x, D, HEADS, MLP)                             # (B, 65, 64)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    cls_out = x[:, 0, :]                                            # [CLS] 출력 (B, 64)
    outputs = layers.Dense(NUM_CLASSES)(cls_out)                    # logits (B, 10)
    return keras.Model(inputs, outputs)

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()   # (50000, 32, 32, 3) uint8
y_train, y_test = y_train.ravel(), y_test.ravel()                            # (50000, 1) → (50000,)

vit = build_vit()
vit.compile(optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"])
vit.summary()
hist = vit.fit(x_train, y_train, validation_split=0.1, epochs=10, batch_size=128)
print("scratch ViT test acc:", vit.evaluate(x_test, y_test, verbose=0)[1])
# 사전학습 없이 작은 ViT는 CIFAR-10에서 CNN보다 낮게 나오는 것이 보통 (inductive bias 부족)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-16. [IK Transformer] 모델 정의 (Dense projection → PE → Encoder×2 → last token → head)

**검색 키워드:** IK 모델 정의, Dense projection, Lambda last token, regression head

**사용처:** 9-8의 셀 7, 8 클래스 정의 후 → **목적:** 연속값 입력을 임베딩 차원으로 투영하고 마지막 시점 표현으로 회귀

```python
EMBED_DIM, NUM_HEADS, FF_DIM = 64, 4, 128

inputs = keras.Input(shape=(TIME_STEPS, 6))
x = layers.Dense(EMBED_DIM)(inputs)                               # 6 → 64
x = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = layers.Lambda(lambda t: t[:, -1, :])(x)                       # h₃₀⁽²⁾
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.1)(x)
outputs = layers.Dense(6)(x)
model = keras.Model(inputs, outputs)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-17. [IK Transformer] SinusoidalPositionalEncoding(max_len, embed_dim)

**검색 키워드:** sinusoidal positional encoding 구현, div_term, sin cos 위치 인코딩, PE 공식

- 수식: PE(p, 2i) = sin(p / 10000^(2i/d)),  PE(p, 2i+1) = cos(p / 10000^(2i/d))
- `div_term = exp(2i · (−ln 10000 / d)) = 1 / 10000^(2i/d)` (로그로 계산해 수치 안정)
- 입력 `(B, max_len, d)` → 출력 같은 shape. **학습 파라미터 0개** (PDF 16쪽: "Adds temporal order without learned position parameters")
- `call`이 `inputs + self.pe`이므로 입력 길이가 **정확히 `max_len`**이어야 합니다 (TIME_STEPS를 바꾸면 이 층도 새 값으로 만들어야 함).

```python
# PE 행렬 그려 보기 (TensorFlow 불필요, 같은 공식)
def sinusoidal_pe(max_len, d):
    pos = np.arange(max_len)[:, None]
    div = np.exp(np.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe = np.zeros((max_len, d), dtype="float32")
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe

pe = sinusoidal_pe(30, 64)
print(pe.shape, pe[0, :4])         # (30, 64) [0. 1. 0. 1.] ← 위치 0: sin 0 = 0, cos 0 = 1
plt.imshow(pe, aspect="auto", cmap="RdBu"); plt.xlabel("dimension"); plt.ylabel("position")
plt.colorbar(); plt.title("Sinusoidal PE (30 × 64)"); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-18. [IK Transformer] TransformerEncoder (IK 버전, mask 없음)

**검색 키워드:** IK TransformerEncoder, dense1 dense2 FFN, mask 없는 encoder

| 인자 | 값 | 의미 |
|---|---|---|
| `embed_dim` | 64 | 입출력 차원 |
| `num_heads` | 4 | key_dim = 16 |
| `ff_dim` | 128 | FFN 은닉 |
| `dropout` | 0.1 | |

- 4장 텍스트 버전과 같은 Post-LN 블록. 차이: **padding이 없으므로 mask 인자가 없음**, FFN을 `keras.Sequential` 대신 `dense1`, `dense2`로 직접 씀.
- 수식: x = LN(X + Drop(MHA(X, X))),  y = LN(x + Drop(W₂ ReLU(W₁x + b₁) + b₂))
- 파라미터 (블록 하나, 계산값): MHA 16,640 (Q, K, V 각 64·4·16 + 4·16 = 4,160, 출력 4·16·64 + 64 = 4,160) + FFN 16,576 (64·128+128 = 8,320, 128·64+64 = 8,256) + LN 256 = **33,472**

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-19. [IK Transformer] 마지막 토큰 꺼내기 (Lambda x[:, -1, :])

**검색 키워드:** last token, Lambda 마지막 시점, x[:, -1, :], many-to-one

- 인코더 출력 h₁⁽²⁾ … h₃₀⁽²⁾ ∈ ℝ⁶⁴ 중 **h₃₀⁽²⁾**만 사용 (PDF 17쪽). 목표가 마지막 시점(30번째) 관절각이므로, self-attention으로 앞 29개 pose 정보를 이미 섞어 가진 마지막 위치 표현이 가장 직접적입니다.
- `(B, 30, 64)` → `(B, 64)`. 파라미터 0.
- Lambda 대신 쓸 수 있는 사용자 레이어 (저장/불러오기에 안전):

```python
class LastToken(layers.Layer):
    def call(self, inputs):
        return inputs[:, -1, :]          # (B, T, d) → (B, d)
# x = LastToken()(x)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-20. [시계열 Decoder] Causal mask (use_causal_mask=True, 하삼각 마스크)

교안 슬라이드 "Causal Self-Attention"의 표:

| | K/V 1 | K/V 2 | K/V 3 | K/V 4 |
|---|---|---|---|---|
| Q1 | ✓ | | | |
| Q2 | ✓ | ✓ | | |
| Q3 | ✓ | ✓ | ✓ | |
| Q4 | ✓ | ✓ | ✓ | ✓ |

- 각 위치는 **자기 자신과 이전 위치만** attention 합니다. 미래 위치는 가려집니다.
- 목적: **미래 정보 누수(future information leakage) 방지**.
- 수식: score(i, j) = q_i · k_j / √d_k, j > i 이면 score = −∞ → softmax 후 가중치 0.
- Keras에서는 `layers.MultiHeadAttention(...)(q, v, use_causal_mask=True)` 한 줄로 켭니다. 내부적으로 `ops.tril`로 하삼각 boolean 마스크 `(T, T)`를 만들어 씁니다.

NumPy로 직접 확인 (실행 확인함):

```python
import numpy as np

L = 5
mask = np.tril(np.ones((L, L), dtype=bool))            # 하삼각(대각 포함) True, 위쪽 False
print(mask.astype(int))

rng = np.random.default_rng(0)
scores = rng.normal(size=(L, L))                       # 임의의 attention score (Q·Kᵀ/√d 라고 가정)
scores = np.where(mask, scores, -1e9)                  # 미래 위치(j > i)를 −∞(아주 작은 값)로
w = np.exp(scores - scores.max(axis=1, keepdims=True)) # 수치 안정 softmax
w = w / w.sum(axis=1, keepdims=True)
print(np.round(w, 3))                                  # 위쪽 삼각형이 전부 0, 각 행 합 = 1
```

```text
[[1 0 0 0 0]
 [1 1 0 0 0]
 [1 1 1 0 0]
 [1 1 1 1 0]
 [1 1 1 1 1]]
[[1.    0.    0.    0.    0.   ]
 [0.28  0.72  0.    0.    0.   ]
 [0.32  0.622 0.058 0.    0.   ]
 [0.146 0.176 0.221 0.457 0.   ]
 [0.096 0.426 0.056 0.154 0.268]]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-21. [시계열 Decoder] 모델 정의 (projection → learned PE → DecoderBlock × 2 → Dense(1) → 마지막 24)

**사용처:** 셀 7/8. **목적:** backbone(119 출력, 추론용)과 model(24 출력, 학습용)을 **같은 레이어로** 만듭니다. 두 모델은 가중치를 공유하므로 model을 학습하면 backbone도 학습됩니다.

```python
import keras
from keras import layers

# (LearnedPositionalEmbedding, DecoderBlock 클래스는 7-7에서 정의)
EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT = 64, 4, 128, 0.1

inputs = keras.Input(shape=(MODEL_LEN, 1))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(MODEL_LEN, EMBED_DIM)(x)
x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
all_predictions = layers.Dense(1)(x)                   # (B, 119, 1)

backbone = keras.Model(inputs, all_predictions, name='decoder_only_backbone')
forecast_outputs = layers.Lambda(lambda x: x[:, -PRED_LEN:, :])(all_predictions)   # (B, 24, 1)
model = keras.Model(inputs, forecast_outputs, name='decoder_only_forecaster')

model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
model.summary()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-22. [시계열 Decoder] LearnedPositionalEmbedding (학습되는 위치 임베딩)

- 인자: `max_len`(위치 개수, 여기서 119), `embed_dim`(64)
- 입력 `(B, T, D)` → 출력 `(B, T, D)`, T ≤ max_len 이어야 함
- 수식: h_i = x_i + P[i], P ∈ ℝ^(max_len × D)는 학습 파라미터 (`Embedding` 가중치)
- 파라미터 수 = max_len × D = 119 × 64 = 7,616
- Sinusoidal PE(L19_03 IK 실습)와 달리 위치 벡터가 **학습**됩니다. 대신 학습 때 본 길이(max_len)보다 긴 입력은 처리할 수 없습니다.

```python
import keras
from keras import layers

class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(input_dim=max_len, output_dim=embed_dim)

    def call(self, inputs):                            # (B, T, D)
        positions = keras.ops.arange(0, keras.ops.shape(inputs)[1], 1)   # (T,) = 0..T-1
        return inputs + self.position_embedding(positions)              # (T, D)를 배치 축으로 브로드캐스팅
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-23. [시계열 Decoder] DecoderBlock (causal self-attention + FFN, Post-LN)

- 인자: `embed_dim=64`, `num_heads=4`, `ff_dim=128`, `dropout=0.1`
- 입력 `(B, T, 64)` → 출력 `(B, T, 64)` (모양 유지)
- 수식 (Post-LN):
  - A = MHA(X, X, X, causal)
  - H = LayerNorm(X + Dropout(A))
  - F = W₂·ReLU(W₁·H + b₁) + b₂
  - Y = LayerNorm(H + Dropout(F))
- MHA 내부: head h마다 Q_h = X·W_q^h, K_h = X·W_k^h, V_h = X·W_v^h (각 64→16),
  head_h = softmax(Q_h·K_hᵀ / √16 + M)·V_h, M(i,j) = 0 (j ≤ i), −∞ (j > i),
  출력 = concat(head_1..head_4)·W_o (64→64)
- 파라미터: MHA 16,640 + Dense1 8,320 + Dense2 8,256 + LN 2개 256 = **33,472**
- Encoder 블록과의 차이는 `use_causal_mask=True` 한 줄뿐입니다.

```python
class DecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads,
                                                   key_dim=embed_dim // num_heads,
                                                   dropout=dropout)
        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(inputs, inputs, use_causal_mask=True, training=training)
        x = self.norm1(inputs + self.dropout1(attention_output, training=training))
        ffn_output = self.dense2(self.dense1(x))
        return self.norm2(x + self.dropout2(ffn_output, training=training))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-24. [시계열 Decoder] causal mask를 직접 만들어 넘기기 (attention_mask, tril)

**사용처:** "use_causal_mask를 쓰지 말고 마스크를 직접 만들어라" 같은 변형. `attention_mask`는 `(B, T_q, T_k)` boolean, True = 볼 수 있음.

```python
import keras
from keras import layers

class DecoderBlockManualMask(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads,
                                                   key_dim=embed_dim // num_heads,
                                                   dropout=dropout)
        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        T = keras.ops.shape(inputs)[1]
        causal = keras.ops.tril(keras.ops.ones((T, T), dtype='bool'))        # (T, T) 하삼각 True
        causal = keras.ops.expand_dims(causal, 0)                             # (1, T, T) → 배치로 브로드캐스팅
        attention_output = self.attention(inputs, inputs, attention_mask=causal, training=training)
        x = self.norm1(inputs + self.dropout1(attention_output, training=training))
        ffn_output = self.dense2(self.dense1(x))
        return self.norm2(x + self.dropout2(ffn_output, training=training))
```

**causal mask가 제대로 동작하는지 확인 (attention score 상삼각이 0인지)**

```python
import numpy as np
import keras
from keras import layers

mha = layers.MultiHeadAttention(num_heads=4, key_dim=16)
x = np.random.randn(2, 6, 64).astype('float32')                 # (B=2, T=6, D=64)
out, scores = mha(x, x, use_causal_mask=True, return_attention_scores=True)
print(out.shape, scores.shape)                                  # (2, 6, 64) (2, 4, 6, 6) = (B, heads, T_q, T_k)
print(np.round(np.array(scores[0, 0]), 3))                      # 첫 샘플, 첫 head: 위쪽 삼각형이 전부 0
print('상삼각 합:', float(np.triu(np.array(scores[0, 0]), k=1).sum()))   # 0.0
```

**미래 값을 바꿔도 앞 위치 출력이 안 바뀌는지 확인 (누수 검사)**

```python
# backbone 학습 후 실행. 위치 100의 입력을 바꾸면 위치 0~99 출력은 그대로여야 함
x0 = X_test[:1].copy()
x1 = x0.copy(); x1[0, 100, 0] += 5.0
o0 = backbone(x0, training=False).numpy()[0, :, 0]
o1 = backbone(x1, training=False).numpy()[0, :, 0]
print('위치 0~99 최대 차이  :', np.abs(o0[:100] - o1[:100]).max())    # 0 에 가까움 (부동소수점 오차 수준)
print('위치 100~ 최대 차이  :', np.abs(o0[100:] - o1[100:]).max())    # 0 보다 큼
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-25. [시계열 Enc-Dec] 모델 정의 (Encoder 스택 + Decoder 스택 + residual head)

**사용처:** 셀 8. **목적:** 입력 2개짜리 Functional 모델. 레이어 객체를 변수에 저장해 두어야 셀 10에서 inference 모델을 만들 때 재사용할 수 있습니다.

```python
import keras
from keras import layers

EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT = 64, 4, 128, 0.1

encoder_inputs = keras.Input(shape=(CONTEXT_LEN, len(aux_columns)), name='encoder_inputs')
encoder_projection = layers.Dense(EMBED_DIM)
encoder_position = LearnedPositionalEmbedding(CONTEXT_LEN, EMBED_DIM)
encoder1 = EncoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
encoder2 = EncoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
encoder_outputs = encoder2(encoder1(encoder_position(encoder_projection(encoder_inputs))))   # (B, 96, 64)

decoder_inputs = keras.Input(shape=(DECODER_LEN, 1), name='decoder_inputs')
decoder_projection = layers.Dense(EMBED_DIM)
decoder_position = LearnedPositionalEmbedding(DECODER_LEN, EMBED_DIM)
decoder1 = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
decoder2 = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
dec = decoder_position(decoder_projection(decoder_inputs))
dec = decoder1(dec, encoder_outputs)
dec = decoder2(dec, encoder_outputs)
residual_head = layers.Dense(1)
all_residuals = residual_head(dec)                                         # (B, 119, 1)
forecast_residuals = layers.Lambda(lambda x: x[:, -PRED_LEN:, :])(all_residuals)   # (B, 24, 1)

model = keras.Model([encoder_inputs, decoder_inputs], forecast_residuals,
                    name='encoder_decoder_residual_forecaster')
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-26. [시계열 Enc-Dec] EncoderBlock (마스크 없는 self-attention + FFN)

- 인자: `embed_dim=64`, `num_heads=4`, `ff_dim=128`, `dropout=0.1`
- 입력 `(B, 96, 64)` → 출력 `(B, 96, 64)`
- 수식: H = LN(X + Drop(MHA(X, X))), Y = LN(H + Drop(FFN(H)))
- 7장 DecoderBlock과 차이: `use_causal_mask` 없음 (모든 시점을 양방향으로 봄)
- 파라미터 33,472

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-27. [시계열 Enc-Dec] DecoderBlock (causal self-attention → cross-attention → FFN, LayerNorm 3개)

- 인자: 같음. `call(inputs, encoder_outputs, training=None)`: **입력이 2개**
- 입력 `(B, 119, 64)`, `(B, 96, 64)` → 출력 `(B, 119, 64)`
- 수식:
  - H₁ = LN₁(X + Drop(MHA_self(X, X, causal)))
  - H₂ = LN₂(H₁ + Drop(MHA_cross(Q=H₁, K=E, V=E)))
  - Y = LN₃(H₂ + Drop(FFN(H₂)))
  - cross-attention 가중치: softmax(Q·Kᵀ/√16), shape (B, 4, 119, 96). 행 i는 "decoder 위치 i가 보조변수 96시점 각각을 얼마나 참고하는지"
- 파라미터: MHA 2개 33,280 + FFN 16,576 + LN 3개 384 = **50,240**
- Keras `MultiHeadAttention`의 인자 순서는 `(query, value, key=None)`입니다. 노트북은 `query=`, `value=`, `key=`를 이름으로 줘서 헷갈리지 않게 했습니다. key를 생략하면 key = value.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-28. [시계열 Patch] 모델 정의, 학습

```python
import keras
from keras import layers

EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT = 64, 4, 128, 0.1
inputs = keras.Input(shape=(N_PATCHES, PATCH_LEN))
x = layers.Dense(EMBED_DIM)(inputs)                    # patch projection
x = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = layers.Flatten()(x)                                # (B, 704)
outputs = layers.Dense(PRED_LEN)(x)                    # (B, 24)
model = keras.Model(inputs, outputs, name='channel_independent_patch_transformer')
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])

early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(X_train_ci, y_train_ci, validation_data=(X_val_ci, y_val_ci),
                    epochs=100, batch_size=128, shuffle=False, callbacks=[early_stopping], verbose=1)
# FS1: model.fit(X_train_patch, y_train_res[..., 0], validation_data=(X_val_patch, y_val_res[..., 0]), batch_size=64, ...)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-29. [시계열 Patch] TransformerEncoder (patch token용, 마스크 없음)

- 인자: `embed_dim=64`, `num_heads=4`, `ff_dim=128`, `dropout=0.1`
- 입력/출력 `(B, 11, 64)`, attention 가중치 `(B, 4, 11, 11)`
- 수식: H = LN(X + Drop(MHA(X, X))), Y = LN(H + Drop(W₂·ReLU(W₁H + b₁) + b₂))
- 파라미터 33,472
- 7장 DecoderBlock과 같은 구조에서 `use_causal_mask`만 뺀 것입니다. Patch 모델의 입력은 전부 과거라 양방향 attention이어도 누수가 없습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-30. [I-JEPA] 모델 정의 (TransformerBlock, PatchTransformerEncoder, JEPAPredictor)

**사용처:** 셀 4~7
**목적:** context encoder와 target encoder는 같은 클래스(`PatchTransformerEncoder`)로 두 개 만들고, predictor는 따로 만듭니다. 서브클래싱 모델은 **한 번 호출해야 가중치가 생기므로** dummy 입력으로 build 후 `set_weights`로 복사합니다.
**검색 키워드:** TransformerBlock, PatchTransformerEncoder, JEPAPredictor, add_weight, position embedding, cross attention, set_weights, build

```python
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

    def call(self, x, training=False):
        a = self.attn(x, x, training=training)        # self-attention
        x = self.norm1(x + a)                         # Add & Norm (Post-LN)
        f = self.ffn(x, training=training)
        return self.norm2(x + f)                      # Add & Norm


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
        self.blocks = [TransformerBlock(embed_dim, num_heads, ff_dim) for _ in range(depth)]
        self.final_norm = layers.LayerNormalization()

    def call(self, patches, indices, training=False):
        selected = tf.gather(patches, indices, axis=1)                # 원하는 위치 patch만
        x = self.projection(selected)
        pos = tf.gather(self.position_embedding[0], indices, axis=0)  # 그 위치의 위치 임베딩
        x = x + pos[None, :, :]
        for block in self.blocks:
            x = block(x, training=training)
        return self.final_norm(x)


class JEPAPredictor(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.target_token = self.add_weight(
            name="target_query_token", shape=(1, 1, embed_dim),
            initializer="random_normal", trainable=True,
        )
        self.target_position_embedding = self.add_weight(
            name="target_position_embedding", shape=(1, num_patches, embed_dim),
            initializer="random_normal", trainable=True,
        )
        self.cross_attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim),
        ])

    def call(self, context_repr, target_indices, training=False):
        batch_size = tf.shape(context_repr)[0]
        target_pos = tf.gather(self.target_position_embedding[0], target_indices, axis=0)
        query = self.target_token + target_pos[None, :, :]
        query = tf.repeat(query, repeats=batch_size, axis=0)
        predicted = self.cross_attention(query=query, key=context_repr, value=context_repr, training=training)
        x = self.norm1(query + predicted)
        return self.norm2(x + self.ffn(x, training=training))


# ── 초기화 + build + 가중치 복사 ──
online_encoder = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
target_encoder = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
predictor = JEPAPredictor(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM)

all_indices = np.arange(NUM_PATCHES, dtype=np.int32)

dummy_images = tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3))
dummy_patches = patchify(dummy_images)
dummy_context, dummy_target = sample_block_indices()

context_repr = online_encoder(dummy_patches, dummy_context)   # build
_ = target_encoder(dummy_patches, all_indices)                # build
_ = predictor(context_repr, dummy_target)                     # build

target_encoder.set_weights(online_encoder.get_weights())      # θ_target = θ_online 로 시작
target_encoder.trainable = False

print("Online encoder params:", online_encoder.count_params())
print("Predictor params:", predictor.count_params())
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-31. [VAE] 모델 정의 (Sampling, Encoder, Decoder)

**사용처:** 데이터 준비 다음. **목적:** encoder는 z 한 점이 아니라 분포의 파라미터 (μ, log σ²)를 내고, Sampling 레이어가 z를 뽑습니다. decoder는 z를 이미지로 되돌립니다.

```python
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon   # z = μ + σ ⊙ ε

# Encoder: (28,28,1) → μ, log σ², z  (각 (None, LATENT_DIM))
encoder_inputs = keras.Input(shape=(28, 28, 1), name="encoder_input")
x = layers.Flatten()(encoder_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(128, activation="relu")(x)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
encoder.summary()

# Decoder: (LATENT_DIM,) → (28,28,1)
latent_inputs = keras.Input(shape=(LATENT_DIM,), name="z_sampling")
x = layers.Dense(128, activation="relu")(latent_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(28 * 28, activation="sigmoid")(x)
decoder_outputs = layers.Reshape((28, 28, 1))(x)
decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
decoder.summary()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-32. [VAE] Sampling 레이어 (reparameterization trick)

**검색 키워드:** Sampling 레이어, reparameterization trick 코드, KL divergence 식, KL 직접 계산, BCE 합, train_step 구조, test_step, metrics property, GradientTape



```python
class Sampling(layers.Layer):
    """z = μ + σ ⊙ ε,  ε ~ N(0, I),  σ = exp(½ · log σ²)
    - 입력: [z_mean, z_log_var], 둘 다 (batch, latent_dim)
    - 출력: z, (batch, latent_dim)
    - 학습 가중치 없음 (파라미터 0개)
    """
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))   # tf.shape: 배치 크기가 None이어도 실행 시점 값 사용
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
```

- **왜 이렇게 하나:** z ~ N(μ, σ²)를 직접 뽑으면 "뽑기" 연산에는 기울기가 없어 encoder까지 역전파가 안 됩니다. 무작위성을 ε로 따로 빼면 z = μ + σ·ε는 μ, σ에 대해 미분 가능한 식이 됩니다 (∂z/∂μ = 1, ∂z/∂σ = ε).
- **왜 log σ²를 내나:** σ²는 양수여야 하는데 Dense 출력은 음수도 됩니다. log σ²를 내고 exp를 씌우면 항상 양수이고 수치적으로도 안정합니다. σ = exp(0.5·log σ²) = √σ².
- **`tf.shape(z_mean)` vs `z_mean.shape`:** 심볼릭 텐서에서 `z_mean.shape`는 (None, 2)라 None이 들어가면 에러가 납니다. `tf.shape`는 실행 시점 실제 배치 크기를 씁니다.

참고: Keras 3 백엔드 독립 버전 (TensorFlow 대신 `keras.ops`, `keras.random` 사용. Keras 공식 VAE 예제 방식)

```python
import keras
from keras import layers, ops

class Sampling(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seed_generator = keras.random.SeedGenerator(1337)   # Keras 3 난수 상태

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = ops.shape(z_mean)[0]
        dim = ops.shape(z_mean)[1]
        epsilon = keras.random.normal(shape=(batch, dim), seed=self.seed_generator)
        return z_mean + ops.exp(0.5 * z_log_var) * epsilon
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-33. [GAN] 모델 정의 (Generator, Discriminator)

**사용처:** 데이터 다음. **목적:** G는 Dense로 7×7 특징맵을 만든 뒤 Conv2DTranspose(stride 2)로 7 → 14 → 28 upsampling. D는 Conv2D(stride 2)로 28 → 14 → 7 downsampling 후 logit 1개.

```python
def build_generator():
    model = keras.Sequential(name="Generator")
    model.add(layers.Input(shape=(LATENT_DIM,)))
    model.add(layers.Dense(7 * 7 * 128, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Reshape((7, 7, 128)))
    model.add(layers.Conv2DTranspose(64, kernel_size=5, strides=2, padding="same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(1, kernel_size=5, strides=2, padding="same", activation="tanh"))
    return model

def build_discriminator():
    model = keras.Sequential(name="Discriminator")
    model.add(layers.Input(shape=(28, 28, 1)))
    model.add(layers.Conv2D(64, kernel_size=5, strides=2, padding="same"))
    model.add(layers.LeakyReLU(negative_slope=0.2))
    model.add(layers.Dropout(0.3))
    model.add(layers.Conv2D(128, kernel_size=5, strides=2, padding="same"))
    model.add(layers.LeakyReLU(negative_slope=0.2))
    model.add(layers.Dropout(0.3))
    model.add(layers.Flatten())
    model.add(layers.Dense(1))
    return model

generator = build_generator()
discriminator = build_discriminator()
generator.summary()
discriminator.summary()

# 학습 전 출력 확인
fixed_noise = tf.random.normal([16, LATENT_DIM], seed=SEED)
generated = generator(fixed_noise, training=False)
print(generated.shape)                                          # (16, 28, 28, 1)
print(discriminator(generated, training=False).shape)           # (16, 1)
plt.figure(figsize=(4, 4))
for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(generated[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.axis("off")
plt.suptitle("Before Training"); plt.tight_layout(); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-34. [GAN] ProGAN 모델 불러오기 (TensorFlow Hub, hub.KerasLayer)

**검색 키워드:** ProGAN 로드, ProGAN 생성 함수, seed별 생성, ProGAN 보간 그리기


**사용처:** 첫 셀. **목적:** URL 한 줄로 사전학습 생성기를 가져옵니다. 출력 범위, shape를 바로 확인합니다.

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_hub as hub

module = hub.KerasLayer('https://tfhub.dev/google/progan-128/1')
latent_dim = 512

test = module(tf.random.normal([2, latent_dim]))
print(test.shape, test.dtype)                                         # (2, 128, 128, 3) float32
print("min/max:", float(tf.reduce_min(test)), float(tf.reduce_max(test)))   # 대략 0 ~ 1
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-35. [VQ-VAE] Encoder / Decoder 정의 (Conv2D stride 2, Conv2DTranspose)

**사용처:** 셀 3, 5
**목적:** stride 2 conv 두 번으로 28 → 14 → 7 다운샘플, ConvTranspose 두 번으로 7 → 14 → 28 업샘플. encoder 마지막 채널 = decoder 입력 채널 = `LATENT_DIM`.
**검색 키워드:** build_encoder, build_decoder, Conv2DTranspose, 다운샘플, 업샘플, 1x1 conv

```python
def build_encoder():
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, kernel_size=4, strides=2, padding="same", activation="relu")(inputs)   # (14, 14, 32)
    x = layers.Conv2D(64, kernel_size=4, strides=2, padding="same", activation="relu")(x)        # (7, 7, 64)
    outputs = layers.Conv2D(LATENT_DIM, kernel_size=1, padding="same")(x)                        # (7, 7, 32)
    return keras.Model(inputs, outputs, name="encoder")

def build_decoder():
    inputs = keras.Input(shape=(7, 7, LATENT_DIM))
    x = layers.Conv2DTranspose(64, kernel_size=4, strides=2, padding="same", activation="relu")(inputs)  # (14, 14, 64)
    x = layers.Conv2DTranspose(32, kernel_size=4, strides=2, padding="same", activation="relu")(x)       # (28, 28, 32)
    outputs = layers.Conv2D(1, kernel_size=3, padding="same", activation="sigmoid")(x)                   # (28, 28, 1)
    return keras.Model(inputs, outputs, name="decoder")

encoder = build_encoder(); encoder.summary()
decoder = build_decoder(); decoder.summary()
```

**크기 공식 (padding="same")**

```text
Conv2D           출력 = ceil(입력 / stride)         28 → 14 → 7
Conv2DTranspose  출력 = 입력 × stride               7 → 14 → 28
(padding="valid": Conv 출력 = floor((입력 − k) / s) + 1, ConvT 출력 = (입력 − 1)·s + k)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-36. [VQ-VAE] Vector Quantizer (codebook, nearest neighbor, VQ 손실, straight-through)

**사용처:** 셀 4. VQ-VAE의 핵심. "VectorQuantizer를 구현하라"면 이 블록.
**목적:** z_e의 각 위치 벡터를 codebook에서 가장 가까운 벡터로 바꾸고(argmin), 손실 두 개를 `add_loss`로 등록, straight-through로 gradient를 encoder에 전달.
**검색 키워드:** VectorQuantizer, get_code_indices, indices_to_embeddings, codebook loss, commitment loss, straight-through estimator, add_loss, argmin, tf.gather

```python
class VectorQuantizer(layers.Layer):
    def __init__(self, num_codes, code_dim, commitment_cost=0.25, **kwargs):
        super().__init__(**kwargs)
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost
        self.codebook = self.add_weight(
            name="codebook",
            shape=(num_codes, code_dim),
            initializer=keras.initializers.RandomUniform(minval=-1.0 / num_codes, maxval=1.0 / num_codes),
            trainable=True,
        )

    def get_code_indices(self, z_e):
        flat_z = tf.reshape(z_e, [-1, self.code_dim])                       # (B·H·W, D)
        distances = (
            tf.reduce_sum(flat_z ** 2, axis=1, keepdims=True)                # ‖z‖²  (M, 1)
            + tf.reduce_sum(self.codebook ** 2, axis=1)                      # ‖e‖²  (K,)
            - 2.0 * tf.matmul(flat_z, self.codebook, transpose_b=True)      # −2 z·e (M, K)
        )
        indices = tf.argmin(distances, axis=1)                               # (M,)
        input_shape = tf.shape(z_e)
        return tf.reshape(indices, [input_shape[0], input_shape[1], input_shape[2]])   # (B, H, W)

    def indices_to_embeddings(self, indices):
        return tf.gather(self.codebook, indices)                             # (B, H, W, D)

    def call(self, z_e):
        indices = self.get_code_indices(z_e)
        z_q = self.indices_to_embeddings(indices)
        codebook_loss = tf.reduce_mean((tf.stop_gradient(z_e) - z_q) ** 2)
        commitment_loss = tf.reduce_mean((z_e - tf.stop_gradient(z_q)) ** 2)
        self.add_loss(codebook_loss + self.commitment_cost * commitment_loss)
        return z_e + tf.stop_gradient(z_q - z_e)                             # straight-through

quantizer = VectorQuantizer(NUM_CODES, LATENT_DIM, commitment_cost=COMMITMENT_COST, name="vector_quantizer")
```

**수식 (유니코드)**

```text
양자화 (nearest neighbor)
  k*(i) = argmin_k ‖z_e(i) − e_k‖²₂            i = 7×7 위치, k = 0..63
  z_q(i) = e_{k*(i)}                            token = k*(i)

거리 전개 (코드가 쓰는 방식, 행렬곱 한 번으로 모든 쌍 계산)
  ‖z − e‖² = ‖z‖² + ‖e‖² − 2·z·e
  distances[m, k] = Σ_d z[m,d]² + Σ_d e[k,d]² − 2 Σ_d z[m,d]·e[k,d]    → (M, K)

손실 (sg = stop_gradient)
  L_codebook   = mean( (sg(z_e) − z_q)² )       → codebook e만 움직임 (z_e 쪽으로)
  L_commitment = mean( (z_e − sg(z_q))² )       → encoder만 움직임 (선택한 code 근처에 머물게)
  L_total      = MSE(x, x̂) + L_codebook + β·L_commitment,   β = 0.25

Straight-through estimator
  z_q_st = z_e + sg(z_q − z_e)
  순전파: z_q_st = z_q                 (decoder는 양자화된 값을 받음)
  역전파: ∂z_q_st/∂z_e = I             (argmin은 미분 불가 → decoder gradient를 z_e로 그대로 복사)
```

**NumPy로 nearest-neighbor 양자화 직접 구현 (검산, 손계산 문제용)**

```python
import numpy as np

def vq_numpy(z_e, codebook):
    """z_e: (B, H, W, D), codebook: (K, D) → indices (B, H, W), z_q (B, H, W, D)"""
    B, H, W, D = z_e.shape
    flat = z_e.reshape(-1, D)                                          # (M, D)
    # 방법 1: 브로드캐스팅으로 직접 (M, K, D) → (M, K)
    d1 = ((flat[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=-1)
    # 방법 2: 전개식 (노트북과 같음)
    d2 = (flat ** 2).sum(1, keepdims=True) + (codebook ** 2).sum(1) - 2 * flat @ codebook.T
    assert np.allclose(d1, d2)                                         # 두 방법 결과 같음
    idx = d1.argmin(axis=1)                                            # (M,)
    return idx.reshape(B, H, W), codebook[idx].reshape(B, H, W, D)

# 손계산 예: code 3개 (2차원)
codebook = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 2.0]])
z = np.array([[[[0.9, 0.8], [-0.7, 1.5]]]])                            # (1, 1, 2, 2): 위치 2개
idx, zq = vq_numpy(z, codebook)
print(idx)    # [[[1 2]]]  (0.9,0.8)은 (1,1)에, (−0.7,1.5)는 (−1,2)에 가장 가까움
print(zq)     # [[[[ 1.  1.] [-1.  2.]]]]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 5-37. [VQ-VAE] 핵심 함수, 클래스 정리 (인자, 반환 shape)

**검색 키워드:** 함수 표, VectorQuantizer 인자, decode_token_maps 반환

| 함수/클래스 | 인자 | 반환 | 핵심 |
|---|---|---|---|
| `build_encoder()` | 없음 (전역 `LATENT_DIM`) | `keras.Model` (None,28,28,1)→(None,7,7,32) | Conv s2 ×2 + 1×1 Conv |
| `build_decoder()` | 없음 | `keras.Model` (None,7,7,32)→(None,28,28,1) | ConvT s2 ×2 + Conv sigmoid |
| `VectorQuantizer(num_codes, code_dim, commitment_cost=0.25, **kwargs)` | K, D, β, name | Layer | `codebook` (K, D) 학습 가중치 |
| `.get_code_indices(z_e)` | (B, H, W, D) | (B, H, W) int64 | 거리 전개 + argmin |
| `.indices_to_embeddings(indices)` | (B, H, W) int | (B, H, W, D) | `tf.gather(codebook, indices)` |
| `.call(z_e)` | (B, H, W, D) | (B, H, W, D) (z_q_st) | `add_loss(codebook + β·commitment)`, STE |
| `decode_token_maps(token_maps)` | (N, 7, 7) int | (N, 28, 28, 1) numpy | lookup → `decoder.predict` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 6. 컴파일, 학습 (콜백, TensorBoard, custom train_step)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-1. [CNN] 컴파일, 학습 (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, validation_split)

**검색 키워드:** compile, fit, validation_split 0.25, EarlyStopping patience, restore_best_weights, ModelCheckpoint .keras, ReduceLROnPlateau factor 0.5, min_lr, 학습률 스케줄링

**사용처:** 모델을 만든 뒤 학습할 때 → **목적:** 검증 손실로 모델 선택(조기 종료, 최고 모델 저장), 정체될 때 학습률을 절반으로 줄여 더 내려가게 합니다.

```python
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

early_stopping = EarlyStopping(monitor="val_loss", patience=8,
                               restore_best_weights=True, verbose=1)
checkpoint = ModelCheckpoint("mnist_cnn2_best.keras", monitor="val_loss",
                             save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                              min_lr=1e-5, verbose=1)

history = model.fit(
    X_train, y_train_onehot,                 # X_train: (60000, 28, 28, 1)
    validation_split=0.25,                   # 마지막 15,000장 = 검증
    epochs=30,
    batch_size=128,
    callbacks=[early_stopping, checkpoint, reduce_lr],
    verbose=1,
)

print(history.history.keys())                # loss, accuracy, val_loss, val_accuracy, (learning_rate)
best_epoch = int(np.argmin(history.history["val_loss"])) + 1
print("best epoch:", best_epoch, "best val_loss:", min(history.history["val_loss"]))
```

**세 모델의 학습 설정 비교 (노트북 값)**

| 모델 | batch | EarlyStopping patience | ReduceLROnPlateau | 저장 파일 |
|---|---|---|---|---|
| FC | 200 | 10 | 없음 | `mnist_fc_best.keras` |
| Basic CNN | 200 | 5 | 없음 | `mnist_cnn1_best.keras` |
| Deeper CNN | 128 | 8 (PDF 21쪽은 5) | factor 0.5, patience 3 (PDF는 2), min_lr 1e-5 | `mnist_cnn2_best.keras` |

> 노트북 설명: "원본 notebook에서는 training에서 `reduce_lr`을 사용하지만 앞선 셀에서 정의되지 않은 경우가 있었습니다." 그래서 4.3 셀에서 `reduce_lr`을 먼저 정의합니다. 이 셀을 건너뛰면 `NameError: name 'reduce_lr' is not defined`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-2. [CIFAR-10 TensorBoard] TensorBoard 콜백 (log_dir timestamp, histogram_freq, EarlyStopping, ModelCheckpoint)

**검색 키워드:** TensorBoard callback, log_dir, datetime.now().strftime, %Y%m%d-%H%M%S, histogram_freq=1, 로그 폴더, run 구분

**사용처:** `fit` 전에 콜백을 준비할 때 → **목적:** 실행할 때마다 **시각이 붙은 새 폴더**에 로그를 저장해, 노트북을 여러 번 실행해도 TensorBoard에서 run을 구분해 비교합니다.

```python
import datetime
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
# PDF 29쪽은 줄바꿈 버전: log_dir = "logs/fit/" + \
#                             datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

tensorboard_cb = TensorBoard(log_dir=log_dir, histogram_freq=1)

early_stopping = EarlyStopping(monitor="val_loss", patience=8,
                               restore_best_weights=True, verbose=1)
checkpoint = ModelCheckpoint("cifar10_cnn_best.keras", monitor="val_loss",
                             save_best_only=True, verbose=1)

print("TensorBoard log directory:", log_dir)
```

**`strftime` 형식 문자**

| 코드 | 뜻 | 예 |
|---|---|---|
| `%Y` | 4자리 연도 | 2026 |
| `%m` | 월 (2자리) | 12 |
| `%d` | 일 | 02 |
| `%H` | 시 (24시간) | 15 |
| `%M` | 분 | 30 |
| `%S` | 초 | 12 |

**`TensorBoard` 주요 인자**

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `log_dir` | `"logs"` | 로그를 쓸 폴더. 안에 `train/`, `validation/` 하위 폴더가 생김 |
| `histogram_freq` | 0 | N epoch마다 층별 가중치, bias 히스토그램 기록. 0이면 Histograms 탭 비어 있음 |
| `write_graph` | True | 모델 계산 그래프 기록 (Graphs 탭) |
| `write_images` | False | 가중치를 이미지로 기록 |
| `update_freq` | `"epoch"` | `"batch"` 또는 정수 N이면 N batch마다 기록 (더 촘촘한 곡선) |
| `profile_batch` | 0 | 성능 프로파일링할 batch 범위 (예: `(10, 20)`) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-3. [CIFAR-10 TensorBoard] 학습, 평가 (fit with callbacks, evaluate)

**검색 키워드:** fit callbacks tensorboard_cb, validation_split, evaluate, test accuracy

**사용처:** 콜백 준비 후 → **목적:** 세 콜백을 함께 넣어 학습하면서 로그를 기록하고, 끝나면 test 성능을 확인합니다.

```python
history = model.fit(
    X_train, y_train,
    validation_split=0.25,
    epochs=30,
    batch_size=128,
    callbacks=[tensorboard_cb, early_stopping, checkpoint],
    verbose=1
)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
```

**보충: TensorBoard 없이 같은 정보 보기 (TensorBoard가 안 뜰 때 대체 답안)**

```python
import numpy as np
import matplotlib.pyplot as plt

h = history.history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key in zip(axes, ["loss", "accuracy"]):
    ax.plot(h[key], label="train")
    ax.plot(h["val_" + key], label="validation")
    ax.set_title("epoch_" + key); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

best = int(np.argmin(h["val_loss"]))
print(f"val_loss 최저 epoch: {best + 1} (val_loss {h['val_loss'][best]:.4f})")
print("학습한 epoch 수:", len(h["loss"]))   # EarlyStopping이면 best + 1 + patience(8)
```

**보충: 혼동행렬, 클래스별 정확도**

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
y_true = np.argmax(y_test, axis=1)                        # 원핫 → 정수
cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", xticks_rotation=45)
plt.show()
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-4. [CIFAR-10 TensorBoard] TensorBoard 실행과 탭 읽기 (%load_ext tensorboard, Scalars, Graphs, Histograms, Time Series)

**검색 키워드:** %load_ext tensorboard, %tensorboard --logdir, reload_ext, Scalars, Graphs, Distributions, Histograms, Time Series, Smoothing, epoch_loss, epoch_accuracy, epoch_learning_rate

**사용처:** 학습이 끝난 뒤(학습 중에도 가능) → **목적:** 로그 폴더를 TensorBoard로 열어 곡선, 그래프, 분포를 봅니다.

```python
# Colab 노트북 셀에서 (매직 명령)
%load_ext tensorboard
%tensorboard --logdir logs/fit
```

```python
# 이미 로드한 세션에서 다시 열 때
%reload_ext tensorboard
%tensorboard --logdir logs/fit --port 6007
```

**탭별 확인 항목 (노트북 "TensorBoard에서 확인할 항목")**

| 탭 | 보이는 것 | 필요한 설정 |
|---|---|---|
| **Scalars** | `epoch_loss`, `epoch_accuracy` (train, validation 두 곡선) | 기본 |
| **Graphs** | 모델 계산 그래프 (층 연결 구조) | `write_graph=True` (기본) |
| **Histograms** | epoch에 따른 층별 가중치(kernel), bias, BN gamma/beta 분포 | `histogram_freq=1` |
| **Distributions** | 같은 분포를 백분위 띠로 | `histogram_freq=1` |
| **Time Series** | 여러 run의 곡선을 한 화면에서 비교 | run이 2개 이상 |

**PDF 30쪽 화면에서 보이는 것:** 상단 탭 TIME SERIES, SCALARS, GRAPHS, DISTRIBUTIONS, HISTOGRAMS / 왼쪽 Smoothing 슬라이더 0.6, Horizontal Axis(STEP, RELATIVE, WALL) / Runs 목록에 `<시각>/train`, `<시각>/validation` 두 개 / 오른쪽에 `epoch_accuracy`, `epoch_learning_rate`, `epoch_loss` 그래프(가로축 epoch 0~30).

**읽는 법**

- 왼쪽 **Runs**에서 run을 체크/해제해 비교합니다. 폴더 이름 `20261202-153012/train`이 run 이름입니다.
- **Smoothing**은 곡선을 부드럽게 보여 주는 표시 설정일 뿐, 실제 값은 연한 선입니다.
- 과적합 시점: Scalars의 `epoch_loss`에서 validation 곡선이 최저점을 찍고 다시 오르기 시작하는 epoch.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-5. [CIFAR-10 TensorBoard] 핵심 함수 직접 구현 (run 이름 붙이기, 여러 run 비교, tf.summary, 로그 파일 읽기)

**검색 키워드:** make_tb_callback, run 이름, 하이퍼파라미터 비교, tf.summary.create_file_writer, tf.summary.scalar, tf.summary.image, 사용자 정의 로그, LambdaCallback, summary_iterator, 로그 읽기, rm -rf logs

노트북에는 사용자 정의 함수가 없습니다. 시험에서 "두 설정을 TensorBoard로 비교하라", "학습 이미지를 TensorBoard에 올려라" 같은 변형에 대비한 헬퍼입니다(노트북에 없음).

**(1) run 이름이 붙은 TensorBoard 콜백 만들기**

```python
import datetime
from tensorflow.keras.callbacks import TensorBoard

def make_tb_callback(run_name, root="logs/fit", histogram_freq=1):
    """logs/fit/<run_name>-<시각> 폴더에 기록하는 TensorBoard 콜백 반환"""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = f"{root}/{run_name}-{stamp}"
    print("log_dir:", log_dir)
    return TensorBoard(log_dir=log_dir, histogram_freq=histogram_freq)

# 사용: callbacks=[make_tb_callback("dropout0.5"), early_stopping, checkpoint]
```

**(2) 여러 설정을 학습해 TensorBoard에서 겹쳐 비교 (확인할 내용 4번 확장)**

```python
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)
from tensorflow.keras.callbacks import EarlyStopping

def build_cifar_cnn(dropout_block=0.25, dropout_fc=0.5, filters=(32, 64)):
    seq = [Input(shape=(32, 32, 3))]
    for f in filters:
        for _ in range(2):                                   # 블록마다 conv 2번
            seq += [Conv2D(f, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU()]
        seq += [MaxPooling2D((2, 2)), Dropout(dropout_block)]
    seq += [Flatten(), Dense(128, activation="relu"), Dropout(dropout_fc),
            Dense(10, activation="softmax")]
    model = Sequential(seq)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

configs = {
    "baseline":   dict(dropout_block=0.25, dropout_fc=0.5),       # 노트북 설정
    "no_dropout": dict(dropout_block=0.0, dropout_fc=0.0),        # 과적합 비교용
    "deeper":     dict(filters=(32, 64, 128)),                     # 블록 하나 추가
}
results = {}
for name, cfg in configs.items():
    K.clear_session()
    tf.keras.utils.set_random_seed(42)
    m = build_cifar_cnn(**cfg)
    h = m.fit(X_train, y_train, validation_split=0.25, epochs=30, batch_size=128, verbose=0,
              callbacks=[make_tb_callback(name),
                         EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)])
    results[name] = m.evaluate(X_test, y_test, verbose=0)[1]
print(results)
# 이후: %tensorboard --logdir logs/fit  → Runs에서 baseline / no_dropout / deeper 비교
```

**(3) tf.summary로 직접 기록 (이미지, 사용자 정의 스칼라)**

```python
import numpy as np
import tensorflow as tf

# (a) 학습 샘플 이미지 25장을 Images 탭에 기록
img_writer = tf.summary.create_file_writer(log_dir + "/images")
with img_writer.as_default():
    tf.summary.image("Training samples", X_train[:25], max_outputs=25, step=0)   # (25, 32, 32, 3), 0~1

# (b) epoch마다 test accuracy를 따로 기록하는 콜백
class TestAccLogger(tf.keras.callbacks.Callback):
    def __init__(self, X, y, log_dir):
        super().__init__()
        self.X, self.y = X, y
        self.writer = tf.summary.create_file_writer(log_dir + "/test")
    def on_epoch_end(self, epoch, logs=None):
        loss, acc = self.model.evaluate(self.X, self.y, verbose=0)
        with self.writer.as_default():
            tf.summary.scalar("epoch_accuracy", acc, step=epoch)   # train/validation과 같은 태그 → 한 그래프에 test 곡선 추가
            tf.summary.scalar("epoch_loss", loss, step=epoch)
            self.writer.flush()

# callbacks=[tensorboard_cb, TestAccLogger(X_test, y_test, log_dir), early_stopping, checkpoint]
```

**(4) 로그 파일을 직접 읽어 matplotlib로 그리기 (TensorBoard 화면이 안 뜰 때)**

```python
import glob
import tensorflow as tf
import matplotlib.pyplot as plt

def read_scalars(event_dir, tag="epoch_loss"):
    """event_dir(예: log_dir + '/train') 안 이벤트 파일에서 (step, value) 목록"""
    steps, values = [], []
    for path in sorted(glob.glob(event_dir + "/events.out.tfevents.*")):
        for e in tf.compat.v1.train.summary_iterator(path):
            for v in e.summary.value:
                if v.tag == tag:
                    steps.append(e.step)
                    values.append(float(tf.make_ndarray(v.tensor)))   # TF2는 tensor 필드에 저장
    return steps, values

for split in ["train", "validation"]:
    s, v = read_scalars(f"{log_dir}/{split}", "epoch_loss")
    plt.plot(s, v, label=split)
plt.xlabel("Epoch"); plt.ylabel("epoch_loss"); plt.legend(); plt.grid(); plt.show()
```

**(5) 로그 폴더 정리, 압축 다운로드 (Colab)**

```python
!ls -R logs/fit | head -30      # 생성된 run 폴더 확인
# !rm -rf logs/                 # 모든 로그 삭제 (처음부터 다시 비교할 때)
!zip -r logs.zip logs/          # 로그 압축
from google.colab import files
files.download("logs.zip")      # 내 컴퓨터로 받기 → 로컬에서 tensorboard --logdir logs/fit
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-6. [LSTM 텍스트] 컴파일, 학습 (compile, EarlyStopping, fit)

**검색 키워드:** binary_crossentropy, adam, EarlyStopping patience 2, validation_split 0.2, batch_size 128

**사용처:** 모델 정의 직후 → **목적:** 이진 분류 손실로 학습하고 val_loss 기준으로 조기 종료

```python
from tensorflow.keras.callbacks import EarlyStopping

lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

early_stopping = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
history_lstm = lstm_model.fit(
    X_train, y_train,
    validation_split=0.2,       # 뒤쪽 20%를 val로 (IMDB는 라벨이 섞여 있어 그대로 써도 됨)
    epochs=10, batch_size=128,
    callbacks=[early_stopping], verbose=1,
)
print("돈 epoch 수:", len(history_lstm.history["loss"]))
print("best epoch:", int(np.argmin(history_lstm.history["val_loss"])) + 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-7. [Transformer 텍스트] 컴파일, 학습 (binary vs sparse categorical)

**검색 키워드:** Transformer compile, binary_crossentropy, sparse_categorical_crossentropy, EarlyStopping

**사용처:** 모델 생성 직후 → **목적:** 출력층에 맞는 손실 선택 후 조기 종료와 함께 학습

```python
def compile_and_fit(model, X, y, binary):
    model.compile(optimizer="adam",
                  loss="binary_crossentropy" if binary else "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    return model.fit(X, y, validation_split=0.2, epochs=10, batch_size=128,
                     callbacks=[es], verbose=1)

imdb_history = compile_and_fit(imdb_model, X_train, y_train, binary=True)
reuters_history = compile_and_fit(reuters_model, X_train_r, y_train_r, binary=False)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-8. [ViT 전이학습] 컴파일, 학습 (from_logits=True, lr 5e-5)

**검색 키워드:** ViT compile, SparseCategoricalCrossentropy from_logits, Adam 5e-5, fine-tuning 학습

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
history = model.fit(train_tfds, validation_data=val_tfds, epochs=3)
model.summary()      # vit (TFViTMainLayer) 약 85.8M, classifier 7,690
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-9. [IK Transformer] 컴파일, 학습 (mse, Adam 1e-4, patience 10)

**검색 키워드:** IK compile, mse mae, Adam 1e-4, EarlyStopping patience 10, validation_data

```python
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="mse", metrics=["mae"])
early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
history = model.fit(X_train, Y_train, validation_data=(X_val, Y_val),
                    epochs=100, batch_size=64, callbacks=[early_stopping], verbose=1)
print("돈 epoch:", len(history.history["loss"]),
      "best epoch:", int(np.argmin(history.history["val_loss"])) + 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-10. [시계열 Decoder] 컴파일, 학습 (teacher forcing, EarlyStopping)

**사용처:** 셀 8. **목적:** val_loss 기준 조기 종료, 최적 가중치 복원.

```python
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,                                  # Residual이면 y_train_res
    validation_data=(X_val, y_val),                    # Residual이면 (X_val, y_val_res)
    epochs=100, batch_size=64, shuffle=False,
    callbacks=[early_stopping], verbose=1
)

import matplotlib.pyplot as plt
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.title('Learning Curve')
plt.legend(); plt.grid(True); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-11. [시계열 Enc-Dec] 컴파일, 학습 (입력 리스트 [X_enc, X_dec])

```python
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit([X_enc_train, X_dec_train], y_train_res,
                    validation_data=([X_enc_val, X_dec_val], y_val_res),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping], verbose=1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-12. [I-JEPA] 손실과 EMA (latent loss, stop_gradient, EMA target update)

**사용처:** 셀 8~9
**목적:** 예측 representation과 target representation을 L2 정규화 후 MSE. target 쪽은 `tf.stop_gradient`로 gradient 차단, target encoder는 EMA로만 따라가게 합니다. 이렇게 해야 두 encoder가 같은 상수 벡터를 출력하는 **붕괴(collapse)** 를 줄입니다.
**검색 키워드:** compute_jepa_loss, l2_normalize, stop_gradient, sg, EMA, exponential moving average, update_target_encoder, momentum encoder, collapse, 붕괴

```python
def compute_jepa_loss(images, context_indices, target_indices, training=True):
    patches = patchify(images)                                                   # (B, 64, 48)
    context_repr = online_encoder(patches, context_indices, training=training)   # (B, 55, 64)
    target_full = target_encoder(patches, all_indices, training=False)           # (B, 64, 64) 전체 이미지
    target_repr = tf.gather(target_full, target_indices, axis=1)                 # (B, 9, 64)
    target_repr = tf.stop_gradient(target_repr)                                  # sg(z)
    predicted_repr = predictor(context_repr, target_indices, training=training)  # (B, 9, 64)

    predicted_norm = tf.math.l2_normalize(predicted_repr, axis=-1)
    target_norm = tf.math.l2_normalize(target_repr, axis=-1)

    loss = tf.reduce_mean(tf.square(predicted_norm - target_norm))
    cosine = tf.reduce_mean(tf.reduce_sum(predicted_norm * target_norm, axis=-1))
    return loss, cosine


def update_target_encoder(online_model, target_model, momentum=EMA_MOMENTUM):
    for online_w, target_w in zip(online_model.weights, target_model.weights):
        target_w.assign(momentum * target_w + (1.0 - momentum) * online_w)
```

**수식 (유니코드)**

```text
z   = TargetEncoder(전체 64 patch)[target 위치]        (B, 9, D)
ẑ   = Predictor(ContextEncoder(context 55 patch), target 위치)
û   = ẑ / ‖ẑ‖₂,   u = sg(z) / ‖sg(z)‖₂               (토큰마다 길이 1)
L   = (1 / (B·9·D)) Σ (û − u)²                         ← tf.reduce_mean(tf.square(...))
cos = (1 / (B·9)) Σ û·u

단위벡터이면 ‖û − u‖² = 2 − 2·cos 이므로
loss(원소 평균) = (2 − 2·cos) / D   → D = 64이면 loss ≈ (1 − cos) / 32
loss가 내려가면 cosine은 올라감 (두 지표는 같은 정보)

EMA: θ_target ← m·θ_target + (1 − m)·θ_online,   m = 0.99
     m이 클수록 target이 천천히 변함 (안정적, 느림), m = 0이면 매 step online을 그대로 복사
```

**검산: loss와 cosine 관계 (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
p = rng.normal(size=(2, 9, 64)); p /= np.linalg.norm(p, axis=-1, keepdims=True)   # 단위벡터
t = rng.normal(size=(2, 9, 64)); t /= np.linalg.norm(t, axis=-1, keepdims=True)
loss = np.mean((p - t) ** 2)
cos = np.mean(np.sum(p * t, axis=-1))
print(loss, (2 - 2 * cos) / 64)    # 두 값이 같음
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-13. [I-JEPA] 사전학습 루프 (GradientTape, custom training loop)

**사용처:** 셀 10~12. `model.fit`이 아닌 직접 만든 학습 루프
**목적:** 배치마다 target block을 새로 뽑고 → loss → online encoder + predictor만 역전파 → EMA. 학습 후 loss, cosine 곡선을 그립니다.
**검색 키워드:** GradientTape, apply_gradients, custom training loop, 사전학습 루프, trainable_variables, ssl_loss_history

```python
optimizer = keras.optimizers.Adam(learning_rate=SSL_LR)

ssl_loss_history = []
ssl_cosine_history = []

for epoch in range(SSL_EPOCHS):
    losses, cosines = [], []

    for images in ssl_dataset:
        context_indices, target_indices = sample_block_indices()     # 배치마다 새 마스크

        with tf.GradientTape() as tape:
            loss, cosine = compute_jepa_loss(images, context_indices, target_indices, training=True)

        variables = online_encoder.trainable_variables + predictor.trainable_variables   # target 제외
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))

        update_target_encoder(online_encoder, target_encoder)        # EMA

        losses.append(float(loss))
        cosines.append(float(cosine))

    ssl_loss_history.append(np.mean(losses))
    ssl_cosine_history.append(np.mean(cosines))
    print(f"Epoch {epoch+1:02d}/{SSL_EPOCHS} | loss={ssl_loss_history[-1]:.5f} | cosine={ssl_cosine_history[-1]:.4f}")

# 곡선
plt.figure(figsize=(6, 4))
plt.plot(ssl_loss_history, marker="o")
plt.xlabel("Epoch"); plt.ylabel("Latent Prediction Loss"); plt.title("Mini I-JEPA Pretraining Loss")
plt.grid(alpha=0.3); plt.show()

plt.figure(figsize=(6, 4))
plt.plot(ssl_cosine_history, marker="o")
plt.xlabel("Epoch"); plt.ylabel("Cosine Similarity"); plt.title("Predicted vs. Target Representation")
plt.grid(alpha=0.3); plt.show()
```

**참고: 속도를 올리고 싶을 때 (`tf.function`, 원본에는 없음)**
target block 크기가 고정(3×3)이면 context 55개, target 9개로 shape이 일정해서 `tf.function`으로 묶을 수 있습니다. 인덱스는 텐서로 넘깁니다.

```python
@tf.function
def train_step(images, context_indices, target_indices):
    with tf.GradientTape() as tape:
        loss, cosine = compute_jepa_loss(images, context_indices, target_indices, training=True)
    variables = online_encoder.trainable_variables + predictor.trainable_variables
    gradients = tape.gradient(loss, variables)
    optimizer.apply_gradients(zip(gradients, variables))
    update_target_encoder(online_encoder, target_encoder)
    return loss, cosine

# 루프 안에서:
# context_indices, target_indices = sample_block_indices()
# loss, cosine = train_step(images, tf.constant(context_indices), tf.constant(target_indices))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-14. [VAE] VAE 클래스, 컴파일, 학습 (custom train_step, fit)

**사용처:** encoder, decoder가 준비된 뒤. **목적:** VAE 손실은 입력(x)과 encoder 중간 출력(μ, log σ²)이 모두 필요해서 `compile(loss=...)`로는 못 씁니다. 그래서 `train_step`을 직접 씁니다. 클래스 본문은 12-2 셀 7과 같으므로 여기서는 생략하지 않고 [12-4-2](#6-15-vae-vae-클래스-custom-train_step-test_step)에 설명과 함께 다시 실었습니다.

```python
# (VAE 클래스는 12-2 셀 7 또는 12-4-2 블록을 먼저 실행)
vae = VAE(encoder, decoder, name="vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))   # loss 인자 없음
history = vae.fit(
    x_train,                  # 라벨 없이 이미지만
    validation_data=x_test,   # 검증도 이미지만
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)
print(history.history.keys())
# dict_keys(['kl_loss', 'reconstruction_loss', 'total_loss',
#            'val_kl_loss', 'val_reconstruction_loss', 'val_total_loss'])  (순서는 버전마다 다를 수 있음)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-15. [VAE] VAE 클래스 (custom train_step, test_step)

```python
class VAE(keras.Model):
    """encoder + decoder를 묶고 VAE 손실로 학습하는 모델
    - encoder: x → [z_mean, z_log_var, z]
    - decoder: z → x_hat (sigmoid, 0~1)
    - fit(x_train, validation_data=x_test) 처럼 라벨 없이 호출
    - history 키: total_loss, reconstruction_loss, kl_loss (+ val_ 접두사)
    """
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        # 이 리스트에 있어야 epoch 시작마다 자동 초기화됨 (빠뜨리면 epoch을 넘어 누적 평균이 됨)
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        reconstruction = self.decoder(z, training=training)
        bce = keras.losses.binary_crossentropy(data, reconstruction)            # (batch, 28, 28)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(bce, axis=(1, 2)))  # 스칼라
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )                                                                       # 스칼라
        total_loss = reconstruction_loss + kl_loss
        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self.compute_losses(data, training=True)
        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        total_loss, reconstruction_loss, kl_loss = self.compute_losses(data, training=False)
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
```

`train_step` 한 번의 흐름:

| 순서 | 코드 | 의미 |
|---|---|---|
| 1 | `data = data[0]` | (x, y) 튜플이면 x만 사용 |
| 2 | `with tf.GradientTape() as tape:` | 순전파 연산 기록 시작 |
| 3 | `self.encoder(data)` | μ, log σ², z 계산 (z는 Sampling으로) |
| 4 | `self.decoder(z)` | x_hat 계산 |
| 5 | BCE 합 + KL | total_loss 스칼라 |
| 6 | `tape.gradient(total_loss, self.trainable_weights)` | encoder와 decoder 가중치 전부의 기울기 |
| 7 | `self.optimizer.apply_gradients(...)` | Adam 1 step |
| 8 | `tracker.update_state` + `return dict` | 진행 막대, history 기록 |

**`test_step`은 2, 6, 7이 없습니다** (기울기 계산, 업데이트 없음). `training=False`로 부르지만 이 모델에는 Dropout, BN이 없어 결과 차이는 없습니다. Sampling은 test_step에서도 무작위 z를 씁니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-16. [GAN] 손실, 옵티마이저, train_step (alternating training)

**사용처:** 모델 다음. **목적:** G와 D가 서로 다른 손실을 최소화하므로 `compile/fit`이 아닌 직접 만든 step 함수로 두 모델을 각각 업데이트합니다.

```python
cross_entropy = keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_logits, fake_logits):
    real_loss = cross_entropy(tf.ones_like(real_logits), real_logits)
    fake_loss = cross_entropy(tf.zeros_like(fake_logits), fake_logits)
    return real_loss + fake_loss

def generator_loss(fake_logits):
    return cross_entropy(tf.ones_like(fake_logits), fake_logits)

generator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
discriminator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

@tf.function
def train_step(real_images):
    batch_size = tf.shape(real_images)[0]
    noise = tf.random.normal([batch_size, LATENT_DIM])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake_images = generator(noise, training=True)
        real_logits = discriminator(real_images, training=True)
        fake_logits = discriminator(fake_images, training=True)
        gen_loss = generator_loss(fake_logits)
        disc_loss = discriminator_loss(real_logits, fake_logits)
    gen_gradients = gen_tape.gradient(gen_loss, generator.trainable_variables)
    disc_gradients = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    generator_optimizer.apply_gradients(zip(gen_gradients, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(disc_gradients, discriminator.trainable_variables))
    return gen_loss, disc_loss
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-17. [GAN] 학습 루프 (epoch 루프, fixed_noise로 진행 관찰)

**사용처:** train_step 다음. **목적:** 같은 `fixed_noise`를 epoch 1, 5, 10에 넣어 같은 z의 결과가 어떻게 좋아지는지 봅니다.

```python
def show_generated_images(model, noise, title):
    predictions = model(noise, training=False)
    plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(predictions[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
        plt.axis("off")
    plt.suptitle(title); plt.tight_layout(); plt.show()

gen_loss_history, disc_loss_history = [], []
for epoch in range(EPOCHS):
    epoch_gen_losses, epoch_disc_losses = [], []
    for real_images in train_dataset:
        gen_loss, disc_loss = train_step(real_images)
        epoch_gen_losses.append(float(gen_loss))
        epoch_disc_losses.append(float(disc_loss))
    mean_gen_loss = np.mean(epoch_gen_losses)
    mean_disc_loss = np.mean(epoch_disc_losses)
    gen_loss_history.append(mean_gen_loss)
    disc_loss_history.append(mean_disc_loss)
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | G loss={mean_gen_loss:.4f} | D loss={mean_disc_loss:.4f}")
    if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
        show_generated_images(generator, fixed_noise, title=f"Epoch {epoch + 1}")
```

참고: 학습 시간 표시 (노트북에는 없음). epoch 루프 안에 넣습니다.

```python
import time
start = time.time()
# ... (epoch 하나 학습) ...
print(f"epoch time: {time.time() - start:.1f}s")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-18. [GAN] train_step 구조 (GradientTape 두 개)

| 순서 | 코드 | 의미 |
|---|---|---|
| 1 | `noise = tf.random.normal([batch_size, LATENT_DIM])` | 배치마다 새 z |
| 2 | `with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:` | 두 테이프가 같은 순전파를 함께 기록 |
| 3 | `fake_images = generator(noise, training=True)` | G 순전파 |
| 4 | `real_logits`, `fake_logits = discriminator(...)` | D 순전파 두 번 (진짜, 가짜) |
| 5 | `gen_loss`, `disc_loss` | 각자의 손실 |
| 6 | `gen_tape.gradient(gen_loss, generator.trainable_variables)` | G 손실을 **G 가중치로만** 미분 (D는 고정된 것과 같음 = 강의의 "Lock") |
| 7 | `disc_tape.gradient(disc_loss, discriminator.trainable_variables)` | D 손실을 **D 가중치로만** 미분 |
| 8 | `generator_optimizer.apply_gradients`, `discriminator_optimizer.apply_gradients` | 각자 업데이트 |

- G 손실의 기울기는 D를 **통과해서** G까지 옵니다 (fake_logits = D(G(z))). 그래도 D 가중치는 6에서 미분 대상에 없어서 G 업데이트 때 바뀌지 않습니다.
- 노트북은 한 step 안에서 같은 fake로 G와 D를 **동시에** 업데이트합니다. 강의 그림처럼 "D 먼저, 그다음 G" 순서로 나누는 버전은 13-8-6.
- `@tf.function`: 첫 호출 때 그래프로 변환(trace)해 이후 빠르게 실행합니다. 입력 shape가 바뀌면 다시 trace하므로 `drop_remainder=True`로 배치 크기를 고정했습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 6-19. [VQ-VAE] VQ-VAE 연결, 컴파일, 학습, 학습 곡선 (functional model, add_loss, fit)

**사용처:** 셀 6~8
**목적:** encoder → quantizer → decoder를 하나의 `keras.Model`로 묶고, `loss="mse"`(재구성)만 지정하면 quantizer의 `add_loss`가 자동으로 더해집니다. 입력과 정답이 같은 이미지입니다.
**검색 키워드:** vqvae compile, fit x_train x_train, 자기 복원, learning curve, total loss

```python
vqvae_inputs = keras.Input(shape=(28, 28, 1))
z_e = encoder(vqvae_inputs)
z_q = quantizer(z_e)
reconstructed = decoder(z_q)
vqvae = keras.Model(vqvae_inputs, reconstructed, name="vqvae")

vqvae.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-3), loss="mse")
vqvae.summary()

history = vqvae.fit(x_train, x_train,
                    validation_data=(x_test, x_test),
                    epochs=EPOCHS, batch_size=BATCH_SIZE)

plt.figure(figsize=(7, 4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Total Loss"); plt.title("VQ-VAE Training")
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**참고: total loss와 순수 재구성 MSE 분리해서 보기**

```python
recon_all = vqvae.predict(x_test, batch_size=256, verbose=0)
pure_mse = np.mean((recon_all - x_test) ** 2)                      # 재구성 MSE만
total = vqvae.evaluate(x_test, x_test, verbose=0)                   # MSE + VQ 손실
print(f"pure recon MSE = {pure_mse:.5f}, total loss = {total:.5f}, VQ part ≈ {total - pure_mse:.5f}")
psnr = 10 * np.log10(1.0 / pure_mse)                                # pixel 범위 0~1 → PSNR(dB)
print(f"PSNR ≈ {psnr:.2f} dB")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 7. 평가, 예측, 추론

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-1. [CNN] 평가, 학습곡선 (evaluate, learning curve, accuracy curve)

**검색 키워드:** evaluate, test loss, test accuracy, 학습곡선, learning curve, history.history, val_loss, 과적합 확인

**사용처:** 학습이 끝난 뒤 → **목적:** test 성능 숫자와 train/val 손실 곡선으로 수렴, 과적합 여부를 확인합니다.

```python
import matplotlib.pyplot as plt

test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
print("맞힌 개수:", round(test_accuracy * len(X_test)))      # 예: 0.9937 → 9937개

# 노트북 형식 (loss만)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# 보충: loss와 accuracy를 나란히
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key in zip(axes, ["loss", "accuracy"]):
    ax.plot(history.history[key], label="Train")
    ax.plot(history.history["val_" + key], label="Validation")
    ax.set_title(key); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

**학습곡선 읽는 법**

| 모양 | 해석 |
|---|---|
| train, val 둘 다 계속 감소 | 아직 학습 중 (epoch 늘려도 됨) |
| train은 감소, val은 최저점 후 상승 | 그 최저점부터 **과적합** (EarlyStopping이 그 지점 가중치 복원) |
| val loss가 train보다 낮음 | Dropout이 학습 때만 켜져서 생길 수 있음 (이상 아님) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-2. [CNN] 오분류 샘플 확인 (error analysis, incorrect predictions, 4x5 grid)

**검색 키워드:** 오분류, 틀린 이미지, incorrect predictions, error analysis, np.where(y_pred != y_true), rng.choice, subplots(4, 5), True Pred

**사용처:** "잘못 분류된 샘플을 시각화하라" → **목적:** 전체 accuracy로는 알 수 없는 개별 실패 원인(모호한 숫자, 특이한 필체)을 직접 봅니다. PDF 23쪽 예시에는 `True: 9 | Pred: 4`, `True: 6 | Pred: 0`, `True: 5 | Pred: 9` 같은 혼동이 보입니다.

```python
import numpy as np
import matplotlib.pyplot as plt

y_prob = model.predict(X_test, verbose=0)              # (10000, 10)
y_pred = np.argmax(y_prob, axis=1)                     # (10000,)
y_true = np.argmax(y_test_onehot, axis=1)              # (10000,)

incorrect_indices = np.where(y_pred != y_true)[0]
print("Number of incorrect predictions:", len(incorrect_indices))

rng = np.random.default_rng(42)
sample_indices = rng.choice(incorrect_indices,
                            size=min(20, len(incorrect_indices)),
                            replace=False)

fig, axes = plt.subplots(4, 5, figsize=(10, 8))
for ax, idx in zip(axes.ravel(), sample_indices):
    ax.imshow(X_test[idx].squeeze(), cmap="gray")
    ax.set_title(f"True: {y_true[idx]} | Pred: {y_pred[idx]}", fontsize=10)
    ax.axis("off")
plt.suptitle("Examples of Incorrect Predictions", fontsize=16)
plt.tight_layout()
plt.show()
```

**보충: 혼동행렬과 가장 많이 헷갈린 쌍 (노트북에 없음, 직접 해보기 5번에 필요)**

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)                  # (10, 10), 행 = 실제, 열 = 예측
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.show()

off = cm.copy()
np.fill_diagonal(off, 0)                               # 맞힌 칸(대각선) 제외
for idx in np.argsort(off.ravel())[::-1][:5]:          # 큰 순서 5개
    t, p = divmod(idx, 10)                             # 1차원 위치 → (실제, 예측)
    print(f"실제 {t} → 예측 {p}: {off[t, p]}개")

# 확신도가 높았는데 틀린 샘플 (가장 심하게 틀린 것)
conf = y_prob.max(axis=1)                              # 예측 확률의 최댓값
worst = incorrect_indices[np.argsort(conf[incorrect_indices])[::-1][:10]]
print("확신하고 틀린 인덱스:", worst)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-3. [LSTM 텍스트] 평가, 시각화, 단일 예측 (evaluate, learning curve, predict)

**검색 키워드:** evaluate, Test accuracy, 학습곡선, 단일 리뷰 예측, predict 확률

**사용처:** 학습 후 → **목적:** test 정확도, 과적합 시점, 개별 예측 확인

```python
import matplotlib.pyplot as plt

lstm_loss, lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {lstm_loss:.4f}")
print(f"Test accuracy: {lstm_acc:.4f}")

# loss + accuracy 학습곡선을 나란히
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history_lstm.history["loss"], label="Training Loss")
axes[0].plot(history_lstm.history["val_loss"], label="Validation Loss")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid()
axes[1].plot(history_lstm.history["accuracy"], label="Training Acc")
axes[1].plot(history_lstm.history["val_accuracy"], label="Validation Acc")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].grid()
plt.show()

# 여러 리뷰 한 번에 예측 + 혼동행렬
from sklearn.metrics import confusion_matrix, classification_report
prob = lstm_model.predict(X_test, verbose=0).ravel()    # (25000, 1) → (25000,)
pred = (prob >= 0.5).astype(int)                        # 0/1
print(confusion_matrix(y_test, pred))                   # 행=실제, 열=예측
print(classification_report(y_test, pred, target_names=["Negative", "Positive"]))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-4. [Transformer 텍스트] 평가, 시각화 (evaluate, 두 학습곡선 나란히, 예측)

**검색 키워드:** Transformer 평가, IMDB Reuters 학습곡선, argmax 예측, Test Accuracy

**사용처:** 학습 후 → **목적:** test 정확도, 과적합 시점, 예측 클래스 확인 (PDF 9쪽 그림처럼 두 곡선을 나란히)

```python
print(f"IMDB Test Accuracy: {imdb_model.evaluate(X_test, y_test, verbose=0)[1]:.4f}")
print(f"Reuters Test Accuracy: {reuters_model.evaluate(X_test_r, y_test_r, verbose=0)[1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, h, title in [(axes[0], imdb_history, "IMDB Learning Curves"),
                     (axes[1], reuters_history, "Reuters Learning Curves")]:
    ax.plot(h.history["loss"], label="Train")
    ax.plot(h.history["val_loss"], label="Validation")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
plt.show()

# 예측: 이진은 0.5 기준, 다중은 argmax
p_imdb = imdb_model.predict(X_test[:5], verbose=0).ravel()             # (5,) 확률
print((p_imdb >= 0.5).astype(int), y_test[:5])
p_reu = reuters_model.predict(X_test_r[:5], verbose=0)                 # (5, 46) 확률분포
print(np.argmax(p_reu, axis=1), y_test_r[:5])
print("확률 합 = 1:", p_reu.sum(axis=1))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-5. [ViT 전이학습] 평가, 시각화, 예측 이미지 (evaluate, logits → argmax)

**검색 키워드:** ViT 평가, ViT 예측, logits argmax, softmax 확률, 예측 이미지 시각화

**사용처:** 학습 후 → **목적:** 검증 정확도와 예측 결과를 이미지와 함께 확인

```python
loss, acc = model.evaluate(val_tfds, verbose=0)
print(f"Val loss: {loss:.4f}  Val acc: {acc:.4f}")

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True); plt.show()

# 예측: 배치마다 logits을 구하고 같은 루프에서 라벨을 모음 (val_tfds는 shuffle되어 순서가 매번 바뀜)
y_true, y_pred = [], []
for xb, yb in val_tfds:
    logits = model(xb, training=False).logits          # (B, 10)
    y_pred.append(np.argmax(logits.numpy(), axis=1))
    y_true.append(yb.numpy())
y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
print("직접 계산한 정확도:", np.mean(y_true == y_pred))

# 원본 32×32 이미지와 함께 예측 보기 (shuffle 없는 순서로)
label_names = dataset["train"].features["label"].names
imgs = dataset["test"].select(range(8))
pv = np.stack([processor(images=im, return_tensors="np")["pixel_values"][0] for im in imgs["img"]])
logits = model({"pixel_values": pv}, training=False).logits.numpy()
probs = tf.nn.softmax(logits, axis=-1).numpy()         # logits → 확률
fig, axes = plt.subplots(1, 8, figsize=(16, 2.6))
for i, ax in enumerate(axes):
    ax.imshow(imgs[i]["img"]); ax.axis("off")
    p = probs[i].argmax()
    ax.set_title(f"T:{label_names[imgs[i]['label']]}\nP:{label_names[p]} {probs[i][p]:.2f}",
                 fontsize=8, color="green" if p == imgs[i]["label"] else "red")
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-6. [IK Transformer] 평가, 시각화 (inverse_transform, 관절별 MAE, 6개 관절 그래프)

**검색 키워드:** inverse_transform 관절각, 관절별 MAE, joint MAE 막대그래프, 6개 관절 예측 그래프

**사용처:** 학습 후 → **목적:** 표준화 공간 예측을 rad로 복원해 관절별 오차 확인

```python
from sklearn.metrics import mean_absolute_error

Y_pred = scaler_Y.inverse_transform(model.predict(X_test, verbose=0))
Y_true = scaler_Y.inverse_transform(Y_test)
print(f"Overall MAE: {mean_absolute_error(Y_true, Y_pred):.4f}")
mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)
for name, value in zip(joint_columns, mae_each):
    print(f"{name}: {value:.4f}")

# 관절별 MAE 막대그래프
plt.bar([c.replace("_out", "") for c in joint_columns], mae_each)
plt.ylabel("MAE [rad]"); plt.title("Test MAE per joint"); plt.grid(axis="y", alpha=0.3); plt.show()

# 6개 관절 모두 앞 500개 test 샘플
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for j, ax in enumerate(axes.ravel()):
    ax.plot(Y_true[:500, j], label="True")
    ax.plot(Y_pred[:500, j], label="Predicted", alpha=0.8)
    ax.set_title(f"{joint_columns[j]} (MAE {mae_each[j]:.3f})"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# 예측 vs 실제 산점도 (q1)
plt.figure(figsize=(5, 5))
plt.scatter(Y_true[:, 0], Y_pred[:, 0], s=2, alpha=0.3)
lo, hi = Y_true[:, 0].min(), Y_true[:, 0].max()
plt.plot([lo, hi], [lo, hi], "r--"); plt.xlabel("True q1"); plt.ylabel("Pred q1"); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-7. [시계열 Decoder] 자기회귀 추론 (autoregressive inference)과 exposure bias

- 추론(test) 때는 미래 정답을 모릅니다. 그래서
  1. 버퍼 = [과거 96개, 0 × 23개] (길이 119)
  2. 모델 실행 → 위치 95의 출력 = x̂(t+1)
  3. x̂(t+1)을 버퍼 위치 96에 넣음 → 다시 실행 → 위치 96의 출력 = x̂(t+2)
  4. … 24번 반복
- 0으로 채운 뒤쪽 칸은 causal mask 때문에 **앞쪽 위치의 출력에 영향을 주지 않습니다.** 그래서 아직 모르는 칸을 0으로 두어도 됩니다.
- **Exposure bias**: 학습 때는 항상 정답을 입력으로 받았는데, 추론 때는 자기 예측(오차 포함)을 입력으로 받습니다. 첫 예측의 오차가 다음 입력이 되고, 그 오차가 다시 쌓여 **뒤로 갈수록 오차가 커지고(error accumulation) 예측이 한쪽으로 흘러갑니다(drift).**
- 교안 Discussion: "Exposure bias leads to autoregressive error accumulation. Residual prediction substantially reduces prediction drift."

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-8. [시계열 Decoder] 자기회귀 추론 (autoregressive inference, 24 step 반복)

**사용처:** 셀 10. **목적:** 정답 미래 없이 자기 예측을 다시 입력에 넣어 24개를 생성합니다. 함수 본문은 [7-10, 7-7-5](#7-10-시계열-decoder-autoregressive_forecast_batch-direct-tffunction-버전)에 있습니다.

```python
import time
EVAL_BATCH_SIZE = 512
pred_batches = []
start_time = time.perf_counter()
for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))
    past_batch = tf.convert_to_tensor(X_test[start:end, :CONTEXT_LEN, :], dtype=tf.float32)  # 과거만
    pred_batch = autoregressive_forecast_batch(past_batch).numpy()                         # (b, 24, 1)
    pred_batches.append(pred_batch[..., 0])
y_pred_ar = np.concatenate(pred_batches, axis=0)       # (2494, 24)
print(f'Autoregressive evaluation time: {time.perf_counter() - start_time:.2f} s')
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-9. [시계열 Decoder] 평가 (표준화 단위 + °C, Last-Value baseline)

**사용처:** 셀 11/12. **목적:** 모델이 "마지막 값 그대로" baseline보다 실제로 좋은지 확인합니다.

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error

def to_real(a):                                        # 표준화 단위 (N, 24) → °C (N, 24)
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

y_test_2d = y_test[..., 0]
last_value_pred = np.repeat(X_test[:, CONTEXT_LEN - 1, 0][:, None], PRED_LEN, axis=1)

for name, pred in [('Transformer', y_pred_ar), ('Last Value', last_value_pred)]:
    print(name,
          'Norm MSE %.4f' % mean_squared_error(y_test_2d.ravel(), pred.ravel()),
          'Norm MAE %.4f' % mean_absolute_error(y_test_2d.ravel(), pred.ravel()),
          'MSE(°C²) %.4f' % mean_squared_error(to_real(y_test_2d).ravel(), to_real(pred).ravel()),
          'MAE(°C) %.4f' % mean_absolute_error(to_real(y_test_2d).ravel(), to_real(pred).ravel()))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-10. [시계열 Decoder] autoregressive_forecast_batch (Direct, tf.function 버전)

- 인자: `past_batch` `(B, 96, 1)` (표준화된 과거)
- 반환: `(B, 24, 1)` 미래 예측 (표준화 단위)
- 내부: 버퍼 `(B, 119, 1)`, step s(0~23)마다 출력 위치 95+s를 읽고 입력 위치 96+s에 씀
- 계산량: backbone을 24번 실행 (매번 길이 119 전체)
- `@tf.function(reduce_retracing=True)`: 파이썬 for문이 그래프로 펼쳐져 빠르고, 마지막 배치처럼 크기가 다른 입력에도 재추적을 줄입니다.

```python
import tensorflow as tf

@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(past_batch):
    past_batch = tf.cast(past_batch, tf.float32)
    batch_size = tf.shape(past_batch)[0]
    buffer = tf.concat([past_batch, tf.zeros((batch_size, PRED_LEN - 1, 1), dtype=tf.float32)], axis=1)
    predictions = []
    for step in range(PRED_LEN):
        outputs = backbone(buffer, training=False)
        output_position = CONTEXT_LEN - 1 + step
        next_value = outputs[:, output_position:output_position + 1, :]          # (B, 1, 1)
        predictions.append(next_value)
        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step
            buffer = tf.concat([buffer[:, :input_position, :], next_value,
                                buffer[:, input_position + 1:, :]], axis=1)
    return tf.concat(predictions, axis=1)                                         # (B, 24, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-11. [시계열 Decoder] autoregressive_residual_forecast_batch (Residual, NumPy 버전)

- 인자: `backbone`, `past_batch` `(B, 96, 1)` NumPy, `context_len=96`, `pred_len=24`
- 반환: `(B, 24)` 절대값 예측 (표준화 단위)
- 수식: x̂(t+k) = x(t) + r̂(t+k), x(t) = `past_batch[:, -1, 0]` 고정

```python
import numpy as np

def autoregressive_residual_forecast_batch(backbone, past_batch, context_len=96, pred_len=24):
    batch_size = past_batch.shape[0]
    buffer = np.zeros((batch_size, context_len + pred_len - 1, 1), dtype='float32')
    buffer[:, :context_len, :] = past_batch
    baseline = past_batch[:, -1, 0]                                   # (B,) 고정 baseline
    predictions = np.zeros((batch_size, pred_len), dtype='float32')
    for step in range(pred_len):
        outputs = backbone(buffer, training=False).numpy()
        output_position = context_len - 1 + step
        residual = outputs[:, output_position, 0]
        next_value = baseline + residual
        predictions[:, step] = next_value
        if step < pred_len - 1:
            buffer[:, context_len + step, 0] = next_value             # 절대값을 다음 입력으로
    return predictions
```

**참고: Residual을 tf.function 버전으로 빠르게 (04a 방식 + baseline 더하기)**

노트북 원본은 위 NumPy 버전입니다. 시간이 부족할 때 04a 방식으로 바꾼 버전입니다(L19_05 노트북이 이 방식).

```python
import tensorflow as tf

@tf.function(reduce_retracing=True)
def autoregressive_residual_forecast_tf(past_batch):
    past_batch = tf.cast(past_batch, tf.float32)
    batch_size = tf.shape(past_batch)[0]
    buffer = tf.concat([past_batch, tf.zeros((batch_size, PRED_LEN - 1, 1), dtype=tf.float32)], axis=1)
    baseline = past_batch[:, -1:, 0:1]                                # (B, 1, 1)
    predictions = []
    for step in range(PRED_LEN):
        outputs = backbone(buffer, training=False)
        output_position = CONTEXT_LEN - 1 + step
        next_value = baseline + outputs[:, output_position:output_position + 1, :]
        predictions.append(next_value)
        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step
            buffer = tf.concat([buffer[:, :input_position, :], next_value,
                                buffer[:, input_position + 1:, :]], axis=1)
    return tf.concat(predictions, axis=1)                             # (B, 24, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-12. [시계열 Enc-Dec] 추론용 모델 분리 (encoder_model, decoder_model)

**사용처:** 셀 10. **목적:** 보조변수는 24 step 동안 바뀌지 않으므로 encoder를 **한 번만** 돌리고, decoder만 24번 돌려 시간을 줄입니다. 학습된 레이어 객체를 다시 호출하므로 **가중치를 새로 학습할 필요가 없습니다.**

```python
encoder_model = keras.Model(encoder_inputs, encoder_outputs, name='encoder_model')

decoder_sequence_input = keras.Input(shape=(DECODER_LEN, 1), name='decoder_sequence_input')
encoded_context_input = keras.Input(shape=(CONTEXT_LEN, EMBED_DIM), name='encoded_context_input')
dec_inf = decoder_position(decoder_projection(decoder_sequence_input))
dec_inf = decoder1(dec_inf, encoded_context_input)
dec_inf = decoder2(dec_inf, encoded_context_input)
residuals_inf = residual_head(dec_inf)
decoder_model = keras.Model([decoder_sequence_input, encoded_context_input], residuals_inf,
                            name='decoder_inference_model')

# 확인: 두 경로의 출력이 같아야 함 (같은 가중치)
r1 = model.predict([X_enc_test[:4], X_dec_test[:4]], verbose=0)                         # (4, 24, 1)
r2 = decoder_model.predict([X_dec_test[:4], encoder_model.predict(X_enc_test[:4], verbose=0)],
                           verbose=0)[:, -PRED_LEN:, :]
print(np.abs(r1 - r2).max())                           # 0 에 가까움
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-13. [시계열 Enc-Dec] 자기회귀 추론과 평가, baseline

전체 코드 셀 11~13과 같습니다. 핵심 호출부만:

```python
import time
pred_batches = []
start_time = time.perf_counter()
for start in range(0, len(X_enc_test), 512):
    end = min(start + 512, len(X_enc_test))
    pred = autoregressive_forecast_batch(
        tf.convert_to_tensor(X_enc_test[start:end], dtype=tf.float32),
        tf.convert_to_tensor(X_dec_test[start:end, :CONTEXT_LEN, :], dtype=tf.float32)).numpy()
    pred_batches.append(pred[..., 0])
y_pred = np.concatenate(pred_batches, axis=0)          # (2494, 24)
print(f'Autoregressive evaluation time: {time.perf_counter() - start_time:.2f} s')
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-14. [시계열 Enc-Dec] 추론 함수 autoregressive_forecast_batch (encoder 1번 + decoder 24번)

- 인자: `aux_past (B, 96, 6)`, `ot_past (B, 96, 1)` (둘 다 표준화)
- 반환: `(B, 24, 1)` 절대값 OT (표준화 단위)
- 7장 Residual 추론과 차이: ① encoder context를 한 번 계산해 매 step 재사용, ② NumPy가 아니라 `@tf.function` + `tf.concat`, ③ baseline shape `(B, 1, 1)`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-15. [시계열 Patch] 예측 되돌리기 (CI → 원래 배열, residual → 절대값 → °C)

```python
pred_res_ci = model.predict(X_test_ci, batch_size=512, verbose=1)            # (B·C, 24)
B_test = X_test.shape[0]
pred_res = np.transpose(pred_res_ci.reshape(B_test, NUM_CHANNELS, PRED_LEN), (0, 2, 1))   # (B, 24, C)
y_pred = X_test[:, -1, :][:, None, :] + pred_res                             # (B, 24, C)

OT_IDX = CHANNELS.index('OT')
ot_mean, ot_scale = scaler.mean_[OT_IDX], scaler.scale_[OT_IDX]
y_test_ot_real = y_test[:, :, OT_IDX] * ot_scale + ot_mean
y_pred_ot_real = y_pred[:, :, OT_IDX] * ot_scale + ot_mean
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-16. [시계열 Patch] 평가, baseline, 시각화

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error

lv_ot_real = np.repeat(X_test[:, -1, OT_IDX][:, None], PRED_LEN, axis=1) * ot_scale + ot_mean
for name, pred in [('Patch Transformer', y_pred_ot_real), ('Last Value', lv_ot_real)]:
    print(f'{name:18s} MSE(°C²) {mean_squared_error(y_test_ot_real.ravel(), pred.ravel()):.4f}'
          f'  MAE(°C) {mean_absolute_error(y_test_ot_real.ravel(), pred.ravel()):.4f}')
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-17. [I-JEPA] 평가 (Linear Probe, Random encoder baseline, val_accuracy 곡선)

**사용처:** 셀 13~16. 자기지도 표현이 좋은지 확인할 때
**목적:** encoder는 고정(`training=False`, 가중치 업데이트 없음), patch 평균 64차원 feature에 Dense(10) 하나만 학습합니다. 같은 구조의 학습 안 된 Random encoder와 정확도를 비교합니다.
**검색 키워드:** linear probe, 선형 평가, extract_features, global average pooling, frozen encoder, random encoder baseline, train_linear_probe

```python
def extract_features(encoder, images, batch_size=256):
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(batch_size)
    features = []
    for batch in dataset:
        patches = patchify(batch)
        reps = encoder(patches, all_indices, training=False)   # (b, 64, 64)
        features.append(tf.reduce_mean(reps, axis=1).numpy())  # (b, 64)
    return np.concatenate(features, axis=0)                    # (N, 64)

probe_x_train, probe_y_train = x_train[:PROBE_TRAIN_SAMPLES], y_train[:PROBE_TRAIN_SAMPLES]
probe_x_test, probe_y_test = x_test[:PROBE_TEST_SAMPLES], y_test[:PROBE_TEST_SAMPLES]

jepa_train_features = extract_features(online_encoder, probe_x_train)   # (10000, 64)
jepa_test_features = extract_features(online_encoder, probe_x_test)     # (5000, 64)

random_encoder = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
_ = random_encoder(dummy_patches, all_indices)
random_train_features = extract_features(random_encoder, probe_x_train)
random_test_features = extract_features(random_encoder, probe_x_test)


def train_linear_probe(train_features, train_labels, test_features, test_labels):
    classifier = keras.Sequential([
        layers.Input(shape=(train_features.shape[1],)),
        layers.Dense(10),
    ])
    classifier.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = classifier.fit(train_features, train_labels, validation_split=0.2,
                             epochs=PROBE_EPOCHS, batch_size=128, verbose=0)
    _, test_acc = classifier.evaluate(test_features, test_labels, verbose=0)
    return history, test_acc


random_history, random_acc = train_linear_probe(random_train_features, probe_y_train, random_test_features, probe_y_test)
jepa_history, jepa_acc = train_linear_probe(jepa_train_features, probe_y_train, jepa_test_features, probe_y_test)

print(f"Random Encoder Linear Probe: {random_acc:.4f}")
print(f"Mini I-JEPA Linear Probe   : {jepa_acc:.4f}")

plt.figure(figsize=(6, 4))
plt.plot(random_history.history["val_accuracy"], label="Random Encoder")
plt.plot(jepa_history.history["val_accuracy"], label="Mini I-JEPA Encoder")
plt.xlabel("Linear Probe Epoch"); plt.ylabel("Validation Accuracy"); plt.title("Representation Quality")
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**참고: target encoder로도 probe 해 보기 (원본은 online encoder 사용)**

```python
target_train_features = extract_features(target_encoder, probe_x_train)   # EMA encoder feature
target_test_features = extract_features(target_encoder, probe_x_test)
target_history, target_acc = train_linear_probe(target_train_features, probe_y_train,
                                                target_test_features, probe_y_test)
print(f"EMA Target Encoder Linear Probe: {target_acc:.4f}")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-18. [VLM] 텍스트 토큰화와 임베딩, 정규화 (clip.tokenize, encode_text, L2 norm)

**사용처:** 후보 라벨을 embedding으로 → **목적:** 이미지와 같은 512차원 공간으로 보내 비교

```python
class_names = ["a cat", "a dog", "a car", "a person", "a tree"]
text_tokens = clip.tokenize(class_names).to(device)            # (5, 77)

with torch.no_grad():
    image_features = clip_model.encode_image(image_input)      # (1, 512)
    text_features = clip_model.encode_text(text_tokens)        # (5, 512)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-19. [VLM] 유사도와 확률, 결과 정렬 출력 (cosine similarity, softmax, sorted)

**사용처:** zero-shot 예측 → **목적:** 후보별 점수와 1등 클래스

```python
with torch.no_grad():
    logits_per_image = image_features @ text_features.T        # (1, 5) cosine
    probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]  # (5,)

print("\n=== CLIP 분류 결과 ===")
for cls, p in sorted(zip(class_names, probs), key=lambda x: x[1], reverse=True):
    print(f"{cls:15s}: {p*100:5.2f}%")

pred = class_names[probs.argmax()]                             # 1등 라벨
print("예측:", pred)
```

**참고: OpenAI CLIP 모델의 forward를 바로 쓰는 방법 (logit scale 자동 적용)**

```python
with torch.no_grad():
    logits_per_image, logits_per_text = clip_model(image_input, text_tokens)   # (1, 5), (5, 1)
    probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]                  # 100배 스케일 포함 → 뚜렷한 확률
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-20. [VLM] Prompt 표현 비교 (prompt engineering: short / article / photo)

**사용처:** 같은 class를 다른 문장으로 표현할 때 점수 변화 확인 → **목적:** prompt가 text embedding을 바꾼다는 것 확인

```python
prompt_sets = {
    "short": ["cat", "dog", "car", "person", "tree"],
    "article": ["a cat", "a dog", "a car", "a person", "a tree"],
    "photo": ["a photo of a cat", "a photo of a dog", "a photo of a car",
              "a photo of a person", "a photo of a tree"],
}

with torch.no_grad():
    for name, prompts in prompt_sets.items():
        tf_ = clip_model.encode_text(clip.tokenize(prompts).to(device))
        tf_ /= tf_.norm(dim=-1, keepdim=True)
        probs = (image_features @ tf_.T).softmax(dim=-1).cpu().numpy()[0]
        best_idx = probs.argmax()
        print(f"{name:8s} → {prompts[best_idx]:20s} ({probs[best_idx]*100:5.2f}%)")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-21. [VLM] SigLIP 로드와 추론 (AutoModel, AutoProcessor, sigmoid)

**사용처:** SigLIP zero-shot → **목적:** CLIP과 같은 이미지, 같은 후보로 순위 비교

```python
from transformers import AutoModel, AutoProcessor

siglip_model_name = "google/siglip-base-patch16-224"
siglip_processor = AutoProcessor.from_pretrained(siglip_model_name)
siglip_model = AutoModel.from_pretrained(siglip_model_name).to(device)
siglip_model.eval()

siglip_labels = ["cat", "dog", "car", "person", "tree"]
siglip_prompts = [f"This is a photo of {label}." for label in siglip_labels]

inputs = siglip_processor(text=siglip_prompts, images=image,
                          padding="max_length", return_tensors="pt").to(device)

with torch.no_grad():
    outputs = siglip_model(**inputs)
    siglip_probs = torch.sigmoid(outputs.logits_per_image).cpu().numpy()[0]   # (5,)

print("\n=== SigLIP 분류 결과 ===")
for cls, p in sorted(zip(siglip_labels, siglip_probs), key=lambda x: x[1], reverse=True):
    print(f"{cls:15s}: {p*100:5.2f}%")
```

**SigLIP embedding을 따로 꺼내기 (get_image_features, get_text_features)**

```python
with torch.no_grad():
    img_emb = siglip_model.get_image_features(pixel_values=inputs["pixel_values"])   # (1, 768)
    txt_emb = siglip_model.get_text_features(input_ids=inputs["input_ids"])          # (5, 768)
    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
    cos = img_emb @ txt_emb.T                                                         # (1, 5) cosine
    logits = cos * siglip_model.logit_scale.exp() + siglip_model.logit_bias          # = outputs.logits_per_image
    print(torch.sigmoid(logits))
```
(버전에 따라 `get_*_features`가 텐서가 아닌 출력 객체를 돌려주면 `.pooler_output`을 꺼내 씁니다.)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-22. [VLM] CLIP zero-shot 함수 (재사용용)

**검색 키워드:** zero_shot_classify 함수, prompt ensembling, 프롬프트 앙상블, template, cosine 직접, softmax 직접, sigmoid 직접, 여러 이미지 배치



```python
def clip_zero_shot(image, labels, template="{}", scale=1.0, top_k=None):
    """CLIP zero-shot 분류
    - image: PIL 이미지 1장
    - labels: 라벨 리스트, template: "a photo of a {}." 처럼 {} 자리에 라벨
    - scale: 1.0이면 노트북 방식(cosine에 바로 softmax), 100.0이면 공식 방식
    반환: [(라벨, 확률)] 내림차순
    """
    prompts = [template.format(l) for l in labels]
    with torch.no_grad():
        img = clip_model.encode_image(clip_preprocess(image).unsqueeze(0).to(device))   # (1, 512)
        txt = clip_model.encode_text(clip.tokenize(prompts).to(device))                 # (N, 512)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        probs = (scale * img @ txt.T).softmax(dim=-1).cpu().numpy()[0]                  # (N,)
    ranked = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
    return ranked[:top_k] if top_k else ranked

for lab, p in clip_zero_shot(image, ["cat", "dog", "car", "person", "tree"], "a photo of a {}.", scale=100.0):
    print(f"{lab:10s} {p*100:6.2f}%")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-23. [VLM] SigLIP zero-shot 함수

```python
def siglip_zero_shot(image, labels, template="This is a photo of {}."):
    prompts = [template.format(l) for l in labels]
    inputs = siglip_processor(text=prompts, images=image, padding="max_length", return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.sigmoid(siglip_model(**inputs).logits_per_image).cpu().numpy()[0]
    return sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-24. [VLM] 프롬프트 앙상블 (prompt ensembling, CLIP 논문 방식)

**사용처:** "여러 template의 평균 text embedding으로 분류하라" → **목적:** 한 문장 표현에 덜 민감하게. class마다 template 여러 개를 embedding → 각각 정규화 → 평균 → 다시 정규화.

```python
templates = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of the large {}.",
    "a photo of the small {}.",
    "a drawing of a {}.",
    "a photo of a {}, a type of pet.",
]

def build_ensemble_text_weights(labels, templates):
    weights = []
    with torch.no_grad():
        for label in labels:
            texts = [t.format(label) for t in templates]                 # 이 class의 문장 T개
            emb = clip_model.encode_text(clip.tokenize(texts).to(device))   # (T, 512)
            emb = emb / emb.norm(dim=-1, keepdim=True)                   # 문장별 정규화
            mean = emb.mean(dim=0)                                       # (512,) 평균
            weights.append(mean / mean.norm())                           # 평균을 다시 정규화
    return torch.stack(weights, dim=0)                                   # (C, 512) class별 "분류기 가중치"

labels = ["cat", "dog", "car", "person", "tree"]
W_text = build_ensemble_text_weights(labels, templates)                  # (5, 512)

with torch.no_grad():
    img = clip_model.encode_image(clip_preprocess(image).unsqueeze(0).to(device))
    img = img / img.norm(dim=-1, keepdim=True)                           # (1, 512)
    probs = (100.0 * img @ W_text.T).softmax(dim=-1).cpu().numpy()[0]    # (5,)

for lab, p in sorted(zip(labels, probs), key=lambda x: x[1], reverse=True):
    print(f"[ensemble] {lab:10s} {p*100:6.2f}%")
```

**SigLIP에서 프롬프트 앙상블**

```python
def siglip_ensemble(image, labels, templates):
    with torch.no_grad():
        pix = siglip_processor(images=image, return_tensors="pt").to(device)["pixel_values"]
        img = siglip_model.get_image_features(pixel_values=pix)
        img = img / img.norm(dim=-1, keepdim=True)                       # (1, D)
        W = []
        for label in labels:
            tok = siglip_processor(text=[t.format(label) for t in templates],
                                   padding="max_length", return_tensors="pt").to(device)
            e = siglip_model.get_text_features(input_ids=tok["input_ids"])
            e = e / e.norm(dim=-1, keepdim=True)
            m = e.mean(dim=0)
            W.append(m / m.norm())
        W = torch.stack(W)                                               # (C, D)
        logits = img @ W.T * siglip_model.logit_scale.exp() + siglip_model.logit_bias
        return torch.sigmoid(logits).cpu().numpy()[0]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-25. [VLM] 여러 이미지 한 번에 (batch)

```python
batch = torch.stack([clip_preprocess(im) for im in images]).to(device)   # (M, 3, 224, 224)
with torch.no_grad():
    img = clip_model.encode_image(batch)                                 # (M, 512)
    txt = clip_model.encode_text(clip.tokenize(class_names).to(device))  # (C, 512)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    probs = (100.0 * img @ txt.T).softmax(dim=-1).cpu().numpy()          # (M, C)
for i, p in enumerate(probs):
    print(i, class_names[p.argmax()], f"{p.max()*100:.1f}%")

# SigLIP도 images=리스트로 넣으면 logits_per_image가 (M, C)
inputs = siglip_processor(text=siglip_prompts, images=images, padding="max_length", return_tensors="pt").to(device)
with torch.no_grad():
    print(torch.sigmoid(siglip_model(**inputs).logits_per_image).shape)  # (M, 5)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-26. [VLM] 캡션 함수 (unconditional / conditional caption)

**검색 키워드:** BlipProcessor, generate 인자, max_new_tokens, num_beams, do_sample, conditional captioning, 조건부 캡션, blip_caption 함수, blip_vqa 함수


**사용처:** 이미지 여러 장 캡션 → **목적:** 노트북 셀 5를 함수로. `prompt`를 주면 그 문장으로 시작하는 캡션(조건부 캡션)을 만듭니다.

```python
def blip_caption(image, prompt=None, **gen_kwargs):
    """BLIP 캡션
    - prompt=None: 이미지만 보고 캡션 (노트북 방식)
    - prompt="a photography of": 이 문장으로 시작해 이어 쓰기 (conditional captioning)
    - gen_kwargs: generate 인자 (max_new_tokens, num_beams 등)
    """
    if prompt is None:
        inputs = caption_processor(images=image, return_tensors="pt").to(device)
    else:
        inputs = caption_processor(images=image, text=prompt, return_tensors="pt").to(device)
    gen_kwargs.setdefault("max_new_tokens", 30)                    # 노트북 기본값
    with torch.no_grad():
        out = caption_model.generate(**inputs, **gen_kwargs)
    return caption_processor.decode(out[0], skip_special_tokens=True)

print(blip_caption(image))                                         # 노트북과 같은 결과
print(blip_caption(image, prompt="a photography of"))              # 조건부 캡션
print(blip_caption(image, num_beams=5, max_new_tokens=40))         # beam search
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-27. [VLM] VQA 함수

```python
def blip_vqa(image, question, **gen_kwargs):
    inputs = vqa_processor(images=image, text=question, return_tensors="pt").to(device)
    gen_kwargs.setdefault("max_new_tokens", 20)
    with torch.no_grad():
        out = vqa_model.generate(**inputs, **gen_kwargs)
    return vqa_processor.decode(out[0], skip_special_tokens=True)

for q in ["What is the person doing?", "How many dogs are there?", "What is on the beach?"]:
    print(f"Q: {q}\nA: {blip_vqa(image, q)}\n" + "-" * 50)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-28. [VLM] `generate()` 인자 정리 (BLIP, Florence-2 공통, 시험 변형 단골)

| 인자 | 의미 | 예 |
|---|---|---|
| `max_new_tokens` | 새로 생성할 token 최대 개수 | 캡션 30, VQA 20, Florence `<OD>` 256 |
| `min_new_tokens` / `min_length` | 최소 길이 (너무 짧은 캡션 방지) | `min_new_tokens=10` |
| `num_beams` | beam search 폭 (1 = greedy) | `num_beams=3` (Florence 노트북), 5 |
| `do_sample` | True면 확률 샘플링 (매번 다른 결과) | `do_sample=False` (Florence 노트북) |
| `temperature` | 샘플링 온도 (작을수록 보수적), `do_sample=True`일 때만 의미 | 0.7 |
| `top_k` / `top_p` | 샘플링 후보 제한 (상위 k개 / 누적확률 p) | `top_k=50`, `top_p=0.9` |
| `repetition_penalty` | 반복 억제 (>1) | 1.2 |
| `num_return_sequences` | 여러 문장 돌려받기 (`num_beams ≥ n` 또는 `do_sample=True` 필요) | 3 |
| `length_penalty` | beam search에서 긴 문장 선호(>1)/짧은 문장 선호(<1) | 1.0 |
| `early_stopping` | beam이 모두 끝나면 멈춤 | True |

```python
# 캡션 3개 샘플링 (매번 다름)
inputs = caption_processor(images=image, return_tensors="pt").to(device)
with torch.no_grad():
    outs = caption_model.generate(**inputs, do_sample=True, top_p=0.9, temperature=0.8,
                                  num_return_sequences=3, max_new_tokens=30)
for o in outs:                                        # outs: (3, L)
    print(caption_processor.decode(o, skip_special_tokens=True))

# beam search로 후보 3개
with torch.no_grad():
    outs = caption_model.generate(**inputs, num_beams=5, num_return_sequences=3, max_new_tokens=30)
print(caption_processor.batch_decode(outs, skip_special_tokens=True))   # 리스트로 한 번에 decode
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-29. [VLM] 여러 이미지 배치 캡션

```python
inputs = caption_processor(images=images, return_tensors="pt").to(device)   # images: PIL 리스트 → (M, 3, 384, 384)
with torch.no_grad():
    outs = caption_model.generate(**inputs, max_new_tokens=30)
captions = caption_processor.batch_decode(outs, skip_special_tokens=True)
for im, c in zip(images, captions):
    plt.figure(figsize=(4, 4)); plt.imshow(im); plt.axis("off"); plt.title(c, fontsize=9); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-30. [VLM] task token과 출력 dict 형식

**검색 키워드:** Florence-2 task, task token 목록, <DETAILED_CAPTION>, <MORE_DETAILED_CAPTION>, <OCR>, <OCR_WITH_REGION>, <DENSE_REGION_CAPTION>, <REGION_PROPOSAL>, <OPEN_VOCABULARY_DETECTION>, <REFERRING_EXPRESSION_SEGMENTATION>, draw_bboxes, loc token



| task token | 추가 text_input | 하는 일 | `parsed[task]` 형식 |
|---|---|---|---|
| `<CAPTION>` | 없음 | 짧은 캡션 | `'문장'` |
| `<DETAILED_CAPTION>` | 없음 | 자세한 캡션 | `'문장'` |
| `<MORE_DETAILED_CAPTION>` | 없음 | 더 자세한 문단 | `'문단'` |
| `<OD>` | 없음 | 물체 검출 | `{'bboxes': [[x1,y1,x2,y2],...], 'labels': [...]}` |
| `<DENSE_REGION_CAPTION>` | 없음 | 영역마다 짧은 설명 | `{'bboxes': [...], 'labels': [...]}` |
| `<REGION_PROPOSAL>` | 없음 | 물체 후보 영역 | `{'bboxes': [...], 'labels': ['', ...]}` |
| `<CAPTION_TO_PHRASE_GROUNDING>` | 문구 `"dog"` | 문구 → 위치 | `{'bboxes': [...], 'labels': [...]}` |
| `<OPEN_VOCABULARY_DETECTION>` | 문구 `"a dog"` | 임의 문구 검출 | `{'bboxes': [...], 'bboxes_labels': [...], 'polygons': [...], 'polygons_labels': [...]}` |
| `<REFERRING_EXPRESSION_SEGMENTATION>` | 문구 | 문구 → 다각형 mask | `{'polygons': [[[x1,y1,x2,y2,...]]], 'labels': [...]}` |
| `<REGION_TO_SEGMENTATION>` | `<loc_a><loc_b><loc_c><loc_d>` | 영역 → 다각형 | `{'polygons': ..., 'labels': ...}` |
| `<REGION_TO_CATEGORY>` | `<loc_..>` ×4 | 영역 → 범주 | `'문자열<loc_..>'` |
| `<REGION_TO_DESCRIPTION>` | `<loc_..>` ×4 | 영역 → 설명 | `'문자열<loc_..>'` |
| `<OCR>` | 없음 | 글자 읽기 | `'텍스트'` |
| `<OCR_WITH_REGION>` | 없음 | 글자 + 위치 | `{'quad_boxes': [[x1,y1,...,x4,y4],...], 'labels': [...]}` |

좌표 규칙: 모델은 좌표를 0~999 정수 token `<loc_k>`로 생성하고, `post_process_generation(image_size=(W, H))`가 pixel 좌표로 바꿔 줍니다. 반대로 pixel 좌표를 입력 token으로 만들 때는 `k = int(x / W * 999)` 정도로 변환합니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-31. [VAE] 평가, 시각화 (reconstruction, latent scatter, generation, grid, interpolation)

**사용처:** 학습 후. **목적:** (1) 복원이 되는지, (2) 같은 숫자가 latent에서 모이는지, (3) N(0, I)에서 뽑은 z로 숫자가 생성되는지, (4) latent가 연속적인지 확인합니다.

```python
# (1) Reconstruction: z 대신 z_mean(μ)을 decoder에 넣어 결정적으로 복원
n = 10
z_mean_test, z_log_var_test, z_test = encoder.predict(x_test[:n], verbose=0)
reconstructed = decoder.predict(z_mean_test, verbose=0)
plt.figure(figsize=(12, 3))
for i in range(n):
    plt.subplot(2, n, i + 1);     plt.imshow(x_test[i].squeeze(), cmap="gray");        plt.axis("off")
    plt.subplot(2, n, n + i + 1); plt.imshow(reconstructed[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle("Top: Original | Bottom: Reconstruction"); plt.tight_layout(); plt.show()

# (2) 2D latent 산점도 (LATENT_DIM = 2일 때만)
z_mean_all, _, _ = encoder.predict(x_test, batch_size=256, verbose=0)   # (10000, 2)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(z_mean_all[:, 0], z_mean_all[:, 1], c=y_test, cmap="tab10", s=5, alpha=0.7)
plt.colorbar(scatter, ticks=range(10))
plt.xlabel("z1"); plt.ylabel("z2"); plt.title("MNIST in 2D Latent Space"); plt.grid(alpha=0.2); plt.show()

# (3) Prior sampling: z ~ N(0, I) → decoder
num_samples = 20
z_random = np.random.normal(0.0, 1.0, size=(num_samples, LATENT_DIM)).astype("float32")
generated = decoder.predict(z_random, verbose=0)
plt.figure(figsize=(10, 4))
for i in range(num_samples):
    plt.subplot(4, 5, i + 1); plt.imshow(generated[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle("Generated Samples: z ~ N(0, I)"); plt.tight_layout(); plt.show()

# (4) Latent grid 15×15 (z1, z2 ∈ [-2.5, 2.5])
n = 15
grid_x = np.linspace(-2.5, 2.5, n)
grid_y = np.linspace(2.5, -2.5, n)
z_grid = np.array([[xi, yi] for yi in grid_y for xi in grid_x], dtype="float32")   # (225, 2)
decoded_grid = decoder.predict(z_grid, batch_size=256, verbose=0)
digit_size = 28
figure = np.zeros((digit_size * n, digit_size * n))
k = 0
for i in range(n):
    for j in range(n):
        figure[i * digit_size:(i + 1) * digit_size, j * digit_size:(j + 1) * digit_size] = decoded_grid[k].squeeze()
        k += 1
plt.figure(figsize=(10, 10)); plt.imshow(figure, cmap="gray")
plt.xlabel("z1: -2.5 → 2.5"); plt.ylabel("z2: 2.5 → -2.5"); plt.title("VAE Latent Manifold")
plt.xticks([]); plt.yticks([]); plt.show()

# (5) Interpolation: 두 테스트 이미지의 μ 사이를 10단계 선형 보간
idx_a, idx_b, steps = 0, 1, 10
z_a, z_b = z_mean_all[idx_a], z_mean_all[idx_b]
alphas = np.linspace(0.0, 1.0, steps)
z_interp = np.array([(1 - a) * z_a + a * z_b for a in alphas], dtype="float32")
interp_images = decoder.predict(z_interp, verbose=0)
plt.figure(figsize=(12, 2))
for i in range(steps):
    plt.subplot(1, steps, i + 1); plt.imshow(interp_images[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle(f"Latent Interpolation: {y_test[idx_a]} → {y_test[idx_b]}"); plt.tight_layout(); plt.show()
```

참고: 테스트셋 전체의 평균 손실을 숫자로 구하기 (노트북에는 없음). VAE 클래스에 `test_step`이 있으므로 `evaluate`가 됩니다.

```python
results = vae.evaluate(x_test, batch_size=BATCH_SIZE, verbose=0, return_dict=True)
print(results)   # {'total_loss': ..., 'reconstruction_loss': ..., 'kl_loss': ...}
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-32. [GAN] 평가, 시각화 (loss 곡선, 새 이미지, latent interpolation)

**사용처:** 학습 후. **목적:** GAN loss는 경쟁 때문에 꾸준히 줄지 않으므로 **loss와 이미지를 함께** 봅니다.

```python
# loss 곡선
plt.figure(figsize=(7, 4))
plt.plot(gen_loss_history, label="Generator Loss")
plt.plot(disc_loss_history, label="Discriminator Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("DCGAN Training"); plt.legend(); plt.grid(alpha=0.3); plt.show()

# 새 이미지 25장
new_noise = tf.random.normal([25, LATENT_DIM], seed=123)
new_images = generator(new_noise, training=False)
plt.figure(figsize=(5, 5))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.imshow(new_images[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.axis("off")
plt.suptitle("Generated MNIST Samples"); plt.tight_layout(); plt.show()

# latent interpolation z(α) = (1−α)z1 + αz2
z1 = tf.random.normal([1, LATENT_DIM], seed=111)
z2 = tf.random.normal([1, LATENT_DIM], seed=222)
alphas = np.linspace(0.0, 1.0, 10).astype("float32")
z_interp = tf.concat([(1.0 - a) * z1 + a * z2 for a in alphas], axis=0)   # (10, 100)
interp_images = generator(z_interp, training=False)
plt.figure(figsize=(12, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(interp_images[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.axis("off")
plt.suptitle("Latent Space Interpolation"); plt.tight_layout(); plt.show()
```

참고: D가 진짜/가짜를 얼마나 맞히는지 숫자로 보기 (노트북에는 없음). sigmoid(logit) > 0.5이면 "진짜"로 판단한 것.

```python
real_batch = next(iter(train_dataset))                                   # (256, 28, 28, 1)
fake_batch = generator(tf.random.normal([256, LATENT_DIM]), training=False)
p_real = tf.sigmoid(discriminator(real_batch, training=False)).numpy().ravel()   # D(x)
p_fake = tf.sigmoid(discriminator(fake_batch, training=False)).numpy().ravel()   # D(G(z))
print(f"mean D(real) = {p_real.mean():.3f}, mean D(fake) = {p_fake.mean():.3f}")
print(f"D accuracy = {((p_real > 0.5).mean() + (p_fake < 0.5).mean()) / 2:.3f}")
# 균형이 잡히면 D(real), D(fake)가 둘 다 0.5 근처. D(fake) ≈ 0, D(real) ≈ 1이면 D가 너무 강함
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-33. [GAN] 생성, 표시 헬퍼 (노트북에는 없음, 변형 문제에서 반복을 줄임)

**사용처:** seed 여러 개, 보간 단계 변경 등 그림을 많이 그릴 때. **목적:** z 배치 → 이미지 → 한 줄 그림.

```python
def generate(z):
    """z: (B, 512) → numpy (B, 128, 128, 3), [0, 1]로 clip"""
    imgs = module(tf.convert_to_tensor(z, dtype=tf.float32)).numpy()
    return np.clip(imgs, 0.0, 1.0)

def show_row(imgs, titles=None, suptitle=None, size=2.0):
    n = len(imgs)
    plt.figure(figsize=(size * n, size + 0.6))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(imgs[i])
        if titles is not None:
            plt.title(titles[i], fontsize=9)
        plt.axis("off")
    if suptitle:
        plt.suptitle(suptitle)
    plt.tight_layout(); plt.show()

def interpolate(z1, z2, steps=8):
    """선형 보간: z(α) = (1−α)z1 + αz2,  z1, z2: (1, 512) → (steps, 512)"""
    alphas = np.linspace(0.0, 1.0, steps).astype("float32")
    return tf.concat([(1.0 - a) * z1 + a * z2 for a in alphas], axis=0), alphas

# 사용 예: 노트북 3절, 4절과 같은 그림
seeds = [12345, 11111, 2026, 77777]
zs = tf.concat([tf.random.normal([1, latent_dim], seed=s) for s in seeds], axis=0)   # (4, 512)
show_row(generate(zs), [f"Seed {s}" for s in seeds])

z_start = tf.random.normal([1, latent_dim], seed=12345)
z_end = tf.random.normal([1, latent_dim], seed=11111)
z_interp, alphas = interpolate(z_start, z_end, 8)
show_row(generate(z_interp), [f"{a:.2f}" for a in alphas], "ProGAN Latent Space Interpolation")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-34. [VQ-VAE] 복원과 image token 추출 (reconstruction, get_code_indices, token map 출력)

**사용처:** 셀 9~11. "7×7 token map을 출력하라", "여러 이미지 token map 비교"
**목적:** encoder.predict → quantizer.get_code_indices → (B, 7, 7) 정수 배열
**검색 키워드:** reconstruction, token_map, 7x7 token, get_code_indices, image tokens 출력, tab20

```python
# 복원 비교
n = 10
recon = vqvae.predict(x_test[:n], verbose=0)
plt.figure(figsize=(12, 3))
for i in range(n):
    plt.subplot(2, n, i + 1); plt.imshow(x_test[i].squeeze(), cmap="gray"); plt.axis("off")
    plt.subplot(2, n, n + i + 1); plt.imshow(recon[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle("Top: Original | Bottom: Reconstruction"); plt.tight_layout(); plt.show()

# 이미지 1장 → token map
def image_to_tokens(images):
    """images: (N, 28, 28, 1) → (N, 7, 7) int numpy"""
    z = encoder.predict(images, verbose=0)
    return quantizer.get_code_indices(z).numpy()

sample_id = 0
token_map = image_to_tokens(x_test[sample_id:sample_id + 1])[0]     # (7, 7)
print("Class:", class_names[y_test[sample_id]])
print("Token map shape:", token_map.shape)
print("\n7 × 7 Image Token Map:")
print(token_map)

# 원본 | token map | 복원
plt.figure(figsize=(8, 3))
plt.subplot(1, 3, 1); plt.imshow(x_test[sample_id].squeeze(), cmap="gray"); plt.title("Original"); plt.axis("off")
plt.subplot(1, 3, 2); plt.imshow(token_map, cmap="tab20"); plt.title("7×7 Image Tokens"); plt.colorbar(fraction=0.046, pad=0.04)
plt.subplot(1, 3, 3); plt.imshow(recon[sample_id].squeeze(), cmap="gray"); plt.title("Reconstruction"); plt.axis("off")
plt.tight_layout(); plt.show()
```

**token 숫자를 칸 안에 직접 써서 보기 (그래프 추가)**

```python
def show_token_map_with_numbers(token_map, title="Token map"):
    plt.figure(figsize=(4, 4))
    plt.imshow(token_map, cmap="viridis", vmin=0, vmax=NUM_CODES - 1)   # 64색 연속 컬러맵 (tab20은 색이 반복됨)
    for r in range(token_map.shape[0]):
        for c in range(token_map.shape[1]):
            plt.text(c, r, str(token_map[r, c]), ha="center", va="center", color="white", fontsize=9)
    plt.title(title); plt.axis("off"); plt.show()

show_token_map_with_numbers(token_map, f"Tokens: {class_names[y_test[sample_id]]}")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-35. [VQ-VAE] codebook 사용량 (codebook usage, bincount, perplexity)

**사용처:** 셀 12. "몇 개 code가 쓰였나", "거의 안 쓰이는 code"
**목적:** code별 빈도 히스토그램. 사용 code 수가 적으면 **codebook collapse**(일부 code만 쓰임).
**검색 키워드:** codebook usage, bincount, used codes, dead code, perplexity, collapse

```python
usage_images = x_train[:5000]
z_e_usage = encoder.predict(usage_images, batch_size=256, verbose=0)
usage_indices = quantizer.get_code_indices(z_e_usage).numpy()         # (5000, 7, 7)
counts = np.bincount(usage_indices.ravel(), minlength=NUM_CODES)       # (64,)
used_codes = np.sum(counts > 0)
print(f"Used codes: {used_codes} / {NUM_CODES}")

plt.figure(figsize=(10, 4))
plt.bar(np.arange(NUM_CODES), counts)
plt.xlabel("Code Index"); plt.ylabel("Frequency"); plt.title("Codebook Usage")
plt.grid(axis="y", alpha=0.2); plt.show()
```

**추가 지표: 거의 안 쓰인 code, perplexity (원본에는 없음)**

```python
probs = counts / counts.sum()                                  # code 사용 확률
rare = np.where((counts > 0) & (probs < 0.001))[0]             # 0.1% 미만으로 쓰인 code
dead = np.where(counts == 0)[0]                                # 한 번도 안 쓰인 code
print("dead codes:", dead)
print("rare codes (<0.1%):", rare)

nz = probs[probs > 0]
perplexity = np.exp(-np.sum(nz * np.log(nz)))                  # exp(엔트로피): 균등하게 다 쓰면 64, 1개만 쓰면 1
print(f"perplexity = {perplexity:.2f} / {NUM_CODES}")

top = np.argsort(counts)[::-1][:10]                            # 가장 많이 쓰인 code 10개
print("top-10 codes:", top, counts[top])
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 7-36. [VQ-VAE] Image Tokens Playground (decode_token_maps, token edit, remix, random tokens, sequence)

**사용처:** 셀 13~18
**목적:** encoder 없이 **정수 token map → codebook lookup → decoder** 로 이미지를 만듭니다. token을 고치면 latent 수준에서 이미지가 바뀝니다.
**검색 키워드:** decode_token_maps, token edit, token remix, random tokens, flatten, token sequence, np.where 클래스 찾기

```python
def decode_token_maps(token_maps):
    token_maps = tf.convert_to_tensor(token_maps, dtype=tf.int32)   # (N, 7, 7)
    quantized = quantizer.indices_to_embeddings(token_maps)          # (N, 7, 7, 32)
    return decoder.predict(quantized, verbose=0)                     # (N, 28, 28, 1)

# 클래스별 첫 이미지 찾기
idx_a = np.where(y_test == 7)[0][0]          # Sneaker
idx_b = np.where(y_test == 8)[0][0]          # Bag
images_ab = x_test[[idx_a, idx_b]]
tokens_ab = quantizer.get_code_indices(encoder.predict(images_ab, verbose=0)).numpy()
tokens_a, tokens_b = tokens_ab[0], tokens_ab[1]

# (1) Token edit: 중앙 3×3을 B로
edited_tokens = tokens_a.copy()
edited_tokens[2:5, 2:5] = tokens_b[2:5, 2:5]
edited_image = decode_token_maps(edited_tokens[None, ...])[0]

# (2) Token remix: 오른쪽 절반(열 4~6)을 B로
remix_tokens = tokens_a.copy()
remix_tokens[:, 4:] = tokens_b[:, 4:]
remix_image = decode_token_maps(remix_tokens[None, ...])[0]

# (3) Random tokens
num_random = 12
random_token_maps = np.random.randint(low=0, high=NUM_CODES, size=(num_random, 7, 7), dtype=np.int32)
random_images = decode_token_maps(random_token_maps)

# (4) Sequence
token_sequence = token_map.flatten()          # (49,)
print("Token sequence length:", len(token_sequence))
print("First 20 image tokens:")
print(token_sequence[:20])
```

**결과 한 번에 보기 도우미 (edit, remix 공용)**

```python
def show_edit(img_a, toks_a, toks_new, img_new, title_a="A", title_new="Decoded"):
    plt.figure(figsize=(12, 3))
    plt.subplot(1, 4, 1); plt.imshow(img_a.squeeze(), cmap="gray"); plt.title(title_a); plt.axis("off")
    plt.subplot(1, 4, 2); plt.imshow(toks_a, cmap="tab20"); plt.title("A Tokens"); plt.axis("off")
    plt.subplot(1, 4, 3); plt.imshow(toks_new, cmap="tab20"); plt.title("Edited Tokens"); plt.axis("off")
    plt.subplot(1, 4, 4); plt.imshow(img_new.squeeze(), cmap="gray"); plt.title(title_new); plt.axis("off")
    plt.tight_layout(); plt.show()

show_edit(images_ab[0], tokens_a, edited_tokens, edited_image, "A: Sneaker", "Decoded Edit")
show_edit(images_ab[0], tokens_a, remix_tokens, remix_image, "A: Sneaker", "Decoded Remix")
```

**token map 2D ↔ 1D 위치 관계**

```text
flatten은 행 우선: seq[r*7 + c] = map[r, c]
중앙 3×3 (2:5, 2:5) → seq 위치 16,17,18, 23,24,25, 30,31,32
오른쪽 절반 [:, 4:] → 각 행의 열 4,5,6 → seq 위치 4,5,6, 11,12,13, ..., 46,47,48 (21개)
복원: seq.reshape(7, 7)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 8. 시각화 (학습곡선, 예측 그래프, 생성 이미지)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-1. 학습 곡선 그리기 (history, loss, val_loss, accuracy)

**사용처**: 모든 `model.fit` 뒤. 시험에서 "학습 곡선을 그려라"가 자주 붙습니다.

```python
def plot_history(history, metrics=("loss",)):
    """history.history 에 있는 지표를 train/val 로 나란히 그린다."""
    h = history.history
    plt.figure(figsize=(6 * len(metrics), 4))
    for i, m in enumerate(metrics, 1):
        plt.subplot(1, len(metrics), i)
        plt.plot(h[m], label=f"train {m}")                 # x축은 자동으로 epoch 0,1,2,...
        if f"val_{m}" in h:
            plt.plot(h[f"val_{m}"], label=f"val {m}")
        plt.xlabel("Epoch"); plt.ylabel(m); plt.title(m); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.show()

# 사용 예
# plot_history(history, metrics=("loss", "accuracy"))
# plot_history(history, metrics=("loss", "mae"))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-2. [시계열 Decoder] 시각화 (과거 96 + 정답 24 + 예측 24)

```python
sample_idx = 0
past_real = scaler.inverse_transform(X_test[sample_idx, :CONTEXT_LEN]).reshape(-1)
future_real = to_real(y_test_2d)[sample_idx]
pred_real = to_real(y_pred_ar)[sample_idx]
past_x = np.arange(-CONTEXT_LEN + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Decoder-only Forecast')
plt.axvline(0, linestyle='--')
plt.xlabel('Time Step'); plt.ylabel('OT (°C)'); plt.title('Autoregressive Forecast Example')
plt.legend(); plt.grid(True); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-3. [시계열 Enc-Dec] 세 모델 비교 표 + 그래프 (Enc-Dec / Dec-only / Last Value)

```python
import pandas as pd
results = pd.DataFrame({
    'Metric': ['Normalized MSE', 'Normalized MAE', 'MSE (°C²)', 'MAE (°C)'],
    'Enc-Dec Residual': [norm_mse, norm_mae, real_mse, real_mae],
    'Dec Residual': [0.1070, 0.2551, 7.4608, 2.1297],
    'Last Value Base': [baseline_norm_mse, baseline_norm_mae, baseline_real_mse, baseline_real_mae],
})
print(results.round(4))

results.set_index('Metric').loc[['MAE (°C)']].T.plot(kind='bar', legend=False, figsize=(6, 4))
plt.ylabel('MAE (°C)'); plt.title('Test MAE'); plt.xticks(rotation=0); plt.grid(axis='y'); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-4. [시계열 Enc-Dec] Cross-attention 가중치 꺼내 보기 (return_attention_scores)

**사용처:** "cross-attention이 보조변수의 어느 시점을 보는지 시각화하라". 학습 후, 첫 번째 DecoderBlock의 계산을 레이어 속성으로 그대로 따라가서 cross-attention 점수를 받습니다(추론 모드라 dropout 없음).

```python
import numpy as np
import matplotlib.pyplot as plt

idx = slice(0, 1)                                                  # test 샘플 1개
ctx = encoder_model(X_enc_test[idx], training=False)               # (1, 96, 64)
h = decoder_position(decoder_projection(X_dec_test[idx]))         # (1, 119, 64)

sa = decoder1.self_attention(h, h, use_causal_mask=True, training=False)
h1 = decoder1.norm1(h + sa)                                        # 블록 1 self-attn 뒤 상태
_, cross_scores = decoder1.cross_attention(query=h1, value=ctx, key=ctx,
                                           return_attention_scores=True, training=False)
cross_scores = np.array(cross_scores)                              # (1, 4, 119, 96)
print(cross_scores.shape)

avg = cross_scores[0].mean(axis=0)                                 # head 평균 (119, 96)
plt.figure(figsize=(8, 5))
plt.imshow(avg[CONTEXT_LEN - 1:], aspect='auto', cmap='viridis')  # 예측 위치 24개만 (95~118)
plt.colorbar(label='attention weight')
plt.xlabel('Encoder time step (past 96, aux variables)')
plt.ylabel('Decoder forecast position (t+1 … t+24)')
plt.title('Cross-attention (decoder block 1, head mean)')
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-5. [VLM] 캡션을 이미지 제목으로 표시 (그래프 추가)

```python
cap = blip_caption(image)
plt.figure(figsize=(6, 6))
plt.imshow(image); plt.axis("off")
plt.title(f"BLIP: {cap}", fontsize=10)
plt.show()
```

**BLIP shape 정리**

| 단계 | shape |
|---|---|
| `caption_processor(images=image)["pixel_values"]` | (1, 3, 384, 384) (BLIP base 기본 입력 크기, `print(inputs["pixel_values"].shape)`로 확인) |
| `caption_model.generate(...)` | (1, L) token id, L ≤ 시작 token + 30 |
| `vqa_processor(images=, text=)` | `pixel_values` (1, 3, 384, 384), `input_ids` (1, Lq), `attention_mask` (1, Lq) |
| `vqa_model.generate(...)` | (1, La) |
| `decode(out[0], skip_special_tokens=True)` | 문자열 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-6. [VLM] bounding box 그리기 함수 (OD, grounding, dense caption 공용)

```python
def draw_bboxes(image, bboxes, labels, title="", edgecolor="red", facecolor="yellow"):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    ax.axis("off")
    for bbox, label in zip(bboxes, labels):
        x1, y1, x2, y2 = bbox
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       linewidth=2, edgecolor=edgecolor, facecolor="none"))
        ax.text(x1, max(y1 - 5, 0), label, fontsize=10, bbox=dict(facecolor=facecolor, alpha=0.7))
    plt.title(title)
    plt.show()

draw_bboxes(image, od_result["<OD>"]["bboxes"], od_result["<OD>"]["labels"], "Florence-2 Object Detection")
g = ground_result["<CAPTION_TO_PHRASE_GROUNDING>"]
draw_bboxes(image, g["bboxes"], g["labels"], f"Phrase Grounding: {phrase}", "blue", "cyan")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-7. [VLM] 다각형(segmentation) 그리기

```python
import numpy as np

def draw_polygons(image, polygons, labels, title=""):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image); ax.axis("off")
    for polys, label in zip(polygons, labels):          # 물체 하나에 다각형 여러 개 가능
        for poly in polys:
            pts = np.array(poly).reshape(-1, 2)         # [x1,y1,x2,y2,...] → (K, 2)
            ax.add_patch(patches.Polygon(pts, closed=True, fill=True, alpha=0.4,
                                         edgecolor="lime", facecolor="lime", linewidth=2))
            ax.text(pts[0, 0], pts[0, 1], label, fontsize=10, bbox=dict(facecolor="white", alpha=0.7))
    plt.title(title); plt.show()

_, seg = run_florence("<REFERRING_EXPRESSION_SEGMENTATION>", image, text_input="a dog", max_new_tokens=1024)
r = seg["<REFERRING_EXPRESSION_SEGMENTATION>"]
draw_polygons(image, r["polygons"], r["labels"] or ["dog"] * len(r["polygons"]), "Segmentation: a dog")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 8-8. [VAE] 학습 곡선 (reconstruction loss, KL loss)

**사용처:** fit 직후. **목적:** 두 손실이 어떻게 맞서는지 봅니다. 보통 reconstruction은 줄고, KL은 처음에 올라갔다가 비슷한 수준에서 머뭅니다 (latent에 정보를 담을수록 KL이 커짐).

```python
plt.figure(figsize=(7, 4))
plt.plot(history.history["reconstruction_loss"], label="Reconstruction")
plt.plot(history.history["kl_loss"], label="KL")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("VAE Training Loss")
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

참고: 검증 손실까지 같이 보는 버전 (노트북에는 없음)

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, key in zip(axes, ["total_loss", "reconstruction_loss", "kl_loss"]):
    ax.plot(history.history[key], label="train")          # 학습
    ax.plot(history.history["val_" + key], label="val")   # 검증 (test_step 결과)
    ax.set_title(key); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 9. 실습별 전체 코드 (처음부터 끝까지 한 번에)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-1. [CNN] 전체 코드: MNIST FC → Basic CNN → Deeper CNN → 오분류 (L14_01 full code)

**검색 키워드:** 전체 코드, 완성본, 한 번에 실행, MNIST CNN 전체, L14_01

**사용처:** 시험에서 "MNIST를 FC와 CNN으로 분류하고 비교하라", "Deeper CNN을 학습하고 오분류 샘플을 보여라"가 나올 때 이 블록 하나를 통째로 붙여 넣습니다.
**목적:** 노트북 셀을 순서대로 합친 최종본입니다. 하이퍼파라미터는 노트북 그대로입니다. 변수 `X_train`, `X_test`, `model`, `history`는 노트북처럼 계속 덮어쓰며 재사용합니다.

```python
# ── 셀 1: import ─────────────────────────────────────────────
import numpy as np                                   # 배열 계산 (argmax, where 등)
import matplotlib.pyplot as plt                      # 그래프, 이미지 출력
import tensorflow as tf                              # TensorFlow (Keras 포함)
from tensorflow.keras import backend as K            # K.clear_session() 으로 이전 모델 그래프 정리
from tensorflow.keras.datasets import mnist          # MNIST 내장 데이터셋
from tensorflow.keras.utils import to_categorical    # 정수 라벨 → 원핫
from tensorflow.keras.models import Sequential       # 층을 순서대로 쌓는 모델
from tensorflow.keras.layers import (
    Input,                # 입력 shape 선언
    Dense,                # 완전연결층
    Conv2D,               # 2차원 합성곱
    BatchNormalization,   # 배치 정규화
    ReLU,                 # ReLU 활성화를 별도 층으로
    MaxPooling2D,         # 최대 풀링 (크기 절반)
    Flatten,              # (H, W, C) → (H*W*C,) 1차원으로 펼침
    Dropout,              # 과적합 억제
)
from tensorflow.keras.callbacks import (
    EarlyStopping,        # val_loss가 좋아지지 않으면 학습 중단
    ModelCheckpoint,      # val_loss가 가장 좋은 모델을 파일로 저장
    ReduceLROnPlateau,    # val_loss가 정체되면 학습률을 줄임
)

# ── 셀 2: 1.1 Dataset 불러오기 ───────────────────────────────
(X_train, y_train), (X_test, y_test) = mnist.load_data()   # 처음 한 번 약 11MB 다운로드 후 캐시
print('Train size:', X_train.shape[0])               # 60000
print('Test size:', X_test.shape[0])                 # 10000
print(X_train.shape)                                 # (60000, 28, 28)  uint8, 0~255
print(X_test.shape)                                  # (10000, 28, 28)

# ── 셀 3: 1.2 Pixel 값 확인 ──────────────────────────────────
image = X_train[0]                                   # 첫 번째 학습 이미지 (28, 28), 라벨 5
for row in image:                                    # 28개 행을 하나씩
    print(" ".join(f"{value:3d}" for value in row))  # 각 픽셀을 3칸 정수로 출력 → 숫자 모양이 보임

# ── 셀 4: 1.3 Input Scaling ──────────────────────────────────
X_train = X_train.astype("float32") / 255.0          # 0~255 정수 → 0~1 실수 (수치 안정성)
X_test = X_test.astype("float32") / 255.0            # test도 같은 방식 (train 기준 255로 나눔)

# ── 셀 5: 1.4 Label Encoding ─────────────────────────────────
y_train_onehot = to_categorical(y_train, 10)         # (60000,) → (60000, 10)
y_test_onehot = to_categorical(y_test, 10)           # (10000,) → (10000, 10)
print("Original label:", y_train[0])                 # 5
print("One-hot label:", y_train_onehot[0])           # [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]

# ── 셀 6: 2.1 Image Flattening (FC용) ────────────────────────
X_train = X_train.reshape(-1, 28 * 28)               # (60000, 28, 28) → (60000, 784)
X_test = X_test.reshape(-1, 28 * 28)                 # (10000, 28, 28) → (10000, 784)
print("X_train:", X_train.shape)                     # (60000, 784)
print("X_test:", X_test.shape)                       # (10000, 784)

# ── 셀 7: 2.2 FC Network 구성 (784 → 512 → 10) ───────────────
model = Sequential([
    Input(shape=(784,)),                             # 784차원 벡터 입력
    Dense(512, activation="relu"),                   # 은닉층 512개, 파라미터 784*512+512 = 401,920
    Dense(10, activation="softmax"),                 # 10개 클래스 확률, 파라미터 512*10+10 = 5,130
])
model.compile(
    optimizer="adam",                                # Adam, lr=0.001
    loss="categorical_crossentropy",                 # 원핫 라벨용 교차 엔트로피
    metrics=["accuracy"],                            # 정확도 기록
)
model.summary()                                      # Total params: 407,050

# ── 셀 8: 2.3 FC Network 학습 ────────────────────────────────
early_stopping = EarlyStopping(
    monitor="val_loss",                              # 검증 손실을 감시
    patience=10,                                     # 10 epoch 연속 개선 없으면 중단
    restore_best_weights=True,                       # 가장 좋았던 epoch의 가중치로 되돌림
)
checkpoint = ModelCheckpoint(
    "mnist_fc_best.keras",                           # Keras 3 형식 파일 이름 (.keras 필수)
    monitor="val_loss",
    save_best_only=True,                             # 더 좋아졌을 때만 덮어씀
)
history = model.fit(
    X_train,                                         # (60000, 784)
    y_train_onehot,                                  # (60000, 10)
    validation_split=0.25,                           # 뒤 25%(15,000장)를 검증으로 (섞기 전에 자름)
    epochs=30,                                       # 최대 30 epoch
    batch_size=200,                                  # 45,000/200 = 225 step/epoch
    callbacks=[early_stopping, checkpoint],
    verbose=1,
)

# ── 셀 9: 2.4 FC Network 평가 ────────────────────────────────
test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)   # [loss, accuracy]
print(f"Test loss: {test_loss:.4f}")                 # PDF 출력: 0.0638
print(f"Test accuracy: {test_accuracy:.4f}")         # PDF 출력: 0.9798

# ── 셀 10: 2.5 Learning Curve ────────────────────────────────
plt.plot(history.history["loss"], label="Training Loss")        # epoch별 학습 손실
plt.plot(history.history["val_loss"], label="Validation Loss")  # epoch별 검증 손실
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# ── 셀 11: 3.1 Image Shape 복원 (CNN용) ──────────────────────
X_train = X_train.reshape(-1, 28, 28, 1)             # (60000, 784) → (60000, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)               # (10000, 784) → (10000, 28, 28, 1)
print("X_train:", X_train.shape)                     # (60000, 28, 28, 1)
print("X_test:", X_test.shape)                       # (10000, 28, 28, 1)

# ── 셀 12: 3.2 Basic CNN 구성 ────────────────────────────────
K.clear_session()                                    # 이전 FC 모델의 층 이름, 메모리 정리
model = Sequential([
    Input(shape=(28, 28, 1)),                        # (28, 28, 1)
    Conv2D(32, kernel_size=(3, 3)),                  # padding 기본 'valid' → (26, 26, 32), 파라미터 3*3*1*32+32 = 320
    BatchNormalization(),                            # 채널별 정규화, 파라미터 4*32 = 128 (학습 64, 비학습 64)
    ReLU(),                                          # 활성화 (Conv에 activation을 안 줬으므로)
    Conv2D(64, kernel_size=(3, 3)),                  # → (24, 24, 64), 파라미터 3*3*32*64+64 = 18,496
    BatchNormalization(),                            # 4*64 = 256
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),                  # → (12, 12, 64)
    Flatten(),                                       # → (9216,) = 12*12*64
    Dense(128, activation="relu"),                   # 9216*128+128 = 1,179,776 (전체의 대부분)
    Dropout(0.3),                                    # 학습 때 30% 뉴런 끔
    Dense(10, activation="softmax"),                 # 128*10+10 = 1,290
])
model.summary()                                      # Trainable params: 1,200,074 (PDF)

# ── 셀 13: 3.3 Basic CNN Compile 및 Training ─────────────────
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
early_stopping = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)   # patience 5
checkpoint = ModelCheckpoint("mnist_cnn1_best.keras", monitor="val_loss", save_best_only=True)
history = model.fit(
    X_train, y_train_onehot,                         # (60000, 28, 28, 1), (60000, 10)
    validation_split=0.25,
    epochs=30,
    batch_size=200,
    callbacks=[early_stopping, checkpoint],
    verbose=1,
)

# ── 셀 14: 3.4 Basic CNN 평가 ────────────────────────────────
test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
print(f"Test loss: {test_loss:.4f}")                 # PDF 출력: 0.0395
print(f"Test accuracy: {test_accuracy:.4f}")         # PDF 출력: 0.9883

# ── 셀 15: 3.5 Learning Curve ────────────────────────────────
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# ── 셀 16: 4.1 Deeper CNN 구성 ───────────────────────────────
model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, kernel_size=(3, 3), padding="same", use_bias=False),   # (28, 28, 32), 크기 유지, bias 없음(BN이 대신) 3*3*1*32 = 288
    BatchNormalization(),                                             # 128
    ReLU(),
    Conv2D(64, kernel_size=(3, 3), padding="same", use_bias=False),   # (28, 28, 64), 3*3*32*64 = 18,432
    BatchNormalization(),                                             # 256
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),                                   # (14, 14, 64)
    Conv2D(128, kernel_size=(3, 3), padding="same", use_bias=False),  # (14, 14, 128), 3*3*64*128 = 73,728
    BatchNormalization(),                                             # 512
    ReLU(),
    MaxPooling2D(pool_size=(2, 2)),                                   # (7, 7, 128)
    Flatten(),                                                        # (6272,) = 7*7*128
    Dense(128, activation="relu"),                                    # 6272*128+128 = 802,944
    Dropout(0.3),
    Dense(10, activation="softmax"),                                  # 1,290
])
model.summary()                                      # Trainable params: 897,130 (PDF) → Basic보다 적음

# ── 셀 17: 4.2 Model Compile ─────────────────────────────────
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# ── 셀 18: 4.3 Training Callbacks ────────────────────────────
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,                                      # 노트북 값 8 (PDF 슬라이드는 5)
    restore_best_weights=True,
    verbose=1,                                       # 멈출 때 메시지 출력
)
checkpoint = ModelCheckpoint(
    "mnist_cnn2_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1,                                       # 저장할 때마다 메시지
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,                                      # 정체되면 lr ← lr × 0.5
    patience=3,                                      # 노트북 값 3 (PDF 슬라이드는 2)
    min_lr=1e-5,                                     # 이보다 작게는 안 줄임
    verbose=1,
)

# ── 셀 19: 4.4 Deeper CNN 학습 ───────────────────────────────
history = model.fit(
    X_train, y_train_onehot,
    validation_split=0.25,
    epochs=30,
    batch_size=128,                                  # Deeper는 128 (45,000/128 ≈ 352 step/epoch)
    callbacks=[early_stopping, checkpoint, reduce_lr],
    verbose=1,
)

# ── 셀 20: 4.5 Deeper CNN 평가 ───────────────────────────────
test_loss, test_accuracy = model.evaluate(X_test, y_test_onehot, verbose=0)
print(f"Test loss: {test_loss:.4f}")                 # PDF 출력: 0.0217
print(f"Test accuracy: {test_accuracy:.4f}")         # PDF 출력: 0.9937

# ── 셀 21: 4.6 Learning Curve ────────────────────────────────
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# ── 셀 22: 5.1 잘못 분류된 Sample 확인 ───────────────────────
y_prob = model.predict(X_test, verbose=0)            # (10000, 10) 확률
y_pred = np.argmax(y_prob, axis=1)                   # (10000,) 예측 클래스 번호
y_true = np.argmax(y_test_onehot, axis=1)            # (10000,) 원핫 → 정수 (y_test와 같음)

incorrect_indices = np.where(y_pred != y_true)[0]    # 틀린 샘플의 인덱스 배열
print("Number of incorrect predictions:", len(incorrect_indices))   # 정확도 0.9937이면 63개

rng = np.random.default_rng(42)                      # 재현 가능한 난수 생성기
sample_indices = rng.choice(
    incorrect_indices,
    size=min(20, len(incorrect_indices)),            # 20개 (틀린 게 20개보다 적으면 그만큼)
    replace=False,                                   # 중복 없이
)

fig, axes = plt.subplots(4, 5, figsize=(10, 8))      # 4행 5열 = 20칸
for ax, idx in zip(axes.ravel(), sample_indices):    # axes를 1차원으로 펴서 하나씩
    ax.imshow(X_test[idx].squeeze(), cmap="gray")    # (28,28,1) → (28,28) 로 그려야 함
    ax.set_title(f"True: {y_true[idx]} | Pred: {y_pred[idx]}", fontsize=10)
    ax.axis("off")
plt.suptitle("Examples of Incorrect Predictions", fontsize=16)
plt.tight_layout()
plt.show()
```

> 참고: 노트북은 `ModelCheckpoint`로 최고 모델을 파일에 저장하지만, 평가는 `restore_best_weights=True`로 복원된 메모리 속 `model`로 합니다. 저장 파일로 평가하려면 `best = tf.keras.models.load_model("mnist_cnn2_best.keras")` 후 `best.evaluate(...)`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-2. [CNN] Fashion-MNIST로 확장 전체 코드 (직접 해보기 1~5 정답)

**검색 키워드:** Fashion-MNIST, fashion_mnist, 직접 해보기, MNIST와 비교, 자주 혼동되는 클래스, Shirt T-shirt Coat Pullover, class_names

**사용처:** 노트북 6장 "직접 해보기" 1~5, 시험에서 "같은 파이프라인을 Fashion-MNIST에 적용하라" → **목적:** 데이터 로딩만 `fashion_mnist`로 바꾸고 전처리, Deeper CNN 구조, 학습 설정은 그대로 둡니다.

| 직접 해보기 | 정답 위치 |
|---|---|
| 1. Fashion-MNIST를 불러오세요 | `[1]` |
| 2. MNIST와 동일한 preprocessing | `[2]` |
| 3. 구조를 바꾸지 않고 Deeper CNN 학습 | `[3]`, `[4]` |
| 4. MNIST와 Fashion-MNIST test accuracy 비교 | `[5]` |
| 5. 자주 혼동되는 clothing category | `[6]` |

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.datasets import mnist, fashion_mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']   # Fashion-MNIST 라벨 0~9

# [1] Fashion-MNIST 불러오기 (노트북 6.1 셀 그대로)
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
print('Train size:', X_train.shape[0])         # 60000
print('Test size:', X_test.shape[0])           # 10000
print(X_train.shape)                           # (60000, 28, 28)
print(X_test.shape)                            # (10000, 28, 28)
plt.imshow(X_train[0], cmap='gray'); plt.show()        # Ankle boot
plt.imshow(X_train[59999], cmap='gray'); plt.show()

# 보충: 클래스 이름과 함께 앞 10장
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i], cmap='gray')
    ax.set_title(class_names[y_train[i]])
    ax.axis('off')
plt.tight_layout(); plt.show()

# [2] MNIST와 같은 전처리: 0~1 스케일, 채널 축, 원핫
def preprocess(X_train, y_train, X_test, y_test):
    X_train = X_train.astype("float32").reshape(-1, 28, 28, 1) / 255.0   # (60000, 28, 28, 1)
    X_test = X_test.astype("float32").reshape(-1, 28, 28, 1) / 255.0     # (10000, 28, 28, 1)
    return X_train, to_categorical(y_train, 10), X_test, to_categorical(y_test, 10)

# [3] 구조를 바꾸지 않은 Deeper CNN (1-7과 같음)
def build_deeper_cnn():
    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, kernel_size=(3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
        Conv2D(64, kernel_size=(3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, kernel_size=(3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

# [4] 같은 학습 설정 (노트북 4.3, 4.4)으로 두 데이터셋 학습
def train_and_eval(loader, tag):
    K.clear_session()
    tf.keras.utils.set_random_seed(42)                    # 비교를 공정하게
    (Xtr, ytr), (Xte, yte) = loader.load_data()
    Xtr, ytr_oh, Xte, yte_oh = preprocess(Xtr, ytr, Xte, yte)
    model = build_deeper_cnn()
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f"{tag}_cnn2_best.keras", monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]
    history = model.fit(Xtr, ytr_oh, validation_split=0.25, epochs=30, batch_size=128,
                        callbacks=callbacks, verbose=1)
    test_loss, test_acc = model.evaluate(Xte, yte_oh, verbose=0)
    y_pred = np.argmax(model.predict(Xte, verbose=0), axis=1)
    return dict(model=model, history=history, loss=test_loss, acc=test_acc,
                X_test=Xte, y_true=yte, y_pred=y_pred)

res = {}
res["MNIST"] = train_and_eval(mnist, "mnist")
res["Fashion-MNIST"] = train_and_eval(fashion_mnist, "fashion")

# [5] test accuracy 비교
for name, r in res.items():
    print(f"{name:14s} Test loss: {r['loss']:.4f}  Test accuracy: {r['acc']:.4f}")
# Fashion-MNIST가 더 낮게 나오는 것이 정상 (옷 종류끼리 모양이 비슷함)

plt.figure(figsize=(6, 4))
for name, r in res.items():
    plt.plot(r["history"].history["val_loss"], label=f"{name} val_loss")
plt.xlabel("Epoch"); plt.ylabel("Validation Loss"); plt.legend(); plt.grid(); plt.show()

# [6] Fashion-MNIST에서 자주 혼동되는 클래스
r = res["Fashion-MNIST"]
cm = confusion_matrix(r["y_true"], r["y_pred"])          # 행 = 실제, 열 = 예측
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", xticks_rotation=45)
plt.show()

recall = cm.diagonal() / cm.sum(axis=1)                   # 클래스별 정답률
for name, rc in sorted(zip(class_names, recall), key=lambda t: t[1]):
    print(f"{name:12s} recall {rc:.3f}")                  # 낮은 순서 → Shirt가 보통 가장 낮음

off = cm.copy()
np.fill_diagonal(off, 0)
for idx in np.argsort(off.ravel())[::-1][:5]:
    t, p = divmod(idx, 10)
    print(f"true {class_names[t]:12s} → pred {class_names[p]:12s}: {off[t, p]}개")

# 혼동된 샘플 이미지 보기
wrong = np.where(r["y_pred"] != r["y_true"])[0]
sel = np.random.default_rng(42).choice(wrong, size=min(20, len(wrong)), replace=False)
fig, axes = plt.subplots(4, 5, figsize=(12, 10))
for ax, i in zip(axes.ravel(), sel):
    ax.imshow(r["X_test"][i].squeeze(), cmap="gray")
    ax.set_title(f"T:{class_names[r['y_true'][i]]}\nP:{class_names[r['y_pred'][i]]}", fontsize=9)
    ax.axis("off")
plt.tight_layout(); plt.show()
```

> 노트북 힌트: "Shirt, T-shirt, coat, pullover처럼 시각적으로 유사한 category는 구분하기 더 어려울 수 있습니다." 답안에는 혼동행렬 상위 쌍을 그대로 쓰면 됩니다(보통 Shirt ↔ T-shirt/top, Pullover ↔ Coat, Shirt ↔ Coat, Shirt ↔ Pullover).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-3. [CNN] 전이학습 전체 코드 (CIFAR-10, stage 1 freeze → stage 2 fine-tuning)

**검색 키워드:** 전이학습 전체 코드, EfficientNetB3 CIFAR-10, fine-tuning 전체, 미세조정, two-stage, tf.data resize

**사용처:** "사전학습 모델(EfficientNet 등)로 CIFAR-10을 분류하라", "base를 동결해 학습한 뒤 미세조정하라" → **목적:** 작은 데이터에서도 ImageNet에서 배운 feature를 재사용해 높은 정확도를 빠르게 얻습니다.
**Colab 설정:** 런타임 → 런타임 유형 변경 → **GPU (T4)**. CPU로는 매우 느립니다. 시간이 부족하면 `IMG_SIZE = 160`, `USE_SUBSET = True`, 또는 `EfficientNetB0`.

```python
# ── 셀 1: import, 설정 ─────────────────────────────── [보충]
import numpy as np                                        # [보충]
import matplotlib.pyplot as plt                           # [보충]
import tensorflow as tf                                   # [슬라이드] import tensorflow as tf
from tensorflow.keras import layers, models               # [보충]
from tensorflow.keras.datasets import cifar10             # [보충]
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint   # [보충]

tf.keras.utils.set_random_seed(42)                        # [보충] 재현성
print("TensorFlow:", tf.__version__)                      # [보충]
print("GPU:", tf.config.list_physical_devices("GPU"))     # [보충] [] 이면 GPU 런타임 아님

IMG_SIZE = 224          # [보충] 리사이즈 크기 (B3 기본은 300, 224도 동작, 작을수록 빠름)
BATCH_SIZE = 64         # [보충] GPU 메모리 부족(OOM)이면 32로
EPOCHS_STAGE1 = 5       # [보충] 헤드만 학습하는 epoch
EPOCHS_STAGE2 = 5       # [보충] 미세조정 epoch
FINE_TUNE_LAST = 30     # [보충] stage 2에서 풀어줄 base의 마지막 층 개수
USE_SUBSET = False      # [보충] True면 train 10,000장만 써서 빠르게 확인

class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]   # [보충]

# ── 셀 2: 데이터 준비 ──────────────────────────────── [보충]
(X_train, y_train), (X_test, y_test) = cifar10.load_data()   # (50000,32,32,3) uint8, (50000,1)
y_train = y_train.squeeze()                               # (50000, 1) → (50000,) 정수 라벨
y_test = y_test.squeeze()                                 # (10000,)

n_val = int(len(X_train) * 0.25)                          # 12,500 (validation_split=0.25와 같은 비율)
X_tr, y_tr = X_train[:-n_val], y_train[:-n_val]           # 앞 37,500장 = 학습
X_val, y_val = X_train[-n_val:], y_train[-n_val:]         # 뒤 12,500장 = 검증
if USE_SUBSET:
    X_tr, y_tr = X_tr[:10000], y_tr[:10000]
    X_val, y_val = X_val[:2000], y_val[:2000]
print(X_tr.shape, X_val.shape, X_test.shape)              # (37500,32,32,3) (12500,32,32,3) (10000,32,32,3)

AUTOTUNE = tf.data.AUTOTUNE

def resize(x, y):
    x = tf.cast(x, tf.float32)                            # uint8 → float32, 값은 0~255 그대로 (/255 하지 않음!)
    x = tf.image.resize(x, (IMG_SIZE, IMG_SIZE))          # (32,32,3) → (224,224,3), 배치마다 즉석 변환 (메모리 절약)
    return x, y

def make_ds(X, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))       # NumPy → Dataset (원본 32x32 그대로 보관)
    if shuffle:
        ds = ds.shuffle(10000, seed=42)                   # 학습 데이터만 섞기
    ds = ds.map(resize, num_parallel_calls=AUTOTUNE)      # 리사이즈
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)        # (B,224,224,3), (B,)

train_ds = make_ds(X_tr, y_tr, shuffle=True)
val_ds = make_ds(X_val, y_val)
test_ds = make_ds(X_test, y_test)

# ── 셀 3: 사전학습 base 불러오기 (stage 1: 동결) ─────────
base = tf.keras.applications.EfficientNetB3(              # [슬라이드]
    weights="imagenet",                                   # [슬라이드] ImageNet 사전학습 가중치 다운로드
    include_top=False,                                    # [슬라이드] 1000클래스 분류층 제거 → feature map 출력
    input_shape=(IMG_SIZE, IMG_SIZE, 3),                  # [보충] 입력 크기 고정 (슬라이드는 생략 = 아무 크기)
)
base.trainable = False # stage-1 freeze                   # [슬라이드] base 가중치 전부 동결
print("base layers:", len(base.layers), "params:", base.count_params())   # [보충]
print("base output:", base.output.shape)                  # [보충] (None, 7, 7, 1536) for 224

# ── 셀 4: 분류 헤드 붙이기 ──────────────────────────── [보충]
augment = models.Sequential([                             # [보충] 학습 때만 동작하는 증강
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.1, 0.1),
], name="augment")

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))      # [보충] (224,224,3), 0~255
x = augment(inputs)                                       # [보충]
x = base(x, training=False)                               # [보충] BN을 추론 모드로 고정 (stage 2에서도 중요)
x = layers.GlobalAveragePooling2D()(x)                    # [보충] (7,7,1536) → (1536,)
x = layers.Dropout(0.3)(x)                                # [보충]
outputs = layers.Dense(10, activation="softmax")(x)       # [보충] CIFAR-10 10클래스
model = models.Model(inputs, outputs, name="effb3_cifar10")   # [보충]
model.summary()                                           # [보충] Trainable은 Dense(1536*10+10 = 15,370)뿐

# ── 셀 5: stage 1 학습 (헤드만) ────────────────────── [보충]
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),   # 헤드는 처음부터 학습하므로 보통 lr
    loss="sparse_categorical_crossentropy",                   # 정수 라벨
    metrics=["accuracy"],
)
history1 = model.fit(
    train_ds,
    validation_data=val_ds,                               # tf.data는 validation_split 불가 → 직접 나눈 val_ds
    epochs=EPOCHS_STAGE1,
    callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
)
print("stage 1 test:", model.evaluate(test_ds, verbose=0))     # [loss, accuracy]

# ── 셀 6: stage 2 미세조정 (fine-tuning) ───────────── [보충]
base.trainable = True                                     # 일단 전부 풀고
for layer in base.layers[:-FINE_TUNE_LAST]:               # 마지막 FINE_TUNE_LAST개를 뺀 앞쪽은
    layer.trainable = False                               # 다시 동결 (일반적인 저수준 feature 보존)
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):      # BN은 계속 동결 (작은 배치 통계로 망가지는 것 방지)
        layer.trainable = False
print("trainable weights:", len(model.trainable_weights))

model.compile(                                            # trainable을 바꿨으면 반드시 다시 compile
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),   # 아주 작은 lr (사전학습 가중치를 조금만 수정)
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
start = len(history1.history["loss"])                     # stage 1에서 실제로 돈 epoch 수
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=start + EPOCHS_STAGE2,                         # 전체 epoch 번호로 이어서
    initial_epoch=start,                                  # epoch 번호가 이어지게 (학습곡선 연결)
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint("effb3_cifar10_best.keras", monitor="val_loss", save_best_only=True),
    ],
)

# ── 셀 7: 평가, 학습곡선 ────────────────────────────── [보충]
test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (tr, va, name) in zip(axes, [(loss, val_loss, "Loss"), (acc, val_acc, "Accuracy")]):
    ax.plot(tr, label="Train"); ax.plot(va, label="Validation")
    ax.axvline(start - 0.5, color="gray", ls="--", label="Start fine-tuning")   # stage 경계
    ax.set_title(name); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# 예측 몇 장 확인
x_batch, y_batch = next(iter(test_ds))                    # (64,224,224,3), (64,)
pred = np.argmax(model.predict(x_batch, verbose=0), axis=1)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(x_batch[i].numpy().astype("uint8"))         # 0~255 float → uint8로 표시
    ax.set_title(f"T:{class_names[int(y_batch[i])]}\nP:{class_names[pred[i]]}", fontsize=9)
    ax.axis("off")
plt.tight_layout(); plt.show()
```

> 실행 결과 수치는 수업 자료에 없습니다(이 예제는 수업 노트북이 아님). 정확도를 답안에 쓸 때는 직접 돌린 값을 쓰세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-4. [CIFAR-10 TensorBoard] 전체 코드: CIFAR-10 CNN + TensorBoard (L14_02 full code)

**검색 키워드:** 전체 코드, 완성본, TensorBoard 전체, CIFAR-10 CNN 전체, L14_02

**사용처:** "CIFAR-10 CNN을 학습하고 TensorBoard로 학습 과정을 보여라" → **목적:** 노트북 셀을 순서대로 합친 최종본, 하이퍼파라미터 그대로. Colab에서 마지막 셀(`%tensorboard`)은 학습이 끝난 뒤 실행합니다.

```python
# ── 셀 1: import, 시드 ───────────────────────────────────────
import datetime                                      # log 폴더 이름에 현재 시각을 붙이려고
import numpy as np                                   # 배열 계산
import matplotlib.pyplot as plt                      # 샘플 이미지 출력
import tensorflow as tf

from tensorflow.keras.datasets import cifar10        # CIFAR-10 내장 데이터셋 (약 170MB 다운로드)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, ReLU,
    MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.callbacks import (
    TensorBoard,          # 학습 로그를 log_dir에 기록
    EarlyStopping,        # val_loss 개선 없으면 중단
    ModelCheckpoint,      # 가장 좋은 모델 저장
)
from tensorflow.keras.utils import to_categorical    # 정수 라벨 → 원핫

tf.keras.utils.set_random_seed(42)                   # Python, NumPy, TF 난수 고정 (재현성)
print("TensorFlow version:", tf.__version__)

# ── 셀 2: 1. CIFAR-10 Dataset 불러오기 ──────────────────────
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]                                                    # 라벨 0~9의 이름

print("Train size:", X_train.shape[0])               # 50000
print("Test size:", X_test.shape[0])                 # 10000
print("X_train:", X_train.shape)                     # (50000, 32, 32, 3)  uint8 0~255
print("X_test:", X_test.shape)                       # (10000, 32, 32, 3)
print("y_train:", y_train.shape)                     # (50000, 1)  ← 2차원
print("y_test:", y_test.shape)                       # (10000, 1)

# ── 셀 3: 샘플 10장 (2×5) ────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(10, 4))      # 2행 5열
for i, ax in enumerate(axes.ravel()):                # 0~9번 칸
    ax.imshow(X_train[i])                            # RGB라 cmap 없이 그대로
    ax.set_title(class_names[int(y_train[i, 0])])    # y_train[i]는 [6] 형태 → [i, 0]으로 정수 꺼냄
    ax.axis("off")
plt.tight_layout()
plt.show()

# ── 셀 4: 2. Dataset Preprocessing ──────────────────────────
X_train = X_train.astype("float32") / 255.0          # 0~1
X_test = X_test.astype("float32") / 255.0

y_train = to_categorical(y_train, 10)                # (50000, 1) → (50000, 10)  y_train을 덮어씀
y_test = to_categorical(y_test, 10)                  # (10000, 1) → (10000, 10)

print("X_train:", X_train.shape)                     # (50000, 32, 32, 3)
print("y_train:", y_train.shape)                     # (50000, 10)

# ── 셀 5: 3. CNN 구성 ────────────────────────────────────────
model = Sequential([
    Input(shape=(32, 32, 3)),                        # 컬러 입력 (채널 3)

    Conv2D(32, (3, 3), padding="same", use_bias=False),   # (32, 32, 32), 3*3*3*32 = 864
    BatchNormalization(),                                 # 128
    ReLU(),
    Conv2D(32, (3, 3), padding="same", use_bias=False),   # (32, 32, 32), 3*3*32*32 = 9,216
    BatchNormalization(),                                 # 128
    ReLU(),
    MaxPooling2D((2, 2)),                                 # (16, 16, 32)
    Dropout(0.25),                                        # 블록 끝 Dropout

    Conv2D(64, (3, 3), padding="same", use_bias=False),   # (16, 16, 64), 3*3*32*64 = 18,432
    BatchNormalization(),                                 # 256
    ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False),   # (16, 16, 64), 3*3*64*64 = 36,864
    BatchNormalization(),                                 # 256
    ReLU(),
    MaxPooling2D((2, 2)),                                 # (8, 8, 64)
    Dropout(0.25),

    Flatten(),                                            # (4096,) = 8*8*64
    Dense(128, activation="relu"),                        # 4096*128+128 = 524,416
    Dropout(0.5),                                         # 분류기 쪽은 더 강한 Dropout
    Dense(10, activation="softmax")                       # 1,290
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",                 # 원핫 라벨
    metrics=["accuracy"]
)

model.summary()                                      # Total 591,850 / Trainable 591,466 (공식 계산)

# ── 셀 6: 4. TensorBoard 추가 ────────────────────────────────
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")   # 예: logs/fit/20261202-153012

tensorboard_cb = TensorBoard(
    log_dir=log_dir,                                 # 이 run의 로그 폴더 (train/, validation/ 하위 폴더 생성)
    histogram_freq=1                                 # 1 epoch마다 가중치 히스토그램 기록 (0이면 기록 안 함)
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=8,                                      # 8 epoch 동안 개선 없으면 중단
    restore_best_weights=True,                       # 최고 epoch 가중치 복원
    verbose=1
)

checkpoint = ModelCheckpoint(
    "cifar10_cnn_best.keras",                        # Keras 3 형식
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

print("TensorBoard log directory:", log_dir)

# ── 셀 7: 5. Model Training ─────────────────────────────────
history = model.fit(
    X_train,                                         # (50000, 32, 32, 3)
    y_train,                                         # (50000, 10)
    validation_split=0.25,                           # 뒤 12,500장 검증 → 37,500장 학습
    epochs=30,
    batch_size=128,                                  # 37,500/128 ≈ 293 step/epoch
    callbacks=[
        tensorboard_cb,                              # 로그 기록
        early_stopping,
        checkpoint
    ],
    verbose=1
)

# ── 셀 8: 6. Model 평가 ─────────────────────────────────────
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,                                          # 원핫 (10000, 10)
    verbose=0
)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

# ── 셀 9: 7. TensorBoard 실행 (학습이 끝난 뒤, Colab 노트북 셀에서) ──
%load_ext tensorboard
%tensorboard --logdir logs/fit
# %load_ext: Colab/Jupyter에 TensorBoard 확장 로드 (세션당 1번, 두 번째부터는 %reload_ext tensorboard)
# %tensorboard: logs/fit 아래의 모든 run을 셀 출력 창에 표시
```

> `%load_ext`, `%tensorboard`는 노트북 **매직 명령**이라 `.py` 스크립트에서는 문법 오류입니다. 일반 파이썬에서는 터미널에서 `tensorboard --logdir logs/fit` 실행 후 브라우저로 `http://localhost:6006`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-5. [LSTM 텍스트] 전체 코드 (IMDB LSTM 최종본, 한 번에 실행)

**검색 키워드:** IMDB 전체 코드, LSTM 전체 코드, 완성 코드, 복붙, full code

**사용처:** "IMDB(또는 다른 텍스트 시퀀스)를 Embedding + LSTM으로 분류하시오"
**목적:** 노트북 셀 1~8을 순서대로 합친 최종본. Colab에서 위에서 아래로 한 번 실행하면 끝까지 돕니다.

```python
# ── 셀 1: 라이브러리와 기본 설정 ─────────────────────────────────────
import numpy as np                     # 배열 계산
import matplotlib.pyplot as plt        # 학습곡선 그래프
import tensorflow as tf                # TensorFlow (Keras 포함)

from tensorflow.keras.datasets import imdb                         # IMDB 영화 리뷰 데이터 (이미 정수 ID로 변환됨)
from tensorflow.keras.preprocessing.sequence import pad_sequences  # 길이가 다른 시퀀스를 같은 길이로 맞춤
from tensorflow.keras.callbacks import EarlyStopping               # val_loss가 나빠지면 학습 중단
from tensorflow.keras.models import Sequential                     # 층을 순서대로 쌓는 모델
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense                                  # 입력, 토큰 임베딩, LSTM, 출력층
)

tf.keras.utils.set_random_seed(42)     # numpy, random, tf 시드를 한 번에 고정 (재현성)

VOCAB_SIZE = 10_000    # 가장 자주 나오는 10,000개 단어만 사용 (나머지는 OOV ID 2로 바뀜)
MAX_LEN = 200          # 리뷰 길이를 200 토큰으로 통일
EMBED_DIM = 32         # 토큰 하나를 32차원 벡터로 표현
LSTM_UNITS = 32        # LSTM hidden state 차원 (출력 차원)

# ── 셀 2: IMDB 데이터 불러오기 ───────────────────────────────────────
# num_words=VOCAB_SIZE: 빈도 상위 1만 단어만 남기고 나머지는 2(OOV)로 바꿈
# X_train: 길이가 제각각인 정수 리스트 25,000개 (numpy object 배열), y_train: (25000,) 0/1
(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

print("Train samples:", len(X_train))                 # 25000
print("Test samples:", len(X_test))                   # 25000
print("First label:", y_train[0])                     # 첫 리뷰의 라벨 (0 또는 1)
print("First review length:", len(X_train[0]))        # 첫 리뷰의 토큰 수 (리뷰마다 다름)
print("First 20 word indices:", X_train[0][:20])      # [1, 14, 22, 16, ...] 1은 시작 토큰(start_char)

# ── 셀 3: 시퀀스 길이 맞추기 (padding / truncating) ─────────────────
# padding="post": 짧은 리뷰는 '뒤'에 0을 채움 (0은 PAD, 실제 단어 아님)
# truncating="post": 200 토큰보다 긴 리뷰는 '뒤'를 잘라냄 (앞 200개만 남김)
X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)                                                     # → (25000, 200) int32

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)                                                     # → (25000, 200) int32

print("X_train:", X_train.shape)                      # (25000, 200)
print("X_test:", X_test.shape)                        # (25000, 200)

# ── 셀 4: Basic LSTM Classifier ──────────────────────────────────────
lstm_model = Sequential([
    Input(shape=(MAX_LEN,)),                              # 입력: (batch, 200) 토큰 ID
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),     # (batch, 200) → (batch, 200, 32)
                                                          # mask_zero=True: ID 0(PAD) 위치를 mask로 표시 → LSTM이 건너뜀
    LSTM(LSTM_UNITS),                                     # (batch, 200, 32) → (batch, 32) 마지막 hidden state만 출력
    Dense(1, activation="sigmoid")                        # (batch, 32) → (batch, 1) Positive일 확률 (0~1)
])

lstm_model.compile(
    optimizer="adam",                  # Adam, 기본 learning_rate=0.001
    loss="binary_crossentropy",        # 이진 분류 + sigmoid 출력 짝
    metrics=["accuracy"]               # 0.5 기준으로 맞춘 비율
)

lstm_model.summary()                   # Embedding 320,000 / LSTM 8,320 / Dense 33 → 총 328,353

# ── 셀 5: 학습 ───────────────────────────────────────────────────────
early_stopping = EarlyStopping(
    monitor="val_loss",                # 검증 손실을 감시
    patience=2,                        # 2 epoch 연속 개선이 없으면 중단
    restore_best_weights=True          # 가장 좋았던 epoch의 가중치로 되돌림
)

history_lstm = lstm_model.fit(
    X_train,
    y_train,
    validation_split=0.2,              # train의 '뒤쪽' 20%(5,000개)를 검증용으로 (섞기 전에 자름)
    epochs=10,                         # 최대 10 epoch (조기 종료로 더 일찍 끝날 수 있음)
    batch_size=128,                    # 20,000 / 128 → epoch당 157 step
    callbacks=[early_stopping],
    verbose=1
)

# ── 셀 6: Test set 평가 ─────────────────────────────────────────────
lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=0                          # 진행 막대 숨김
)                                      # [loss, accuracy] 순서로 반환

print(f"Test loss: {lstm_loss:.4f}")
print(f"Test accuracy: {lstm_acc:.4f}")

# ── 셀 7: Learning Curve ─────────────────────────────────────────────
plt.plot(history_lstm.history["loss"], label="Training Loss")        # epoch별 train loss
plt.plot(history_lstm.history["val_loss"], label="Validation Loss")  # epoch별 val loss

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# ── 셀 8: 리뷰 하나의 예측 확인 ─────────────────────────────────────
sample_id = 0                                         # 확인할 test 리뷰 번호
sample = X_test[sample_id:sample_id + 1]              # 슬라이스로 배치 차원 유지 → (1, 200)

probability = lstm_model.predict(
    sample,
    verbose=0
)[0, 0]                                               # predict 결과 (1, 1) → 스칼라

prediction = int(probability >= 0.5)                  # 0.5 이상이면 Positive(1)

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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-6. [Transformer 텍스트] 전체 코드 (L19_01 최종본, IMDB + Reuters 한 번에 실행)

**검색 키워드:** Transformer 텍스트 전체 코드, IMDB Transformer 전체 코드, Reuters Transformer 전체 코드, 복붙

**사용처:** "Transformer Encoder로 IMDB(이진)와 Reuters(46 클래스)를 분류하시오"
**목적:** 노트북 셀을 순서대로 합친 최종본. 사용자 정의 레이어 3개 + `build_classifier` 하나로 두 task를 모두 처리합니다.

```python
# ── 셀 1: 실습 환경 설정 ─────────────────────────────────────────────
import numpy as np                       # 배열 계산
import matplotlib.pyplot as plt          # 학습곡선
import tensorflow as tf                  # TensorFlow 2.16+ 에서는 Keras 3가 함께 들어옴

from tensorflow import keras             # keras.ops, keras.Input, keras.Model 등
from tensorflow.keras import layers      # Embedding, MultiHeadAttention, Dense ...
from tensorflow.keras.datasets import imdb, reuters                # 두 텍스트 데이터셋
from tensorflow.keras.preprocessing.sequence import pad_sequences  # 길이 맞추기

tf.keras.utils.set_random_seed(42)       # 재현성

VOCAB_SIZE = 10000                       # 빈도 상위 1만 단어
MAX_LEN = 200                            # 시퀀스 길이
EMBED_DIM = 32                           # 토큰 벡터 차원 d_model
NUM_HEADS = 2                            # attention head 수
FF_DIM = 64                              # FFN 은닉 차원


# ── 셀 2: Transformer Encoder 구성 (사용자 정의 레이어 3개) ─────────
class TokenAndPositionEmbedding(layers.Layer):
    """토큰 임베딩 + 학습형 위치 임베딩. 입력 (B, T) 정수 → 출력 (B, T, d), mask (B, T)"""
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.supports_masking = True     # 다음 층으로 mask를 전달할 수 있다고 표시

        # 토큰 ID → d차원 벡터. mask_zero=True: ID 0(PAD)을 mask로 표시
        self.token_embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        # 위치 0..max_len-1 → d차원 벡터 (학습되는 positional embedding)
        self.position_embedding = layers.Embedding(max_len, embed_dim)

    def call(self, inputs):
        # positions = [0, 1, 2, ..., T-1]  shape (T,)
        positions = keras.ops.arange(0, keras.ops.shape(inputs)[1], 1)
        # (B, T, d) + (T, d) → 브로드캐스팅으로 모든 샘플에 같은 위치 벡터를 더함
        return self.token_embedding(inputs) + self.position_embedding(positions)

    def compute_mask(self, inputs, mask=None):
        # PAD(0)가 아닌 위치만 True → (B, T) bool. 다음 층의 call(mask=...)로 자동 전달됨
        return keras.ops.not_equal(inputs, 0)


class TransformerEncoder(layers.Layer):
    """Post-LN Transformer Encoder block: MHSA → Add&Norm → FFN → Add&Norm. (B, T, d) → (B, T, d)"""
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.supports_masking = True     # 입력 mask를 받아 그대로 다음 층(pooling)에 넘김

        # Multi-Head Self-Attention. head당 차원 = embed_dim // num_heads = 16
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )

        # Position-wise FFN: d → ff_dim(ReLU) → d. 각 위치에 같은 Dense를 독립 적용
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])

        self.norm1 = layers.LayerNormalization()   # attention 뒤 Add & Norm
        self.norm2 = layers.LayerNormalization()   # FFN 뒤 Add & Norm
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, mask=None):
        attention_mask = None
        if mask is not None:
            # (B, T) → (B, 1, T): 모든 query 위치에서 'key가 PAD인 열'을 가림
            # MHA가 (B, T_q, T_k) = (B, 200, 200)으로 브로드캐스팅
            attention_mask = keras.ops.expand_dims(mask, axis=1)

        # self-attention: query = value = inputs (key는 생략 시 value와 같음)
        attention_output = self.attention(inputs, inputs, attention_mask=attention_mask)  # (B, T, d)
        x = self.norm1(inputs + self.dropout1(attention_output))   # residual + LayerNorm

        ffn_output = self.ffn(x)                                   # (B, T, d)
        return self.norm2(x + self.dropout2(ffn_output))           # residual + LayerNorm

    def compute_mask(self, inputs, mask=None):
        return mask                       # 시퀀스 길이가 그대로이므로 mask도 그대로 전달


class MaskedGlobalMaxPooling1D(layers.Layer):
    """시간축 최대값 풀링. PAD 위치는 -1e9로 바꿔 최대값 후보에서 제외. (B, T, d) → (B, d)"""
    def call(self, inputs, mask=None):
        if mask is not None:
            mask = keras.ops.expand_dims(mask, axis=-1)   # (B, T) → (B, T, 1) 브로드캐스팅용
            # mask가 True면 원래 값, False(PAD)면 -1e9
            inputs = keras.ops.where(mask, inputs, keras.ops.cast(-1e9, inputs.dtype))

        return keras.ops.max(inputs, axis=1)              # 시간축(axis=1) 최대 → (B, d)


# ── 셀 3: 분류 모델 만들기 (task에 따라 출력층만 다름) ──────────────
def build_classifier(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")                    # (B, 200)

    embedding_layer = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)
    x = embedding_layer(inputs)                                              # (B, 200, 32) + mask

    encoder_layer = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
    x = encoder_layer(x)                                                     # (B, 200, 32), mask 자동 전달

    pooling_layer = MaskedGlobalMaxPooling1D()
    x = pooling_layer(x)                                                     # (B, 32)

    dropout_layer = layers.Dropout(0.2)
    x = dropout_layer(x)                                                     # (B, 32)

    if num_classes == 2:
        output_layer = layers.Dense(1, activation="sigmoid")                 # 이진: (B, 1) 확률
    else:
        output_layer = layers.Dense(num_classes, activation="softmax")       # 다중: (B, C) 확률분포

    outputs = output_layer(x)

    model = keras.Model(inputs, outputs)                                     # Functional API
    return model


# ── 셀 4: IMDB 데이터 ────────────────────────────────────────────────
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding="post",                      # 뒤에 0 채움 (mask로 무시됨)
    truncating="post"                    # 긴 리뷰는 뒤를 자름
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Train:", X_train.shape, y_train.shape)   # (25000, 200) (25000,)
print("Test :", X_test.shape, y_test.shape)     # (25000, 200) (25000,)

# ── 셀 5: IMDB 모델 컴파일 ───────────────────────────────────────────
imdb_model = build_classifier(num_classes=2)    # 2 → Dense(1, sigmoid)

imdb_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",                 # sigmoid 출력과 짝
    metrics=["accuracy"]
)

imdb_model.summary()                            # 총 334,977 (계산값)

# ── 셀 6: IMDB 학습 ──────────────────────────────────────────────────
imdb_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

imdb_history = imdb_model.fit(
    X_train,
    y_train,
    validation_split=0.2,                       # 뒤 5,000개 검증
    epochs=10,
    batch_size=128,
    callbacks=[imdb_early_stopping],
    verbose=1
)

# ── 셀 7: IMDB 평가 ──────────────────────────────────────────────────
test_loss, test_acc = imdb_model.evaluate(
    X_test, y_test, verbose=0
)

print(f"IMDB Test Accuracy: {test_acc:.4f}")    # Lab4 PDF: 0.8482

# ── 셀 8: IMDB 학습곡선 ──────────────────────────────────────────────
plt.plot(imdb_history.history["loss"], label="Train")
plt.plot(imdb_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ── 셀 9: Reuters 데이터 ─────────────────────────────────────────────
(X_train_r, y_train_r), (X_test_r, y_test_r) = reuters.load_data(num_words=VOCAB_SIZE)

X_train_r = pad_sequences(
    X_train_r,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_r = pad_sequences(
    X_test_r,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

NUM_CLASSES = int(np.max(y_train_r)) + 1        # 라벨이 0~45 → 46

print("Train:", X_train_r.shape, y_train_r.shape)   # (8982, 200) (8982,)
print("Test :", X_test_r.shape, y_test_r.shape)     # (2246, 200) (2246,)
print("Classes:", NUM_CLASSES)                      # 46

# ── 셀 10: Reuters 모델 컴파일 ───────────────────────────────────────
reuters_model = build_classifier(num_classes=NUM_CLASSES)   # 46 → Dense(46, softmax)

reuters_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",     # 정수 라벨 + softmax
    metrics=["accuracy"]
)

reuters_model.summary()                         # 총 336,462 (계산값)

# ── 셀 11: Reuters 학습 ──────────────────────────────────────────────
reuters_early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

reuters_history = reuters_model.fit(
    X_train_r,
    y_train_r,
    validation_split=0.2,                       # 뒤 1,797개 검증 (train 7,185개)
    epochs=10,
    batch_size=128,
    callbacks=[reuters_early_stopping],
    verbose=1
)

# ── 셀 12: Reuters 평가 ──────────────────────────────────────────────
test_loss, test_acc = reuters_model.evaluate(
    X_test_r, y_test_r, verbose=0
)

print(f"Reuters Test Accuracy: {test_acc:.4f}") # Lab4 PDF: 0.7729

# ── 셀 13: Reuters 학습곡선 ──────────────────────────────────────────
plt.plot(reuters_history.history["loss"], label="Train")
plt.plot(reuters_history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-7. [ViT 전이학습] 전체 코드 (L19_02 fixed_v2 최종본, 한 번에 실행)

**검색 키워드:** ViT 전체 코드, ViT fine-tuning 코드, Hugging Face ViT TensorFlow 전체, 복붙

**사용처:** "사전학습 ViT를 CIFAR-10에 fine-tuning하시오"
**목적:** 노트북 셀 2개를 그대로 합친 최종본. **셀 1 설치 후 "Runtime → Restart session"을 한 번 하고 셀 2를 실행**하는 것이 안전합니다.

```python
# ── 셀 1: TensorFlow용 Hugging Face ViT 호환 버전 설치 ──────────────
# %pip: 현재 노트북 커널의 파이썬에 설치 (Colab 매직 명령)
# tensorflow 2.21.0 과 tf-keras 2.21.0은 버전을 반드시 맞춰야 함
# transformers 4.57.1: TF 모델 클래스(TFViTForImageClassification)가 남아 있는 4.x 버전
# datasets 4.x + fsspec: load_dataset("cifar10")용 (구버전 fsspec 조합의 glob 오류 방지)
%pip install -q "tensorflow==2.21.0" "tf-keras==2.21.0" "transformers==4.57.1" "datasets>=4.0,<5.0" "fsspec"

print("설치 완료. 처음 설치한 경우 import 오류가 계속되면 Runtime → Restart session 후 이 셀부터 다시 실행하세요.")
```

```python
# ── 셀 2: Pretrained ViT Fine-Tuning ─────────────────────────────────
# Hugging Face Transformers 4.x의 TensorFlow 모델이 legacy TF-Keras(Keras 2)를 사용하도록 설정
# 반드시 tensorflow를 import하기 '전에' 설정해야 효과가 있음
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf                                                     # 이제 tf.keras = tf_keras (Keras 2)
from transformers import TFViTForImageClassification, ViTImageProcessor     # TF용 ViT 분류 모델, 전처리기
from datasets import load_dataset                                           # Hugging Face 데이터셋
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow:", tf.__version__)
print("Note: TensorFlow deprecation warning from Transformers 4.x can be ignored for this lab.")

# 1. 데이터셋 로드: DatasetDict {"train": 50,000장, "test": 10,000장}, 열 "img"(PIL 32×32), "label"(0~9)
dataset = load_dataset("cifar10")

# 2. Image processor: 체크포인트가 학습될 때 쓴 전처리 설정(크기 224, mean/std 0.5)을 그대로 불러옴
checkpoint = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(checkpoint)

# 3. 전처리 함수 정의: 샘플 하나(dict) → pixel_values 추가
def transform(example):
    # images=PIL 이미지 1장 → resize 224 → /255 → (x-0.5)/0.5 → (1, 3, 224, 224) numpy
    inputs = processor(images=example["img"], return_tensors="np")
    inputs["label"] = example["label"]           # 라벨도 같이 담아 반환
    return inputs                                # map이 이 dict의 키를 새 열로 저장

# 4. 소규모 샘플 데이터 변환 (속도를 위해 일부만 사용)
train_data = dataset["train"].select(range(1000)).map(transform)   # train 앞 1,000장
val_data = dataset["test"].select(range(200)).map(transform)       # test 앞 200장을 검증용으로

# 5. TensorFlow Dataset 변환
def to_tf_dataset(data):
    # x["pixel_values"]는 (1, 3, 224, 224) → [0]으로 배치 차원 제거 → (3, 224, 224)
    pixel_values = np.stack([x["pixel_values"][0] for x in data])           # (N, 3, 224, 224) float32
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)         # (N,) 정수 라벨

    return (
        tf.data.Dataset.from_tensor_slices(
            ({"pixel_values": pixel_values}, labels)   # 입력은 모델 인자 이름과 같은 키의 dict
        )
        .shuffle(len(labels), seed=42)                 # 전체 크기 버퍼로 섞기 (epoch마다 다시 섞임)
        .batch(16)                                     # 배치 16 → (16, 3, 224, 224)
        .prefetch(tf.data.AUTOTUNE)                    # GPU가 학습하는 동안 다음 배치 준비
    )

train_tfds = to_tf_dataset(train_data)    # 63 배치
val_tfds = to_tf_dataset(val_data)        # 13 배치

# 6. Pretrained ViT 모델 로드
# ImageNet-21K의 기존 classification head와 CIFAR-10의 10-class head 크기가 다르므로
# ignore_mismatched_sizes=True로 새 classification head를 초기화합니다.
model = TFViTForImageClassification.from_pretrained(
    checkpoint,
    num_labels=10,                 # 출력 logits 10개 → classifier Dense(768 → 10)
    ignore_mismatched_sizes=True,  # 크기가 안 맞는 헤드 가중치는 버리고 새로 초기화 (백본은 그대로 사용)
    use_safetensors=False,  # TF용 tf_model.h5를 사용하여 safetensors 변환 오류 회피
)

# 7. 컴파일 및 fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),                 # 작은 lr: 사전학습 표현을 크게 망가뜨리지 않게
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),   # 정수 라벨 + logits 출력
    metrics=["accuracy"],
)

history = model.fit(
    train_tfds,                    # (dict 입력, 라벨) 배치를 내는 tf.data
    validation_data=val_tfds,
    epochs=3,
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-8. [IK Transformer] 전체 코드 (L19_03 최종본, 한 번에 실행)

**검색 키워드:** IK 전체 코드, Transformer IK 전체 코드, 역기구학 Transformer 복붙

**사용처:** "pose 시퀀스로 관절각을 예측하는 Transformer Encoder 회귀 모델을 만드시오"
**목적:** 노트북 셀 1~13을 순서대로 합친 최종본. Drive 경로가 없으면 셀 2의 URL 줄을 쓰세요.

```python
# ── 셀 1: Libraries ──────────────────────────────────────────────────
import numpy as np                                   # 배열 계산, 윈도우 생성
import pandas as pd                                  # CSV 읽기
import matplotlib.pyplot as plt                      # 그래프

from sklearn.preprocessing import StandardScaler     # 평균 0, 표준편차 1 표준화
from sklearn.metrics import mean_absolute_error      # 원래 단위 MAE

from tensorflow import keras                         # TF 2.16+ → Keras 3
from tensorflow.keras import layers

np.random.seed(42)                                   # numpy 시드
keras.utils.set_random_seed(42)                      # numpy, random, backend 시드 한 번에

# ── 셀 2: Load robot data ────────────────────────────────────────────
from google.colab import drive
drive.mount("/content/drive")                        # Google Drive 연결 (권한 팝업 허용)

csv_path = "/content/drive/MyDrive/Colab Notebooks/data/datasetIRB2400.csv"
# Drive 없이 수업 GitHub에서 바로 읽을 때 (위 두 줄 대신):
# csv_path = "https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/datasetIRB2400.csv"
df = pd.read_csv(csv_path)

print("Data shape:", df.shape)                       # (300000, 18)
df.head()

# ── 셀 3: Input and target ───────────────────────────────────────────
pose_columns = ["x", "y", "z", "yaw", "pitch", "roll"]                          # 입력: 끝단 위치 + 자세
joint_columns = ["q1_out", "q2_out", "q3_out", "q4_out", "q5_out", "q6_out"]    # 출력: 관절각 6개

X = df[pose_columns].values.astype("float32")        # (300000, 6)
Y = df[joint_columns].values.astype("float32")       # (300000, 6)

print("X:", X.shape)
print("Y:", Y.shape)

# ── 셀 4: Chronological split: 70% / 15% / 15% ───────────────────────
# 섞지 않고 순서대로 자름 (윈도우가 분할 경계를 넘지 않게)
n = len(X)                                           # 300000
train_end = int(n * 0.70)                            # 210000
val_end = int(n * 0.85)                              # 255000

X_train_raw, Y_train_raw = X[:train_end], Y[:train_end]                 # 앞 70%
X_val_raw, Y_val_raw = X[train_end:val_end], Y[train_end:val_end]       # 다음 15%
X_test_raw, Y_test_raw = X[val_end:], Y[val_end:]                       # 마지막 15%

print(len(X_train_raw), len(X_val_raw), len(X_test_raw))                # 210000 45000 45000

# ── 셀 5: Standardization: fit on training data only ────────────────
scaler_X = StandardScaler()                          # pose용 (mm와 rad의 스케일 차이 제거)
scaler_Y = StandardScaler()                          # 관절각용 (나중에 inverse_transform으로 rad 복원)

X_train = scaler_X.fit_transform(X_train_raw).astype("float32")    # train으로 평균/표준편차 학습 + 변환
Y_train = scaler_Y.fit_transform(Y_train_raw).astype("float32")

X_val = scaler_X.transform(X_val_raw).astype("float32")            # val/test는 transform만 (누수 방지)
Y_val = scaler_Y.transform(Y_val_raw).astype("float32")

X_test = scaler_X.transform(X_test_raw).astype("float32")
Y_test = scaler_Y.transform(Y_test_raw).astype("float32")

# ── 셀 6: Create pose sequences ──────────────────────────────────────
TIME_STEPS = 30                                      # 윈도우 길이

def create_sequences(X, Y, time_steps):
    Xs, Ys = [], []

    for i in range(len(X) - time_steps + 1):         # 가능한 시작 위치 전부 (stride 1)
        Xs.append(X[i:i + time_steps])               # pose i ~ i+29 → (30, 6)
        Ys.append(Y[i + time_steps - 1])             # 마지막 시점(i+29)의 관절각 → (6,)

    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32")

# 분할마다 따로 윈도우 생성 → train/test 윈도우가 겹치지 않음
X_train, Y_train = create_sequences(X_train, Y_train, TIME_STEPS)
X_val, Y_val = create_sequences(X_val, Y_val, TIME_STEPS)
X_test, Y_test = create_sequences(X_test, Y_test, TIME_STEPS)

print("Train:", X_train.shape, Y_train.shape)        # (209971, 30, 6) (209971, 6)
print("Val  :", X_val.shape, Y_val.shape)            # (44971, 30, 6) (44971, 6)
print("Test :", X_test.shape, Y_test.shape)          # (44971, 30, 6) (44971, 6)

# ── 셀 7: Sinusoidal positional encoding ─────────────────────────────
class SinusoidalPositionalEncoding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()

        positions = np.arange(max_len)[:, np.newaxis]                      # (30, 1) 위치 0..29
        div_term = np.exp(
            np.arange(0, embed_dim, 2) * (-np.log(10000.0) / embed_dim)
        )                                                                  # (32,) = 1 / 10000^(2i/d)

        pe = np.zeros((max_len, embed_dim), dtype="float32")              # (30, 64)
        pe[:, 0::2] = np.sin(positions * div_term)                         # 짝수 차원: sin
        pe[:, 1::2] = np.cos(positions * div_term)                         # 홀수 차원: cos

        self.pe = keras.ops.convert_to_tensor(pe[np.newaxis, ...])         # (1, 30, 64) 상수 (학습 X)

    def call(self, inputs):
        return inputs + self.pe                                            # (B, 30, 64) + (1, 30, 64)

# ── 셀 8: Transformer Encoder block ──────────────────────────────────
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,          # 64 // 4 = 16
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation="relu")   # FFN 1층: 64 → 128
        self.dense2 = layers.Dense(embed_dim)                    # FFN 2층: 128 → 64

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs):
        attention_output = self.attention(inputs, inputs)         # self-attention, mask 없음 (패딩이 없으므로)
        x = self.norm1(inputs + self.dropout1(attention_output))  # Add & Norm

        ffn_output = self.dense2(self.dense1(x))                  # FFN
        return self.norm2(x + self.dropout2(ffn_output))          # Add & Norm → (B, 30, 64)

# ── 셀 9: Build model ────────────────────────────────────────────────
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128

inputs = keras.Input(shape=(TIME_STEPS, 6))                       # (B, 30, 6)

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)                                      # (B, 30, 64) 연속값 → 임베딩 차원

position_layer = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)
x = position_layer(x)                                             # (B, 30, 64) 위치 정보 더함

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder1(x)                                                   # (B, 30, 64)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)
x = encoder2(x)                                                   # (B, 30, 64)

last_token_layer = layers.Lambda(lambda x: x[:, -1, :])
x = last_token_layer(x)                                           # (B, 64) 마지막 시점 표현만

dense_layer = layers.Dense(64, activation="relu")
x = dense_layer(x)                                                # (B, 64)

dropout_layer = layers.Dropout(0.1)
x = dropout_layer(x)

output_layer = layers.Dense(6)                                    # 회귀: 활성화 없음
outputs = output_layer(x)                                         # (B, 6) 표준화된 관절각

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="mse",
    metrics=["mae"]
)

model.summary()                                                   # 총 71,942 (계산값)

# ── 셀 10: Train ─────────────────────────────────────────────────────
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,                                  # 10 epoch 개선 없으면 중단
    restore_best_weights=True
)

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_val, Y_val),               # 시간 순서로 미리 나눈 val
    epochs=100,
    batch_size=64,                                # 209,971 / 64 → epoch당 3,281 step
    callbacks=[early_stopping],
    verbose=1
)

# ── 셀 11: Learning curve ────────────────────────────────────────────
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# ── 셀 12: Test prediction in original joint-angle scale ─────────────
Y_pred_scaled = model.predict(X_test, verbose=0)                  # (44971, 6) 표준화 공간

Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)                # rad 단위로 복원
Y_true = scaler_Y.inverse_transform(Y_test)

mae = mean_absolute_error(Y_true, Y_pred)                         # 6개 관절 평균
print(f"Overall MAE: {mae:.4f}")                                  # Lab4 PDF: 1.2858

mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)               # 관절별 MAE (6,)
for name, value in zip(joint_columns, mae_each):
    print(f"{name}: {value:.4f}")

# ── 셀 13: Example: q1 prediction ────────────────────────────────────
joint_index = 0                                                   # 0=q1, 5=q6

plt.plot(Y_true[:, joint_index], label="True")
plt.plot(Y_pred[:, joint_index], label="Predicted")
plt.xlabel("Test sample")
plt.ylabel(joint_columns[joint_index])
plt.legend()
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-9. [시계열 Decoder] L19_04a 전체 코드 (Direct prediction, 처음부터 끝까지)

**사용처:** "Decoder-only Transformer로 ETTh1 OT를 예측하라", "causal mask를 사용한 자기회귀 예측" 문제.
**목적:** 노트북 셀 순서 그대로, 노트북 하이퍼파라미터 그대로 한 번에 실행되는 최종본입니다.

```python
# ── 셀 1: import, 시드, GPU 설정, Drive 마운트 ──
import sys                                             # 파이썬 버전 출력용
import time                                            # 추론 시간 측정용 (time.perf_counter)
import numpy as np                                     # 배열 계산
import pandas as pd                                    # CSV 읽기
import matplotlib.pyplot as plt                        # 학습 곡선, 예측 그래프

import tensorflow as tf                                # tf.function, tf.concat 등 (자기회귀 추론에 사용)
import keras                                           # Keras 3
from keras import layers                               # Dense, Embedding, MultiHeadAttention, LayerNormalization ...

from sklearn.preprocessing import StandardScaler       # 평균 0, 표준편차 1 표준화
from sklearn.metrics import mean_squared_error, mean_absolute_error   # 평가 지표

from google.colab import drive                         # Colab에서 Google Drive 마운트

SEED = 42
keras.utils.set_random_seed(SEED)                      # Python, NumPy, TF 시드를 한 번에 고정

gpus = tf.config.list_physical_devices("GPU")          # 사용 가능한 GPU 목록
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)   # GPU 메모리를 필요한 만큼만 점진적으로 할당
    except RuntimeError:                               # 이미 GPU가 초기화된 뒤면 RuntimeError → 무시
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))             # True 이면 Keras 3 (keras.ops 사용 가능)
print("GPU:", gpus)

drive.mount('/content/drive')                          # /content/drive/MyDrive 아래로 Drive 연결

# ── 셀 2: ETTh1 데이터 불러오기 ──
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'
# Drive에 파일이 없으면 수업 GitHub에서 바로 읽기:
# DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)                            # (17420, 8): date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT

print(df.shape)                                        # (17420, 8)
print(df.head())                                       # 앞 5행 확인
print(df.isna().sum())                                 # 열별 결측치 개수 (전부 0)

ot = df[['OT']].values.astype('float32')               # 대괄호 2개 → 2차원 (17420, 1). StandardScaler는 2차원 입력 필요

# ── 셀 3: Chronological split과 Standardization ──
CONTEXT_LEN = 96                                       # look-back: 과거 96시간
PRED_LEN = 24                                          # horizon: 미래 24시간
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1                 # 119 = 과거 96 + 정답 미래 앞 23개 (decoder 입력 길이)

n = len(ot)                                            # 17420
train_end = int(n * 0.70)                              # 12194: train 끝 인덱스
val_end = int(n * 0.85)                                # 14807: val 끝 인덱스

train_raw = ot[:train_end]                             # (12194, 1) 앞 70%
val_raw = ot[train_end:val_end]                        # (2613, 1)  다음 15%
test_raw = ot[val_end:]                                # (2613, 1)  마지막 15%

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_raw)         # train 평균(약 16.29), 표준편차(약 8.35)로 fit + 변환
val_scaled = scaler.transform(val_raw)                 # train 통계로 변환만 (누수 방지)
test_scaled = scaler.transform(test_raw)

print('Train:', train_raw.shape)                       # (12194, 1)
print('Validation:', val_raw.shape)                    # (2613, 1)
print('Test:', test_raw.shape)                         # (2613, 1)

# ── 셀 4: Teacher-forcing sequence 구성 ──
def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len                 # 120: 한 샘플에 필요한 연속 길이
    X, Y = [], []

    for i in range(len(values) - total_len + 1):       # 시작점을 1칸씩 이동 (stride 1)
        window = values[i:i + total_len]               # (120, 1)
        X.append(window[:-1])                          # (119, 1): 과거 96 + 미래 앞 23 (decoder input)
        Y.append(window[context_len:])                 # (24, 1): 미래 24 (target, 입력보다 한 칸 뒤)

    return (
        np.array(X, dtype='float32'),                  # (N, 119, 1)
        np.array(Y, dtype='float32')                   # (N, 24, 1)
    )

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)   # (12075, 119, 1), (12075, 24, 1)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)         # (2494, 119, 1), (2494, 24, 1)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)      # (2494, 119, 1), (2494, 24, 1)

print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_val  :', X_val.shape)
print('y_val  :', y_val.shape)
print('X_test :', X_test.shape)
print('y_test :', y_test.shape)

# ── 셀 5: Learned Positional Embedding ──
class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(    # 위치 번호(0~max_len-1) → embed_dim 벡터 (학습되는 표)
            input_dim=max_len,                         # 위치 개수 = 119
            output_dim=embed_dim                       # 벡터 차원 = 64
        )

    def call(self, inputs):                            # inputs: (B, T, embed_dim)
        positions = keras.ops.arange(
            0, keras.ops.shape(inputs)[1], 1           # [0, 1, ..., T-1]
        )
        position_embeddings = self.position_embedding(positions)   # (T, embed_dim)
        return inputs + position_embeddings            # 브로드캐스팅 덧셈 → (B, T, embed_dim)

# ── 셀 6: Decoder-only Transformer Block (causal self-attention) ──
class DecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,                       # 4개 head
            key_dim=embed_dim // num_heads,            # head당 차원 64 // 4 = 16
            dropout=dropout                            # attention 가중치 dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')   # FFN 확장 64 → 128
        self.dense2 = layers.Dense(embed_dim)                   # FFN 축소 128 → 64

        self.norm1 = layers.LayerNormalization()       # attention 뒤 Add & Norm
        self.norm2 = layers.LayerNormalization()       # FFN 뒤 Add & Norm

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(
            inputs,                                    # query
            inputs,                                    # value (key를 안 주면 key = value)
            use_causal_mask=True,                      # 핵심: 위치 i는 0~i만 봄 (미래 차단)
            training=training
        )                                              # (B, T, 64)

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)   # residual 연결 + LayerNorm (Post-LN)
        )

        ffn_output = self.dense2(self.dense1(x))       # 위치별 FFN (B, T, 64)

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)              # residual 연결 + LayerNorm
        )

# ── 셀 7: Decoder-only model 구성 ──
EMBED_DIM = 64                                         # 토큰(시점) 벡터 차원
NUM_HEADS = 4                                          # attention head 수
FF_DIM = 128                                           # FFN 은닉 차원
DROPOUT = 0.1

inputs = keras.Input(shape=(MODEL_LEN, 1))             # (B, 119, 1)

projection_layer = layers.Dense(EMBED_DIM)             # 스칼라 1개 → 64차원 (input projection)
x = projection_layer(inputs)                           # (B, 119, 64)

position_layer = LearnedPositionalEmbedding(
    MODEL_LEN, EMBED_DIM                               # 위치 119개, 64차원
)
x = position_layer(x)                                  # (B, 119, 64) 순서 정보 추가

decoder1 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = decoder1(x)                                        # (B, 119, 64)

decoder2 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
x = decoder2(x)                                        # (B, 119, 64)

prediction_layer = layers.Dense(1)                     # 위치마다 "다음 값" 스칼라 1개
all_predictions = prediction_layer(x)                  # (B, 119, 1)

backbone = keras.Model(                                # 추론용: 119개 위치 출력을 모두 돌려주는 모델
    inputs,
    all_predictions,
    name='decoder_only_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]                      # 마지막 24개 위치(95~118)만 → 손실 계산 대상
)
forecast_outputs = forecast_layer(all_predictions)     # (B, 24, 1)

model = keras.Model(                                   # 학습용 모델 (backbone과 가중치 공유)
    inputs,
    forecast_outputs,
    name='decoder_only_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),   # Transformer라 작은 학습률
    loss='mse',                                        # 회귀 손실
    metrics=['mae']
)

model.summary()                                        # 총 파라미터 74,753개 (직접 계산, 12-34 참고)

# ── 셀 8: Teacher forcing으로 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',                                # 검증 손실 기준
    patience=10,                                       # 10 epoch 동안 개선 없으면 중단
    restore_best_weights=True                          # 가장 좋았던 epoch의 가중치로 되돌림
)

history = model.fit(
    X_train,                                           # (12075, 119, 1): 정답 미래가 들어간 decoder 입력
    y_train,                                           # (12075, 24, 1)
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    shuffle=False,                                     # 노트북 설정 그대로 (시간 순서대로 배치)
    callbacks=[early_stopping],
    verbose=1
)

# ── 셀 9: 학습 곡선 ──
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# ── 셀 10: Batched autoregressive inference ──
@tf.function(reduce_retracing=True)                    # 그래프로 컴파일 → 24번 반복이 빠름. 배치 크기가 달라도 재추적 줄임
def autoregressive_forecast_batch(past_batch):         # past_batch: (B, 96, 1) 과거만
    past_batch = tf.cast(past_batch, tf.float32)
    batch_size = tf.shape(past_batch)[0]               # 동적 배치 크기

    buffer = tf.concat(
        [
            past_batch,                                # (B, 96, 1)
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),         # (B, 23, 1): 아직 모르는 미래 칸은 0
                dtype=tf.float32
            )
        ],
        axis=1
    )                                                  # buffer: (B, 119, 1)

    predictions = []

    for step in range(PRED_LEN):                       # 24번 반복 (파이썬 for → 그래프에 펼쳐짐)
        outputs = backbone(buffer, training=False)     # (B, 119, 1) 전 위치 출력

        output_position = CONTEXT_LEN - 1 + step       # 95, 96, ..., 118: 이번에 읽을 출력 위치
        next_value = outputs[
            :,
            output_position:output_position + 1,       # 슬라이스로 축 유지 → (B, 1, 1)
            :
        ]

        predictions.append(next_value)

        if step < PRED_LEN - 1:                        # 마지막 step 뒤에는 넣을 칸이 없음
            input_position = CONTEXT_LEN + step        # 96, 97, ..., 118: 예측값을 넣을 입력 칸

            buffer = tf.concat(                        # tf 텐서는 직접 대입 불가 → 앞 + 새 값 + 뒤로 다시 이어 붙임
                [
                    buffer[:, :input_position, :],
                    next_value,
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)              # (B, 24, 1)

# ── 셀 11: Test set 평가 ──
EVAL_BATCH_SIZE = 512                                  # 한 번에 처리할 test 샘플 수

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = tf.convert_to_tensor(
        X_test[start:end, :CONTEXT_LEN, :],            # 과거 96개만 사용 (미래 정답은 쓰지 않음)
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        past_batch
    ).numpy()                                          # (b, 24, 1)

    pred_batches.append(pred_batch[..., 0])            # (b, 24)

y_pred_ar = np.concatenate(pred_batches, axis=0)       # (2494, 24)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]                             # (2494, 24, 1) → (2494, 24)

norm_mse = mean_squared_error(                         # 표준화 단위 MSE
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred_ar.reshape(-1)
)

y_test_real = scaler.inverse_transform(                # °C로 복원: (N,24) → (N·24,1) → 복원 → (N,24)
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

# ── 셀 12: Last-Value baseline ──
last_value_pred = np.repeat(
    X_test[:, CONTEXT_LEN - 1, 0][:, None],            # 위치 95 = 마지막 관측값 x(t), (N,) → (N, 1)
    PRED_LEN,
    axis=1
)                                                      # (N, 24): 같은 값을 24번 반복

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
print(f'Normalized MSE : {baseline_norm_mse:.4f}')      # 0.0573
print(f'Normalized MAE : {baseline_norm_mae:.4f}')      # 0.1748
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')      # 3.9941
print(f'MAE (°C)       : {baseline_real_mae:.4f}')      # 1.4597

# ── 셀 13: Forecast example ──
sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx, :CONTEXT_LEN]                   # (96, 1) 과거
).reshape(-1)                                          # (96,)

future_real = y_test_real[sample_idx]                  # (24,) 정답
pred_real = y_pred_real[sample_idx]                    # (24,) 예측

past_x = np.arange(-CONTEXT_LEN + 1, 1)                # -95, ..., 0
future_x = np.arange(1, PRED_LEN + 1)                  # 1, ..., 24

plt.figure(figsize=(10, 4))
plt.plot(past_x, past_real, label='Past OT')
plt.plot(future_x, future_real, label='Ground Truth')
plt.plot(future_x, pred_real, label='Decoder-only Forecast')

plt.axvline(0, linestyle='--')                         # 현재 시점 t 표시
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('Autoregressive Forecast Example')
plt.legend()
plt.grid(True)
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-10. [시계열 Decoder] L19_04b 전체 코드 (Residual prediction, 처음부터 끝까지)

**사용처:** "마지막 관측값 기준 residual을 예측하라", "Direct와 Residual을 비교하라".
**목적:** 노트북 그대로입니다. 04a와 다른 줄에는 `# [04a와 다름]` 표시를 붙였습니다.

```python
# ── 셀 1: import, 시드 ──
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from google.colab import drive

SEED = 42
np.random.seed(SEED)                                   # [04a와 다름] keras.utils.set_random_seed 대신 NumPy,
tf.random.set_seed(SEED)                               #              TF 시드를 따로 고정 (GPU 설정, 버전 출력 없음)

drive.mount('/content/drive')

# ── 셀 2: 데이터 불러오기 ──
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'
# DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)

print(df.shape)
print(df.head())
print(df.isna().sum())

ot = df[['OT']].values.astype('float32')               # (17420, 1)

# ── 셀 3: Chronological split과 Standardization (04a와 같음) ──
CONTEXT_LEN = 96
PRED_LEN = 24
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1   # 119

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

# ── 셀 4: Teacher-forcing sequence (04a와 같음, 주석만 추가됨) ──
def create_decoder_sequences(values, context_len=96, pred_len=24):
    total_len = context_len + pred_len
    X, Y = [], []

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        # Past 96 + first 23 future values
        X.append(window[:-1])                          # (119, 1)

        # Next 24 absolute future values
        Y.append(window[context_len:])                 # (24, 1) 절대값 미래 (나중에 baseline을 뺌)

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

# ── 셀 5: Residual prediction target ── [04a와 다름: 새 셀]
train_base = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]   # 위치 95 = x(t). 슬라이스라 (N, 1, 1) 모양 유지
val_base = X_val[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
test_base = X_test[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]

y_train_res = y_train - train_base                     # (N, 24, 1) − (N, 1, 1) → 브로드캐스팅 (N, 24, 1)
y_val_res = y_val - val_base                           # r(t+k) = x(t+k) − x(t)
y_test_res = y_test - test_base

print('Residual target shape:', y_train_res.shape)     # (12075, 24, 1)
print('Residual mean:', y_train_res.mean())            # 약 −0.003 (직접 계산)
print('Residual std :', y_train_res.std())             # 약 0.345 (직접 계산)

# ── 셀 6: Learned Positional Embedding (04a와 같음) ──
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

# ── 셀 7: Decoder-only Transformer Block ──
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

    def call(self, inputs):                            # [04a와 다름] training 인자 없음 (Keras 3가 학습/추론 모드를 하위 레이어에 자동 전달)
        attention_output = self.attention(
            inputs,
            inputs,
            use_causal_mask=True                       # 같은 causal mask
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

# ── 셀 8: Residual decoder-only model 구성 ──
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

inputs = keras.Input(shape=(MODEL_LEN, 1))             # (B, 119, 1) 입력은 절대값(표준화) 시계열 그대로

projection_layer = layers.Dense(EMBED_DIM)
x = projection_layer(inputs)                           # (B, 119, 64)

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

residual_layer = layers.Dense(1)                       # [04a와 다름] 이름만 다름: 출력 의미가 residual
all_residuals = residual_layer(x)                      # (B, 119, 1)

backbone = keras.Model(
    inputs,
    all_residuals,
    name='residual_decoder_backbone'
)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]
)
forecast_residuals = forecast_layer(all_residuals)     # (B, 24, 1)

model = keras.Model(
    inputs,
    forecast_residuals,
    name='residual_decoder_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='mse',
    metrics=['mae']
)

model.summary()

# ── 셀 9: 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train_res,                                       # [04a와 다름] target = residual
    validation_data=(X_val, y_val_res),                # [04a와 다름]
    epochs=100,
    batch_size=64,
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Residual MSE')                             # [04a와 다름] residual 공간의 MSE
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# ── 셀 10: Batched autoregressive residual inference ── [04a와 다름: NumPy 버전, tf.function 없음]
def autoregressive_residual_forecast_batch(
    backbone,
    past_batch,                                        # (B, 96, 1) NumPy 배열
    context_len=96,
    pred_len=24
):
    batch_size = past_batch.shape[0]

    buffer = np.zeros(
        (batch_size, context_len + pred_len - 1, 1),   # (B, 119, 1) 0으로 초기화
        dtype='float32'
    )

    buffer[:, :context_len, :] = past_batch            # 앞 96칸에 과거 복사 (NumPy는 직접 대입 가능)

    # Fixed baseline for the whole forecast horizon
    baseline = past_batch[:, -1, 0]                    # (B,) x(t): 24 step 내내 고정

    predictions = np.zeros(
        (batch_size, pred_len),                        # (B, 24)
        dtype='float32'
    )

    for step in range(pred_len):
        outputs = backbone(buffer, training=False).numpy()   # (B, 119, 1) → NumPy

        output_position = context_len - 1 + step       # 95 + step
        residual = outputs[:, output_position, 0]      # (B,) 이번 step의 r̂(t+1+step)

        next_value = baseline + residual               # 절대값 복원: x̂ = x(t) + r̂
        predictions[:, step] = next_value

        if step < pred_len - 1:
            input_position = context_len + step        # 96 + step
            buffer[:, input_position, 0] = next_value  # 다음 입력 칸에는 residual이 아니라 "절대값"을 넣음

    return predictions                                 # (B, 24) 절대값(표준화 단위)

# ── 셀 11: Test set 평가 ──
EVAL_BATCH_SIZE = 256                                  # [04a와 다름] 512 → 256

pred_batches = []

for start in range(0, len(X_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_test))

    past_batch = X_test[
        start:end,
        :CONTEXT_LEN,
        :
    ]                                                  # (b, 96, 1)

    pred_batch = autoregressive_residual_forecast_batch(
        backbone,
        past_batch,
        CONTEXT_LEN,
        PRED_LEN
    )                                                  # (b, 24)

    pred_batches.append(pred_batch)

y_pred_ar = np.concatenate(pred_batches, axis=0)       # (2494, 24)

y_test_2d = y_test[..., 0]                             # 평가는 절대값 y_test로 (residual 아님)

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

# ── 셀 12: Last-Value baseline (04a와 같음) ──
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

# ── 셀 13: Direct prediction과 비교 ── [04a와 다름: 새 셀]
previous_direct_mse = 14.2468                          # 노트북에 적힌 04a 결과값 (교안 슬라이드 값과 다름, 12-35 참고)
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

# ── 셀 14: Forecast example ──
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-11. [시계열 Enc-Dec] 전체 코드 (L19_05, 처음부터 끝까지)

**사용처:** "보조변수를 encoder에 넣은 encoder-decoder Transformer로 OT를 예측하라", "cross-attention을 사용하라".
**목적:** 노트북 순서, 하이퍼파라미터 그대로의 최종본입니다.

```python
# ── 셀 1: import, 시드, GPU, Drive ──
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

SEED = 42
keras.utils.set_random_seed(SEED)                      # Python, NumPy, TF 시드 한 번에 고정

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)   # GPU 메모리 점진 할당
    except RuntimeError:
        pass

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("keras.ops:", hasattr(keras, "ops"))
print("GPU:", gpus)
from google.colab import drive

drive.mount('/content/drive')

# ── 셀 2: 데이터 불러오기, target/보조변수 분리 ──
# Colab example:
DATA_PATH = '/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv'
# DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'   # Drive 없이

df = pd.read_csv(DATA_PATH)                            # (17420, 8)

target_column = 'OT'                                   # 예측할 변수 (decoder 쪽)
aux_columns = [
    c for c in df.columns
    if c not in ['date', target_column]                # date, OT를 뺀 나머지 = 보조변수 6개 (encoder 쪽)
]

print("Shape:", df.shape)
print("Auxiliary columns:", aux_columns)               # ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL']
print(df.head())

ot = df[[target_column]].values.astype('float32')      # (17420, 1)
aux = df[aux_columns].values.astype('float32')         # (17420, 6)

# ── 셀 3: Chronological split과 Standardization ──
CONTEXT_LEN = 96                                       # look-back
PRED_LEN = 24                                          # horizon
DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1   # 119       # decoder 입력 길이

n = len(df)
train_end = int(n * 0.70)                              # 12194
val_end = int(n * 0.85)                                # 14807

ot_train_raw = ot[:train_end]                          # (12194, 1)
ot_val_raw = ot[train_end:val_end]                     # (2613, 1)
ot_test_raw = ot[val_end:]                             # (2613, 1)

aux_train_raw = aux[:train_end]                        # (12194, 6)
aux_val_raw = aux[train_end:val_end]                   # (2613, 6)
aux_test_raw = aux[val_end:]                           # (2613, 6)

ot_scaler = StandardScaler()                           # OT 전용 (나중에 °C 복원에 사용)
aux_scaler = StandardScaler()                          # 보조변수 6열 전용 (열별로 따로 평균/표준편차)

ot_train = ot_scaler.fit_transform(ot_train_raw)       # train에만 fit
ot_val = ot_scaler.transform(ot_val_raw)
ot_test = ot_scaler.transform(ot_test_raw)

aux_train = aux_scaler.fit_transform(aux_train_raw)    # train에만 fit
aux_val = aux_scaler.transform(aux_val_raw)
aux_test = aux_scaler.transform(aux_test_raw)

print("Train:", ot_train.shape, aux_train.shape)       # (12194, 1) (12194, 6)
print("Validation:", ot_val.shape, aux_val.shape)      # (2613, 1) (2613, 6)
print("Test:", ot_test.shape, aux_test.shape)          # (2613, 1) (2613, 6)

# ── 셀 4: Encoder-Decoder sequence 구성 ──
def create_sequences(aux_values, ot_values, context_len=96, pred_len=24):
    total_len = context_len + pred_len                 # 120

    X_enc, X_dec, Y, Y_res = [], [], [], []

    for i in range(len(ot_values) - total_len + 1):    # stride 1
        ot_window = ot_values[i:i + total_len]         # (120, 1)

        # Encoder: auxiliary variables from past 96 steps only
        X_enc.append(
            aux_values[i:i + context_len]              # (96, 6) 과거 보조변수만 (미래 보조변수 X)
        )

        # Decoder: past 96 OT + first 23 future OT values
        X_dec.append(
            ot_window[:-1]                             # (119, 1) teacher forcing 입력
        )

        # Absolute future OT
        future = ot_window[context_len:]               # (24, 1)
        Y.append(future)

        # Fixed residual baseline = last observed OT
        baseline = ot_window[context_len - 1]          # (1,) x(t)
        Y_res.append(future - baseline)                # (24, 1) r(t+k) = x(t+k) − x(t)

    return (
        np.array(X_enc, dtype='float32'),              # (N, 96, 6)
        np.array(X_dec, dtype='float32'),              # (N, 119, 1)
        np.array(Y, dtype='float32'),                  # (N, 24, 1) 절대값 (평가용)
        np.array(Y_res, dtype='float32')               # (N, 24, 1) residual (학습 target)
    )

X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(
    aux_train, ot_train, CONTEXT_LEN, PRED_LEN
)                                                      # N = 12075
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(
    aux_val, ot_val, CONTEXT_LEN, PRED_LEN
)                                                      # N = 2494
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(
    aux_test, ot_test, CONTEXT_LEN, PRED_LEN
)                                                      # N = 2494

print("Encoder train:", X_enc_train.shape)             # (12075, 96, 6)
print("Decoder train:", X_dec_train.shape)             # (12075, 119, 1)
print("Target train :", y_train_res.shape)             # (12075, 24, 1)
print("Encoder val  :", X_enc_val.shape)               # (2494, 96, 6)
print("Encoder test :", X_enc_test.shape)              # (2494, 96, 6)

# ── 셀 5: Learned Positional Embedding ──
class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(
            input_dim=max_len,                         # encoder는 96, decoder는 119
            output_dim=embed_dim
        )

    def call(self, inputs):                            # (B, T, 64)
        positions = keras.ops.arange(
            0, keras.ops.shape(inputs)[1], 1
        )
        return inputs + self.position_embedding(positions)   # (B, T, 64)

# ── 셀 6: Transformer Encoder Block (마스크 없는 self-attention) ──
class EncoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,            # 16
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')   # 64 → 128
        self.dense2 = layers.Dense(embed_dim)                   # 128 → 64

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(
            inputs,                                    # query
            inputs,                                    # value (= key)
            training=training                          # 마스크 없음: 96 시점 모두 서로 봄
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)   # Add & Norm
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)              # Add & Norm
        )

# ── 셀 7: Transformer Decoder Block (causal self-attn + cross-attn + FFN) ──
class DecoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.self_attention = layers.MultiHeadAttention(   # 1) OT 과거끼리 (causal)
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.cross_attention = layers.MultiHeadAttention(  # 2) decoder → encoder 참조
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')
        self.dense2 = layers.Dense(embed_dim)

        self.norm1 = layers.LayerNormalization()       # self-attn 뒤
        self.norm2 = layers.LayerNormalization()       # cross-attn 뒤
        self.norm3 = layers.LayerNormalization()       # FFN 뒤

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.dropout3 = layers.Dropout(dropout)

    def call(self, inputs, encoder_outputs, training=None):   # inputs: (B,119,64), encoder_outputs: (B,96,64)
        self_attention_output = self.self_attention(
            inputs,
            inputs,
            use_causal_mask=True,                      # 미래 OT 차단
            training=training
        )                                              # (B, 119, 64)

        x = self.norm1(
            inputs
            + self.dropout1(self_attention_output, training=training)
        )

        cross_attention_output = self.cross_attention(
            query=x,                                   # Q: decoder 상태 (B, 119, 64)
            value=encoder_outputs,                     # V: encoder 출력 (B, 96, 64)
            key=encoder_outputs,                       # K: encoder 출력 (B, 96, 64)
            training=training                          # 마스크 없음 (encoder는 과거만 담고 있음)
        )                                              # (B, 119, 64): 길이는 query를 따름

        x = self.norm2(
            x
            + self.dropout2(cross_attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm3(
            x + self.dropout3(ffn_output, training=training)
        )                                              # (B, 119, 64)

# ── 셀 8: Encoder-Decoder Transformer 구성 ──
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

# ----- Encoder -----
encoder_inputs = keras.Input(
    shape=(CONTEXT_LEN, len(aux_columns)),             # (B, 96, 6)
    name='encoder_inputs'
)

encoder_projection = layers.Dense(EMBED_DIM)           # 6 → 64
enc = encoder_projection(encoder_inputs)               # (B, 96, 64)

encoder_position = LearnedPositionalEmbedding(
    CONTEXT_LEN, EMBED_DIM                             # 위치 96개
)
enc = encoder_position(enc)

encoder1 = EncoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
enc = encoder1(enc)                                    # (B, 96, 64)

encoder2 = EncoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
encoder_outputs = encoder2(enc)                        # (B, 96, 64) = context (K, V)

# ----- Decoder -----
decoder_inputs = keras.Input(
    shape=(DECODER_LEN, 1),                            # (B, 119, 1)
    name='decoder_inputs'
)

decoder_projection = layers.Dense(EMBED_DIM)           # 1 → 64
dec = decoder_projection(decoder_inputs)               # (B, 119, 64)

decoder_position = LearnedPositionalEmbedding(
    DECODER_LEN, EMBED_DIM                             # 위치 119개
)
dec = decoder_position(dec)

decoder1 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
dec = decoder1(dec, encoder_outputs)                   # 두 블록 모두 "마지막 encoder 출력"을 참조

decoder2 = DecoderBlock(
    EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT
)
dec = decoder2(dec, encoder_outputs)                   # (B, 119, 64)

residual_head = layers.Dense(1)
all_residuals = residual_head(dec)                     # (B, 119, 1)

forecast_layer = layers.Lambda(
    lambda x: x[:, -PRED_LEN:, :]                      # 마지막 24 위치
)
forecast_residuals = forecast_layer(all_residuals)     # (B, 24, 1)

model = keras.Model(
    [encoder_inputs, decoder_inputs],                  # 입력 2개 (리스트 순서 = fit 때 순서)
    forecast_residuals,
    name='encoder_decoder_residual_forecaster'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='mse',
    metrics=['mae']
)

model.summary()                                        # 총 181,825 파라미터 (직접 계산)

# ── 셀 9: Teacher forcing으로 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    [X_enc_train, X_dec_train],                        # [encoder 입력, decoder 입력]
    y_train_res,                                       # residual target
    validation_data=(
        [X_enc_val, X_dec_val],
        y_val_res
    ),
    epochs=100,
    batch_size=64,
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

# ── 셀 10: 빠른 inference용 encoder / decoder model 구성 ──
# Encoder model
encoder_model = keras.Model(                           # 보조변수 (B,96,6) → context (B,96,64)
    encoder_inputs,
    encoder_outputs,
    name='encoder_model'
)

# Reuse trained decoder layers with a precomputed encoder context
decoder_sequence_input = keras.Input(
    shape=(DECODER_LEN, 1),                            # (B, 119, 1) 버퍼
    name='decoder_sequence_input'
)

encoded_context_input = keras.Input(
    shape=(CONTEXT_LEN, EMBED_DIM),                    # (B, 96, 64) 미리 계산한 context
    name='encoded_context_input'
)

dec_inf = decoder_projection(decoder_sequence_input)   # 학습된 같은 레이어 객체를 재사용 → 가중치 공유
dec_inf = decoder_position(dec_inf)
dec_inf = decoder1(dec_inf, encoded_context_input)
dec_inf = decoder2(dec_inf, encoded_context_input)
residuals_inf = residual_head(dec_inf)                 # (B, 119, 1)

decoder_model = keras.Model(
    [decoder_sequence_input, encoded_context_input],
    residuals_inf,
    name='decoder_inference_model'
)

# ── 셀 11: 자기회귀 추론 함수 ──
@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch(aux_past, ot_past):  # aux_past: (B,96,6), ot_past: (B,96,1)
    aux_past = tf.cast(aux_past, tf.float32)
    ot_past = tf.cast(ot_past, tf.float32)

    # Encoder context is computed once.
    encoded_context = encoder_model(                   # 보조변수는 과거뿐이라 24 step 동안 변하지 않음 → 1번만 계산
        aux_past,
        training=False
    )                                                  # (B, 96, 64)

    batch_size = tf.shape(ot_past)[0]

    buffer = tf.concat(
        [
            ot_past,                                   # (B, 96, 1)
            tf.zeros(
                (batch_size, PRED_LEN - 1, 1),         # (B, 23, 1)
                dtype=tf.float32
            )
        ],
        axis=1
    )                                                  # (B, 119, 1)

    # Fixed residual baseline: last observed OT
    baseline = ot_past[:, -1:, 0:1]                    # (B, 1, 1) x(t)

    predictions = []

    for step in range(PRED_LEN):                       # 24번
        residual_outputs = decoder_model(
            [buffer, encoded_context],
            training=False
        )                                              # (B, 119, 1)

        output_position = CONTEXT_LEN - 1 + step       # 95 + step

        residual = residual_outputs[
            :,
            output_position:output_position + 1,
            :
        ]                                              # (B, 1, 1)

        next_value = baseline + residual               # 절대값 복원
        predictions.append(next_value)

        if step < PRED_LEN - 1:
            input_position = CONTEXT_LEN + step        # 96 + step

            buffer = tf.concat(
                [
                    buffer[:, :input_position, :],
                    next_value,                        # 절대값을 다음 입력으로
                    buffer[:, input_position + 1:, :]
                ],
                axis=1
            )

    return tf.concat(predictions, axis=1)              # (B, 24, 1)

# ── 셀 12: Test set 평가 ──
EVAL_BATCH_SIZE = 512

pred_batches = []
start_time = time.perf_counter()

for start in range(0, len(X_enc_test), EVAL_BATCH_SIZE):
    end = min(start + EVAL_BATCH_SIZE, len(X_enc_test))

    aux_batch = tf.convert_to_tensor(
        X_enc_test[start:end],                         # (b, 96, 6)
        dtype=tf.float32
    )

    ot_past_batch = tf.convert_to_tensor(
        X_dec_test[start:end, :CONTEXT_LEN, :],        # (b, 96, 1) 과거 OT만
        dtype=tf.float32
    )

    pred_batch = autoregressive_forecast_batch(
        aux_batch,
        ot_past_batch
    ).numpy()                                          # (b, 24, 1)

    pred_batches.append(pred_batch[..., 0])

y_pred = np.concatenate(pred_batches, axis=0)          # (2494, 24)

elapsed = time.perf_counter() - start_time
print(f'Autoregressive evaluation time: {elapsed:.2f} s')

y_test_2d = y_test[..., 0]                             # 절대값 정답 (2494, 24)

norm_mse = mean_squared_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)
norm_mae = mean_absolute_error(
    y_test_2d.reshape(-1),
    y_pred.reshape(-1)
)

y_test_real = ot_scaler.inverse_transform(             # OT 전용 scaler로 °C 복원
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

# ── 셀 13: Last-Value baseline ──
last_value_pred = np.repeat(
    X_dec_test[:, CONTEXT_LEN - 1, 0][:, None],        # x(t)
    PRED_LEN,
    axis=1
)                                                      # (N, 24)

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
print(f'Normalized MSE : {baseline_norm_mse:.4f}')      # 0.0573
print(f'Normalized MAE : {baseline_norm_mae:.4f}')      # 0.1748
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')      # 3.9941
print(f'MAE (°C)       : {baseline_real_mae:.4f}')      # 1.4597

# ── 셀 14: Decoder-only residual과 비교 ──
decoder_only_norm_mse = 0.1070                         # L19_04b 결과 (교안 값)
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

# ── 셀 15: Forecast example ──
sample_idx = 0

past_real = ot_scaler.inverse_transform(
    X_dec_test[sample_idx, :CONTEXT_LEN]               # (96, 1)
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-12. [시계열 Patch] FS_01 전체 코드 (Univariate Patch Transformer)

**사용처:** "OT 하나로 Patch Transformer를 만들어 24시간을 한 번에 예측하라", "patch_len 16, stride 8".
**목적:** 노트북 그대로의 최종본입니다.

```python
# ── 셀 1: import, 시드, GPU ──
import sys
from pathlib import Path                               # 경로 객체 (DATA_PATH)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from keras import layers

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

SEED = 42
keras.utils.set_random_seed(SEED)                      # Python, NumPy, TF 시드 고정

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

# ── 셀 2: ETTh1 불러오기 ──
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')
# Drive 없이: DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)

print("Data path:", DATA_PATH)
print("Shape:", df.shape)                              # (17420, 8)
print(df.head())

ot = df[['OT']].values.astype('float32')               # (17420, 1)

# ── 셀 3: Chronological split과 Standardization ──
LOOKBACK = 96                                          # 과거 96
PRED_LEN = 24                                          # 미래 24

n = len(ot)
train_end = int(n * 0.70)                              # 12194
val_end = int(n * 0.85)                                # 14807

train_raw = ot[:train_end]
val_raw = ot[train_end:val_end]
test_raw = ot[val_end:]

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_raw)         # train에만 fit
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)                    # (12194, 1)
print("Validation:", val_scaled.shape)                 # (2613, 1)
print("Test:", test_scaled.shape)                      # (2613, 1)

# ── 셀 4: Forecasting window 생성 (과거 96 → 미래 24, residual target 포함) ──
def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len                    # 120

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]               # (120, 1)
        past = window[:lookback]                       # (96, 1)
        future = window[lookback:]                     # (24, 1)
        baseline = past[-1]                            # (1,) 마지막 관측값 x(t)

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)                # (24, 1) residual

    return (
        np.array(X, dtype='float32'),                  # (N, 96, 1)
        np.array(Y, dtype='float32'),                  # (N, 24, 1)
        np.array(Y_res, dtype='float32')               # (N, 24, 1)
    )

X_train, y_train, y_train_res = create_windows(train_scaled, LOOKBACK, PRED_LEN)   # N = 12075
X_val, y_val, y_val_res = create_windows(val_scaled, LOOKBACK, PRED_LEN)           # N = 2494
X_test, y_test, y_test_res = create_windows(test_scaled, LOOKBACK, PRED_LEN)       # N = 2494

print("X_train:", X_train.shape)                       # (12075, 96, 1)
print("y_train:", y_train.shape)                       # (12075, 24, 1)
print("X_val  :", X_val.shape)                         # (2494, 96, 1)
print("X_test :", X_test.shape)                        # (2494, 96, 1)

# ── 셀 5: Overlapping patches ──
PATCH_LEN = 16                                         # patch 하나의 길이
STRIDE = 8                                             # patch 시작점 간격 (16보다 작으므로 겹침)

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1       # (96 − 16) // 8 + 1 = 11

def create_patches(X, patch_len=16, stride=8):
    patches = []

    for start in range(0, LOOKBACK - patch_len + 1, stride):   # 0, 8, ..., 80 (11개)
        patch = X[:, start:start + patch_len, 0]       # (B, 16): 채널 축 0 제거
        patches.append(patch)

    return np.stack(patches, axis=1).astype('float32') # (B, 11, 16): patch 축을 1번 축으로 쌓음

X_train_patch = create_patches(X_train, PATCH_LEN, STRIDE)   # (12075, 11, 16)
X_val_patch = create_patches(X_val, PATCH_LEN, STRIDE)       # (2494, 11, 16)
X_test_patch = create_patches(X_test, PATCH_LEN, STRIDE)     # (2494, 11, 16)

print("Number of patches:", N_PATCHES)                 # 11
print("Patched train shape:", X_train_patch.shape)     # (12075, 11, 16)
print("One sample:", X_train_patch[0].shape)           # (11, 16)

# ── 셀 6: Learned Positional Embedding (patch 위치 11개) ──
class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(
            input_dim=max_len,                         # 11
            output_dim=embed_dim                       # 64
        )

    def call(self, inputs):                            # (B, 11, 64)
        positions = keras.ops.arange(
            0, keras.ops.shape(inputs)[1], 1
        )
        return inputs + self.position_embedding(positions)

# ── 셀 7: Transformer Encoder block (마스크 없음) ──
class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,            # 16
            dropout=dropout
        )

        self.dense1 = layers.Dense(ff_dim, activation='relu')   # 64 → 128
        self.dense2 = layers.Dense(embed_dim)                   # 128 → 64

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        attention_output = self.attention(
            inputs,
            inputs,
            training=training                          # patch 11개가 서로 모두 봄 (입력이 전부 과거라 누수 없음)
        )

        x = self.norm1(
            inputs + self.dropout1(attention_output, training=training)
        )

        ffn_output = self.dense2(self.dense1(x))

        return self.norm2(
            x + self.dropout2(ffn_output, training=training)
        )

# ── 셀 8: Patch Transformer 구성 ──
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

inputs = keras.Input(shape=(N_PATCHES, PATCH_LEN))     # (B, 11, 16)

projection_layer = layers.Dense(EMBED_DIM)             # patch projection: 16 값 → 64차원 token
x = projection_layer(inputs)                           # (B, 11, 64)

position_layer = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)
x = position_layer(x)                                  # (B, 11, 64)

encoder1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder1(x)                                        # (B, 11, 64)

encoder2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
x = encoder2(x)                                        # (B, 11, 64)

flatten_layer = layers.Flatten()
x = flatten_layer(x)                                   # (B, 704) = 11 × 64

output_layer = layers.Dense(PRED_LEN)                  # 24개 residual을 한 번에 (direct multi-horizon)
outputs = output_layer(x)                              # (B, 24)

model = keras.Model(
    inputs,
    outputs,
    name='univariate_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='mse',
    metrics=['mae']
)

model.summary()                                        # 85,656 파라미터 (직접 계산)

# ── 셀 9: 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train_patch,                                     # (12075, 11, 16)
    y_train_res[..., 0],                               # (12075, 24, 1) → (12075, 24): 모델 출력 shape와 맞춤
    validation_data=(X_val_patch, y_val_res[..., 0]),
    epochs=100,
    batch_size=64,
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

# ── 셀 10: Direct multi-horizon 평가 ──
pred_res = model.predict(
    X_test_patch,
    batch_size=512,
    verbose=1
)                                                      # (2494, 24) residual

baseline = X_test[:, -1, 0][:, None]                   # (2494, 1) 마지막 관측값 x(t)
y_pred = baseline + pred_res                           # (2494, 24) 절대값 (표준화 단위)

y_test_2d = y_test[..., 0]                             # (2494, 24)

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

# ── 셀 11: Last-Value baseline ──
last_value_pred = np.repeat(
    X_test[:, -1, 0][:, None],
    PRED_LEN,
    axis=1
)                                                      # (2494, 24)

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
print(f'Normalized MSE : {baseline_norm_mse:.4f}')      # 0.0573
print(f'Normalized MAE : {baseline_norm_mae:.4f}')      # 0.1748
print(f'MSE (°C²)      : {baseline_real_mse:.4f}')      # 3.9941
print(f'MAE (°C)       : {baseline_real_mae:.4f}')      # 1.4597

# ── 셀 12: Forecast example ──
sample_idx = 0

past_real = scaler.inverse_transform(
    X_test[sample_idx]                                 # (96, 1)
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-13. [시계열 Patch] FS_02 전체 코드 (Multivariate Channel-Independent Patch Transformer)

**사용처:** "7개 채널을 모두 쓰되 채널을 독립적으로 처리하는 shared Patch Transformer", "Channel Independence".
**목적:** 노트북 그대로. FS1과 다른 줄에 `# [FS1과 다름]`을 붙였습니다.

```python
# ── 셀 1: import, 시드, GPU (FS1과 같음) ──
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

SEED = 42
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

# ── 셀 2: 데이터, 7채널 ──
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')
# DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)

CHANNELS = [                                           # [FS1과 다름] 7채널 모두 사용
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')         # (17420, 7)

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())

# ── 셀 3: Chronological split과 Standardization ──
LOOKBACK = 96
PRED_LEN = 24
NUM_CHANNELS = len(CHANNELS)                           # [FS1과 다름] 7

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]                         # (12194, 7)
val_raw = values[train_end:val_end]                    # (2613, 7)
test_raw = values[val_end:]                            # (2613, 7)

scaler = StandardScaler()                              # 7열 각각 따로 평균/표준편차

train_scaled = scaler.fit_transform(train_raw)
val_scaled = scaler.transform(val_raw)
test_scaled = scaler.transform(test_raw)

print("Train:", train_scaled.shape)
print("Validation:", val_scaled.shape)
print("Test:", test_scaled.shape)

# ── 셀 4: Multivariate forecasting window ──
def create_windows(values, lookback=96, pred_len=24):
    X, Y, Y_res = [], [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]              # (120, 7)

        past = window[:lookback]                       # (96, 7)
        future = window[lookback:]                     # (24, 7)

        # Last observed value for each channel
        baseline = past[-1]                            # (7,) 채널별 마지막 값

        X.append(past)
        Y.append(future)
        Y_res.append(future - baseline)                # (24, 7) 채널별 residual (브로드캐스팅)

    return (
        np.array(X, dtype='float32'),                  # (N, 96, 7)
        np.array(Y, dtype='float32'),                  # (N, 24, 7)
        np.array(Y_res, dtype='float32')               # (N, 24, 7)
    )

X_train, y_train, y_train_res = create_windows(
    train_scaled, LOOKBACK, PRED_LEN
)                                                      # (12075, 96, 7)
X_val, y_val, y_val_res = create_windows(
    val_scaled, LOOKBACK, PRED_LEN
)                                                      # (2494, 96, 7)
X_test, y_test, y_test_res = create_windows(
    test_scaled, LOOKBACK, PRED_LEN
)                                                      # (2494, 96, 7)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)

# ── 셀 5: Channel-independent overlapping patches ──
PATCH_LEN = 16
STRIDE = 8

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1       # 11

def create_multivariate_patches(X, patch_len=16, stride=8):   # [FS1과 다름] 채널마다 patch
    # X: [B, T, C]
    channel_patches = []

    for c in range(X.shape[2]):                        # 채널 7개 반복
        patches = []

        for start in range(0, LOOKBACK - patch_len + 1, stride):
            patch = X[:, start:start + patch_len, c]   # (B, 16)
            patches.append(patch)

        # [B, N_PATCHES, PATCH_LEN]
        patches = np.stack(patches, axis=1)            # (B, 11, 16)
        channel_patches.append(patches)

    # [B, C, N_PATCHES, PATCH_LEN]
    return np.stack(channel_patches, axis=1).astype('float32')   # (B, 7, 11, 16)

X_train_patch = create_multivariate_patches(
    X_train, PATCH_LEN, STRIDE
)                                                      # (12075, 7, 11, 16)
X_val_patch = create_multivariate_patches(
    X_val, PATCH_LEN, STRIDE
)
X_test_patch = create_multivariate_patches(
    X_test, PATCH_LEN, STRIDE
)

print("Number of patches per channel:", N_PATCHES)
print("Patched train shape:", X_train_patch.shape)

# ── 셀 6: Channel을 independent sequence로 변환 ── [FS1과 다름: 새 셀]
def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]

    # [B, C, N, P] -> [B*C, N, P]
    X_ci = X_patch.reshape(                            # 채널 축을 배치 축에 합침: 행 b*7+c = 샘플 b의 채널 c
        B * NUM_CHANNELS,
        N_PATCHES,
        PATCH_LEN
    )

    # [B, H, C] -> [B, C, H] -> [B*C, H]
    y_ci = np.transpose(                               # 먼저 채널 축을 앞으로 (X_ci와 같은 순서가 되게)
        y_res,
        (0, 2, 1)
    ).reshape(
        B * NUM_CHANNELS,
        PRED_LEN
    )

    return X_ci.astype('float32'), y_ci.astype('float32')

X_train_ci, y_train_ci = to_channel_independent_inputs(
    X_train_patch, y_train_res
)                                                      # (84525, 11, 16), (84525, 24)
X_val_ci, y_val_ci = to_channel_independent_inputs(
    X_val_patch, y_val_res
)                                                      # (17458, 11, 16), (17458, 24)
X_test_ci, y_test_ci = to_channel_independent_inputs(
    X_test_patch, y_test_res
)                                                      # (17458, 11, 16), (17458, 24)

print("Channel-independent train X:", X_train_ci.shape)
print("Channel-independent train y:", y_train_ci.shape)

# ── 셀 7: Learned Positional Embedding (FS1과 같음) ──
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

# ── 셀 8: Transformer Encoder block (FS1과 같음) ──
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

# ── 셀 9: Shared Patch Transformer (구조는 FS1과 같음) ──
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

inputs = keras.Input(
    shape=(N_PATCHES, PATCH_LEN)                       # (B·C, 11, 16): 채널 1개짜리 시퀀스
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
outputs = output_layer(x)                              # (B·C, 24)

model = keras.Model(
    inputs,
    outputs,
    name='channel_independent_patch_transformer'
)

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()

# ── 셀 10: 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,                                        # [FS1과 다름] (84525, 11, 16)
    y_train_ci,                                        # (84525, 24) 7채널 residual 모두 학습
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,
    batch_size=128,                                    # [FS1과 다름] 64 → 128 (샘플이 7배)
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'
)
plt.plot(
    history.history['val_loss'],
    label='Validation'
)

plt.xlabel('Epoch')
plt.ylabel('Residual MSE')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# ── 셀 11: OT-only 평가 ── [FS1과 다름]
pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,
    verbose=1
)                                                      # (17458, 24)

B_test = X_test.shape[0]                               # 2494

# [B*C, H] -> [B, C, H] -> [B, H, C]
pred_res = pred_res_ci.reshape(
    B_test,
    NUM_CHANNELS,
    PRED_LEN
)                                                      # (2494, 7, 24)
pred_res = np.transpose(
    pred_res,
    (0, 2, 1)
)                                                      # (2494, 24, 7)

# Reconstruct absolute predictions for all channels.
baseline = X_test[:, -1, :][:, None, :]                # (2494, 1, 7) 채널별 마지막 값
y_pred = baseline + pred_res                           # (2494, 24, 7)

# --------------------------------------------------
# Evaluate OT only
# --------------------------------------------------
OT_IDX = CHANNELS.index('OT')                          # 6

y_test_ot = y_test[:, :, OT_IDX]                       # (2494, 24)
y_pred_ot = y_pred[:, :, OT_IDX]                       # (2494, 24)

ot_norm_mse = mean_squared_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)
ot_norm_mae = mean_absolute_error(
    y_test_ot.reshape(-1),
    y_pred_ot.reshape(-1)
)

# Convert OT back to the original scale.
ot_mean = scaler.mean_[OT_IDX]                         # 7열 scaler라 inverse_transform 대신 OT 열 통계만 꺼내 씀
ot_scale = scaler.scale_[OT_IDX]

y_test_ot_real = (
    y_test_ot * ot_scale + ot_mean                     # x = z·σ + μ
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

# ── 셀 12: Further Studies 1과 비교 ──
fs1_norm_mse = 0.0507                                  # FS1 결과 (노트북에 적힌 값)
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

# ── 셀 13: OT forecast example ──
sample_idx = 0

past_ot_real = (
    X_test[sample_idx, :, OT_IDX] * ot_scale
    + ot_mean
)                                                      # (96,)

future_ot_real = y_test_ot_real[sample_idx]
pred_ot_real = y_pred_ot_real[sample_idx]

past_x = np.arange(-LOOKBACK + 1, 1)
future_x = np.arange(1, PRED_LEN + 1)

plt.figure(figsize=(10, 4))

plt.plot(
    past_x,
    past_ot_real,
    label='Past OT'
)
plt.plot(
    future_x,
    future_ot_real,
    label='Ground Truth'
)
plt.plot(
    future_x,
    pred_ot_real,
    label='Patch Transformer'
)

plt.axvline(0, linestyle='--')
plt.xlabel('Time Step')
plt.ylabel('OT (°C)')
plt.title('OT Forecast: Multivariate Shared Training')
plt.legend()
plt.grid(True)
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-14. [시계열 Patch] FS_03 전체 코드 (CI Patch Transformer + RevIN)

**사용처:** "RevIN(Reversible Instance Normalization)을 추가하라", "윈도우별 정규화 후 역변환".
**목적:** 노트북 그대로. FS2와 다른 줄에 `# [FS2와 다름]`을 붙였습니다.

```python
# ── 셀 1: import, 시드, GPU (FS2와 같음) ──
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

SEED = 42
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

# ── 셀 2: 데이터 ──
from google.colab import drive
drive.mount('/content/drive')

DATA_PATH = Path('/content/drive/MyDrive/Colab Notebooks/data/ETTh1.csv')
# DATA_PATH = 'https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv'

df = pd.read_csv(DATA_PATH)

CHANNELS = [
    'HUFL', 'HULL', 'MUFL', 'MULL',
    'LUFL', 'LULL', 'OT'
]

values = df[CHANNELS].values.astype('float32')         # (17420, 7)

print("Data path:", DATA_PATH)
print("Shape:", df.shape)
print("Channels:", CHANNELS)
print(df.head())

# ── 셀 3: Chronological split (global 정규화는 모델 입력에 쓰지 않음) ── [FS2와 다름]
LOOKBACK = 96
PRED_LEN = 24
NUM_CHANNELS = len(CHANNELS)

n = len(values)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = values[:train_end]                         # 원래 단위 그대로
val_raw = values[train_end:val_end]
test_raw = values[val_end:]

print("Train:", train_raw.shape)
print("Validation:", val_raw.shape)
print("Test:", test_raw.shape)

# This scaler is used ONLY to report normalized metrics
# comparable with FS1 and FS2.
report_scaler = StandardScaler()                       # 모델 입력이 아니라 "Normalized MSE/MAE" 보고용
report_scaler.fit(train_raw)

# ── 셀 4: Multivariate window (raw 값, residual은 RevIN 뒤에 계산) ── [FS2와 다름]
def create_windows(values, lookback=96, pred_len=24):
    X, Y = [], []
    total_len = lookback + pred_len

    for i in range(len(values) - total_len + 1):
        window = values[i:i + total_len]

        past = window[:lookback]                       # (96, 7)
        future = window[lookback:]                     # (24, 7)

        X.append(past)
        Y.append(future)

    return (
        np.array(X, dtype='float32'),
        np.array(Y, dtype='float32')
    )

X_train_raw, y_train_raw = create_windows(
    train_raw, LOOKBACK, PRED_LEN
)                                                      # (12075, 96, 7), (12075, 24, 7)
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

# ── 셀 5: RevIN: 각 input window를 개별 normalization ── [FS2와 다름: 새 셀]
REVIN_EPS = 1e-5                                       # 분모 0 방지

def apply_revin(X_raw, y_raw, eps=1e-5):
    # Statistics are computed from the input window only.
    # Shapes: [B, 1, C]
    mean = np.mean(
        X_raw,
        axis=1,                                        # 시간 축(96)으로 평균 → 샘플별, 채널별
        keepdims=True                                  # (B, 1, 7): 브로드캐스팅용으로 축 유지
    )

    var = np.var(
        X_raw,
        axis=1,
        keepdims=True
    )

    std = np.sqrt(var + eps)                           # (B, 1, 7)

    X_norm = (X_raw - mean) / std                      # 입력 윈도우 정규화
    y_norm = (y_raw - mean) / std                      # 정답도 "입력 윈도우 통계"로 정규화 (미래 통계는 쓰지 않음)

    # Residual target in the RevIN-normalized space.
    baseline_norm = X_norm[:, -1:, :]                  # (B, 1, 7) 정규화 공간의 마지막 값
    y_res_norm = y_norm - baseline_norm                # (B, 24, 7)

    return (
        X_norm.astype('float32'),
        y_norm.astype('float32'),
        y_res_norm.astype('float32'),
        mean.astype('float32'),                        # 역변환에 쓰려고 저장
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

print("RevIN input shape:", X_train.shape)             # (12075, 96, 7)
print("RevIN mean shape :", train_mean.shape)          # (12075, 1, 7)
print("RevIN std shape  :", train_std.shape)           # (12075, 1, 7)

# ── 셀 6: Channel-independent overlapping patches (FS2와 같음) ──
PATCH_LEN = 16
STRIDE = 8

N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1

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
print("Patched train shape:", X_train_patch.shape)     # (12075, 7, 11, 16)

# ── 셀 7: Channel을 independent sequence로 변환 (FS2와 같음) ──
def to_channel_independent_inputs(X_patch, y_res):
    B = X_patch.shape[0]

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

print("Channel-independent train X:", X_train_ci.shape)   # (84525, 11, 16)
print("Channel-independent train y:", y_train_ci.shape)   # (84525, 24)

# ── 셀 8: Learned Positional Embedding (같음) ──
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

# ── 셀 9: Transformer Encoder block (같음) ──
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

# ── 셀 10: Shared Patch Transformer (구조 같음, 이름만 다름) ──
EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

inputs = keras.Input(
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
        learning_rate=1e-4
    ),
    loss='mse',
    metrics=['mae']
)

model.summary()

# ── 셀 11: 학습 ──
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train_ci,
    y_train_ci,
    validation_data=(
        X_val_ci,
        y_val_ci
    ),
    epochs=100,
    batch_size=128,
    shuffle=False,
    callbacks=[early_stopping],
    verbose=1
)

plt.figure(figsize=(7, 4))

plt.plot(
    history.history['loss'],
    label='Train'
)
plt.plot(
    history.history['val_loss'],
    label='Validation'
)

plt.xlabel('Epoch')
plt.ylabel('RevIN-Normalized Residual MSE')            # [FS2와 다름] RevIN 공간의 손실
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()

# ── 셀 12: RevIN⁻¹로 forecast 복원 ── [FS2와 다름]
pred_res_ci = model.predict(
    X_test_ci,
    batch_size=512,
    verbose=1
)                                                      # (17458, 24)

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
)                                                      # (2494, 24, 7)

# Last observed value in the RevIN-normalized space.
baseline_norm = X_test[:, -1, :][:, None, :]           # (2494, 1, 7)

# Normalized absolute prediction.
y_pred_norm = baseline_norm + pred_res                 # (2494, 24, 7)

# RevIN inverse transform.
y_pred_raw = (
    y_pred_norm * test_std                             # (2494, 24, 7) × (2494, 1, 7)
    + test_mean                                        # 원래 단위로 복원
)

print("Prediction shape:", y_pred_raw.shape)           # (2494, 24, 7)

# ── 셀 13: OT-only 평가 ──
OT_IDX = CHANNELS.index('OT')

y_test_ot_raw = y_test_raw[:, :, OT_IDX]               # 원래 단위 정답 (°C)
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
) / ot_scale_global                                    # FS1/FS2와 같은 기준의 "Normalized" 값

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

# ── 셀 14: FS1 / FS2 / FS3 비교 ──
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

display(results.round(4))                              # Colab/Jupyter 전용 함수. 일반 파이썬이면 print(results.round(4))

# ── 셀 15: OT forecast example (원래 단위 그대로) ──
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
    label='Past OT'
)

plt.plot(
    future_x,
    future_ot_raw,
    label='Ground Truth'
)

plt.plot(
    future_x,
    pred_ot_raw,
    label='Patch Transformer + RevIN'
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-15. [I-JEPA] 전체 코드 (Mini I-JEPA 최종본, CIFAR-10, 사전학습 + Linear Probe)

**사용처:** "I-JEPA 사전학습 후 Linear Probe로 평가하라" 류의 문제, 실습 재현
**목적:** 노트북 셀을 순서대로 합친 최종본. 그대로 Colab에 붙여 넣으면 처음부터 끝까지 실행됩니다. (GPU 권장, `tf.function` 없이 eager로 돌기 때문에 CPU면 매우 느림)
**검색 키워드:** 전체 코드, 완성 코드, I-JEPA 전체, mini ijepa full

```python
# ── 셀 0: 환경 설정 ─────────────────────────────────────────────
import numpy as np                       # 배열 계산, 무작위 block 위치 뽑기
import matplotlib.pyplot as plt          # 마스크, 손실 곡선, probe 곡선 시각화
import tensorflow as tf                  # GradientTape, tf.gather, extract_patches
from tensorflow import keras             # keras.Model, keras.optimizers
from tensorflow.keras import layers      # Dense, MultiHeadAttention, LayerNormalization

SEED = 42                                # 재현성용 시드
tf.keras.utils.set_random_seed(SEED)     # Python random, NumPy, TF 시드를 한 번에 고정
np.random.seed(SEED)                     # NumPy 시드 (block 위치 샘플링에 사용)

IMAGE_SIZE = 32                          # CIFAR-10 이미지 한 변 = 32
PATCH_SIZE = 4                           # patch 한 변 = 4 pixel
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE     # 32 // 4 = 8 → 8×8 patch grid
NUM_PATCHES = GRID_SIZE * GRID_SIZE      # 8 * 8 = 64 개 patch token
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 4 * 4 * 3(RGB) = 48 → patch 하나를 펼친 길이

EMBED_DIM = 64                           # token 임베딩 차원 D
NUM_HEADS = 4                            # multi-head attention head 수 (head당 64/4 = 16차원)
FF_DIM = 128                             # Transformer FFN 은닉 차원
ENCODER_DEPTH = 2                        # encoder의 TransformerBlock 개수

TARGET_BLOCK = 3                         # target block 한 변 = 3 patch → 3×3 = 9 patch
EMA_MOMENTUM = 0.99                      # target encoder EMA 계수 m

SSL_TRAIN_SAMPLES = 10000                # 자기지도 사전학습에 쓸 train 이미지 수 (라벨 X)
SSL_BATCH_SIZE = 128                     # 사전학습 배치 크기
SSL_EPOCHS = 5                           # 사전학습 epoch
SSL_LR = 1e-3                            # Adam 학습률

PROBE_TRAIN_SAMPLES = 10000              # Linear Probe 학습용 이미지 수 (라벨 O)
PROBE_TEST_SAMPLES = 5000                # Linear Probe 평가용 test 이미지 수
PROBE_EPOCHS = 10                        # Linear Probe epoch

gpus = tf.config.list_physical_devices("GPU")        # 사용 가능한 GPU 목록
print("TensorFlow:", tf.__version__)                 # TF 버전 출력
print("GPU:", gpus[0].name if gpus else "CPU")       # GPU 이름, 없으면 CPU
print("Patch grid:", GRID_SIZE, "x", GRID_SIZE)      # Patch grid: 8 x 8
print("Number of patches:", NUM_PATCHES)             # Number of patches: 64

# ── 셀 1: CIFAR-10 불러오기 ───────────────────────────────────────
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
# x_train (50000, 32, 32, 3) uint8, y_train (50000, 1) uint8
# x_test  (10000, 32, 32, 3) uint8, y_test  (10000, 1) uint8

x_train = x_train.astype("float32") / 255.0   # 0~255 정수 → 0~1 실수 (Dense 입력 dtype 맞춤)
x_test = x_test.astype("float32") / 255.0     # test도 같은 방식
y_train = y_train.squeeze()                   # (50000, 1) → (50000,)  sparse 라벨
y_test = y_test.squeeze()                     # (10000, 1) → (10000,)

print(x_train.shape, y_train.shape)           # (50000, 32, 32, 3) (50000,)
print(x_test.shape, y_test.shape)             # (10000, 32, 32, 3) (10000,)

# ── 셀 2: 이미지를 patch로 나누기 ──────────────────────────────────
def patchify(images):
    # images: (B, 32, 32, 3) → 겹치지 않는 4×4 patch로 자르기
    patches = tf.image.extract_patches(
        images=images,                            # 4차원 텐서 (B, H, W, C) 필수
        sizes=[1, PATCH_SIZE, PATCH_SIZE, 1],     # 자를 창 크기 4×4
        strides=[1, PATCH_SIZE, PATCH_SIZE, 1],   # 창 이동 간격 4 → 겹침 없음
        rates=[1, 1, 1, 1],                       # dilation 없음
        padding="VALID",                          # 테두리 padding 없음
    )                                             # 결과 (B, 8, 8, 48)
    b = tf.shape(images)[0]                       # 배치 크기 (동적 shape)
    return tf.reshape(patches, [b, NUM_PATCHES, PATCH_DIM])   # (B, 64, 48) token 시퀀스

sample_patches = patchify(tf.convert_to_tensor(x_train[:4]))  # 4장으로 테스트
print("Patch tensor:", sample_patches.shape)                  # Patch tensor: (4, 64, 48)

# ── 셀 3: context / target block 인덱스 만들기 ────────────────────
def sample_block_indices(grid_size=GRID_SIZE, block_size=TARGET_BLOCK):
    max_start = grid_size - block_size                 # block 시작 위치 최대값 8 - 3 = 5
    row = np.random.randint(0, max_start + 1)          # 시작 행 0~5 중 무작위
    col = np.random.randint(0, max_start + 1)          # 시작 열 0~5 중 무작위

    target = []                                        # target patch 번호 목록
    for r in range(row, row + block_size):             # block 안의 행
        for c in range(col, col + block_size):         # block 안의 열
            target.append(r * grid_size + c)           # (행, 열) → 1차원 patch 번호 r*8 + c

    target = np.array(target, dtype=np.int32)          # (9,) int32
    target_set = set(target.tolist())                  # 빠른 포함 검사용 집합

    context = np.array(
        [i for i in range(grid_size * grid_size) if i not in target_set],   # target 아닌 patch 전부
        dtype=np.int32,
    )                                                  # (55,) int32
    return context, target                             # context 55개, target 9개

context_idx, target_idx = sample_block_indices()       # 한 번 뽑아 보기
print("Context:", len(context_idx))                    # Context: 55
print("Target :", len(target_idx))                     # Target : 9
print("Target indices:", target_idx)                   # 예: [r*8+c ...] 9개

# ── 셀 3-1: target block 시각화 (설명용) ───────────────────────────
def visualize_mask(image, target_indices):
    masked = image.copy()                              # 원본 보존용 복사 (32, 32, 3)

    for idx in target_indices:                         # target patch마다
        r, c = idx // GRID_SIZE, idx % GRID_SIZE       # patch 번호 → grid (행, 열)
        r0, r1 = r * PATCH_SIZE, (r + 1) * PATCH_SIZE  # pixel 행 범위
        c0, c1 = c * PATCH_SIZE, (c + 1) * PATCH_SIZE  # pixel 열 범위
        masked[r0:r1, c0:c1] = 0.0                     # 검게 칠함 (실제 모델 입력은 token 제거 방식)

    plt.figure(figsize=(8, 3))                         # 가로 3칸 그림

    plt.subplot(1, 3, 1)
    plt.imshow(image)                                  # 원본
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(masked)                                 # context encoder가 보는 영역
    plt.title("Context encoder")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)                                  # target encoder는 전체 이미지
    plt.title("Target encoder: full image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

_, target_example = sample_block_indices()             # target 위치만 사용
visualize_mask(x_train[0], target_example)             # 첫 train 이미지로 시각화

# ── 셀 4: Tiny Transformer Block (Post-LN) ───────────────────────
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,                       # head 4개
            key_dim=embed_dim // num_heads,            # head당 차원 64 // 4 = 16
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),   # (B, N, 64) → (B, N, 128)
            layers.Dense(embed_dim),                   # (B, N, 128) → (B, N, 64)
        ])

        self.norm1 = layers.LayerNormalization()       # attention 뒤 Add & Norm
        self.norm2 = layers.LayerNormalization()       # FFN 뒤 Add & Norm

    def call(self, x, training=False):
        a = self.attn(x, x, training=training)         # self-attention: query=x, value(=key)=x → (B, N, 64)
        x = self.norm1(x + a)                          # 잔차 연결 후 LayerNorm

        f = self.ffn(x, training=training)             # 위치별 FFN → (B, N, 64)
        return self.norm2(x + f)                       # 잔차 연결 후 LayerNorm → (B, N, 64)

# ── 셀 5: Context / Target Encoder (같은 구조) ──────────────────────
class PatchTransformerEncoder(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim, depth):
        super().__init__()

        self.projection = layers.Dense(embed_dim)      # patch 48차원 → 64차원 선형 투영

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(1, num_patches, embed_dim),         # (1, 64, 64): 64개 위치마다 64차원 벡터
            initializer="random_normal",
            trainable=True,                            # 학습형 위치 임베딩
        )

        self.blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(depth)                      # depth = 2개 쌓기
        ]

        self.final_norm = layers.LayerNormalization()  # 마지막 정규화

    def call(self, patches, indices, training=False):
        selected = tf.gather(patches, indices, axis=1) # 선택한 위치의 patch만 (B, len(indices), 48)
        x = self.projection(selected)                  # (B, n, 64)

        pos = tf.gather(
            self.position_embedding[0],                # (64, 64)
            indices,                                   # 선택한 위치 번호의 위치 임베딩만
            axis=0,
        )                                              # (n, 64)

        x = x + pos[None, :, :]                        # (1, n, 64) 브로드캐스팅 덧셈 → 위치 정보 주입

        for block in self.blocks:                      # TransformerBlock 2개 통과
            x = block(x, training=training)

        return self.final_norm(x)                      # (B, n, 64) patch별 representation

# ── 셀 6: Predictor (Q = target 위치 query, K = V = context repr) ──
class JEPAPredictor(keras.Model):
    def __init__(self, num_patches, embed_dim, num_heads, ff_dim):
        super().__init__()

        self.target_token = self.add_weight(
            name="target_query_token",
            shape=(1, 1, embed_dim),                   # 모든 target 위치가 공유하는 학습형 query 토큰 (mask token)
            initializer="random_normal",
            trainable=True,
        )

        self.target_position_embedding = self.add_weight(
            name="target_position_embedding",
            shape=(1, num_patches, embed_dim),         # (1, 64, 64): "어디를 예측할지" 알려주는 위치 임베딩
            initializer="random_normal",
            trainable=True,
        )

        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,            # 16
        )

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),   # 64 → 128
            layers.Dense(embed_dim),                   # 128 → 64
        ])

    def call(self, context_repr, target_indices, training=False):
        batch_size = tf.shape(context_repr)[0]         # B

        target_pos = tf.gather(
            self.target_position_embedding[0],         # (64, 64)
            target_indices,                            # target 9개 위치
            axis=0,
        )                                              # (9, 64)

        query = self.target_token + target_pos[None, :, :]   # (1,1,64) + (1,9,64) → (1, 9, 64)
        query = tf.repeat(query, repeats=batch_size, axis=0) # 배치만큼 복사 → (B, 9, 64)

        predicted = self.cross_attention(
            query=query,                               # Q: target 위치 query (target pixel은 모름)
            key=context_repr,                          # K: context representation (B, 55, 64)
            value=context_repr,                        # V: context representation
            training=training,
        )                                              # (B, 9, 64)

        x = self.norm1(query + predicted)              # 잔차 + LayerNorm
        return self.norm2(x + self.ffn(x, training=training))   # FFN + 잔차 + LayerNorm → (B, 9, 64)

# ── 셀 7: online / target network 초기화 ──────────────────────────
online_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)                                                      # context encoder (역전파로 학습)

target_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)                                                      # target encoder (EMA로만 갱신)

predictor = JEPAPredictor(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM
)                                                      # predictor (역전파로 학습)

all_indices = np.arange(NUM_PATCHES, dtype=np.int32)   # [0, 1, ..., 63] 전체 patch 번호

dummy_images = tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3))   # (2, 32, 32, 3) 가짜 입력
dummy_patches = patchify(dummy_images)                    # (2, 64, 48)
dummy_context, dummy_target = sample_block_indices()      # 55개, 9개

context_repr = online_encoder(dummy_patches, dummy_context)   # 한 번 호출해서 가중치 생성(build)
_ = target_encoder(dummy_patches, all_indices)                # target encoder도 build
_ = predictor(context_repr, dummy_target)                     # predictor build

target_encoder.set_weights(online_encoder.get_weights())  # 시작 시점에 target = online 복사
target_encoder.trainable = False                          # optimizer 대상에서 제외

print("Online encoder params:", online_encoder.count_params())   # 74,304 (직접 계산값, 12-49 참고)
print("Predictor params:", predictor.count_params())             # 37,632 (직접 계산값)

# ── 셀 8: latent prediction loss ─────────────────────────────────
def compute_jepa_loss(images, context_indices, target_indices, training=True):
    patches = patchify(images)                         # (B, 64, 48)

    # Context encoder: visible patches only
    context_repr = online_encoder(
        patches,
        context_indices,                               # 55개 context patch만 입력
        training=training,
    )                                                  # (B, 55, 64)

    # Target encoder: FULL image
    target_full = target_encoder(
        patches,
        all_indices,                                   # 전체 64 patch 입력
        training=False,
    )                                                  # (B, 64, 64)

    # Target 위치 representation만 선택
    target_repr = tf.gather(
        target_full,
        target_indices,                                # 9개 target 위치
        axis=1,
    )                                                  # (B, 9, 64)

    target_repr = tf.stop_gradient(target_repr)        # sg(z): 정답 쪽으로 gradient가 흐르지 않음

    # Predictor: context + target position query
    predicted_repr = predictor(
        context_repr,
        target_indices,
        training=training,
    )                                                  # (B, 9, 64)

    predicted_norm = tf.math.l2_normalize(predicted_repr, axis=-1)   # 마지막 축 길이 1로 정규화
    target_norm = tf.math.l2_normalize(target_repr, axis=-1)         # 정답도 길이 1로

    loss = tf.reduce_mean(
        tf.square(predicted_norm - target_norm)        # 원소별 제곱오차 평균 (MSE)
    )                                                  # 스칼라

    cosine = tf.reduce_mean(
        tf.reduce_sum(predicted_norm * target_norm, axis=-1)   # 단위벡터 내적 = 코사인 유사도 (B, 9)
    )                                                  # 평균 코사인 (모니터링용)

    return loss, cosine

# ── 셀 9: EMA target encoder 업데이트 ─────────────────────────────
def update_target_encoder(
    online_model,
    target_model,
    momentum=EMA_MOMENTUM,
):
    for online_w, target_w in zip(
        online_model.weights,                          # online 가중치 목록
        target_model.weights,                          # target 가중치 목록 (같은 순서, 같은 shape)
    ):
        target_w.assign(
            momentum * target_w                        # θ_target ← m·θ_target
            + (1.0 - momentum) * online_w              #            + (1 − m)·θ_online
        )

# ── 셀 10: 자기지도 데이터셋 (이미지만, 라벨 없음) ──────────────────
x_ssl = x_train[:SSL_TRAIN_SAMPLES]                    # (10000, 32, 32, 3)

ssl_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_ssl)                         # 이미지만 넣음 (라벨 X)
    .shuffle(SSL_TRAIN_SAMPLES, seed=SEED)             # 전체 섞기
    .batch(SSL_BATCH_SIZE, drop_remainder=True)        # 128장씩, 남는 16장 버림 → 78 step/epoch
    .prefetch(tf.data.AUTOTUNE)                        # 다음 배치 미리 준비
)

print("SSL images:", x_ssl.shape)                      # SSL images: (10000, 32, 32, 3)

# ── 셀 11: Mini I-JEPA 사전학습 루프 ──────────────────────────────
optimizer = keras.optimizers.Adam(learning_rate=SSL_LR)   # Adam 1e-3

ssl_loss_history = []                                  # epoch별 평균 loss
ssl_cosine_history = []                                # epoch별 평균 cosine

for epoch in range(SSL_EPOCHS):                        # 5 epoch
    losses = []
    cosines = []

    for images in ssl_dataset:                         # images: (128, 32, 32, 3)
        context_indices, target_indices = sample_block_indices()   # 배치마다 새 target block

        with tf.GradientTape() as tape:                # 순전파 기록
            loss, cosine = compute_jepa_loss(
                images,
                context_indices,
                target_indices,
                training=True,
            )

        variables = (
            online_encoder.trainable_variables         # context encoder 가중치
            + predictor.trainable_variables            # predictor 가중치 (target encoder는 제외)
        )

        gradients = tape.gradient(loss, variables)     # ∂loss/∂θ
        optimizer.apply_gradients(zip(gradients, variables))   # Adam 한 스텝

        update_target_encoder(
            online_encoder,
            target_encoder,
        )                                              # 역전파 직후 EMA로 target 갱신

        losses.append(float(loss))                     # 텐서 → 파이썬 실수
        cosines.append(float(cosine))

    mean_loss = np.mean(losses)                        # epoch 평균 loss
    mean_cosine = np.mean(cosines)                     # epoch 평균 cosine

    ssl_loss_history.append(mean_loss)
    ssl_cosine_history.append(mean_cosine)

    print(
        f"Epoch {epoch+1:02d}/{SSL_EPOCHS} | "
        f"loss={mean_loss:.5f} | "
        f"cosine={mean_cosine:.4f}"
    )

# ── 셀 12: 사전학습 결과 그래프 ────────────────────────────────────
plt.figure(figsize=(6, 4))
plt.plot(ssl_loss_history, marker="o")                 # epoch별 latent loss (내려가야 함)
plt.xlabel("Epoch")
plt.ylabel("Latent Prediction Loss")
plt.title("Mini I-JEPA Pretraining Loss")
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(ssl_cosine_history, marker="o")               # epoch별 cosine (올라가야 함)
plt.xlabel("Epoch")
plt.ylabel("Cosine Similarity")
plt.title("Predicted vs. Target Representation")
plt.grid(alpha=0.3)
plt.show()

# ── 셀 13: encoder feature 추출 (Linear Probe 입력) ────────────────
def extract_features(encoder, images, batch_size=256):
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(batch_size)   # 256장씩
    features = []

    for batch in dataset:                              # batch: (256, 32, 32, 3)
        patches = patchify(batch)                      # (256, 64, 48)

        reps = encoder(
            patches,
            all_indices,                               # 평가 때는 전체 64 patch 사용
            training=False,
        )                                              # (256, 64, 64)

        # 전체 patch representation 평균
        image_features = tf.reduce_mean(reps, axis=1)  # patch 축 평균(GAP) → (256, 64)
        features.append(image_features.numpy())

    return np.concatenate(features, axis=0)            # (N, 64)

probe_x_train = x_train[:PROBE_TRAIN_SAMPLES]          # (10000, 32, 32, 3)
probe_y_train = y_train[:PROBE_TRAIN_SAMPLES]          # (10000,)

probe_x_test = x_test[:PROBE_TEST_SAMPLES]             # (5000, 32, 32, 3)
probe_y_test = y_test[:PROBE_TEST_SAMPLES]             # (5000,)

jepa_train_features = extract_features(
    online_encoder,                                    # 사전학습된 context(online) encoder 사용
    probe_x_train,
)

jepa_test_features = extract_features(
    online_encoder,
    probe_x_test,
)

print(jepa_train_features.shape)                       # (10000, 64)
print(jepa_test_features.shape)                        # (5000, 64)

# ── 셀 14: Random encoder baseline ───────────────────────────────
random_encoder = PatchTransformerEncoder(
    NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH
)                                                      # 학습 안 한 같은 구조 encoder

_ = random_encoder(dummy_patches, all_indices)         # build

random_train_features = extract_features(
    random_encoder,
    probe_x_train,
)                                                      # (10000, 64)

random_test_features = extract_features(
    random_encoder,
    probe_x_test,
)                                                      # (5000, 64)

print(random_train_features.shape)                     # (10000, 64)

# ── 셀 15: Linear classifier 학습 함수 ────────────────────────────
def train_linear_probe(
    train_features,
    train_labels,
    test_features,
    test_labels,
):
    classifier = keras.Sequential([
        layers.Input(shape=(train_features.shape[1],)),   # (64,)
        layers.Dense(10),                                 # 선형층 하나, softmax 없음 (logits) → 650 params
    ])

    classifier.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),   # probe는 큰 학습률 1e-2
        loss=keras.losses.SparseCategoricalCrossentropy(
            from_logits=True                                   # 출력이 logits이므로 True
        ),
        metrics=["accuracy"],
    )

    history = classifier.fit(
        train_features,
        train_labels,
        validation_split=0.2,                          # 뒤쪽 20%(2000개)를 검증용
        epochs=PROBE_EPOCHS,                           # 10 epoch
        batch_size=128,
        verbose=0,                                     # 진행 출력 끔
    )

    _, test_acc = classifier.evaluate(
        test_features,
        test_labels,
        verbose=0,
    )                                                  # [loss, accuracy] 중 accuracy

    return history, test_acc

# ── 셀 16: Random vs Mini I-JEPA 비교 ────────────────────────────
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
    label="Random Encoder",
)
plt.plot(
    jepa_history.history["val_accuracy"],
    label="Mini I-JEPA Encoder",
)
plt.xlabel("Linear Probe Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Representation Quality")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

> 참고: 노트북 설명대로 짧은 교육용 사전학습(10,000장, 5 epoch)이라 **JEPA가 Random encoder를 항상 크게 이기지는 않을 수 있습니다.** 결과가 비슷하게 나와도 코드 오류가 아닙니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-16. [VLM] [Lab 1] CLIP / SigLIP 전체 코드 (zero-shot classification 최종본)

**사용처:** "사전학습 CLIP으로 zero-shot 분류", "SigLIP과 비교", "prompt 바꿔 비교"
**목적:** 노트북 셀을 순서대로 합친 최종본입니다.
**검색 키워드:** CLIP 전체 코드, SigLIP 전체 코드, zero-shot 전체, clip.load, encode_image, encode_text, logits_per_image

```python
# ── 셀 1: 패키지 설치 ─────────────────────────────────────────────
!pip install -q "git+https://github.com/openai/CLIP.git" pillow
# ↑ OpenAI CLIP 공식 repo 설치 (주의: 'pip install clip'은 전혀 다른 패키지라 안 됨)
!pip install -q -U transformers accelerate
# ↑ SigLIP은 HuggingFace transformers로 불러옴 (accelerate는 device_map 등 보조)

# ── 셀 2: 이미지 불러오기 ─────────────────────────────────────────
import torch                                   # PyTorch (CLIP, SigLIP 모두 torch 모델)
import clip                                    # OpenAI CLIP 패키지

from PIL import Image                          # 이미지 객체
import requests                                # URL 다운로드
from io import BytesIO                         # bytes → 파일 객체
from IPython.display import display            # 노트북에 이미지 출력

device = "cuda" if torch.cuda.is_available() else "cpu"   # GPU 있으면 cuda
print("Using device:", device)

# 필요하면 URL만 바꾸어 사용하세요.
image_url = "https://images.pexels.com/photos/617278/pexels-photo-617278.jpeg"

response = requests.get(image_url)             # 이미지 다운로드
response.raise_for_status()                    # 실패(403/404)면 예외

image = Image.open(
    BytesIO(response.content)                  # 받은 bytes를 파일처럼
).convert("RGB")                               # RGB 3채널로 통일

display(image)                                 # 이미지 확인

# ── 셀 3: CLIP zero-shot classification ──────────────────────────
# 1) CLIP 모델 로드
clip_model, clip_preprocess = clip.load(
    "ViT-B/32",                                # 이미지 encoder = ViT-B/32 (patch 32, 입력 224×224)
    device=device                              # cuda면 fp16 가중치, cpu면 fp32
)
# clip_preprocess: PIL → resize 224, center crop, ToTensor, CLIP 평균/표준편차 정규화 → (3, 224, 224)

clip_model.eval()                              # 추론 모드 (dropout 등 끔)

# 2) 분류 후보 (이 문장들이 곧 class)
class_names = [
    "a cat",
    "a dog",
    "a car",
    "a person",
    "a tree",
]

print("클래스 라벨:", class_names)

# 3) Text tokenization
text_tokens = clip.tokenize(
    class_names                                # 문장 5개 → BPE token id
).to(device)                                   # (5, 77) int, 77 = CLIP 최대 문맥 길이 (짧으면 0 padding)

# 4) Image / Text embedding
with torch.no_grad():                          # gradient 계산 안 함 (추론, 메모리 절약)
    image_input = (
        clip_preprocess(image)                 # (3, 224, 224)
        .unsqueeze(0)                          # 배치 축 추가 → (1, 3, 224, 224)
        .to(device)
    )

    image_features = clip_model.encode_image(
        image_input
    )                                          # (1, 512) 이미지 embedding

    text_features = clip_model.encode_text(
        text_tokens
    )                                          # (5, 512) 텍스트 embedding

    # L2 normalization
    image_features /= image_features.norm(
        dim=-1,
        keepdim=True
    )                                          # 길이 1로 → 내적 = cosine similarity

    text_features /= text_features.norm(
        dim=-1,
        keepdim=True
    )

    # cosine similarity
    logits_per_image = (
        image_features
        @ text_features.T                      # (1, 512) @ (512, 5) = (1, 5)
    )

    probs = (
        logits_per_image
        .softmax(dim=-1)                       # 후보 5개에 대해 softmax → 합 1
        .cpu()
        .numpy()[0]                            # (5,) numpy
    )

print("\n=== CLIP 분류 결과 ===")

for cls, p in sorted(
    zip(class_names, probs),                   # (라벨, 확률) 쌍
    key=lambda x: x[1],                        # 확률 기준
    reverse=True,                              # 내림차순
):
    print(
        f"{cls:15s}: {p*100:5.2f}%"
    )

# ── 셀 4: Prompt engineering 비교 ────────────────────────────────
prompt_sets = {
    "short": ["cat", "dog", "car", "person", "tree"],
    "article": ["a cat", "a dog", "a car", "a person", "a tree"],
    "photo": [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
        "a photo of a person",
        "a photo of a tree",
    ],
}

with torch.no_grad():
    for name, prompts in prompt_sets.items():  # prompt 세트마다
        text_tokens = clip.tokenize(
            prompts
        ).to(device)                           # (5, 77)

        text_features = clip_model.encode_text(
            text_tokens
        )                                      # (5, 512)

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True
        )

        logits = (
            image_features                     # 셀 3에서 만든 정규화된 이미지 embedding 재사용
            @ text_features.T
        )                                      # (1, 5)

        probs = (
            logits
            .softmax(dim=-1)
            .cpu()
            .numpy()[0]
        )

        best_idx = probs.argmax()              # 가장 높은 후보 번호

        print(
            f"{name:8s} → "
            f"{prompts[best_idx]:20s} "
            f"({probs[best_idx]*100:5.2f}%)"
        )

# ── 셀 5: SigLIP zero-shot classification ────────────────────────
from transformers import (
    AutoModel,                                 # config를 보고 SiglipModel을 자동 선택
    AutoProcessor,                             # 이미지 전처리 + 토크나이저 묶음
)

siglip_model_name = (
    "google/siglip-base-patch16-224"           # ViT-B/16, 입력 224
)

siglip_processor = (
    AutoProcessor.from_pretrained(
        siglip_model_name
    )
)

siglip_model = (
    AutoModel.from_pretrained(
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
    text=siglip_prompts,                       # 문장 5개
    images=image,                              # PIL 이미지 1장
    padding="max_length",                      # SigLIP은 학습 때 max_length(64) padding → 추론도 같게 (중요)
    return_tensors="pt",                       # torch 텐서로
).to(device)
# inputs["pixel_values"]: (1, 3, 224, 224), inputs["input_ids"]: (5, 64)

with torch.no_grad():
    outputs = siglip_model(**inputs)           # 딕셔너리 풀어서 전달

    # SigLIP은 pairwise sigmoid score 사용
    siglip_probs = (
        torch.sigmoid(
            outputs.logits_per_image           # (1, 5), logit_scale·cos + logit_bias 가 이미 적용됨
        )
        .cpu()
        .numpy()[0]                            # (5,) 각각 0~1, 합이 1일 필요 없음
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

> 참고 (원본은 그대로 두고 덧붙임): 노트북 셀 3은 cosine 값에 **바로 softmax**를 적용합니다. cosine은 대략 0.2~0.35 범위에서 차이가 작아서 확률이 20% 근처로 평평하게 나옵니다(순위는 맞음). CLIP 공식 사용법처럼 **`100.0 *`(= `clip_model.logit_scale.exp()`)를 곱하면** 뚜렷한 확률이 나옵니다. 시험에서 "확률이 뚜렷하게 나오게"라고 하면 아래 한 줄만 바꿉니다.

```python
# logits_per_image = image_features @ text_features.T            # 원본
logits_per_image = 100.0 * image_features @ text_features.T      # 공식 방식: logit scale(=100) 곱하기
# 또는 학습된 값 그대로: clip_model.logit_scale.exp() * image_features @ text_features.T
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-17. [VLM] [Lab 2] BLIP 캡션 + VQA 전체 코드 (BlipForConditionalGeneration, BlipForQuestionAnswering)

**사용처:** "BLIP으로 이미지 캡션 생성", "이미지에 질문하고 답 받기"
**목적:** 노트북 셀을 순서대로 합친 최종본입니다.
**검색 키워드:** BLIP 전체 코드, 캡션 생성, image captioning, VQA, visual question answering, generate, decode

```python
# ── 셀 1: 패키지 설치 ─────────────────────────────────────────────
!pip install -q -U transformers pillow requests matplotlib

# ── 셀 2: 라이브러리와 장치 ───────────────────────────────────────
import requests                                     # 이미지 다운로드
from PIL import Image                               # 이미지 객체
import matplotlib.pyplot as plt                     # 이미지 표시

import torch

from transformers import (
    BlipProcessor,                                  # 이미지 전처리 + BERT 토크나이저
    BlipForConditionalGeneration,                   # 캡션 생성 모델
    BlipForQuestionAnswering,                       # VQA 모델
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("PyTorch version:", torch.__version__)
print("Device:", device)

# ── 셀 3: 이미지 불러오기 ─────────────────────────────────────────
# 기본 예시 이미지
image_url = (
    "https://images.pexels.com/"
    "photos/20620196/pexels-photo-20620196.jpeg"    # 문자열 두 줄이 자동으로 이어 붙음
)

image = Image.open(
    requests.get(
        image_url,
        stream=True                                 # 스트림으로 받아 .raw 파일 객체 사용
    ).raw
).convert("RGB")

plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title("Input image")
plt.show()

# ── Part I. Image Captioning ────────────────────────────────────
# ── 셀 4: 캡션 모델 불러오기 ──────────────────────────────────────
caption_model_name = (
    "Salesforce/blip-image-captioning-base"
)

caption_processor = (
    BlipProcessor.from_pretrained(
        caption_model_name
    )
)

caption_model = (
    BlipForConditionalGeneration
    .from_pretrained(
        caption_model_name
    )
    .to(device)                                     # GPU로 이동
)

caption_model.eval()                                # 추론 모드

print(
    "Loaded captioning model:",
    caption_model_name
)

# ── 셀 5: 캡션 생성 ───────────────────────────────────────────────
inputs = caption_processor(
    images=image,                                   # 이미지만 넣음 (unconditional caption)
    return_tensors="pt"
).to(device)                                        # inputs["pixel_values"]: (1, 3, 384, 384)

with torch.no_grad():
    out = caption_model.generate(
        **inputs,
        max_new_tokens=30                           # 새로 만들 token 최대 30개
    )                                               # out: (1, L) token id

caption = caption_processor.decode(
    out[0],                                         # 첫 번째(유일한) 샘플
    skip_special_tokens=True                        # [CLS], [SEP], [PAD] 같은 특수 token 제거
)

print("Generated caption:")
print(caption)

# ── Part II. Visual Question Answering ──────────────────────────
# ── 셀 6: VQA 모델 불러오기 ───────────────────────────────────────
vqa_model_name = (
    "Salesforce/blip-vqa-base"
)

vqa_processor = (
    BlipProcessor.from_pretrained(
        vqa_model_name
    )
)

vqa_model = (
    BlipForQuestionAnswering
    .from_pretrained(
        vqa_model_name
    )
    .to(device)
)

vqa_model.eval()

print(
    "Loaded VQA model:",
    vqa_model_name
)

# ── 셀 7: 여러 질문하기 ───────────────────────────────────────────
questions = [
    "What is the person doing?",
    "How many dogs are there?",
    "What is on the beach?",
]

for question in questions:                          # 질문마다
    inputs = vqa_processor(
        images=image,                               # 같은 이미지
        text=question,                              # 질문 문장
        return_tensors="pt"
    ).to(device)                                    # pixel_values + input_ids + attention_mask

    with torch.no_grad():
        out = vqa_model.generate(
            **inputs,
            max_new_tokens=20                       # 답은 짧으므로 20개면 충분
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-18. [VLM] [Lab 3] Florence-2 전체 코드 (Caption, Object Detection, Phrase Grounding)

**사용처:** "Florence-2로 캡션/검출/grounding", "bounding box 시각화"
**목적:** 노트북 셀을 순서대로 합친 최종본입니다.
**검색 키워드:** Florence-2 전체 코드, run_florence, <CAPTION>, <OD>, <CAPTION_TO_PHRASE_GROUNDING>, post_process_generation, bounding box, Rectangle

```python
# ── 셀 1: 패키지 설치 ─────────────────────────────────────────────
!pip install -q -U transformers accelerate pillow requests matplotlib
# 현재 transformers의 Florence-2 지원 사용 (특정 구버전 고정 안 함)

# ── 셀 2: 라이브러리와 실행 환경 ──────────────────────────────────
import requests

from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.patches as patches            # bounding box 사각형 그리기

import torch
import transformers

from transformers import (
    AutoProcessor,                              # 이미지 전처리 + 토크나이저 + 후처리(post_process_generation)
    AutoModelForMultimodalLM,                   # 이미지+텍스트 → 텍스트 생성 모델 자동 선택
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

# ── 셀 3: 이미지 불러오기 ─────────────────────────────────────────
image_url = (
    "https://storage.googleapis.com/"
    "sfr-vision-language-research/"
    "BLIP/demo.jpg"                             # 해변에 사람과 개가 있는 BLIP 데모 이미지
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

# ── 셀 4: Florence-2 모델 불러오기 ────────────────────────────────
model_name = (
    "microsoft/Florence-2-base-ft"              # base(약 0.23B) + downstream task fine-tuned checkpoint
)

processor = (
    AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True,                 # repo의 사용자 정의 코드 허용
    )
)

model = (
    AutoModelForMultimodalLM
    .from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",                      # GPU 있으면 GPU에 자동 배치 (accelerate 필요)
    )
)

model.eval()

print("Loaded model:", model_name)
print("Model device:", model.device)

# ── 셀 5: Florence-2 실행 함수 ────────────────────────────────────
def run_florence(
    task_prompt,                                # "<CAPTION>", "<OD>" 등 task token
    image,                                      # PIL 이미지
    text_input=None,                            # grounding처럼 추가 텍스트가 필요한 task용
    max_new_tokens=128,
):
    if text_input is None:
        prompt = task_prompt                    # 예: "<OD>"
    else:
        prompt = (
            task_prompt
            + text_input                        # 예: "<CAPTION_TO_PHRASE_GROUNDING>dog" (공백 없이 이어 붙임)
        )

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    ).to(model.device)                          # 모델이 있는 장치로 (device_map="auto"라 model.device 사용)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                    # 결정적 생성 (항상 같은 결과)
            num_beams=3,                        # beam search 3
        )

    generated_text = (
        processor.batch_decode(
            generated_ids,
            skip_special_tokens=False,          # <loc_123> 좌표 token을 지우면 안 되므로 False (중요)
        )[0]
    )

    parsed_answer = (
        processor.post_process_generation(
            generated_text,
            task=task_prompt,                   # 어떤 task 형식으로 해석할지
            image_size=(
                image.width,                    # (가로, 세로): <loc_k>(0~999)를 pixel 좌표로 변환할 때 사용
                image.height,
            ),
        )
    )

    return (
        generated_text,                         # raw 문자열 (예: "</s><s>dog<loc_..>...</s>")
        parsed_answer,                          # dict {task_prompt: 결과}
    )

# ── Part I. Image Captioning ────────────────────────────────────
# ── 셀 6: <CAPTION> ──────────────────────────────────────────────
caption_raw, caption_result = (
    run_florence(
        "<CAPTION>",
        image,
        max_new_tokens=50,
    )
)

print("Raw model output:")
print(caption_raw)

print("\nParsed result:")
print(caption_result)                           # {'<CAPTION>': '문장'}

# ── Part II. Object Detection ───────────────────────────────────
# ── 셀 7: <OD> ───────────────────────────────────────────────────
od_raw, od_result = run_florence(
    "<OD>",
    image,
    max_new_tokens=256,                         # box 여러 개 → token이 많이 필요
)

print("Raw model output:")
print(od_raw)

print("\nParsed result:")
print(od_result)                                # {'<OD>': {'bboxes': [[x1,y1,x2,y2], ...], 'labels': [...]}}

# ── 셀 8: detection 결과 시각화 ───────────────────────────────────
fig, ax = plt.subplots(
    figsize=(8, 8)
)

ax.imshow(image)
ax.axis("off")

bboxes = od_result["<OD>"]["bboxes"]            # pixel 좌표 [x1, y1, x2, y2] (왼쪽 위, 오른쪽 아래)
labels = od_result["<OD>"]["labels"]            # 물체 이름

for bbox, label in zip(
    bboxes,
    labels,
):
    x1, y1, x2, y2 = bbox

    w = x2 - x1                                 # 폭
    h = y2 - y1                                 # 높이

    rect = patches.Rectangle(
        (x1, y1),                               # 왼쪽 위 꼭짓점
        w,
        h,
        linewidth=2,
        edgecolor="red",
        facecolor="none",                       # 안쪽은 비움
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        max(y1 - 5, 0),                         # 박스 바로 위에 라벨 (이미지 밖으로 안 나가게)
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

# ── Part III. Phrase Grounding ──────────────────────────────────
# ── 셀 9: text phrase를 이미지 위치에 연결 ─────────────────────────
phrase = "dog"

ground_raw, ground_result = (
    run_florence(
        "<CAPTION_TO_PHRASE_GROUNDING>",
        image,
        text_input=phrase,                      # 찾을 문구
        max_new_tokens=128,
    )
)

print("Phrase:", phrase)

print("\nRaw model output:")
print(ground_raw)

print("\nParsed result:")
print(ground_result)                            # {'<CAPTION_TO_PHRASE_GROUNDING>': {'bboxes': [...], 'labels': [...]}}

# ── 셀 10: grounding 결과 시각화 ──────────────────────────────────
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

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-19. [VAE] 전체 코드 (VAE MNIST 완성본, 한 번에 실행)

**검색 키워드:** VAE 전체 코드, VAE 완성 코드, VAE full code, 복붙, MNIST VAE

**사용처:** 시험에서 "VAE를 구현하고 학습, 복원, 생성 결과를 보여라"가 나오면 이 블록 하나를 그대로 붙여 넣습니다.
**목적:** 노트북의 모든 코드 셀(0절~14절)을 순서대로 합친 최종본입니다. Colab에서 위에서 아래로 한 번에 돌아갑니다. CPU로도 되지만 GPU 런타임이면 빠릅니다.

```python
# ── 셀 1: import와 설정 (노트북 0절) ─────────────────────────────
import numpy as np                       # 배열 계산, 랜덤 z 생성
import matplotlib.pyplot as plt          # 이미지, 산점도, 학습곡선 그리기

import tensorflow as tf                  # GradientTape, tf.random, tf.reduce_* 사용
from tensorflow import keras             # keras.Model, keras.Input, keras.datasets ...
from tensorflow.keras import layers      # Dense, Flatten, Reshape, Layer ...

SEED = 42                                # 재현성용 시드
LATENT_DIM = 2                           # latent 차원. 2로 두어야 2D 산점도, grid 그림을 바로 그릴 수 있음
BATCH_SIZE = 128                         # 미니배치 크기 → 60000/128 = 469 step/epoch
EPOCHS = 15                              # 학습 epoch 수

tf.keras.utils.set_random_seed(SEED)     # python random, numpy, tensorflow 시드를 한 번에 고정
np.random.seed(SEED)                     # numpy 시드를 한 번 더 명시적으로 고정

gpus = tf.config.list_physical_devices("GPU")                    # 사용 가능한 GPU 목록
print("TensorFlow:", tf.__version__)                             # 버전 출력 (2.16 이상이면 Keras 3)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")   # GPU 이름 또는 CPU 사용 안내

# ── 셀 2: MNIST 불러오기와 전처리 (노트북 1절) ────────────────────
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()   # x: (60000,28,28) uint8, y: (60000,)

x_train = x_train.astype("float32") / 255.0   # 0~255 → 0~1 (decoder sigmoid 출력, BCE 손실과 범위를 맞춤)
x_test = x_test.astype("float32") / 255.0     # 테스트도 같은 방식으로 스케일

# Channel dimension 추가: (28, 28) → (28, 28, 1)
x_train = np.expand_dims(x_train, axis=-1)    # (60000, 28, 28) → (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, axis=-1)      # (10000, 28, 28) → (10000, 28, 28, 1)

print("x_train:", x_train.shape)                                 # (60000, 28, 28, 1)
print("x_test :", x_test.shape)                                  # (10000, 28, 28, 1)
print("Pixel range:", x_train.min(), "~", x_train.max())         # 0.0 ~ 1.0

# ── 셀 3: 학습 이미지 10장 미리보기 ───────────────────────────────
plt.figure(figsize=(10, 2))                   # 가로로 긴 그림
for i in range(10):
    plt.subplot(1, 10, i + 1)                 # 1행 10열 중 i+1번째 칸
    plt.imshow(x_train[i].squeeze(), cmap="gray")   # (28,28,1) → squeeze → (28,28) 흑백 표시
    plt.title(str(y_train[i]))                # 정답 숫자를 제목으로
    plt.axis("off")                           # 축 눈금 숨김
plt.tight_layout()
plt.show()

# ── 셀 4: Sampling 레이어 = reparameterization trick (노트북 3절) ──
class Sampling(layers.Layer):                 # 학습 가중치가 없는 사용자 정의 레이어
    def call(self, inputs):
        z_mean, z_log_var = inputs            # 둘 다 (batch, LATENT_DIM)
        epsilon = tf.random.normal(shape=tf.shape(z_mean))   # ε ~ N(0, I), z_mean과 같은 shape
        z = z_mean + tf.exp(0.5 * z_log_var) * epsilon      # z = μ + σ ⊙ ε,  σ = exp(½ log σ²)
        return z                              # (batch, LATENT_DIM)

# 간단한 숫자 예제: 같은 μ, σ라도 ε이 달라 매번 다른 z가 나옴
z_mean_demo = tf.constant([[1.0, -1.0]])      # μ = (1, -1), shape (1, 2)
z_log_var_demo = tf.constant([[0.0, 0.0]])    # log σ² = 0 → σ = 1
sampling_layer = Sampling()                   # 레이어 객체 생성
for _ in range(3):
    z_demo = sampling_layer([z_mean_demo, z_log_var_demo])   # 3번 호출 → 3개의 서로 다른 z
    print(z_demo.numpy())                     # 대략 (1, -1) 주변 값 (σ=1이라 흩어짐)

# ── 셀 5: Encoder (노트북 4절) ───────────────────────────────────
encoder_inputs = keras.Input(shape=(28, 28, 1), name="encoder_input")   # (None, 28, 28, 1)
x = layers.Flatten()(encoder_inputs)                                     # (None, 784)
x = layers.Dense(256, activation="relu")(x)                              # (None, 256)
x = layers.Dense(128, activation="relu")(x)                              # (None, 128)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)                      # μ(x): (None, 2), 활성화 없음(실수 전체)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)                # log σ²(x): (None, 2), 활성화 없음(음수 가능)
z = Sampling()([z_mean, z_log_var])                                      # z: (None, 2)
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")   # 출력 3개를 리스트로
encoder.summary()                                                        # 총 파라미터 234,372 (12-59 표)

# ── 셀 6: Decoder (노트북 5절) ───────────────────────────────────
latent_inputs = keras.Input(shape=(LATENT_DIM,), name="z_sampling")      # (None, 2)
x = layers.Dense(128, activation="relu")(latent_inputs)                  # (None, 128)
x = layers.Dense(256, activation="relu")(x)                              # (None, 256)
x = layers.Dense(28 * 28, activation="sigmoid")(x)                       # (None, 784), 각 픽셀 0~1
decoder_outputs = layers.Reshape((28, 28, 1))(x)                         # (None, 28, 28, 1)
decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
decoder.summary()                                                        # 총 파라미터 234,896 (12-59 표)

# ── 셀 7: VAE 모델 (custom train_step / test_step, 노트북 7절) ───
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)                                       # keras.Model 초기화 (name="vae" 등 전달)
        self.encoder = encoder                                           # 위에서 만든 encoder 모델
        self.decoder = decoder                                           # 위에서 만든 decoder 모델
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")  # epoch 평균 total loss 기록기
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")   # 복원 손실 평균
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")        # KL 손실 평균

    @property
    def metrics(self):
        # 여기 등록한 metric은 Keras가 epoch마다 자동으로 reset_state() 해 줌
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(data, training=training)     # 각각 (batch, 2)
        reconstruction = self.decoder(z, training=training)              # (batch, 28, 28, 1)

        # BCE: (batch, 28, 28)  ← 마지막 축(채널 1)에 대해 평균된 픽셀별 BCE
        bce = keras.losses.binary_crossentropy(data, reconstruction)
        reconstruction_loss = tf.reduce_mean(                            # 배치 평균
            tf.reduce_sum(bce, axis=(1, 2))                              # 한 이미지의 784픽셀 BCE를 합 → (batch,)
        )

        kl_loss = -0.5 * tf.reduce_mean(                                 # 배치 평균
            tf.reduce_sum(                                               # latent 차원 j에 대해 합 → (batch,)
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),   # 1 + log σ² − μ² − σ²
                axis=1,
            )
        )

        total_loss = reconstruction_loss + kl_loss                       # VAE loss = recon + KL (β = 1)
        return total_loss, reconstruction_loss, kl_loss                  # 세 스칼라

    def train_step(self, data):
        if isinstance(data, tuple):          # fit(x, y)처럼 튜플로 들어오면
            data = data[0]                   # 입력 이미지만 사용 (라벨 불필요)

        with tf.GradientTape() as tape:      # 이 안의 연산을 기록해 미분
            total_loss, reconstruction_loss, kl_loss = self.compute_losses(data, training=True)

        gradients = tape.gradient(total_loss, self.trainable_weights)              # encoder+decoder 전체 가중치 기울기
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))     # Adam 업데이트

        self.total_loss_tracker.update_state(total_loss)                           # 배치 손실을 누적 평균에 반영
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {                             # 진행 막대와 history에 찍힐 값
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):               # validation_data 평가 때 호출 (기울기 계산 없음)
        if isinstance(data, tuple):
            data = data[0]

        total_loss, reconstruction_loss, kl_loss = self.compute_losses(data, training=False)

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {                             # Keras가 앞에 "val_"을 붙여 history에 저장
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

# ── 셀 8: 학습 (노트북 8절) ──────────────────────────────────────
vae = VAE(encoder, decoder, name="vae")                                    # encoder + decoder 묶기
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))           # loss 인자 없음 (train_step에서 직접 계산)
history = vae.fit(
    x_train,                       # 입력만 넣음 (target = 같은 이미지, self-reconstruction)
    validation_data=x_test,        # 검증도 이미지 배열만 넣음 → test_step에서 처리
    epochs=EPOCHS,                 # 15
    batch_size=BATCH_SIZE,         # 128
)

# ── 셀 9: Loss 변화 그래프 (노트북 9절) ──────────────────────────
plt.figure(figsize=(7, 4))
plt.plot(history.history["reconstruction_loss"], label="Reconstruction")   # 학습 복원 손실 (epoch별)
plt.plot(history.history["kl_loss"], label="KL")                           # 학습 KL 손실 (epoch별)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VAE Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ── 셀 10: Reconstruction (원본 vs 복원, 노트북 10절) ─────────────
n = 10                                                                    # 비교할 이미지 수
z_mean_test, z_log_var_test, z_test = encoder.predict(x_test[:n], verbose=0)   # 각각 (10, 2)
reconstructed = decoder.predict(z_mean_test, verbose=0)                   # 평균 μ를 decoder에 → (10, 28, 28, 1)

plt.figure(figsize=(12, 3))
for i in range(n):
    # Original
    plt.subplot(2, n, i + 1)                                              # 위 줄: 원본
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.axis("off")
    # Reconstruction
    plt.subplot(2, n, n + i + 1)                                          # 아래 줄: 복원
    plt.imshow(reconstructed[i].squeeze(), cmap="gray")
    plt.axis("off")
plt.suptitle("Top: Original | Bottom: Reconstruction")
plt.tight_layout()
plt.show()

# ── 셀 11: 2D latent space 산점도 (노트북 11절) ──────────────────
z_mean_all, _, _ = encoder.predict(x_test, batch_size=256, verbose=0)     # 테스트 10000장의 μ → (10000, 2)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    z_mean_all[:, 0],              # 가로축 z1
    z_mean_all[:, 1],              # 세로축 z2
    c=y_test,                      # 색 = 실제 숫자 라벨 (시각화에만 사용)
    cmap="tab10",                  # 10개 클래스용 컬러맵
    s=5,                           # 점 크기
    alpha=0.7,                     # 투명도
)
plt.colorbar(scatter, ticks=range(10))   # 색 → 숫자 0~9 범례
plt.xlabel("z1")
plt.ylabel("z2")
plt.title("MNIST in 2D Latent Space")
plt.grid(alpha=0.2)
plt.show()

# ── 셀 12: Prior N(0, I)에서 sampling하여 새 숫자 생성 (노트북 12절) ──
num_samples = 20
z_random = np.random.normal(loc=0.0, scale=1.0, size=(num_samples, LATENT_DIM)).astype("float32")   # (20, 2)
generated = decoder.predict(z_random, verbose=0)                          # (20, 28, 28, 1)

plt.figure(figsize=(10, 4))
for i in range(num_samples):
    plt.subplot(4, 5, i + 1)                                              # 4행 5열
    plt.imshow(generated[i].squeeze(), cmap="gray")
    plt.axis("off")
plt.suptitle("Generated Samples: z ~ N(0, I)")
plt.tight_layout()
plt.show()

# ── 셀 13: Latent space grid (manifold, 노트북 13절) ─────────────
n = 15                                         # 15 × 15 = 225개 격자점
grid_x = np.linspace(-2.5, 2.5, n)             # z1: 왼쪽 → 오른쪽 증가
grid_y = np.linspace(2.5, -2.5, n)             # z2: 위 → 아래 감소 (그림의 위쪽이 큰 z2가 되도록)

z_grid = np.array(
    [[xi, yi] for yi in grid_y for xi in grid_x],   # 행(yi) 바깥 루프, 열(xi) 안쪽 루프 → 행 우선 순서
    dtype="float32"
)                                                    # (225, 2)
decoded_grid = decoder.predict(z_grid, batch_size=256, verbose=0)   # (225, 28, 28, 1)

digit_size = 28
figure = np.zeros((digit_size * n, digit_size * n))  # (420, 420) 큰 캔버스
k = 0
for i in range(n):                                   # i = 행 (z2)
    for j in range(n):                               # j = 열 (z1)
        digit = decoded_grid[k].squeeze()            # (28, 28)
        figure[
            i * digit_size:(i + 1) * digit_size,     # 세로 위치
            j * digit_size:(j + 1) * digit_size      # 가로 위치
        ] = digit                                    # 캔버스에 붙이기
        k += 1

plt.figure(figsize=(10, 10))
plt.imshow(figure, cmap="gray")
plt.xlabel("z1: -2.5 → 2.5")
plt.ylabel("z2: 2.5 → -2.5")
plt.title("VAE Latent Manifold")
plt.xticks([])
plt.yticks([])
plt.show()

# ── 셀 14: Latent interpolation (선택 실습, 노트북 14절) ─────────
# Test sample 두 개 선택
idx_a = 0                                      # x_test[0] (숫자 7)
idx_b = 1                                      # x_test[1] (숫자 2)
z_a = z_mean_all[idx_a]                        # (2,)  셀 11에서 구한 μ 사용
z_b = z_mean_all[idx_b]                        # (2,)
steps = 10
alphas = np.linspace(0.0, 1.0, steps)          # 0, 0.111, ..., 1
z_interp = np.array([(1 - a) * z_a + a * z_b for a in alphas], dtype="float32")   # z(α) = (1−α)z_a + αz_b → (10, 2)
interp_images = decoder.predict(z_interp, verbose=0)                              # (10, 28, 28, 1)

plt.figure(figsize=(12, 2))
for i in range(steps):
    plt.subplot(1, steps, i + 1)
    plt.imshow(interp_images[i].squeeze(), cmap="gray")
    plt.axis("off")
plt.suptitle(f"Latent Interpolation: {y_test[idx_a]} → {y_test[idx_b]}")   # 예: 7 → 2
plt.tight_layout()
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-20. [GAN] DCGAN 전체 코드 (MNIST, 한 번에 실행)

**검색 키워드:** DCGAN 전체 코드, GAN 완성 코드, DCGAN full code, MNIST GAN 복붙

**사용처:** "DCGAN을 구현해 MNIST를 생성하라"가 나오면 이 블록 하나를 그대로 붙여 넣습니다.
**목적:** 노트북 0절~11절의 모든 코드 셀을 순서대로 합친 최종본입니다. GPU 런타임 권장 (CPU면 epoch당 수 분).

```python
# ── 셀 1: import와 설정 (노트북 0절) ─────────────────────────────
import numpy as np                       # 배열, 평균 계산
import matplotlib.pyplot as plt          # 이미지, loss 곡선

import tensorflow as tf                  # tf.data, tf.random, GradientTape, tf.function
from tensorflow import keras             # keras.Sequential, keras.losses, keras.optimizers
from tensorflow.keras import layers      # Dense, Conv2D, Conv2DTranspose, BatchNormalization ...

SEED = 42                                # 재현성 시드
LATENT_DIM = 100                         # z 차원 (DCGAN 논문과 같음)
BATCH_SIZE = 256                         # 배치 크기 → 60000 // 256 = 234 step/epoch
EPOCHS = 10                              # 학습 epoch

tf.keras.utils.set_random_seed(SEED)     # python, numpy, tf 시드 한 번에 고정
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")

# ── 셀 2: MNIST, [-1, 1] 스케일, tf.data (노트북 1절) ─────────────
(x_train, _), (_, _) = keras.datasets.mnist.load_data()   # 학습 이미지만 사용, 라벨과 test는 버림

x_train = x_train.astype("float32")                       # uint8 → float32
x_train = (x_train - 127.5) / 127.5                       # 0~255 → -1~1 (G 출력 tanh 범위와 맞춤)
x_train = np.expand_dims(x_train, axis=-1)                # (60000, 28, 28) → (60000, 28, 28, 1)

print("Training data:", x_train.shape)                    # (60000, 28, 28, 1)
print("Pixel range:", x_train.min(), "~", x_train.max())  # -1.0 ~ 1.0

train_dataset = (
    tf.data.Dataset
    .from_tensor_slices(x_train)                          # 이미지 한 장씩 꺼내는 Dataset
    .shuffle(len(x_train), seed=SEED)                     # 60000개 전체 버퍼로 섞기 (epoch마다 다시 섞임)
    .batch(BATCH_SIZE, drop_remainder=True)               # 256장씩, 마지막 96장 버림 → 모든 배치 크기 동일
    .prefetch(tf.data.AUTOTUNE)                           # GPU가 학습하는 동안 다음 배치 준비
)

# ── 셀 3: Generator (노트북 2절) ─────────────────────────────────
def build_generator():
    model = keras.Sequential(name="Generator")
    model.add(layers.Input(shape=(LATENT_DIM,)))                         # (None, 100)
    model.add(layers.Dense(7 * 7 * 128, use_bias=False))                 # (None, 6272), 뒤에 BN이 있어 bias 불필요
    model.add(layers.BatchNormalization())                               # 배치 정규화로 학습 안정화
    model.add(layers.ReLU())
    model.add(layers.Reshape((7, 7, 128)))                               # (None, 7, 7, 128) 작은 특징맵
    model.add(layers.Conv2DTranspose(64, kernel_size=5, strides=2,
                                     padding="same", use_bias=False))    # (None, 14, 14, 64) 2배 upsampling
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(1, kernel_size=5, strides=2,
                                     padding="same", activation="tanh")) # (None, 28, 28, 1), 값 -1~1
    return model

generator = build_generator()
generator.summary()                                                      # 총 858,945 (12-65 표)

# 학습 전 Generator 출력 (노이즈처럼 보임)
fixed_noise = tf.random.normal([16, LATENT_DIM], seed=SEED)              # (16, 100) 학습 내내 같은 z로 변화 관찰
generated = generator(fixed_noise, training=False)                       # (16, 28, 28, 1)
plt.figure(figsize=(4, 4))
for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(generated[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)     # -1=검정, 1=흰색으로 고정
    plt.axis("off")
plt.suptitle("Before Training")
plt.tight_layout()
plt.show()

# ── 셀 4: Discriminator (노트북 3절) ─────────────────────────────
def build_discriminator():
    model = keras.Sequential(name="Discriminator")
    model.add(layers.Input(shape=(28, 28, 1)))                           # (None, 28, 28, 1)
    model.add(layers.Conv2D(64, kernel_size=5, strides=2, padding="same"))    # (None, 14, 14, 64) pooling 대신 stride 2
    model.add(layers.LeakyReLU(negative_slope=0.2))                      # 음수 쪽 기울기 0.2 (Keras 3 인자 이름)
    model.add(layers.Dropout(0.3))                                       # D가 너무 빨리 강해지지 않게
    model.add(layers.Conv2D(128, kernel_size=5, strides=2, padding="same"))   # (None, 7, 7, 128)
    model.add(layers.LeakyReLU(negative_slope=0.2))
    model.add(layers.Dropout(0.3))
    model.add(layers.Flatten())                                          # (None, 6272)
    model.add(layers.Dense(1))                                           # (None, 1) logit (sigmoid 없음)
    return model

discriminator = build_discriminator()
discriminator.summary()                                                  # 총 212,865 (12-65 표)

# ── 셀 5: GAN loss (노트북 4절) ──────────────────────────────────
cross_entropy = keras.losses.BinaryCrossentropy(from_logits=True)        # D 출력이 logit이므로 from_logits=True

def discriminator_loss(real_logits, fake_logits):
    real_loss = cross_entropy(tf.ones_like(real_logits), real_logits)    # 진짜 → 1   : −log D(x)
    fake_loss = cross_entropy(tf.zeros_like(fake_logits), fake_logits)   # 가짜 → 0   : −log(1 − D(G(z)))
    return real_loss + fake_loss

def generator_loss(fake_logits):
    return cross_entropy(tf.ones_like(fake_logits), fake_logits)         # 가짜를 1로 : −log D(G(z))  (non-saturating)

# ── 셀 6: Optimizer (노트북 5절) ─────────────────────────────────
generator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)       # G 전용
discriminator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)   # D 전용 (공유하면 안 됨)

# ── 셀 7: Alternating training step (노트북 6절) ─────────────────
@tf.function                                                             # 그래프로 컴파일해 빠르게
def train_step(real_images):
    batch_size = tf.shape(real_images)[0]                                # 256
    noise = tf.random.normal([batch_size, LATENT_DIM])                   # z: (256, 100)

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:  # G용, D용 테이프 두 개를 동시에
        fake_images = generator(noise, training=True)                    # (256, 28, 28, 1), BN 학습 모드
        real_logits = discriminator(real_images, training=True)          # (256, 1), Dropout 켜짐
        fake_logits = discriminator(fake_images, training=True)          # (256, 1)
        gen_loss = generator_loss(fake_logits)                           # G 손실 스칼라
        disc_loss = discriminator_loss(real_logits, fake_logits)         # D 손실 스칼라

    gen_gradients = gen_tape.gradient(gen_loss, generator.trainable_variables)            # ∂L_G/∂θ_G
    disc_gradients = disc_tape.gradient(disc_loss, discriminator.trainable_variables)     # ∂L_D/∂θ_D

    generator_optimizer.apply_gradients(zip(gen_gradients, generator.trainable_variables))              # G만 업데이트
    discriminator_optimizer.apply_gradients(zip(disc_gradients, discriminator.trainable_variables))     # D만 업데이트

    return gen_loss, disc_loss

# ── 셀 8: 생성 이미지 보기 함수 (노트북 7절) ──────────────────────
def show_generated_images(model, noise, title):
    predictions = model(noise, training=False)                           # (16, 28, 28, 1), BN 추론 모드
    plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(predictions[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# ── 셀 9: DCGAN 학습 루프 (노트북 8절) ───────────────────────────
gen_loss_history = []                                                    # epoch 평균 G loss 기록
disc_loss_history = []                                                   # epoch 평균 D loss 기록

for epoch in range(EPOCHS):
    epoch_gen_losses = []
    epoch_disc_losses = []

    for real_images in train_dataset:                                    # 234개 배치
        gen_loss, disc_loss = train_step(real_images)
        epoch_gen_losses.append(float(gen_loss))                         # 텐서 → 파이썬 float
        epoch_disc_losses.append(float(disc_loss))

    mean_gen_loss = np.mean(epoch_gen_losses)
    mean_disc_loss = np.mean(epoch_disc_losses)
    gen_loss_history.append(mean_gen_loss)
    disc_loss_history.append(mean_disc_loss)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"G loss={mean_gen_loss:.4f} | "
        f"D loss={mean_disc_loss:.4f}"
    )

    if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:       # epoch 1, 5, 10에서 그림
        show_generated_images(generator, fixed_noise, title=f"Epoch {epoch + 1}")

# ── 셀 10: GAN loss 곡선 (노트북 9절) ────────────────────────────
plt.figure(figsize=(7, 4))
plt.plot(gen_loss_history, label="Generator Loss")
plt.plot(disc_loss_history, label="Discriminator Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DCGAN Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ── 셀 11: 새 이미지 25장 생성 (노트북 10절) ─────────────────────
new_noise = tf.random.normal([25, LATENT_DIM], seed=123)                 # (25, 100)
new_images = generator(new_noise, training=False)                        # (25, 28, 28, 1)
plt.figure(figsize=(5, 5))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.imshow(new_images[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.axis("off")
plt.suptitle("Generated MNIST Samples")
plt.tight_layout()
plt.show()

# ── 셀 12: Latent space interpolation (노트북 11절) ──────────────
z1 = tf.random.normal([1, LATENT_DIM], seed=111)                         # 시작 z (1, 100)
z2 = tf.random.normal([1, LATENT_DIM], seed=222)                         # 끝 z (1, 100)
alphas = np.linspace(0.0, 1.0, 10).astype("float32")                     # 10단계 α
z_interp = tf.concat([(1.0 - a) * z1 + a * z2 for a in alphas], axis=0)  # z(α) = (1−α)z1 + αz2 → (10, 100)
interp_images = generator(z_interp, training=False)                      # (10, 28, 28, 1)

plt.figure(figsize=(12, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(interp_images[i, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.axis("off")
plt.suptitle("Latent Space Interpolation")
plt.tight_layout()
plt.show()
```

참고: 노트북 원본의 `with` 줄은 `with tf.GradientTape() as gen_tape,          tf.GradientTape() as disc_tape:` 처럼 중간에 공백이 많이 들어가 있는데, 공백만 줄인 것이고 동작은 같습니다 (한 줄에 테이프 두 개).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-21. [GAN] ProGAN 전체 코드 (한 번에 실행)

**검색 키워드:** ProGAN 전체 코드, tensorflow hub GAN, progan 복붙

**사용처:** "TF Hub의 사전학습 ProGAN으로 이미지를 생성하고 보간하라". **목적:** 노트북 0절~4절 최종본입니다. 노트북 1절은 같은 로드 셀이 두 번 있는데 한 번만 넣었습니다. GPU 런타임이면 빠르지만 CPU로도 됩니다 (첫 로드 때 모델 다운로드).

```python
# ── 셀 1: 설치 (노트북 0절) ──────────────────────────────────────
!pip install -q tensorflow-hub
# Colab에는 대개 설치되어 있음. -q = 출력 줄이기

# ── 셀 2: import ────────────────────────────────────────────────
import numpy as np                       # alphas(np.linspace)
import matplotlib.pyplot as plt          # 이미지 표시

import tensorflow as tf                  # tf.random.normal, tf.concat
import tensorflow_hub as hub             # TF Hub 모델 로더

print("TensorFlow:", tf.__version__)
print("TensorFlow Hub:", hub.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")

# ── 셀 3: Pretrained ProGAN 불러오기 (노트북 1절, 강의자료 코드) ──
module = hub.KerasLayer('https://tfhub.dev/google/progan-128/1')   # 사전학습 생성기를 레이어로 로드 (첫 실행 때 다운로드)
latent_dim = 512                                                   # 이 모델의 입력 z 차원 (고정)
print("Latent dimension:", latent_dim)

# ── 셀 4: 강의자료의 기본 예제 (노트북 2절) ──────────────────────
latent_vector = tf.random.normal([1, latent_dim], seed=123456789)  # z: (1, 512), 표준정규분포
generated_image = module(latent_vector)                            # (1, 128, 128, 3), 값 0~1
print("Generated tensor shape:", generated_image.shape)            # (1, 128, 128, 3)

plt.figure(figsize=(4, 4))
plt.imshow(generated_image.numpy().reshape(128, 128, 3))           # 배치 축 제거 (B=1일 때만 가능)
plt.axis("off")
plt.title("Pretrained ProGAN")
plt.show()

# ── 셀 5: Seed를 바꾸어 이미지 생성 (노트북 3절) ─────────────────
seeds = [12345, 11111, 2026, 77777]                                # 강의자료 12345, 11111 + 추가 2개

plt.figure(figsize=(10, 3))
for i, seed in enumerate(seeds):
    z = tf.random.normal([1, latent_dim], seed=seed)               # seed마다 다른 z (1, 512)
    image = module(z)                                              # (1, 128, 128, 3)
    plt.subplot(1, len(seeds), i + 1)
    plt.imshow(image.numpy().reshape(128, 128, 3))
    plt.title(f"Seed {seed}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# ── 셀 6: Latent space interpolation 계산 (노트북 4절) ───────────
z_start = tf.random.normal([1, latent_dim], seed=12345)            # 시작 z (1, 512)
z_end = tf.random.normal([1, latent_dim], seed=11111)              # 끝 z (1, 512)
alphas = np.linspace(0.0, 1.0, 8).astype("float32")                # 8단계 α: 0, 0.14, ..., 1
z_interp = tf.concat([(1.0 - a) * z_start + a * z_end for a in alphas], axis=0)   # z(α) = (1−α)z₁ + αz₂ → (8, 512)
interpolated_images = module(z_interp)                             # 한 번에 8장 → (8, 128, 128, 3)
print("Interpolated images:", interpolated_images.shape)           # (8, 128, 128, 3)

# ── 셀 7: 보간 결과 그리기 ───────────────────────────────────────
plt.figure(figsize=(16, 3))
for i in range(len(alphas)):
    plt.subplot(1, len(alphas), i + 1)
    plt.imshow(interpolated_images[i].numpy().reshape(128, 128, 3))   # i번째 이미지 (128, 128, 3)
    plt.title(f"{alphas[i]:.2f}")                                     # α 값 표시
    plt.axis("off")
plt.suptitle("ProGAN Latent Space Interpolation")
plt.tight_layout()
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 9-22. [VQ-VAE] 전체 코드 (VQ-VAE Image Tokens Playground 최종본)

**사용처:** "VQ-VAE를 학습하고 token map을 출력하라", 실습 재현
**목적:** 노트북 셀을 순서대로 합친 최종본입니다. Colab 기본 GPU(T4)에서 충분히 돌아갑니다. 시간이 없으면 `EPOCHS = 5`.
**검색 키워드:** 전체 코드, 완성 코드, VQ-VAE 전체, vqvae full

```python
# ── 셀 0: 환경 설정 ─────────────────────────────────────────────
import numpy as np                             # 배열, bincount, random token
import matplotlib.pyplot as plt                # 이미지, token map, 히스토그램

import tensorflow as tf                        # tf.reshape, tf.argmin, tf.gather, stop_gradient
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42

# VQ-VAE 설정
LATENT_DIM = 32                                # code 벡터 차원 D (encoder 마지막 채널 수와 같아야 함)
NUM_CODES = 64                                 # codebook 크기 K → token 값 범위 0~63
COMMITMENT_COST = 0.25                         # β: commitment loss 가중치

BATCH_SIZE = 128
EPOCHS = 10                                    # 시간 부족하면 5

tf.keras.utils.set_random_seed(SEED)           # Python, NumPy, TF 시드 고정
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPU:", gpus[0].name if gpus else "사용하지 않음 (CPU)")
print("Codebook size:", NUM_CODES)             # Codebook size: 64
print("Code dimension:", LATENT_DIM)           # Code dimension: 32

# ── 셀 1: Fashion-MNIST ─────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = (
    keras.datasets.fashion_mnist.load_data()   # x: (N, 28, 28) uint8, y: (N,) uint8
)

x_train = x_train.astype("float32") / 255.0   # 0~1 실수 (decoder sigmoid 출력 범위와 맞춤)
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)    # (60000, 28, 28) → (60000, 28, 28, 1) 채널 축 추가
x_test = np.expand_dims(x_test, axis=-1)      # (10000, 28, 28, 1)

class_names = [
    "T-shirt/top",                             # 0
    "Trouser",                                 # 1
    "Pullover",                                # 2
    "Dress",                                   # 3
    "Coat",                                    # 4
    "Sandal",                                  # 5
    "Shirt",                                   # 6
    "Sneaker",                                 # 7
    "Bag",                                     # 8
    "Ankle boot",                              # 9
]

print("x_train:", x_train.shape)              # x_train: (60000, 28, 28, 1)
print("x_test :", x_test.shape)               # x_test : (10000, 28, 28, 1)
print("Pixel range:", x_train.min(), "~", x_train.max())   # 0.0 ~ 1.0

# ── 셀 1-1: 샘플 10장 보기 ────────────────────────────────────────
plt.figure(figsize=(10, 2))

for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(
        x_train[i].squeeze(),                  # (28, 28, 1) → (28, 28)
        cmap="gray"
    )
    plt.title(
        class_names[y_train[i]],               # 정수 라벨 → 이름
        fontsize=8
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# ── 셀 3: Encoder (28×28×1 → 7×7×32) ─────────────────────────────
def build_encoder():
    inputs = keras.Input(
        shape=(28, 28, 1)
    )

    x = layers.Conv2D(
        32,
        kernel_size=4,
        strides=2,                             # 28 → 14 (padding="same"이면 ceil(28/2))
        padding="same",
        activation="relu"
    )(inputs)                                  # (None, 14, 14, 32)

    x = layers.Conv2D(
        64,
        kernel_size=4,
        strides=2,                             # 14 → 7
        padding="same",
        activation="relu"
    )(x)                                       # (None, 7, 7, 64)

    outputs = layers.Conv2D(
        LATENT_DIM,                            # 채널을 code 차원 32로 맞춤
        kernel_size=1,                         # 1×1 conv: 위치별 선형 변환
        padding="same"
    )(x)                                       # (None, 7, 7, 32), 활성화 없음 (연속 latent z_e)

    return keras.Model(
        inputs,
        outputs,
        name="encoder"
    )


encoder = build_encoder()
encoder.summary()                              # 총 35,456 params (직접 계산값)

# ── 셀 4: Vector Quantizer와 codebook ────────────────────────────
class VectorQuantizer(layers.Layer):
    def __init__(
        self,
        num_codes,                             # K = 64
        code_dim,                              # D = 32
        commitment_cost=0.25,                  # β
        **kwargs                               # name 등
    ):
        super().__init__(**kwargs)

        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost

        self.codebook = self.add_weight(
            name="codebook",
            shape=(num_codes, code_dim),       # (64, 32): code 64개, 각 32차원
            initializer=keras.initializers.RandomUniform(
                minval=-1.0 / num_codes,       # 작은 균등분포로 초기화 (±1/64)
                maxval=1.0 / num_codes
            ),
            trainable=True                     # codebook도 gradient로 학습
        )

    def get_code_indices(self, z_e):
        # (B, H, W, D) → (B*H*W, D)
        flat_z = tf.reshape(
            z_e,
            [-1, self.code_dim]
        )                                      # (B·49, 32)

        # ||z - e||^2 = ||z||² + ||e||² − 2 z·e  (모든 z와 모든 e 쌍을 한 번에)
        distances = (
            tf.reduce_sum(
                flat_z ** 2,
                axis=1,
                keepdims=True
            )                                  # (B·49, 1)
            + tf.reduce_sum(
                self.codebook ** 2,
                axis=1
            )                                  # (64,) → 브로드캐스팅으로 (B·49, 64)
            - 2.0 * tf.matmul(
                flat_z,
                self.codebook,
                transpose_b=True               # (B·49, 32) @ (32, 64) = (B·49, 64)
            )
        )                                      # (B·49, 64)

        indices = tf.argmin(
            distances,
            axis=1                             # 각 latent에 가장 가까운 code 번호
        )                                      # (B·49,) int64

        input_shape = tf.shape(z_e)

        indices = tf.reshape(
            indices,
            [
                input_shape[0],                # B
                input_shape[1],                # 7
                input_shape[2],                # 7
            ]
        )                                      # (B, 7, 7) ← image token map

        return indices

    def indices_to_embeddings(self, indices):
        return tf.gather(
            self.codebook,                     # (64, 32)
            indices                            # (B, 7, 7) 정수
        )                                      # (B, 7, 7, 32) 각 token을 code 벡터로

    def call(self, z_e):
        indices = self.get_code_indices(
            z_e
        )                                      # (B, 7, 7)

        z_q = self.indices_to_embeddings(
            indices
        )                                      # (B, 7, 7, 32) 양자화된 latent

        # Codebook loss:
        # codebook은 encoder output을 따라감
        codebook_loss = tf.reduce_mean(
            (
                tf.stop_gradient(z_e)          # encoder 쪽 gradient 차단 → codebook만 학습
                - z_q
            ) ** 2
        )

        # Commitment loss:
        # encoder output이 선택한 code 근처에 머물도록 함
        commitment_loss = tf.reduce_mean(
            (
                z_e
                - tf.stop_gradient(z_q)        # codebook 쪽 gradient 차단 → encoder만 학습
            ) ** 2
        )

        self.add_loss(
            codebook_loss
            + self.commitment_cost
            * commitment_loss                  # 모델 전체 손실에 더해짐 (fit이 자동 합산)
        )

        # Straight-through estimator
        z_q_st = (
            z_e
            + tf.stop_gradient(
                z_q - z_e
            )                                  # 순전파 값 = z_q, 역전파 gradient = z_e로 그대로 통과
        )

        return z_q_st                          # (B, 7, 7, 32)


quantizer = VectorQuantizer(
    NUM_CODES,
    LATENT_DIM,
    commitment_cost=COMMITMENT_COST,
    name="vector_quantizer"
)

# ── 셀 5: Decoder (7×7×32 → 28×28×1) ─────────────────────────────
def build_decoder():
    inputs = keras.Input(
        shape=(7, 7, LATENT_DIM)
    )

    x = layers.Conv2DTranspose(
        64,
        kernel_size=4,
        strides=2,                             # 7 → 14
        padding="same",
        activation="relu"
    )(inputs)                                  # (None, 14, 14, 64)

    x = layers.Conv2DTranspose(
        32,
        kernel_size=4,
        strides=2,                             # 14 → 28
        padding="same",
        activation="relu"
    )(x)                                       # (None, 28, 28, 32)

    outputs = layers.Conv2D(
        1,
        kernel_size=3,
        padding="same",
        activation="sigmoid"                   # 0~1 pixel
    )(x)                                       # (None, 28, 28, 1)

    return keras.Model(
        inputs,
        outputs,
        name="decoder"
    )


decoder = build_decoder()
decoder.summary()                              # 총 65,921 params (직접 계산값)

# ── 셀 6: VQ-VAE 연결 + compile ──────────────────────────────────
vqvae_inputs = keras.Input(
    shape=(28, 28, 1)
)

z_e = encoder(
    vqvae_inputs
)                                              # (None, 7, 7, 32)

z_q = quantizer(
    z_e
)                                              # (None, 7, 7, 32) (+ add_loss 등록)

reconstructed = decoder(
    z_q
)                                              # (None, 28, 28, 1)

vqvae = keras.Model(
    vqvae_inputs,
    reconstructed,
    name="vqvae"
)

vqvae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=2e-3
    ),
    loss="mse"                                 # 재구성 손실 (add_loss의 VQ 손실은 자동으로 더해짐)
)

vqvae.summary()                                # 총 103,425 params (35,456 + 2,048 + 65,921)

# ── 셀 7: 학습 (라벨 사용 안 함, 입력 = 정답) ──────────────────────
history = vqvae.fit(
    x_train,                                   # 입력
    x_train,                                   # 정답 = 같은 이미지
    validation_data=(
        x_test,
        x_test
    ),
    epochs=EPOCHS,                             # 10
    batch_size=BATCH_SIZE,                     # 128 → 469 step/epoch
)

# ── 셀 8: learning curve ─────────────────────────────────────────
plt.figure(figsize=(7, 4))

plt.plot(
    history.history["loss"],                   # train total loss (MSE + VQ 손실)
    label="Train Loss"
)

plt.plot(
    history.history["val_loss"],               # validation total loss
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Total Loss")
plt.title("VQ-VAE Training")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ── 셀 9: reconstruction 비교 ────────────────────────────────────
n = 10

recon = vqvae.predict(
    x_test[:n],                                # test 앞 10장
    verbose=0
)                                              # (10, 28, 28, 1)

plt.figure(figsize=(12, 3))

for i in range(n):
    plt.subplot(2, n, i + 1)                   # 윗줄: 원본
    plt.imshow(
        x_test[i].squeeze(),
        cmap="gray"
    )
    plt.axis("off")

    plt.subplot(2, n, n + i + 1)               # 아랫줄: 복원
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

# ── 셀 10: 이미지를 token으로 바꾸기 ──────────────────────────────
sample_id = 0                                  # 셀 9의 recon을 재사용하므로 0~9 사이여야 함

sample_image = x_test[
    sample_id:sample_id + 1                    # 슬라이싱으로 배치 축 유지 (1, 28, 28, 1)
]

z_e_sample = encoder.predict(
    sample_image,
    verbose=0
)                                              # (1, 7, 7, 32)

token_map = quantizer.get_code_indices(
    z_e_sample
).numpy()[0]                                   # (1, 7, 7) → (7, 7) 정수

print(
    "Class:",
    class_names[y_test[sample_id]]             # 첫 test 이미지 = Ankle boot
)

print(
    "Token map shape:",
    token_map.shape                            # (7, 7)
)

print("\n7 × 7 Image Token Map:")
print(token_map)                               # 0~63 정수 49개

# ── 셀 10-1: 원본, token map, 복원 나란히 ─────────────────────────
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
    token_map,                                 # 정수 map을 색으로
    cmap="tab20"                               # 20색 반복 (64 code라 색이 겹칠 수 있음)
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

# ── 셀 11: 여러 이미지의 token map ────────────────────────────────
sample_ids = [0, 1, 2, 3, 4]

images = x_test[sample_ids]                    # (5, 28, 28, 1)

z_e_multi = encoder.predict(
    images,
    verbose=0
)                                              # (5, 7, 7, 32)

token_maps = quantizer.get_code_indices(
    z_e_multi
).numpy()                                      # (5, 7, 7)

plt.figure(figsize=(10, 4))

for i, idx in enumerate(sample_ids):
    plt.subplot(2, 5, i + 1)                   # 윗줄: 이미지
    plt.imshow(
        images[i].squeeze(),
        cmap="gray"
    )
    plt.title(
        class_names[y_test[idx]],
        fontsize=8
    )
    plt.axis("off")

    plt.subplot(2, 5, 5 + i + 1)               # 아랫줄: token map
    plt.imshow(
        token_maps[i],
        cmap="tab20"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# ── 셀 12: codebook usage ────────────────────────────────────────
usage_images = x_train[:5000]                  # train 5000장

z_e_usage = encoder.predict(
    usage_images,
    batch_size=256,
    verbose=0
)                                              # (5000, 7, 7, 32)

usage_indices = quantizer.get_code_indices(
    z_e_usage
).numpy()                                      # (5000, 7, 7)

counts = np.bincount(
    usage_indices.ravel(),                     # 245,000개 token을 1차원으로
    minlength=NUM_CODES                        # 한 번도 안 나온 code도 0으로 포함 → 길이 64
)                                              # (64,) code별 사용 횟수

used_codes = np.sum(counts > 0)                # 한 번이라도 쓰인 code 수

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

# ── Part II. Image Tokens Playground ────────────────────────────
# ── 셀 13: token map → decoder 직접 ───────────────────────────────
def decode_token_maps(token_maps):
    token_maps = tf.convert_to_tensor(
        token_maps,
        dtype=tf.int32                         # (N, 7, 7) 정수 텐서
    )

    quantized = (
        quantizer
        .indices_to_embeddings(
            token_maps                         # codebook lookup
        )
    )                                          # (N, 7, 7, 32)

    images = decoder.predict(
        quantized,
        verbose=0
    )                                          # (N, 28, 28, 1)

    return images

# ── 셀 14: token edit (중앙 3×3 교체) ─────────────────────────────
# 서로 다른 class의 example 찾기
idx_a = np.where(y_test == 7)[0][0]   # Sneaker 첫 번째 위치
idx_b = np.where(y_test == 8)[0][0]   # Bag 첫 번째 위치

images_ab = x_test[
    [idx_a, idx_b]                             # 팬시 인덱싱 → (2, 28, 28, 1)
]

z_e_ab = encoder.predict(
    images_ab,
    verbose=0
)                                              # (2, 7, 7, 32)

tokens_ab = quantizer.get_code_indices(
    z_e_ab
).numpy()                                      # (2, 7, 7)

tokens_a = tokens_ab[0]                        # Sneaker token (7, 7)
tokens_b = tokens_ab[1]                        # Bag token (7, 7)

# 중앙 3×3 영역을 B의 token으로 교체
edited_tokens = tokens_a.copy()                # 원본 보존

edited_tokens[
    2:5,                                       # 행 2, 3, 4
    2:5                                        # 열 2, 3, 4
] = tokens_b[
    2:5,
    2:5
]

edited_image = decode_token_maps(
    edited_tokens[None, ...]                   # (7, 7) → (1, 7, 7) 배치 축 추가
)[0]                                           # (28, 28, 1)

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

# ── 셀 15: token remix (왼쪽 A + 오른쪽 B) ────────────────────────
remix_tokens = tokens_a.copy()

# 오른쪽 절반을 B의 token으로 교체
remix_tokens[:, 4:] = (
    tokens_b[:, 4:]                            # 열 4, 5, 6 (7열 중 오른쪽 3열)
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

# ── 셀 16: random tokens → decode ────────────────────────────────
num_random = 12

random_token_maps = np.random.randint(
    low=0,
    high=NUM_CODES,                            # 0~63 (high 미포함)
    size=(
        num_random,
        7,
        7
    ),
    dtype=np.int32
)                                              # (12, 7, 7) 균등 무작위 token

random_images = decode_token_maps(
    random_token_maps
)                                              # (12, 28, 28, 1)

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

# ── 셀 18: token map → 1D sequence ───────────────────────────────
token_sequence = token_map.flatten()           # (7, 7) → (49,) 행 우선 순서

print(
    "Token sequence length:",
    len(token_sequence)                        # 49
)

print(
    "First 20 image tokens:"
)

print(
    token_sequence[:20]
)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 10. 변형 출제 대비

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-1. [CNN] 전이학습 변형 (다른 사전학습 모델, Fashion-MNIST 흑백→3채널, 미세조정 층 수)

**검색 키워드:** EfficientNetB0, ResNet50, MobileNetV2, VGG16, preprocess_input, 흑백 3채널, grayscale to RGB, tf.image.grayscale_to_rgb, 다른 사전학습 모델

**(1) 다른 사전학습 모델로 바꾸기: 입력 전처리가 모델마다 다릅니다**

| 모델 (`tf.keras.applications.`) | 기본 입력 | 마지막 채널 | 입력 전처리 |
|---|---|---|---|
| `EfficientNetB0` ~ `B7` | B0 224, B3 300, B7 600 | B0 1280, B3 1536 | 0~255 그대로 (모델 안에 Rescaling 포함) |
| `ResNet50` | 224 | 2048 | `tf.keras.applications.resnet50.preprocess_input` (BGR, 평균 빼기) |
| `MobileNetV2` | 224 | 1280 | `mobilenet_v2.preprocess_input` (−1~1) |
| `VGG16` | 224 | 512 | `vgg16.preprocess_input` |
| `EfficientNetV2B0` | 224 | 1280 | 0~255 그대로 (`include_preprocessing=True` 기본) |

```python
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_NAME = "ResNet50"          # "EfficientNetB0", "EfficientNetB3", "MobileNetV2", "VGG16", "ResNet50"
IMG_SIZE = 224

zoo = {
    "EfficientNetB0": (tf.keras.applications.EfficientNetB0, lambda x: x),
    "EfficientNetB3": (tf.keras.applications.EfficientNetB3, lambda x: x),
    "ResNet50": (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
    "MobileNetV2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
    "VGG16": (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input),
}
Backbone, preprocess = zoo[MODEL_NAME]

base = Backbone(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))     # 0~255 float (tf.data에서 리사이즈만)
x = layers.Lambda(preprocess)(inputs)                    # 모델별 전처리
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(10, activation="softmax")(x)
model = models.Model(inputs, outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
```

> 참고: Keras 3에서 `Lambda` 층에 `preprocess_input` 같은 함수를 넣은 모델은 `.keras`로 저장 후 불러올 때 `safe_mode=False`가 필요할 수 있습니다. 저장이 필요 없으면 tf.data `map`에서 `preprocess`를 적용해도 됩니다: `lambda x, y: (preprocess(tf.image.resize(tf.cast(x, tf.float32), (224, 224))), y)`.

**(2) Fashion-MNIST, MNIST(흑백 28×28)를 사전학습 모델에 넣기**

사전학습 모델은 3채널 입력을 기대하므로 흑백을 3번 복사하고, 너무 작으면 키웁니다(EfficientNet은 최소 32×32).

```python
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()   # (60000, 28, 28) uint8
IMG_SIZE, BATCH_SIZE = 96, 128                                     # 흑백 소형 이미지라 작게

def to_rgb_resized(x, y):
    x = tf.cast(x, tf.float32)[..., tf.newaxis]        # (28, 28) → (28, 28, 1), 0~255
    x = tf.image.grayscale_to_rgb(x)                   # (28, 28, 3)
    x = tf.image.resize(x, (IMG_SIZE, IMG_SIZE))       # (96, 96, 3)
    return x, y

n_val = int(len(X_train) * 0.25)
train_ds = (tf.data.Dataset.from_tensor_slices((X_train[:-n_val], y_train[:-n_val]))
            .shuffle(10000).map(to_rgb_resized).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
val_ds = (tf.data.Dataset.from_tensor_slices((X_train[-n_val:], y_train[-n_val:]))
          .map(to_rgb_resized).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
test_ds = (tf.data.Dataset.from_tensor_slices((X_test, y_test))
           .map(to_rgb_resized).batch(BATCH_SIZE))

base = tf.keras.applications.EfficientNetB0(weights="imagenet", include_top=False,
                                            input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False
inputs = tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
outputs = tf.keras.layers.Dense(10, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=3)
print(model.evaluate(test_ds, verbose=0))
```

**(3) 미세조정 범위 바꾸기**

```python
# (a) base 전체를 풀기 (데이터가 많을 때)
base.trainable = True
# (b) 특정 블록 이후만 풀기: EfficientNet 층 이름은 block1a_..., block7a_..., top_conv
base.trainable = True
for layer in base.layers:
    layer.trainable = layer.name.startswith(("block7", "top")) and \
        not isinstance(layer, tf.keras.layers.BatchNormalization)
# (c) 비율로: 뒤 20%
k = int(len(base.layers) * 0.2)
base.trainable = True
for layer in base.layers[:-k]:
    layer.trainable = False
# 어느 경우든 다음은 필수
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
```

**(4) 원핫 라벨로 쓰고 싶을 때 (L14 노트북 방식과 통일)**

```python
from tensorflow.keras.utils import to_categorical
y_tr_oh = to_categorical(y_tr, 10)          # (37500, 10)
# make_ds(X_tr, y_tr_oh, ...) 로 만들고
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
```

**(5) 사전학습 없이 같은 구조를 처음부터 학습 (비교 실험)**

```python
base_scratch = tf.keras.applications.EfficientNetB0(weights=None, include_top=False,
                                                    input_shape=(224, 224, 3))   # 무작위 초기화
base_scratch.trainable = True
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-2. [CNN] 변형 출제 대비 (CNN 실습: dataset, layers, epochs, loss, optimizer, augmentation)

**검색 키워드:** 변형, 데이터셋 바꾸기, CIFAR-10 CNN, 클래스 수, 필터 수, 층 추가, epoch, batch, sparse, SGD, AdamW, weight decay, 증강, RandomFlip, ImageDataGenerator, 정확도 그래프, train_test_split stratify

**(1) MNIST → CIFAR-10 (컬러 32×32×3): 바뀌는 곳은 데이터, `Input` shape, 라벨 squeeze**

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

(X_train, y_train), (X_test, y_test) = cifar10.load_data()
X_train = X_train.astype("float32") / 255.0              # (50000, 32, 32, 3) 이미 채널 있음 → reshape 불필요
X_test = X_test.astype("float32") / 255.0
y_train_onehot = to_categorical(y_train, 10)             # (50000, 1)도 to_categorical은 (50000, 10)으로 처리
y_test_onehot = to_categorical(y_test, 10)

model = Sequential([
    Input(shape=(32, 32, 3)),                            # ← 바뀐 곳
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                                # 16
    Conv2D(128, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                                # 8 → Flatten 8*8*128 = 8192
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train_onehot, validation_split=0.25, epochs=30, batch_size=128,
                    callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
                               ModelCheckpoint("cifar10_cnn2_best.keras", monitor="val_loss", save_best_only=True),
                               ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)])
print(model.evaluate(X_test, y_test_onehot, verbose=0))
```

> CIFAR-10 오분류 시각화에서는 `ax.imshow(X_test[idx])` (cmap 없이, squeeze 불필요). `y_true = y_test.squeeze()` 또는 `np.argmax(y_test_onehot, axis=1)`.

**(2) 원핫 대신 정수 라벨 (sparse)**

```python
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, validation_split=0.25, epochs=30, batch_size=128)   # y_train 정수 그대로
y_true = y_test                                                                          # argmax 불필요
```

**(3) 클래스 수가 다른 문제 (예: 숫자 0~4만, 5클래스)**

```python
import numpy as np
from tensorflow.keras.utils import to_categorical
NUM_CLASSES = 5
mask_tr, mask_te = y_train < NUM_CLASSES, y_test < NUM_CLASSES
X_train, y_train = X_train[mask_tr], y_train[mask_tr]
X_test, y_test = X_test[mask_te], y_test[mask_te]
y_train_onehot = to_categorical(y_train, NUM_CLASSES)
y_test_onehot = to_categorical(y_test, NUM_CLASSES)
# 모델 마지막: Dense(NUM_CLASSES, activation="softmax")
# 이진 분류(예: 숫자 0 vs 나머지): y = (y == 0).astype("float32"), Dense(1, activation="sigmoid"), loss="binary_crossentropy"
```

**(4) 층, 필터 수, 커널, Dropout 바꾸기 (블록 하나 추가)**

```python
model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                                                # 14
    Conv2D(128, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),                                                # 7
    Conv2D(256, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),   # ← 추가
    MaxPooling2D((2, 2)),                                                # 3 (7//2)
    Flatten(),                                                           # 3*3*256 = 2304
    Dense(256, activation="relu"),                                       # ← 128 → 256
    Dropout(0.5),                                                        # ← 0.3 → 0.5
    Dense(10, activation="softmax"),
])
# 28×28에서 MaxPooling을 5번 이상 하면 크기가 0이 되어 오류 → 블록 수 주의 (28→14→7→3→1)
```

**(5) epoch, batch, 검증 비율, 옵티마이저, weight decay 바꾸기**

```python
import tensorflow as tf
model.compile(
    optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),   # weight decay
    # optimizer=tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),        # SGD + momentum
    # optimizer=tf.keras.optimizers.RMSprop(learning_rate=1e-3),
    loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train_onehot,
                    validation_split=0.2,           # 검증 20%
                    epochs=50, batch_size=64,       # epoch, batch 변경
                    callbacks=[early_stopping, checkpoint, reduce_lr])
```

**(6) validation_split 대신 섞어서 나누기 (stratify)**

```python
from sklearn.model_selection import train_test_split
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train_onehot, test_size=0.25,
                                            stratify=y_train_onehot.argmax(1), random_state=42)
history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30, batch_size=128,
                    callbacks=[early_stopping, checkpoint, reduce_lr])
```

> `validation_split`은 **섞기 전 뒤쪽**을 자르므로, 클래스가 정렬된 데이터(예: CSV)에서는 검증 클래스가 치우칩니다. 그럴 땐 위처럼 `train_test_split`.

**(7) 데이터 증강 추가 (모델 안에 넣으면 fit 때만 동작)**

```python
from tensorflow.keras import layers
model = Sequential([
    Input(shape=(28, 28, 1)),
    layers.RandomRotation(0.05),                    # ±18°
    layers.RandomTranslation(0.1, 0.1),             # 상하좌우 10% 이동
    layers.RandomZoom(0.1),
    # 숫자(MNIST)는 RandomFlip 금지 (좌우 반전하면 다른 모양), Fashion/CIFAR는 RandomFlip("horizontal") 가능
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),
    Flatten(), Dense(128, activation="relu"), Dropout(0.3), Dense(10, activation="softmax"),
])
```

**(8) 세 모델을 한 번에 비교하는 표, 그래프**

```python
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras import backend as K

def build_fc():
    return Sequential([Input(shape=(28, 28, 1)), Flatten(),
                       Dense(512, activation="relu"), Dense(10, activation="softmax")])
def build_basic():
    return Sequential([Input(shape=(28, 28, 1)),
                       Conv2D(32, (3, 3)), BatchNormalization(), ReLU(),
                       Conv2D(64, (3, 3)), BatchNormalization(), ReLU(),
                       MaxPooling2D((2, 2)), Flatten(), Dense(128, activation="relu"),
                       Dropout(0.3), Dense(10, activation="softmax")])
def build_deeper():
    return Sequential([Input(shape=(28, 28, 1)),
                       Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
                       Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
                       MaxPooling2D((2, 2)),
                       Conv2D(128, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
                       MaxPooling2D((2, 2)), Flatten(), Dense(128, activation="relu"),
                       Dropout(0.3), Dense(10, activation="softmax")])

X_tr4 = X_train.reshape(-1, 28, 28, 1)            # 세 모델 모두 4차원 입력 (FC는 안에서 Flatten)
X_te4 = X_test.reshape(-1, 28, 28, 1)
rows, hists = [], {}
for name, builder, bs in [("FC", build_fc, 200), ("Basic CNN", build_basic, 200), ("Deeper CNN", build_deeper, 128)]:
    K.clear_session()
    m = builder()
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(X_tr4, y_train_onehot, validation_split=0.25, epochs=30, batch_size=bs, verbose=0,
              callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])
    loss, acc = m.evaluate(X_te4, y_test_onehot, verbose=0)
    rows.append({"model": name, "params": m.count_params(), "epochs": len(h.history["loss"]),
                 "test_loss": round(loss, 4), "test_acc": round(acc, 4)})
    hists[name] = h
print(pd.DataFrame(rows))

for name, h in hists.items():
    plt.plot(h.history["val_loss"], label=name)
plt.xlabel("Epoch"); plt.ylabel("Validation Loss"); plt.legend(); plt.grid(); plt.show()
```

**(9) 학습된 모델 저장, 불러와서 한 장 예측**

```python
import numpy as np
import tensorflow as tf
best = tf.keras.models.load_model("mnist_cnn2_best.keras")      # ModelCheckpoint가 저장한 파일
x = X_test[0:1]                                                  # (1, 28, 28, 1) ← 배치 축 유지
prob = best.predict(x, verbose=0)[0]                             # (10,)
print("예측:", prob.argmax(), "확률:", prob.max(), "정답:", y_test[0])
```

**(10) 첫 번째 conv 필터, feature map 시각화**

```python
import matplotlib.pyplot as plt
import tensorflow as tf

conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
w = conv_layers[0].get_weights()[0]                              # (3, 3, 1, 32)
fig, axes = plt.subplots(4, 8, figsize=(10, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(w[:, :, 0, i], cmap="gray"); ax.axis("off")
plt.suptitle("First Conv2D filters"); plt.show()

feat_model = tf.keras.Model(model.inputs, conv_layers[0].output)  # 첫 conv 출력까지
fmap = feat_model.predict(X_test[0:1], verbose=0)[0]             # (28, 28, 32)
fig, axes = plt.subplots(4, 8, figsize=(10, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(fmap[:, :, i], cmap="viridis"); ax.axis("off")
plt.suptitle("Feature maps of first Conv2D"); plt.show()
```

> `model.inputs`가 없다는 오류(Sequential을 아직 호출 안 함)가 나면 `model.predict(X_test[:1])`를 한 번 실행한 뒤 다시 하세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-3. [CIFAR-10 TensorBoard] 변형 출제 대비 (TensorBoard 옵션, ReduceLROnPlateau, 증강, 다른 데이터셋)

**검색 키워드:** 변형, update_freq batch, ReduceLROnPlateau TensorBoard, learning rate 곡선, 데이터 증강, MNIST TensorBoard, Fashion-MNIST TensorBoard, 혼동행렬 이미지, sparse

**(1) MNIST / Fashion-MNIST CNN(1장 Deeper CNN)에 TensorBoard 붙이기**

```python
import datetime
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Flatten, Dense, Dropout)
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
X_train = X_train.astype("float32").reshape(-1, 28, 28, 1) / 255.0
X_test = X_test.astype("float32").reshape(-1, 28, 28, 1) / 255.0
y_train_onehot, y_test_onehot = to_categorical(y_train, 10), to_categorical(y_test, 10)

model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)),
    Flatten(), Dense(128, activation="relu"), Dropout(0.3), Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

log_dir = "logs/fit/fashion-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
history = model.fit(
    X_train, y_train_onehot, validation_split=0.25, epochs=30, batch_size=128,
    callbacks=[TensorBoard(log_dir=log_dir, histogram_freq=1),
               EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
               ModelCheckpoint("fashion_cnn2_best.keras", monitor="val_loss", save_best_only=True),
               ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)])
print(model.evaluate(X_test, y_test_onehot, verbose=0))
# %tensorboard --logdir logs/fit  → ReduceLROnPlateau가 있으면 epoch_learning_rate 곡선이 계단 모양
```

**(2) batch 단위로 촘촘히 기록, 그래프 이미지 포함**

```python
tensorboard_cb = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,
    update_freq=100,          # 100 batch마다 batch_loss 등 기록 ("batch"면 매 batch)
    write_graph=True,
    write_images=True,        # 가중치를 이미지로
)
```

**(3) 학습률 스케줄을 TensorBoard에서 보기 (LearningRateScheduler)**

```python
import tensorflow as tf
def schedule(epoch, lr):
    return lr if epoch < 10 else lr * 0.9          # 10 epoch 이후 매 epoch 10% 감소
lr_cb = tf.keras.callbacks.LearningRateScheduler(schedule, verbose=1)
# callbacks=[tensorboard_cb, lr_cb, early_stopping, checkpoint]
```

**(4) 증강을 넣은 CIFAR-10 CNN과 원래 모델을 run으로 비교**

```python
from tensorflow.keras import layers

augment = Sequential([
    layers.RandomFlip("horizontal"),           # CIFAR 사물은 좌우 반전 가능
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomRotation(0.05),
], name="augment")

model_aug = Sequential([
    Input(shape=(32, 32, 3)),
    augment,                                   # fit 때만 동작
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(32, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)), Dropout(0.25),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    Conv2D(64, (3, 3), padding="same", use_bias=False), BatchNormalization(), ReLU(),
    MaxPooling2D((2, 2)), Dropout(0.25),
    Flatten(), Dense(128, activation="relu"), Dropout(0.5), Dense(10, activation="softmax"),
])
model_aug.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
log_dir_aug = "logs/fit/augment-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
# CIFAR-10 X_train, y_train(원핫) 준비 후:
# history_aug = model_aug.fit(X_train, y_train, validation_split=0.25, epochs=30, batch_size=128,
#                             callbacks=[TensorBoard(log_dir=log_dir_aug, histogram_freq=1), early_stopping])
```

**(5) 정수 라벨(sparse)로 바꾸기**

```python
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
X_train, X_test = X_train.astype("float32") / 255.0, X_test.astype("float32") / 255.0
# to_categorical 생략, y_train (50000, 1) 그대로
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
```

**(6) 옵티마이저, weight decay, epoch, batch 변경 후 run 이름에 표시**

```python
import tensorflow as tf
LR, WD, BS = 1e-3, 1e-4, 64
model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=LR, weight_decay=WD),
              loss="categorical_crossentropy", metrics=["accuracy"])
log_dir = f"logs/fit/adamw_lr{LR}_wd{WD}_bs{BS}-" + datetime.datetime.now().strftime("%H%M%S")
history = model.fit(X_train, y_train, validation_split=0.25, epochs=40, batch_size=BS,
                    callbacks=[TensorBoard(log_dir=log_dir, histogram_freq=1), early_stopping])
```

**(7) 혼동행렬 그림을 TensorBoard Images 탭에 올리기**

```python
import io
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return tf.expand_dims(tf.image.decode_png(buf.getvalue(), channels=4), 0)   # (1, H, W, 4)

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
cm = confusion_matrix(np.argmax(y_test, axis=1), y_pred)
fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=45)
writer = tf.summary.create_file_writer(log_dir + "/cm")
with writer.as_default():
    tf.summary.image("Confusion Matrix", fig_to_image(fig), step=0)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-4. [LSTM 텍스트] 변형 출제 대비 (SimpleRNN, GRU, Bidirectional, stacked, Reuters, 새 문장 예측)

#### 10-4-1. LSTM → SimpleRNN / GRU로 바꾸기

**검색 키워드:** SimpleRNN 분류, GRU 분류, RNN 바꾸기, LSTM 대신 GRU

**사용처:** "LSTM 대신 SimpleRNN(또는 GRU)으로 바꿔 비교하시오" → **목적:** 층 하나만 바꾸고 나머지 동일

```python
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, GRU, SimpleRNN, Dense

tf.keras.utils.set_random_seed(42)
VOCAB_SIZE, MAX_LEN, EMBED_DIM, UNITS = 10_000, 200, 32, 32
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")

def build_rnn(cell="lstm"):
    rnn_layer = {"simplernn": SimpleRNN(UNITS),      # hₜ = tanh(...) 하나, 파라미터 2,080
                 "gru": GRU(UNITS),                  # update/reset gate 2개, 파라미터 6,336
                 "lstm": LSTM(UNITS)}[cell]          # gate 3개 + cell state, 파라미터 8,320
    model = Sequential([
        Input(shape=(MAX_LEN,)),
        Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
        rnn_layer,
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

rows = []
for cell in ["simplernn", "gru", "lstm"]:
    tf.keras.utils.set_random_seed(42)
    model = build_rnn(cell)
    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    hist = model.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
                     callbacks=[es], verbose=0)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    rows.append({"cell": cell, "params": model.count_params(),
                 "epochs": len(hist.history["loss"]), "test_loss": loss, "test_acc": acc})
print(pd.DataFrame(rows))
# SimpleRNN은 200 스텝에서 기울기 소실로 보통 가장 낮게 나옴
```

> GRU 수식 (참고): zₜ = σ(W_z xₜ + U_z hₜ₋₁ + b_z), rₜ = σ(W_r xₜ + U_r hₜ₋₁ + b_r), h̃ₜ = tanh(W_h xₜ + rₜ ⊙ (U_h hₜ₋₁) + b_h), hₜ = zₜ ⊙ hₜ₋₁ + (1 − zₜ) ⊙ h̃ₜ (Keras 규약). cell state가 없고 게이트가 2개라 LSTM보다 가볍습니다.

#### 10-4-2. Bidirectional LSTM

**검색 키워드:** Bidirectional, 양방향 LSTM, BiLSTM, merge_mode

**사용처:** "양방향 LSTM으로 바꾸시오" → **목적:** 정방향 + 역방향 마지막 hidden을 이어 붙여 앞뒤 문맥 모두 반영

```python
from tensorflow.keras.layers import Bidirectional

bi_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),   # (batch, 200, 32)
    Bidirectional(LSTM(UNITS)),                         # (batch, 64)  merge_mode="concat" 기본
    Dense(1, activation="sigmoid"),                     # (batch, 1)   파라미터 65
])
bi_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
bi_model.summary()      # Bidirectional 16,640 = 2 × 8,320
es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
bi_hist = bi_model.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
                       callbacks=[es], verbose=1)
print("Bi-LSTM test acc:", bi_model.evaluate(X_test, y_test, verbose=0)[1])
# merge_mode="sum"이나 "ave"로 하면 출력이 (batch, 32)
```

#### 10-4-3. LSTM 2층 쌓기 (return_sequences=True, stacked LSTM)

**검색 키워드:** stacked LSTM, multi-layer RNN, return_sequences, LSTM 두 층, 다층 RNN

**사용처:** "LSTM을 2층으로 쌓으시오" → **목적:** 아래층은 모든 시점 출력을 위층에 넘겨야 하므로 `return_sequences=True`

```python
stack_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),   # (batch, 200, 32)
    LSTM(32, return_sequences=True),                    # (batch, 200, 32) ← 모든 시점 출력 (빠뜨리면 shape 오류)
    LSTM(32),                                           # (batch, 32)
    Dense(1, activation="sigmoid"),
])
stack_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
stack_model.summary()   # LSTM 2층 모두 8,320 (두 번째 층 입력 D=32)
```

#### 10-4-4. 마지막 hidden 대신 전체 시점 풀링 (GlobalMaxPooling1D / GlobalAveragePooling1D)

**검색 키워드:** return_sequences 풀링, GlobalAveragePooling1D, GlobalMaxPooling1D, 마지막 hidden 한계

**사용처:** "마지막 hidden state 하나의 한계를 보완하시오" → **목적:** 모든 시점의 hidden을 평균/최대값으로 요약 (mask가 자동 반영됨)

```python
from tensorflow.keras.layers import GlobalAveragePooling1D, GlobalMaxPooling1D, Dropout

pool_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(32, return_sequences=True),        # (batch, 200, 32)
    GlobalAveragePooling1D(),               # (batch, 32)  mask된 PAD 위치는 평균에서 제외
    Dropout(0.2),
    Dense(1, activation="sigmoid"),
])
pool_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

#### 10-4-5. 과적합 억제 (dropout, recurrent_dropout, Dropout 층)

**검색 키워드:** LSTM dropout, recurrent_dropout, RNN 과적합

```python
reg_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(32, dropout=0.2),                  # 입력 연결에 dropout (cuDNN 유지)
    # LSTM(32, recurrent_dropout=0.2)       # hidden→hidden에도 dropout. 단, cuDNN을 못 써서 매우 느려짐
    Dropout(0.3),                           # 분류기 앞 dropout
    Dense(1, activation="sigmoid"),
])
reg_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

#### 10-4-6. Reuters 46-class로 바꾸기 (softmax, sparse_categorical_crossentropy)

**검색 키워드:** Reuters LSTM, 다중 분류 LSTM, 46 클래스, softmax, sparse_categorical_crossentropy

**사용처:** "같은 LSTM으로 Reuters 뉴스(46 클래스)를 분류하시오" → **목적:** 출력층과 손실만 바꿈

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import reuters
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense

tf.keras.utils.set_random_seed(42)
VOCAB_SIZE, MAX_LEN = 10_000, 200
(X_train_r, y_train_r), (X_test_r, y_test_r) = reuters.load_data(num_words=VOCAB_SIZE)
X_train_r = pad_sequences(X_train_r, maxlen=MAX_LEN, padding="post", truncating="post")  # (8982, 200)
X_test_r  = pad_sequences(X_test_r,  maxlen=MAX_LEN, padding="post", truncating="post")  # (2246, 200)
NUM_CLASSES = int(np.max(y_train_r)) + 1                 # 46

r_model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, 32, mask_zero=True),
    LSTM(64),                                            # 클래스가 많아 조금 키움 (32 그대로도 가능)
    Dense(NUM_CLASSES, activation="softmax"),            # (batch, 46) 확률분포
])
r_model.compile(optimizer="adam",
                loss="sparse_categorical_crossentropy",  # 라벨이 정수 0~45 그대로
                metrics=["accuracy"])
es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
r_hist = r_model.fit(X_train_r, y_train_r, validation_split=0.2, epochs=10, batch_size=128,
                     callbacks=[es], verbose=1)
print("Reuters LSTM test acc:", r_model.evaluate(X_test_r, y_test_r, verbose=0)[1])
pred_class = np.argmax(r_model.predict(X_test_r[:5], verbose=0), axis=1)   # 확률 → 클래스 번호
print(pred_class, y_test_r[:5])
# 원핫 라벨(to_categorical)을 쓰면 loss="categorical_crossentropy"
```

#### 10-4-7. 직접 쓴 영어 문장 예측 (raw text → IMDB ID)

**검색 키워드:** 새 리뷰 예측, 문장 입력 예측, raw text predict, word_index 인코딩

**사용처:** "임의의 리뷰 문장을 넣어 긍정/부정을 예측하시오" → **목적:** 학습 때와 같은 규칙(START=1, OOV=2, +3 오프셋, num_words 제한, 같은 padding)으로 인코딩

```python
import re
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

word_index = imdb.get_word_index()

def encode_text(text, vocab_size=10_000, max_len=200):
    words = re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()    # 소문자 + 구두점 제거 + 공백 분리
    ids = [1]                                                   # START 토큰
    for w in words:
        idx = word_index.get(w)
        ids.append(idx + 3 if (idx is not None and idx + 3 < vocab_size) else 2)   # 범위 밖은 OOV=2
    return pad_sequences([ids], maxlen=max_len, padding="post", truncating="post")  # (1, 200)

for s in ["This movie was fantastic, the acting was brilliant and I loved it.",
          "Boring plot, terrible acting. A complete waste of time."]:
    p = lstm_model.predict(encode_text(s), verbose=0)[0, 0]
    print(f"{p:.4f}", "Positive" if p >= 0.5 else "Negative", "|", s)
```

#### 10-4-8. 하이퍼파라미터 변형 모음 (epoch, batch, optimizer, lr, VOCAB_SIZE)

**검색 키워드:** learning rate LSTM, RMSprop, VOCAB_SIZE 변경, epochs 변경, batch 변경

```python
from tensorflow.keras.optimizers import Adam, RMSprop

VOCAB_SIZE = 20_000                       # 어휘 늘리기: load_data(num_words=...)와 Embedding(VOCAB_SIZE, ...) 둘 다 바꿔야 함
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")

model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    LSTM(LSTM_UNITS),
    Dense(1, activation="sigmoid"),
])
model.compile(optimizer=RMSprop(learning_rate=1e-3),     # 또는 Adam(learning_rate=5e-4)
              loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, validation_split=0.2,
                    epochs=20, batch_size=64,              # epoch/batch 변경
                    callbacks=[EarlyStopping(monitor="val_loss", patience=3,
                                             restore_best_weights=True)],
                    verbose=1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-5. [Transformer 텍스트] 변형 출제 대비 (층/헤드/차원, Sinusoidal, CLS, attention 시각화, 다른 데이터)

#### 10-5-1. 인코더 블록 여러 개 쌓기, 헤드/차원 바꾸기 (num_layers, NUM_HEADS, EMBED_DIM, FF_DIM)

**검색 키워드:** encoder 2층, num_layers, heads 4, embed_dim 64, 블록 쌓기, 하이퍼파라미터 변경

**사용처:** "인코더 블록을 2개로, head를 4개로 바꾸시오" → **목적:** 블록을 반복 호출. mask는 각 블록의 `compute_mask`로 자동 전달

```python
def build_classifier_v2(num_classes, num_layers=2, embed_dim=64, num_heads=4, ff_dim=128,
                        max_len=MAX_LEN, vocab_size=VOCAB_SIZE, dropout=0.1):
    # embed_dim은 num_heads로 나누어떨어져야 함 (key_dim = embed_dim // num_heads)
    assert embed_dim % num_heads == 0
    inputs = keras.Input(shape=(max_len,), dtype="int32")
    x = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)(inputs)    # (B, T, embed_dim)
    for _ in range(num_layers):                                              # 블록 num_layers개
        x = TransformerEncoder(embed_dim, num_heads, ff_dim, dropout=dropout)(x)
    x = MaskedGlobalMaxPooling1D()(x)                                        # (B, embed_dim)
    x = layers.Dropout(0.2)(x)
    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)

tf.keras.utils.set_random_seed(42)
model_v2 = build_classifier_v2(num_classes=2, num_layers=2, embed_dim=64, num_heads=4, ff_dim=128)
model_v2.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                 loss="binary_crossentropy", metrics=["accuracy"])
model_v2.summary()
hist_v2 = model_v2.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
                       callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                                restore_best_weights=True)])
print("v2 IMDB acc:", model_v2.evaluate(X_test, y_test, verbose=0)[1])
```

#### 10-5-2. MAX_LEN, VOCAB_SIZE 바꾸기

**검색 키워드:** MAX_LEN 변경 Transformer, VOCAB_SIZE 변경, 시퀀스 길이 바꾸기

**사용처:** "시퀀스 길이를 300으로" → **목적:** 전역 변수를 바꾸고 **데이터 패딩부터 다시** 실행 (`TokenAndPositionEmbedding`의 `max_len`도 같이 바뀌어야 함)

```python
MAX_LEN = 300            # build_classifier가 전역 MAX_LEN을 쓰므로 바꾼 뒤 다시 생성
VOCAB_SIZE = 20000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(X_test,  maxlen=MAX_LEN, padding="post", truncating="post")
imdb_model = build_classifier(num_classes=2)        # 새 MAX_LEN, VOCAB_SIZE 반영
imdb_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# attention 메모리는 T²에 비례: 200 → 300이면 score 행렬이 2.25배
```

#### 10-5-3. 학습형 위치 임베딩 → 사인/코사인 위치 인코딩 (Sinusoidal positional encoding)

**검색 키워드:** sinusoidal positional encoding 텍스트, TokenAndSinusoidalEmbedding, 위치 인코딩 바꾸기

**사용처:** "위치 임베딩을 sinusoidal positional encoding으로 바꾸시오" → **목적:** 학습 파라미터 없는 고정 위치 벡터 사용 (6장 IK 실습 방식과 같은 공식)

```python
class TokenAndSinusoidalEmbedding(layers.Layer):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.supports_masking = True
        self.token_embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        positions = np.arange(max_len)[:, np.newaxis]                              # (T, 1)
        div_term = np.exp(np.arange(0, embed_dim, 2) * (-np.log(10000.0) / embed_dim))  # (d/2,)
        pe = np.zeros((max_len, embed_dim), dtype="float32")
        pe[:, 0::2] = np.sin(positions * div_term)                                 # 짝수 차원
        pe[:, 1::2] = np.cos(positions * div_term)                                 # 홀수 차원
        self.pe = keras.ops.convert_to_tensor(pe[np.newaxis, ...])                 # (1, T, d)

    def call(self, inputs):
        return self.token_embedding(inputs) + self.pe       # 길이가 정확히 max_len이어야 함

    def compute_mask(self, inputs, mask=None):
        return keras.ops.not_equal(inputs, 0)

def build_classifier_sin(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenAndSinusoidalEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)(inputs)   # 파라미터 320,000 (위치 0)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
    x = MaskedGlobalMaxPooling1D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = (layers.Dense(1, activation="sigmoid")(x) if num_classes == 2
               else layers.Dense(num_classes, activation="softmax")(x))
    return keras.Model(inputs, outputs)
```

#### 10-5-4. [CLS] 토큰으로 분류 (BERT 방식)

**검색 키워드:** CLS 토큰, classification token, BERT 방식 분류, 첫 토큰 출력

**사용처:** "풀링 대신 [CLS] 토큰 출력으로 분류하시오" → **목적:** 맨 앞에 학습 가능한 벡터를 붙이고 인코더 출력의 0번 위치를 분류기에 넣음

```python
class TokenPosEmbeddingWithCLS(layers.Layer):
    """[CLS] 벡터를 맨 앞에 붙임. (B, T) → (B, T+1, d), mask (B, T+1)"""
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.supports_masking = True
        self.embed_dim = embed_dim
        self.token_embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.position_embedding = layers.Embedding(max_len + 1, embed_dim)    # CLS 자리 +1

    def build(self, input_shape):
        self.cls = self.add_weight(shape=(1, 1, self.embed_dim), initializer="zeros",
                                   trainable=True, name="cls")

    def call(self, inputs):
        b = keras.ops.shape(inputs)[0]
        tok = self.token_embedding(inputs)                                      # (B, T, d)
        cls = keras.ops.broadcast_to(self.cls, (b, 1, self.embed_dim))          # (B, 1, d)
        x = keras.ops.concatenate([cls, tok], axis=1)                           # (B, T+1, d)
        positions = keras.ops.arange(0, keras.ops.shape(x)[1], 1)
        return x + self.position_embedding(positions)

    def compute_mask(self, inputs, mask=None):
        real = keras.ops.not_equal(inputs, 0)                                   # (B, T)
        cls_mask = keras.ops.ones_like(real[:, :1])                             # CLS는 항상 True
        return keras.ops.concatenate([cls_mask, real], axis=1)                  # (B, T+1)

class TakeCLS(layers.Layer):
    """0번(CLS) 위치만 꺼냄. mask를 받아서 버림 (출력에는 시간축이 없으므로)"""
    def call(self, inputs, mask=None):
        return inputs[:, 0, :]

def build_classifier_cls(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenPosEmbeddingWithCLS(MAX_LEN, VOCAB_SIZE, EMBED_DIM)(inputs)        # (B, 201, 32)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)                     # (B, 201, 32)
    x = TakeCLS()(x)                                                            # CLS 위치 → (B, 32)
    x = layers.Dropout(0.2)(x)
    outputs = (layers.Dense(1, activation="sigmoid")(x) if num_classes == 2
               else layers.Dense(num_classes, activation="softmax")(x))
    return keras.Model(inputs, outputs)
```

#### 10-5-5. Pre-LN 인코더 블록 (LayerNorm을 앞에)

**검색 키워드:** Pre-LN, Pre-LayerNorm, Post-LN 차이, norm_first

**사용처:** "Pre-LN 구조로 바꾸시오" → **목적:** x + Sublayer(LN(x)) 형태. 깊게 쌓을 때 학습이 안정적

```python
class TransformerEncoderPreLN(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.supports_masking = True
        self.attention = layers.MultiHeadAttention(num_heads=num_heads,
                                                   key_dim=embed_dim // num_heads, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, mask=None):
        attention_mask = None if mask is None else keras.ops.expand_dims(mask, axis=1)
        h = self.norm1(inputs)                                                  # 먼저 정규화
        x = inputs + self.dropout1(self.attention(h, h, attention_mask=attention_mask))
        return x + self.dropout2(self.ffn(self.norm2(x)))                       # 마지막에 LN 없음

    def compute_mask(self, inputs, mask=None):
        return mask
```

#### 10-5-6. Attention 가중치 시각화 (return_attention_scores)

**검색 키워드:** attention map, attention 시각화, return_attention_scores, heatmap, 어떤 단어에 집중

**사용처:** "학습된 모델의 attention 가중치를 그리시오" → **목적:** 학습된 임베딩, 인코더 층을 꺼내 `return_attention_scores=True`로 다시 호출

```python
# imdb_model 학습 후 실행
from tensorflow.keras.datasets import imdb as imdb_ds
emb_layer = [l for l in imdb_model.layers if isinstance(l, TokenAndPositionEmbedding)][0]
enc_layer = [l for l in imdb_model.layers if isinstance(l, TransformerEncoder)][0]

sample = X_test[:1]                                            # (1, 200)
x_emb = emb_layer(sample)                                      # (1, 200, 32)
m = emb_layer.compute_mask(sample)                             # (1, 200)
_, scores = enc_layer.attention(x_emb, x_emb,
                                attention_mask=keras.ops.expand_dims(m, 1),
                                return_attention_scores=True)
scores = keras.ops.convert_to_numpy(scores)[0]                 # (heads=2, 200, 200)

n = min(int(np.sum(sample != 0)), 30)                          # 앞 30개 실제 토큰만
word_index = imdb_ds.get_word_index()
index_word = {i + 3: w for w, i in word_index.items()}
index_word.update({1: "<S>", 2: "<UNK>"})
words = [index_word.get(int(t), "?") for t in sample[0, :n]]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for h in range(2):
    axes[h].imshow(scores[h, :n, :n], cmap="viridis")
    axes[h].set_xticks(range(n)); axes[h].set_xticklabels(words, rotation=90, fontsize=7)
    axes[h].set_yticks(range(n)); axes[h].set_yticklabels(words, fontsize=7)
    axes[h].set_title(f"Head {h} (query=행, key=열)")
plt.tight_layout(); plt.show()
```

#### 10-5-7. 원핫 라벨로 Reuters 학습 (to_categorical + categorical_crossentropy)

**검색 키워드:** to_categorical Reuters, categorical_crossentropy, 원핫 라벨

```python
from tensorflow.keras.utils import to_categorical
y_train_oh = to_categorical(y_train_r, NUM_CLASSES)            # (8982, 46)
y_test_oh  = to_categorical(y_test_r, NUM_CLASSES)

reuters_oh = build_classifier(num_classes=NUM_CLASSES)
reuters_oh.compile(optimizer="adam", loss="categorical_crossentropy",
                   metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")])
reuters_oh.fit(X_train_r, y_train_oh, validation_split=0.2, epochs=10, batch_size=128,
               callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                        restore_best_weights=True)])
print(reuters_oh.evaluate(X_test_r, y_test_oh, verbose=0))     # [loss, acc, top5]
```

#### 10-5-8. Reuters 혼동행렬, 분류 리포트

**검색 키워드:** Reuters confusion matrix, classification_report 46, 다중 분류 평가

```python
from sklearn.metrics import confusion_matrix, classification_report
pred_r = np.argmax(reuters_model.predict(X_test_r, verbose=0), axis=1)
cm = confusion_matrix(y_test_r, pred_r, labels=range(NUM_CLASSES))
plt.figure(figsize=(10, 9))
plt.imshow(np.log1p(cm), cmap="Blues")                          # 불균형이 커서 log 스케일
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Reuters confusion (log1p)")
plt.colorbar(); plt.show()
print(classification_report(y_test_r, pred_r, zero_division=0))
```

#### 10-5-9. 옵티마이저, lr, epoch, batch 바꾸기 (AdamW, warmup 없이)

**검색 키워드:** AdamW Transformer, learning rate 변경, weight decay, epochs batch 변경

```python
imdb_model = build_classifier(num_classes=2)
imdb_model.compile(optimizer=keras.optimizers.AdamW(learning_rate=5e-4, weight_decay=1e-4),
                   loss="binary_crossentropy", metrics=["accuracy"])
imdb_history = imdb_model.fit(X_train, y_train, validation_split=0.2,
                              epochs=20, batch_size=64,
                              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                                       restore_best_weights=True)])
```

#### 10-5-10. 같은 모델로 IMDB 대신 다른 텍스트 (직접 문장 → TextVectorization)

**검색 키워드:** TextVectorization Transformer, 문자열 데이터 분류, 원문 텍스트, 직접 토큰화

**사용처:** "문자열 리스트(CSV의 text 열)를 받아 분류하시오" → **목적:** `TextVectorization`이 0=PAD, 1=OOV로 정수화하므로 그대로 mask와 호환

```python
texts = ["great movie, loved it", "terrible plot and bad acting",
         "wonderful performance", "boring and too long"]          # 예시. 실제로는 df["text"].tolist()
labels = np.array([1, 0, 1, 0])

vectorizer = layers.TextVectorization(max_tokens=VOCAB_SIZE,          # 0=PAD, 1=[UNK] 포함
                                      output_mode="int",
                                      output_sequence_length=MAX_LEN) # 자동으로 뒤에 0 패딩, 자르기
vectorizer.adapt(texts)                                               # 반드시 train 텍스트로만
X_txt = vectorizer(np.array(texts)).numpy()                           # (4, MAX_LEN) int
print(X_txt.shape, X_txt[0][:10])

txt_model = build_classifier(num_classes=2)
txt_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
txt_model.fit(X_txt, labels, epochs=5, verbose=0)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-6. [ViT 전이학습] 변형 출제 대비 (데이터 양, 백본 고정, 다른 체크포인트, 다른 데이터셋)

#### 10-6-1. 학습 데이터 양, epoch, batch, lr 바꾸기

**검색 키워드:** ViT 데이터 늘리기, epochs 늘리기, batch size 8, learning rate 변경

```python
N_TRAIN, N_VAL, BATCH, EPOCHS, LR = 2000, 500, 16, 5, 3e-5     # 바꿀 값

train_data = dataset["train"].select(range(N_TRAIN)).map(transform)
val_data = dataset["test"].select(range(N_VAL)).map(transform)

def to_tf_dataset(data, batch=BATCH, shuffle=True):
    pixel_values = np.stack([x["pixel_values"][0] for x in data])
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices(({"pixel_values": pixel_values}, labels))
    if shuffle:
        ds = ds.shuffle(len(labels), seed=42)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

train_tfds = to_tf_dataset(train_data)
val_tfds = to_tf_dataset(val_data, shuffle=False)               # 검증은 섞지 않아도 됨

model = TFViTForImageClassification.from_pretrained(
    checkpoint, num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
history = model.fit(train_tfds, validation_data=val_tfds, epochs=EPOCHS, callbacks=[es])
```

#### 10-6-2. 백본 고정 (linear probing, model.vit.trainable = False)

**검색 키워드:** freeze backbone, 백본 고정, linear probe, trainable False, 헤드만 학습

**사용처:** "사전학습 백본은 고정하고 분류 헤드만 학습하시오" → **목적:** 학습 파라미터를 7,690개로 줄여 빠르고 과적합이 적음

```python
model = TFViTForImageClassification.from_pretrained(
    checkpoint, num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False)
model.vit.trainable = False                       # 백본(TFViTMainLayer) 고정. compile '전에' 설정
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),   # 헤드만 학습하므로 lr을 키워도 됨
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
model.summary()                                   # Trainable params: 7,690
hist_probe = model.fit(train_tfds, validation_data=val_tfds, epochs=3)

# fine-tuning vs linear probe 비교 그래프
plt.plot(history.history["val_accuracy"], label="Fine-tuning (all)")
plt.plot(hist_probe.history["val_accuracy"], label="Linear probe (head only)")
plt.xlabel("Epoch"); plt.ylabel("Val Acc"); plt.legend(); plt.grid(True); plt.show()
```

#### 10-6-3. HF datasets 없이 keras.datasets CIFAR-10 + on-the-fly 전처리 (메모리 절약)

**검색 키워드:** keras cifar10 ViT, tf.image.resize 224, 전처리 직접, channels first transpose, 메모리 절약

**사용처:** `load_dataset`이 안 되거나 많은 장수를 쓸 때 → **목적:** 배치마다 224로 resize, 정규화, 채널 우선 변환을 tf.data 안에서 수행 (processor와 같은 정규화)

```python
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import numpy as np
from transformers import TFViTForImageClassification

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()   # (50000,32,32,3) uint8
y_train, y_test = y_train.ravel().astype("int32"), y_test.ravel().astype("int32")

def preprocess(img, label):
    img = tf.image.resize(tf.cast(img, tf.float32), (224, 224))   # bilinear resize (processor와 같은 크기)
    img = (img / 255.0 - 0.5) / 0.5                               # mean 0.5, std 0.5 정규화 → [-1, 1]
    img = tf.transpose(img, [2, 0, 1])                            # (224,224,3) → (3,224,224) 채널 우선
    return {"pixel_values": img}, label

def make_ds(x, y, n, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((x[:n], y[:n]))
    if shuffle:
        ds = ds.shuffle(n, seed=42)
    return ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)

train_tfds = make_ds(x_train, y_train, 5000, shuffle=True)        # 5,000장도 메모리 부담 없음
val_tfds = make_ds(x_test, y_test, 1000, shuffle=False)

model = TFViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k", num_labels=10,
    ignore_mismatched_sizes=True, use_safetensors=False)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
history = model.fit(train_tfds, validation_data=val_tfds, epochs=3)
```

#### 10-6-4. 다른 사전학습 체크포인트 (vit-base-patch16-224, vit-large, Auto 클래스)

**검색 키워드:** 다른 사전학습 모델, google/vit-base-patch16-224, vit-large, TFAutoModelForImageClassification, AutoImageProcessor

**사용처:** "다른 사전학습 모델로 바꾸시오" → **목적:** 체크포인트 문자열만 바꾸고 processor도 **같은 체크포인트**에서 불러옴

```python
from transformers import AutoImageProcessor, TFAutoModelForImageClassification

# 예시 (TF 가중치 tf_model.h5가 있는 체크포인트여야 use_safetensors=False로 로드 가능)
# "google/vit-base-patch16-224"       : ImageNet-21K 사전학습 + ImageNet-1K fine-tuning (1000-class 헤드 → 반드시 ignore_mismatched_sizes=True)
# "google/vit-base-patch32-224-in21k" : 패치 32 → 토큰 7×7+1 = 50개, 더 빠름
# "google/vit-large-patch16-224-in21k": ViT-Large (24층, 1024차원, 약 3억 파라미터) → batch를 4~8로
checkpoint = "google/vit-base-patch16-224"
processor = AutoImageProcessor.from_pretrained(checkpoint)        # 체크포인트마다 mean/std가 다를 수 있음
model = TFAutoModelForImageClassification.from_pretrained(
    checkpoint, num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False)
# 이후 transform/to_tf_dataset/compile/fit 은 5-3과 동일 (processor 변수만 새 것으로)
# TF 가중치가 없는 체크포인트면 from_pt=True (torch 필요) 를 써야 함
```

#### 10-6-5. 라벨 이름 붙이기 (id2label, label2id)

**검색 키워드:** id2label, label2id, config 라벨 이름

```python
label_names = dataset["train"].features["label"].names
id2label = {i: n for i, n in enumerate(label_names)}
label2id = {n: i for i, n in enumerate(label_names)}
model = TFViTForImageClassification.from_pretrained(
    checkpoint, num_labels=10, id2label=id2label, label2id=label2id,
    ignore_mismatched_sizes=True, use_safetensors=False)
print(model.config.id2label[3])        # 'cat'
```

#### 10-6-6. 다른 데이터셋: CIFAR-100, Fashion-MNIST, MNIST (흑백 → RGB)

**검색 키워드:** CIFAR-100 ViT, fine_label, Fashion-MNIST ViT, MNIST ViT, 흑백 이미지 RGB 변환, convert RGB

**사용처:** "ViT로 CIFAR-100(또는 Fashion-MNIST)을 분류하시오" → **목적:** 열 이름, 클래스 수, 채널 수만 맞추면 나머지는 동일

```python
# ── CIFAR-100: 열 이름 "img", 라벨 "fine_label"(100개) ──
ds100 = load_dataset("cifar100")
def transform100(example):
    inputs = processor(images=example["img"], return_tensors="np")
    inputs["label"] = example["fine_label"]                 # to_tf_dataset이 "label"을 읽으므로 이름 맞춤
    return inputs
train_data = ds100["train"].select(range(1000)).map(transform100)
val_data = ds100["test"].select(range(200)).map(transform100)
NUM_LABELS = ds100["train"].features["fine_label"].num_classes    # 100

# ── Fashion-MNIST / MNIST: 열 이름 "image", 흑백(1채널) → RGB(3채널)로 변환해야 함 ──
dsf = load_dataset("fashion_mnist")                        # MNIST는 load_dataset("mnist")
def transform_gray(example):
    rgb = example["image"].convert("RGB")                  # (28, 28) L 모드 → (28, 28, 3)
    inputs = processor(images=rgb, return_tensors="np")    # → (1, 3, 224, 224)
    inputs["label"] = example["label"]
    return inputs
train_data = dsf["train"].select(range(1000)).map(transform_gray)
val_data = dsf["test"].select(range(200)).map(transform_gray)
NUM_LABELS = 10

train_tfds = to_tf_dataset(train_data)
val_tfds = to_tf_dataset(val_data)
model = TFViTForImageClassification.from_pretrained(
    checkpoint, num_labels=NUM_LABELS, ignore_mismatched_sizes=True, use_safetensors=False)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
history = model.fit(train_tfds, validation_data=val_tfds, epochs=3)
```

#### 10-6-7. 혼동행렬 (ViT 예측)

**검색 키워드:** ViT confusion matrix, 혼동행렬 CIFAR-10

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# 5-4-6의 y_true, y_pred 사용
cm = confusion_matrix(y_true, y_pred, labels=range(10))
ConfusionMatrixDisplay(cm, display_labels=label_names).plot(xticks_rotation=45, cmap="Blues")
plt.show()
```

#### 10-6-8. 손실을 HF 내부 손실로 (compile에 loss 생략)

**검색 키워드:** HF 내부 loss, compile loss 생략, labels 전달

```python
# Transformers TF 모델은 입력 dict에 "labels"가 있으면 내부에서 손실을 계산함 → compile에서 loss 생략 가능
def to_tf_dataset_labels(data):
    pixel_values = np.stack([x["pixel_values"][0] for x in data])
    labels = np.asarray([x["label"] for x in data], dtype=np.int32)
    return (tf.data.Dataset.from_tensor_slices({"pixel_values": pixel_values, "labels": labels})
            .shuffle(len(labels), seed=42).batch(16))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5))     # loss 없음
model.fit(to_tf_dataset_labels(train_data), epochs=1)
# 노트북 방식(손실 명시 + (x, y) 튜플)이 정확도 metric을 바로 볼 수 있어 시험에서는 그쪽이 안전
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-7. [IK Transformer] 변형 출제 대비 (TIME_STEPS, 층/헤드, 학습형 위치, LSTM/MLP 비교, q_in 입력 추가)

#### 10-7-1. TIME_STEPS 바꾸기 (10, 20, 60)

**검색 키워드:** TIME_STEPS 변경, 윈도우 길이 변경, sequence length IK

**사용처:** "윈도우 길이를 10으로 바꾸시오" → **목적:** 윈도우를 다시 만들고 PE 층도 새 길이로 (6-7-2의 `build_ik_model`, `fit_eval` 재사용)

```python
# 셀 5(표준화)까지 실행한 상태에서: 표준화된 2D 배열을 다시 만들어 둠
Xtr2 = scaler_X.transform(X_train_raw).astype("float32"); Ytr2 = scaler_Y.transform(Y_train_raw).astype("float32")
Xva2 = scaler_X.transform(X_val_raw).astype("float32");   Yva2 = scaler_Y.transform(Y_val_raw).astype("float32")
Xte2 = scaler_X.transform(X_test_raw).astype("float32");  Yte2 = scaler_Y.transform(Y_test_raw).astype("float32")

results = {}
for T in [10, 30]:
    a, b = create_sequences(Xtr2, Ytr2, T)
    c, d = create_sequences(Xva2, Yva2, T)
    e, f = create_sequences(Xte2, Yte2, T)
    keras.utils.set_random_seed(42)
    m = build_ik_model(pool="last", time_steps=T)                 # PE도 길이 T로 생성됨
    mae_j, _ = fit_eval(m, a, b, c, d, e, f, epochs=30)
    results[f"T={T}"] = np.append(mae_j, mae_j.mean())
print(pd.DataFrame(results, index=[c_.replace("_out", "") for c_ in joint_columns] + ["overall"]).round(4))
```

#### 10-7-2. 인코더 층 수, head, 차원 바꾸기

**검색 키워드:** encoder 3층, heads 8, embed_dim 128, IK 하이퍼파라미터

```python
keras.utils.set_random_seed(42)
model_big = build_ik_model(pool="last", embed_dim=128, num_heads=8, ff_dim=256, num_layers=3, lr=1e-4)
model_big.summary()                         # embed_dim은 num_heads의 배수여야 함 (128 / 8 = 16)
mae_big, hist_big = fit_eval(model_big)
print("overall MAE:", mae_big.mean().round(4))
```

#### 10-7-3. 사인 위치 인코딩 → 학습형 위치 임베딩 (LearnedPositionalEmbedding)

**검색 키워드:** learned positional embedding IK, 학습형 위치 임베딩, Embedding(max_len, d)

**사용처:** "위치 인코딩을 학습 가능한 위치 임베딩으로 바꾸시오" → **목적:** 4장 텍스트 실습 방식 (위치 index → 학습 벡터)

```python
class LearnedPositionalEmbedding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        self.position_embedding = layers.Embedding(max_len, embed_dim)    # 파라미터 max_len × d = 30 × 64 = 1,920

    def call(self, inputs):
        positions = keras.ops.arange(0, keras.ops.shape(inputs)[1], 1)    # [0..T-1]
        return inputs + self.position_embedding(positions)                # (B, T, d) + (T, d)

inputs = keras.Input(shape=(TIME_STEPS, 6))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(TIME_STEPS, EMBED_DIM)(x)                  # ← 이 줄만 바뀜
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = layers.Lambda(lambda t: t[:, -1, :])(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.1)(x)
outputs = layers.Dense(6)(x)
model_lpe = keras.Model(inputs, outputs)
model_lpe.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="mse", metrics=["mae"])
mae_lpe, _ = fit_eval(model_lpe)
print("learned PE overall MAE:", mae_lpe.mean().round(4))
```

#### 10-7-4. Transformer 대신 LSTM, MLP(마지막 pose만)로 비교

**검색 키워드:** LSTM IK, MLP IK 비교, baseline 비교, 마지막 pose만, L11 IK MLP

**사용처:** "같은 데이터로 LSTM(또는 MLP)과 비교하시오" → **목적:** 같은 분할, 같은 스케일러로 공정하게 비교

```python
def build_lstm_ik(time_steps=TIME_STEPS):
    inputs = keras.Input(shape=(time_steps, 6))
    x = layers.LSTM(64)(inputs)                       # (B, 64) 마지막 hidden
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(6)(x)
    m = keras.Model(inputs, outputs)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return m

def build_mlp_last_pose(time_steps=TIME_STEPS):
    # 시퀀스를 쓰지 않고 마지막 pose 하나만 입력 (L11 MLP IK와 같은 방식)
    inputs = keras.Input(shape=(time_steps, 6))
    x = layers.Lambda(lambda t: t[:, -1, :])(inputs)  # (B, 6)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(6)(x)
    m = keras.Model(inputs, outputs)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return m

compare = {}
for name, builder in [("Transformer", lambda: build_ik_model("last")),
                      ("LSTM", build_lstm_ik),
                      ("MLP(last pose)", build_mlp_last_pose)]:
    keras.utils.set_random_seed(42)
    mae_j, _ = fit_eval(builder(), epochs=30)
    compare[name] = np.append(mae_j, mae_j.mean())
print(pd.DataFrame(compare, index=[c.replace("_out", "") for c in joint_columns] + ["overall"]).round(4))
```

#### 10-7-5. 입력에 q_in 추가 (12개 특성)

**검색 키워드:** q_in 입력 추가, 12 features, 입력 특성 추가, 실제 관절각 입력

**사용처:** "입력에 q1_in~q6_in을 추가하시오" → **목적:** 입력 열과 `Input(shape=(T, 12))`만 바꿈

```python
pose_columns = ["x", "y", "z", "yaw", "pitch", "roll",
                "q1_in", "q2_in", "q3_in", "q4_in", "q5_in", "q6_in"]      # 12개
X = df[pose_columns].values.astype("float32")
NUM_FEATURES = X.shape[1]                                                    # 12
# 이후 셀 4~6(분할, 표준화, 윈도우)을 그대로 다시 실행하고, 모델 입력만 바꿈:
inputs = keras.Input(shape=(TIME_STEPS, NUM_FEATURES))                       # (B, 30, 12)
x = layers.Dense(EMBED_DIM)(inputs)                                          # 12 → 64
# ... 나머지 동일
```

> 참고 (직접 계산): 이 데이터의 test 구간에서 `q_in`과 `q_out`의 평균 절대 차이는 관절마다 약 **0.05 rad**입니다. `q_in`은 정답에 작은 잡음이 섞인 값이라 입력에 넣으면 문제가 거의 풀려 버립니다. 노트북이 pose만 쓰는 이유이기도 합니다. 시험에서 시키면 추가하되 이 점을 해석에 적으세요.

#### 10-7-6. 손실 바꾸기 (Huber, MAE), lr, batch

**검색 키워드:** Huber loss IK, mae loss, learning rate 변경 IK

```python
inputs = keras.Input(shape=(TIME_STEPS, 6))
x = layers.Dense(EMBED_DIM)(inputs)
x = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = layers.Lambda(lambda t: t[:, -1, :])(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.1)(x)
outputs = layers.Dense(6)(x)
model_h = keras.Model(inputs, outputs)
model_h.compile(optimizer=keras.optimizers.Adam(learning_rate=3e-4),
                loss=keras.losses.Huber(delta=1.0),        # 큰 오차에 덜 민감 (또는 loss="mae")
                metrics=["mae"])
history_h = model_h.fit(X_train, Y_train, validation_data=(X_val, Y_val),
                        epochs=100, batch_size=256,          # batch 키우면 epoch당 step 감소
                        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                                 restore_best_weights=True)])
```

#### 10-7-7. 각도를 sin/cos로 예측 (각도 주기성 처리)

**검색 키워드:** 각도 sin cos 예측, angle wrap, arctan2, 주기성, 각도 오차

**사용처:** "각도의 주기성을 고려해 예측하시오" → **목적:** −π와 π가 같은 방향인 문제를 sin/cos 12개 출력으로 처리 후 `arctan2`로 복원

```python
# 목표: 6개 각도 → [sin q1..q6, cos q1..q6] 12개 (이미 −1~1 범위라 Y 스케일러 불필요)
def angle_to_sincos(q):
    return np.concatenate([np.sin(q), np.cos(q)], axis=1).astype("float32")   # (N, 12)

Ysc_train = angle_to_sincos(Y_train_raw)
Ysc_val = angle_to_sincos(Y_val_raw)
Ysc_test = angle_to_sincos(Y_test_raw)
Xs_tr = scaler_X.transform(X_train_raw).astype("float32")
Xs_va = scaler_X.transform(X_val_raw).astype("float32")
Xs_te = scaler_X.transform(X_test_raw).astype("float32")
a, b = create_sequences(Xs_tr, Ysc_train, TIME_STEPS)
c, d = create_sequences(Xs_va, Ysc_val, TIME_STEPS)
e, f = create_sequences(Xs_te, Ysc_test, TIME_STEPS)

inputs = keras.Input(shape=(TIME_STEPS, 6))
x = layers.Dense(EMBED_DIM)(inputs)
x = SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
x = layers.Lambda(lambda t: t[:, -1, :])(x)
x = layers.Dense(64, activation="relu")(x)
outputs = layers.Dense(12, activation="tanh")(x)                  # sin, cos 범위 −1~1
model_sc = keras.Model(inputs, outputs)
model_sc.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss="mse")
model_sc.fit(a, b, validation_data=(c, d), epochs=30, batch_size=64,
             callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                      restore_best_weights=True)])

p = model_sc.predict(e, verbose=0)
q_pred = np.arctan2(p[:, :6], p[:, 6:])                           # (N, 6) −π ~ π
q_true = np.arctan2(f[:, :6], f[:, 6:])
diff = np.angle(np.exp(1j * (q_pred - q_true)))                   # 각도 차이를 −π ~ π로 감음
print("wrapped MAE per joint:", np.abs(diff).mean(axis=0).round(4))
# 주의: q6처럼 범위가 ±2π인 관절은 q와 q±2π가 같은 sin/cos가 되어 원래 값으로 1:1 복원되지 않음
```

#### 10-7-8. 데이터 일부만 써서 빠르게 (시간 부족할 때)

**검색 키워드:** 데이터 줄이기, subset, 빠른 실험, 시간 절약

```python
# 셀 3 다음에 넣기: 앞 60,000행만 사용 (분할 비율은 그대로)
X, Y = X[:60000], Y[:60000]
# 또는 학습 윈도우 일부만: X_train, Y_train = X_train[::5], Y_train[::5]  (5개 중 1개)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-8. [시계열 Decoder] 변형 출제 대비 (lookback/horizon 변경, create_all_windows 분할, seasonal baseline 등)

#### 10-8-1. 변형 A. Look-back과 horizon 바꾸기 (예: 과거 48 → 미래 12, 과거 168 → 미래 48)

`MODEL_LEN`, Lambda, 추론 함수가 모두 `CONTEXT_LEN`/`PRED_LEN` 변수로 쓰여 있어 **맨 위 두 줄만** 바꾸면 됩니다. Last-Value baseline 인덱스도 `CONTEXT_LEN − 1`이라 자동으로 맞습니다.

```python
CONTEXT_LEN = 48                                       # 과거 48시간
PRED_LEN = 12                                          # 미래 12시간
MODEL_LEN = CONTEXT_LEN + PRED_LEN - 1                 # 59

X_train, y_train = create_decoder_sequences(train_scaled, CONTEXT_LEN, PRED_LEN)   # (12194-60+1, 59, 1)
X_val, y_val = create_decoder_sequences(val_scaled, CONTEXT_LEN, PRED_LEN)
X_test, y_test = create_decoder_sequences(test_scaled, CONTEXT_LEN, PRED_LEN)

inputs = keras.Input(shape=(MODEL_LEN, 1))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(MODEL_LEN, EMBED_DIM)(x)              # max_len도 MODEL_LEN으로
x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
all_predictions = layers.Dense(1)(x)
backbone = keras.Model(inputs, all_predictions)
forecast_outputs = layers.Lambda(lambda x: x[:, -PRED_LEN:, :])(all_predictions)
model = keras.Model(inputs, forecast_outputs)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
# @tf.function 추론 함수는 PRED_LEN/CONTEXT_LEN 전역값을 쓰므로 새로 정의(셀 재실행)해야 반영됨
```

#### 10-8-2. 변형 B. create_all_windows 방식으로 분할 (전체에서 윈도우 생성 후 정답 구간으로 split)

전체 시계열에서 윈도우를 한 번에 만든 뒤, **정답 구간(target_start ~ target_end)이 각 split 안에 완전히 들어가는 윈도우만** 고릅니다. 스케일러는 여전히 train 구간에만 fit합니다. val/test 윈도우의 입력(과거 96개)은 앞 split 값을 써도 되므로 윈도우 수가 조금 늘어납니다(val, test 각각 2,494 → 2,590, 직접 계산).

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

def create_all_windows(features, target, input_len, pred_len):
    X, y, target_starts, target_ends = [], [], [], []
    max_start = len(features) - input_len - pred_len + 1
    for input_start in range(max_start):
        target_start = input_start + input_len
        target_end = target_start + pred_len
        X.append(features[input_start:target_start])
        y.append(target[target_start:target_end, 0])
        target_starts.append(target_start)
        target_ends.append(target_end)
    return (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32),
            np.asarray(target_starts), np.asarray(target_ends))

n = len(ot)
train_end, val_end = int(n * 0.70), int(n * 0.85)
scaler = StandardScaler().fit(ot[:train_end])          # train 구간만
ot_scaled = scaler.transform(ot).astype('float32')     # (17420, 1)

# decoder-only용으로 쓰려면 input_len = CONTEXT_LEN + PRED_LEN − 1 이 아니라,
# 과거 96 / 미래 24 윈도우를 만든 뒤 teacher-forcing 입력을 이어 붙임
X_all, y_all, ts, te = create_all_windows(ot_scaled, ot_scaled, CONTEXT_LEN, PRED_LEN)   # (N, 96, 1), (N, 24)
train_mask = te <= train_end
val_mask = (ts >= train_end) & (te <= val_end)
test_mask = (ts >= val_end) & (te <= n)

def to_decoder_input(X_past, y_future):                # (N, 96, 1) + (N, 24) → (N, 119, 1)
    return np.concatenate([X_past, y_future[:, :-1, None]], axis=1)

X_train = to_decoder_input(X_all[train_mask], y_all[train_mask]); y_train = y_all[train_mask][..., None]
X_val = to_decoder_input(X_all[val_mask], y_all[val_mask]);       y_val = y_all[val_mask][..., None]
X_test = to_decoder_input(X_all[test_mask], y_all[test_mask]);    y_test = y_all[test_mask][..., None]
print(X_train.shape, X_val.shape, X_test.shape)       # (12075, 119, 1) (2590, 119, 1) (2590, 119, 1)
```

#### 10-8-3. 변형 C. Seasonal Naive baseline (24시간 전 같은 시각) 추가 비교

```python
seasonal_pred = X_test[:, CONTEXT_LEN - PRED_LEN:CONTEXT_LEN, 0]   # 과거 마지막 24개 = 하루 전 같은 시각 값 (N, 24)
seasonal_real = scaler.inverse_transform(seasonal_pred.reshape(-1, 1)).reshape(seasonal_pred.shape)
print('Seasonal Naive MAE (°C):', mean_absolute_error(y_test_real.ravel(), seasonal_real.ravel()))
# 직접 계산: Norm MSE 0.0757, Norm MAE 0.2056, MSE 5.2795, MAE 1.7162 (Last-Value 1.4597보다 나쁨)
```

#### 10-8-4. 변형 D. Seasonal anchor로 residual 학습 (r = x(t+k) − x(t+k−24))

```python
# 학습 target: 미래 − 하루 전 같은 시각 값
season_tr = X_train[:, CONTEXT_LEN - PRED_LEN:CONTEXT_LEN, :]      # (N, 24, 1)
season_va = X_val[:, CONTEXT_LEN - PRED_LEN:CONTEXT_LEN, :]
y_train_sres = y_train - season_tr
y_val_sres = y_val - season_va
history = model.fit(X_train, y_train_sres, validation_data=(X_val, y_val_sres),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])

# 추론: step마다 anchor가 다름 (x(t+1+step−24) = 버퍼의 위치 CONTEXT_LEN − PRED_LEN + step)
def ar_seasonal_residual(backbone, past_batch):
    B = past_batch.shape[0]
    buf = np.zeros((B, MODEL_LEN, 1), dtype='float32'); buf[:, :CONTEXT_LEN] = past_batch
    anchor = past_batch[:, CONTEXT_LEN - PRED_LEN:, 0]               # (B, 24)
    preds = np.zeros((B, PRED_LEN), dtype='float32')
    for s in range(PRED_LEN):
        r = backbone(buf, training=False).numpy()[:, CONTEXT_LEN - 1 + s, 0]
        v = anchor[:, s] + r
        preds[:, s] = v
        if s < PRED_LEN - 1:
            buf[:, CONTEXT_LEN + s, 0] = v
    return preds
```

#### 10-8-5. 변형 E. 블록 수, head 수, 차원 바꾸기 (for 문으로 N개 쌓기)

```python
NUM_BLOCKS = 4                                         # 2 → 4
EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT = 128, 8, 256, 0.1   # key_dim = 128 // 8 = 16

inputs = keras.Input(shape=(MODEL_LEN, 1))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(MODEL_LEN, EMBED_DIM)(x)
for _ in range(NUM_BLOCKS):
    x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
all_predictions = layers.Dense(1)(x)
backbone = keras.Model(inputs, all_predictions, name='decoder_only_backbone')
forecast_outputs = layers.Lambda(lambda x: x[:, -PRED_LEN:, :])(all_predictions)
model = keras.Model(inputs, forecast_outputs, name='decoder_only_forecaster')
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
```

#### 10-8-6. 변형 F. Learned PE 대신 Sinusoidal positional encoding

PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d)). 학습 파라미터 없음.

```python
import numpy as np
import keras
from keras import layers

class SinusoidalPositionalEncoding(layers.Layer):
    def __init__(self, max_len, embed_dim):
        super().__init__()
        pos = np.arange(max_len)[:, None]                              # (L, 1)
        i = np.arange(embed_dim)[None, :]                              # (1, D)
        angle = pos / np.power(10000, (2 * (i // 2)) / embed_dim)      # (L, D)
        pe = np.zeros((max_len, embed_dim), dtype='float32')
        pe[:, 0::2] = np.sin(angle[:, 0::2])
        pe[:, 1::2] = np.cos(angle[:, 1::2])
        self.pe = keras.ops.convert_to_tensor(pe)                      # 상수

    def call(self, inputs):
        T = keras.ops.shape(inputs)[1]
        return inputs + self.pe[:T]

# 모델에서 교체
# x = SinusoidalPositionalEncoding(MODEL_LEN, EMBED_DIM)(x)
```

#### 10-8-7. 변형 G. 다변량 입력 decoder (입력 7채널, 예측 OT) — teacher forcing 학습만

자기회귀 추론에서는 미래 보조변수 값을 알 수 없어 그대로는 생성할 수 없습니다. 보조변수를 쓰려면 L19_05 encoder-decoder 구조(8장)를 쓰는 것이 교안 방식입니다. 시험에서 "teacher-forced 평가만" 요구할 때만 아래를 씁니다.

```python
CHANNELS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
vals = df[CHANNELS].values.astype('float32')
sc_all = StandardScaler().fit(vals[:train_end])
tr_all = sc_all.transform(vals[:train_end])

def create_mv_decoder_sequences(values, context_len=96, pred_len=24, target_idx=-1):
    total_len = context_len + pred_len
    X, Y = [], []
    for i in range(len(values) - total_len + 1):
        w = values[i:i + total_len]
        X.append(w[:-1])                               # (119, 7)
        Y.append(w[context_len:, [target_idx]])        # (24, 1): OT 열만 (리스트 인덱싱으로 축 유지)
    return np.array(X, 'float32'), np.array(Y, 'float32')

X_tr_mv, y_tr_mv = create_mv_decoder_sequences(tr_all)
inputs = keras.Input(shape=(MODEL_LEN, len(CHANNELS)))  # 마지막 축만 7로
```

#### 10-8-8. 변형 H. 손실을 MAE/Huber로, 학습률, patience, batch 바꾸기

```python
model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
              loss=keras.losses.Huber(delta=1.0),      # 또는 loss='mae'
              metrics=['mae', 'mse'])
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=50, batch_size=128, shuffle=False, callbacks=[early_stopping])
```

#### 10-8-9. 변형 I. Horizon별 MAE 그래프, 여러 샘플 예측 그래프, RMSE

```python
err = np.abs(y_pred_real - y_test_real)                # (N, 24)
plt.figure(figsize=(7, 4))
plt.plot(range(1, PRED_LEN + 1), err.mean(axis=0), 'o-', label='Transformer')
plt.plot(range(1, PRED_LEN + 1), np.abs(last_value_real - y_test_real).mean(axis=0), 's--', label='Last Value')
plt.xlabel('Horizon (hour)'); plt.ylabel('MAE (°C)'); plt.legend(); plt.grid(True); plt.show()

print('RMSE (°C):', np.sqrt(real_mse))

fig, axes = plt.subplots(2, 2, figsize=(12, 6))
for ax, idx in zip(axes.ravel(), [0, 500, 1000, 2000]):
    past = scaler.inverse_transform(X_test[idx, :CONTEXT_LEN]).ravel()
    ax.plot(np.arange(-CONTEXT_LEN + 1, 1), past, label='Past')
    ax.plot(np.arange(1, PRED_LEN + 1), y_test_real[idx], label='True')
    ax.plot(np.arange(1, PRED_LEN + 1), y_pred_real[idx], label='Pred')
    ax.axvline(0, ls='--'); ax.set_title(f'sample {idx}'); ax.legend(); ax.grid(True)
plt.tight_layout(); plt.show()
```

#### 10-8-10. 변형 J. 최고 모델 저장 (ModelCheckpoint, Lambda 포함 모델)

```python
ckpt = keras.callbacks.ModelCheckpoint('decoder_best.weights.h5', monitor='val_loss',
                                       save_best_only=True, save_weights_only=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, batch_size=64,
                    shuffle=False, callbacks=[early_stopping, ckpt])
model.load_weights('decoder_best.weights.h5')          # 구조를 코드로 다시 만든 뒤 가중치만 로드 (Lambda 직렬화 문제 회피)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-9. [시계열 Enc-Dec] 변형 출제 대비 (보조변수 바꾸기, OT 포함, Direct 버전, 층 수, 시간 특성)

#### 10-9-1. 변형 A. 보조변수 일부만 사용 (예: HUFL, MUFL, LUFL 3개)

`aux_columns`만 바꾸면 encoder 입력 shape `(96, len(aux_columns))`가 자동으로 바뀝니다.

```python
aux_columns = ['HUFL', 'MUFL', 'LUFL']                 # 6 → 3
aux = df[aux_columns].values.astype('float32')         # (17420, 3)
aux_scaler = StandardScaler()
aux_train = aux_scaler.fit_transform(aux[:train_end])
aux_val = aux_scaler.transform(aux[train_end:val_end])
aux_test = aux_scaler.transform(aux[val_end:])
X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(aux_train, ot_train, CONTEXT_LEN, PRED_LEN)
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(aux_val, ot_val, CONTEXT_LEN, PRED_LEN)
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(aux_test, ot_test, CONTEXT_LEN, PRED_LEN)
encoder_inputs = keras.Input(shape=(CONTEXT_LEN, len(aux_columns)), name='encoder_inputs')   # (B, 96, 3)
# 이후 모델 구성 셀(셀 8)부터 다시 실행
```

#### 10-9-2. 변형 B. Encoder에 과거 OT까지 포함 (7채널 context)

```python
enc_columns = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
enc_vals = df[enc_columns].values.astype('float32')    # (17420, 7)
enc_scaler = StandardScaler().fit(enc_vals[:train_end])
enc_train = enc_scaler.transform(enc_vals[:train_end])
enc_val = enc_scaler.transform(enc_vals[train_end:val_end])
enc_test = enc_scaler.transform(enc_vals[val_end:])

X_enc_train, X_dec_train, y_train, y_train_res = create_sequences(enc_train, ot_train, CONTEXT_LEN, PRED_LEN)
X_enc_val, X_dec_val, y_val, y_val_res = create_sequences(enc_val, ot_val, CONTEXT_LEN, PRED_LEN)
X_enc_test, X_dec_test, y_test, y_test_res = create_sequences(enc_test, ot_test, CONTEXT_LEN, PRED_LEN)

encoder_inputs = keras.Input(shape=(CONTEXT_LEN, len(enc_columns)), name='encoder_inputs')   # (B, 96, 7)
# 셀 8부터 다시 실행 (encoder_projection은 7 → 64)
```

#### 10-9-3. 변형 C. Residual 대신 Direct target (encoder-decoder Direct)

```python
history = model.fit([X_enc_train, X_dec_train], y_train,              # residual이 아니라 절대값
                    validation_data=([X_enc_val, X_dec_val], y_val),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])

@tf.function(reduce_retracing=True)
def autoregressive_forecast_batch_direct(aux_past, ot_past):
    aux_past = tf.cast(aux_past, tf.float32)
    ot_past = tf.cast(ot_past, tf.float32)
    encoded_context = encoder_model(aux_past, training=False)
    batch_size = tf.shape(ot_past)[0]
    buffer = tf.concat([ot_past, tf.zeros((batch_size, PRED_LEN - 1, 1), dtype=tf.float32)], axis=1)
    predictions = []
    for step in range(PRED_LEN):
        out = decoder_model([buffer, encoded_context], training=False)
        pos = CONTEXT_LEN - 1 + step
        next_value = out[:, pos:pos + 1, :]                           # baseline을 더하지 않음
        predictions.append(next_value)
        if step < PRED_LEN - 1:
            ip = CONTEXT_LEN + step
            buffer = tf.concat([buffer[:, :ip, :], next_value, buffer[:, ip + 1:, :]], axis=1)
    return tf.concat(predictions, axis=1)
```

#### 10-9-4. 변형 D. Encoder/Decoder 블록 수를 N개로 (for 문)

```python
NUM_ENC, NUM_DEC = 3, 3

encoder_inputs = keras.Input(shape=(CONTEXT_LEN, len(aux_columns)), name='encoder_inputs')
encoder_projection = layers.Dense(EMBED_DIM)
encoder_position = LearnedPositionalEmbedding(CONTEXT_LEN, EMBED_DIM)
enc = encoder_position(encoder_projection(encoder_inputs))
encoder_blocks = [EncoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT) for _ in range(NUM_ENC)]
for blk in encoder_blocks:
    enc = blk(enc)
encoder_outputs = enc

decoder_inputs = keras.Input(shape=(DECODER_LEN, 1), name='decoder_inputs')
decoder_projection = layers.Dense(EMBED_DIM)
decoder_position = LearnedPositionalEmbedding(DECODER_LEN, EMBED_DIM)
dec = decoder_position(decoder_projection(decoder_inputs))
decoder_blocks = [DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT) for _ in range(NUM_DEC)]
for blk in decoder_blocks:
    dec = blk(dec, encoder_outputs)
residual_head = layers.Dense(1)
all_residuals = residual_head(dec)
forecast_residuals = layers.Lambda(lambda x: x[:, -PRED_LEN:, :])(all_residuals)
model = keras.Model([encoder_inputs, decoder_inputs], forecast_residuals)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])

# inference decoder도 같은 블록 리스트로
encoder_model = keras.Model(encoder_inputs, encoder_outputs)
decoder_sequence_input = keras.Input(shape=(DECODER_LEN, 1))
encoded_context_input = keras.Input(shape=(CONTEXT_LEN, EMBED_DIM))
d = decoder_position(decoder_projection(decoder_sequence_input))
for blk in decoder_blocks:
    d = blk(d, encoded_context_input)
decoder_model = keras.Model([decoder_sequence_input, encoded_context_input], residual_head(d))
```

#### 10-9-5. 변형 E. Look-back/horizon 바꾸기 (예: 168 → 48)

```python
CONTEXT_LEN = 168                                      # 1주일
PRED_LEN = 48                                          # 2일
DECODER_LEN = CONTEXT_LEN + PRED_LEN - 1               # 215
# create_sequences → 셀 8 모델 → 셀 10 inference 모델 → 셀 11 @tf.function 함수 순서로 전부 다시 실행
# (LearnedPositionalEmbedding(CONTEXT_LEN), (DECODER_LEN), encoded_context_input shape도 자동 반영)
```

#### 10-9-6. 변형 F. 시간 특성(hour, dayofweek)을 encoder에 추가

```python
df['date'] = pd.to_datetime(df['date'])
df['hour_sin'] = np.sin(2 * np.pi * df['date'].dt.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['date'].dt.hour / 24)
df['dow_sin'] = np.sin(2 * np.pi * df['date'].dt.dayofweek / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['date'].dt.dayofweek / 7)

aux_columns = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
aux = df[aux_columns].values.astype('float32')         # (17420, 10)
# 이후 셀 3(스케일링)부터 다시 실행. encoder_inputs shape = (96, 10)
```

#### 10-9-7. 변형 G. 하이퍼파라미터 (EMBED_DIM 128, heads 8, lr, batch, patience)

```python
EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT = 128, 8, 256, 0.2
# encoded_context_input = keras.Input(shape=(CONTEXT_LEN, EMBED_DIM)) 도 128로 자동 반영 (셀 10 재실행)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=3e-4), loss='mse', metrics=['mae'])
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-10. [시계열 Patch] 변형 출제 대비 (PATCH_LEN/STRIDE, 비채널독립, Direct target, RevIN 레이어 등)

#### 10-10-1. 변형 A. PATCH_LEN, STRIDE 바꾸기 (예: 24 / 12 → 7 patch, 겹침 없는 16 / 16 → 6 patch)

모델 입력 shape, PE 길이가 `N_PATCHES`, `PATCH_LEN` 변수로 쓰여 있어 두 줄만 바꾸고 patch 셀부터 다시 실행합니다.

```python
PATCH_LEN = 24
STRIDE = 12
N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1       # 7

X_train_patch = create_patches(X_train, PATCH_LEN, STRIDE)   # (12075, 7, 24)
X_val_patch = create_patches(X_val, PATCH_LEN, STRIDE)
X_test_patch = create_patches(X_test, PATCH_LEN, STRIDE)

inputs = keras.Input(shape=(N_PATCHES, PATCH_LEN))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = layers.Flatten()(x)                                # (B, 7×64 = 448)
outputs = layers.Dense(PRED_LEN)(x)
model = keras.Model(inputs, outputs, name='univariate_patch_transformer')
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
```

여러 설정을 한 번에 비교:

```python
import pandas as pd

def run_patch_experiment(patch_len, stride, epochs=100):
    keras.utils.set_random_seed(42)
    n_p = (LOOKBACK - patch_len) // stride + 1
    tr, va, te = (create_patches(X_train, patch_len, stride), create_patches(X_val, patch_len, stride),
                  create_patches(X_test, patch_len, stride))
    inp = keras.Input(shape=(n_p, patch_len))
    h = layers.Dense(EMBED_DIM)(inp)
    h = LearnedPositionalEmbedding(n_p, EMBED_DIM)(h)
    h = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(h)
    h = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(h)
    out = layers.Dense(PRED_LEN)(layers.Flatten()(h))
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
    m.fit(tr, y_train_res[..., 0], validation_data=(va, y_val_res[..., 0]), epochs=epochs, batch_size=64,
          shuffle=False, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
    pred = X_test[:, -1, 0][:, None] + m.predict(te, batch_size=512, verbose=0)
    pr = scaler.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
    return {'PATCH_LEN': patch_len, 'STRIDE': stride, 'N_PATCHES': n_p, 'params': m.count_params(),
            'MAE (°C)': mean_absolute_error(y_test_real.ravel(), pr.ravel())}

rows = [run_patch_experiment(p, s) for p, s in [(16, 8), (16, 16), (8, 4), (24, 12)]]
print(pd.DataFrame(rows).round(4))
```

#### 10-10-2. 변형 B. 반복문 없는 patching을 모델 안에서 (tf.signal.frame, 원시 시계열 입력)

모델 입력을 `(B, 96, 1)` 원시 윈도우로 받고, 모델 안에서 patch를 만듭니다.

```python
import tensorflow as tf

class Patchify(layers.Layer):
    def __init__(self, patch_len, stride):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride

    def call(self, x):                                 # (B, T, 1)
        x = x[..., 0]                                  # (B, T)
        return tf.signal.frame(x, self.patch_len, self.stride, axis=1)   # (B, N, P)

inputs = keras.Input(shape=(LOOKBACK, 1))
x = Patchify(PATCH_LEN, STRIDE)(inputs)                # (B, 11, 16)
x = layers.Dense(EMBED_DIM)(x)
x = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
outputs = layers.Dense(PRED_LEN)(layers.Flatten()(x))
model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
model.fit(X_train, y_train_res[..., 0], validation_data=(X_val, y_val_res[..., 0]),
          epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
```

#### 10-10-3. 변형 C. Channel-mixing (채널 독립 아님): patch에 7채널을 이어 붙여 token 하나 = 16×7 값

CI와 비교하는 대조 실험입니다. 채널 사이 정보를 token 안에서 섞고, OT 하나만 예측합니다.

```python
def to_channel_mixing_inputs(X_patch):                 # (B, C, N, P) → (B, N, C·P)
    B, C, N, P = X_patch.shape
    return np.transpose(X_patch, (0, 2, 1, 3)).reshape(B, N, C * P).astype('float32')

X_train_mix = to_channel_mixing_inputs(X_train_patch)  # (12075, 11, 112)
X_val_mix = to_channel_mixing_inputs(X_val_patch)
X_test_mix = to_channel_mixing_inputs(X_test_patch)
OT_IDX = CHANNELS.index('OT')

inputs = keras.Input(shape=(N_PATCHES, NUM_CHANNELS * PATCH_LEN))
x = layers.Dense(EMBED_DIM)(inputs)
x = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
outputs = layers.Dense(PRED_LEN)(layers.Flatten()(x))  # OT residual 24개
model_mix = keras.Model(inputs, outputs, name='channel_mixing_patch_transformer')
model_mix.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
model_mix.fit(X_train_mix, y_train_res[:, :, OT_IDX], validation_data=(X_val_mix, y_val_res[:, :, OT_IDX]),
              epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
pred_ot = X_test[:, -1, OT_IDX][:, None] + model_mix.predict(X_test_mix, batch_size=512)
pred_ot_real = pred_ot * scaler.scale_[OT_IDX] + scaler.mean_[OT_IDX]
```

#### 10-10-4. 변형 D. Residual 대신 Direct target (미래값 자체 예측)

```python
# FS1
history = model.fit(X_train_patch, y_train[..., 0], validation_data=(X_val_patch, y_val[..., 0]),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
y_pred = model.predict(X_test_patch, batch_size=512)   # baseline을 더하지 않음
```

#### 10-10-5. 변형 E. Flatten 대신 GlobalAveragePooling1D 또는 마지막 token head

```python
x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
x = layers.GlobalAveragePooling1D()(x)                 # (B, 64): patch 평균. 출력 Dense 파라미터 64×24+24 = 1,560
# 또는 x = layers.Lambda(lambda t: t[:, -1, :])(x)    # 마지막 patch token만
outputs = layers.Dense(PRED_LEN)(x)
```

#### 10-10-6. 변형 F. RevIN을 Keras 레이어로 (학습 가능한 affine γ, β 포함, 원 논문 방식)

노트북은 NumPy 전처리 방식입니다. 아래는 모델 안에서 정규화와 역정규화를 하는 방식입니다. FS1 단변량 입력 `(B, 96, 1)` 기준, Direct target(절대값)을 원래 단위(또는 global 표준화 단위) 그대로 학습합니다.

```python
import keras
from keras import layers, ops

class RevIN(layers.Layer):
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.eps, self.affine = eps, affine
        if affine:
            self.gamma = self.add_weight(shape=(num_channels,), initializer='ones', name='gamma')
            self.beta = self.add_weight(shape=(num_channels,), initializer='zeros', name='beta')

    def normalize(self, x):                            # x: (B, T, C)
        self.mean = ops.mean(x, axis=1, keepdims=True)                   # (B, 1, C)
        self.std = ops.sqrt(ops.var(x, axis=1, keepdims=True) + self.eps)
        x = (x - self.mean) / self.std
        if self.affine:
            x = x * self.gamma + self.beta
        return x

    def denormalize(self, y):                          # y: (B, H, C)
        if self.affine:
            y = (y - self.beta) / (self.gamma + self.eps)
        return y * self.std + self.mean

class RevINPatchModel(keras.Model):
    def __init__(self):
        super().__init__()
        self.revin = RevIN(1)
        self.proj = layers.Dense(EMBED_DIM)
        self.pos = LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)
        self.enc1 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
        self.enc2 = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
        self.flat = layers.Flatten()
        self.head = layers.Dense(PRED_LEN)

    def call(self, x, training=None):                  # x: (B, 96, 1)
        z = self.revin.normalize(x)                    # (B, 96, 1)
        patches = ops.stack([z[:, s:s + PATCH_LEN, 0]
                             for s in range(0, LOOKBACK - PATCH_LEN + 1, STRIDE)], axis=1)   # (B, 11, 16)
        h = self.pos(self.proj(patches))
        h = self.enc2(self.enc1(h, training=training), training=training)
        out = self.head(self.flat(h))                  # (B, 24)
        out = ops.expand_dims(out, -1)                 # (B, 24, 1)
        return self.revin.denormalize(out)[..., 0]     # (B, 24) 입력과 같은 단위

model_revin = RevINPatchModel()
model_revin.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
model_revin.fit(X_train, y_train[..., 0], validation_data=(X_val, y_val[..., 0]),
                epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
```

#### 10-10-7. 변형 G. 채널 일부만 사용 / 모든 채널 성능 표

```python
CHANNELS = ['HUFL', 'MUFL', 'LUFL', 'OT']              # 4채널
# 셀 2부터 다시 실행 (NUM_CHANNELS = 4, OT_IDX = 3 자동)

# 모든 채널 MAE (표준화 단위) 표
per_channel = {ch: mean_absolute_error(y_test[:, :, i].ravel(), y_pred[:, :, i].ravel())
               for i, ch in enumerate(CHANNELS)}
print(pd.Series(per_channel).round(4))
```

#### 10-10-8. 변형 H. Horizon별 MAE, 여러 샘플 그래프, Last-Value와 같이

```python
err_model = np.abs(y_pred_ot_real - y_test_ot_real).mean(axis=0)               # (24,)
lv = np.repeat(X_test[:, -1, OT_IDX][:, None], PRED_LEN, axis=1) * ot_scale + ot_mean
err_lv = np.abs(lv - y_test_ot_real).mean(axis=0)
plt.figure(figsize=(7, 4))
plt.plot(range(1, PRED_LEN + 1), err_model, 'o-', label='Patch Transformer')
plt.plot(range(1, PRED_LEN + 1), err_lv, 's--', label='Last Value')
plt.xlabel('Horizon (hour)'); plt.ylabel('MAE (°C)'); plt.legend(); plt.grid(True); plt.show()
```

#### 10-10-9. 변형 I. Look-back / horizon 바꾸기 (예: 336 → 96)

```python
LOOKBACK = 336                                         # 2주
PRED_LEN = 96                                          # 4일
N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1       # (336 − 16) // 8 + 1 = 41
# create_windows → patch → (CI) → 모델 셀 순서로 다시 실행. create_patches는 전역 LOOKBACK을 쓰므로 자동 반영
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-11. [I-JEPA] 변형 출제 대비 (데이터셋, mask 비율, 차원, 다중 target, MAE, fine-tuning, sklearn probe)

**검색 키워드:** 변형, Fashion-MNIST I-JEPA, MNIST JEPA, CIFAR-100, 다중 target block, multi-block, mask ratio, MAE 변형, pixel 복원, fine-tuning, kNN, LogisticRegression, t-SNE

#### 10-11-1. 데이터셋 바꾸기: Fashion-MNIST / MNIST (흑백 28×28)
흑백은 채널이 1이고 `extract_patches`는 4차원 입력이 필요하므로 `expand_dims`를 합니다. 28은 4로 나누어떨어져 grid 7×7 = 49 patch, patch 차원 4·4·1 = 16. 시각화는 `cmap="gray"`로 바꿉니다. 나머지 클래스 정의, 손실, 학습 루프는 그대로입니다.

```python
# ── 셀 0, 1 대체 ──
IMAGE_SIZE = 28
PATCH_SIZE = 4
CHANNELS = 1                                         # 흑백
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE                 # 7
NUM_PATCHES = GRID_SIZE * GRID_SIZE                  # 49
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * CHANNELS       # 16

(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()   # MNIST면 keras.datasets.mnist
x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)   # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)     # (10000, 28, 28, 1)
# y는 이미 (N,) 이므로 squeeze 불필요 (해도 무방)

# dummy 입력도 채널 1로
dummy_images = tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, CHANNELS))

# visualize_mask 안의 imshow는 image.squeeze(), cmap="gray"로:
def visualize_mask(image, target_indices):
    masked = image.copy()
    for idx in target_indices:
        r, c = idx // GRID_SIZE, idx % GRID_SIZE
        masked[r*PATCH_SIZE:(r+1)*PATCH_SIZE, c*PATCH_SIZE:(c+1)*PATCH_SIZE] = 0.0
    plt.figure(figsize=(8, 3))
    for i, (img, t) in enumerate([(image, "Original"), (masked, "Context encoder"), (image, "Target encoder: full image")]):
        plt.subplot(1, 3, i + 1); plt.imshow(img.squeeze(), cmap="gray"); plt.title(t); plt.axis("off")
    plt.tight_layout(); plt.show()
```
PATCH_SIZE를 7로 하면 grid 4×4 = 16 patch, 이때 `TARGET_BLOCK = 2`처럼 grid보다 작게 해야 합니다(`max_start = grid − block ≥ 0`).

#### 10-11-2. CIFAR-100 (100 class)
사전학습은 같고, 데이터 로드와 probe 출력만 바꿉니다.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar100.load_data(label_mode="fine")   # 100 class
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train, y_test = y_train.squeeze(), y_test.squeeze()

def train_linear_probe(train_features, train_labels, test_features, test_labels, num_classes=100):
    classifier = keras.Sequential([
        layers.Input(shape=(train_features.shape[1],)),
        layers.Dense(num_classes),                               # 10 → 100
    ])
    classifier.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-2),
                       loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                       metrics=["accuracy"])
    history = classifier.fit(train_features, train_labels, validation_split=0.2,
                             epochs=PROBE_EPOCHS, batch_size=128, verbose=0)
    _, test_acc = classifier.evaluate(test_features, test_labels, verbose=0)
    return history, test_acc
```

#### 10-11-3. 모델 크기 바꾸기 (EMBED_DIM, NUM_HEADS, depth, FF_DIM)
상수만 바꾸면 됩니다. 조건: `EMBED_DIM % NUM_HEADS == 0`(key_dim = EMBED_DIM // NUM_HEADS). 바꾼 뒤에는 **셀 7(모델 생성)부터 다시** 실행합니다.

```python
EMBED_DIM = 128       # 64 → 128
NUM_HEADS = 8         # 128 / 8 = 16
FF_DIM = 256          # 보통 2~4 × EMBED_DIM
ENCODER_DEPTH = 4     # 블록 4개

online_encoder = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
target_encoder = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
predictor = JEPAPredictor(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM)
# (이하 셀 7의 build, set_weights, 셀 11의 optimizer 새로 생성)
```

#### 10-11-4. 마스크 비율(mask ratio) 직접 지정: 무작위 patch 마스킹 (MAE식)
"target을 전체의 r%로" 같은 문제. block 대신 무작위 patch를 고릅니다. 비율이 고정이면 shape도 고정입니다.

```python
def sample_random_indices(num_patches=NUM_PATCHES, mask_ratio=0.25):
    num_target = int(num_patches * mask_ratio)            # 64 × 0.25 = 16
    perm = np.random.permutation(num_patches)             # 0~63 무작위 순서
    target = np.sort(perm[:num_target]).astype(np.int32)  # 앞 16개 = target
    context = np.sort(perm[num_target:]).astype(np.int32) # 나머지 48개 = context
    return context, target

# 학습 루프에서 sample_block_indices() 대신:
# context_indices, target_indices = sample_random_indices(mask_ratio=0.25)
```

#### 10-11-5. 직사각형 target block (가로 h × 세로 w)

```python
def sample_rect_block(grid_size=GRID_SIZE, block_h=2, block_w=4):
    row = np.random.randint(0, grid_size - block_h + 1)
    col = np.random.randint(0, grid_size - block_w + 1)
    target = np.array([r * grid_size + c
                       for r in range(row, row + block_h)
                       for c in range(col, col + block_w)], dtype=np.int32)   # 8개
    context = np.setdiff1d(np.arange(grid_size * grid_size), target).astype(np.int32)   # 차집합
    return context, target
```

#### 10-11-6. 다중 target block (공식 I-JEPA처럼 target 4개)
공식 I-JEPA는 target block 여러 개(보통 4개)를 뽑고, context에서는 모든 target을 뺍니다. loss는 block별 loss의 평균입니다. 블록이 겹칠 수 있어 context 길이가 매번 달라지므로 eager 모드(노트북 방식)로 돌립니다.

```python
def sample_multi_block_indices(grid_size=GRID_SIZE, block_size=2, num_targets=4):
    targets = []
    for _ in range(num_targets):
        row = np.random.randint(0, grid_size - block_size + 1)
        col = np.random.randint(0, grid_size - block_size + 1)
        t = np.array([r * grid_size + c
                      for r in range(row, row + block_size)
                      for c in range(col, col + block_size)], dtype=np.int32)
        targets.append(t)                                         # 각 (block_size²,)
    union = np.unique(np.concatenate(targets))                    # 모든 target 합집합
    context = np.setdiff1d(np.arange(grid_size * grid_size), union).astype(np.int32)
    return context, targets                                       # context (가변,), targets: 배열 리스트


def compute_multi_block_loss(images, context_indices, target_list, training=True):
    patches = patchify(images)
    context_repr = online_encoder(patches, context_indices, training=training)
    target_full = tf.stop_gradient(target_encoder(patches, all_indices, training=False))   # 한 번만 계산
    losses, cosines = [], []
    for t in target_list:                                         # block마다 예측
        target_repr = tf.gather(target_full, t, axis=1)
        pred = predictor(context_repr, t, training=training)
        pn = tf.math.l2_normalize(pred, axis=-1)
        tn = tf.math.l2_normalize(target_repr, axis=-1)
        losses.append(tf.reduce_mean(tf.square(pn - tn)))
        cosines.append(tf.reduce_mean(tf.reduce_sum(pn * tn, axis=-1)))
    return tf.add_n(losses) / len(losses), tf.add_n(cosines) / len(cosines)   # 평균


# 학습 루프 교체 부분
for epoch in range(SSL_EPOCHS):
    losses, cosines = [], []
    for images in ssl_dataset:
        context_indices, target_list = sample_multi_block_indices(block_size=2, num_targets=4)
        with tf.GradientTape() as tape:
            loss, cosine = compute_multi_block_loss(images, context_indices, target_list)
        variables = online_encoder.trainable_variables + predictor.trainable_variables
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        update_target_encoder(online_encoder, target_encoder)
        losses.append(float(loss)); cosines.append(float(cosine))
    print(f"Epoch {epoch+1} loss={np.mean(losses):.5f} cosine={np.mean(cosines):.4f}")
```

#### 10-11-7. JEPA 대신 MAE식 pixel 복원 목표 (비교 실험)
"latent 대신 pixel을 예측하도록 바꿔라" 문제. predictor 출력에 Dense(PATCH_DIM)을 붙여 target patch pixel을 MSE로 맞춥니다. target encoder, EMA는 필요 없습니다.

```python
pixel_head = layers.Dense(PATCH_DIM)                     # 64 → 48 (patch pixel)
_ = pixel_head(tf.zeros((1, 1, EMBED_DIM)))              # build

mae_optimizer = keras.optimizers.Adam(learning_rate=SSL_LR)

def compute_pixel_loss(images, context_indices, target_indices, training=True):
    patches = patchify(images)                                            # (B, 64, 48)
    context_repr = online_encoder(patches, context_indices, training=training)
    pred = predictor(context_repr, target_indices, training=training)     # (B, 9, 64)
    pred_pixels = pixel_head(pred)                                        # (B, 9, 48)
    true_pixels = tf.gather(patches, target_indices, axis=1)              # (B, 9, 48) 정답 pixel
    return tf.reduce_mean(tf.square(pred_pixels - true_pixels))

for epoch in range(SSL_EPOCHS):
    losses = []
    for images in ssl_dataset:
        ctx, tgt = sample_block_indices()
        with tf.GradientTape() as tape:
            loss = compute_pixel_loss(images, ctx, tgt)
        variables = (online_encoder.trainable_variables + predictor.trainable_variables
                     + pixel_head.trainable_variables)
        mae_optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        losses.append(float(loss))
    print(f"[pixel] Epoch {epoch+1} loss={np.mean(losses):.5f}")
# 이후 extract_features(online_encoder, ...) + train_linear_probe 로 JEPA와 비교
```
이 실험은 online_encoder, predictor를 **새로 만든 뒤**(셀 7 다시 실행) 돌려야 JEPA 결과와 섞이지 않습니다.

#### 10-11-8. 손실 바꾸기: cosine loss, smooth L1

```python
# (a) cosine loss: 1 − cos  (L2 정규화 MSE와 같은 방향, 스케일만 다름)
loss = tf.reduce_mean(1.0 - tf.reduce_sum(predicted_norm * target_norm, axis=-1))

# (b) 공식 I-JEPA 스타일: 정규화 없이 smooth L1 (Huber)
huber = keras.losses.Huber(delta=1.0)
loss = huber(target_repr, predicted_repr)
```

#### 10-11-9. Linear probe를 sklearn으로 (LogisticRegression, kNN)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(jepa_train_features)              # train으로만 fit
tr = scaler.transform(jepa_train_features)
te = scaler.transform(jepa_test_features)

logreg = LogisticRegression(max_iter=1000).fit(tr, probe_y_train)
print("LogReg probe acc:", logreg.score(te, probe_y_test))

knn = KNeighborsClassifier(n_neighbors=20).fit(tr, probe_y_train)   # kNN 평가 (SSL에서 자주 씀)
print("kNN(k=20) acc:", knn.score(te, probe_y_test))
```

#### 10-11-10. Fine-tuning (encoder도 같이 학습) vs Linear probe
encoder의 `call(patches, indices)` 인자 때문에 감싸는 모델을 만듭니다.

```python
class JEPAClassifier(keras.Model):
    def __init__(self, encoder, num_classes=10):
        super().__init__()
        self.encoder = encoder                                   # 사전학습된 online_encoder
        self.head = layers.Dense(num_classes)

    def call(self, images, training=False):
        patches = patchify(images)                               # (B, 64, 48)
        reps = self.encoder(patches, all_indices, training=training)   # (B, 64, 64)
        pooled = tf.reduce_mean(reps, axis=1)                    # (B, 64)
        return self.head(pooled)                                 # (B, 10) logits

ft_model = JEPAClassifier(online_encoder, num_classes=10)
ft_model.encoder.trainable = True                                # False로 두면 linear probe와 같음
ft_model.compile(optimizer=keras.optimizers.Adam(1e-4),          # fine-tuning은 작은 학습률
                 loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                 metrics=["accuracy"])
ft_hist = ft_model.fit(probe_x_train, probe_y_train, validation_split=0.2, epochs=5, batch_size=128)
print("Fine-tune test acc:", ft_model.evaluate(probe_x_test, probe_y_test, verbose=0)[1])
```
주의: fine-tuning은 online_encoder 가중치를 바꿉니다. probe와 비교하려면 probe를 먼저 끝내거나, 새 encoder를 만들어 `set_weights(online_encoder.get_weights())`로 복사해서 씁니다.

#### 10-11-11. 그래프 추가: t-SNE로 feature 시각화

```python
from sklearn.manifold import TSNE

n_vis = 2000
emb2d = TSNE(n_components=2, init="pca", random_state=0).fit_transform(jepa_test_features[:n_vis])   # (2000, 2)
plt.figure(figsize=(6, 6))
sc = plt.scatter(emb2d[:, 0], emb2d[:, 1], c=probe_y_test[:n_vis], cmap="tab10", s=5)
plt.colorbar(sc, ticks=range(10))
plt.title("t-SNE of Mini I-JEPA features")
plt.show()
```

#### 10-11-12. 그래프 추가: predictor 예측과 target의 위치별 cosine (3×3 heatmap)

```python
images = x_train[:128]
ctx, tgt = sample_block_indices()
patches = patchify(tf.convert_to_tensor(images))
pred = predictor(online_encoder(patches, ctx), tgt)                               # (128, 9, 64)
true = tf.gather(target_encoder(patches, all_indices), tgt, axis=1)               # (128, 9, 64)
cos_pos = tf.reduce_mean(tf.reduce_sum(tf.math.l2_normalize(pred, -1) * tf.math.l2_normalize(true, -1), -1), 0)   # (9,)
plt.imshow(cos_pos.numpy().reshape(TARGET_BLOCK, TARGET_BLOCK), cmap="viridis", vmin=0, vmax=1)
plt.colorbar(); plt.title("Cosine per target position"); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-12. [VLM] 변형 출제 대비 1: CLIP/SigLIP (HF CLIP, pipeline, CIFAR-10 zero-shot 정확도, 다른 모델, top-k)

**검색 키워드:** CLIPModel, CLIPProcessor, pipeline zero-shot-image-classification, CIFAR-10 zero-shot, 정확도, top-5, 이미지 검색, text to image retrieval, 다른 CLIP 모델, siglip2

#### 10-12-1. HuggingFace로 CLIP 쓰기 (CLIPModel, CLIPProcessor)
"OpenAI clip 패키지 없이 transformers로" 문제. `logits_per_image`에 이미 logit scale(×100)이 곱해져 있습니다.

```python
import torch
from transformers import CLIPModel, CLIPProcessor

hf_clip_name = "openai/clip-vit-base-patch32"
hf_clip = CLIPModel.from_pretrained(hf_clip_name).to(device).eval()
hf_clip_proc = CLIPProcessor.from_pretrained(hf_clip_name)

labels = ["cat", "dog", "car", "person", "tree"]
prompts = [f"a photo of a {l}" for l in labels]

inputs = hf_clip_proc(text=prompts, images=image, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    out = hf_clip(**inputs)
    probs = out.logits_per_image.softmax(dim=1).cpu().numpy()[0]   # (5,)

for l, p in sorted(zip(labels, probs), key=lambda x: x[1], reverse=True):
    print(f"{l:10s} {p*100:6.2f}%")

# embedding만 따로
with torch.no_grad():
    img_emb = hf_clip.get_image_features(pixel_values=inputs["pixel_values"])            # (1, 512)
    txt_emb = hf_clip.get_text_features(input_ids=inputs["input_ids"],
                                        attention_mask=inputs["attention_mask"])         # (5, 512)
```

#### 10-12-2. pipeline 한 줄로 zero-shot (CLIP, SigLIP 공통)

```python
from transformers import pipeline

clf = pipeline("zero-shot-image-classification",
               model="google/siglip-base-patch16-224",          # 또는 "openai/clip-vit-base-patch32"
               device=0 if torch.cuda.is_available() else -1)

result = clf(image, candidate_labels=["cat", "dog", "car", "person", "tree"],
             hypothesis_template="This is a photo of {}.")
for r in result:                                                # [{'score': ..., 'label': ...}, ...] 내림차순
    print(f"{r['label']:10s} {r['score']*100:6.2f}%")
```

#### 10-12-3. CIFAR-10 test로 zero-shot 정확도 측정 (데이터셋 전체 평가)
**사용처:** "zero-shot 정확도를 구하라" → **목적:** 학습 없이 class 이름만으로 분류, 정확도 + 혼동행렬

```python
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

test_set = CIFAR10(root="./data", train=False, download=True)     # (PIL 이미지, 정수 라벨)
classes = test_set.classes                                         # ['airplane', 'automobile', ..., 'truck']
N = 2000                                                           # 시간 절약용 앞 2000장

with torch.no_grad():
    txt = clip_model.encode_text(clip.tokenize([f"a photo of a {c}." for c in classes]).to(device))
    txt = txt / txt.norm(dim=-1, keepdim=True)                     # (10, 512)

preds, trues = [], []
batch_size = 256
with torch.no_grad():
    for s in range(0, N, batch_size):
        items = [test_set[i] for i in range(s, min(s + batch_size, N))]
        x = torch.stack([clip_preprocess(im) for im, _ in items]).to(device)   # (b, 3, 224, 224)
        img = clip_model.encode_image(x)
        img = img / img.norm(dim=-1, keepdim=True)
        logits = 100.0 * img @ txt.T                               # (b, 10)
        preds.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        trues.extend([y for _, y in items])

print("CLIP zero-shot CIFAR-10 acc:", accuracy_score(trues, preds))
ConfusionMatrixDisplay(confusion_matrix(trues, preds), display_labels=classes).plot(xticks_rotation=45)
plt.title("CLIP zero-shot confusion matrix"); plt.show()
```
Keras로 불러온 CIFAR-10(numpy)을 쓰려면 `Image.fromarray(x_test[i])`로 PIL로 바꾼 뒤 `clip_preprocess`에 넣습니다. 프롬프트 앙상블(7-24의 `build_ensemble_text_weights(classes, templates)`)로 `txt`를 바꾸면 보통 정확도가 조금 오릅니다.

#### 10-12-4. 반대 방향: 텍스트로 이미지 찾기 (text → image retrieval)

```python
query = "a dog on the beach"
with torch.no_grad():
    q = clip_model.encode_text(clip.tokenize([query]).to(device))
    q = q / q.norm(dim=-1, keepdim=True)                                      # (1, 512)
    ims = torch.stack([clip_preprocess(im) for im in images]).to(device)
    e = clip_model.encode_image(ims); e = e / e.norm(dim=-1, keepdim=True)    # (M, 512)
    sims = (q @ e.T)[0].cpu().numpy()                                         # (M,)
best = sims.argmax()
print("가장 비슷한 이미지:", best, sims.round(3))
plt.imshow(images[best]); plt.axis("off"); plt.title(f"{query} ({sims[best]:.3f})"); plt.show()
```

#### 10-12-5. 결과 막대그래프 (그래프 추가)

```python
import numpy as np
labels = ["cat", "dog", "car", "person", "tree"]
clip_p = dict(clip_zero_shot(image, labels, "a photo of a {}.", scale=100.0))
sig_p = dict(siglip_zero_shot(image, labels))

x = np.arange(len(labels))
plt.figure(figsize=(8, 4))
plt.bar(x - 0.2, [clip_p[l] for l in labels], width=0.4, label="CLIP (softmax)")
plt.bar(x + 0.2, [sig_p[l] for l in labels], width=0.4, label="SigLIP (sigmoid)")
plt.xticks(x, labels); plt.ylabel("score"); plt.legend(); plt.title("CLIP vs SigLIP")
plt.grid(axis="y", alpha=0.3); plt.show()
```

#### 10-12-6. 다른 모델로 바꾸기

```python
# OpenAI CLIP 다른 백본
clip_model, clip_preprocess = clip.load("ViT-B/16", device=device)     # 또는 "ViT-L/14", "RN50"
# ViT-L/14은 embedding 768차원, 메모리 더 필요

# SigLIP 해상도 384 / large
siglip_model_name = "google/siglip-base-patch16-384"                   # 입력 384×384
# siglip_model_name = "google/siglip-so400m-patch14-384"               # 큰 모델 (GPU 메모리 주의)
siglip_processor = AutoProcessor.from_pretrained(siglip_model_name)
siglip_model = AutoModel.from_pretrained(siglip_model_name).to(device).eval()

# SigLIP 2 (모델 카드 권장: padding="max_length", max_length=64)
siglip_model_name = "google/siglip2-base-patch16-224"
siglip_processor = AutoProcessor.from_pretrained(siglip_model_name)
siglip_model = AutoModel.from_pretrained(siglip_model_name).to(device).eval()
inputs = siglip_processor(text=siglip_prompts, images=image, padding="max_length",
                          max_length=64, return_tensors="pt").to(device)
```

#### 10-12-7. top-k만 출력

```python
k = 3
probs_t = torch.tensor(probs)
top_p, top_i = probs_t.topk(k)                         # 상위 3개 값, 인덱스
for p, i in zip(top_p, top_i):
    print(f"{class_names[i]:15s} {p.item()*100:5.2f}%")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-13. [VLM] 변형 출제 대비 2: BLIP, Florence-2 (large 모델, fp16, ITM, BLIP-2, OCR, 검출 필터링)

**검색 키워드:** blip large, fp16, float16, half, BlipForImageTextRetrieval, ITM, BLIP-2, Blip2ForConditionalGeneration, Florence OCR, open vocabulary detection, region to description, box 개수 세기

#### 10-13-1. BLIP large / fp16

```python
caption_model_name = "Salesforce/blip-image-captioning-large"
caption_processor = BlipProcessor.from_pretrained(caption_model_name)
caption_model = BlipForConditionalGeneration.from_pretrained(
    caption_model_name, torch_dtype=torch.float16                # fp16 (GPU에서만), 최신 버전은 dtype=도 가능
).to(device).eval()

inputs = caption_processor(images=image, return_tensors="pt").to(device, torch.float16)   # 입력도 fp16으로
with torch.no_grad():
    out = caption_model.generate(**inputs, max_new_tokens=30)
print(caption_processor.decode(out[0], skip_special_tokens=True))

vqa_model_name = "Salesforce/blip-vqa-capfilt-large"            # VQA large
```

#### 10-13-2. BLIP 이미지-텍스트 매칭 점수 (ITM, CLIP처럼 후보 고르기)

```python
from transformers import BlipForImageTextRetrieval

itm_name = "Salesforce/blip-itm-base-coco"
itm_processor = BlipProcessor.from_pretrained(itm_name)
itm_model = BlipForImageTextRetrieval.from_pretrained(itm_name).to(device).eval()

texts = ["a woman and a dog on the beach", "a car on the road", "a cat sleeping on a sofa"]
for t in texts:
    inputs = itm_processor(images=image, text=t, return_tensors="pt").to(device)
    with torch.no_grad():
        itm_logits = itm_model(**inputs).itm_score                          # (1, 2): [불일치, 일치]
        match_prob = itm_logits.softmax(dim=1)[0, 1].item()
        cos = itm_model(**inputs, use_itm_head=False).itm_score[0].item()   # ITC cosine
    print(f"{t:35s} ITM={match_prob:.3f} cos={cos:.3f}")
```

#### 10-13-3. BLIP-2 (LLM 붙은 VQA, 선택)
OPT-2.7B를 쓰므로 fp16에서도 GPU 메모리가 많이 필요합니다(T4에서 빠듯함). 질문은 `"Question: ... Answer:"` 형식.

```python
from transformers import Blip2Processor, Blip2ForConditionalGeneration

b2_name = "Salesforce/blip2-opt-2.7b"
b2_processor = Blip2Processor.from_pretrained(b2_name)
b2_model = Blip2ForConditionalGeneration.from_pretrained(b2_name, torch_dtype=torch.float16, device_map="auto")

prompt = "Question: what is the person doing? Answer:"
inputs = b2_processor(images=image, text=prompt, return_tensors="pt").to(b2_model.device, torch.float16)
with torch.no_grad():
    out = b2_model.generate(**inputs, max_new_tokens=20)
print(b2_processor.decode(out[0], skip_special_tokens=True).strip())
```

#### 10-13-4. Florence-2 다른 task: OCR, dense caption, open-vocabulary detection, region 설명

```python
# OCR (글자 있는 이미지로 바꿔서)
_, r = run_florence("<OCR>", image, max_new_tokens=256)
print(r["<OCR>"])

_, r = run_florence("<OCR_WITH_REGION>", image, max_new_tokens=512)
for quad, txt in zip(r["<OCR_WITH_REGION>"]["quad_boxes"], r["<OCR_WITH_REGION>"]["labels"]):
    print(txt, quad)                                            # quad: [x1,y1,x2,y2,x3,y3,x4,y4]

# Dense region caption
_, r = run_florence("<DENSE_REGION_CAPTION>", image, max_new_tokens=256)
draw_bboxes(image, r["<DENSE_REGION_CAPTION>"]["bboxes"], r["<DENSE_REGION_CAPTION>"]["labels"], "Dense region caption")

# Open-vocabulary detection (label 키 이름이 bboxes_labels)
_, r = run_florence("<OPEN_VOCABULARY_DETECTION>", image, text_input="a dog", max_new_tokens=128)
ov = r["<OPEN_VOCABULARY_DETECTION>"]
draw_bboxes(image, ov["bboxes"], ov["bboxes_labels"], "Open-vocabulary: a dog", "green", "lightgreen")

# 영역 → 설명: pixel box를 <loc_k>로 바꿔 입력
def box_to_loc(box, W, H):
    x1, y1, x2, y2 = box
    q = lambda v, S: int(max(0, min(999, v / S * 999)))         # 0~999로 양자화
    return f"<loc_{q(x1, W)}><loc_{q(y1, H)}><loc_{q(x2, W)}><loc_{q(y2, H)}>"

first_box = od_result["<OD>"]["bboxes"][0]
_, r = run_florence("<REGION_TO_DESCRIPTION>", image, text_input=box_to_loc(first_box, image.width, image.height))
print(r)
```

#### 10-13-5. 검출 결과 다루기 (개수 세기, 특정 label만, 면적 큰 순)

```python
from collections import Counter

od = od_result["<OD>"]
print("검출 수:", len(od["bboxes"]))
print("label별 개수:", Counter(od["labels"]))

dog_boxes = [b for b, l in zip(od["bboxes"], od["labels"]) if l == "dog"]     # 특정 label만
print("dog box:", dog_boxes)

areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in od["bboxes"]]
order = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)
for i in order:
    print(f"{od['labels'][i]:10s} area={areas[i]:.0f}")

# box 영역 잘라서 저장 / BLIP으로 다시 캡션
x1, y1, x2, y2 = od["bboxes"][order[0]]
crop = image.crop((int(x1), int(y1), int(x2), int(y2)))                       # PIL crop (left, top, right, bottom)
print("crop caption:", blip_caption(crop))                                    # 11-9-1 함수 (BLIP 로드 필요)
```

#### 10-13-6. 세 모델 파이프라인 연결 (Florence 검출 → CLIP으로 crop 분류)

```python
labels_cand = ["a person", "a dog", "a cat", "a ball", "a bag"]
for box, lab in zip(od["bboxes"], od["labels"]):
    crop = image.crop(tuple(int(v) for v in box))
    top = clip_zero_shot(crop, labels_cand, "a photo of {}.", scale=100.0)[0]   # 11-5-1 함수
    print(f"Florence: {lab:10s} → CLIP: {top[0]} ({top[1]*100:.1f}%)")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-14. [VAE] 변형 출제 대비 (Fashion-MNIST, latent_dim, β-VAE, Conv VAE, CVAE)

**검색 키워드:** VAE 변형, Fashion-MNIST VAE, latent_dim 10, β-VAE, beta VAE, KL annealing, KL 가중치, Conv VAE, Conv2DTranspose VAE, MSE 재구성, CVAE, conditional VAE, VAE 저장

아래 블록들은 **12-2 셀 1~7을 먼저 실행해** `Sampling`, `VAE`, 하이퍼파라미터가 정의되어 있다고 가정합니다. 각 블록에 바뀐 부분이 다 들어 있습니다.

#### 10-14-1. 데이터셋 바꾸기 (Fashion-MNIST VAE)
**사용처:** "MNIST 대신 Fashion-MNIST로 VAE를 학습하라". **목적:** 로더 한 줄과 라벨 이름만 바뀝니다. shape(28×28×1)가 같아 모델은 그대로입니다.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()   # ← 바뀐 줄
class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)   # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)

# 모델은 12-2 셀 5, 6과 같음 (LATENT_DIM = 2)
encoder_inputs = keras.Input(shape=(28, 28, 1))
x = layers.Flatten()(encoder_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(128, activation="relu")(x)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

latent_inputs = keras.Input(shape=(LATENT_DIM,))
x = layers.Dense(128, activation="relu")(latent_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(28 * 28, activation="sigmoid")(x)
decoder = keras.Model(latent_inputs, layers.Reshape((28, 28, 1))(x), name="decoder")

vae = VAE(encoder, decoder, name="vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = vae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)

# 산점도: 색 범례를 클래스 이름으로
z_mean_all, _, _ = encoder.predict(x_test, batch_size=256, verbose=0)
plt.figure(figsize=(9, 6))
sc = plt.scatter(z_mean_all[:, 0], z_mean_all[:, 1], c=y_test, cmap="tab10", s=5, alpha=0.7)
cbar = plt.colorbar(sc, ticks=range(10))
cbar.ax.set_yticklabels(class_names)                    # 숫자 대신 옷 이름
plt.xlabel("z1"); plt.ylabel("z2"); plt.title("Fashion-MNIST in 2D Latent Space"); plt.show()
```

CIFAR-10 (32×32×3, 컬러)로 바꿀 때 달라지는 곳: 입력 shape `(32, 32, 3)`, decoder 마지막 `Dense(32*32*3, sigmoid)` + `Reshape((32, 32, 3))`, BCE는 `binary_crossentropy`가 채널 축(3)을 평균하므로 `reduce_sum(axis=(1, 2))` 그대로 두면 됩니다. 이미지는 `plt.imshow(img)` (cmap 없이). Dense VAE로는 CIFAR가 매우 흐리게 나오므로 12-8-5 Conv VAE를 권장합니다.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
x_train = x_train.astype("float32") / 255.0     # (50000, 32, 32, 3) 이미 채널 있음 → expand_dims 불필요
x_test = x_test.astype("float32") / 255.0
y_train, y_test = y_train.ravel(), y_test.ravel()   # (N, 1) → (N,) (산점도 색칠용)
IMG_SHAPE = (32, 32, 3)

encoder_inputs = keras.Input(shape=IMG_SHAPE)
x = layers.Flatten()(encoder_inputs)                     # 3072
x = layers.Dense(512, activation="relu")(x)
x = layers.Dense(256, activation="relu")(x)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

latent_inputs = keras.Input(shape=(LATENT_DIM,))
x = layers.Dense(256, activation="relu")(latent_inputs)
x = layers.Dense(512, activation="relu")(x)
x = layers.Dense(32 * 32 * 3, activation="sigmoid")(x)
decoder = keras.Model(latent_inputs, layers.Reshape(IMG_SHAPE)(x), name="decoder")

vae = VAE(encoder, decoder, name="vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = vae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)

zm, _, _ = encoder.predict(x_test[:10], verbose=0)
rec = decoder.predict(zm, verbose=0)
plt.figure(figsize=(12, 3))
for i in range(10):
    plt.subplot(2, 10, i + 1);  plt.imshow(x_test[i]); plt.axis("off")   # 컬러라 cmap 없음, squeeze 불필요
    plt.subplot(2, 10, 11 + i); plt.imshow(rec[i]);    plt.axis("off")
plt.show()
```

#### 10-14-2. latent_dim 바꾸기 (LATENT_DIM = 10, 20, PCA/t-SNE 시각화)
**사용처:** "latent 차원을 10으로 늘려 복원 품질을 비교하라". **목적:** LATENT_DIM만 바꾸면 모델은 자동으로 맞습니다. 2D 전용 그림(산점도, grid)만 바꿔야 합니다.

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

LATENT_DIM = 10                        # ← 바뀐 줄 (20도 가능)
tf.keras.utils.set_random_seed(SEED)

encoder_inputs = keras.Input(shape=(28, 28, 1), name="encoder_input")
x = layers.Flatten()(encoder_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(128, activation="relu")(x)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)          # (None, 10)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)    # (None, 10)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

latent_inputs = keras.Input(shape=(LATENT_DIM,), name="z_sampling")   # (None, 10)
x = layers.Dense(128, activation="relu")(latent_inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(28 * 28, activation="sigmoid")(x)
decoder = keras.Model(latent_inputs, layers.Reshape((28, 28, 1))(x), name="decoder")

vae = VAE(encoder, decoder, name="vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = vae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)

# 복원 비교 (그대로 사용 가능)
zm, _, _ = encoder.predict(x_test[:10], verbose=0)
rec = decoder.predict(zm, verbose=0)
plt.figure(figsize=(12, 3))
for i in range(10):
    plt.subplot(2, 10, i + 1);  plt.imshow(x_test[i].squeeze(), cmap="gray"); plt.axis("off")
    plt.subplot(2, 10, 11 + i); plt.imshow(rec[i].squeeze(), cmap="gray");    plt.axis("off")
plt.suptitle(f"LATENT_DIM={LATENT_DIM}: Top Original | Bottom Reconstruction"); plt.show()

# prior sampling (size에 LATENT_DIM이 들어가 있어 그대로 동작)
z_random = np.random.normal(0, 1, size=(20, LATENT_DIM)).astype("float32")
gen = decoder.predict(z_random, verbose=0)
plt.figure(figsize=(10, 4))
for i in range(20):
    plt.subplot(4, 5, i + 1); plt.imshow(gen[i].squeeze(), cmap="gray"); plt.axis("off")
plt.show()

# 2D 산점도 대신: 10차원 μ를 PCA로 2차원에 투영
z_mean_all, _, _ = encoder.predict(x_test, batch_size=256, verbose=0)   # (10000, 10)
z2 = PCA(n_components=2).fit_transform(z_mean_all)                       # (10000, 2)
plt.figure(figsize=(8, 6))
sc = plt.scatter(z2[:, 0], z2[:, 1], c=y_test, cmap="tab10", s=5, alpha=0.7)
plt.colorbar(sc, ticks=range(10)); plt.title("Latent (PCA 2D)"); plt.show()

# t-SNE (느리므로 2000개만)
z2_tsne = TSNE(n_components=2, random_state=SEED).fit_transform(z_mean_all[:2000])
plt.figure(figsize=(8, 6))
sc = plt.scatter(z2_tsne[:, 0], z2_tsne[:, 1], c=y_test[:2000], cmap="tab10", s=5)
plt.colorbar(sc, ticks=range(10)); plt.title("Latent (t-SNE 2D)"); plt.show()

# grid 대신: 두 차원(0번, 1번)만 움직이고 나머지는 0으로 고정한 grid
n = 15
grid = np.linspace(-2.5, 2.5, n)
z_grid = np.zeros((n * n, LATENT_DIM), dtype="float32")
z_grid[:, 0] = np.tile(grid, n)                 # 열 방향: z0
z_grid[:, 1] = np.repeat(grid[::-1], n)         # 행 방향: z1 (위가 큰 값)
dec = decoder.predict(z_grid, verbose=0).reshape(n, n, 28, 28)
figure = dec.transpose(0, 2, 1, 3).reshape(n * 28, n * 28)   # (15,28,15,28) → (420, 420)
plt.figure(figsize=(8, 8)); plt.imshow(figure, cmap="gray"); plt.axis("off"); plt.show()

# interpolation은 z_mean_all[idx] 가 (10,) 이 되어 노트북 코드 그대로 동작
```

여러 latent 차원 결과를 표로 비교하기 (12-7 9번의 `build_vae` 함수 사용):

```python
rows = []
for d in [2, 10, 20]:
    tf.keras.utils.set_random_seed(SEED)
    m = build_vae(d)
    h = m.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    rows.append((d, h.history["val_reconstruction_loss"][-1], h.history["val_kl_loss"][-1], h.history["val_total_loss"][-1]))
print(f"{'dim':>4} {'val_recon':>10} {'val_kl':>8} {'val_total':>10}")
for d, r, k, t in rows:
    print(f"{d:>4} {r:>10.2f} {k:>8.2f} {t:>10.2f}")
```

#### 10-14-3. β-VAE (KL 가중치 β, β = 0이면 Autoencoder)
**사용처:** "KL 항에 가중치 β를 곱해 β = 0.5, 1, 4를 비교하라", "KL loss를 제거해 보라" (노트북 15절 10번). **목적:** total = recon + β·KL. β < 1은 복원이 좋아지고 posterior collapse를 줄이며(강의 L22: 완화책 KL annealing, β-VAE(β < 1)), β > 1은 latent가 N(0, I)에 더 붙어 정돈되지만 흐려집니다. β = 0이면 KL이 없어 일반 AE처럼 됩니다.

```python
class BetaVAE(VAE):
    """VAE와 같고 total_loss = recon + beta * KL 만 다름"""
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        super().__init__(encoder, decoder, **kwargs)
        self.beta = beta                                   # 파이썬 float (학습 중 고정)

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        reconstruction = self.decoder(z, training=training)
        bce = keras.losses.binary_crossentropy(data, reconstruction)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(bce, axis=(1, 2)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total_loss = reconstruction_loss + self.beta * kl_loss   # ← 바뀐 줄
        return total_loss, reconstruction_loss, kl_loss          # 기록은 β를 곱하기 전 KL

def build_encoder_decoder(latent_dim=2):
    ei = keras.Input(shape=(28, 28, 1))
    h = layers.Flatten()(ei)
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dense(128, activation="relu")(h)
    zm = layers.Dense(latent_dim, name="z_mean")(h)
    zlv = layers.Dense(latent_dim, name="z_log_var")(h)
    enc = keras.Model(ei, [zm, zlv, Sampling()([zm, zlv])], name="encoder")
    li = keras.Input(shape=(latent_dim,))
    h = layers.Dense(128, activation="relu")(li)
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dense(28 * 28, activation="sigmoid")(h)
    dec = keras.Model(li, layers.Reshape((28, 28, 1))(h), name="decoder")
    return enc, dec

betas = [0.0, 0.5, 1.0, 4.0]
trained = {}
for b in betas:
    tf.keras.utils.set_random_seed(SEED)
    enc, dec = build_encoder_decoder(LATENT_DIM)
    m = BetaVAE(enc, dec, beta=b, name=f"beta_vae_{b}")
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
    h = m.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    trained[b] = (enc, dec, h)
    print(f"beta={b:3.1f}  val_recon={h.history['val_reconstruction_loss'][-1]:.2f}  "
          f"val_kl={h.history['val_kl_loss'][-1]:.2f}")

# β별 latent 산점도 + prior 샘플 비교
fig, axes = plt.subplots(2, len(betas), figsize=(4 * len(betas), 8))
for c, b in enumerate(betas):
    enc, dec, _ = trained[b]
    zm, _, _ = enc.predict(x_test, batch_size=256, verbose=0)
    axes[0, c].scatter(zm[:, 0], zm[:, 1], c=y_test, cmap="tab10", s=2)
    axes[0, c].set_title(f"beta={b}  latent")
    g = dec.predict(np.random.normal(0, 1, (16, LATENT_DIM)).astype("float32"), verbose=0)
    tile = g.reshape(4, 4, 28, 28).transpose(0, 2, 1, 3).reshape(112, 112)   # 4×4 타일
    axes[1, c].imshow(tile, cmap="gray"); axes[1, c].axis("off")
    axes[1, c].set_title(f"beta={b}  z~N(0,I)")
plt.tight_layout(); plt.show()
```

KL을 아예 없앤 Autoencoder로 쓰고 싶으면 `beta=0.0` 이면 됩니다. Sampling까지 빼는 "진짜 AE"는:

```python
# 결정적 Autoencoder (Sampling 없음, 손실은 BCE만) → compile/fit만으로 학습 가능
ae_in = keras.Input(shape=(28, 28, 1))
h = layers.Flatten()(ae_in)
h = layers.Dense(256, activation="relu")(h)
h = layers.Dense(128, activation="relu")(h)
code = layers.Dense(LATENT_DIM, name="code")(h)                      # z 한 점
ae_encoder = keras.Model(ae_in, code, name="ae_encoder")
d_in = keras.Input(shape=(LATENT_DIM,))
h = layers.Dense(128, activation="relu")(d_in)
h = layers.Dense(256, activation="relu")(h)
h = layers.Dense(784, activation="sigmoid")(h)
ae_decoder = keras.Model(d_in, layers.Reshape((28, 28, 1))(h), name="ae_decoder")
ae = keras.Model(ae_in, ae_decoder(ae_encoder(ae_in)), name="autoencoder")
ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
ae.fit(x_train, x_train, validation_data=(x_test, x_test), epochs=EPOCHS, batch_size=BATCH_SIZE)   # 입력 = 정답
codes = ae_encoder.predict(x_test, batch_size=256, verbose=0)
plt.scatter(codes[:, 0], codes[:, 1], c=y_test, cmap="tab10", s=3); plt.colorbar(); plt.title("AE latent"); plt.show()
# VAE와 비교: 원점 근처에 모이지 않고 넓게 흩어짐 → N(0, I) 샘플링하면 빈 곳이 많음
```

#### 10-14-4. KL annealing (β를 0 → 1로 서서히 키우기)
**사용처:** "posterior collapse를 줄이는 KL annealing을 적용하라". **목적:** 처음에는 복원을 먼저 배우게 β를 작게 두고, epoch마다 키웁니다. `train_step`은 그래프로 컴파일되므로 β를 **tf.Variable**로 두어야 콜백에서 바꾼 값이 반영됩니다 (파이썬 float는 첫 trace 때 상수로 굳음).

```python
class AnnealVAE(VAE):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(encoder, decoder, **kwargs)
        self.beta = tf.Variable(0.0, trainable=False, dtype="float32")   # 학습 대상 아님

    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        reconstruction = self.decoder(z, training=training)
        bce = keras.losses.binary_crossentropy(data, reconstruction)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(bce, axis=(1, 2)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total_loss = reconstruction_loss + self.beta * kl_loss
        return total_loss, reconstruction_loss, kl_loss

class KLAnnealing(keras.callbacks.Callback):
    def __init__(self, warmup_epochs=5):
        super().__init__()
        self.warmup_epochs = warmup_epochs

    def on_epoch_begin(self, epoch, logs=None):
        beta = min(1.0, epoch / self.warmup_epochs)        # 0, 0.2, 0.4, 0.6, 0.8, 1, 1, ...
        self.model.beta.assign(beta)
        print(f"\n[epoch {epoch + 1}] beta = {beta:.2f}")

enc, dec = build_encoder_decoder(LATENT_DIM)      # 12-8-3의 함수
avae = AnnealVAE(enc, dec, name="anneal_vae")
avae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = avae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE,
                   callbacks=[KLAnnealing(warmup_epochs=5)])
```

#### 10-14-5. Conv VAE (Conv2D encoder, Conv2DTranspose decoder)
**사용처:** 강의 L22 "High-Quality VAE on MNIST: Build a deeper VAE model with conv2D layers". **목적:** Dense 대신 합성곱으로 공간 구조를 살려 더 선명한 복원, 생성. VAE 클래스, 손실은 그대로입니다.

```python
LATENT_DIM = 2

# Encoder: (28,28,1) → Conv(32,s2) 14×14×32 → Conv(64,s2) 7×7×64 → Flatten 3136 → Dense16 → μ, log σ²
encoder_inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)   # (None,14,14,32)
x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)                # (None,7,7,64)
x = layers.Flatten()(x)                                                                  # (None,3136)
x = layers.Dense(16, activation="relu")(x)                                               # (None,16)
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="conv_encoder")
encoder.summary()

# Decoder: z → Dense 7·7·64 → Reshape (7,7,64) → ConvT(64,s2) 14×14 → ConvT(32,s2) 28×28 → ConvT(1, sigmoid)
latent_inputs = keras.Input(shape=(LATENT_DIM,))
x = layers.Dense(7 * 7 * 64, activation="relu")(latent_inputs)                           # (None,3136)
x = layers.Reshape((7, 7, 64))(x)                                                        # (None,7,7,64)
x = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)       # (None,14,14,64)
x = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)       # (None,28,28,32)
decoder_outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)  # (None,28,28,1)
decoder = keras.Model(latent_inputs, decoder_outputs, name="conv_decoder")
decoder.summary()

vae = VAE(encoder, decoder, name="conv_vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = vae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)
# 이후 시각화(12-3-6)는 그대로 사용
```

Conv VAE 파라미터(계산값): encoder Conv1 320, Conv2 18,496, Dense16 50,192, z_mean 34, z_log_var 34 → 69,076 / decoder Dense 9,408, ConvT64 36,928, ConvT32 18,464, ConvT1 289 → 65,089.

#### 10-14-6. 재구성 손실을 MSE로 바꾸기
**사용처:** "BCE 대신 MSE로 reconstruction loss를 구성하라". **목적:** 픽셀 제곱오차 합. MSE는 값 크기가 BCE보다 작아서 KL이 상대적으로 강해집니다 (흐려지기 쉬움). 필요하면 β를 함께 조정합니다.

```python
class MSEVAE(VAE):
    def compute_losses(self, data, training=False):
        z_mean, z_log_var, z = self.encoder(data, training=training)
        reconstruction = self.decoder(z, training=training)
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(tf.square(data - reconstruction), axis=(1, 2, 3))   # ← 바뀐 부분: 픽셀 제곱오차 합
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total_loss = reconstruction_loss + kl_loss
        return total_loss, reconstruction_loss, kl_loss

enc, dec = build_encoder_decoder(LATENT_DIM)   # 12-8-3의 함수
mvae = MSEVAE(enc, dec, name="mse_vae")
mvae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = mvae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)
```

#### 10-14-7. Conditional VAE (CVAE, 라벨 조건부 생성)
**사용처:** 강의 L22 후반 "CVAE: q(z|x, y), p(x|z, y), 원하는 숫자 y를 골라 생성". **목적:** encoder와 decoder에 원핫 라벨을 붙입니다. 같은 y에 다른 z → 같은 숫자의 다양한 모양.

```python
NUM_CLASSES = 10
y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES).astype("float32")   # (60000, 10)
y_test_oh = keras.utils.to_categorical(y_test, NUM_CLASSES).astype("float32")

# Encoder: [x, y] → μ, log σ², z
x_in = keras.Input(shape=(28, 28, 1), name="x")
y_in = keras.Input(shape=(NUM_CLASSES,), name="y")
h = layers.Concatenate()([layers.Flatten()(x_in), y_in])       # (None, 784 + 10)
h = layers.Dense(256, activation="relu")(h)
h = layers.Dense(128, activation="relu")(h)
zm = layers.Dense(LATENT_DIM, name="z_mean")(h)
zlv = layers.Dense(LATENT_DIM, name="z_log_var")(h)
zz = Sampling()([zm, zlv])
c_encoder = keras.Model([x_in, y_in], [zm, zlv, zz], name="cvae_encoder")

# Decoder: [z, y] → x_hat
z_in = keras.Input(shape=(LATENT_DIM,), name="z")
yd_in = keras.Input(shape=(NUM_CLASSES,), name="y_dec")
h = layers.Concatenate()([z_in, yd_in])                          # (None, LATENT_DIM + 10)
h = layers.Dense(128, activation="relu")(h)
h = layers.Dense(256, activation="relu")(h)
h = layers.Dense(784, activation="sigmoid")(h)
c_decoder = keras.Model([z_in, yd_in], layers.Reshape((28, 28, 1))(h), name="cvae_decoder")

class CVAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]

    def compute_losses(self, x, y, training=False):
        z_mean, z_log_var, z = self.encoder([x, y], training=training)
        reconstruction = self.decoder([z, y], training=training)
        bce = keras.losses.binary_crossentropy(x, reconstruction)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(bce, axis=(1, 2)))
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss

    def _update(self, t, r, k):
        self.total_loss_tracker.update_state(t)
        self.reconstruction_loss_tracker.update_state(r)
        self.kl_loss_tracker.update_state(k)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y = data                                   # fit(x_train, y_train_oh) → (x, y) 튜플
        with tf.GradientTape() as tape:
            t, r, k = self.compute_losses(x, y, training=True)
        grads = tape.gradient(t, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return self._update(t, r, k)

    def test_step(self, data):
        x, y = data
        t, r, k = self.compute_losses(x, y, training=False)
        return self._update(t, r, k)

cvae = CVAE(c_encoder, c_decoder, name="cvae")
cvae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = cvae.fit(x_train, y_train_oh, validation_data=(x_test, y_test_oh),
                   epochs=EPOCHS, batch_size=BATCH_SIZE)

# 생성: 각 숫자 0~9마다 z 8개 → 10행 8열
n_per = 8
rows = []
for digit in range(10):
    zr = np.random.normal(0, 1, (n_per, LATENT_DIM)).astype("float32")
    yr = np.tile(keras.utils.to_categorical([digit], NUM_CLASSES), (n_per, 1)).astype("float32")   # (8, 10)
    rows.append(c_decoder.predict([zr, yr], verbose=0))   # (8, 28, 28, 1)
plt.figure(figsize=(8, 10))
for d in range(10):
    for j in range(n_per):
        plt.subplot(10, n_per, d * n_per + j + 1)
        plt.imshow(rows[d][j].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle("CVAE: row = condition digit y, column = different z"); plt.show()
```

#### 10-14-8. 모델 저장과 불러오기 (decoder만 저장해 생성기로 쓰기)
**사용처:** "학습한 decoder를 저장하고 다시 불러와 생성하라". **목적:** custom train_step을 가진 `VAE` 전체 저장은 까다롭습니다. 생성에는 decoder만 있으면 되므로 encoder, decoder를 따로 `.keras`로 저장합니다. encoder는 사용자 정의 레이어 `Sampling`이 있어 `custom_objects`가 필요합니다.

```python
encoder.save("vae_encoder.keras")
decoder.save("vae_decoder.keras")

dec2 = keras.models.load_model("vae_decoder.keras")                               # Dense, Reshape만 있어 그대로 로드
enc2 = keras.models.load_model("vae_encoder.keras", custom_objects={"Sampling": Sampling})   # 사용자 레이어 등록

z = np.random.normal(0, 1, (5, LATENT_DIM)).astype("float32")
imgs = dec2.predict(z, verbose=0)
print(imgs.shape)   # (5, 28, 28, 1)

# 가중치만 저장하는 방법 (구조는 코드로 다시 만든 뒤 로드)
vae.save_weights("vae.weights.h5")            # Keras 3: 파일명이 .weights.h5 로 끝나야 함
# vae.load_weights("vae.weights.h5")
```

#### 10-14-9. 특정 숫자 생성, 숫자 평균 latent 사이 보간
**사용처:** "숫자 3과 8의 평균 latent 사이를 보간하라", "7처럼 생긴 숫자를 생성하라" (VAE는 조건이 없으므로 latent 위치로 고름). **목적:** 클래스별 μ 평균 = 그 숫자의 대표 위치.

```python
z_mean_all, _, _ = encoder.predict(x_test, batch_size=256, verbose=0)
centers = np.stack([z_mean_all[y_test == d].mean(axis=0) for d in range(10)])   # (10, LATENT_DIM)

a, b, steps = 3, 8, 10
alphas = np.linspace(0, 1, steps)
z_path = np.array([(1 - t) * centers[a] + t * centers[b] for t in alphas], dtype="float32")
imgs = decoder.predict(z_path, verbose=0)
plt.figure(figsize=(12, 2))
for i in range(steps):
    plt.subplot(1, steps, i + 1); plt.imshow(imgs[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle(f"class-mean interpolation {a} → {b}"); plt.show()

# 숫자 7 근처에서 생성: 7의 중심 + 작은 잡음
z7 = centers[7] + 0.3 * np.random.normal(0, 1, (10, LATENT_DIM))
imgs = decoder.predict(z7.astype("float32"), verbose=0)
plt.figure(figsize=(12, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1); plt.imshow(imgs[i].squeeze(), cmap="gray"); plt.axis("off")
plt.show()
```

#### 10-14-10. 기타 숫자 바꾸기 (epoch, batch, learning rate, grid 범위, 보간 단계)

```python
EPOCHS = 30              # 15 → 30 (노트북 15절 9번)
BATCH_SIZE = 256         # 128 → 256 (step 수 235/epoch)
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4))   # 1e-3 → 5e-4 (새로 compile 후 fit)

# grid 범위와 크기
n = 20
grid_x = np.linspace(-3.0, 3.0, n)      # ±2.5 → ±3
grid_y = np.linspace(3.0, -3.0, n)
# (12-2 셀 13의 나머지 코드는 그대로. figure 크기는 28*n 으로 자동 조정)

# 보간 단계, 다른 두 이미지
idx_a, idx_b, steps = 3, 4, 16          # x_test[3](0) → x_test[4](4), 16단계
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-15. [GAN] DCGAN 변형 출제 대비 (Fashion-MNIST, CIFAR-10, latent_dim, label smoothing, Keras Model GAN, cGAN, latent arithmetic)

**검색 키워드:** DCGAN 변형, Fashion-MNIST GAN, CIFAR-10 GAN, 컬러 GAN, LATENT_DIM 바꾸기, label smoothing, keras.Model GAN fit, D 먼저 G 나중, n_critic, saturating loss 비교, conditional GAN, cGAN, latent arithmetic, 잠재 공간 산술, 이미지 저장, GIF, generator 저장

아래 블록들은 9-20의 셀 1~8을 이미 실행해 함수와 손실이 정의되어 있다고 가정합니다. 모델 구조가 바뀌는 변형은 블록 안에서 다시 정의합니다.

#### 10-15-1. 데이터셋 바꾸기 (Fashion-MNIST DCGAN)
**사용처:** "Fashion-MNIST로 DCGAN을 학습하라". **목적:** 로더 한 줄만 바뀝니다 (28×28×1 동일). 모델, 손실, 루프 모두 그대로. 옷은 숫자보다 어려워 EPOCHS를 늘리는 편이 좋습니다.

```python
(x_train, _), (_, _) = keras.datasets.fashion_mnist.load_data()   # ← 바뀐 줄
x_train = np.expand_dims((x_train.astype("float32") - 127.5) / 127.5, axis=-1)   # (60000, 28, 28, 1), [-1, 1]
train_dataset = (
    tf.data.Dataset.from_tensor_slices(x_train)
    .shuffle(len(x_train), seed=SEED)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

# 모델과 옵티마이저를 새로 만들어야 함 (이전 학습 가중치를 이어 쓰지 않도록)
generator = build_generator()
discriminator = build_discriminator()
generator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
discriminator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

@tf.function                                       # 새 모델을 쓰는 train_step을 다시 정의 (13-3-4와 같음)
def train_step(real_images):
    noise = tf.random.normal([tf.shape(real_images)[0], LATENT_DIM])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake_images = generator(noise, training=True)
        real_logits = discriminator(real_images, training=True)
        fake_logits = discriminator(fake_images, training=True)
        gen_loss = generator_loss(fake_logits)
        disc_loss = discriminator_loss(real_logits, fake_logits)
    generator_optimizer.apply_gradients(zip(gen_tape.gradient(gen_loss, generator.trainable_variables), generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(disc_tape.gradient(disc_loss, discriminator.trainable_variables), discriminator.trainable_variables))
    return gen_loss, disc_loss

EPOCHS = 20
gen_loss_history, disc_loss_history = [], []
for epoch in range(EPOCHS):
    gls, dls = [], []
    for real_images in train_dataset:
        g, d = train_step(real_images)
        gls.append(float(g)); dls.append(float(d))
    gen_loss_history.append(np.mean(gls)); disc_loss_history.append(np.mean(dls))
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | G loss={gen_loss_history[-1]:.4f} | D loss={disc_loss_history[-1]:.4f}")
    if epoch == 0 or (epoch + 1) % 5 == 0:
        show_generated_images(generator, fixed_noise, title=f"Fashion-MNIST Epoch {epoch + 1}")
```

#### 10-15-2. CIFAR-10 (32×32×3 컬러 DCGAN)
**사용처:** "CIFAR-10(컬러)로 DCGAN을 만들라". **목적:** 32 = 4 → 8 → 16 → 32 로 stride 2를 세 번. 마지막 채널 3, tanh. 그림은 (x + 1) / 2 로 [0, 1]로 바꿔 cmap 없이 표시.

```python
(x_train, y_train), (_, _) = keras.datasets.cifar10.load_data()   # (50000, 32, 32, 3) uint8
# 특정 클래스만 쓰려면 (예: 1 = automobile):  x_train = x_train[y_train.ravel() == 1]
x_train = (x_train.astype("float32") - 127.5) / 127.5               # [-1, 1], 채널 이미 있음
IMG_SHAPE = (32, 32, 3)
train_dataset = (
    tf.data.Dataset.from_tensor_slices(x_train)
    .shuffle(len(x_train), seed=SEED)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

def build_generator_cifar():
    model = keras.Sequential(name="Generator_CIFAR")
    model.add(layers.Input(shape=(LATENT_DIM,)))
    model.add(layers.Dense(4 * 4 * 256, use_bias=False))                                          # (None, 4096)
    model.add(layers.BatchNormalization()); model.add(layers.ReLU())
    model.add(layers.Reshape((4, 4, 256)))                                                         # (None, 4, 4, 256)
    model.add(layers.Conv2DTranspose(128, 5, strides=2, padding="same", use_bias=False))          # (None, 8, 8, 128)
    model.add(layers.BatchNormalization()); model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False))           # (None, 16, 16, 64)
    model.add(layers.BatchNormalization()); model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(3, 5, strides=2, padding="same", activation="tanh"))         # (None, 32, 32, 3)
    return model

def build_discriminator_cifar():
    model = keras.Sequential(name="Discriminator_CIFAR")
    model.add(layers.Input(shape=IMG_SHAPE))
    model.add(layers.Conv2D(64, 5, strides=2, padding="same"))       # (None, 16, 16, 64)
    model.add(layers.LeakyReLU(negative_slope=0.2)); model.add(layers.Dropout(0.3))
    model.add(layers.Conv2D(128, 5, strides=2, padding="same"))      # (None, 8, 8, 128)
    model.add(layers.LeakyReLU(negative_slope=0.2)); model.add(layers.Dropout(0.3))
    model.add(layers.Conv2D(256, 5, strides=2, padding="same"))      # (None, 4, 4, 256)
    model.add(layers.LeakyReLU(negative_slope=0.2)); model.add(layers.Dropout(0.3))
    model.add(layers.Flatten())                                      # (None, 4096)
    model.add(layers.Dense(1))                                       # logit
    return model

generator = build_generator_cifar()
discriminator = build_discriminator_cifar()
generator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
discriminator_optimizer = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

@tf.function
def train_step(real_images):
    noise = tf.random.normal([tf.shape(real_images)[0], LATENT_DIM])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake_images = generator(noise, training=True)
        real_logits = discriminator(real_images, training=True)
        fake_logits = discriminator(fake_images, training=True)
        gen_loss = generator_loss(fake_logits)
        disc_loss = discriminator_loss(real_logits, fake_logits)
    generator_optimizer.apply_gradients(zip(gen_tape.gradient(gen_loss, generator.trainable_variables), generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(disc_tape.gradient(disc_loss, discriminator.trainable_variables), discriminator.trainable_variables))
    return gen_loss, disc_loss

def show_generated_images_rgb(model, noise, title):
    imgs = model(noise, training=False).numpy()      # (16, 32, 32, 3), [-1, 1]
    imgs = (imgs + 1.0) / 2.0                        # → [0, 1]
    plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(np.clip(imgs[i], 0, 1))           # 컬러: cmap 없음, [:, :, 0] 쓰지 않음
        plt.axis("off")
    plt.suptitle(title); plt.tight_layout(); plt.show()

EPOCHS = 20
for epoch in range(EPOCHS):
    gls, dls = [], []
    for real_images in train_dataset:
        g, d = train_step(real_images)
        gls.append(float(g)); dls.append(float(d))
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | G loss={np.mean(gls):.4f} | D loss={np.mean(dls):.4f}")
    if (epoch + 1) % 5 == 0:
        show_generated_images_rgb(generator, fixed_noise, f"CIFAR-10 Epoch {epoch + 1}")
```

#### 10-15-3. LATENT_DIM, EPOCHS, BATCH_SIZE, 학습률 바꾸기
**사용처:** "z 차원을 64(또는 128)로 바꿔라", "학습률/배치를 바꿔라". **목적:** `LATENT_DIM`은 Input shape, noise, fixed_noise 모두에 쓰이므로 **상수를 바꾼 뒤 모델, fixed_noise, train_step을 전부 다시 만들어야** 합니다.

```python
LATENT_DIM = 64          # 100 → 64
BATCH_SIZE = 128         # 256 → 128 (step 468/epoch)
EPOCHS = 20

train_dataset = (tf.data.Dataset.from_tensor_slices(x_train)
                 .shuffle(len(x_train), seed=SEED)
                 .batch(BATCH_SIZE, drop_remainder=True)
                 .prefetch(tf.data.AUTOTUNE))
generator = build_generator()                    # 함수 안에서 LATENT_DIM을 읽으므로 새 값 반영
discriminator = build_discriminator()
generator_optimizer = keras.optimizers.Adam(learning_rate=1e-4, beta_1=0.5)       # 학습률 변경 예
discriminator_optimizer = keras.optimizers.Adam(learning_rate=1e-4, beta_1=0.5)
fixed_noise = tf.random.normal([16, LATENT_DIM], seed=SEED)                       # (16, 64)

@tf.function
def train_step(real_images):
    noise = tf.random.normal([tf.shape(real_images)[0], LATENT_DIM])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        fake_images = generator(noise, training=True)
        real_logits = discriminator(real_images, training=True)
        fake_logits = discriminator(fake_images, training=True)
        gen_loss = generator_loss(fake_logits)
        disc_loss = discriminator_loss(real_logits, fake_logits)
    generator_optimizer.apply_gradients(zip(gen_tape.gradient(gen_loss, generator.trainable_variables), generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(disc_tape.gradient(disc_loss, discriminator.trainable_variables), discriminator.trainable_variables))
    return gen_loss, disc_loss
# 이후 13-3-5 학습 루프 그대로
```

#### 10-15-4. Label smoothing, 입력 noise (D 과신 방지)
**사용처:** "D가 너무 강해 G가 학습되지 않는다. 안정화 기법을 적용하라". **목적:** 진짜 정답을 1 대신 0.9로 (one-sided label smoothing). D 손실 함수만 바꿉니다.

```python
def discriminator_loss(real_logits, fake_logits, smooth=0.9):
    real_loss = cross_entropy(tf.ones_like(real_logits) * smooth, real_logits)   # ← 1 → 0.9
    fake_loss = cross_entropy(tf.zeros_like(fake_logits), fake_logits)            # 가짜는 0 그대로 (one-sided)
    return real_loss + fake_loss
# 이 함수를 다시 정의한 뒤 train_step도 다시 실행(@tf.function 재정의)해야 반영됩니다.
```

참고: D 입력에 작은 가우시안 noise를 더하는 방법 (train_step 안에서)

```python
real_in = real_images + 0.05 * tf.random.normal(tf.shape(real_images))
fake_in = fake_images + 0.05 * tf.random.normal(tf.shape(fake_images))
real_logits = discriminator(real_in, training=True)
fake_logits = discriminator(fake_in, training=True)
```

#### 10-15-5. 원래 minimax(saturating) G 손실과 비교
**사용처:** "non-saturating 대신 원래 minimax 손실로 학습해 비교하라". **목적:** G가 log(1 − D(G(z)))를 최소화. BCE(0, logit) = −log(1 − D)이므로 부호를 뒤집습니다.

```python
def generator_loss_saturating(fake_logits):
    # min_G log(1 − D(G(z)))  =  min_G −BCE(0, fake_logits)
    return -cross_entropy(tf.zeros_like(fake_logits), fake_logits)

# train_step 안의 한 줄만 바꿈:
#   gen_loss = generator_loss(fake_logits)  →  gen_loss = generator_loss_saturating(fake_logits)
# 손실 값은 음수로 찍히고 (log(1−D) ≤ 0), 초반 기울기가 작아 학습이 훨씬 느리게 시작됨.
# 기울기 크기 비교: 12-63 표.
```

#### 10-15-6. D 먼저, G 나중 (분리된 업데이트, D를 k번)
**사용처:** 강의 Alternating Training 그림처럼 "D를 먼저 업데이트하고 G를 업데이트하라", "D를 2번 업데이트할 때마다 G를 1번". **목적:** 단계를 명확히 나눕니다. G 단계에서는 새 noise로 다시 생성합니다.

```python
@tf.function
def train_step_separate(real_images, d_steps=1):
    batch_size = tf.shape(real_images)[0]
    # ── 1) Discriminator 업데이트 (G 고정) ──
    for _ in range(d_steps):                                   # 파이썬 int면 그래프에서 펼쳐짐
        noise = tf.random.normal([batch_size, LATENT_DIM])
        fake_images = generator(noise, training=True)          # tape 밖 → G 기울기 계산 안 함
        with tf.GradientTape() as disc_tape:
            real_logits = discriminator(real_images, training=True)
            fake_logits = discriminator(fake_images, training=True)
            disc_loss = discriminator_loss(real_logits, fake_logits)
        d_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        discriminator_optimizer.apply_gradients(zip(d_grads, discriminator.trainable_variables))
    # ── 2) Generator 업데이트 (D 고정: D 변수로는 미분/업데이트 안 함) ──
    noise = tf.random.normal([batch_size, LATENT_DIM])
    with tf.GradientTape() as gen_tape:
        fake_images = generator(noise, training=True)
        fake_logits = discriminator(fake_images, training=True)
        gen_loss = generator_loss(fake_logits)
    g_grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
    generator_optimizer.apply_gradients(zip(g_grads, generator.trainable_variables))
    return gen_loss, disc_loss

# 사용: 학습 루프에서 train_step(real_images) 대신
#   gen_loss, disc_loss = train_step_separate(real_images, d_steps=2)
```

#### 10-15-7. keras.Model 상속 GAN 클래스 (compile + fit으로 학습)
**사용처:** "GAN을 `model.fit()`으로 학습되게 클래스로 만들라" (VAE의 custom train_step과 같은 방식). **목적:** 직접 쓴 루프 대신 Keras의 진행 막대, 콜백, history를 씁니다. 내용은 노트북 train_step과 같습니다.

```python
class GAN(keras.Model):
    def __init__(self, generator, discriminator, latent_dim, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.g_loss_tracker = keras.metrics.Mean(name="g_loss")
        self.d_loss_tracker = keras.metrics.Mean(name="d_loss")

    def compile(self, g_optimizer, d_optimizer, loss_fn):
        super().compile()
        self.g_optimizer = g_optimizer
        self.d_optimizer = d_optimizer
        self.loss_fn = loss_fn

    @property
    def metrics(self):
        return [self.g_loss_tracker, self.d_loss_tracker]

    def train_step(self, real_images):
        if isinstance(real_images, tuple):
            real_images = real_images[0]
        batch_size = tf.shape(real_images)[0]
        noise = tf.random.normal([batch_size, self.latent_dim])
        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
            fake_images = self.generator(noise, training=True)
            real_logits = self.discriminator(real_images, training=True)
            fake_logits = self.discriminator(fake_images, training=True)
            g_loss = self.loss_fn(tf.ones_like(fake_logits), fake_logits)
            d_loss = (self.loss_fn(tf.ones_like(real_logits), real_logits)
                      + self.loss_fn(tf.zeros_like(fake_logits), fake_logits))
        g_grads = g_tape.gradient(g_loss, self.generator.trainable_variables)
        d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(g_grads, self.generator.trainable_variables))
        self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))
        self.g_loss_tracker.update_state(g_loss)
        self.d_loss_tracker.update_state(d_loss)
        return {"g_loss": self.g_loss_tracker.result(), "d_loss": self.d_loss_tracker.result()}

class ShowImages(keras.callbacks.Callback):
    def __init__(self, noise, every=5):
        super().__init__()
        self.noise, self.every = noise, every
    def on_epoch_end(self, epoch, logs=None):
        if epoch == 0 or (epoch + 1) % self.every == 0:
            show_generated_images(self.model.generator, self.noise, f"Epoch {epoch + 1}")

gan = GAN(build_generator(), build_discriminator(), LATENT_DIM, name="dcgan")
gan.compile(
    g_optimizer=keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5),
    d_optimizer=keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5),
    loss_fn=keras.losses.BinaryCrossentropy(from_logits=True),
)
history = gan.fit(train_dataset, epochs=EPOCHS, callbacks=[ShowImages(fixed_noise)])

plt.plot(history.history["g_loss"], label="G"); plt.plot(history.history["d_loss"], label="D")
plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.show()
generator = gan.generator          # 이후 생성, 보간 코드에서 그대로 사용
```

#### 10-15-8. Conditional GAN (cGAN, 원하는 숫자 생성)
**사용처:** "라벨을 조건으로 넣어 원하는 숫자를 생성하라". **목적:** G 입력에 [z, y], D 입력에 [이미지, y]. 라벨은 Embedding으로 벡터화해 붙입니다.

```python
NUM_CLASSES = 10
(x_train, y_train), (_, _) = keras.datasets.mnist.load_data()
x_train = np.expand_dims((x_train.astype("float32") - 127.5) / 127.5, -1)
y_train = y_train.astype("int32")
cond_dataset = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(len(x_train), seed=SEED)
                .batch(BATCH_SIZE, drop_remainder=True)
                .prefetch(tf.data.AUTOTUNE))

def build_cond_generator():
    z_in = keras.Input(shape=(LATENT_DIM,))
    y_in = keras.Input(shape=(1,), dtype="int32")
    y_emb = layers.Flatten()(layers.Embedding(NUM_CLASSES, 50)(y_in))      # (None, 50)
    h = layers.Concatenate()([z_in, y_emb])                                # (None, 150)
    h = layers.Dense(7 * 7 * 128, use_bias=False)(h)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h)
    h = layers.Reshape((7, 7, 128))(h)
    h = layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False)(h)
    h = layers.BatchNormalization()(h); h = layers.ReLU()(h)
    out = layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh")(h)
    return keras.Model([z_in, y_in], out, name="cond_generator")

def build_cond_discriminator():
    x_in = keras.Input(shape=(28, 28, 1))
    y_in = keras.Input(shape=(1,), dtype="int32")
    y_map = layers.Reshape((28, 28, 1))(layers.Dense(28 * 28)(layers.Flatten()(layers.Embedding(NUM_CLASSES, 50)(y_in))))
    h = layers.Concatenate()([x_in, y_map])                                # (None, 28, 28, 2) 라벨을 채널로
    h = layers.Conv2D(64, 5, strides=2, padding="same")(h)
    h = layers.LeakyReLU(negative_slope=0.2)(h); h = layers.Dropout(0.3)(h)
    h = layers.Conv2D(128, 5, strides=2, padding="same")(h)
    h = layers.LeakyReLU(negative_slope=0.2)(h); h = layers.Dropout(0.3)(h)
    out = layers.Dense(1)(layers.Flatten()(h))
    return keras.Model([x_in, y_in], out, name="cond_discriminator")

cG, cD = build_cond_generator(), build_cond_discriminator()
cg_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
cd_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

@tf.function
def cond_train_step(real_images, labels):
    b = tf.shape(real_images)[0]
    labels = tf.reshape(labels, (-1, 1))
    noise = tf.random.normal([b, LATENT_DIM])
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake = cG([noise, labels], training=True)
        rl = cD([real_images, labels], training=True)
        fl = cD([fake, labels], training=True)
        gl = generator_loss(fl)
        dl = discriminator_loss(rl, fl)
    cg_opt.apply_gradients(zip(gt.gradient(gl, cG.trainable_variables), cG.trainable_variables))
    cd_opt.apply_gradients(zip(dt.gradient(dl, cD.trainable_variables), cD.trainable_variables))
    return gl, dl

for epoch in range(EPOCHS):
    gls, dls = [], []
    for imgs, labs in cond_dataset:
        g, d = cond_train_step(imgs, labs)
        gls.append(float(g)); dls.append(float(d))
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | G loss={np.mean(gls):.4f} | D loss={np.mean(dls):.4f}")

# 0~9 각 숫자 8개씩 생성
z = tf.random.normal([80, LATENT_DIM], seed=1)
y = np.repeat(np.arange(10), 8).reshape(-1, 1).astype("int32")       # [0×8, 1×8, ..., 9×8]
imgs = cG([z, y], training=False).numpy()[:, :, :, 0]
plt.figure(figsize=(8, 10))
for i in range(80):
    plt.subplot(10, 8, i + 1); plt.imshow(imgs[i], cmap="gray", vmin=-1, vmax=1); plt.axis("off")
plt.suptitle("cGAN: row = digit"); plt.show()
```

#### 10-15-9. Latent space arithmetic (잠재 공간 산술, 강의 L23)
**사용처:** 강의 "Semantic Structure in Latent Space: (z₁+z₂+z₃)/3 − (z₄+z₅+z₆)/3 + (z₇+z₈+z₉)/3", "latent 산술과 pixel 산술을 비교하라". **목적:** 속성(획 굵기)을 latent 벡터 덧셈, 뺄셈으로 옮깁니다. 강의의 "웃는 여자 − 무표정 여자 + 무표정 남자 = 웃는 남자"를 MNIST의 "굵은 0 − 얇은 0 + 얇은 1 = 굵은 1"로 바꾼 예입니다. 숫자 판정에는 13-7 5번의 분류기 `clf`를 씁니다.

```python
# (1) 많이 생성해서 숫자(clf)와 획 굵기(잉크 양)를 잰다
N = 3000
z_all = tf.random.normal([N, LATENT_DIM], seed=2024).numpy()          # (3000, 100)
imgs_all = generator(z_all, training=False).numpy()                   # (3000, 28, 28, 1), [-1, 1]
digits = clf.predict(imgs_all, verbose=0).argmax(axis=1)              # 예측 숫자
ink = ((imgs_all + 1) / 2).mean(axis=(1, 2, 3))                       # 밝은 픽셀 비율 ≈ 획 굵기

def pick(digit, thick=True, k=3):
    idx = np.where(digits == digit)[0]
    order = idx[np.argsort(ink[idx])]                                 # 잉크 적은 → 많은 순
    return order[-k:] if thick else order[:k]                         # 굵은 k개 / 얇은 k개

A = pick(0, thick=True)      # 굵은 0  (z1, z2, z3)
B = pick(0, thick=False)     # 얇은 0  (z4, z5, z6)
C = pick(1, thick=False)     # 얇은 1  (z7, z8, z9)

# (2) latent 산술: 각 그룹 평균 z로 계산 (강의 식 그대로)
z_result = z_all[A].mean(0) - z_all[B].mean(0) + z_all[C].mean(0)    # (100,)
eps = 0.25 * np.random.normal(size=(5, LATENT_DIM))                   # 강의 식의 + εᵢ (주변 샘플 여러 개)
z_results = (z_result[None, :] + eps).astype("float32")              # (5, 100)
out_latent = generator(z_results, training=False).numpy()

# (3) pixel 산술: 같은 연산을 이미지에 직접 (강의: 흐릿하고 나쁨)
out_pixel = imgs_all[A].mean(0) - imgs_all[B].mean(0) + imgs_all[C].mean(0)   # (28, 28, 1)

# (4) 그림
plt.figure(figsize=(12, 3))
titles = ["mean thick 0", "mean thin 0", "mean thin 1"]
for i, grp in enumerate([A, B, C]):
    avg_img = generator(z_all[grp].mean(0, keepdims=True), training=False)[0, :, :, 0]   # 평균 z의 이미지
    plt.subplot(1, 9, i + 1); plt.imshow(avg_img, cmap="gray", vmin=-1, vmax=1); plt.title(titles[i], fontsize=8); plt.axis("off")
plt.subplot(1, 9, 4); plt.imshow(np.clip(out_pixel[:, :, 0], -1, 1), cmap="gray", vmin=-1, vmax=1)
plt.title("pixel arith", fontsize=8); plt.axis("off")
for j in range(5):
    plt.subplot(1, 9, 5 + j); plt.imshow(out_latent[j, :, :, 0], cmap="gray", vmin=-1, vmax=1)
    plt.title("latent arith", fontsize=8); plt.axis("off")
plt.suptitle("thick 0 − thin 0 + thin 1  →  thick 1 ?"); plt.tight_layout(); plt.show()
print("latent 결과 예측 숫자:", clf.predict(out_latent, verbose=0).argmax(1))
print("잉크 양: thin 1 평균", ink[C].mean().round(3), "→ 결과", ((out_latent + 1) / 2).mean().round(3))
```

결과 해석: latent 산술 결과는 1 모양을 유지하면서 획이 굵어지는 경향이 보이고, pixel 산술은 0과 1이 겹친 흐릿한 이미지가 됩니다 (강의 "Pixel-space arithmetic produces poor, blurry results"). MNIST DCGAN은 속성이 깔끔하게 분리되어 있지 않아 결과가 매번 완벽하지는 않습니다.

#### 10-15-10. 클래스 평균 z 사이 보간 (숫자 a → 숫자 b)
**사용처:** "생성된 3을 8로 바꾸는 보간을 보여라". **목적:** 무작위 z1, z2 대신 분류기로 고른 숫자의 z를 씁니다 (13-8-9의 `z_all`, `digits` 사용).

```python
a, b = 3, 8
za = z_all[digits == a][0:1]                     # 숫자 3으로 판정된 z 하나 (1, 100)
zb = z_all[digits == b][0:1]                     # 숫자 8로 판정된 z 하나
alphas = np.linspace(0.0, 1.0, 10).astype("float32")
z_interp = tf.concat([(1.0 - t) * za + t * zb for t in alphas], axis=0)
imgs = generator(z_interp, training=False)
plt.figure(figsize=(12, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1); plt.imshow(imgs[i, :, :, 0], cmap="gray", vmin=-1, vmax=1); plt.axis("off")
plt.suptitle(f"{a} → {b}"); plt.show()
```

#### 10-15-11. 이미지 저장, GIF, Generator 저장과 불러오기
**사용처:** "epoch별 생성 이미지를 파일로 저장하라", "학습한 생성기를 저장해 다시 불러와 생성하라". **목적:** 결과 제출용.

```python
import os
os.makedirs("gan_images", exist_ok=True)

def save_grid(model, noise, epoch):
    imgs = model(noise, training=False).numpy()[:, :, :, 0]          # (16, 28, 28)
    tile = imgs.reshape(4, 4, 28, 28).transpose(0, 2, 1, 3).reshape(112, 112)
    plt.imsave(f"gan_images/epoch_{epoch:03d}.png", (tile + 1) / 2, cmap="gray", vmin=0, vmax=1)

# 학습 루프의 epoch 끝에:  save_grid(generator, fixed_noise, epoch + 1)

# GIF 만들기 (Colab에 imageio 기본 설치)
import glob
import imageio.v2 as imageio
files = sorted(glob.glob("gan_images/epoch_*.png"))
imageio.mimsave("dcgan.gif", [imageio.imread(f) for f in files], duration=0.5)

# Generator 저장/불러오기 (Sequential, 기본 레이어만 → custom_objects 불필요)
generator.save("dcgan_generator.keras")
G2 = keras.models.load_model("dcgan_generator.keras")
print(G2(tf.random.normal([4, LATENT_DIM]), training=False).shape)    # (4, 28, 28, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-16. [GAN] ProGAN 변형 출제 대비 (hub.load, 재현 가능한 seed, slerp, latent arithmetic, 저장)

**검색 키워드:** hub.load signatures default, progan 다른 로드 방법, stateless_normal, 재현성, 같은 seed 다른 이미지, slerp, spherical interpolation, interpolate_hypersphere, latent arithmetic ProGAN, 작은 이동, perturbation, 이미지 저장, save_img, 4x4 grid

#### 10-16-1. `hub.load` + signature로 불러오기 (hub.KerasLayer가 안 될 때)
**사용처:** `hub.KerasLayer`에서 에러가 나거나 Keras 3 모델 안에 넣으려다 실패할 때. **목적:** TensorFlow 공식 튜토리얼(Generate Artificial Faces with CelebA Progressive GAN Model) 방식입니다. Keras 레이어를 거치지 않고 SavedModel의 기본 서명 함수를 직접 호출합니다.

```python
import tensorflow as tf
import tensorflow_hub as hub

progan = hub.load("https://tfhub.dev/google/progan-128/1").signatures["default"]   # 서명 함수
latent_dim = 512

z = tf.random.normal([4, latent_dim], seed=12345)
images = progan(z)["default"]          # 딕셔너리로 반환 → "default" 키가 이미지 (4, 128, 128, 3)
print(images.shape)

plt.figure(figsize=(10, 3))
for i in range(4):
    plt.subplot(1, 4, i + 1); plt.imshow(np.clip(images[i].numpy(), 0, 1)); plt.axis("off")
plt.show()
```

#### 10-16-2. 구면 보간 (slerp, interpolate_hypersphere)
**사용처:** "선형 보간 대신 구면 보간을 하라", "중간 이미지가 흐려지지 않게 하라". **목적:** 보간 중에도 z의 노름(길이)을 유지합니다. 아래는 TF 공식 ProGAN 튜토리얼의 `interpolate_hypersphere` 함수와 같은 방식입니다.

```python
def interpolate_hypersphere(v1, v2, num_steps):
    """v1, v2: (512,) 또는 (1, 512). v2를 v1과 같은 노름으로 맞춘 뒤 선형 보간하고 다시 같은 노름으로 정규화"""
    v1_norm = tf.norm(v1)
    v2_norm = tf.norm(v2)
    v2_normalized = v2 * (v1_norm / v2_norm)
    vectors = []
    for step in range(num_steps):
        interpolated = v1 + (v2_normalized - v1) * step / (num_steps - 1)
        interpolated_norm = tf.norm(interpolated)
        interpolated_normalized = interpolated * (v1_norm / interpolated_norm)
        vectors.append(interpolated_normalized)
    return tf.stack(vectors)

z_start = tf.random.normal([latent_dim], seed=12345)          # (512,)
z_end = tf.random.normal([latent_dim], seed=11111)
z_sph = interpolate_hypersphere(z_start, z_end, 8)            # (8, 512)
z_lin = tf.stack([(1 - a) * z_start + a * z_end for a in np.linspace(0, 1, 8).astype("float32")])   # (8, 512)

print("linear 노름:", np.round(tf.norm(z_lin, axis=1).numpy(), 1))    # 가운데가 작아짐 (예: 22.6 … 16 … 22.6)
print("sphere 노름:", np.round(tf.norm(z_sph, axis=1).numpy(), 1))    # 모두 같음

imgs_lin = np.clip(module(z_lin).numpy(), 0, 1)
imgs_sph = np.clip(module(z_sph).numpy(), 0, 1)
plt.figure(figsize=(16, 4.5))
for i in range(8):
    plt.subplot(2, 8, i + 1);     plt.imshow(imgs_lin[i]); plt.axis("off"); plt.title("linear" if i == 0 else "")
    plt.subplot(2, 8, 8 + i + 1); plt.imshow(imgs_sph[i]); plt.axis("off"); plt.title("sphere" if i == 0 else "")
plt.tight_layout(); plt.show()
```

#### 10-16-3. 재현 가능한 seed (stateless_normal, NumPy RandomState)
**사용처:** "seed 12345 이미지를 다시 똑같이 만들어라", 보간의 시작 이미지가 3절의 Seed 12345 그림과 같아야 할 때. **목적:** `tf.random.normal(..., seed=s)`는 **같은 seed로 여러 번 호출하면 내부 카운터 때문에 매번 다른 값**이 나옵니다 (TF2 eager 동작. 셀을 다시 실행해도 그림이 바뀜). 그래서 노트북 4절의 `z_start`(seed=12345)는 3절의 "Seed 12345" z와 **같지 않을 수 있습니다.** 항상 같은 z가 필요하면 stateless 함수를 씁니다.

```python
def z_from_seed(seed, n=1):
    """같은 seed → 항상 같은 z (몇 번을 호출해도)"""
    return tf.random.stateless_normal([n, latent_dim], seed=[seed, 0])   # seed는 정수 2개

za = z_from_seed(12345)
zb = z_from_seed(12345)
print(bool(tf.reduce_all(za == zb)))           # True

ta = tf.random.normal([1, latent_dim], seed=12345)
tb = tf.random.normal([1, latent_dim], seed=12345)
print(bool(tf.reduce_all(ta == tb)))           # False (두 번째 호출은 다른 값)

# NumPy로 만들어도 됨 (항상 같은 값)
zn = np.random.RandomState(12345).normal(size=(1, latent_dim)).astype("float32")

# seed 비교 + 보간을 같은 z로 일관되게
seeds = [12345, 11111, 2026, 77777]
show_row(generate(tf.concat([z_from_seed(s) for s in seeds], 0)), [f"Seed {s}" for s in seeds])
z_interp, alphas = interpolate(z_from_seed(12345), z_from_seed(11111), 8)      # 첫/끝 이미지가 위 Seed 그림과 같음
show_row(generate(z_interp), [f"{a:.2f}" for a in alphas])
```

#### 10-16-4. 작은 이동 (perturbation), z 크기 조절
**사용처:** "latent에서 작은 이동이 이미지의 어떤 속성을 바꾸는지 보여라" (노트북 생각해 보기 1). **목적:** 한 z 주변에 작은 noise를 더한 이미지와, z 크기를 줄이거나 키운 이미지를 비교합니다.

```python
z0 = z_from_seed(2026)                                        # 13-13-3 함수
eps_list = [0.0, 0.1, 0.3, 0.5, 1.0]
noise = tf.random.stateless_normal([1, latent_dim], seed=[7, 7])
zs = tf.concat([z0 + e * noise for e in eps_list], axis=0)    # (5, 512)
show_row(generate(zs), [f"eps={e}" for e in eps_list], "small moves around one z")
# eps 0.1: 거의 같음, 0.3~0.5: 머리, 표정, 배경이 조금씩 바뀜, 1.0: 다른 사람에 가까움

scales = [0.0, 0.5, 1.0, 1.5]
show_row(generate(tf.concat([s * z0 for s in scales], 0)), [f"{s}·z" for s in scales], "scaling z")
# 0·z = 평균 얼굴(평범), 0.5·z = 덜 극단적, 1.5·z = 특징이 과장되고 깨지기 쉬움 (truncation과 같은 직관)
```

#### 10-16-5. Latent arithmetic (ProGAN)
**사용처:** "z_a − z_b + z_c 를 ProGAN에 넣어 보라". **목적:** 강의의 latent 산술을 고해상도 생성기에서 해 봅니다. 그룹 평균은 각자 이미지를 보고 같은 속성(예: 웃는 얼굴)인 seed를 골라 넣습니다.

```python
# 1) 후보 이미지 16장을 보고 속성별 seed를 고른다
cand = list(range(100, 116))
imgs = generate(tf.concat([z_from_seed(s) for s in cand], 0))
plt.figure(figsize=(12, 12))
for i, s in enumerate(cand):
    plt.subplot(4, 4, i + 1); plt.imshow(imgs[i]); plt.title(f"seed {s}"); plt.axis("off")
plt.tight_layout(); plt.show()

# 2) 예: A = 속성 있음(예: 웃음) 3개, B = 속성 없음 3개, C = 바꾸고 싶은 대상 3개 (seed는 그림을 보고 바꿔 넣기)
A_seeds, B_seeds, C_seeds = [100, 101, 102], [103, 104, 105], [106, 107, 108]
mean_z = lambda ss: tf.reduce_mean(tf.concat([z_from_seed(s) for s in ss], 0), axis=0, keepdims=True)   # (1, 512)
z_res = mean_z(A_seeds) - mean_z(B_seeds) + mean_z(C_seeds)

show_row(generate(tf.concat([mean_z(A_seeds), mean_z(B_seeds), mean_z(C_seeds), z_res], 0)),
         ["mean A", "mean B", "mean C", "A − B + C"], "ProGAN latent arithmetic")
```

#### 10-16-6. 여러 장을 grid로, 파일로 저장
**사용처:** "이미지 16장을 4×4로 보여라", "생성 이미지를 png로 저장하라". **목적:** 한 번 호출로 배치 생성 (B장 → (B, 128, 128, 3)).

```python
z = tf.random.stateless_normal([16, latent_dim], seed=[2026, 0])
imgs = generate(z)                                         # (16, 128, 128, 3)
grid = imgs.reshape(4, 4, 128, 128, 3).transpose(0, 2, 1, 3, 4).reshape(4 * 128, 4 * 128, 3)   # (512, 512, 3)
plt.figure(figsize=(8, 8)); plt.imshow(grid); plt.axis("off"); plt.title("ProGAN 4×4"); plt.show()

plt.imsave("progan_grid.png", grid)                        # [0,1] float → png
tf.keras.utils.save_img("progan_0.png", imgs[0])           # 한 장 저장 (0~1 float 자동 스케일)

# 보간 GIF
import imageio.v2 as imageio
z_interp, _ = interpolate(z_from_seed(12345), z_from_seed(11111), 30)
frames = (generate(z_interp) * 255).astype("uint8")       # (30, 128, 128, 3)
imageio.mimsave("progan_interp.gif", list(frames), duration=0.1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 10-17. [VQ-VAE] 변형 출제 대비 (codebook 크기, 차원, β, MNIST, CIFAR-10, token 해상도, codebook 시각화, Transformer prior)

**검색 키워드:** 변형, NUM_CODES 바꾸기, LATENT_DIM 바꾸기, commitment cost, MNIST VQ-VAE, CIFAR-10 VQ-VAE, 컬러, 14x14 token, codebook 시각화, autoencoder 비교, dead code 재초기화, Transformer prior, PixelCNN, 자기회귀 샘플링, 모델 저장

#### 10-17-1. codebook 크기(NUM_CODES), code 차원(LATENT_DIM), β(COMMITMENT_COST) 비교
상수를 바꾸면 encoder(마지막 채널), quantizer, decoder(입력 채널)를 **모두 다시 만들어야** 합니다. 비교 실험용 함수:

```python
def build_and_train_vqvae(num_codes=64, latent_dim=32, beta=0.25, epochs=5, lr=2e-3, verbose=0):
    global LATENT_DIM
    LATENT_DIM = latent_dim                                   # build_encoder/decoder가 전역 LATENT_DIM을 읽음
    enc = build_encoder()
    q = VectorQuantizer(num_codes, latent_dim, commitment_cost=beta, name="vector_quantizer")
    dec = build_decoder()
    inp = keras.Input(shape=(28, 28, 1))
    model = keras.Model(inp, dec(q(enc(inp))), name="vqvae")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    hist = model.fit(x_train, x_train, validation_data=(x_test, x_test),
                     epochs=epochs, batch_size=BATCH_SIZE, verbose=verbose)
    idx = q.get_code_indices(enc.predict(x_train[:5000], batch_size=256, verbose=0)).numpy()
    cnt = np.bincount(idx.ravel(), minlength=num_codes)
    p = cnt[cnt > 0] / cnt.sum()
    rec = model.predict(x_test[:2000], verbose=0)
    return {"enc": enc, "q": q, "dec": dec, "model": model, "hist": hist,
            "used": int((cnt > 0).sum()), "perplexity": float(np.exp(-(p * np.log(p)).sum())),
            "mse": float(np.mean((rec - x_test[:2000]) ** 2))}

results = {}
for K in [16, 64, 256]:                                       # codebook 크기 비교
    r = build_and_train_vqvae(num_codes=K, epochs=5)
    results[f"K={K}"] = r
    print(f"K={K:4d} | used {r['used']}/{K} | perplexity {r['perplexity']:.1f} | recon MSE {r['mse']:.5f}")

plt.figure(figsize=(7, 4))
for name, r in results.items():
    plt.plot(r["hist"].history["val_loss"], marker="o", label=name)
plt.xlabel("Epoch"); plt.ylabel("val total loss"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Codebook size comparison"); plt.show()

# 차원 / β 비교도 같은 함수로
# build_and_train_vqvae(latent_dim=16) / build_and_train_vqvae(latent_dim=64)
# build_and_train_vqvae(beta=0.1) / build_and_train_vqvae(beta=1.0)
LATENT_DIM = 32                                               # 실험 후 원래 값으로 복구
```
해석: K가 크면 표현력(복원)은 좋아질 수 있지만 안 쓰이는 code가 늘기 쉽습니다. β가 크면 encoder 출력이 code에 강하게 묶여 안정적이지만 복원이 약간 나빠질 수 있습니다.

#### 10-17-2. 데이터셋 바꾸기: MNIST
Fashion-MNIST와 shape이 같아 데이터 로드와 class 이름만 바꿉니다.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
class_names = [str(i) for i in range(10)]                     # "0" ~ "9"

# token edit 예: 숫자 1과 7
idx_a = np.where(y_test == 1)[0][0]
idx_b = np.where(y_test == 7)[0][0]
```

#### 10-17-3. 데이터셋 바꾸기: CIFAR-10 (32×32 컬러 → 8×8 token)
입력 채널 3, 크기 32 → 16 → 8이라 token map은 **8×8 = 64 token**. decoder 출력 채널 3. 코드북이 64이면 컬러 복원이 흐릿하므로 256~512 권장.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
x_train = x_train.astype("float32") / 255.0                   # 이미 (N, 32, 32, 3) → expand_dims 불필요
x_test = x_test.astype("float32") / 255.0
y_train, y_test = y_train.squeeze(), y_test.squeeze()
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

LATENT_DIM = 64
NUM_CODES = 256
H_IN, C_IN = 32, 3
H_LAT = H_IN // 4                                             # 8

def build_encoder():
    inputs = keras.Input(shape=(H_IN, H_IN, C_IN))
    x = layers.Conv2D(64, 4, strides=2, padding="same", activation="relu")(inputs)    # (16, 16, 64)
    x = layers.Conv2D(128, 4, strides=2, padding="same", activation="relu")(x)        # (8, 8, 128)
    outputs = layers.Conv2D(LATENT_DIM, 1, padding="same")(x)                         # (8, 8, 64)
    return keras.Model(inputs, outputs, name="encoder")

def build_decoder():
    inputs = keras.Input(shape=(H_LAT, H_LAT, LATENT_DIM))
    x = layers.Conv2DTranspose(128, 4, strides=2, padding="same", activation="relu")(inputs)   # (16, 16, 128)
    x = layers.Conv2DTranspose(64, 4, strides=2, padding="same", activation="relu")(x)         # (32, 32, 64)
    outputs = layers.Conv2D(C_IN, 3, padding="same", activation="sigmoid")(x)                  # (32, 32, 3)
    return keras.Model(inputs, outputs, name="decoder")

encoder = build_encoder()
quantizer = VectorQuantizer(NUM_CODES, LATENT_DIM, commitment_cost=COMMITMENT_COST, name="vector_quantizer")
decoder = build_decoder()
vqvae_inputs = keras.Input(shape=(H_IN, H_IN, C_IN))
vqvae = keras.Model(vqvae_inputs, decoder(quantizer(encoder(vqvae_inputs))), name="vqvae")
vqvae.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-3), loss="mse")
history = vqvae.fit(x_train, x_train, validation_data=(x_test, x_test), epochs=EPOCHS, batch_size=BATCH_SIZE)

# 바뀌는 부분: imshow는 cmap 없이 컬러, token map은 (8, 8), random token size=(n, 8, 8)
recon = vqvae.predict(x_test[:10], verbose=0)
plt.figure(figsize=(12, 3))
for i in range(10):
    plt.subplot(2, 10, i + 1); plt.imshow(x_test[i]); plt.axis("off")
    plt.subplot(2, 10, 10 + i + 1); plt.imshow(np.clip(recon[i], 0, 1)); plt.axis("off")
plt.suptitle("Top: Original | Bottom: Reconstruction"); plt.tight_layout(); plt.show()

random_token_maps = np.random.randint(0, NUM_CODES, size=(12, H_LAT, H_LAT), dtype=np.int32)
# remix 오른쪽 절반은 [:, 4:] 그대로 (8열 중 4~7)
```

#### 10-17-4. token 해상도 바꾸기: 14×14 = 196 token (한 번만 downsample)

```python
def build_encoder():
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 4, strides=2, padding="same", activation="relu")(inputs)    # (14, 14, 32)
    x = layers.Conv2D(64, 3, strides=1, padding="same", activation="relu")(x)         # (14, 14, 64) stride 1
    outputs = layers.Conv2D(LATENT_DIM, 1, padding="same")(x)                         # (14, 14, 32)
    return keras.Model(inputs, outputs, name="encoder")

def build_decoder():
    inputs = keras.Input(shape=(14, 14, LATENT_DIM))
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(inputs)               # (14, 14, 64)
    x = layers.Conv2DTranspose(32, 4, strides=2, padding="same", activation="relu")(x)  # (28, 28, 32)
    outputs = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="decoder")

# 이후 token map은 (14, 14), random token size=(n, 14, 14), 중앙 edit 예: [5:9, 5:9], 오른쪽 절반: [:, 7:]
```
token이 많을수록 복원은 선명하지만 압축률은 낮아지고, prior가 학습할 sequence가 길어집니다.

#### 10-17-5. codebook의 각 code가 무엇을 그리는지 보기 (전부 같은 token으로 채워 decode)

```python
const_maps = np.repeat(np.arange(NUM_CODES)[:, None, None], 7, axis=1)
const_maps = np.repeat(const_maps, 7, axis=2).astype(np.int32)       # (64, 7, 7): k번째 map은 전부 k
const_imgs = decode_token_maps(const_maps)

plt.figure(figsize=(10, 10))
for k in range(NUM_CODES):
    plt.subplot(8, 8, k + 1)
    plt.imshow(const_imgs[k].squeeze(), cmap="gray", vmin=0, vmax=1)
    plt.title(f"{k} ({counts[k]})", fontsize=6); plt.axis("off")     # 괄호 = 사용 횟수 (셀 12 counts)
plt.suptitle("Each code tiled over 7×7"); plt.tight_layout(); plt.show()

# codebook 벡터 자체를 2D로 (PCA)
from sklearn.decomposition import PCA
cb = quantizer.codebook.numpy()                                       # (64, 32)
xy = PCA(n_components=2).fit_transform(cb)
plt.figure(figsize=(6, 6))
plt.scatter(xy[:, 0], xy[:, 1], s=20 + 200 * counts / counts.max(), c=np.log1p(counts), cmap="viridis")
for k in range(NUM_CODES):
    plt.text(xy[k, 0], xy[k, 1], str(k), fontsize=7)
plt.title("Codebook vectors (PCA, size = usage)"); plt.show()
```

#### 10-17-6. 양자화 없는 오토인코더와 비교 (VQ 효과 확인)

```python
LATENT_DIM = 32
ae_enc, ae_dec = build_encoder(), build_decoder()
ae_in = keras.Input(shape=(28, 28, 1))
ae = keras.Model(ae_in, ae_dec(ae_enc(ae_in)), name="plain_ae")        # quantizer 없음 (연속 latent)
ae.compile(optimizer=keras.optimizers.Adam(2e-3), loss="mse")
ae_hist = ae.fit(x_train, x_train, validation_data=(x_test, x_test), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

ae_mse = np.mean((ae.predict(x_test, verbose=0) - x_test) ** 2)
vq_mse = np.mean((vqvae.predict(x_test, verbose=0) - x_test) ** 2)
print(f"plain AE MSE = {ae_mse:.5f} | VQ-VAE MSE = {vq_mse:.5f}")
# 연속 latent(7×7×32 실수)가 정보량이 훨씬 많아 보통 AE 복원이 더 좋음. 대신 VQ-VAE는 이산 token을 얻음
```

#### 10-17-7. dead code 재초기화 (codebook collapse 대응, 원본에는 없음)
쓰이지 않는 code를 실제 encoder 출력 벡터로 다시 설정하고 조금 더 학습합니다.

```python
def reset_dead_codes(sample_images, min_count=1):
    z = encoder.predict(sample_images, batch_size=256, verbose=0).reshape(-1, LATENT_DIM)   # (M, D)
    idx = quantizer.get_code_indices(z.reshape(-1, 1, 1, LATENT_DIM)).numpy().ravel()
    cnt = np.bincount(idx, minlength=NUM_CODES)
    dead = np.where(cnt < min_count)[0]
    cb = quantizer.codebook.numpy()
    cb[dead] = z[np.random.choice(len(z), size=len(dead), replace=False)]                  # 무작위 encoder 출력으로
    quantizer.codebook.assign(cb)
    print(f"reset {len(dead)} dead codes")

reset_dead_codes(x_train[:5000])
history2 = vqvae.fit(x_train, x_train, validation_data=(x_test, x_test), epochs=3, batch_size=BATCH_SIZE)
```

#### 10-17-8. 클래스별 평균 token 사용 히스토그램 (그래프 추가)

```python
plt.figure(figsize=(12, 6))
for c in range(10):
    t = quantizer.get_code_indices(encoder.predict(x_test[y_test == c][:500], verbose=0)).numpy()
    h = np.bincount(t.ravel(), minlength=NUM_CODES) / t.size
    plt.subplot(2, 5, c + 1); plt.bar(np.arange(NUM_CODES), h); plt.title(class_names[c], fontsize=8)
    plt.ylim(0, 0.6)
plt.suptitle("Code usage per class"); plt.tight_layout(); plt.show()
```

#### 10-17-9. 작은 Transformer prior로 token 생성 (왜 prior가 필요한지 직접 확인)
**사용처:** "random token 대신 prior로 token을 생성하라", "autoregressive 생성"
**목적:** 49개 token sequence를 다음 token 예측으로 학습(causal mask), 한 token씩 샘플링 → decoder. 균등 random token보다 훨씬 그럴듯한 이미지가 나옵니다.

```python
# ── 1) 학습 데이터: train 전체를 token sequence로 ──
SEQ_LEN = 49
START = NUM_CODES                                         # 시작 token 번호 = 64 (codebook 밖 번호)
VOCAB_IN = NUM_CODES + 1                                  # 입력 vocabulary 65 (0~63 + START)

train_tokens = quantizer.get_code_indices(
    encoder.predict(x_train, batch_size=512, verbose=0)
).numpy().reshape(-1, SEQ_LEN).astype("int32")            # (60000, 49)

prior_x = np.concatenate([np.full((len(train_tokens), 1), START, dtype="int32"),
                          train_tokens[:, :-1]], axis=1)  # 입력: [START, t0, ..., t47]
prior_y = train_tokens                                    # 정답: [t0, t1, ..., t48]  (한 칸 밀림)

# ── 2) 모델: token + 위치 임베딩 → causal self-attention 2층 → Dense(64) ──
class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, vocab_size, seq_len, dim, **kwargs):
        super().__init__(**kwargs)
        self.tok = layers.Embedding(vocab_size, dim)
        self.pos = layers.Embedding(seq_len, dim)

    def call(self, x):
        positions = tf.range(tf.shape(x)[-1])             # 0..48
        return self.tok(x) + self.pos(positions)          # (B, 49, dim)

D_MODEL = 128
p_in = keras.Input(shape=(SEQ_LEN,), dtype="int32")
h = TokenAndPositionEmbedding(VOCAB_IN, SEQ_LEN, D_MODEL)(p_in)
for _ in range(2):
    a = layers.MultiHeadAttention(num_heads=4, key_dim=D_MODEL // 4)(h, h, use_causal_mask=True)   # 미래 token 못 봄
    h = layers.LayerNormalization()(h + a)
    f = layers.Dense(256, activation="gelu")(h)
    f = layers.Dense(D_MODEL)(f)
    h = layers.LayerNormalization()(h + f)
p_out = layers.Dense(NUM_CODES)(h)                        # (B, 49, 64) 다음 token logits
prior = keras.Model(p_in, p_out, name="token_prior")

prior.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
prior.fit(prior_x, prior_y, batch_size=256, epochs=5, validation_split=0.1)

# ── 3) 자기회귀 샘플링: 한 위치씩 생성 ──
def sample_tokens(n=12, temperature=1.0, seed=0):
    rng = np.random.default_rng(seed)
    inp = np.zeros((n, SEQ_LEN), dtype="int32")
    inp[:, 0] = START
    out = np.zeros((n, SEQ_LEN), dtype="int32")
    for i in range(SEQ_LEN):
        logits = prior.predict(inp, verbose=0)[:, i, :] / temperature      # i번째 위치의 다음 token 분포 (n, 64)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = p / p.sum(axis=1, keepdims=True)                               # softmax
        tok = np.array([rng.choice(NUM_CODES, p=pi) for pi in p])          # 샘플링
        out[:, i] = tok
        if i + 1 < SEQ_LEN:
            inp[:, i + 1] = tok                                            # 다음 입력 위치에 채움
    return out.reshape(n, 7, 7)                                            # (n, 7, 7)

gen_maps = sample_tokens(12, temperature=1.0)
gen_imgs = decode_token_maps(gen_maps)
rand_imgs = decode_token_maps(np.random.randint(0, NUM_CODES, size=(12, 7, 7), dtype=np.int32))

plt.figure(figsize=(12, 4))
for i in range(12):
    plt.subplot(2, 12, i + 1); plt.imshow(rand_imgs[i].squeeze(), cmap="gray"); plt.axis("off")
    plt.subplot(2, 12, 12 + i + 1); plt.imshow(gen_imgs[i].squeeze(), cmap="gray"); plt.axis("off")
plt.suptitle("Top: uniform random tokens | Bottom: Transformer prior samples"); plt.tight_layout(); plt.show()
```
causal mask 덕분에 i번째 출력은 입력 0..i(= START, t0..t(i−1))만 보므로, 아직 채우지 않은 뒤쪽 0 값은 결과에 영향이 없습니다.

#### 10-17-10. 모델 저장/불러오기 (사용자 정의 레이어 get_config)
`.keras` 저장 시 `VectorQuantizer`에 `get_config`가 없으면 다시 불러올 때 오류가 납니다. 가중치만 저장하면 간단합니다.

```python
# 방법 1: 가중치만 (같은 코드로 모델을 다시 만든 뒤 load)
vqvae.save_weights("vqvae.weights.h5")
# ... 모델 재생성 후
vqvae.load_weights("vqvae.weights.h5")

# 방법 2: 전체 저장하려면 클래스에 get_config 추가
class VectorQuantizerSavable(VectorQuantizer):
    def get_config(self):
        config = super().get_config()
        config.update({"num_codes": self.num_codes, "code_dim": self.code_dim,
                       "commitment_cost": self.commitment_cost})
        return config
# 이 클래스로 모델을 만들어 vqvae.save("vqvae.keras"),
# 불러올 때 keras.models.load_model("vqvae.keras", custom_objects={"VectorQuantizerSavable": VectorQuantizerSavable})
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 11. 실습 과제, 직접 해보기 정답

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-1. [CNN] 실습 과제와 정답 코드 (Lab3 PDF 슬라이드별)

**검색 키워드:** Lab3, 실습 과제, PDF 슬라이드, 정답 코드, CIFAR-10 로딩, X_train[49999], cmap Greys

Lab3 PDF(30쪽)의 각 슬라이드 항목과 정답 코드 위치입니다. 앞 절에 이미 있는 코드는 위치만, PDF에만 있는 코드는 여기 적었습니다.

| PDF 쪽 | 슬라이드 | 할 일 | 정답 |
|---|---|---|---|
| 3 | The MNIST Dataset | 70,000장, 28×28, 10클래스, 60,000/10,000 확인 | [1-3](#3-4-cnn-데이터-준비-mnist-load_data-픽셀-값-확인-imshow) |
| 4 | Loading the MNIST Dataset | `mnist.load_data()` 후 크기 출력 | 1-3 |
| 5 | Visualizing the MNIST Dataset | 첫 장 `cmap='gray'`, 마지막 장(59999) `cmap='Greys'` | 1-3 |
| 6 | Viewing Pixel Values | 28×28 픽셀 행렬 출력 | 1-3 |
| 7 | Data Preprocessing | /255 스케일, `to_categorical` | [1-4](#4-5-cnn-전처리-스케일링-255-원핫-to_categorical-reshape-flatten--channel) |
| 9 | Preparing Input for the FC Network | `reshape(-1, 28*28)` → (60000, 784) | 1-4 |
| 10 | Fully Connected Network | 784→512→10 | [1-5](#5-2-cnn-모델-정의-fc-baseline-dense-78451210) |
| 11 | Training the FC Network | val 25%, epoch 30, batch 200, ES patience 10 | 1-2 셀 8 |
| 12 | FC Network: Results | evaluate, 학습곡선 (0.9798) | [1-9](#7-1-cnn-평가-학습곡선-evaluate-learning-curve-accuracy-curve) |
| 14 | Preparing Input for the CNN | `reshape(-1, 28, 28, 1)` | 1-4 |
| 15 | Basic CNN | 모델 정의, Trainable 1,200,074 | [1-6](#5-3-cnn-모델-정의-basic-cnn-conv2d-batchnormalization-relu-maxpooling2d) |
| 16 | Training the Basic CNN | batch 200, ES patience 5 | 1-2 셀 13 |
| 17 | Basic CNN: Results | 0.9883 | 1-9 |
| 19 | Improving the CNN Architecture | Basic의 한계 4가지와 개선 4가지 | 아래 (a) |
| 20 | Deeper CNN Architecture | 모델 정의, Trainable 897,130 | [1-7](#5-4-cnn-모델-정의-deeper-cnn-padding-same-use_bias-false-3-conv--2-pool) |
| 21 | Training with LR Scheduling | ReduceLROnPlateau | 아래 (b) (PDF 값 버전) |
| 22 | Deeper CNN: Results | 0.9937 | 1-9 |
| 23 | Examples of Incorrect Predictions | 오분류 20장 | [1-10](#7-2-cnn-오분류-샘플-확인-error-analysis-incorrect-predictions-4x5-grid) |
| 25 | Fashion MNIST Dataset | drop-in replacement | [1-11](#9-2-cnn-fashion-mnist로-확장-전체-코드-직접-해보기-15-정답) |
| 26 | CIFAR-10 Dataset | `cifar10.load_data()`, 첫 장과 49999번 | 아래 (c), 2장 |
| 28~30 | TensorBoard | 로그 폴더, 콜백, 실행 | 2장 |

**(a) PDF 19쪽: Basic CNN의 한계와 개선 (서술형 대비)**

| Basic CNN의 한계 | Deeper CNN의 개선 |
|---|---|
| conv 2개뿐이라 feature 계층이 얕음 | 세 번째 conv(128)로 더 풍부한 feature |
| padding 없는 conv가 공간 크기를 줄임 (28→26→24) | `padding="same"`으로 크기 유지 |
| pooling 1번 → Flatten 벡터가 큼 (9216) | 두 번째 pooling으로 차원 제어 (6272) |
| 학습률 고정 | ReduceLROnPlateau로 적응적 학습률 |

핵심 문장: "Deeper features, controlled downsampling, stronger classification."

**(b) PDF 21쪽 설정 그대로 Deeper CNN 학습 (슬라이드 버전)**

```python
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

early_stopping = EarlyStopping(monitor="val_loss", patience=5,       # 슬라이드: 5 (노트북: 8)
                               restore_best_weights=True)
checkpoint = ModelCheckpoint("mnist_cnn2_best.keras", monitor="val_loss",
                             save_best_only=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=2,                            # 슬라이드: 2 (노트북: 3)
                              min_lr=1e-5, verbose=1)

history = model.fit(X_train, y_train_onehot, validation_split=0.25,
                    epochs=30, batch_size=128,
                    callbacks=[early_stopping, checkpoint, reduce_lr], verbose=1)
```

**(c) PDF 26쪽: CIFAR-10 불러오기와 시각화**

```python
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

print("X_train:", X_train.shape)     # (50000, 32, 32, 3)  RGB 컬러
print("X_test:", X_test.shape)       # (10000, 32, 32, 3)
print(y_train.shape)                 # (50000, 1)  ← MNIST와 달리 2차원

plt.imshow(X_train[0])               # 컬러라서 cmap 없이
plt.show()
plt.imshow(X_train[49999])           # 마지막 학습 이미지 (50,000장이므로 49999)
plt.show()

class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
print(class_names[int(y_train[0, 0])])   # y_train[0]은 [6] 같은 배열이라 [0, 0]으로 꺼냄
```

**(d) 세 데이터셋 비교 (PDF 3, 25, 26쪽)**

| | MNIST | Fashion-MNIST | CIFAR-10 |
|---|---|---|---|
| 내용 | 손글씨 숫자 0~9 | 옷 10종 | 사물 10종 (airplane~truck) |
| 전체 | 70,000 | 70,000 | 60,000 |
| train / test | 60,000 / 10,000 | 60,000 / 10,000 | 50,000 / 10,000 |
| 크기 | 28×28 흑백 | 28×28 흑백 | 32×32×3 RGB |
| `X_train.shape` | (60000, 28, 28) | (60000, 28, 28) | (50000, 32, 32, 3) |
| `y_train.shape` | (60000,) | (60000,) | **(50000, 1)** |
| CNN 입력 | (28, 28, 1) | (28, 28, 1) | (32, 32, 3) |
| 출처 | Yann LeCun 등 | Zalando | Alex Krizhevsky, 2009 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-2. [CIFAR-10 TensorBoard] 실습 과제와 정답 코드 (확인할 내용 1~4, Lab3 PDF 28~30쪽)

**검색 키워드:** 확인할 내용, 과적합 시작 시점, overfitting epoch, 히스토그램 변화, 새로운 run 비교, Lab3 TensorBoard 과제

노트북 마지막 "확인할 내용" 4개와 PDF 28~30쪽 항목의 정답입니다.

| 번호 | 질문 | 모범 답 |
|---|---|---|
| 1 | Training loss와 validation loss가 함께 감소하는지 | Scalars 탭 `epoch_loss`에서 train/validation 곡선을 같이 봅니다. 초반에는 둘 다 감소, 어느 시점부터 validation이 평평해지거나 오릅니다. |
| 2 | Validation loss가 다시 증가한다면 overfitting 시작 시점 | validation loss가 **최저점**을 찍은 epoch 직후. `np.argmin(history.history["val_loss"]) + 1`로 확인. EarlyStopping이 복원한 epoch와 같습니다. |
| 3 | Histogram에서 parameter distribution이 epoch에 따라 어떻게 변하는지 | Histograms 탭에서 각 conv kernel, dense kernel 분포가 epoch이 지나며 **퍼지거나(분산 증가) 이동**합니다. 초기 epoch에서 크게 변하고 후반에는 거의 안 변하면 수렴. BN gamma/beta도 1, 0에서 벗어나 이동합니다. `histogram_freq=1`이 있어야 보입니다. |
| 4 | 다시 실행해 새 run을 만들고 두 결과 비교 | `log_dir`에 시각이 붙어 실행마다 새 폴더 → Runs 목록에 두 run이 생기고 Time Series/Scalars에서 겹쳐 비교. 시드를 바꾸거나 하이퍼파라미터를 바꿔 차이를 봅니다. |

**1, 2번 정답 코드: 곡선과 과적합 시작 epoch 숫자로 찾기**

```python
import numpy as np
import matplotlib.pyplot as plt

h = history.history
best = int(np.argmin(h["val_loss"]))                    # 0부터 센 인덱스
print(f"val_loss 최저 epoch = {best + 1}, val_loss = {h['val_loss'][best]:.4f}")
rising = [i + 1 for i in range(best + 1, len(h["val_loss"])) if h["val_loss"][i] > h["val_loss"][best]]
print("최저점 이후 val_loss가 더 높은 epoch:", rising)   # 비어 있지 않으면 그 시점부터 과적합

both_down = all(h["loss"][i + 1] <= h["loss"][i] for i in range(best)) and \
            all(h["val_loss"][i + 1] <= h["val_loss"][i] + 1e-3 for i in range(best))
print("최저점까지 train/val이 함께 감소했는가:", both_down)

plt.plot(h["loss"], label="Training Loss")
plt.plot(h["val_loss"], label="Validation Loss")
plt.axvline(best, color="red", ls="--", label=f"overfitting starts (epoch {best + 1})")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(); plt.show()
```

**3번 정답 코드: 가중치 분포를 직접 그려 비교 (TensorBoard Histograms와 같은 정보)**

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

class WeightSnapshot(tf.keras.callbacks.Callback):
    """epoch마다 첫 Conv2D와 첫 Dense kernel을 저장"""
    def on_train_begin(self, logs=None):
        self.conv = [l for l in self.model.layers if isinstance(l, tf.keras.layers.Conv2D)][0]
        self.dense = [l for l in self.model.layers if isinstance(l, tf.keras.layers.Dense)][0]
        self.snaps = {"conv": [], "dense": []}
    def on_epoch_end(self, epoch, logs=None):
        self.snaps["conv"].append(self.conv.get_weights()[0].ravel().copy())
        self.snaps["dense"].append(self.dense.get_weights()[0].ravel().copy())

snap = WeightSnapshot()
# history = model.fit(..., callbacks=[tensorboard_cb, early_stopping, checkpoint, snap])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key in zip(axes, ["conv", "dense"]):
    n = len(snap.snaps[key])
    for e in sorted(set([0, n // 2, n - 1])):
        ax.hist(snap.snaps[key][e], bins=60, alpha=0.5, label=f"epoch {e + 1}")
    ax.set_title(f"{key} kernel distribution"); ax.legend()
plt.show()
for key in ["conv", "dense"]:
    print(key, "std per epoch:", np.round([w.std() for w in snap.snaps[key]], 4))
```

**4번 정답 코드: 두 번째 run 만들기 (같은 모델을 새로 만들어 다시 학습)**

```python
import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping

tf.keras.utils.set_random_seed(7)                       # 다른 시드 (또는 하이퍼파라미터 변경)
model2 = tf.keras.models.clone_model(model)             # 같은 구조, 새 무작위 가중치
model2.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

log_dir2 = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")   # 새 폴더 = 새 run
history2 = model2.fit(X_train, y_train, validation_split=0.25, epochs=30, batch_size=128,
                      callbacks=[TensorBoard(log_dir=log_dir2, histogram_freq=1),
                                 EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)])
print("run1:", log_dir, " run2:", log_dir2)
# %tensorboard --logdir logs/fit   → Runs에서 두 run 체크해 비교
```

**PDF 26~30쪽 체크 항목**

| PDF 쪽 | 항목 | 정답 위치 |
|---|---|---|
| 26 | CIFAR-10 개요(60,000장, 50,000/10,000, 32×32×3, Krizhevsky 2009, 10클래스), `cifar10.load_data()`, `imshow(X_train[0])`, `imshow(X_train[49999])` | [2-3](#3-5-cifar-10-tensorboard-데이터-준비-cifar10load_data-class_names-2x5-샘플-시각화) |
| 28 | TensorBoard가 보여주는 것 5가지 (train/val loss, train/val accuracy, model graph, weight/bias 분포, 여러 run 비교) | [2-1](#12-7-cifar-10-tensorboard-한눈에-보기-l14_02-cifar-10-cnn--tensorboard-overview), [2-8](#6-4-cifar-10-tensorboard-tensorboard-실행과-탭-읽기-load_ext-tensorboard-scalars-graphs-histograms-time-series) |
| 29 | 로그 폴더 생성, `TensorBoard(log_dir=log_dir, histogram_freq=1)`, `fit(callbacks=[tensorboard_cb, early_stopping, checkpoint])`, `%load_ext tensorboard`, `%tensorboard --logdir logs/fit` | [2-6](#6-2-cifar-10-tensorboard-tensorboard-콜백-log_dir-timestamp-histogram_freq-earlystopping-modelcheckpoint), [2-8](#6-4-cifar-10-tensorboard-tensorboard-실행과-탭-읽기-load_ext-tensorboard-scalars-graphs-histograms-time-series) |
| 30 | Main Screen (Scalars 화면) | [2-8](#6-4-cifar-10-tensorboard-tensorboard-실행과-탭-읽기-load_ext-tensorboard-scalars-graphs-histograms-time-series) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-3. [LSTM 텍스트] 실습 과제와 정답 코드 (직접 해보기, 생각해 보기)

**검색 키워드:** 직접 해보기, MAX_LEN 비교, EMBED_DIM 비교, LSTM_UNITS 비교, sample_id, 생각해 보기

노트북 9장 "직접 해보기" 4개와 "생각해 보기" 3개입니다.

#### 11-3-1. MAX_LEN = 100 vs 200 비교

**사용처:** "MAX_LEN을 바꿔 성능을 비교하시오" → **목적:** 원본 데이터를 다시 불러와 길이만 바꿔 같은 조건으로 학습

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense

VOCAB_SIZE = 10_000
(X_train_raw, y_train), (X_test_raw, y_test) = imdb.load_data(num_words=VOCAB_SIZE)   # 패딩 전 원본 보관

def build_lstm(max_len, embed_dim=32, units=32):
    # 노트북과 같은 구조를 설정만 바꿔 만드는 함수
    model = Sequential([
        Input(shape=(max_len,)),
        Embedding(VOCAB_SIZE, embed_dim, mask_zero=True),
        LSTM(units),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def run(max_len=200, embed_dim=32, units=32):
    tf.keras.utils.set_random_seed(42)                       # 설정마다 같은 시드
    Xtr = pad_sequences(X_train_raw, maxlen=max_len, padding="post", truncating="post")
    Xte = pad_sequences(X_test_raw,  maxlen=max_len, padding="post", truncating="post")
    model = build_lstm(max_len, embed_dim, units)
    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    hist = model.fit(Xtr, y_train, validation_split=0.2, epochs=10, batch_size=128,
                     callbacks=[es], verbose=0)
    loss, acc = model.evaluate(Xte, y_test, verbose=0)
    return {"MAX_LEN": max_len, "EMBED_DIM": embed_dim, "LSTM_UNITS": units,
            "params": model.count_params(), "epochs": len(hist.history["loss"]),
            "best_val_loss": min(hist.history["val_loss"]),
            "test_loss": loss, "test_acc": acc}, hist

results, hists = [], {}
for L in [100, 200]:
    r, h = run(max_len=L)
    results.append(r); hists[f"MAX_LEN={L}"] = h
print(pd.DataFrame(results))

for name, h in hists.items():                                # val_loss 곡선 비교
    plt.plot(h.history["val_loss"], label=name)
plt.xlabel("Epoch"); plt.ylabel("Validation Loss"); plt.legend(); plt.grid(); plt.show()
```

#### 11-3-2. EMBED_DIM = 16, 32, 64 비교 / LSTM_UNITS = 16, 32, 64 비교

**사용처:** "임베딩 차원(또는 LSTM units)을 바꿔 비교하시오" → **목적:** 위 `run` 함수 재사용, 파라미터 수와 정확도를 표로

```python
# 3-7-1의 build_lstm, run, X_train_raw 등이 정의된 상태에서 실행
results = []
for d in [16, 32, 64]:
    r, _ = run(max_len=200, embed_dim=d, units=32)
    results.append(r)
for u in [16, 64]:                       # 32는 위에서 이미 했음
    r, _ = run(max_len=200, embed_dim=32, units=u)
    results.append(r)
df_res = pd.DataFrame(results)
print(df_res[["MAX_LEN", "EMBED_DIM", "LSTM_UNITS", "params", "epochs", "test_acc"]])
# 예상 파라미터 수 (계산값):
#  EMBED 16: 160,000 + 6,272 + 33 = 166,305
#  EMBED 32: 320,000 + 8,320 + 33 = 328,353
#  EMBED 64: 640,000 + 12,416 + 33 = 652,449
#  UNITS 16: 320,000 + 3,136 + 17 = 323,153
#  UNITS 64: 320,000 + 24,832 + 65 = 344,897
```

#### 11-3-3. sample_id를 바꿔 예측 확인 (여러 개, 틀린 리뷰 찾기)

**사용처:** "test 리뷰 몇 개의 실제/예측/확률을 출력하시오" → **목적:** 원문 단어와 함께 확인

```python
# 3-2 전체 코드 실행 후 (lstm_model, X_test, y_test 존재)
from tensorflow.keras.datasets import imdb

word_index = imdb.get_word_index()
index_word = {i + 3: w for w, i in word_index.items()}
index_word.update({0: "<PAD>", 1: "<START>", 2: "<OOV>"})

def decode_review(ids):
    return " ".join(index_word.get(int(i), "?") for i in ids if int(i) != 0)

label_name = {0: "Negative", 1: "Positive"}
for sample_id in [0, 1, 2, 10, 100]:
    prob = lstm_model.predict(X_test[sample_id:sample_id + 1], verbose=0)[0, 0]
    pred = int(prob >= 0.5)
    print(f"[{sample_id}] True={label_name[int(y_test[sample_id])]:8s} "
          f"Pred={label_name[pred]:8s} P(pos)={prob:.4f}")
    print("   ", decode_review(X_test[sample_id])[:150], "...")

# 틀린 리뷰 찾기
prob_all = lstm_model.predict(X_test, verbose=0).ravel()
wrong = np.where((prob_all >= 0.5).astype(int) != y_test)[0]
print("틀린 개수:", len(wrong), "/", len(y_test))
print("가장 확신하며 틀린 리뷰:", wrong[np.argmax(np.abs(prob_all[wrong] - 0.5))])
```

#### 11-3-4. 생각해 보기 정답

| 질문 | 답 |
|---|---|
| `MAX_LEN`이 너무 짧으면? | `truncating="post"`라서 200(또는 100) 토큰 이후의 내용이 버려집니다. 리뷰 끝의 결론("but overall it was terrible")이 잘리면 감성 판단 근거가 사라집니다. 길이 분포(3-6)를 보고 정합니다. |
| `LSTM_UNITS`를 키우면 파라미터는? | LSTM 파라미터 4(DH + H² + H)는 H에 대해 **제곱으로** 늘어납니다 (16→3,136, 32→8,320, 64→24,832). Dense도 H+1로 늘어납니다. 반면 Embedding(320,000)이 전체의 대부분이라 총합은 크게 변하지 않습니다. |
| 마지막 hidden state 하나로 긴 리뷰를 표현할 때 한계는? | 32차원 벡터 하나에 200 토큰 정보를 압축해야 해서 앞부분 정보가 희미해집니다 (LSTM이 완화하지만 완전히 해결하지 못함). 해결: `return_sequences=True` + 풀링, Bidirectional, Attention / Transformer (4장). |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-4. [Transformer 텍스트] 실습 과제와 정답 코드 (확인할 내용 1~4)

**검색 키워드:** 확인할 내용, positional embedding 없으면, padding mask 왜 필요, pooling 역할, binary multiclass 마지막 층

노트북 5장 "확인할 내용" 4개입니다. Lab4 PDF 3~9쪽은 같은 노트북의 목표, 설정, 코드, 결과 설명이며 별도 과제는 없습니다. 아래 정답 코드는 4-2 셀 1~4(클래스 정의와 IMDB 데이터)가 실행된 상태를 가정합니다.

#### 11-4-1. Q1. Positional embedding이 없다면 순서 정보는?

**답:** Self-attention은 가중합이라 위치를 구분하지 못합니다. 위치 임베딩을 빼면 순서 정보가 **전달되지 않고**, 풀링 후 출력은 단어 순서를 섞어도 같습니다 (bag-of-words와 같아짐). 그래서 토큰 임베딩에 위치 벡터를 더합니다.

```python
class TokenEmbeddingOnly(layers.Layer):
    """위치 임베딩을 뺀 버전 (비교 실험용)"""
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.supports_masking = True
        self.token_embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)

    def call(self, inputs):
        return self.token_embedding(inputs)           # 위치 벡터를 더하지 않음

    def compute_mask(self, inputs, mask=None):
        return keras.ops.not_equal(inputs, 0)

def build_classifier_nopos(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenEmbeddingOnly(VOCAB_SIZE, EMBED_DIM)(inputs)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
    x = MaskedGlobalMaxPooling1D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = (layers.Dense(1, activation="sigmoid")(x) if num_classes == 2
               else layers.Dense(num_classes, activation="softmax")(x))
    return keras.Model(inputs, outputs)

tf.keras.utils.set_random_seed(42)
nopos = build_classifier_nopos(2)
nopos.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
nopos.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                   restore_best_weights=True)], verbose=0)
print("위치 임베딩 없음 IMDB acc:", nopos.evaluate(X_test, y_test, verbose=0)[1])

# 순서 무관성 확인: 실제 토큰 순서를 뒤섞어도 예측이 (거의) 같음
x0 = X_test[:1].copy()
n_tok = int(np.sum(x0 != 0))
x_shuf = x0.copy()
x_shuf[0, :n_tok] = np.random.permutation(x0[0, :n_tok])
pair = nopos.predict(x0, verbose=0)[0, 0], nopos.predict(x_shuf, verbose=0)[0, 0]
print("원래 vs 섞음 (위치 없음):", pair)                         # 같은 값 (dropout은 추론 때 꺼짐)
print("원래 vs 섞음 (위치 있음):", imdb_model.predict(x0, verbose=0)[0, 0],
      imdb_model.predict(x_shuf, verbose=0)[0, 0])             # 다른 값 (imdb_model 학습 후)
```

> IMDB 감성 분류는 단어 존재만으로도 상당 부분 맞출 수 있어 정확도 차이가 작을 수 있습니다. 핵심은 "순서를 섞어도 예측이 같다"는 점입니다.

#### 11-4-2. Q2. Padding mask는 왜 필요한가?

**답:** PAD(0)는 실제 단어가 아닌데, mask가 없으면 (1) attention이 PAD 위치에도 가중치를 나눠 주고, (2) max pooling이 PAD 위치의 값을 뽑을 수 있습니다. 리뷰 길이에 따라 PAD 개수가 다르므로 같은 리뷰라도 PAD 수에 따라 표현이 달라집니다. mask는 attention에서 PAD 열을 −∞로, pooling에서 PAD를 −1e9로 바꿔 제외합니다.

```python
class TokenAndPositionEmbeddingNoMask(layers.Layer):
    """mask를 만들지 않는 버전 (비교용)"""
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_embedding = layers.Embedding(vocab_size, embed_dim)       # mask_zero=False
        self.position_embedding = layers.Embedding(max_len, embed_dim)

    def call(self, inputs):
        positions = keras.ops.arange(0, keras.ops.shape(inputs)[1], 1)
        return self.token_embedding(inputs) + self.position_embedding(positions)

def build_classifier_nomask(num_classes):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenAndPositionEmbeddingNoMask(MAX_LEN, VOCAB_SIZE, EMBED_DIM)(inputs)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)       # mask=None으로 호출됨
    x = MaskedGlobalMaxPooling1D()(x)                             # mask=None → 일반 max
    x = layers.Dropout(0.2)(x)
    outputs = (layers.Dense(1, activation="sigmoid")(x) if num_classes == 2
               else layers.Dense(num_classes, activation="softmax")(x))
    return keras.Model(inputs, outputs)

tf.keras.utils.set_random_seed(42)
nomask = build_classifier_nomask(2)
nomask.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
nomask.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
           callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                    restore_best_weights=True)], verbose=0)
print("mask 없음 IMDB acc:", nomask.evaluate(X_test, y_test, verbose=0)[1])
print("mask 있음 IMDB acc:", imdb_model.evaluate(X_test, y_test, verbose=0)[1])   # 4-2에서 학습한 모델

# PAD 비율 확인: 리뷰의 상당수가 200보다 짧아 뒤쪽이 0으로 채워짐
pad_ratio = np.mean(X_test == 0, axis=1)                       # 리뷰별 PAD 비율
print("PAD가 절반 넘는 리뷰 비율:", np.mean(pad_ratio > 0.5))
# mask가 PAD 열의 attention 가중치를 0으로 만드는 것은 4-4-2 코드로 확인
```

#### 11-4-3. Q3. Encoder 출력 시퀀스를 하나의 벡터로 만드는 pooling의 역할은?

**답:** 인코더 출력은 `(B, 200, 32)`로 토큰마다 벡터가 있는데, 분류기는 문장 하나당 벡터 하나 `(B, 32)`가 필요합니다. Pooling이 시간축을 요약합니다. Max pooling은 차원마다 "가장 강하게 반응한 토큰"의 값을 고르므로 감성 단어 하나가 결정적인 IMDB에 잘 맞습니다. 대안: masked average pooling, [CLS] 토큰, 마지막 토큰.

```python
class MaskedGlobalAveragePooling1D(layers.Layer):
    """PAD를 뺀 평균 풀링: Σ(mask·x) / Σmask"""
    def call(self, inputs, mask=None):
        if mask is None:
            return keras.ops.mean(inputs, axis=1)
        m = keras.ops.cast(keras.ops.expand_dims(mask, -1), inputs.dtype)     # (B, T, 1) 0/1
        return keras.ops.sum(inputs * m, axis=1) / keras.ops.maximum(keras.ops.sum(m, axis=1), 1.0)

def build_classifier_pool(num_classes, pool="max"):
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)(inputs)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
    if pool == "max":
        x = MaskedGlobalMaxPooling1D()(x)
    elif pool == "avg":
        x = MaskedGlobalAveragePooling1D()(x)         # 직접 만든 masked 평균
    elif pool == "keras_avg":
        x = layers.GlobalAveragePooling1D()(x)        # Keras 내장도 mask를 반영함
    x = layers.Dropout(0.2)(x)
    outputs = (layers.Dense(1, activation="sigmoid")(x) if num_classes == 2
               else layers.Dense(num_classes, activation="softmax")(x))
    return keras.Model(inputs, outputs)

for p in ["max", "avg"]:
    tf.keras.utils.set_random_seed(42)
    m = build_classifier_pool(2, pool=p)
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    m.fit(X_train, y_train, validation_split=0.2, epochs=10, batch_size=128,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                   restore_best_weights=True)], verbose=0)
    print(p, "pooling IMDB acc:", m.evaluate(X_test, y_test, verbose=0)[1])
```

#### 11-4-4. Q4. Binary와 multiclass에서 마지막 층은 어떻게 다른가?

**답:**

| | IMDB (binary) | Reuters (multiclass) |
|---|---|---|
| 출력층 | `Dense(1, activation="sigmoid")` | `Dense(46, activation="softmax")` |
| 출력 의미 | P(Positive) 하나 | 46개 클래스 확률 (합 1) |
| 손실 | `binary_crossentropy`: −[y log p + (1−y) log(1−p)] | `sparse_categorical_crossentropy`: −log p_y |
| 예측 | `(p >= 0.5).astype(int)` | `np.argmax(p, axis=1)` |
| 라벨 | 0/1 정수 | 0~45 정수 (원핫이면 `categorical_crossentropy`) |

인코더, 풀링은 그대로 두고 **마지막 classifier만 task에 맞게 바꿉니다** (노트북 5장 정리). `build_classifier(num_classes)`의 `if num_classes == 2` 분기가 이것입니다.

```python
# 이진 문제를 softmax 2개로 풀어도 됨 (동일한 결과를 내는 다른 표현)
def build_classifier_softmax2():
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = TokenAndPositionEmbedding(MAX_LEN, VOCAB_SIZE, EMBED_DIM)(inputs)
    x = TransformerEncoder(EMBED_DIM, NUM_HEADS, FF_DIM)(x)
    x = MaskedGlobalMaxPooling1D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(2, activation="softmax")(x)          # (B, 2)
    return keras.Model(inputs, outputs)

m2 = build_classifier_softmax2()
m2.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# 예측: np.argmax(m2.predict(X_test), axis=1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-5. [ViT 전이학습] 실습 과제와 정답 (확인할 내용, 생각해 보기, Lab4 PDF Key Details)

**검색 키워드:** ViT 확인할 내용, 생각해 보기, 처음부터 학습 vs fine-tuning, 작은 데이터 전이학습

#### 11-5-1. Lab4 PDF 11쪽 Key Details 체크 (코드 위치)

| PDF 항목 | 코드 위치 |
|---|---|
| Loads a pretrained ViT model from Hugging Face | `TFViTForImageClassification.from_pretrained(checkpoint, ...)` |
| Model: ViT-Base / Patch16 / 224 | `checkpoint = "google/vit-base-patch16-224-in21k"` |
| Input images are resized from 32×32 to 224×224 | `processor(images=example["img"], return_tensors="np")` |
| The classification head is replaced for 10 CIFAR-10 classes | `num_labels=10, ignore_mismatched_sizes=True` |
| Fine-tunes the pretrained ViT on CIFAR-10 | `model.compile(Adam(5e-5), ...)`, `model.fit(..., epochs=3)` |
| Uses a small subset for a short demonstration | `select(range(1000))`, `select(range(200))` |

#### 11-5-2. 확인할 내용 1~6 정답 코드

```python
# 1. 원래 32×32 → ViT 입력 224×224
print(np.array(dataset["train"][0]["img"]).shape)               # (32, 32, 3)
print(np.array(train_data[0]["pixel_values"]).shape)            # (1, 3, 224, 224)

# 2. ViT-Base는 ImageNet-21K에서 representation을 학습한 상태
print(model.config.hidden_size, model.config.num_hidden_layers)  # 768 12

# 3. 새 task에서는 10-class head
print(model.classifier)                                          # Dense, units=10
print(model.classifier.kernel.shape)                             # (768, 10)

# 4. ignore_mismatched_sizes=True: 백본은 유지, 크기가 다른 head는 새로 초기화
# 5. use_safetensors=False: PyTorch safetensors 변환 대신 tf_model.h5 직접 사용
# 6. 작은 subset → 높은 성능이 목적이 아님
print(len(train_data), len(val_data))                            # 1000 200
```

#### 11-5-3. 생각해 보기 정답

| 질문 | 답 |
|---|---|
| 처음부터 ViT를 학습하는 것과 pretrained ViT를 fine-tuning하는 것의 차이? | 처음부터 학습하면 86M개 파라미터를 무작위에서 시작해 이미지의 기본 특징(가장자리, 질감, 형태)부터 배워야 하므로 대규모 데이터와 긴 학습이 필요합니다. ViT는 CNN보다 inductive bias가 약해 작은 데이터에서 특히 불리합니다. Fine-tuning은 ImageNet-21K에서 이미 배운 범용 표현을 시작점으로 쓰고 헤드와 백본을 작은 lr로 조금만 조정하므로 적은 데이터, 적은 epoch로 높은 성능에 도달합니다. 비교 코드는 5-5-3 (scratch ViT) 참고. |
| 작은 dataset에서 transfer learning이 유리한 이유? | 학습할 데이터가 적으면 큰 모델은 과적합되기 쉬운데, 사전학습 가중치가 좋은 초기값과 일반적인 특징 추출기 역할을 하므로 새로 배워야 할 것이 헤드(7,690개)와 약간의 조정뿐입니다. 필요하면 백본을 얼려(5-9-2) 학습 파라미터를 더 줄일 수 있습니다. |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-6. [IK Transformer] 실습 과제와 정답 코드 (확인할 내용 1~4, PDF 체크 항목)

**검색 키워드:** IK 확인할 내용, Embedding 대신 Dense, 마지막 representation 이유, overfitting 판단, MAE 가장 큰 joint

노트북 "확인할 내용" 4개와 Lab4 PDF 14~18쪽 체크 항목입니다. 코드는 6-2를 실행한 상태를 가정합니다.

#### 11-6-1. Q1. Text와 달리 continuous input에서는 왜 Embedding 대신 Dense projection?

**답:** `Embedding`은 **정수 index → 표의 한 행**을 꺼내는 조회 층이라 입력이 0, 1, 2 같은 이산 토큰 ID여야 합니다. pose는 실수 6개(연속값)라 index로 쓸 수 없습니다. 대신 `Dense(64)`로 각 시점의 6차원 벡터를 64차원으로 **선형 투영**합니다 (z = xW + b, W ∈ ℝ^(6×64), 모든 시점에 같은 W). ViT에서 패치를 Linear로 투영하는 것과 같은 역할입니다.

```python
proj = layers.Dense(EMBED_DIM)
print(proj(X_train[:2]).shape)          # (2, 30, 64): Dense는 마지막 축(6)에만 적용
print(proj.kernel.shape)                # (6, 64)
```

#### 11-6-2. Q2. 왜 마지막 encoder representation만 사용하나?

**답:** 목표가 **마지막 시점 p₃₀의 관절각 y₃₀** 하나(many-to-one)이기 때문입니다. self-attention으로 각 위치 표현은 이미 다른 29개 위치 정보를 섞어 가지므로, 마지막 위치 h₃₀⁽²⁾에 현재 pose + 문맥이 모두 들어 있습니다. 평균 풀링을 쓰면 다른 pose들의 정보가 같은 비중으로 섞여 마지막 시점과 관계가 흐려집니다. 비교 코드:

```python
def build_ik_model(pool="last", time_steps=TIME_STEPS, embed_dim=64, num_heads=4, ff_dim=128,
                   num_layers=2, lr=1e-4):
    inputs = keras.Input(shape=(time_steps, 6))
    x = layers.Dense(embed_dim)(inputs)
    x = SinusoidalPositionalEncoding(time_steps, embed_dim)(x)
    for _ in range(num_layers):
        x = TransformerEncoder(embed_dim, num_heads, ff_dim)(x)
    if pool == "last":
        x = layers.Lambda(lambda t: t[:, -1, :])(x)          # 노트북 방식
    elif pool == "avg":
        x = layers.GlobalAveragePooling1D()(x)               # 전체 평균
    elif pool == "max":
        x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    outputs = layers.Dense(6)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model

def fit_eval(model, Xtr=X_train, Ytr=Y_train, Xva=X_val, Yva=Y_val, Xte=X_test, Yte=Y_test,
             epochs=100, batch_size=64, patience=10):
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    h = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=epochs, batch_size=batch_size,
                  callbacks=[es], verbose=0)
    pred = scaler_Y.inverse_transform(model.predict(Xte, verbose=0))
    true = scaler_Y.inverse_transform(Yte)
    return np.mean(np.abs(true - pred), axis=0), h          # 관절별 MAE (6,), history

rows = {}
for p in ["last", "avg"]:
    keras.utils.set_random_seed(42)
    mae_j, _ = fit_eval(build_ik_model(pool=p), epochs=30)  # 시간 절약용 30 epoch
    rows[p] = np.append(mae_j, mae_j.mean())
print(pd.DataFrame(rows, index=[c.replace("_out", "") for c in joint_columns] + ["overall"]).round(4))
```

#### 11-6-3. Q3. Training loss는 계속 감소하는데 validation loss가 증가한다면?

**답:** **과적합(overfitting)**입니다. 모델이 train 윈도우의 패턴(이 데이터에서는 특히 20행씩 반복되는 배치 순서)을 외우고 일반화하지 못하는 것입니다. PDF 18쪽 결과가 바로 이 경우이고, `EarlyStopping(restore_best_weights=True)`가 val loss 최저 epoch의 가중치로 되돌립니다. 대응: dropout 증가, 모델 축소, weight decay, 더 이른 종료.

```python
# best epoch과 과적합 시작 지점 확인
val = np.array(history.history["val_loss"])
best = int(np.argmin(val))
print("best epoch (1부터):", best + 1, " best val_loss:", val[best].round(4))
print("마지막 epoch train/val:", history.history["loss"][-1], val[-1])

plt.plot(history.history["loss"], label="Train")
plt.plot(val, label="Validation")
plt.axvline(best, color="r", ls="--", label=f"best epoch {best + 1}")
plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.legend(); plt.grid(alpha=0.3); plt.show()

# 과적합 억제 예: dropout 0.3 + AdamW
class TransformerEncoderDrop(TransformerEncoder):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__(embed_dim, num_heads, ff_dim, dropout=0.3)   # 부모 클래스에 dropout만 바꿔 전달
```

#### 11-6-4. Q4. 어떤 joint에서 MAE가 가장 큰가?

**답:** PDF 18쪽 기준 **q6 (3.4395 rad)**가 가장 크고, 다음이 q4 (1.7595). 가장 작은 것은 q3 (0.0696). 관절마다 값의 범위가 다르므로(q6는 약 ±2π) 범위로 나눈 상대 오차도 함께 봅니다.

```python
mae_each = np.mean(np.abs(Y_true - Y_pred), axis=0)
names = [c.replace("_out", "") for c in joint_columns]
print("MAE 최대 관절:", names[int(np.argmax(mae_each))], mae_each.max().round(4))
print("MAE 최소 관절:", names[int(np.argmin(mae_each))], mae_each.min().round(4))

# 상대 오차: MAE / 관절별 표준편차, 평균 예측 baseline과 비교
std_each = Y_true.std(axis=0)
baseline = np.mean(np.abs(Y_true - scaler_Y.mean_), axis=0)     # train 평균으로 예측했을 때
table = pd.DataFrame({"MAE": mae_each, "std": std_each, "MAE/std": mae_each / std_each,
                      "mean-baseline MAE": baseline}, index=names)
print(table.round(4))
```

#### 11-6-5. PDF 체크 항목 정리

| PDF 항목 (쪽) | 코드 |
|---|---|
| Input: 30 end-effector poses, 각 [x, y, z, yaw, pitch, roll] (14) | `pose_columns`, `TIME_STEPS = 30` |
| Output: 마지막 시점 관절각 [q1..q6] (14) | `Ys.append(Y[i + time_steps - 1])` |
| Chronological split 70/15/15, train에만 scaler fit, 분할 안에서 윈도우 (15) | 셀 4~6 |
| Window 30, stride 1, train/test 윈도우 겹침 방지 (15) | `create_sequences`를 분할별 호출 |
| Input Projection 6 → 64 (16) | `layers.Dense(EMBED_DIM)` |
| Sinusoidal PE, 학습 파라미터 없음 (16) | `SinusoidalPositionalEncoding` |
| heads 4, FFN 128, encoder 블록 2 (16) | `NUM_HEADS = 4`, `FF_DIM = 128`, `encoder1`, `encoder2` |
| 마지막 representation h₃₀⁽²⁾ → Dense(64) → ŷ₃₀ ∈ ℝ⁶ (17) | `Lambda(x[:, -1, :])`, `Dense(64)`, `Dense(6)` |
| Loss MSE, val loss 기반 early stopping (17) | `loss="mse"`, `EarlyStopping(monitor="val_loss")` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-7. [시계열 Decoder] 실습 과제와 정답 코드 (Lab4 PDF: Decoder-only Transformer Time Series Forecasting)

Lab4 PDF의 decoder-only 시계열 부분(슬라이드 20~26)에 나온 항목을 전부 코드로 확인합니다.

#### 11-7-1. 과제 1. Key Settings 확인: Target OT, univariate, Lookback 96, Prediction length 24

```python
print(df.columns.tolist())                             # ['date','HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
print('Target: OT, Univariate, ot.shape =', ot.shape)  # (17420, 1)
print('Lookback =', CONTEXT_LEN, ', Prediction length =', PRED_LEN, ', MODEL_LEN =', MODEL_LEN)   # 96, 24, 119
```

#### 11-7-2. 과제 2. Chronological split (70/15/15) + StandardScaler는 train에만 fit

```python
print(train_end, val_end, n)                           # 12194 14807 17420
print(len(train_raw) / n, len(val_raw) / n, len(test_raw) / n)   # 0.70, 0.15, 0.15
print('train mean/std (scaled):', train_scaled.mean(), train_scaled.std())   # 0, 1
print('test  mean/std (scaled):', test_scaled.mean(), test_scaled.std())     # 0, 1이 아님 (train 통계로 변환했으므로 정상)
```

#### 11-7-3. 과제 3. Training sequence: decoder input [x(t−95) … x(t+23)], target [x(t+1) … x(t+24)]

```python
i = 0
print('decoder input 길이:', X_train[i].shape[0])                     # 119
print('입력 앞 96 = 과거   :', np.allclose(X_train[i, :96, 0], train_scaled[i:i + 96, 0]))
print('입력 뒤 23 = 정답 앞 23:', np.allclose(X_train[i, 96:, 0], y_train[i, :23, 0]))
print('target = x(t+1)..x(t+24):', np.allclose(y_train[i, :, 0], train_scaled[i + 96:i + 120, 0]))
```

#### 11-7-4. 과제 4. Teacher forcing: 정답 이전 값 제공, 24 위치 병렬 학습, causal mask로 뒤쪽 값 차단

- 정답: `model.fit(X_train, y_train, ...)` 한 번 호출이 24개 위치 손실을 동시에 계산합니다(출력 `(B, 24, 1)` 전체에 MSE).
- 뒤쪽 값 차단 확인은 [7-7-3 누수 검사 코드](#5-24-시계열-decoder-causal-mask를-직접-만들어-넘기기-attention_mask-tril)를 실행합니다.

#### 11-7-5. 과제 5. Input projection 96×1 → 96×64 (실제 입력은 119×1 → 119×64)

```python
print(backbone.layers[0].output.shape)                 # (None, 119, 1)  입력
print(backbone.layers[1].output.shape)                 # (None, 119, 64) Dense(64) 투영 뒤
```

#### 11-7-6. 과제 6. Decoder blocks: heads 4, FFN 128, 블록 2개

```python
backbone.summary()                                     # InputLayer, Dense, LearnedPositionalEmbedding, DecoderBlock × 2, Dense
print('heads:', decoder1.attention.num_heads, 'key_dim:', decoder1.attention.key_dim)   # 4, 16
print('FFN:', decoder1.dense1.units)                   # 128
```

#### 11-7-7. 과제 7. Causal self-attention 표(Q1~Q4 × K/V1~K/V4) 재현

```python
L = 4
print(np.tril(np.ones((L, L), dtype=int)))             # 행 = Query, 열 = Key/Value, 1 = ✓
```

#### 11-7-8. 과제 8. Direct vs Residual (r(t+k) = x(t+k) − x(t)) 학습과 비교

정답은 [7-3](#9-9-시계열-decoder-l19_04a-전체-코드-direct-prediction-처음부터-끝까지), [7-4](#9-10-시계열-decoder-l19_04b-전체-코드-residual-prediction-처음부터-끝까지) 전체 코드입니다. 한 노트북에서 두 모델을 다 학습해 표로 비교하려면:

```python
import pandas as pd
import numpy as np
import keras
from keras import layers
from sklearn.metrics import mean_squared_error, mean_absolute_error

def build_decoder_models():
    inputs = keras.Input(shape=(MODEL_LEN, 1))
    x = layers.Dense(EMBED_DIM)(inputs)
    x = LearnedPositionalEmbedding(MODEL_LEN, EMBED_DIM)(x)
    x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
    x = DecoderBlock(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)(x)
    all_out = layers.Dense(1)(x)
    bb = keras.Model(inputs, all_out)
    out = layers.Lambda(lambda t: t[:, -PRED_LEN:, :])(all_out)
    m = keras.Model(inputs, out)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), loss='mse', metrics=['mae'])
    return bb, m

def ar_forecast(bb, past, residual):
    B = past.shape[0]
    buf = np.zeros((B, MODEL_LEN, 1), dtype='float32'); buf[:, :CONTEXT_LEN] = past
    base = past[:, -1, 0]
    preds = np.zeros((B, PRED_LEN), dtype='float32')
    for s in range(PRED_LEN):
        o = bb(buf, training=False).numpy()[:, CONTEXT_LEN - 1 + s, 0]
        v = base + o if residual else o
        preds[:, s] = v
        if s < PRED_LEN - 1:
            buf[:, CONTEXT_LEN + s, 0] = v
    return preds

def to_real(a):
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

base_tr = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
base_va = X_val[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]
rows = []
y_true = y_test[..., 0]
for name, residual in [('Direct', False), ('Residual', True)]:
    keras.utils.set_random_seed(42)
    bb, m = build_decoder_models()
    ytr = y_train - base_tr if residual else y_train
    yva = y_val - base_va if residual else y_val
    m.fit(X_train, ytr, validation_data=(X_val, yva), epochs=100, batch_size=64, shuffle=False,
          callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
          verbose=0)
    pred = np.concatenate([ar_forecast(bb, X_test[s:s + 256, :CONTEXT_LEN], residual)
                           for s in range(0, len(X_test), 256)])
    rows.append([name, mean_squared_error(y_true.ravel(), pred.ravel()),
                 mean_absolute_error(y_true.ravel(), pred.ravel()),
                 mean_squared_error(to_real(y_true).ravel(), to_real(pred).ravel()),
                 mean_absolute_error(to_real(y_true).ravel(), to_real(pred).ravel())])

lv = np.repeat(X_test[:, CONTEXT_LEN - 1, 0][:, None], PRED_LEN, axis=1)
rows.append(['Last Value', mean_squared_error(y_true.ravel(), lv.ravel()),
             mean_absolute_error(y_true.ravel(), lv.ravel()),
             mean_squared_error(to_real(y_true).ravel(), to_real(lv).ravel()),
             mean_absolute_error(to_real(y_true).ravel(), to_real(lv).ravel())])
print(pd.DataFrame(rows, columns=['Model', 'Norm MSE', 'Norm MAE', 'MSE (°C²)', 'MAE (°C)']).round(4))
```

#### 11-7-9. 과제 9. Forecast examples와 Discussion (exposure bias, drift)

- Exposure bias: 학습은 정답 입력, 추론은 자기 예측 입력 → 오차 누적.
- Residual이 drift를 줄이는 이유: 매 step 예측이 x(t) + r̂로 **고정된 기준점에 묶여** 있어, Direct처럼 앞 예측값이 틀리면 그 틀린 값에서 다시 출발하는 일이 줄어듭니다.
- exposure bias 크기를 숫자로 확인하는 코드(teacher-forced 평가 vs 자기회귀 평가):

```python
# 분석용: test 미래 정답을 입력에 넣은 teacher-forced 예측 (실제 예측에서는 쓸 수 없는 정보)
y_pred_tf = model.predict(X_test, batch_size=512, verbose=0)[..., 0]     # (N, 24)
# Residual 모델이면: y_pred_tf = model.predict(X_test)[..., 0] + X_test[:, CONTEXT_LEN - 1, 0][:, None]

mae_tf = np.abs(y_pred_tf - y_test[..., 0]).mean(axis=0)                 # horizon별 MAE
mae_ar = np.abs(y_pred_ar - y_test[..., 0]).mean(axis=0)

plt.figure(figsize=(8, 4))
plt.plot(range(1, PRED_LEN + 1), mae_tf * scaler.scale_[0], 'o-', label='Teacher-forced (정답 입력)')
plt.plot(range(1, PRED_LEN + 1), mae_ar * scaler.scale_[0], 's-', label='Autoregressive (자기 예측 입력)')
plt.xlabel('Horizon (hour)'); plt.ylabel('MAE (°C)'); plt.title('Exposure bias: error accumulation')
plt.legend(); plt.grid(True); plt.show()
```

- 두 곡선의 차이가 커질수록 exposure bias가 크다는 뜻입니다. MAE(°C) = 표준화 MAE × `scaler.scale_[0]`(약 8.35)입니다.

#### 11-7-10. 과제 10. PDF에 적힌 노트북 이름

PDF 슬라이드에는 `L19_04a_Transformer_Decoder_ETTh1_Direct.ipynb`와 `Lab5_5_Transformer_Decoder_ETTh1_residual.ipynb`로 적혀 있지만, 수업 GitHub의 실제 파일 이름은 `L19_04b_Transformer_Decoder_ETTh1_Residual.ipynb`입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-8. [시계열 Enc-Dec] 실습 과제와 정답 코드 (Lab4 PDF: Encoder-Decoder Transformer with Auxiliary Context)

Lab4 PDF 슬라이드 28~34 항목을 코드로 확인합니다.

#### 11-8-1. 과제 1. Objective / Dataset / Key Settings 확인 (encoder 입력 6 보조변수, decoder 입력 OT)

```python
print('Target:', target_column)                        # OT
print('Auxiliary:', aux_columns)                       # HUFL, HULL, MUFL, MULL, LUFL, LULL
print('Encoder input:', X_enc_train.shape[1:])         # (96, 6)
print('Decoder input:', X_dec_train.shape[1:])         # (119, 1)
```

#### 11-8-2. 과제 2. Encoder input은 과거 보조변수만 사용 (c(t−95) … c(t) ∈ ℝ^(96×6))

```python
i = 0
print(np.allclose(X_enc_train[i], aux_train[i:i + CONTEXT_LEN]))          # True: 과거 96 시점
print('encoder 마지막 시점 = 현재 t 인덱스', i + CONTEXT_LEN - 1,
      ', 첫 예측 시점 t+1 인덱스', i + CONTEXT_LEN)                         # 미래 보조변수는 안 들어감
```

#### 11-8-3. 과제 3. Decoder input [x(t−95) … x(t), x(t+1) … x(t+23)] = 과거 OT lookback + teacher forcing 입력

```python
print(np.allclose(X_dec_train[i, :CONTEXT_LEN], ot_train[i:i + CONTEXT_LEN]))   # 과거 OT
print(np.allclose(X_dec_train[i, CONTEXT_LEN:], y_train[i, :-1]))              # 미래 OT 앞 23 (teacher forcing)
print(np.allclose(y_train_res[i], y_train[i] - X_dec_train[i, CONTEXT_LEN - 1]))   # residual 정의
```

#### 11-8-4. 과제 4. Transformer Encoder: input projection 96 × 6 → 96 × 64, encoder blocks 2개

```python
print(encoder_projection.output.shape)                 # (None, 96, 64)
print(encoder_outputs.shape)                           # (None, 96, 64) → decoder의 K, V
encoder_model.summary()
```

#### 11-8-5. 과제 5. Transformer Decoder: causal self-attention + cross-attention(query=x, key=value=encoder_outputs)

정답 코드는 [8-2 셀 7 DecoderBlock](#9-11-시계열-enc-dec-전체-코드-l19_05-처음부터-끝까지)입니다. 동작 확인:

```python
print(decoder1.self_attention.num_heads, decoder1.cross_attention.num_heads)   # 4 4
# cross-attention 가중치 shape = (B, heads, query 길이 119, key 길이 96) → 8-4-3 코드 실행
```

#### 11-8-6. 과제 6. Teacher forcing으로 residual 학습 (MSE loss on r(t+1) … r(t+24))

정답: 8-2 셀 9 `model.fit([X_enc_train, X_dec_train], y_train_res, ...)`.

#### 11-8-7. 과제 7. Experimental Results 표 재현 (Enc-Dec Residual / Dec Residual / Last Value Base)

정답: [8-3-8](#8-3-시계열-enc-dec-세-모델-비교-표--그래프-enc-dec--dec-only--last-value) 코드. 교안 값은 [8-8](#12-39-시계열-enc-dec-노트북교안-결과-수치-enc-dec-vs-dec-only-vs-last-value)에 있습니다.

#### 11-8-8. 과제 8. Discussion: 보조변수 context가 도움이 되는가, Last Value가 여전히 강한가

- 교안 결론: "Auxiliary context improves autoregressive forecasting." (Dec-only 2.13°C → Enc-Dec 1.68°C), "Cross-attention provides useful information from related variables.", "Last Value remains a strong baseline." (1.46°C로 여전히 가장 좋음)
- 보조변수가 실제로 쓰이는지 **ablation**으로 확인하는 코드 (encoder 입력을 0으로 바꿔 예측):

```python
def evaluate_with_aux(aux_input):
    preds = []
    for s in range(0, len(aux_input), 512):
        e = min(s + 512, len(aux_input))
        p = autoregressive_forecast_batch(tf.convert_to_tensor(aux_input[s:e], tf.float32),
                                          tf.convert_to_tensor(X_dec_test[s:e, :CONTEXT_LEN], tf.float32)).numpy()
        preds.append(p[..., 0])
    p = np.concatenate(preds)
    p_real = ot_scaler.inverse_transform(p.reshape(-1, 1)).reshape(p.shape)
    return mean_absolute_error(y_test_real.ravel(), p_real.ravel())

print('원래 보조변수     MAE(°C):', evaluate_with_aux(X_enc_test))
print('보조변수 0으로    MAE(°C):', evaluate_with_aux(np.zeros_like(X_enc_test)))
rng = np.random.default_rng(0)
print('샘플 순서 섞기    MAE(°C):', evaluate_with_aux(X_enc_test[rng.permutation(len(X_enc_test))]))
# 0/섞기 했을 때 MAE가 커지면 모델이 보조변수 정보를 실제로 쓰고 있다는 뜻
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-9. [시계열 Patch] 실습 과제와 정답 코드 (Lab4 PDF Further Studies + 노트북 "직접 해보기", "Discussion")

#### 11-9-1. 과제 1 (PDF Patching). 96-step 시퀀스를 겹치는 patch로: patch length 16, stride 8 → 11 patch token

```python
PATCH_LEN, STRIDE, LOOKBACK = 16, 8, 96
N_PATCHES = (LOOKBACK - PATCH_LEN) // STRIDE + 1
print(N_PATCHES)                                       # 11
print([(s, s + PATCH_LEN - 1) for s in range(0, LOOKBACK - PATCH_LEN + 1, STRIDE)])
# [(0, 15), (8, 23), (16, 31), (24, 39), (32, 47), (40, 55), (48, 63), (56, 71), (64, 79), (72, 87), (80, 95)]
print(X_train_patch.shape)                             # (12075, 11, 16): 각 token = 지역 시간 패턴 16 step
```

#### 11-9-2. 과제 2 (PDF Multivariate Channel-Independent). 각 채널을 shared Transformer encoder로 독립 처리 (OT→OT, HUFL→HUFL, …, LULL→LULL)

정답: [9-3 셀 6](#9-13-시계열-patch-fs_02-전체-코드-multivariate-channel-independent-patch-transformer) `to_channel_independent_inputs`. 채널마다 자기 자신의 미래를 예측하는지 확인:

```python
B_test = X_test.shape[0]
pred_all = np.transpose(model.predict(X_test_ci, batch_size=512, verbose=0)
                        .reshape(B_test, NUM_CHANNELS, PRED_LEN), (0, 2, 1))   # (B, 24, 7)
for i, ch in enumerate(CHANNELS):                      # 채널 i 입력 → 채널 i 출력 (OT→OT, HUFL→HUFL, ...)
    print(f'{ch:5s} → {ch:5s}  residual MAE (norm): '
          f'{np.abs(pred_all[:, :, i] - y_test_res[:, :, i]).mean():.4f}')
```

#### 11-9-3. 과제 3 (PDF RevIN). 각 입력 윈도우와 채널을 독립적으로 정규화 → 지역적 level, scale 변화 감소

정답: [9-4 셀 5](#9-14-시계열-patch-fs_03-전체-코드-ci-patch-transformer--revin) `apply_revin`. 정규화가 윈도우, 채널별로 되었는지 확인:

```python
print(np.round(X_test.mean(axis=1)[:3], 4))            # 모든 (샘플, 채널) 평균 ≈ 0
print(np.round(X_test.std(axis=1)[:3], 4))             # 모든 (샘플, 채널) 표준편차 ≈ 1
print(test_mean[:3, 0, :].round(2))                    # 윈도우마다 다른 원래 평균 (level 차이)
print(test_std[:3, 0, :].round(2))                     # 윈도우마다 다른 원래 표준편차 (scale 차이)
```

#### 11-9-4. 과제 4 (FS1 직접 해보기 1). `PATCH_LEN`을 바꾸면 token 수가 어떻게 변하나요?

- 답: N = (96 − PATCH_LEN) // STRIDE + 1. STRIDE를 8로 두면 PATCH_LEN이 커질수록 token 수가 줄어듭니다.

```python
for P in [8, 16, 24, 32, 48]:
    print(f'PATCH_LEN={P:2d}, STRIDE=8 → N_PATCHES={(96 - P) // 8 + 1}')
# 8 → 12, 16 → 11, 24 → 10, 32 → 9, 48 → 7
```

#### 11-9-5. 과제 5 (FS1 직접 해보기 2). `STRIDE`를 줄이면 patch overlap과 계산량은?

- 답: STRIDE가 작을수록 이웃 patch의 겹침(PATCH_LEN − STRIDE)이 커지고 token 수가 늘어납니다. attention 계산량은 token 수의 제곱(N²)에 비례하고, Flatten 크기(N × 64)와 출력 Dense 파라미터도 늘어납니다.

```python
for S in [16, 8, 4, 2]:
    N = (96 - 16) // S + 1
    print(f'STRIDE={S:2d}: overlap={max(16 - S, 0):2d}, N={N:2d}, attention N²={N * N:4d}, '
          f'Flatten={N * 64:5d}, 출력 Dense 파라미터={N * 64 * 24 + 24}')
# STRIDE=16: overlap= 0, N= 6, N²=  36, Flatten=  384, 9240
# STRIDE= 8: overlap= 8, N=11, N²= 121, Flatten=  704, 16920
# STRIDE= 4: overlap=12, N=21, N²= 441, Flatten= 1344, 32280
# STRIDE= 2: overlap=14, N=41, N²=1681, Flatten= 2624, 63000
```

#### 11-9-6. 과제 6 (FS1 직접 해보기 3). Patch Transformer와 last-value baseline 비교

정답: 9-2 셀 10, 11. 노트북 값 기준 FS1 MAE 1.3808°C < Last Value 1.4597°C로 **Patch Transformer가 이깁니다.** 표로 출력:

```python
import pandas as pd
print(pd.DataFrame({
    'Model': ['Patch Transformer (FS1)', 'Last Value'],
    'Norm MSE': [norm_mse, baseline_norm_mse], 'Norm MAE': [norm_mae, baseline_norm_mae],
    'MSE (°C²)': [real_mse, baseline_real_mse], 'MAE (°C)': [real_mae, baseline_real_mae],
}).round(4))
```

#### 11-9-7. 과제 7 (FS3 Discussion 1). RevIN을 추가했을 때 OT 성능은 좋아졌나요?

- 답: 9-4 셀 14의 표에서 FS3 행을 FS2 행(MAE 1.3584, MSE 3.7878)과 비교합니다. 노트북과 교안에 FS3 값이 없으므로 **직접 실행한 값**으로 판단합니다. 비교는 같은 기준(`report_scaler` = train global 통계)의 Normalized 값과 °C 값으로 해야 공정합니다(FS3 노트북이 `report_scaler`를 따로 둔 이유).

#### 11-9-8. 과제 8 (FS3 Discussion 2). Global standardization과 window-level normalization은 무엇이 다른가요?

- Global: train 전체의 채널별 μ, σ 한 쌍을 모든 윈도우에 똑같이 씁니다. 시간이 지나며 평균 수준이 바뀌면(예: test 구간 OT가 train보다 낮음) 정규화된 입력이 0 주변에 있지 않게 됩니다(`test_scaled.mean(axis=0)`을 출력해 보면 0이 아님).
- Window-level(RevIN): 각 입력 윈도우의 μ, σ로 정규화해서 모든 입력이 평균 0, 표준편차 1 근처가 됩니다. 모델은 "모양(패턴)"만 학습하고, 수준과 크기는 저장한 μ, σ로 되돌립니다. 지역적 분포 변화(local distribution shift)에 강합니다.
- 주의: 정답 y도 **입력 윈도우의** μ, σ로 정규화합니다. 미래 구간 통계를 쓰면 누수입니다.

#### 11-9-9. 과제 9 (FS3 Discussion 3). Channel-independent 구조의 장점과 한계는?

- 장점: ① 모든 채널이 파라미터를 공유해 학습 샘플이 C배(7배)로 늘어남, ② 채널 수가 바뀌어도 같은 모델 사용 가능, ③ 채널 사이 잡음 상관에 덜 과적합, ④ 모델 입력 크기가 채널 수와 무관.
- 한계: ① 채널 사이 직접 상호작용(예: 부하 HUFL이 OT에 주는 영향)을 학습하지 못함, ② 모든 채널을 같은 방식으로 처리하므로 채널별 특성 차이를 반영하기 어려움, ③ 계산량이 C배.
- 대조 실험 코드는 [9-10 변형 C](#10-10-시계열-patch-변형-출제-대비-patch_lenstride-비채널독립-direct-target-revin-레이어-등) (channel-mixing).

#### 11-9-10. 과제 10 (FS 핵심 정리). FS1 → FS2 → FS3 비교 표를 만들어 patching, channel 처리, normalization 효과를 확인

정답: 9-4 셀 14 (`results = pd.DataFrame([fs1, fs2, fs3])`). Last Value 행까지 넣으려면:

```python
lv = {'Model': 'Last Value', 'Norm MSE': 0.0573, 'Norm MAE': 0.1748, 'MSE (°C²)': 3.9941, 'MAE (°C)': 1.4597}
results = pd.DataFrame([fs1, fs2, fs3, lv])
print(results.round(4))
results.set_index('Model')['MAE (°C)'].plot(kind='barh', figsize=(7, 3))
plt.xlabel('MAE (°C)'); plt.grid(axis='x'); plt.tight_layout(); plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-10. [I-JEPA] 실습 과제(직접 해보기 1~7)와 정답 코드

**검색 키워드:** 직접 해보기, 과제 정답, TARGET_BLOCK 비교, SSL_EPOCHS 비교, EMA_MOMENTUM 비교, target patch만 넣기

설정을 바꿔 여러 번 비교하려면 노트북 셀을 매번 다시 돌리기 번거롭습니다. 아래 `run_ijepa_experiment`는 **10-2 전체 코드의 셀 0~6(상수, 데이터, patchify, 클래스 정의)을 실행한 뒤** 쓰는 함수로, 모델을 새로 만들고 사전학습 + Linear Probe까지 한 번에 돌려 정확도를 돌려줍니다. 노트북의 전역 함수(`compute_jepa_loss`, `update_target_encoder`)와 같은 계산을 지역 변수로 옮긴 것입니다.

```python
def run_ijepa_experiment(target_block=3, ssl_epochs=5, ema_momentum=0.99,
                         target_full_image=True, seed=42, verbose=True):
    """설정 하나로 Mini I-JEPA 사전학습 + Linear Probe 실행
    - target_block: target block 한 변 (2 → 4 patch, 3 → 9 patch)
    - ssl_epochs: 사전학습 epoch
    - ema_momentum: EMA m
    - target_full_image: True면 노트북 방식(target encoder에 전체 64 patch),
                         False면 target patch만 target encoder에 입력 (과제 7 비교용)
    반환: dict(loss 기록, cosine 기록, probe 정확도)
    """
    tf.keras.utils.set_random_seed(seed)                 # 실험마다 같은 시작점
    np.random.seed(seed)

    online = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
    target = PatchTransformerEncoder(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM, ENCODER_DEPTH)
    pred = JEPAPredictor(NUM_PATCHES, EMBED_DIM, NUM_HEADS, FF_DIM)
    all_idx = np.arange(NUM_PATCHES, dtype=np.int32)

    dummy = patchify(tf.zeros((2, IMAGE_SIZE, IMAGE_SIZE, 3)))
    c0, t0 = sample_block_indices(GRID_SIZE, target_block)
    rep = online(dummy, c0)                              # build
    _ = target(dummy, all_idx)
    _ = pred(rep, t0)
    target.set_weights(online.get_weights())
    target.trainable = False

    opt = keras.optimizers.Adam(learning_rate=SSL_LR)    # 실험마다 새 optimizer (변수 불일치 오류 방지)
    loss_hist, cos_hist = [], []

    for epoch in range(ssl_epochs):
        ls, cs = [], []
        for images in ssl_dataset:
            ctx, tgt = sample_block_indices(GRID_SIZE, target_block)
            with tf.GradientTape() as tape:
                patches = patchify(images)
                ctx_repr = online(patches, ctx, training=True)
                if target_full_image:
                    tgt_repr = tf.gather(target(patches, all_idx, training=False), tgt, axis=1)  # 노트북 방식
                else:
                    tgt_repr = target(patches, tgt, training=False)   # target patch 9개만 입력 (과제 7)
                tgt_repr = tf.stop_gradient(tgt_repr)
                p = pred(ctx_repr, tgt, training=True)
                pn = tf.math.l2_normalize(p, axis=-1)
                tn = tf.math.l2_normalize(tgt_repr, axis=-1)
                loss = tf.reduce_mean(tf.square(pn - tn))
                cos = tf.reduce_mean(tf.reduce_sum(pn * tn, axis=-1))
            vars_ = online.trainable_variables + pred.trainable_variables
            opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
            for ow, tw in zip(online.weights, target.weights):          # EMA
                tw.assign(ema_momentum * tw + (1.0 - ema_momentum) * ow)
            ls.append(float(loss)); cs.append(float(cos))
        loss_hist.append(np.mean(ls)); cos_hist.append(np.mean(cs))
        if verbose:
            print(f"[block={target_block}, ep={ssl_epochs}, m={ema_momentum}, full={target_full_image}] "
                  f"Epoch {epoch+1}/{ssl_epochs} loss={loss_hist[-1]:.5f} cos={cos_hist[-1]:.4f}")

    # Linear probe (노트북의 extract_features는 전역 all_indices를 쓰므로 그대로 사용 가능)
    tr_f = extract_features(online, x_train[:PROBE_TRAIN_SAMPLES])
    te_f = extract_features(online, x_test[:PROBE_TEST_SAMPLES])
    _, acc = train_linear_probe(tr_f, y_train[:PROBE_TRAIN_SAMPLES], te_f, y_test[:PROBE_TEST_SAMPLES])
    if verbose:
        print(f"  → Linear probe acc = {acc:.4f}")
    return {"loss": loss_hist, "cosine": cos_hist, "acc": acc}
```

**결과 비교 그래프 도우미**

```python
def plot_experiments(results, title):
    # results: {라벨: run_ijepa_experiment 반환 dict}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, r in results.items():
        axes[0].plot(r["loss"], marker="o", label=name)      # 사전학습 loss
        axes[1].plot(r["cosine"], marker="o", label=name)    # cosine
    axes[0].set_title("SSL loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_title("Cosine"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
    names = list(results.keys())
    axes[2].bar(names, [results[n]["acc"] for n in names])   # probe 정확도 막대
    axes[2].set_title("Linear probe accuracy"); axes[2].grid(axis="y", alpha=0.3)
    plt.suptitle(title); plt.tight_layout(); plt.show()
    for n in names:
        print(f"{n:>20s}: acc={results[n]['acc']:.4f}, final loss={results[n]['loss'][-1]:.5f}")
```

**과제 1. `TARGET_BLOCK = 2`와 `3` 비교**

```python
res_block = {
    "block=2 (4 patch)": run_ijepa_experiment(target_block=2),   # context 60, target 4
    "block=3 (9 patch)": run_ijepa_experiment(target_block=3),   # context 55, target 9
}
plot_experiments(res_block, "TARGET_BLOCK 2 vs 3")
```
해석: block이 작으면 가려진 영역이 작아 주변 context로 맞히기 쉬워 loss는 낮아지기 쉽지만, 너무 쉬우면 의미 있는 표현을 덜 배울 수 있습니다. block이 크면 예측이 어려워져 loss는 높지만 더 넓은 문맥을 써야 합니다. 정확도 차이는 실행해서 확인합니다.

**과제 2. `SSL_EPOCHS = 3`과 `10` 비교**

```python
res_epoch = {
    "epochs=3": run_ijepa_experiment(ssl_epochs=3),
    "epochs=10": run_ijepa_experiment(ssl_epochs=10),
}
plot_experiments(res_epoch, "SSL_EPOCHS 3 vs 10")
```
해석: 길게 학습하면 latent loss는 보통 더 내려갑니다. 다만 loss 감소가 곧 좋은 표현을 뜻하지는 않으므로 Linear probe 정확도로 판단합니다.

**과제 3. `EMA_MOMENTUM = 0.9`, `0.99` 비교**

```python
res_ema = {
    "m=0.9": run_ijepa_experiment(ema_momentum=0.9),     # target이 빠르게 online을 따라감
    "m=0.99": run_ijepa_experiment(ema_momentum=0.99),   # 노트북 기본, 천천히 따라감
}
plot_experiments(res_ema, "EMA momentum 0.9 vs 0.99")
```
해석: m = 0.9면 target이 online과 빨리 비슷해져 정답이 자주 바뀌고 loss가 빨리 내려갈 수 있지만, 두 encoder가 함께 쉬운 해(붕괴)로 갈 위험이 커집니다. m = 0.99는 정답(target)이 천천히 바뀌어 안정적입니다.

**과제 4. Target encoder가 전체 64 patch를 입력받는 부분**

```python
# compute_jepa_loss 안의 이 부분 (all_indices = np.arange(64))
target_full = target_encoder(
    patches,
    all_indices,          # ← 전체 64 patch 번호를 넘김 → (B, 64, 64)
    training=False,
)
target_repr = tf.gather(target_full, target_indices, axis=1)   # 그 다음 target 9개 위치만 선택
```

**과제 5. Predictor의 Q, K, V**
12-47의 표 참고. Q = `target_token + target_position_embedding[target_indices]` (위치 정보만), K = V = `context_repr` (context encoder 출력). 코드 위치:

```python
predicted = self.cross_attention(
    query=query,          # Q: target 위치 query (B, 9, 64)
    key=context_repr,     # K: context representation (B, 55, 64)
    value=context_repr,   # V: context representation (B, 55, 64)
    training=training,
)
```

**과제 6. Random encoder와 Mini I-JEPA encoder Linear Probe 비교**
7-17 코드가 정답입니다(`random_acc` vs `jepa_acc`, val_accuracy 곡선). 표로 정리:

```python
import pandas as pd
summary = pd.DataFrame({
    "encoder": ["Random", "Mini I-JEPA"],
    "test_acc": [random_acc, jepa_acc],
    "best_val_acc": [max(random_history.history["val_accuracy"]),
                     max(jepa_history.history["val_accuracy"])],
    "final_val_acc": [random_history.history["val_accuracy"][-1],
                      jepa_history.history["val_accuracy"][-1]],
})
print(summary.round(4))
```

**과제 7. Target encoder에 target patch만 넣으면?**

```python
res_target_input = {
    "full image (notebook)": run_ijepa_experiment(target_full_image=True),
    "target patches only": run_ijepa_experiment(target_full_image=False),
}
plot_experiments(res_target_input, "Target encoder input: full vs target-only")
```
해석:
- 현재 방식: target encoder가 전체 64 patch에 self-attention을 하므로 target 위치 표현에 **이미지 전체 문맥**이 섞여 있습니다. predictor는 "이 위치가 전체 이미지 안에서 어떤 의미인지"를 예측하게 됩니다.
- target patch만 넣으면: target 표현이 9개 patch끼리의 attention만으로 만들어져 **국소적인(local) 표현**이 됩니다. 문맥 정보가 빠져 pixel 복원에 가까운 목표가 되고, 위치 임베딩도 9개만 보게 되어 학습 때와 평가 때(전체 64 patch 입력) 입력 분포가 달라집니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-11. [VLM] [Lab 1] 실습 과제(직접 해보기 1~5)와 정답 코드

**검색 키워드:** 직접 해보기 CLIP, image_url 바꾸기, class_names 추가, prompt 비교, ranking 비교, 비슷한 표현

**과제 1. `image_url`을 다른 이미지로**

```python
image_url = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg"   # 원하는 이미지 주소
response = requests.get(image_url, headers={"User-Agent": "Mozilla/5.0"})
response.raise_for_status()
image = Image.open(BytesIO(response.content)).convert("RGB")
display(image)
# 이후 셀 3(CLIP), 셀 4, 셀 5(SigLIP)를 다시 실행 (image_features를 새 이미지로 다시 계산해야 함)
```

**과제 2. `class_names`에 후보 추가**

```python
class_names = ["a cat", "a dog", "a car", "a person", "a tree",
               "a beach", "a bicycle", "a horse", "a building", "food"]   # 후보 추가

text_tokens = clip.tokenize(class_names).to(device)
with torch.no_grad():
    image_features = clip_model.encode_image(clip_preprocess(image).unsqueeze(0).to(device))
    text_features = clip_model.encode_text(text_tokens)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    probs = (image_features @ text_features.T).softmax(dim=-1).cpu().numpy()[0]

for cls, p in sorted(zip(class_names, probs), key=lambda x: x[1], reverse=True):
    print(f"{cls:15s}: {p*100:5.2f}%")
```
softmax라 후보가 늘면 같은 이미지라도 각 확률이 작아집니다(합이 1로 나뉨).

**과제 3. prompt 4종 비교 (`dog` / `a dog` / `a photo of a dog` / `a photo of a dog, a type of pet`)**

```python
labels = ["cat", "dog", "car", "person", "tree"]
templates_cmp = {
    "bare": "{}",
    "article": "a {}",
    "photo": "a photo of a {}",
    "photo+pet": "a photo of a {}, a type of pet",
}

with torch.no_grad():
    for name, tpl in templates_cmp.items():
        prompts = [tpl.format(l) for l in labels]
        tf_ = clip_model.encode_text(clip.tokenize(prompts).to(device))
        tf_ /= tf_.norm(dim=-1, keepdim=True)
        cos = (image_features @ tf_.T)[0]                     # (5,) cosine
        probs = cos.softmax(dim=-1).cpu().numpy()             # 노트북 방식
        probs100 = (100 * cos).softmax(dim=-1).cpu().numpy()  # 공식 스케일
        i = probs.argmax()
        print(f"{name:10s} | best={prompts[i]:35s} | cos={cos[i].item():.4f} | "
              f"p={probs[i]*100:5.2f}% | p(x100)={probs100[i]*100:5.2f}%")
```
"a photo of a dog, a type of pet"처럼 문맥을 붙이면 dog, cat 쪽 cosine이 올라가고 car, tree 같은 후보와 차이가 커질 수 있습니다. 결과는 이미지에 따라 다릅니다.

**과제 4. CLIP과 SigLIP의 ranking 비교**

```python
labels = ["cat", "dog", "car", "person", "tree"]

clip_rank = [l for l, _ in clip_zero_shot(image, labels, "a photo of a {}.", scale=100.0)]   # 11-5-1 함수
siglip_rank = [l for l, _ in siglip_zero_shot(image, labels)]                               # 11-5-2 함수

print("CLIP  :", clip_rank)
print("SigLIP:", siglip_rank)
print("1등 같음:", clip_rank[0] == siglip_rank[0])
print("순위 전체 같음:", clip_rank == siglip_rank)

# 순위 상관 (Spearman)
from scipy.stats import spearmanr
r_clip = [clip_rank.index(l) for l in labels]
r_sig = [siglip_rank.index(l) for l in labels]
print("Spearman:", spearmanr(r_clip, r_sig).correlation)
```

**과제 5. 정답과 비슷한 표현을 여러 개 넣으면**

```python
labels_sim = ["a dog", "a puppy", "a small dog", "a pet dog", "a cat", "a car"]

ranked = clip_zero_shot(image, labels_sim, "{}", scale=1.0)       # 노트북 방식 softmax
for l, p in ranked:
    print(f"CLIP   {l:12s} {p*100:6.2f}%")
for l, p in siglip_zero_shot(image, labels_sim, "This is a photo of {}."):
    print(f"SigLIP {l:12s} {p*100:6.2f}%")
```
해석: CLIP(softmax)은 비슷한 후보끼리 확률을 **나눠 가져서** 각각의 값이 줄어듭니다(합이 1이므로). SigLIP(sigmoid)은 후보마다 독립 점수라 비슷한 표현들이 **모두 높게** 나올 수 있습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-12. [VLM] [Lab 2] 실습 과제(직접 해보기)와 정답 코드 (질문 유형 비교)

**검색 키워드:** 직접 해보기 BLIP, VQA 질문 유형, 수량 질문, 행동 질문, 정보 없는 질문, 색 질문

노트북 과제: 이미지에 맞는 질문을 직접 작성하고, **답이 명확히 보이는 질문 / 이미지에 정보가 없는 질문 / 수량 질문 / 행동 질문**에서 결과를 비교합니다.

```python
question_groups = {
    "명확히 보이는 것": [
        "What animal is in the picture?",
        "Is there a person in the image?",
        "What color is the dog?",
    ],
    "이미지에 정보 없음": [
        "What is the name of the dog?",
        "What time is it?",
        "What city is this?",
    ],
    "수량": [
        "How many dogs are there?",
        "How many people are there?",
    ],
    "행동": [
        "What is the person doing?",
        "What is the dog doing?",
    ],
    "위치/관계": [
        "Where is the dog?",
        "What is in front of the person?",
    ],
}

for group, qs in question_groups.items():
    print(f"=== {group} ===")
    for q in qs:
        print(f"Q: {q}\nA: {blip_vqa(image, q)}")     # 11-9-2 함수
    print()
```
해석 포인트:
- BLIP VQA는 정답 후보 중 고르는 것이 아니라 **답 문장을 생성**하므로, 이미지에 정보가 없어도 그럴듯한 답(예: 이름, 시간)을 **지어냅니다**. "모른다"고 답하지 않습니다.
- 수량 질문은 물체가 겹치거나 많으면 틀리기 쉽습니다.
- 행동, 색처럼 이미지에 분명한 것은 잘 맞힙니다.

**결과를 표로 저장**

```python
import pandas as pd
rows = [{"group": g, "question": q, "answer": blip_vqa(image, q)}
        for g, qs in question_groups.items() for q in qs]
df_vqa = pd.DataFrame(rows)
print(df_vqa.to_string(index=False))
```

**CLIP vs BLIP 차이 (노트북 "확인할 내용")**

```text
CLIP   image + candidate text → similarity  (후보 중 고르기, 새 문장 못 만듦)
BLIP   image → generated text               (새 token sequence 생성)
BLIP   image + question → answer            (질문에 조건을 건 생성)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-13. [VLM] [Lab 3] 실습 과제(직접 해보기)와 정답 코드 (자세한 캡션, phrase 바꾸기, 생각해 보기)

**검색 키워드:** 직접 해보기 Florence, DETAILED_CAPTION, MORE_DETAILED_CAPTION, phrase 바꾸기, person woman grass, 생각해 보기 답

**과제: `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>` 확인**

```python
for task in ["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"]:
    _, res = run_florence(task, image, max_new_tokens=256)    # 자세할수록 길어지므로 256
    print(f"{task}\n  → {res[task]}\n")
```

**과제: `phrase`를 `dog`, `person`, `woman`, `grass`로 바꿔 grounding**

```python
phrases = ["dog", "person", "woman", "grass"]

fig, axes = plt.subplots(1, len(phrases), figsize=(5 * len(phrases), 5))
for ax, ph in zip(axes, phrases):
    _, res = run_florence("<CAPTION_TO_PHRASE_GROUNDING>", image, text_input=ph, max_new_tokens=128)
    r = res["<CAPTION_TO_PHRASE_GROUNDING>"]
    ax.imshow(image); ax.axis("off"); ax.set_title(f"'{ph}': {len(r['bboxes'])} box")
    for (x1, y1, x2, y2), lab in zip(r["bboxes"], r["labels"]):
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="blue", facecolor="none"))
        ax.text(x1, max(y1 - 5, 0), lab, fontsize=9, bbox=dict(facecolor="cyan", alpha=0.7))
plt.tight_layout(); plt.show()
```
문장 전체("a woman sitting with a dog")를 넣으면 문장 안의 여러 phrase(woman, dog)가 각각 box로 나옵니다.

**생각해 보기 답**

| 질문 | 답 |
|---|---|
| 1. Captioning과 Object Detection의 output 차이 | Captioning은 이미지 전체를 설명하는 **문장 하나**(위치 정보 없음). OD는 **물체마다 label + bounding box 좌표** 목록(문장 없음, 위치 있음). |
| 2. Object Detection과 Phrase Grounding 차이 | OD는 모델이 아는 물체를 **스스로 전부** 찾음(입력은 이미지만). Grounding은 **사용자가 준 text phrase**가 가리키는 영역만 찾음(입력: 이미지 + 문구). |
| 3. 여러 vision task를 sequence generation으로 표현할 수 있는 이유 | 모든 출력(문장, label, 좌표)을 **token sequence**로 표현하기 때문. 좌표는 0~999로 양자화한 `<loc_k>` token으로 vocabulary에 넣어 글자처럼 생성하고, task는 입력 prompt(task token)로 지정. 그래서 하나의 encoder-decoder와 하나의 손실(다음 token 예측)로 학습 가능. |
| 4. Grounding을 로봇/embodied AI에서 활용 | "빨간 컵을 집어" 같은 **자연어 명령을 이미지 속 위치(box)** 로 바꿔 줌 → box 중심을 깊이 정보와 합쳐 3D 좌표로 바꾸고 팔 이동 목표나 grasp 위치로 사용, 내비게이션 목표 물체 찾기, 사람-로봇 대화에서 "그것"이 무엇인지 확인. |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-14. [VAE] 직접 해보기 정답 (L22 노트북 15절)

**검색 키워드:** VAE 직접 해보기, 구조 확인, 결과 확인, Hyperparameter, LATENT_DIM 10 20, EPOCHS 5 15 30, KL 제거

**1. Encoder가 직접 z를 출력하지 않고 어떤 두 값을 출력하나?**
`z_mean` (μ(x), Dense(LATENT_DIM), 활성화 없음)과 `z_log_var` (log σ²(x), Dense(LATENT_DIM), 활성화 없음). z는 이 둘로 Sampling 레이어가 만듭니다. 확인 코드:

```python
for t in encoder.outputs:
    print(t.name if hasattr(t, "name") else t, t.shape)   # z_mean (None, 2), z_log_var (None, 2), sampling (None, 2)
mu, logvar, zz = encoder.predict(x_test[:3], verbose=0)
print("mu:\n", mu, "\nsigma:\n", np.exp(0.5 * logvar), "\nz:\n", zz)
```

**2. Sampling 레이어의 식과 코드 대응**

| 수식 | 코드 |
|---|---|
| ε ~ N(0, I) | `epsilon = tf.random.normal(shape=tf.shape(z_mean))` |
| σ = exp(½ log σ²) | `tf.exp(0.5 * z_log_var)` |
| z = μ + σ ⊙ ε | `z_mean + tf.exp(0.5 * z_log_var) * epsilon` (`*`가 원소곱 ⊙) |

**3. KL loss에서 `z_mean`, `z_log_var`가 쓰이는 곳**
`1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)` 에서 `z_log_var` = log σ², `tf.square(z_mean)` = μ², `tf.exp(z_log_var)` = σ². 샘플된 `z`는 KL에 쓰이지 않고 reconstruction에만 쓰입니다.

**4~7. 결과 확인:** 7-31의 (1)~(4) 그림을 그대로 봅니다. 확인 포인트:
- 4: 복원은 원본보다 흐릿하고 부드럽습니다 (2차원에 784픽셀 정보를 눌러 담고, KL 제약까지 있어서).
- 5: 0, 1, 7 같은 모양이 뚜렷한 숫자는 따로 모이고, 4와 9, 3과 5와 8은 겹치기 쉽습니다.
- 6: N(0, I)에서 뽑은 z 대부분이 숫자처럼 보입니다. 원점에서 먼 z(|z| > 3)는 흐릿할 수 있습니다.
- 7: grid에서 이웃 칸끼리 숫자가 조금씩 바뀌며 이어집니다.

5번을 숫자로 확인하는 코드 (클래스별 latent 중심):

```python
for d in range(10):
    c = z_mean_all[y_test == d].mean(axis=0)   # 숫자 d의 μ 평균 위치
    print(d, np.round(c, 2))
```

**8. `LATENT_DIM = 10` 또는 `20`이면?** 12-8-2 코드. latent 용량이 커져 reconstruction loss가 줄고 복원이 선명해집니다. KL loss는 보통 커집니다(더 많은 차원에 정보를 씀). 대신 2D 산점도와 grid는 그대로 못 씁니다 (decoder가 (None, 10)을 기대하는데 grid는 (225, 2)).

**9. `EPOCHS = 5, 15, 30` 비교:** 같은 조건에서 epoch만 바꿔 손실 곡선을 겹쳐 그립니다.

```python
def build_vae(latent_dim=2):
    # 노트북과 같은 encoder/decoder를 함수로 묶음 (Sampling, VAE 클래스는 먼저 정의되어 있어야 함)
    ei = keras.Input(shape=(28, 28, 1))
    h = layers.Flatten()(ei)
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dense(128, activation="relu")(h)
    zm = layers.Dense(latent_dim, name="z_mean")(h)
    zlv = layers.Dense(latent_dim, name="z_log_var")(h)
    zz = Sampling()([zm, zlv])
    enc = keras.Model(ei, [zm, zlv, zz], name="encoder")
    li = keras.Input(shape=(latent_dim,))
    h = layers.Dense(128, activation="relu")(li)
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dense(28 * 28, activation="sigmoid")(h)
    do = layers.Reshape((28, 28, 1))(h)
    dec = keras.Model(li, do, name="decoder")
    m = VAE(enc, dec, name="vae")
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
    return m

results = {}
for ep in [5, 15, 30]:
    tf.keras.utils.set_random_seed(SEED)                    # 같은 초기값에서 시작
    m = build_vae(LATENT_DIM)
    h = m.fit(x_train, validation_data=x_test, epochs=ep, batch_size=BATCH_SIZE, verbose=0)
    results[ep] = h.history
    print(f"EPOCHS={ep:2d}  val_total={h.history['val_total_loss'][-1]:.2f}  "
          f"val_recon={h.history['val_reconstruction_loss'][-1]:.2f}  val_kl={h.history['val_kl_loss'][-1]:.2f}")

plt.figure(figsize=(7, 4))
for ep, hist in results.items():
    plt.plot(hist["val_total_loss"], label=f"EPOCHS={ep}")
plt.xlabel("Epoch"); plt.ylabel("val total loss"); plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**10. KL loss를 제거하면?** 일반 Autoencoder처럼 됩니다. reconstruction은 좋아지지만 (σ가 0 쪽으로 줄고, μ가 원점에서 멀리 흩어질 수 있음) latent가 N(0, I) 모양으로 정리되지 않아 빈 영역이 생기고, z ~ N(0, I)에서 뽑으면 숫자가 아닌 이미지가 많이 나옵니다. 실험 코드는 12-8-3의 `beta=0.0`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-15. [GAN] DCGAN 직접 해보기 정답 (L23_01 노트북 12절)

**검색 키워드:** DCGAN 직접 해보기, EPOCHS 5 10 20, fixed_noise, interpolation 반복, loss 감소 안 함, mode collapse 확인

**1. `EPOCHS = 5, 10, 20` 비교:** 모델과 옵티마이저를 새로 만들어야 공정합니다. 아래 함수는 노트북 코드(5-33, 6-16)를 묶은 것입니다 (`build_generator`, `build_discriminator`, `discriminator_loss`, `generator_loss`, `train_dataset`, `fixed_noise`가 먼저 정의되어 있어야 함).

```python
def run_dcgan(epochs):
    tf.keras.utils.set_random_seed(SEED)
    G, D = build_generator(), build_discriminator()
    g_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)
    d_opt = keras.optimizers.Adam(learning_rate=2e-4, beta_1=0.5)

    @tf.function
    def step(real_images):                            # 모델마다 새 tf.function (변수 생성 문제 방지)
        noise = tf.random.normal([tf.shape(real_images)[0], LATENT_DIM])
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = G(noise, training=True)
            rl = D(real_images, training=True)
            fl = D(fake, training=True)
            gl = generator_loss(fl)
            dl = discriminator_loss(rl, fl)
        g_opt.apply_gradients(zip(gt.gradient(gl, G.trainable_variables), G.trainable_variables))
        d_opt.apply_gradients(zip(dt.gradient(dl, D.trainable_variables), D.trainable_variables))
        return gl, dl

    gh, dh = [], []
    for ep in range(epochs):
        gls, dls = [], []
        for real in train_dataset:
            gl, dl = step(real)
            gls.append(float(gl)); dls.append(float(dl))
        gh.append(np.mean(gls)); dh.append(np.mean(dls))
    return G, gh, dh

runs = {}
for ep in [5, 10, 20]:
    G, gh, dh = run_dcgan(ep)
    runs[ep] = (G, gh, dh)
    print(f"EPOCHS={ep:2d}  last G loss={gh[-1]:.4f}  last D loss={dh[-1]:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, ep in zip(axes, [5, 10, 20]):
    imgs = runs[ep][0](fixed_noise, training=False).numpy()[:, :, :, 0]      # (16, 28, 28)
    tile = imgs.reshape(4, 4, 28, 28).transpose(0, 2, 1, 3).reshape(112, 112)
    ax.imshow(tile, cmap="gray", vmin=-1, vmax=1); ax.set_title(f"EPOCHS={ep}"); ax.axis("off")
plt.show()
```

**2. 같은 `fixed_noise`의 epoch별 변화:** 노트북은 epoch 1, 5, 10만 보여 줍니다. 매 epoch 저장해서 한 그림에 모으려면 학습 루프의 `if` 부분을 아래로 바꿉니다.

```python
snapshots = []                                                  # 학습 루프 시작 전에
# ── 학습 루프 안, epoch 끝에 ──
snapshots.append(generator(fixed_noise[:8], training=False).numpy()[:, :, :, 0])   # (8, 28, 28)

# ── 학습 후 ──
plt.figure(figsize=(8, len(snapshots)))
for e, imgs in enumerate(snapshots):
    for j in range(8):
        plt.subplot(len(snapshots), 8, e * 8 + j + 1)
        plt.imshow(imgs[j], cmap="gray", vmin=-1, vmax=1); plt.axis("off")
plt.suptitle("rows = epoch 1 .. N, same fixed_noise"); plt.show()
```

관찰: epoch 1은 흐릿한 얼룩, 5쯤부터 숫자 윤곽, 10에서 대부분 읽을 수 있는 숫자. 같은 z는 대체로 같은 숫자로 굳어 가지만 초반에는 다른 숫자로 바뀌기도 합니다.

**3. 다른 `z1`, `z2`로 보간 반복:** seed만 바꿔 여러 줄을 그립니다.

```python
pairs = [(111, 222), (1, 2), (10, 20), (333, 444)]
alphas = np.linspace(0.0, 1.0, 10).astype("float32")
plt.figure(figsize=(12, 1.3 * len(pairs)))
for r, (s1, s2) in enumerate(pairs):
    z1 = tf.random.normal([1, LATENT_DIM], seed=s1)
    z2 = tf.random.normal([1, LATENT_DIM], seed=s2)
    z_interp = tf.concat([(1.0 - a) * z1 + a * z2 for a in alphas], axis=0)
    imgs = generator(z_interp, training=False)
    for i in range(10):
        plt.subplot(len(pairs), 10, r * 10 + i + 1)
        plt.imshow(imgs[i, :, :, 0], cmap="gray", vmin=-1, vmax=1); plt.axis("off")
plt.suptitle("Interpolation with different (z1, z2)"); plt.show()
```

**4. G, D loss가 계속 감소하지 않는 이유:** 두 네트워크가 서로 반대 목표로 경쟁하기 때문입니다. D가 좋아지면 G 손실이 오르고, G가 좋아지면 D 손실이 오릅니다. 지도학습처럼 고정된 정답에 대한 손실이 아니라 상대가 계속 바뀌는 손실이라, 이상적인 균형에서는 D(x) = D(G(z)) = 0.5로 D loss ≈ 1.386, G loss ≈ 0.693 근처를 오갑니다. 따라서 loss만 보고 품질을 판단할 수 없고 생성 이미지를 함께 봐야 합니다.

**5. 비슷한 숫자만 반복 생성되면?** **Mode collapse**를 의심합니다 (G가 D를 잘 속이는 몇 가지 모양만 만들어 다양성이 떨어짐. 강의: "5를 만들면 잘 속네? 5만 만들자"). 확인 방법: MNIST 분류기로 생성 이미지 1000장의 숫자를 판정해 분포를 봅니다. 고르게 10%씩이면 정상, 한두 숫자에 몰리면 mode collapse.

```python
# (1) 간단한 MNIST 분류기 학습 ([-1,1] 스케일 그대로 사용, 1~2 epoch이면 98% 이상)
(xc_tr, yc_tr), (xc_te, yc_te) = keras.datasets.mnist.load_data()
xc_tr = np.expand_dims((xc_tr.astype("float32") - 127.5) / 127.5, -1)
xc_te = np.expand_dims((xc_te.astype("float32") - 127.5) / 127.5, -1)
clf = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(), layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
], name="mnist_classifier")
clf.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
clf.fit(xc_tr, yc_tr, epochs=2, batch_size=256, validation_data=(xc_te, yc_te), verbose=2)

# (2) 생성 이미지 1000장 분류 → 숫자 분포
z = tf.random.normal([1000, LATENT_DIM], seed=7)
fake = generator(z, training=False)
pred = clf.predict(fake, verbose=0)                       # (1000, 10)
labels = pred.argmax(axis=1)
counts = np.bincount(labels, minlength=10)
print("생성 숫자 분포:", counts, " 비율:", np.round(counts / counts.sum(), 3))
print("평균 최대 확률(선명도 대략):", pred.max(axis=1).mean().round(3))

plt.bar(range(10), counts); plt.xticks(range(10))
plt.xlabel("predicted digit"); plt.ylabel("count"); plt.title("Generated digit histogram (mode collapse check)")
plt.show()
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-16. [GAN] ProGAN 직접 해보기 정답 (L23_02 노트북 6절)

**검색 키워드:** ProGAN 직접 해보기, 여러 seed, interpolation 16단계, DCGAN vs ProGAN 보간, progressive growing 추론

**1. 여러 seed로 생성 이미지 비교:** seed 8개를 2행으로.

```python
seeds = [1, 7, 42, 123, 2024, 2026, 12345, 99999]
plt.figure(figsize=(12, 6))
for i, s in enumerate(seeds):
    z = tf.random.normal([1, latent_dim], seed=s)
    plt.subplot(2, 4, i + 1)
    plt.imshow(np.clip(module(z).numpy()[0], 0, 1))
    plt.title(f"Seed {s}"); plt.axis("off")
plt.tight_layout(); plt.show()
```

**2. interpolation step을 `8 → 16`으로:** `np.linspace`의 마지막 숫자와 그림 크기만 바뀝니다. 16장은 한 줄에 너무 좁아 2행으로 그립니다.

```python
z_start = tf.random.normal([1, latent_dim], seed=12345)
z_end = tf.random.normal([1, latent_dim], seed=11111)
alphas = np.linspace(0.0, 1.0, 16).astype("float32")                 # ← 8 → 16
z_interp = tf.concat([(1.0 - a) * z_start + a * z_end for a in alphas], axis=0)   # (16, 512)
interpolated_images = module(z_interp)                                 # (16, 128, 128, 3)
print("Interpolated images:", interpolated_images.shape)

plt.figure(figsize=(16, 4.5))
for i in range(len(alphas)):
    plt.subplot(2, 8, i + 1)                                           # 2행 8열
    plt.imshow(np.clip(interpolated_images[i].numpy(), 0, 1))
    plt.title(f"{alphas[i]:.2f}"); plt.axis("off")
plt.suptitle("ProGAN Latent Space Interpolation (16 steps)"); plt.tight_layout(); plt.show()
```

**3. 서로 다른 두 latent vector 사이 보간:** seed 쌍을 바꿉니다. 완전히 무작위인 두 z 대신, 한 z에 작은 변화를 준 z와의 보간도 해 봅니다 (13-13-4).

```python
pairs = [(2026, 77777), (1, 2), (42, 4242)]
plt.figure(figsize=(16, 2.2 * len(pairs)))
for r, (s1, s2) in enumerate(pairs):
    z1 = tf.random.normal([1, latent_dim], seed=s1)
    z2 = tf.random.normal([1, latent_dim], seed=s2)
    alphas = np.linspace(0.0, 1.0, 8).astype("float32")
    imgs = module(tf.concat([(1.0 - a) * z1 + a * z2 for a in alphas], axis=0)).numpy()
    for i in range(8):
        plt.subplot(len(pairs), 8, r * 8 + i + 1)
        plt.imshow(np.clip(imgs[i], 0, 1)); plt.axis("off")
        if i == 0:
            plt.title(f"{s1}→{s2}", fontsize=9)
plt.tight_layout(); plt.show()
```

**4. DCGAN 보간과 ProGAN 보간 비교:**

| | DCGAN (MNIST) | ProGAN |
|---|---|---|
| z 차원 | 100 | 512 |
| 출력 | 28×28 흑백 숫자 | 128×128 컬러 얼굴 |
| 보간 중 변화 | 숫자 정체가 바뀜 (예: 7 → 9 → 4), 중간에 애매한 숫자 모양이 나올 수 있음 | 얼굴 방향, 머리 모양, 피부색, 배경이 서서히 바뀜. 중간 이미지도 대체로 얼굴처럼 보임 |
| 공통점 | 둘 다 z(α) = (1−α)z₁ + αz₂ 로 부드럽게 변함 → latent space가 연속적이고 의미 있는 구조를 학습했다는 증거 |
| 차이 원인 | 작은 모델, 10 epoch, 단순한 데이터 | 큰 모델, progressive growing으로 고해상도까지 안정적으로 학습 |

**생각해 보기 답:**
- **작은 이동이 바꾸는 속성:** 얼굴 각도, 표정, 머리카락, 조명, 배경색 같은 속성이 조금씩 바뀝니다. 다만 z 공간은 속성이 서로 얽혀(entangled) 있어 한 방향이 한 속성만 바꾸지는 않습니다 (강의: StyleGAN이 Z → W 매핑으로 이를 개선).
- **갑자기 바뀌나, 부드럽게 바뀌나:** 대체로 부드럽게 바뀝니다. 가끔 중간에 머리카락, 배경이 빨리 바뀌는 구간이 있습니다. 512차원 정규분포에서 두 점을 직선으로 이으면 중간점의 노름이 작아져 (|z| ≈ √512 ≈ 22.6 → 중간은 약 16) 조금 평범하고 흐릿한 얼굴이 나올 수 있는데, 이것을 줄이는 것이 구면 보간(slerp, 13-13-2)입니다.
- **Progressive growing이 추론에서 안 보이는 이유:** Progressive growing은 **학습 방법**(4×4부터 층을 추가하며 fade-in으로 해상도를 키움)입니다. 학습이 끝난 생성기는 모든 층이 이미 다 붙은 최종 네트워크라, 추론 때는 z를 한 번 통과시켜 128×128을 바로 냅니다. 중간 해상도 단계나 fade-in α는 학습 중에만 존재합니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 11-17. [VQ-VAE] 실습 과제(직접 해보기 1~10)와 정답 코드

**검색 키워드:** 직접 해보기, 과제 정답, 다른 sample token map, 같은 class token 비교, 한 token만 바꾸기, 위 아래 영역, 다른 class remix, random 일부 교체, 생각해 보기 답

전제: 14-2 전체 코드를 학습까지 실행해 `encoder`, `quantizer`, `decoder`, `decode_token_maps`가 있는 상태.

**과제 1. 다른 Fashion-MNIST sample의 7×7 token map 출력**

```python
for sid in [10, 25, 100]:                                        # 원하는 test 번호
    img = x_test[sid:sid + 1]                                     # (1, 28, 28, 1)
    tm = quantizer.get_code_indices(encoder.predict(img, verbose=0)).numpy()[0]
    rec = decode_token_maps(tm[None, ...])[0]                     # token으로 바로 복원 (recon 배열 의존 X)
    print(f"[{sid}] Class: {class_names[y_test[sid]]}")
    print(tm, "\n")
    plt.figure(figsize=(8, 3))
    plt.subplot(1, 3, 1); plt.imshow(img[0].squeeze(), cmap="gray"); plt.title("Original"); plt.axis("off")
    plt.subplot(1, 3, 2); plt.imshow(tm, cmap="tab20"); plt.title("Tokens"); plt.colorbar(fraction=0.046, pad=0.04)
    plt.subplot(1, 3, 3); plt.imshow(rec.squeeze(), cmap="gray"); plt.title("Reconstruction"); plt.axis("off")
    plt.tight_layout(); plt.show()
```
주의: 노트북 셀 10은 셀 9의 `recon`(앞 10장)을 쓰므로 `sample_id ≥ 10`이면 `IndexError`. 위처럼 `decode_token_maps`로 복원하면 어느 번호든 됩니다.

**과제 2. 같은 class끼리 token pattern이 비슷한지 (정량 비교)**

```python
def tokens_of(indices):
    return quantizer.get_code_indices(encoder.predict(x_test[indices], verbose=0)).numpy()   # (n, 7, 7)

def mean_agreement(ta, tb):
    # 같은 위치의 token이 같은 비율의 평균 (모든 쌍)
    return np.mean([(a == b).mean() for a in ta for b in tb])

n_per = 20
cls_tokens = {c: tokens_of(np.where(y_test == c)[0][:n_per]) for c in range(10)}

same = np.mean([mean_agreement(cls_tokens[c], cls_tokens[c]) for c in range(10)])   # 같은 class (자기 자신과의 쌍 포함)
diff = np.mean([mean_agreement(cls_tokens[a], cls_tokens[b]) for a in range(10) for b in range(10) if a != b])
print(f"같은 class 위치별 token 일치율: {same:.3f}")
print(f"다른 class 위치별 token 일치율: {diff:.3f}")

# class × class 일치율 행렬 heatmap
M = np.array([[mean_agreement(cls_tokens[a], cls_tokens[b]) for b in range(10)] for a in range(10)])
plt.figure(figsize=(7, 6))
plt.imshow(M, cmap="viridis"); plt.colorbar()
plt.xticks(range(10), class_names, rotation=45, ha="right", fontsize=8)
plt.yticks(range(10), class_names, fontsize=8)
plt.title("Token agreement between classes"); plt.tight_layout(); plt.show()

# 같은 class 여러 장 token map 나란히
c = 7                                                                 # Sneaker
plt.figure(figsize=(12, 3))
for i in range(6):
    plt.subplot(2, 6, i + 1); plt.imshow(x_test[np.where(y_test == c)[0][i]].squeeze(), cmap="gray"); plt.axis("off")
    plt.subplot(2, 6, 6 + i + 1); plt.imshow(cls_tokens[c][i], cmap="tab20"); plt.axis("off")
plt.suptitle(f"Same class: {class_names[c]}"); plt.tight_layout(); plt.show()
```
해석: 배경(검은 영역) 위치는 대부분 같은 token(배경 code)이라 일치율이 높고, 같은 class는 물체 모양이 비슷해 다른 class보다 일치율이 높게 나오는 경향이 있습니다.

**과제 3. 거의 사용되지 않는 code 확인**

```python
order = np.argsort(counts)                                     # 셀 12의 counts (64,)
print("가장 적게 쓰인 10개:", order[:10], counts[order[:10]])
print("한 번도 안 쓰인 code:", np.where(counts == 0)[0])
print(f"전체의 1% 미만으로 쓰인 code 수: {np.sum(counts < 0.01 * counts.sum())}")

plt.figure(figsize=(10, 4))
plt.bar(np.arange(NUM_CODES), np.sort(counts)[::-1])           # 많이 쓰인 순으로 정렬
plt.yscale("log")                                              # 차이가 커서 로그 스케일
plt.xlabel("Rank"); plt.ylabel("Frequency (log)"); plt.title("Sorted codebook usage")
plt.grid(axis="y", alpha=0.2); plt.show()
```

**과제 4. `2:5, 2:5` 대신 한 token만 바꾸기**

```python
single = tokens_a.copy()
single[3, 3] = tokens_b[3, 3]                                  # 정중앙 token 1개만 B로
single_img = decode_token_maps(single[None, ...])[0]
show_edit(images_ab[0], tokens_a, single, single_img, "A: Sneaker", "1 token edit")    # 14-9 도우미

# 한 token을 64개 code로 모두 바꿔 보기 (그 위치가 이미지에 미치는 영향)
r, c = 3, 3
maps = np.repeat(tokens_a[None], NUM_CODES, axis=0)            # (64, 7, 7)
maps[:, r, c] = np.arange(NUM_CODES)                           # 위치 (3,3)만 0~63
imgs = decode_token_maps(maps)
plt.figure(figsize=(12, 12))
for k in range(NUM_CODES):
    plt.subplot(8, 8, k + 1); plt.imshow(imgs[k].squeeze(), cmap="gray"); plt.title(str(k), fontsize=7); plt.axis("off")
plt.suptitle(f"Token ({r},{c}) = 0..63"); plt.tight_layout(); plt.show()
```
한 token은 latent 7×7 중 한 칸이고, decoder의 receptive field 때문에 이미지에서는 약 4×4 pixel보다 조금 넓은 영역이 바뀝니다.

**과제 5. 중앙이 아니라 위/아래 영역 token 바꾸기**

```python
top_edit = tokens_a.copy()
top_edit[0:3, :] = tokens_b[0:3, :]                           # 위쪽 3행
bottom_edit = tokens_a.copy()
bottom_edit[4:7, :] = tokens_b[4:7, :]                        # 아래쪽 3행

imgs = decode_token_maps(np.stack([top_edit, bottom_edit]))   # (2, 28, 28, 1)
show_edit(images_ab[0], tokens_a, top_edit, imgs[0], "A: Sneaker", "Top rows from B")
show_edit(images_ab[0], tokens_a, bottom_edit, imgs[1], "A: Sneaker", "Bottom rows from B")
```

**과제 6. Sneaker + Bag 대신 다른 두 class remix**

```python
def remix_classes(cls_a, cls_b, mode="right"):
    ia = np.where(y_test == cls_a)[0][0]
    ib = np.where(y_test == cls_b)[0][0]
    toks = quantizer.get_code_indices(encoder.predict(x_test[[ia, ib]], verbose=0)).numpy()
    ta, tb = toks[0], toks[1]
    mixed = ta.copy()
    if mode == "right":
        mixed[:, 4:] = tb[:, 4:]                               # 오른쪽 절반
    elif mode == "bottom":
        mixed[4:, :] = tb[4:, :]                               # 아래쪽 절반
    elif mode == "center":
        mixed[2:5, 2:5] = tb[2:5, 2:5]                         # 중앙 3×3
    out = decode_token_maps(mixed[None, ...])[0]
    plt.figure(figsize=(12, 3))
    plt.subplot(1, 4, 1); plt.imshow(x_test[ia].squeeze(), cmap="gray"); plt.title(f"A: {class_names[cls_a]}"); plt.axis("off")
    plt.subplot(1, 4, 2); plt.imshow(x_test[ib].squeeze(), cmap="gray"); plt.title(f"B: {class_names[cls_b]}"); plt.axis("off")
    plt.subplot(1, 4, 3); plt.imshow(mixed, cmap="tab20"); plt.title("Remixed Tokens"); plt.axis("off")
    plt.subplot(1, 4, 4); plt.imshow(out.squeeze(), cmap="gray"); plt.title(f"Decoded ({mode})"); plt.axis("off")
    plt.tight_layout(); plt.show()

remix_classes(1, 3)                    # Trouser + Dress
remix_classes(0, 9, mode="bottom")     # T-shirt/top + Ankle boot
remix_classes(5, 7, mode="center")     # Sandal + Sneaker
```

**과제 7. Uniform random tokens 결과가 자연스럽지 않은 이유 (답)**
- 각 token은 학습된 code라 **국소적인 무늬(local feature)** 는 그럴듯할 수 있습니다.
- 하지만 49개 token을 **서로 독립적으로, 균등하게** 뽑았기 때문에 token 사이의 **공간 구조(spatial structure)**, 즉 "신발 윗부분 옆에는 이런 token이 온다" 같은 관계가 전혀 없습니다.
- 실제 이미지의 token은 균등분포가 아니라 **배경 code가 대부분**이고(14-8 codebook usage), 위치마다 나오는 code가 다릅니다. 균등 무작위는 이 분포와 완전히 다릅니다.
- 그래서 token sequence의 결합 분포 p(t₁, …, t₄₉) = Π p(tᵢ | t₁…tᵢ₋₁)를 학습하는 **prior model**(VQ-VAE의 PixelCNN, VQGAN/DALL·E의 Transformer)이 필요합니다. (14-14-9에 작은 Transformer prior 정답 코드)

**과제 8. 실제 이미지 token map에서 일부 token만 random하게 바꾸기**

```python
def randomize_tokens(token_map, ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    out = token_map.copy()
    n = int(round(ratio * out.size))                              # 바꿀 token 수 (49 × 0.2 ≈ 10)
    pos = rng.choice(out.size, size=n, replace=False)             # 바꿀 위치 (1D)
    out.flat[pos] = rng.integers(0, NUM_CODES, size=n)            # 무작위 code
    return out

ratios = [0.0, 0.1, 0.2, 0.4, 0.7, 1.0]
maps = np.stack([randomize_tokens(tokens_a, r) for r in ratios])  # (6, 7, 7)
imgs = decode_token_maps(maps)

plt.figure(figsize=(14, 3))
for i, r in enumerate(ratios):
    plt.subplot(1, len(ratios), i + 1)
    plt.imshow(imgs[i].squeeze(), cmap="gray"); plt.title(f"random {int(r*100)}%"); plt.axis("off")
plt.tight_layout(); plt.show()
```
바꾸는 비율이 커질수록 원래 모양이 무너지고 무작위 무늬가 늘어납니다.

**과제 9. PixelCNN/Transformer가 raw pixel 대신 image token sequence를 학습하면 좋은 점 (답)**
- **길이가 짧음**: 28×28 = 784 pixel 대신 49 token(16배 짧음). 큰 이미지(256×256×3 ≈ 20만 값)도 16×16 = 256 token 정도로 줄어 Transformer의 O(N²) attention 비용이 감당 가능해집니다.
- **이산 분류 문제**: 다음 token을 K개 중 하나로 고르는 softmax 분류라 언어 모델과 같은 방식(cross-entropy)으로 학습됩니다.
- **의미 있는 단위**: pixel 하나하나의 미세한 잡음은 decoder가 처리하고, prior는 모양, 구조 같은 큰 패턴에 집중합니다.
- **역할 분리**: VQ-VAE(압축, 복원)와 prior(구조 학습)를 따로 학습할 수 있습니다.

**과제 10. DALL·E가 text token과 image token을 한 Transformer sequence로 다룰 수 있는 이유 (답)**
- 둘 다 **정수 token** 이기 때문입니다. text는 BPE tokenizer로, image는 VQ-VAE(dVAE) codebook index로 정수열이 됩니다.
- 두 vocabulary를 이어 붙인 하나의 vocabulary(예: text 16,384개 + image 8,192개)에서, `[text tokens] + [image tokens]`를 한 줄로 이어 **다음 token 예측(autoregressive)** 으로 학습합니다.
- 생성할 때는 text token을 앞에 condition으로 주고 image token을 하나씩 생성한 뒤, VQ decoder로 image token → 이미지로 바꿉니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 12. 개념 정리, shape 추적, 파라미터 수, 결과 수치

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-1. [CNN] 실습 소개와 자료 출처 (CNN 이미지 분류 (L13~L14, Lab3))

> 출처: 수업 실습 노트북 `L14_01_CNN.ipynb`, 실습 교안 `Lecture14_Lab3_CNN.pdf`, 이론 교안 `Lecture13 CNN Case Studies` (25쪽 EfficientNet 전이학습 코드).
> 노트북 파일에는 실행 출력이 저장되어 있지 않아서, 결과 수치는 **Lab3 PDF 슬라이드에 찍힌 출력**을 그대로 옮겼습니다.
> 이 장의 코드는 **문법 검사만** 했습니다(이 환경에 TensorFlow 없음). Colab에서 처음 쓸 때 한 번 실행해 보세요.

**검색 키워드:** CNN, 합성곱, Conv2D, MaxPooling2D, BatchNormalization, ReLU, Flatten, Dense, Dropout, MNIST, Fashion-MNIST, CIFAR-10, FC network, Fully Connected, baseline, Basic CNN, Deeper CNN, padding same, use_bias False, to_categorical, one-hot, categorical_crossentropy, validation_split, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, learning curve, 학습곡선, 오분류, incorrect predictions, error analysis, 혼동행렬, confusion matrix, 전이학습, transfer learning, EfficientNet, EfficientNetB3, include_top=False, base.trainable=False, fine-tuning, 미세조정, GlobalAveragePooling2D, ResNet, residual, Inception, GAP

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-2. [CNN] 한눈에 보기 (L14_01 MNIST FC vs CNN overview)

**검색 키워드:** 한눈에, 요약, MNIST, FC vs CNN, 입력 shape, 출력 shape

| 항목 | 내용 |
|---|---|
| 실습 목적 | 같은 MNIST 데이터로 **FC network(baseline) → Basic CNN → Deeper CNN**을 차례로 학습해 test 성능과 학습곡선을 비교, 오분류 샘플 확인, 마지막에 Fashion-MNIST로 같은 파이프라인 재사용 |
| 데이터 | `tensorflow.keras.datasets.mnist` (손글씨 숫자 0~9). train 60,000장, test 10,000장, 28×28 흑백, 픽셀 0~255 정수(uint8) |
| 라벨 | 정수 0~9 `(N,)` → `to_categorical(y, 10)` 으로 원핫 `(N, 10)` |
| FC 입력 | `(N, 784)` (28×28을 1차원으로 펼침, `reshape(-1, 28*28)`) |
| CNN 입력 | `(N, 28, 28, 1)` (마지막 1은 흑백 채널, `reshape(-1, 28, 28, 1)`) |
| 출력 | `(N, 10)` softmax 확률 |
| 모델 1 | FC: `Input(784) → Dense(512, relu) → Dense(10, softmax)` |
| 모델 2 | Basic CNN: `Conv2D(32,3×3) → BN → ReLU → Conv2D(64,3×3) → BN → ReLU → MaxPool(2×2) → Flatten → Dense(128,relu) → Dropout(0.3) → Dense(10,softmax)` |
| 모델 3 | Deeper CNN: `padding="same"`, `use_bias=False`, Conv 32→64→(pool)→128→(pool), Flatten → Dense(128) → Dropout(0.3) → Dense(10) |
| 손실 | `categorical_crossentropy` (라벨이 원핫이라서) |
| 옵티마이저 | `adam` (기본 학습률 0.001) |
| 지표 | `accuracy`, test loss / test accuracy, 학습곡선(loss vs val_loss), 오분류 샘플 20장 |
| 검증 | `validation_split=0.25` (train 60,000 중 **뒤쪽** 15,000장이 검증, 45,000장이 학습) |
| 콜백 | FC: EarlyStopping(patience=10) + ModelCheckpoint / Basic: patience=5 / Deeper: patience=8 + ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5) |
| epoch, batch | 30 epoch 최대. FC, Basic은 batch 200, Deeper는 batch 128 |

**FC와 CNN의 차이 (교안 정리)**

- FC network는 이미지를 **1차원 vector**로 펼쳐서 처리하므로 픽셀 값은 유지되지만 **2차원 공간 구조가 사라집니다**.
- CNN은 이미지의 **공간 구조를 유지**하면서 edge, stroke 같은 **local pattern**을 학습합니다.
- Deeper CNN은 `padding="same"`으로 크기를 유지하고, 세 번째 conv로 더 풍부한 **hierarchical feature**를 학습하며, 두 번째 pooling으로 Flatten 크기를 줄이고, ReduceLROnPlateau로 학습률을 조정합니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-3. [CNN] shape 추적표와 파라미터 수 (model.summary, parameter count)

**검색 키워드:** shape 추적, summary, 파라미터 수, Trainable params, Non-trainable, Output Shape

노트북 파일에는 summary 출력이 없어서 공식으로 계산했고, **Trainable params는 Lab3 PDF 15쪽, 20쪽 출력과 일치**합니다(Basic 1,200,074 / Deeper 897,130). 배치 축 `None`은 생략.

**FC network**

| 층 | 출력 shape | 파라미터 |
|---|---|---|
| Input | (784,) | 0 |
| Dense(512, relu) | (512,) | 784×512 + 512 = 401,920 |
| Dense(10, softmax) | (10,) | 512×10 + 10 = 5,130 |
| **합계** | | **407,050** |

**Basic CNN** (padding valid)

| 층 | 출력 shape | 파라미터 |
|---|---|---|
| Input | (28, 28, 1) | 0 |
| Conv2D(32, 3×3) | (26, 26, 32) | 3×3×1×32 + 32 = 320 |
| BatchNormalization | (26, 26, 32) | 128 (비학습 64) |
| ReLU | (26, 26, 32) | 0 |
| Conv2D(64, 3×3) | (24, 24, 64) | 3×3×32×64 + 64 = 18,496 |
| BatchNormalization | (24, 24, 64) | 256 (비학습 128) |
| ReLU | (24, 24, 64) | 0 |
| MaxPooling2D(2×2) | (12, 12, 64) | 0 |
| Flatten | (9216,) | 0 |
| Dense(128, relu) | (128,) | 9216×128 + 128 = 1,179,776 |
| Dropout(0.3) | (128,) | 0 |
| Dense(10, softmax) | (10,) | 1,290 |
| **합계** | | Total 1,200,266 / **Trainable 1,200,074** / Non-trainable 192 |

**Deeper CNN** (padding same, use_bias False)

| 층 | 출력 shape | 파라미터 |
|---|---|---|
| Input | (28, 28, 1) | 0 |
| Conv2D(32, 3×3, same, no bias) | (28, 28, 32) | 3×3×1×32 = 288 |
| BatchNormalization | (28, 28, 32) | 128 |
| ReLU | (28, 28, 32) | 0 |
| Conv2D(64, 3×3, same, no bias) | (28, 28, 64) | 3×3×32×64 = 18,432 |
| BatchNormalization | (28, 28, 64) | 256 |
| ReLU | (28, 28, 64) | 0 |
| MaxPooling2D(2×2) | (14, 14, 64) | 0 |
| Conv2D(128, 3×3, same, no bias) | (14, 14, 128) | 3×3×64×128 = 73,728 |
| BatchNormalization | (14, 14, 128) | 512 |
| ReLU | (14, 14, 128) | 0 |
| MaxPooling2D(2×2) | (7, 7, 128) | 0 |
| Flatten | (6272,) | 0 |
| Dense(128, relu) | (128,) | 6272×128 + 128 = 802,944 |
| Dropout(0.3) | (128,) | 0 |
| Dense(10, softmax) | (10,) | 1,290 |
| **합계** | | Total 897,578 / **Trainable 897,130** / Non-trainable 448 |

> 포인트: Deeper CNN이 층은 더 많지만 파라미터는 **더 적습니다**. 파라미터 대부분이 Flatten 뒤 Dense에 있고, pooling을 한 번 더 해서 Flatten 크기가 9216 → 6272로 줄었기 때문입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-4. [CNN] 결과 수치 (Lab3 PDF 출력, test accuracy)

**검색 키워드:** 결과, test accuracy, 0.9798, 0.9883, 0.9937, 성능 비교

출처: **Lab3 PDF 슬라이드의 콘솔 출력** (노트북 파일에는 출력 없음). 다시 돌리면 조금씩 달라집니다.

| 모델 | Test loss | Test accuracy | 맞힌 개수 / 10,000 | Trainable params | 출처 |
|---|---|---|---|---|---|
| FC network (784→512→10) | 0.0638 | 0.9798 | 9,798 | 407,050 (계산) | PDF 12쪽 |
| Basic CNN | 0.0395 | 0.9883 | 9,883 | 1,200,074 | PDF 15, 17쪽 |
| Deeper CNN | 0.0217 | 0.9937 | 9,937 | 897,130 | PDF 20, 22쪽 |

- 기타 PDF 출력: `Original label: 5`, `One-hot label: [0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]`, `X_train: (60000, 784)`, `X_test: (10000, 784)`, `X_train: (60000, 28, 28, 1)`, MNIST 다운로드 `11490434` 바이트(약 11MB).
- PDF 22쪽 결과의 Deeper CNN은 슬라이드 21쪽 설정(EarlyStopping patience 5, ReduceLROnPlateau patience 2)으로 학습한 것입니다. 노트북 값(8, 3)으로 돌리면 수치가 약간 다를 수 있습니다.
- Fashion-MNIST, CIFAR-10의 정확도는 PDF, 노트북 어디에도 출력이 없습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-5. [CNN] 전이학습 한눈에 보기와 슬라이드 원문 (Transfer Learning, EfficientNetB3, L13 p.25)

**검색 키워드:** 전이학습, transfer learning, 사전학습, pretrained, ImageNet, EfficientNet, EfficientNetB3, include_top=False, base.trainable=False, stage-1 freeze, 동결, compound scaling

**L13 교안 25쪽 "EfficientNet: Practical Guide"의 코드 (슬라이드 원문, 이것이 전부입니다)**

```python
import tensorflow as tf

base = tf.keras.applications.EfficientNetB3(weights="imagenet", include_top=False)
base.trainable = False # stage-1 freeze
```

슬라이드에 있는 것은 위 3줄과 다음 설명뿐입니다.

- Compound scaling: 깊이 d, 너비 w, 해상도 r을 하나의 φ로 함께 키움: d = α^φ, w = β^φ, r = γ^φ, α ≈ 1.2, β ≈ 1.1, γ ≈ 1.15
- 모델 선택: B0~B2 가볍고 빠름, B3~B5 정확도와 계산량 균형, B6~B7 정확도 높고 무거움
- ImageNet 사전학습 가중치가 B0~B7 모두 제공됨
- `# stage-1 freeze` 주석은 "1단계에서는 base를 얼린다"는 뜻이고, 이어지는 2단계(fine-tuning)는 슬라이드에 코드가 없습니다.

**아래 9-3의 전체 코드에서 슬라이드 줄과 보충 줄 구분**

- `# [슬라이드]` 표시가 붙은 줄: L13 25쪽 원문 (인자 `input_shape`만 추가)
- `# [보충]` 표시가 붙은 줄 또는 블록: 슬라이드에 없는 것으로, CIFAR-10에서 실제로 돌아가게 하려고 이 문서에서 만든 스캐폴딩입니다 (데이터 파이프라인, 분류 헤드, 컴파일, 학습, stage 2 미세조정, 평가). 수업 노트북에 이 예제는 없습니다.

| 항목 | 내용 |
|---|---|
| 데이터 | CIFAR-10, train 50,000 / test 10,000, 32×32×3, 정수 라벨 `(N, 1)` |
| 검증 | 노트북들과 맞춰 train 뒤 25%(12,500장)를 검증으로 (37,500 / 12,500) |
| 입력 | 32×32를 `IMG_SIZE`(기본 224)로 `tf.image.resize`, 픽셀은 **0~255 그대로** (EfficientNet은 내부에 Rescaling, Normalization 층이 있음) |
| base | `EfficientNetB3(weights="imagenet", include_top=False)` → 224 입력일 때 출력 (7, 7, 1536) |
| head | `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(10, softmax)` |
| stage 1 | `base.trainable = False`, Adam 1e-3, 헤드만 학습 |
| stage 2 | base의 마지막 `FINE_TUNE_LAST`개 층만 풀고(BN은 계속 동결), Adam 1e-5로 **다시 compile** 후 이어서 학습 |
| 손실 | `sparse_categorical_crossentropy` (정수 라벨 그대로, 메모리 절약) |
| 지표 | accuracy, test accuracy, stage 1/2 학습곡선 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-6. [CIFAR-10 TensorBoard] 실습 소개와 자료 출처 (TensorBoard로 학습 기록 보기 (L14_02))

> 출처: 수업 실습 노트북 `L14_02_TensorBoard.ipynb`, 실습 교안 `Lecture14_Lab3_CNN.pdf` 26~30쪽.
> 노트북 파일에는 실행 출력이 저장되어 있지 않습니다. 수치는 지어내지 않았고, PDF 30쪽 TensorBoard 화면에서 보이는 것만 적었습니다.
> 이 장의 코드는 **문법 검사만** 했습니다(이 환경에 TensorFlow 없음).

**검색 키워드:** TensorBoard, 텐서보드, 학습 기록, 로그, log_dir, logs/fit, datetime, timestamp, histogram_freq, %load_ext tensorboard, %tensorboard --logdir, Scalars, Graphs, Histograms, Distributions, Time Series, run 비교, CIFAR-10, cifar10, 32x32x3, RGB, Conv-BN-ReLU, Dropout 0.25, 0.5, EarlyStopping, ModelCheckpoint, 과적합 시점, overfitting

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-7. [CIFAR-10 TensorBoard] 한눈에 보기 (L14_02 CIFAR-10 CNN + TensorBoard overview)

**검색 키워드:** 한눈에, 요약, CIFAR-10 CNN, TensorBoard 개요

| 항목 | 내용 |
|---|---|
| 실습 목적 | CIFAR-10으로 CNN을 학습하면서 **TensorBoard callback**으로 로그를 저장하고, train/val loss, accuracy, model graph, parameter histogram을 TensorBoard에서 확인 |
| 데이터 | `tensorflow.keras.datasets.cifar10`. train 50,000, test 10,000, 32×32 RGB, 10클래스 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) |
| 입력 | `(N, 32, 32, 3)`, /255로 0~1 |
| 라벨 | `(N, 1)` 정수 → `to_categorical` → `(N, 10)` (변수 이름 `y_train`, `y_test`를 **덮어씀**) |
| 모델 | [Conv(32)-BN-ReLU ×2 → MaxPool → Dropout(0.25)] → [Conv(64)-BN-ReLU ×2 → MaxPool → Dropout(0.25)] → Flatten → Dense(128, relu) → Dropout(0.5) → Dense(10, softmax). Conv는 모두 `padding="same", use_bias=False` |
| 손실, 옵티마이저 | `categorical_crossentropy`, `adam` |
| 지표 | accuracy, test loss / test accuracy, TensorBoard 곡선 |
| 콜백 | `TensorBoard(log_dir="logs/fit/<시각>", histogram_freq=1)`, `EarlyStopping(patience=8, restore_best_weights=True)`, `ModelCheckpoint("cifar10_cnn_best.keras")` |
| 학습 | `validation_split=0.25` (37,500 학습 / 12,500 검증), epoch 30, batch 128 |
| 시드 | `tf.keras.utils.set_random_seed(42)` |

**TensorBoard가 보여주는 것 (PDF 28쪽):** training/validation loss, training/validation accuracy, model graph, weight와 bias 분포, 여러 run 비교. 핵심: "TensorBoard records and visualizes the training process."

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-8. [CIFAR-10 TensorBoard] shape 추적표와 파라미터 수 (CIFAR-10 CNN summary)

**검색 키워드:** CIFAR CNN shape, summary, 파라미터 수, 591,850

노트북에 summary 출력이 없어 공식으로 계산했습니다(Conv: 3×3×C_in×C_out, bias 없음 / BN: 4×C / Dense: N_in×N_out + N_out).

| 층 | 출력 shape | 파라미터 |
|---|---|---|
| Input | (32, 32, 3) | 0 |
| Conv2D(32, 3×3, same, no bias) | (32, 32, 32) | 3×3×3×32 = 864 |
| BatchNormalization | (32, 32, 32) | 128 (비학습 64) |
| ReLU | (32, 32, 32) | 0 |
| Conv2D(32, 3×3, same, no bias) | (32, 32, 32) | 3×3×32×32 = 9,216 |
| BatchNormalization | (32, 32, 32) | 128 (비학습 64) |
| ReLU | (32, 32, 32) | 0 |
| MaxPooling2D(2×2) | (16, 16, 32) | 0 |
| Dropout(0.25) | (16, 16, 32) | 0 |
| Conv2D(64, 3×3, same, no bias) | (16, 16, 64) | 3×3×32×64 = 18,432 |
| BatchNormalization | (16, 16, 64) | 256 (비학습 128) |
| ReLU | (16, 16, 64) | 0 |
| Conv2D(64, 3×3, same, no bias) | (16, 16, 64) | 3×3×64×64 = 36,864 |
| BatchNormalization | (16, 16, 64) | 256 (비학습 128) |
| ReLU | (16, 16, 64) | 0 |
| MaxPooling2D(2×2) | (8, 8, 64) | 0 |
| Dropout(0.25) | (8, 8, 64) | 0 |
| Flatten | (4096,) | 0 |
| Dense(128, relu) | (128,) | 4096×128 + 128 = 524,416 |
| Dropout(0.5) | (128,) | 0 |
| Dense(10, softmax) | (10,) | 1,290 |
| **합계** | | **Total 591,850 / Trainable 591,466 / Non-trainable 384** |

> 파라미터의 약 89%(524,416)가 Flatten 뒤 Dense에 있습니다. Flatten 대신 `GlobalAveragePooling2D()`를 쓰면 (64,) → Dense(128)은 8,320개로 줄어듭니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-9. [CIFAR-10 TensorBoard] 결과 수치 (노트북/PDF 출력)

**검색 키워드:** 결과, CIFAR-10 정확도, TensorBoard 결과

| 항목 | 값 | 출처 |
|---|---|---|
| `X_train` shape | (50000, 32, 32, 3) | 코드 구조 (PDF 26쪽) |
| `y_train` shape (전처리 전 → 후) | (50000, 1) → (50000, 10) | 코드 구조 |
| Test loss / Test accuracy | **출력 없음** | 노트북 파일에 출력 미저장, PDF에도 수치 없음 |
| TensorBoard 화면 | `epoch_accuracy`, `epoch_learning_rate`, `epoch_loss` 태그, train/validation 두 run, Smoothing 0.6 | PDF 30쪽 화면 |

> CIFAR-10 test accuracy는 수업 자료에 없습니다. 답안에는 직접 실행한 값을 쓰세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-10. [LSTM 텍스트] 실습 소개와 자료 출처 (RNN/LSTM 텍스트 분류 (L15~L16, IMDB))

> 수업 노트북 `L16_IMDB_LSTM.ipynb` (15강 RNN1, 16강 RNN2의 실습)를 정리했습니다.
> 노트북 원본에는 실행 출력이 저장되어 있지 않습니다. 결과 수치는 **16강 교안 슬라이드에 적힌 값**만 출처와 함께 적었습니다.
> 이 장의 코드는 이 환경에 TensorFlow가 없어 **문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.

**검색 키워드:** RNN, LSTM, IMDB, 감성 분류, sentiment, Embedding, pad_sequences, mask_zero, padding, truncating, token ID, vocabulary, hidden state, SimpleRNN, GRU, Bidirectional, return_sequences, binary_crossentropy, sigmoid

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-11. [LSTM 텍스트] 한눈에 보기 (IMDB LSTM overview)

**검색 키워드:** IMDB 개요, LSTM 개요, 입력 shape, 출력 shape, 감성 분류 요약

| 항목 | 내용 |
|---|---|
| 무엇을 | 영화 리뷰(정수 token ID 시퀀스)를 읽고 **긍정(1) / 부정(0)** 이진 분류 |
| 데이터 | `tensorflow.keras.datasets.imdb` (train 25,000 / test 25,000, 라벨 0=Negative, 1=Positive) |
| 어휘 크기 | `VOCAB_SIZE = 10_000` (가장 자주 나오는 1만 단어만, 나머지는 OOV=2) |
| 시퀀스 길이 | `MAX_LEN = 200` (`pad_sequences`, `padding="post"`, `truncating="post"`) |
| 입력 → 출력 | `(batch, 200)` 정수 → Embedding `(batch, 200, 32)` → LSTM `(batch, 32)` → Dense `(batch, 1)` 확률 |
| 모델 | `Input(200)` → `Embedding(10000, 32, mask_zero=True)` → `LSTM(32)` → `Dense(1, sigmoid)` |
| 손실 | `binary_crossentropy` |
| 옵티마이저 | `"adam"` (기본 lr 0.001) |
| 지표 | `accuracy` |
| 학습 | `validation_split=0.2`, `epochs=10`, `batch_size=128`, `EarlyStopping(val_loss, patience=2, restore_best_weights=True)` |
| 파라미터 수 | 328,353 (계산값: Embedding 320,000 + LSTM 8,320 + Dense 33) |

**전체 흐름 (노트북 그대로)**

```text
Movie Review → Token IDs → Padding → Embedding → LSTM → Dense + Sigmoid → Positive / Negative
```

**이론 요약 (15~16강)**

- 토큰 ID는 **크기에 의미가 없는 vocabulary index**입니다. 그래서 숫자 그대로 넣지 않고 Embedding으로 바꿉니다.
- Embedding 행렬 E ∈ ℝ^(V×d). 토큰 ID `k` → E의 k번째 행 (원핫 벡터 × E와 같은 결과, 실제로는 행 조회)
- Vanilla RNN: hₜ = tanh(W_hh hₜ₋₁ + W_xh xₜ + b_h), 모든 시점에서 같은 W를 공유, h₀ = 0
- Many-to-One: 마지막 hidden state h_T가 시퀀스 전체 요약 → ŷ = g(W_hy h_T), g = sigmoid(이진) / softmax(다중) / identity(회귀)
- Vanilla RNN의 역전파는 ∂hₜ/∂hₜ₋₁ = diag(1 − hₜ²) W_hh 를 반복해서 곱하므로 기울기 소실/폭주가 생깁니다.
- LSTM은 cell state cₜ의 **덧셈 경로**로 장기 정보를 전달합니다.

```text
fₜ = σ(U_f hₜ₋₁ + W_f xₜ + b_f)              forget gate: 이전 cell을 얼마나 유지할지 (≈1 유지, ≈0 삭제)
iₜ = σ(U_i hₜ₋₁ + W_i xₜ + b_i)              input gate : 새 정보를 얼마나 쓸지
oₜ = σ(U_o hₜ₋₁ + W_o xₜ + b_o)              output gate: cell을 hidden으로 얼마나 내보낼지
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ tanh(U_c hₜ₋₁ + W_c xₜ + b_c)
hₜ = oₜ ⊙ tanh(cₜ)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-12. [LSTM 텍스트] SimpleRNN 한 스텝 직접 계산 (hₜ = tanh(xₜWₓ + hₜ₋₁Wₕ + b))

**검색 키워드:** SimpleRNN 직접 구현, RNN forward numpy, kernel recurrent_kernel bias, hidden state 계산

**사용처:** "RNN의 hidden state를 직접 계산해 Keras 결과와 비교하시오" → **목적:** 가중치 공유, 마지막 hidden state 출력 확인

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import SimpleRNN

T, D, H = 5, 3, 4                                     # 시퀀스 길이, 입력 차원, hidden 차원
x = np.random.randn(1, T, D).astype("float32")        # (batch=1, T, D)

rnn = SimpleRNN(H, return_sequences=True)              # 모든 시점 hidden 반환
keras_out = rnn(x).numpy()                             # (1, T, H)
Wx, Wh, b = rnn.get_weights()                          # Wx (D, H), Wh (H, H), b (H,)

h = np.zeros(H, dtype="float32")                       # h0 = 0
hs = []
for t in range(T):
    h = np.tanh(x[0, t] @ Wx + h @ Wh + b)             # Keras는 행벡터 규약: x @ W
    hs.append(h)
hs = np.stack(hs)                                      # (T, H)
print(np.allclose(keras_out[0], hs, atol=1e-5))        # True
print("마지막 hidden:", hs[-1])                         # return_sequences=False면 이것만 출력
print("파라미터 수:", Wx.size + Wh.size + b.size)        # D*H + H*H + H = 12 + 16 + 4 = 32
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-13. [LSTM 텍스트] LSTM 한 스텝 직접 계산 (gate 순서 i, f, c, o)

**검색 키워드:** LSTM 직접 구현, LSTM gate 계산, forget gate, input gate, output gate, cell state numpy

**사용처:** "LSTM 게이트를 직접 계산하시오" → **목적:** Keras LSTM 가중치 배치 (kernel `(D, 4H)`, 순서 i, f, c, o)와 수식을 연결

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

T, D, H = 6, 3, 4
x = np.random.randn(1, T, D).astype("float32")

lstm = LSTM(H, return_sequences=True)
keras_out = lstm(x).numpy()                            # (1, T, H)
W, U, b = lstm.get_weights()                           # W (D, 4H), U (H, 4H), b (4H,)
# Keras는 4개 게이트 가중치를 [i | f | c | o] 순서로 이어 붙여 저장

h = np.zeros(H, dtype="float32")                       # h0
c = np.zeros(H, dtype="float32")                       # c0
for t in range(T):
    z = x[0, t] @ W + h @ U + b                        # (4H,)
    i = sigmoid(z[0:H])                                # input gate
    f = sigmoid(z[H:2 * H])                            # forget gate
    g = np.tanh(z[2 * H:3 * H])                        # 후보 cell 값
    o = sigmoid(z[3 * H:4 * H])                        # output gate
    c = f * c + i * g                                  # cₜ = fₜ⊙cₜ₋₁ + iₜ⊙tanh(...)
    h = o * np.tanh(c)                                 # hₜ = oₜ⊙tanh(cₜ)
print(np.allclose(keras_out[0, -1], h, atol=1e-5))     # True (마지막 hidden 비교)
print("파라미터 수:", W.size + U.size + b.size)          # 4(DH + H² + H) = 4(12+16+4) = 128
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-14. [LSTM 텍스트] 파라미터 수 공식 (Embedding, SimpleRNN, LSTM, GRU, Bidirectional)

**검색 키워드:** 파라미터 수 계산, LSTM params, GRU params, RNN params, Embedding params, Bidirectional params

| 층 | 파라미터 수 공식 | 노트북 값 (V=10000, D=32, H=32) |
|---|---|---|
| `Embedding(V, D)` | V × D | 10000 × 32 = **320,000** |
| `SimpleRNN(H)` | D·H + H·H + H | 1024 + 1024 + 32 = 2,080 |
| `LSTM(H)` | 4 × (D·H + H·H + H) | 4 × 2,080 = **8,320** |
| `GRU(H)` (Keras 기본 `reset_after=True`) | 3 × (D·H + H·H + 2H) | 3 × 2,112 = 6,336 |
| `Bidirectional(LSTM(H))` | 2 × LSTM | 16,640 (출력 2H = 64) |
| `Dense(1)` (입력 H) | H + 1 | 33 |

```python
# 파라미터 수 계산기 (시험장에서 검산용)
def n_embedding(V, D):            return V * D
def n_simplernn(D, H):            return D * H + H * H + H
def n_lstm(D, H):                 return 4 * (D * H + H * H + H)
def n_gru(D, H, reset_after=True): return 3 * (D * H + H * H + (2 * H if reset_after else H))
def n_dense(i, o):                return i * o + o

V, D, H = 10_000, 32, 32
total = n_embedding(V, D) + n_lstm(D, H) + n_dense(H, 1)
print(n_embedding(V, D), n_lstm(D, H), n_dense(H, 1), total)   # 320000 8320 33 328353
print("LSTM_UNITS 16/32/64:", [n_lstm(D, h) for h in (16, 32, 64)])  # [3136, 8320, 24832]
print("EMBED_DIM 16/32/64 의 LSTM:", [n_lstm(d, H) for d in (16, 32, 64)])  # [6272, 8320, 12416]
```

> `MAX_LEN`은 파라미터 수에 영향을 주지 않습니다 (같은 가중치를 모든 시점에서 공유). 계산량과 시간만 늘어납니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-15. [LSTM 텍스트] shape 추적표 (IMDB LSTM)

**검색 키워드:** LSTM shape, Embedding 출력 shape, model.summary LSTM

노트북에 `summary()` 출력이 저장되어 있지 않아 아래 파라미터 수는 공식으로 계산한 값입니다.

| 층 | 입력 shape | 출력 shape | 파라미터 |
|---|---|---|---|
| `Input(shape=(200,))` | – | `(None, 200)` | 0 |
| `Embedding(10000, 32, mask_zero=True)` | `(None, 200)` | `(None, 200, 32)` (+ mask `(None, 200)`) | 320,000 |
| `LSTM(32)` | `(None, 200, 32)` | `(None, 32)` | 8,320 |
| `Dense(1, sigmoid)` | `(None, 32)` | `(None, 1)` | 33 |
| **합계** | | | **328,353** |

| 옵션 | LSTM 출력 shape |
|---|---|
| `LSTM(32)` (기본) | `(batch, 32)` 마지막 hidden |
| `LSTM(32, return_sequences=True)` | `(batch, 200, 32)` 모든 시점 hidden |
| `LSTM(32, return_state=True)` | `[output (batch,32), h (batch,32), c (batch,32)]` |
| `Bidirectional(LSTM(32))` | `(batch, 64)` (정방향, 역방향 concat) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-16. [LSTM 텍스트] 결과 수치 (IMDB LSTM)

**검색 키워드:** IMDB 결과, LSTM 정확도, test accuracy 0.85

노트북 원본에는 출력이 없습니다. 16강 교안(Lecture16_RNN2, "Training and Test the LSTM" 슬라이드)에 적힌 값:

| 항목 | 값 | 출처 |
|---|---|---|
| Test loss | 0.3587 | 16강 교안 슬라이드 (EarlyStopping 없이 `epochs=10`으로 학습한 코드) |
| Test accuracy | 0.8522 | 16강 교안 슬라이드 |

> 노트북은 EarlyStopping(patience=2)을 추가했으므로 실행할 때마다 값이 조금 다를 수 있습니다. 대략 0.84~0.87 근처면 정상입니다. 참고로 같은 IMDB를 Transformer Encoder로 분류한 Lab4 결과는 0.8482입니다 (4장).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-17. [Transformer 텍스트] 실습 소개와 자료 출처 (Transformer Encoder 텍스트 분류 (L17, L19_01))

> 수업 노트북 `L19_01_Transformer_Encoder_Text.ipynb` (Lab 4-1)와 실습 PDF `Lecture19_Lab4_Transformer.pdf` 3~9쪽을 정리했습니다. 이론은 17강(Transformer1), 18강(Transformer2)입니다.
> 노트북 원본에는 실행 출력이 없습니다. 결과 수치는 **Lab4 PDF 9쪽(Results)** 값입니다.
> 이 장의 코드는 이 환경에 TensorFlow가 없어 **문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.

**검색 키워드:** Transformer Encoder, 텍스트 분류, IMDB, Reuters, 46 클래스, TokenAndPositionEmbedding, positional embedding, MultiHeadAttention, self-attention, padding mask, attention_mask, MaskedGlobalMaxPooling1D, LayerNormalization, FFN, Add & Norm, build_classifier

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-18. [Transformer 텍스트] 한눈에 보기 (Transformer Encoder text classification overview)

**검색 키워드:** Transformer 텍스트 개요, 주요 설정, Sequence length 200, Embedding dim 32, heads 2, FFN 64

| 항목 | IMDB | Reuters |
|---|---|---|
| 무엇을 | 영화 리뷰 긍정/부정 (이진) | 뉴스 기사 46개 주제 (다중) |
| 데이터 | `keras.datasets.imdb` train 25,000 / test 25,000 | `keras.datasets.reuters` train 8,982 / test 2,246 (전체 11,228) |
| 입력 | `(batch, 200)` int32 토큰 ID | 같음 |
| 인코더 출력 | `(batch, 200, 32)` | 같음 |
| 풀링 후 | `(batch, 32)` | 같음 |
| 출력층 | `Dense(1, sigmoid)` → `(batch, 1)` | `Dense(46, softmax)` → `(batch, 46)` |
| 손실 | `binary_crossentropy` | `sparse_categorical_crossentropy` |
| 지표 | `accuracy` | `accuracy` |
| 파라미터 (계산값) | 334,977 | 336,462 |
| Lab4 PDF 결과 | **Test Accuracy 0.8482** | **Test Accuracy 0.7729** |

**공통 설정 (노트북, PDF 3쪽 Key Settings)**

```text
VOCAB_SIZE = 10000   어휘 크기
MAX_LEN    = 200     Sequence length
EMBED_DIM  = 32      Embedding dimension
NUM_HEADS  = 2       Attention heads  (head당 key_dim = 32 // 2 = 16)
FF_DIM     = 64      FFN dimension
학습: adam, validation_split=0.2, epochs=10, batch_size=128, EarlyStopping(val_loss, patience=2, restore_best_weights=True)
```

**전체 흐름 (노트북, PDF 8쪽)**

```text
Token IDs (batch, 200)
→ Token + Position Embedding (batch, 200, 32)   + padding mask (batch, 200)
→ Transformer Encoder         (batch, 200, 32)   MHSA → Add&Norm → FFN → Add&Norm
→ Masked Global Max Pooling   (batch, 32)        PAD 위치는 최대값 후보에서 제외
→ Dropout(0.2)
→ Classifier                  IMDB Dense(1, sigmoid) / Reuters Dense(46, softmax)
```

**이론 요약 (17~18강)**

```text
Scaled dot-product attention:  Attention(Q, K, V) = softmax(Q Kᵀ / √d_k + M) V
  Q = X W_Q, K = X W_K, V = X W_V  (self-attention: Q, K, V 모두 같은 X에서)
  M: mask (가릴 위치는 −∞, 보일 위치는 0) → softmax 후 가린 위치의 가중치 = 0
Multi-head: head_h = Attention(X W_Q^h, X W_K^h, X W_V^h),  MHA(X) = Concat(head_1..head_H) W_O
Encoder block (Post-LN, 노트북 방식):
  x = LayerNorm(X + Dropout(MHA(X)))
  y = LayerNorm(x + Dropout(FFN(x))),  FFN(x) = ReLU(x W₁ + b₁) W₂ + b₂   (32 → 64 → 32)
Positional embedding (학습형): 위치 p마다 벡터 하나 (Embedding(max_len, d)), 토큰 임베딩에 더함
Positional encoding (사인형): PE(p, 2i) = sin(p / 10000^(2i/d)), PE(p, 2i+1) = cos(p / 10000^(2i/d)), 파라미터 없음
```

| | Positional Encoding | Positional Embedding |
|---|---|---|
| 만드는 법 | 사인/코사인 함수 (파라미터 없음) | 위치 index마다 벡터 (학습) |
| 주 사용처 | 원조 Transformer, 일부 seq2seq, 6장 IK 실습 | BERT/GPT, ViT, **이 실습** |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-19. [Transformer 텍스트] shape 추적표 (Transformer text)

**검색 키워드:** Transformer shape, summary 파라미터, 334,977, 336,462

노트북에 `summary()` 출력이 저장되어 있지 않아 아래 파라미터는 공식으로 계산한 값입니다.

| 층 | 입력 shape | 출력 shape | 파라미터 (IMDB) | 파라미터 (Reuters) |
|---|---|---|---|---|
| `Input(shape=(200,), dtype="int32")` | – | `(None, 200)` | 0 | 0 |
| `TokenAndPositionEmbedding` | `(None, 200)` | `(None, 200, 32)` + mask `(None, 200)` | 326,400 | 326,400 |
| `TransformerEncoder` | `(None, 200, 32)` | `(None, 200, 32)` | 8,544 | 8,544 |
| └ MHA 내부 attention score | | `(None, 2, 200, 200)` | (4,224) | (4,224) |
| └ FFN 은닉 | | `(None, 200, 64)` | (4,192) | (4,192) |
| `MaskedGlobalMaxPooling1D` | `(None, 200, 32)` | `(None, 32)` | 0 | 0 |
| `Dropout(0.2)` | `(None, 32)` | `(None, 32)` | 0 | 0 |
| `Dense` | `(None, 32)` | `(None, 1)` / `(None, 46)` | 33 | 1,518 |
| **합계** | | | **334,977** | **336,462** |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-20. [Transformer 텍스트] 결과 수치 (Lab4 PDF 9쪽)

**검색 키워드:** Transformer IMDB 결과 0.8482, Reuters 결과 0.7729, Lab4 Results

| 데이터 | Test Accuracy | 학습곡선 (PDF 9쪽 그림) |
|---|---|---|
| IMDB | **0.8482** | x축 0~4 (5 epoch 후 조기 종료). Train loss 약 0.70 → 0.18로 계속 감소, Validation loss는 epoch 2 부근 최저(약 0.33) 후 다시 증가 → patience 2로 중단, 최저 지점 가중치 복원 |
| Reuters | **0.7729** | x축 0~9 (10 epoch 모두 진행). Train loss 약 2.8 → 0.7, Validation loss 약 2.0 → epoch 8 부근 최저(약 0.96) 후 epoch 9에서 약간 증가 |

> 출처: Lab4 PDF 9쪽. 노트북 원본에는 출력이 저장되어 있지 않습니다. 같은 IMDB에서 LSTM은 0.8522 (16강 교안, 3장).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-21. [ViT 전이학습] 실습 소개와 자료 출처 (ViT 전이학습 CIFAR-10 (L18, L19_02))

> 수업 노트북 `L19_02_ViT_CIFAR10_Transfer_Learning_fixed_v2.ipynb` (Lab 4-2, **최종본**)과 실습 PDF `Lecture19_Lab4_Transformer.pdf` 11쪽을 정리했습니다. 이론은 18강(Transformer2)의 Vision Transformer입니다.
> 같은 실습의 처음 버전 `L19_02_ViT_CIFAR10_Transfer_Learning.ipynb`는 최신 Colab에서 설치, 로딩 오류가 나서 교수님이 `fixed_v2`로 고쳤습니다. 무엇이 바뀌었는지는 [5-2](#12-23-vit-전이학습-원본-vs-fixed_v2-차이-무엇을-고쳤나)에 정리했습니다. **시험에서는 fixed_v2 코드를 쓰세요.**
> 노트북 원본과 PDF 모두 실행 결과 수치가 없습니다. 이 장의 코드는 이 환경에 TensorFlow가 없어 **문법 검사만** 했습니다.

**검색 키워드:** ViT, Vision Transformer, 전이학습, transfer learning, fine-tuning, 파인튜닝, Hugging Face, TFViTForImageClassification, ViTImageProcessor, google/vit-base-patch16-224-in21k, CIFAR-10, ignore_mismatched_sizes, use_safetensors, TF_USE_LEGACY_KERAS, tf-keras, transformers 4.57.1, load_dataset, from_logits

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-22. [ViT 전이학습] 한눈에 보기 (ViT CIFAR-10 transfer learning overview)

**검색 키워드:** ViT 개요, ViT-Base Patch16 224, 32×32 → 224×224, 10-class head

| 항목 | 내용 |
|---|---|
| 무엇을 | ImageNet-21K로 사전학습된 **ViT-Base/16 (224)**의 분류 헤드를 10클래스로 바꿔 CIFAR-10에 fine-tuning |
| 데이터 | Hugging Face `load_dataset("cifar10")` (열 이름 `img`, `label`). **train 앞 1,000장 / test 앞 200장(검증용)**만 사용 |
| 전처리 | `ViTImageProcessor`: 32×32 → **224×224** resize, ÷255, 정규화 (mean 0.5, std 0.5 → 값 범위 −1~1), **채널 우선 (3, 224, 224)** |
| 입력 → 출력 | `{"pixel_values": (B, 3, 224, 224)}` → logits `(B, 10)` (softmax 전 값) |
| 모델 | `TFViTForImageClassification.from_pretrained("google/vit-base-patch16-224-in21k", num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False)` |
| 손실 | `SparseCategoricalCrossentropy(from_logits=True)` (출력이 logits이므로 `from_logits=True` 필수) |
| 옵티마이저 | `Adam(learning_rate=5e-5)` (사전학습 가중치를 조금만 바꾸려고 작은 lr) |
| 지표 | `accuracy` |
| 학습 | `epochs=3`, `batch_size=16` (1,000 / 16 → epoch당 63 step), `shuffle(seed=42)` |
| 환경 | `tensorflow==2.21.0`, `tf-keras==2.21.0`, `transformers==4.57.1`, `datasets>=4.0,<5.0`, GPU 권장, `TF_USE_LEGACY_KERAS=1` |
| 파라미터 | 약 8,580만 (ViT-Base 백본 약 85.8M + 새 헤드 7,690). 계산값, `model.summary()`로 확인 |

**흐름 (노트북 그대로)**

```text
CIFAR-10 image (32×32)
→ Resize / ViT preprocessing (224×224, 정규화)
→ Pretrained ViT-Base / Patch16 / 224 (ImageNet-21K)
→ 10-class classification head (새로 초기화)
→ Fine-tuning (3 epochs, lr 5e-5)
```

**ViT 이론 요약 (18강)**

```text
1. 224×224 이미지를 16×16 패치로 자름 → (224/16)² = 14 × 14 = 196개 패치
2. 각 패치(16·16·3 = 768값)를 펼쳐 선형 투영 → 768차원 벡터 (실제 구현은 Conv2D(768, kernel 16, stride 16))
3. 맨 앞에 학습 가능한 [CLS] 토큰 추가 → 197개 토큰
4. 학습형 위치 임베딩 (197 × 768) 더하기
5. Transformer Encoder 12층 (head 12, hidden 768, MLP 3072, Pre-LN, GELU)
6. 마지막 층의 [CLS] 출력 → LayerNorm → Linear(768 → 클래스 수)
```

- ViT는 CNN의 locality, translation equivariance 같은 inductive bias가 약해서 **대규모 사전학습**이 있어야 CNN보다 좋아집니다. 그래서 작은 데이터(CIFAR 1,000장)에서는 처음부터 학습하지 않고 사전학습 모델을 fine-tuning합니다.
- 전역 self-attention이라 첫 층부터 모든 패치를 서로 봅니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-23. [ViT 전이학습] 원본 vs fixed_v2 차이 (무엇을 고쳤나)

**검색 키워드:** fixed_v2, ViT 노트북 수정, 원본 오류, safetensors 오류, Keras 3 오류, ignore_mismatched_sizes 추가, tf-keras

| 부분 | 원본 `L19_02_..._Learning.ipynb` | 최종 `..._fixed_v2.ipynb` | 고친 이유 |
|---|---|---|---|
| 설치 | `!pip install -q transformers datasets` + `!pip install -U datasets fsspec` (버전 미고정) | `%pip install -q "tensorflow==2.21.0" "tf-keras==2.21.0" "transformers==4.57.1" "datasets>=4.0,<5.0" "fsspec"` | 최신 transformers(5.x)는 TensorFlow 모델(`TFViT...`)을 지원하지 않음. TF용 ViT가 있는 4.57.1로 고정, Keras 2 호환 패키지 `tf-keras` 설치 |
| Keras 버전 | 설정 없음 → TF 2.16+의 Keras 3로 실행 → "Keras 3 is not yet supported in Transformers" 오류 | `os.environ["TF_USE_LEGACY_KERAS"] = "1"`을 **tensorflow import 전에** 설정 | Transformers 4.x TF 모델은 legacy Keras 2(`tf_keras`)가 필요 |
| 체크포인트 | 문자열을 두 번 직접 씀 | `checkpoint = "google/vit-base-patch16-224-in21k"` 변수 하나로 | 바꿀 때 실수 방지 |
| 라벨 | 파이썬 리스트 `[x["label"] for x in data]` | `np.asarray(..., dtype=np.int32)` | dtype 명확화 |
| tf.data | `.batch(16)`만 | `.shuffle(len(labels), seed=42).batch(16).prefetch(tf.data.AUTOTUNE)` | 학습 데이터 섞기, 입력 파이프라인 속도 |
| 모델 로드 | `from_pretrained(..., num_labels=10)` | `num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False` 추가 | 헤드 크기가 다르면 새로 초기화하도록 명시. safetensors(PyTorch 가중치) → TF 변환 오류를 피하려고 `tf_model.h5`를 직접 사용 |
| 안내 출력 | 없음 | TF 버전, deprecation 경고 무시 안내 print | 경고 메시지를 오류로 오해하지 않도록 |
| 확인할 내용 | 4개 | 6개 (`ignore_mismatched_sizes`, `use_safetensors` 설명 추가) | |

> 학습 하이퍼파라미터(1,000/200장, batch 16, lr 5e-5, 3 epochs, `from_logits=True`)는 두 버전이 같습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-24. [ViT 전이학습] shape 추적표 (ViT-Base/16, CIFAR-10 head)

**검색 키워드:** ViT shape, 197 tokens, 196 patches, 768, ViT 파라미터 수

| 단계 | shape | 설명 |
|---|---|---|
| CIFAR 원본 | `(32, 32, 3)` uint8 | PIL 이미지 |
| processor 출력 | `(1, 3, 224, 224)` float32 | resize + 정규화 + 채널 우선 |
| tf.data 배치 입력 | `{"pixel_values": (16, 3, 224, 224)}` | 마지막 배치는 1,000 = 62×16 + 8 → 8장 |
| 내부 NCHW → NHWC | `(16, 224, 224, 3)` | TF 모델 내부에서 transpose |
| 패치 투영 Conv2D(768, 16, stride 16) | `(16, 14, 14, 768)` → `(16, 196, 768)` | 패치 196개 |
| [CLS] 추가 | `(16, 197, 768)` | |
| 위치 임베딩 더하기 | `(16, 197, 768)` | 위치 표 (197, 768) |
| Encoder × 12 | `(16, 197, 768)` | head 12 × 64 = 768, MLP 3072 |
| attention score (층마다) | `(16, 12, 197, 197)` | |
| 최종 LayerNorm → [CLS] 위치 | `(16, 768)` | `sequence_output[:, 0, :]` |
| classifier Dense(10) | `(16, 10)` logits | 768·10 + 10 = **7,690** 파라미터 |

| 부분 | 파라미터 (계산값) |
|---|---|
| 패치 투영 (16·16·3·768 + 768) | 590,592 |
| [CLS] + 위치 임베딩 (768 + 197·768) | 152,064 |
| Encoder 층 하나 (attention 2,362,368 + MLP 4,722,432 + LN 3,072) | 7,087,872 |
| Encoder 12층 | 85,054,464 |
| 최종 LayerNorm | 1,536 |
| **백본 합계** | **85,798,656** |
| 새 헤드 `classifier` | 7,690 |
| **전체** | **약 85,806,346** |

> 노트북에 `summary()` 출력이 없어 공식으로 계산한 값입니다 (pooler 층 없는 `TFViTForImageClassification` 기준). 실행해서 `model.summary()`로 확인하세요.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-25. [ViT 전이학습] 결과 수치 (ViT)

**검색 키워드:** ViT 결과, ViT 정확도, CIFAR-10 ViT accuracy

| 출처 | 내용 |
|---|---|
| 노트북 (원본, fixed_v2) | 실행 출력 없음 |
| Lab4 PDF 11쪽 | 목표와 설정만 있음 (결과 수치 없음) |

> 수치를 지어내지 않았습니다. 노트북 "확인할 내용 6"대로 **작은 subset(1,000장, 3 epoch)이라 높은 CIFAR-10 성능을 목표로 하는 실험이 아닙니다.** 실행 후 Train/Val accuracy가 epoch마다 오르면 정상입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-26. [IK Transformer] 실습 소개와 자료 출처 (Transformer Encoder로 역기구학 (L19_03, IK))

> 수업 노트북 `L19_03_Transformer_Encoder_IK.ipynb` (Lab 4-3)와 실습 PDF `Lecture19_Lab4_Transformer.pdf` 12~18쪽(Transformer Encoder – Inverse Kinematics)을 정리했습니다.
> 노트북 원본에는 실행 출력이 없습니다. 결과 수치는 **Lab4 PDF 18쪽(Experimental Results)** 값입니다. 데이터 관련 수치(행 수, 분할 크기, 평균 예측 baseline)는 수업 GitHub의 `data/datasetIRB2400.csv`로 직접 계산해 확인했습니다.
> Keras 코드는 이 환경에 TensorFlow가 없어 **문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.

**검색 키워드:** 역기구학, inverse kinematics, IK, IRB2400, datasetIRB2400.csv, ABB IRB 2400, 로봇 관절각, joint angle, pose sequence, end-effector, Transformer Encoder 회귀, many-to-one, sinusoidal positional encoding, Dense projection, create_sequences, sliding window, TIME_STEPS 30, last token, Lambda x[:, -1, :], chronological split, StandardScaler, inverse_transform, 관절별 MAE

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-27. [IK Transformer] 한눈에 보기 (Transformer Encoder IK overview)

**검색 키워드:** IK 개요, 입력 30×6, 출력 6, 관절각 예측 요약

| 항목 | 내용 |
|---|---|
| 무엇을 | 끝단(end-effector) pose 30개 시퀀스를 보고 **마지막 시점의 관절각 6개**를 예측 (many-to-one 회귀) |
| 데이터 | `datasetIRB2400.csv` (ABB IRB 2400 로봇, **300,000행 × 18열**) |
| 입력 열 | `x, y, z` [mm], `yaw, pitch, roll` [rad] (6개) |
| 출력 열 | `q1_out ~ q6_out` [rad] (6개, 목표 pose에 대해 계산된 이상적인 관절각) |
| 분할 | 시간 순서 그대로 **Train 70% / Val 15% / Test 15%** (210,000 / 45,000 / 45,000행) |
| 스케일링 | `StandardScaler`를 X, Y 각각 **train에만 fit** |
| 윈도우 | `TIME_STEPS = 30`, stride 1, **분할마다 따로** 생성 → train 209,971 / val 44,971 / test 44,971개 |
| 입력 → 출력 | `(batch, 30, 6)` → Dense 투영 `(batch, 30, 64)` → +PE → Encoder × 2 `(batch, 30, 64)` → 마지막 토큰 `(batch, 64)` → Dense(64) → Dense(6) `(batch, 6)` |
| 모델 설정 | `EMBED_DIM = 64`, `NUM_HEADS = 4`, `FF_DIM = 128`, encoder 블록 2개, dropout 0.1 |
| 손실 | `mse` (표준화된 관절각 공간) |
| 옵티마이저 | `Adam(learning_rate=1e-4)` |
| 지표 | `mae` (학습 중), 테스트는 `inverse_transform` 후 **원래 단위(rad) MAE**, 관절별 MAE |
| 학습 | `epochs=100`, `batch_size=64`, `EarlyStopping(val_loss, patience=10, restore_best_weights=True)` |
| 파라미터 | **71,942** (계산값) |
| Lab4 PDF 결과 | Test MAE overall **1.2858** rad (q1 0.9980, q2 0.4124, q3 0.0696, q4 1.7595, q5 1.0357, q6 3.4395) |

**흐름 (노트북 정리, PDF 14, 17쪽)**

```text
Pose sequence (30 × 6)
→ Dense projection (6 → 64)
→ Sinusoidal positional encoding (파라미터 없음)
→ Transformer Encoder × 2 (heads 4, FFN 128)
→ Last token representation h₃₀⁽²⁾ ∈ ℝ⁶⁴
→ Dense(64, relu) → Dropout(0.1)
→ Joint angles ŷ₃₀ ∈ ℝ⁶ = [q1, q2, q3, q4, q5, q6]
```

**데이터 설명 (PDF 13쪽)**

| 열 | 의미 |
|---|---|
| `x, y, z` | 끝단 위치 [mm] (Denavit–Hartenberg 순기구학으로 계산한 ideal pose) |
| `yaw, pitch, roll` | 끝단 자세 [rad] |
| `q1_in ~ q6_in` | 실제 로봇에 입력된 조인트 각도 [rad], 범위 [−2π, 2π] (이 노트북에서는 **사용하지 않음**) |
| `q1_out ~ q6_out` | 목표 위치/자세에 대해 계산된 이상적인 조인트 각도 (역기구학 정답) |

| 관절 | 이름 | 역할 |
|---|---|---|
| q1 | Base Joint | 로봇을 좌우로 회전 |
| q2 | Shoulder Joint | 팔을 위/아래로 |
| q3 | Elbow Joint | 팔 길이를 앞뒤로 |
| q4 | Wrist Pitch | 손목을 위/아래로 꺾음 |
| q5 | Wrist Yaw | 손목을 좌우로 회전 |
| q6 | Wrist Roll | 손목 끝단을 축 방향으로 회전 |

> **중요 (노트북, PDF 14쪽):** 이 데이터는 **시계열이 아닙니다.** 연속된 행이 실제 로봇 궤적을 기록한 것이 아니고, 여기서는 **연속값 시퀀스를 Transformer Encoder에 넣는 연습**으로 사용합니다.
> 직접 확인한 사실: 같은 pose가 **20행씩 연속으로 반복**됩니다 (서로 다른 pose 15,000개 × 20행, 같은 블록 안에서는 `q_out`도 같고 `q_in`만 다름). 그래서 30행 윈도우에는 서로 다른 pose가 2~3개만 들어 있습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-28. [IK Transformer] shape 추적표 (Transformer IK)

**검색 키워드:** IK shape, IK summary, 71,942 파라미터

노트북에 `summary()` 출력이 저장되어 있지 않아 파라미터는 공식으로 계산한 값입니다.

| 층 | 입력 shape | 출력 shape | 파라미터 |
|---|---|---|---|
| `Input(shape=(30, 6))` | – | `(None, 30, 6)` | 0 |
| `Dense(64)` projection | `(None, 30, 6)` | `(None, 30, 64)` | 6·64 + 64 = 448 |
| `SinusoidalPositionalEncoding(30, 64)` | `(None, 30, 64)` | `(None, 30, 64)` | 0 |
| `TransformerEncoder` 1 | `(None, 30, 64)` | `(None, 30, 64)` | 33,472 |
| `TransformerEncoder` 2 | `(None, 30, 64)` | `(None, 30, 64)` | 33,472 |
| └ attention score | | `(None, 4, 30, 30)` | |
| `Lambda(x[:, -1, :])` | `(None, 30, 64)` | `(None, 64)` | 0 |
| `Dense(64, relu)` | `(None, 64)` | `(None, 64)` | 4,160 |
| `Dropout(0.1)` | `(None, 64)` | `(None, 64)` | 0 |
| `Dense(6)` | `(None, 64)` | `(None, 6)` | 390 |
| **합계** | | | **71,942** |

| 데이터 | shape |
|---|---|
| `X`, `Y` | `(300000, 6)`, `(300000, 6)` |
| raw 분할 | train 210,000 / val 45,000 / test 45,000 행 |
| 윈도우 후 train | `X_train (209971, 30, 6)`, `Y_train (209971, 6)` |
| 윈도우 후 val / test | `(44971, 30, 6)`, `(44971, 6)` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-29. [IK Transformer] 결과 수치 (Lab4 PDF 18쪽)

**검색 키워드:** IK 결과, 관절별 MAE 결과, overall 1.2858, overfitting

| Joint | Test MAE [rad] (PDF 18쪽) | 평균 예측 baseline MAE (계산값) |
|---|---|---|
| q1 | 0.9980 | 1.5580 |
| q2 | 0.4124 | 0.8998 |
| q3 | **0.0696** (가장 작음) | 0.5393 |
| q4 | 1.7595 (큼) | 1.7527 |
| q5 | 1.0357 | 1.0428 |
| q6 | **3.4395** (가장 큼) | 3.4253 |
| overall | **1.2858** | 1.5363 |

- **Training Behavior (PDF 18쪽):** Training loss는 계속 감소(약 0.76 → 0.57), Validation loss는 초기(epoch 4~5 부근, 약 0.64)에 최저 후 증가 → **overfitting**. 그래프 x축 0~15 (16 epoch에서 조기 종료, patience 10이므로 best는 epoch 6 부근).
- PDF는 q4, q6에 "Larger errors" 표시.
- **평균 예측 baseline (계산값):** train 관절각 평균을 모든 test 샘플의 예측으로 썼을 때의 MAE입니다 (같은 test 윈도우 타깃 44,971개, `datasetIRB2400.csv`로 직접 계산). 모델이 q1~q3는 크게 개선했지만 **q4, q5, q6는 평균 예측과 거의 같습니다.** 손목 관절(q4~q6)은 같은 pose에도 여러 해(±π 뒤집힘 등)가 가능하고 q6는 범위가 ±2π로 넓어 pose만으로 하나의 값을 맞히기 어렵다는 점이 원인으로 볼 수 있습니다.

> 출처: 모델 MAE와 학습곡선은 Lab4 PDF 18쪽. 노트북 원본에는 출력이 없습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-30. [시계열 Decoder] 실습 소개와 자료 출처 (Transformer Decoder 시계열 예측 ETTh1 (L19_04a Direct, L19_04b Residual))

**검색 키워드:** Decoder-only Transformer, 디코더, 시계열 예측, time series forecasting, ETTh1, OT, Oil Temperature, causal mask, 인과 마스크, use_causal_mask, teacher forcing, 티처 포싱, autoregressive, 자기회귀, look-back, lookback, horizon, CONTEXT_LEN, PRED_LEN, MODEL_LEN, 119, create_decoder_sequences, LearnedPositionalEmbedding, DecoderBlock, autoregressive_forecast_batch, autoregressive_residual_forecast_batch, Direct prediction, Residual prediction, 잔차 예측, last-value baseline, exposure bias, drift, chronological split, 시간 순서 분할

이 장은 Lab4(Lecture 19) 실습 노트북 두 개를 다룹니다.

| 노트북 | 무엇을 예측하나 | 학습 target | 최종 예측 |
|---|---|---|---|
| `L19_04a_Transformer_Decoder_ETTh1_Direct.ipynb` | 미래 OT **값 자체** | `y` = x(t+1) … x(t+24) | 모델 출력 그대로 |
| `L19_04b_Transformer_Decoder_ETTh1_Residual.ipynb` | 마지막 관측값에서의 **변화량** | `y_res` = x(t+k) − x(t) | x(t) + 모델 출력 |

두 노트북은 **모델 구조가 완전히 같고** target 표현과 추론 함수만 다릅니다. 차이는 [7-5](#12-33-시계열-decoder-direct와-residual-차이-나란히-보기-l19_04a-vs-l19_04b-side-by-side)에 표로 정리했습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-31. [시계열 Decoder] 한눈에 보기 (Decoder-only Transformer, ETTh1 OT 예측)

| 항목 | 내용 |
|---|---|
| 목적 | Decoder-only Transformer의 **causal self-attention**으로 ETTh1의 `OT`(변압기 오일 온도)를 **자기회귀(autoregressive)** 방식으로 24시간 앞까지 예측 |
| 데이터 | ETTh1.csv, 17,420행 × 8열 (`date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`), 1시간 간격, 결측치 0 |
| 입력 변수 | `OT` 하나 (Univariate) |
| 분할 | **Chronological split** (시간 순서 유지): train 앞 70% (12,194행), val 다음 15% (2,613행), test 마지막 15% (2,613행) |
| 스케일링 | `StandardScaler`를 **train 구간에만 fit**, val/test는 transform만 |
| Look-back (과거 길이) | `CONTEXT_LEN = 96` (4일) |
| Horizon (예측 길이) | `PRED_LEN = 24` (1일) |
| 모델 입력 길이 | `MODEL_LEN = CONTEXT_LEN + PRED_LEN − 1 = 119` (과거 96 + 정답 미래의 앞 23개, teacher forcing) |
| 입력 → 출력 shape | `(B, 119, 1)` → backbone `(B, 119, 1)` → 마지막 24개만 잘라 `(B, 24, 1)` |
| 모델 | Dense(1→64) 투영 → Learned Positional Embedding(119) → DecoderBlock × 2 (heads 4, key_dim 16, FFN 128, dropout 0.1, `use_causal_mask=True`) → Dense(1) → Lambda(마지막 24개) |
| 손실, 지표 | `loss='mse'`, `metrics=['mae']`, Adam(lr=1e-4) |
| 학습 | epochs 100, batch 64, `shuffle=False`, EarlyStopping(val_loss, patience 10, restore_best_weights) |
| 평가 | 테스트에서 **자기회귀 24 step 생성** 후 Normalized MSE/MAE, 원래 단위 MSE(°C²)/MAE(°C), **Last-Value baseline**과 비교 |
| 윈도우 수 | train 12,075 / val 2,494 / test 2,494 (각 split 안에서 따로 만듦) |

**전체 흐름**

```text
ETTh1.csv ─ OT 열만 ─► (17420, 1)
   │ chronological split 70 / 15 / 15
   ▼
StandardScaler (train에만 fit)
   │
   ▼  create_decoder_sequences(values, 96, 24)
X: (N, 119, 1) = [x(t−95) … x(t), x(t+1) … x(t+23)]     ← 과거 96 + 정답 미래 앞 23개
Y: (N,  24, 1) = [x(t+1) … x(t+24)]                      ← 한 칸 뒤로 밀린 정답
   │  (Residual 노트북은 Y − x(t) 를 target으로)
   ▼
Dense(64) → +Position → DecoderBlock(causal) × 2 → Dense(1) → 마지막 24 step
   │
   ▼  학습: teacher forcing (24 위치를 한 번에 병렬 학습)
   ▼  추론: 예측값을 다음 입력 칸에 넣으며 24번 반복 (autoregressive)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-32. [시계열 Decoder] Direct vs Residual (r(t+k) = x(t+k) − x(t))

- **Direct**: 모델이 미래값 x(t+k) 자체를 출력합니다.
- **Residual**: 모델이 마지막 관측값 x(t)에서의 **변화량** r(t+k) = x(t+k) − x(t)를 출력하고, 최종 예측은 x̂(t+k) = x(t) + r̂(t+k)입니다.
- Residual의 장점: 출력이 0이면 예측 = 마지막 값(Last-Value baseline)이 됩니다. 즉 강한 baseline에서 출발해 **보정량만 학습**하므로 학습 범위가 작고(train에서 |direct target| 평균 0.78 vs |residual target| 평균 0.26, 표준화 단위, 직접 계산), 자기회귀 drift가 줄어듭니다.
- 교안 결과(아래 12-35): Direct MAE 5.93°C → Residual MAE 2.13°C.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-33. [시계열 Decoder] Direct와 Residual 차이 나란히 보기 (L19_04a vs L19_04b side-by-side)

| 항목 | L19_04a Direct | L19_04b Residual |
|---|---|---|
| 시드 | `keras.utils.set_random_seed(42)` + GPU memory growth + 버전 출력 | `np.random.seed(42)`, `tf.random.set_seed(42)` |
| 데이터, 분할, 스케일링 | 같음 | 같음 |
| `create_decoder_sequences` | 같음 | 같음 (주석만 추가) |
| 학습 target | `y_train` (절대값) | `y_train_res = y_train − X_train[:, 95:96, :]` |
| `DecoderBlock.call` | `call(self, inputs, training=None)`, 하위 레이어에 `training` 전달 | `call(self, inputs)`, training 인자 없음 |
| 출력 Dense 이름 | `prediction_layer` → `all_predictions` | `residual_layer` → `all_residuals` |
| 모델 이름 | `decoder_only_backbone`, `decoder_only_forecaster` | `residual_decoder_backbone`, `residual_decoder_forecaster` |
| 파라미터 수 | 74,753 | 74,753 (구조 동일) |
| fit | `model.fit(X_train, y_train, validation_data=(X_val, y_val))` | `model.fit(X_train, y_train_res, validation_data=(X_val, y_val_res))` |
| 학습 곡선 y축 | `MSE` | `Residual MSE` |
| 추론 함수 | `autoregressive_forecast_batch(past_batch)`: **`@tf.function`**, `tf.concat`으로 버퍼 갱신, 반환 `(B, 24, 1)` | `autoregressive_residual_forecast_batch(backbone, past_batch, 96, 24)`: **NumPy**, 직접 대입으로 버퍼 갱신, 반환 `(B, 24)` |
| 추론 한 step | `next_value = outputs[:, pos:pos+1, :]` | `next_value = baseline + outputs[:, pos, 0]` (baseline = x(t) 고정) |
| 버퍼에 넣는 값 | 예측한 절대값 | **복원한 절대값** (residual 아님) |
| EVAL_BATCH_SIZE | 512 | 256 |
| 시간 측정 | `time.perf_counter()`로 출력 | 없음 |
| 추가 셀 | 없음 | "Direct prediction과 비교" (04a 값 하드코딩) |
| 그래프 제목 | `Autoregressive Forecast Example` | `Autoregressive Residual Forecast` |
| 교안 결과 MAE(°C) | 5.9306 | 2.1297 |

**핵심 차이 코드만 모아 보기**

```python
# ===== Direct (L19_04a) =====
# 학습
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
# 추론 한 step
next_value = outputs[:, output_position:output_position + 1, :]     # 모델 출력 = 미래값

# ===== Residual (L19_04b) =====
# target 만들기
train_base = X_train[:, CONTEXT_LEN - 1:CONTEXT_LEN, :]             # x(t), (N, 1, 1)
y_train_res = y_train - train_base                                  # r = x(t+k) − x(t)
# 학습
history = model.fit(X_train, y_train_res, validation_data=(X_val, y_val_res),
                    epochs=100, batch_size=64, shuffle=False, callbacks=[early_stopping])
# 추론 한 step
baseline = past_batch[:, -1, 0]                                     # x(t), 24 step 동안 고정
next_value = baseline + outputs[:, output_position, 0]              # 모델 출력 = 변화량 → 절대값으로 복원
```

**주의:** Residual에서 baseline은 "직전 step의 예측값"이 아니라 **항상 마지막 관측값 x(t)** 입니다. 학습 target이 r(t+k) = x(t+k) − x(t)로, k에 상관없이 같은 x(t)를 뺐기 때문입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-34. [시계열 Decoder] shape 추적표와 파라미터 수 (decoder-only, model.summary)

노트북에 `model.summary()` 출력이 저장되어 있지 않아 파라미터 수는 레이어 공식으로 **직접 계산**한 값입니다. (Dense: 입력×출력 + 출력, MHA: Q/K/V 각 64×64+64, 출력 64×64+64, LayerNorm: 2×64)

| 단계 | 레이어 | 입력 shape | 출력 shape | 파라미터 |
|---|---|---|---|---|
| 입력 | `keras.Input(shape=(119, 1))` | – | (B, 119, 1) | 0 |
| 투영 | `Dense(64)` | (B, 119, 1) | (B, 119, 64) | 1×64+64 = 128 |
| 위치 | `LearnedPositionalEmbedding(119, 64)` | (B, 119, 64) | (B, 119, 64) | 119×64 = 7,616 |
| 블록 1 | `DecoderBlock` (MHA causal + FFN) | (B, 119, 64) | (B, 119, 64) | 33,472 |
| 블록 2 | `DecoderBlock` | (B, 119, 64) | (B, 119, 64) | 33,472 |
| 출력 | `Dense(1)` | (B, 119, 64) | (B, 119, 1) | 64+1 = 65 |
| 자르기 | `Lambda(x[:, -24:, :])` | (B, 119, 1) | (B, 24, 1) | 0 |
| **합계** | | | | **74,753** |

DecoderBlock 안쪽:

| 하위 레이어 | 출력 shape | 파라미터 |
|---|---|---|
| MultiHeadAttention (4 heads, key_dim 16) | (B, 119, 64), score (B, 4, 119, 119) | Q 4,160 + K 4,160 + V 4,160 + O 4,160 = 16,640 |
| Dropout + Add + LayerNorm | (B, 119, 64) | 128 |
| Dense(128, relu) | (B, 119, 128) | 64×128+128 = 8,320 |
| Dense(64) | (B, 119, 64) | 128×64+64 = 8,256 |
| Dropout + Add + LayerNorm | (B, 119, 64) | 128 |

데이터 shape:

| 변수 | shape |
|---|---|
| `ot` | (17420, 1) |
| `train_raw` / `val_raw` / `test_raw` | (12194, 1) / (2613, 1) / (2613, 1) |
| `X_train`, `y_train` | (12075, 119, 1), (12075, 24, 1) |
| `X_val`, `y_val` | (2494, 119, 1), (2494, 24, 1) |
| `X_test`, `y_test` | (2494, 119, 1), (2494, 24, 1) |
| `y_train_res` (04b) | (12075, 24, 1) |
| 추론 `buffer` | (B, 119, 1) |
| `y_pred_ar` | (2494, 24) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-35. [시계열 Decoder] 노트북/교안 결과 수치 (Direct vs Residual vs Last-Value)

노트북 파일에는 실행 출력이 저장되어 있지 않습니다. 아래는 **Lab4 교안 슬라이드(Experimental Results)** 와 **노트북 코드에 하드코딩된 값**, 그리고 Last-Value baseline을 수업 데이터로 **직접 계산**한 값입니다.

**교안 Lab4 "Experimental Results" (test set)**

| 지표 | Direct (L19_04a) | Residual (L19_04b) | Last-Value baseline (직접 계산) |
|---|---|---|---|
| Normalized MSE | 0.6421 | 0.1070 | 0.0573 |
| Normalized MAE | 0.7104 | 0.2551 | 0.1748 |
| MSE (°C²) | 44.7506 | 7.4608 | 3.9941 |
| MAE (°C) | 5.9306 | 2.1297 | 1.4597 |

- Last-Value baseline 값은 L19_05 교안 표의 "Last Value Base"(0.0573 / 0.1748 / 3.9941 / 1.4597)와 정확히 같습니다(같은 test 윈도우).
- **노트북 L19_04b 셀 "Direct prediction과 비교"에 적힌 04a 값은 `previous_direct_mse = 14.2468`, `previous_direct_mae = 3.1329`** 로 교안 슬라이드(44.7506 / 5.9306)와 다릅니다. 실행마다 결과가 다를 수 있다는 뜻이므로, 시험에서는 **직접 실행한 값**을 쓰세요.
- 해석: Residual이 Direct보다 훨씬 좋지만(MAE 5.93 → 2.13), 두 Transformer 모두 **Last-Value baseline(1.46°C)을 이기지 못합니다.** 교안 결론 "Last Value remains a strong baseline".

**Last-Value baseline의 horizon별 MAE(°C) (직접 계산)**: 1시간 뒤 0.446 → 6시간 뒤 1.247 → 12시간 뒤 1.662 → 24시간 뒤 1.715. 먼 미래일수록 오차가 커집니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-36. [시계열 Enc-Dec] 실습 소개와 자료 출처 (Transformer Encoder-Decoder 시계열 예측 (L19_05))

**검색 키워드:** Encoder-Decoder Transformer, 인코더 디코더, cross-attention, 교차 어텐션, auxiliary variables, 보조 변수, context, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT, ETTh1, causal self-attention, use_causal_mask, teacher forcing, residual prediction, 잔차 예측, autoregressive, 자기회귀, create_sequences, EncoderBlock, DecoderBlock, encoder_model, decoder_model, encoded_context, look-back, horizon, CONTEXT_LEN, DECODER_LEN, chronological split, last-value baseline

노트북: `L19_05_Transformer_Encoder_Decoder_ETTh1.ipynb` (Lab 4-5: Auxiliary Context + Residual Prediction)

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-37. [시계열 Enc-Dec] 한눈에 보기 (Encoder-Decoder, 보조변수 context + OT residual 자기회귀)

| 항목 | 내용 |
|---|---|
| 목적 | 보조변수 6개를 **Encoder**가 context로 만들고, **Decoder**가 과거 OT를 causal self-attention으로 보고 **cross-attention**으로 context를 참조해 미래 OT 24개를 residual 자기회귀로 예측 |
| 데이터 | ETTh1.csv (17,420행). `aux_columns = [HUFL, HULL, MUFL, MULL, LUFL, LULL]`, `target_column = 'OT'` |
| 분할 | Chronological split 70 / 15 / 15 (train 12,194 / val 2,613 / test 2,613행) |
| 스케일링 | `ot_scaler`(OT 1열), `aux_scaler`(보조 6열) **각각 train에만 fit** |
| Look-back / Horizon | `CONTEXT_LEN = 96`, `PRED_LEN = 24`, `DECODER_LEN = 96 + 24 − 1 = 119` |
| Encoder 입력 | `(B, 96, 6)`: 과거 96 step 보조변수 **만** (미래 보조변수는 안 씀) |
| Decoder 입력 | `(B, 119, 1)`: 과거 OT 96 + teacher forcing용 미래 OT 앞 23 |
| 출력 | `(B, 24, 1)`: residual r(t+k) = x(t+k) − x(t) |
| 모델 | Encoder: Dense(6→64) → Learned PE(96) → EncoderBlock × 2 / Decoder: Dense(1→64) → Learned PE(119) → DecoderBlock(causal self-attn + cross-attn + FFN) × 2 → Dense(1) → Lambda(마지막 24) |
| 하이퍼파라미터 | EMBED_DIM 64, NUM_HEADS 4 (key_dim 16), FF_DIM 128, DROPOUT 0.1 |
| 손실, 지표 | MSE, MAE, Adam(lr=1e-4) |
| 학습 | epochs 100, batch 64, `shuffle=False`, EarlyStopping(val_loss, patience 10, restore_best_weights) |
| 추론 | `encoder_model`로 context를 **한 번만** 계산, `decoder_model`을 24번 반복 실행 (`@tf.function`) |
| 평가 | Normalized MSE/MAE, MSE(°C²), MAE(°C), Last-Value baseline, Decoder-only residual(7장)과 비교 |
| 파라미터 수 | 181,825 (직접 계산, 12-38) |

**구조 그림 (교안 "Training with Teacher Forcing")**

```text
보조변수 c(t−95) … c(t)  (96 × 6)                   OT x(t−95) … x(t), x(t+1) … x(t+23)  (119 × 1)
        │                                                     │
   Dense(64) + PE(96)                                   Dense(64) + PE(119)
        │                                                     │
 ┌─ EncoderBlock (self-attn, 마스크 없음) ┐          ┌─ DecoderBlock ───────────────────────┐
 │  EncoderBlock                          │          │  1) causal self-attention (OT 과거)  │
 └────────────────────────────────────────┘          │  2) cross-attention  Q=decoder,      │
        │ encoder_outputs (96 × 64) ── K, V ───────► │                      K=V=encoder     │
        │                                            │  3) FFN                              │
        └──────────────── K, V ─────────────────────►│  DecoderBlock (같은 구조)            │
                                                     └──────────────────────────────────────┘
                                                                      │
                                                          Dense(1) → 마지막 24 → r̂(t+1) … r̂(t+24)
                                                          최종 x̂(t+k) = x(t) + r̂(t+k)
```

**세 가지 attention 구분**

| attention | 위치 | Query | Key / Value | 마스크 | 역할 |
|---|---|---|---|---|---|
| Encoder self-attention | EncoderBlock | 보조변수 시점 | 보조변수 시점 | 없음 (양방향) | 과거 96시간 보조변수끼리 관계 |
| Decoder causal self-attention | DecoderBlock 1단계 | OT 시점 | OT 시점 | `use_causal_mask=True` | 자기 이전 OT만 봄 (미래 누수 방지) |
| Cross-attention | DecoderBlock 2단계 | **Decoder** 상태 x | **Encoder 출력** | 없음 | OT 예측에 필요한 보조변수 정보를 가져옴. Encoder와 Decoder를 **연결** |

- Encoder는 과거 보조변수만 보므로 양방향 attention이어도 미래 누수가 없습니다.
- Cross-attention의 출력 길이는 **query 길이(119)** 를 따르고, 가중치 shape은 `(B, heads, 119, 96)`입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-38. [시계열 Enc-Dec] shape 추적표와 파라미터 수 (Encoder-Decoder)

노트북에 `model.summary()` 출력이 저장되어 있지 않아 파라미터 수는 **직접 계산**한 값입니다.

| 경로 | 레이어 | 입력 shape | 출력 shape | 파라미터 |
|---|---|---|---|---|
| Encoder | `encoder_inputs` | – | (B, 96, 6) | 0 |
| Encoder | `Dense(64)` (encoder_projection) | (B, 96, 6) | (B, 96, 64) | 6×64+64 = 448 |
| Encoder | `LearnedPositionalEmbedding(96, 64)` | (B, 96, 64) | (B, 96, 64) | 96×64 = 6,144 |
| Encoder | `EncoderBlock` × 2 | (B, 96, 64) | (B, 96, 64) | 33,472 × 2 = 66,944 |
| Decoder | `decoder_inputs` | – | (B, 119, 1) | 0 |
| Decoder | `Dense(64)` (decoder_projection) | (B, 119, 1) | (B, 119, 64) | 128 |
| Decoder | `LearnedPositionalEmbedding(119, 64)` | (B, 119, 64) | (B, 119, 64) | 7,616 |
| Decoder | `DecoderBlock` × 2 | (B, 119, 64) + (B, 96, 64) | (B, 119, 64) | 50,240 × 2 = 100,480 |
| Head | `Dense(1)` (residual_head) | (B, 119, 64) | (B, 119, 1) | 65 |
| Head | `Lambda` | (B, 119, 1) | (B, 24, 1) | 0 |
| **합계** | | | | **181,825** |

DecoderBlock 내부:

| 하위 레이어 | Q / K,V shape | 출력 shape | attention 가중치 shape | 파라미터 |
|---|---|---|---|---|
| self_attention (causal) | (B,119,64) / (B,119,64) | (B, 119, 64) | (B, 4, 119, 119) | 16,640 |
| norm1 | | (B, 119, 64) | | 128 |
| cross_attention | (B,119,64) / (B,96,64) | (B, 119, 64) | (B, 4, 119, 96) | 16,640 |
| norm2 | | (B, 119, 64) | | 128 |
| dense1 (128, relu) | | (B, 119, 128) | | 8,320 |
| dense2 (64) | | (B, 119, 64) | | 8,256 |
| norm3 | | (B, 119, 64) | | 128 |

데이터:

| 변수 | shape |
|---|---|
| `ot`, `aux` | (17420, 1), (17420, 6) |
| `X_enc_train`, `X_dec_train`, `y_train`, `y_train_res` | (12075, 96, 6), (12075, 119, 1), (12075, 24, 1), (12075, 24, 1) |
| `X_enc_val` / `X_enc_test` | (2494, 96, 6) |
| `X_dec_val` / `X_dec_test` | (2494, 119, 1) |
| `encoder_model` 출력 | (B, 96, 64) |
| `decoder_model` 입력 / 출력 | [(B,119,1), (B,96,64)] / (B, 119, 1) |
| `y_pred` | (2494, 24) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-39. [시계열 Enc-Dec] 노트북/교안 결과 수치 (Enc-Dec vs Dec-only vs Last Value)

노트북 파일에는 실행 출력이 저장되어 있지 않습니다. 아래는 **Lab4 교안 슬라이드 33 "Experimental Results"** 값입니다. Dec Residual 값은 노트북 셀 "Decoder-only Residual과 비교"에도 같은 숫자(0.1070 / 0.2551 / 7.4608 / 2.1297)로 하드코딩되어 있습니다. Last Value 값은 수업 데이터로 직접 계산해도 똑같이 나옵니다.

| Metric | Enc-Dec Residual (L19_05) | Dec Residual (L19_04b) | Last Value Base |
|---|---|---|---|
| Normalized MSE | 0.0767 | 0.1070 | 0.0573 |
| Normalized MAE | 0.2013 | 0.2551 | 0.1748 |
| MSE (°C²) | 5.3428 | 7.4608 | 3.9941 |
| MAE (°C) | 1.6802 | 2.1297 | 1.4597 |

- 보조변수 context를 넣으니 Decoder-only보다 좋아졌습니다(MAE 2.13 → 1.68°C).
- 그래도 Last-Value baseline(1.46°C)보다는 나쁩니다. "더 복잡한 모델이 항상 simple baseline보다 좋은 것은 아니다"(노트북 핵심 정리).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-40. [시계열 Patch] 실습 소개와 자료 출처 (Patch Transformer 시계열 (L19_FS_01 단변량, FS_02 다변량 Channel Independence, FS_03 RevIN))

**검색 키워드:** Patch Transformer, PatchTST, 패치, patching, patch token, PATCH_LEN, STRIDE, N_PATCHES, 11 patches, overlapping patches, create_patches, create_multivariate_patches, Channel Independence, Channel-Independent, CI, 채널 독립, to_channel_independent_inputs, shared Transformer, RevIN, Reversible Instance Normalization, 가역 인스턴스 정규화, apply_revin, report_scaler, instance normalization, distribution shift, direct multi-horizon, residual forecast, Flatten head, ETTh1, OT, look-back 96, horizon 24, chronological split, last-value baseline, Further Studies

Lab4 PDF "Further Studies: Patch-based Time-Series Transformer" 슬라이드의 노트북 3개입니다.

| 노트북 | 입력 | 핵심 추가 요소 | 정규화 | 평가 |
|---|---|---|---|---|
| `L19_FS_01_Univariate_Patch_Transformer_ETTh1.ipynb` | OT 1채널 | **Patching** (16 / 8 → 11 token) | Global StandardScaler | OT |
| `L19_FS_02_Multivariate_CI_Patch_Transformer_ETTh1.ipynb` | 7채널 | + **Channel Independence** (채널을 배치로 펼쳐 shared 모델) | Global StandardScaler (7열) | OT만 |
| `L19_FS_03_Multivariate_CI_Patch_Transformer_RevIN_ETTh1.ipynb` | 7채널 | + **RevIN** (윈도우별, 채널별 mean/std) | 윈도우별 정규화 (global scaler는 보고용) | OT만 |

7, 8장과 가장 큰 차이: 이 장의 모델은 **Transformer Encoder + Flatten + Dense(24)로 24개를 한 번에 출력**합니다(direct multi-horizon). 자기회귀 반복이 없으므로 **exposure bias가 없고**, causal mask도 쓰지 않습니다(입력이 과거뿐이라 미래 누수가 없음).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-41. [시계열 Patch] 한눈에 보기 (Patch Transformer 3종 공통 설정)

| 항목 | 내용 |
|---|---|
| 데이터 | ETTh1.csv, 17,420행. FS1: `OT`, FS2/FS3: `CHANNELS = ['HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']` |
| 분할 | Chronological split 70 / 15 / 15 (train 12,194, val 2,613, test 2,613행) |
| Look-back / Horizon | `LOOKBACK = 96`, `PRED_LEN = 24` |
| 윈도우 | split 안에서 따로, stride 1 → train 12,075 / val 2,494 / test 2,494개 |
| Patch | `PATCH_LEN = 16`, `STRIDE = 8`, `N_PATCHES = (96 − 16) // 8 + 1 = 11` (겹치는 patch) |
| 모델 입력 | `(B, 11, 16)`: patch 11개, patch 하나 = 16 step 값 |
| 모델 | Dense(16→64) patch projection → Learned PE(11) → TransformerEncoder × 2 (heads 4, key_dim 16, FFN 128, dropout 0.1) → Flatten(704) → Dense(24) |
| 출력 | `(B, 24)`: 24 step **residual** (마지막 관측값 기준) 한 번에 |
| 손실, 지표 | MSE, MAE, Adam(lr=1e-4) |
| 학습 | epochs 100, `shuffle=False`, EarlyStopping(val_loss, patience 10, restore_best_weights). batch FS1 64, FS2/FS3 128 |
| 파라미터 | 85,656 (세 노트북 모두 같은 구조, 직접 계산) |
| 평가 | 예측 = 마지막 관측값 + residual → Normalized MSE/MAE, MSE(°C²), MAE(°C), Last-Value baseline 비교 |

**Patch layout (patch 시작 위치와 끝 위치, 0부터)**

```text
patch  0: [ 0, 15]      patch  6: [48, 63]
patch  1: [ 8, 23]      patch  7: [56, 71]
patch  2: [16, 31]      patch  8: [64, 79]
patch  3: [24, 39]      patch  9: [72, 87]
patch  4: [32, 47]      patch 10: [80, 95]
patch  5: [40, 55]
→ 11개, 이웃 patch끼리 8 step 겹침, 마지막 patch가 정확히 95에서 끝남
```

- 공식: **N_PATCHES = (LOOKBACK − PATCH_LEN) // STRIDE + 1**
- 일반 Transformer는 time step 1개 = token 1개(96 token). Patching은 16 step = token 1개로 묶어 **11 token**으로 줄입니다. attention 계산량은 token 수의 제곱에 비례하므로 96² = 9,216 → 11² = 121로 줄고, 각 token이 **지역적 시간 패턴(local temporal pattern)** 을 담습니다.

**전체 흐름**

```text
FS1: OT (17420,1) ─split/scale─► windows X (N,96,1), y_res (N,24,1)
     ─create_patches─► (N,11,16) ─Patch Transformer─► (N,24) residual ─+ x(t)─► 예측

FS2: 7채널 (17420,7) ─split/scale─► X (N,96,7), y_res (N,24,7)
     ─create_multivariate_patches─► (N,7,11,16)
     ─to_channel_independent_inputs─► X_ci (N·7,11,16), y_ci (N·7,24)
     ─shared Patch Transformer─► (N·7,24) ─reshape/transpose─► (N,24,7) ─+ x(t)─► OT 열만 평가

FS3: 7채널 raw ─windows─► X_raw (N,96,7) ─apply_revin (윈도우별 mean/std)─► X_norm, y_res_norm
     ─patch, CI─► 같은 모델 ─► (N,24,7) normalized residual ─+ baseline_norm, ×std + mean (RevIN⁻¹)─► 원래 단위
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-42. [시계열 Patch] FS1 / FS2 / FS3 차이 나란히 보기 (side-by-side)

| 항목 | FS1 Univariate | FS2 Multivariate CI | FS3 CI + RevIN |
|---|---|---|---|
| 입력 열 | `[['OT']]` | `CHANNELS` 7개 | `CHANNELS` 7개 |
| 모델 입력 정규화 | global `scaler` (train fit) | global `scaler` 7열 | **RevIN** (윈도우, 채널별) |
| global scaler 용도 | 입력 + 복원 | 입력 + OT 복원(`mean_`, `scale_`) | **보고용만** (`report_scaler`) |
| `create_windows` 반환 | X, Y, Y_res | X, Y, Y_res (채널별 baseline) | X, Y (raw). residual은 `apply_revin` 안에서 |
| patch 함수 | `create_patches` → (B, 11, 16) | `create_multivariate_patches` → (B, 7, 11, 16) | 같음 |
| CI 변환 | 없음 | `to_channel_independent_inputs` → (B·7, 11, 16), (B·7, 24) | 같음 |
| 모델 | 같은 구조 (85,656) | 같음 | 같음 |
| batch_size | 64 | 128 | 128 |
| 학습 샘플 수 | 12,075 | 84,525 | 84,525 |
| target | `y_train_res[..., 0]` (N, 24) | `y_train_ci` | `y_train_ci` (RevIN 공간 residual) |
| 예측 복원 | `X_test[:, -1, 0][:, None] + pred_res` → `scaler.inverse_transform` | reshape → transpose → `+ baseline` → `* ot_scale + ot_mean` | reshape → transpose → `+ baseline_norm` → `* test_std + test_mean` |
| 평가 | OT | OT만 (`OT_IDX = 6`) | OT만, 원래 단위로 먼저 계산 후 보고용 정규화 |
| 학습 곡선 y축 | Residual MSE | Residual MSE | RevIN-Normalized Residual MSE |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-43. [시계열 Patch] shape 추적표와 파라미터 수 (Patch Transformer)

노트북에 `model.summary()` 출력이 저장되어 있지 않아 파라미터 수는 **직접 계산**한 값입니다. 세 노트북 모두 같습니다.

| 레이어 | 입력 shape | 출력 shape | 파라미터 |
|---|---|---|---|
| `keras.Input(shape=(11, 16))` | – | (B, 11, 16) | 0 |
| `Dense(64)` patch projection | (B, 11, 16) | (B, 11, 64) | 16×64+64 = 1,088 |
| `LearnedPositionalEmbedding(11, 64)` | (B, 11, 64) | (B, 11, 64) | 11×64 = 704 |
| `TransformerEncoder` 1 | (B, 11, 64) | (B, 11, 64) | 33,472 |
| `TransformerEncoder` 2 | (B, 11, 64) | (B, 11, 64) | 33,472 |
| `Flatten` | (B, 11, 64) | (B, 704) | 0 |
| `Dense(24)` | (B, 704) | (B, 24) | 704×24+24 = 16,920 |
| **합계** | | | **85,656** |

데이터 shape (직접 실행으로 확인):

| 변수 | FS1 | FS2 | FS3 |
|---|---|---|---|
| 입력 배열 | `ot` (17420, 1) | `values` (17420, 7) | `values` (17420, 7) |
| `X_train` | (12075, 96, 1) | (12075, 96, 7) | (12075, 96, 7) (RevIN 후) |
| `y_train_res` | (12075, 24, 1) | (12075, 24, 7) | (12075, 24, 7) |
| `X_val`, `X_test` | (2494, 96, 1) | (2494, 96, 7) | (2494, 96, 7) |
| patch | `X_train_patch` (12075, 11, 16) | (12075, 7, 11, 16) | (12075, 7, 11, 16) |
| 모델 입력 (train) | (12075, 11, 16) | `X_train_ci` (84525, 11, 16) | (84525, 11, 16) |
| 모델 target (train) | (12075, 24) | `y_train_ci` (84525, 24) | (84525, 24) |
| val / test 모델 입력 | (2494, 11, 16) | (17458, 11, 16) | (17458, 11, 16) |
| RevIN `mean`, `std` | – | – | (B, 1, 7) |
| 최종 예측 | (2494, 24) | (2494, 24, 7) → OT (2494, 24) | (2494, 24, 7) → OT (2494, 24) |

PATCH_LEN, STRIDE에 따른 token 수와 파라미터 (직접 계산, LOOKBACK 96, EMBED_DIM 64, PRED_LEN 24):

| PATCH_LEN | STRIDE | N_PATCHES | Flatten 크기 | 출력 Dense 파라미터 | 총 파라미터 |
|---|---|---|---|---|---|
| 16 | 8 (노트북) | 11 | 704 | 16,920 | 85,656 |
| 16 | 16 (겹침 없음) | 6 | 384 | 9,240 | 77,656 |
| 16 | 4 | 21 | 1,344 | 32,280 | 101,656 |
| 8 | 4 | 23 | 1,472 | 35,352 | 104,344 |
| 8 | 8 | 12 | 768 | 18,456 | 86,744 |
| 12 | 6 | 15 | 960 | 23,064 | 91,800 |
| 24 | 12 | 7 | 448 | 10,776 | 79,768 |
| 32 | 16 | 5 | 320 | 7,704 | 77,080 |
| 48 | 24 | 3 | 192 | 4,632 | 74,904 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-44. [시계열 Patch] 노트북/교안 결과 수치 (FS1 / FS2 / FS3 / Last Value)

노트북 파일에는 실행 출력이 저장되어 있지 않습니다. FS1, FS2 값은 **FS2, FS3 노트북 비교 셀에 하드코딩된 값**입니다. FS3 값은 노트북에도 교안에도 적혀 있지 않습니다(직접 실행해야 함). Last Value는 수업 데이터로 **직접 계산**했습니다(같은 test 윈도우 2,494개, OT).

| Model | Norm MSE | Norm MAE | MSE (°C²) | MAE (°C) | 출처 |
|---|---|---|---|---|---|
| FS1: Univariate Patch | 0.0507 | 0.1654 | 3.5340 | 1.3808 | FS2, FS3 노트북 셀 |
| FS2: Multivariate Shared (CI) | 0.0543 | 0.1627 | 3.7878 | 1.3584 | FS3 노트북 셀 |
| FS3: Multivariate Shared + RevIN | (실행 값) | (실행 값) | (실행 값) | (실행 값) | – |
| Last-Value baseline | 0.0573 | 0.1748 | 3.9941 | 1.4597 | 직접 계산 |
| Seasonal Naive (24h 전) | 0.0757 | 0.2056 | 5.2795 | 1.7162 | 직접 계산 |

참고로 7, 8장 결과(교안): Decoder-only Direct MAE 5.9306, Decoder-only Residual 2.1297, Encoder-Decoder Residual 1.6802 (°C).

- **Patch Transformer(FS1, FS2)는 이 실습 시리즈에서 처음으로 Last-Value baseline을 이깁니다**(MAE 1.38, 1.36 < 1.46). 자기회귀 반복이 없어 오차가 누적되지 않는 direct multi-horizon 구조 + residual target + patch token의 효과입니다.
- FS2는 FS1보다 MAE는 조금 좋고(1.3584 < 1.3808) MSE는 조금 나쁩니다(3.7878 > 3.5340). 큰 오차가 몇 개 더 있다는 뜻입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-45. [I-JEPA] 실습 소개와 자료 출처 (자기지도학습 I-JEPA (L20))

> 수업 GitHub `labs/L20_IJEPA_SSL.ipynb` (Mini I-JEPA: Self-Supervised Representation Learning)를 정리했습니다.
> CIFAR-10 이미지를 4×4 patch 64개로 나누고, **보이는 patch(context)로 가려진 3×3 block(target)의 latent representation을 예측**하는 작은 I-JEPA를 직접 학습한 뒤, **Linear Probe**로 표현 품질을 Random encoder와 비교합니다.
> 이 환경에서는 TensorFlow를 실행할 수 없어 **모든 코드 블록은 문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.
> 원본 노트북에는 실행 출력이 저장되어 있지 않습니다. 그래서 12-49의 수치는 **코드로 계산되는 값(shape, 파라미터 수)** 만 적었고, 손실, 정확도는 직접 실행해서 채워야 합니다.

**검색 키워드:** I-JEPA, JEPA, 자기지도학습, self-supervised, SSL, context encoder, target encoder, predictor, EMA, stop_gradient, latent prediction, linear probe, 선형 탐침, patchify, extract_patches, 마스크 블록, target block, CIFAR-10, MAE 비교

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-46. [I-JEPA] 한눈에 보기 (I-JEPA overview, 데이터, shape, 손실, 지표)

**검색 키워드:** 한눈에, 개요, I-JEPA 구조, JEPA vs MAE, 입력 출력 shape

| 항목 | 내용 |
|---|---|
| 무엇을 하나 | 라벨 없이(self-supervised) 이미지 표현을 학습. 보이는 patch로 가려진 영역의 **latent representation**을 예측 |
| 데이터 | CIFAR-10 (`keras.datasets.cifar10`), 사전학습은 train 앞 10,000장(라벨 사용 안 함), Linear Probe는 train 10,000장 / test 5,000장(라벨 사용) |
| 전처리 | `/255.0`로 0~1 float32, `y.squeeze()`로 (N,1) → (N,) |
| Patch | 32×32 이미지 → 4×4 patch → 8×8 = **64개 patch**, patch 하나 = 4·4·3 = **48차원** |
| Mask | 8×8 grid에서 3×3 target block 1개(9 patch) 무작위, 나머지 55 patch가 context |
| 모델 | Context(online) encoder, Target encoder(구조 동일, EMA), Predictor(cross-attention) |
| Encoder 구조 | Dense(48→64) projection + 학습형 position embedding + TransformerBlock×2 + LayerNorm |
| Predictor 구조 | target query token + target position embedding → MultiHeadAttention(Q=target query, K=V=context repr) → Add&Norm → FFN → Add&Norm |
| 손실 | 예측 ẑ, 정답 z를 각각 L2 정규화 후 MSE: L = mean((ẑ/‖ẑ‖ − sg(z)/‖sg(z)‖)²) |
| 업데이트 | online encoder + predictor는 Adam(1e-3) 역전파, target encoder는 **EMA** (m = 0.99) |
| 평가 | 고정된 encoder → patch 평균(GAP) 64차원 feature → Dense(10) Linear Probe 정확도, Random encoder와 비교 |
| 지표 | 사전학습: loss, cosine(예측 vs target), 평가: test accuracy, val_accuracy 곡선 |

**입력 → 출력 shape 흐름 (배치 B = 128)**

```text
images            (B, 32, 32, 3)
patchify          (B, 64, 48)
context encoder   (B, 55, 48) → (B, 55, 64)      # context 55 patch만 선택
target encoder    (B, 64, 48) → (B, 64, 64)      # 전체 64 patch
target 선택       (B, 9, 64)                     # tf.gather(axis=1)
predictor         query (B, 9, 64), K=V (B, 55, 64) → (B, 9, 64)
loss              스칼라
linear probe      (N, 64) → Dense(10) → (N, 10) logits
```

**MAE와 I-JEPA 차이**

| | MAE | I-JEPA |
|---|---|---|
| 예측 대상 | 가려진 **pixel** | 가려진 영역의 **latent representation** |
| 정답 만드는 곳 | 원본 이미지 pixel | target encoder(전체 이미지 입력) 출력에서 target 위치 선택 |
| 정답 쪽 학습 | 없음 | EMA로 천천히 따라감, stop-gradient |
| 디코더 | pixel decoder | predictor (target 위치 query + cross-attention) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-47. [I-JEPA] 핵심 함수, 클래스 직접 구현 해설 (인자, 반환 shape, 수식)

**검색 키워드:** 함수 설명, 인자, 반환 shape, TransformerBlock 수식, cross-attention 수식, Q K V

| 함수/클래스 | 인자 | 반환 | 핵심 |
|---|---|---|---|
| `patchify(images)` | (B, 32, 32, 3) float | (B, 64, 48) | `extract_patches` 후 reshape, 행 우선 번호 |
| `sample_block_indices(grid_size=8, block_size=3)` | grid 한 변, block 한 변 | `context` (55,) int32, `target` (9,) int32 | 시작 (row, col) ∈ {0..5}², idx = r·8 + c |
| `visualize_mask(image, target_indices)` | (32, 32, 3), target 번호 | 그림 | target 영역을 0으로 칠해 3칸 표시 |
| `TransformerBlock(embed_dim, num_heads, ff_dim)` | x (B, N, D) | (B, N, D) | Post-LN: x = LN(x + MHA(x,x)), x = LN(x + FFN(x)) |
| `PatchTransformerEncoder(num_patches, embed_dim, num_heads, ff_dim, depth)` | `patches` (B, 64, 48), `indices` (n,) | (B, n, D) | gather → Dense → +pos[indices] → blocks → LN |
| `JEPAPredictor(num_patches, embed_dim, num_heads, ff_dim)` | `context_repr` (B, 55, D), `target_indices` (9,) | (B, 9, D) | Q = mask token + pos[target], K = V = context_repr |
| `compute_jepa_loss(images, context_indices, target_indices, training)` | (B, 32, 32, 3), 인덱스 | (loss 스칼라, cosine 스칼라) | L2 정규화 MSE, stop_gradient |
| `update_target_encoder(online_model, target_model, momentum=0.99)` | 두 모델 | 없음 (in-place assign) | θt ← m·θt + (1−m)·θo |
| `extract_features(encoder, images, batch_size=256)` | encoder, (N, 32, 32, 3) | (N, 64) numpy | 전체 64 patch → 평균 풀링 |
| `train_linear_probe(train_f, train_y, test_f, test_y)` | (N, 64), (N,) ... | (history, test_acc) | Dense(10), SCCE(from_logits=True), Adam 1e-2, 10 epoch, val 20% |

**수식 정리**

```text
TransformerBlock (Post-LN)
  a  = MHA(Q = x, K = x, V = x)
  x' = LayerNorm(x + a)
  y  = LayerNorm(x' + W₂·GELU(W₁·x' + b₁) + b₂)

Multi-head attention (head h, d_k = D / H = 16)
  Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
  MHA = Concat(head₁ … head₄) · Wₒ

Encoder
  e_i = W_p · patch_i + b_p + pos_i      (i ∈ indices)
  h   = LayerNorm(Block₂(Block₁(e)))

Predictor (cross-attention)
  q_j = m + pos'_j            (m: 학습형 target token, j ∈ target 위치)
  ẑ   = LN(x + FFN(x)),  x = LN(q + MHA(Q = q, K = h_ctx, V = h_ctx))
```

**Predictor의 Q, K, V (직접 해보기 5번 답)**

| | 무엇 | shape |
|---|---|---|
| Q | `target_token + target_position_embedding[target 위치]` (target의 pixel 내용은 없음, **위치만**) | (B, 9, 64) |
| K | context encoder 출력 `context_repr` | (B, 55, 64) |
| V | context encoder 출력 `context_repr` (K와 같음) | (B, 55, 64) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-48. [I-JEPA] shape 추적표 (I-JEPA 레이어별 입력/출력, 파라미터 수)

**검색 키워드:** shape 추적, 파라미터 수, count_params, 74304, 37632

노트북에는 `summary()` 출력이 저장되어 있지 않아서 아래 파라미터 수는 **레이어 정의로 직접 계산한 값**입니다(Keras `MultiHeadAttention`은 Q, K, V, output 각각에 bias 포함).

**Context(online) / Target encoder (같은 구조), 배치 B, 선택 patch 수 n (context 55, 전체 64)**

| 단계 | 입력 shape | 출력 shape | 파라미터 수 (계산) |
|---|---|---|---|
| `tf.gather(patches, indices, axis=1)` | (B, 64, 48) | (B, n, 48) | 0 |
| `projection` Dense(64) | (B, n, 48) | (B, n, 64) | 48·64 + 64 = 3,136 |
| `position_embedding` gather + 덧셈 | (1, 64, 64) → (n, 64) | (B, n, 64) | 64·64 = 4,096 |
| Block1 MultiHeadAttention (4 head, key_dim 16) | (B, n, 64) | (B, n, 64) | 4 × (64·64 + 64) = 16,640 |
| Block1 LayerNorm ×2 | (B, n, 64) | (B, n, 64) | 2 × 128 = 256 |
| Block1 FFN Dense(128, gelu) | (B, n, 64) | (B, n, 128) | 64·128 + 128 = 8,320 |
| Block1 FFN Dense(64) | (B, n, 128) | (B, n, 64) | 128·64 + 64 = 8,256 |
| Block1 합계 | | | 33,472 |
| Block2 | (B, n, 64) | (B, n, 64) | 33,472 |
| `final_norm` | (B, n, 64) | (B, n, 64) | 128 |
| **encoder 합계** | | | **74,304** |

**Predictor**

| 단계 | 입력 shape | 출력 shape | 파라미터 수 (계산) |
|---|---|---|---|
| `target_token` | (1, 1, 64) | | 64 |
| `target_position_embedding` gather | (1, 64, 64) → (9, 64) | (9, 64) | 4,096 |
| query = token + pos, repeat | (1, 9, 64) | (B, 9, 64) | 0 |
| cross_attention (Q: (B,9,64), K=V: (B,55,64)) | | (B, 9, 64) | 16,640 |
| norm1, norm2 | (B, 9, 64) | (B, 9, 64) | 256 |
| ffn Dense(128) → Dense(64) | (B, 9, 64) | (B, 9, 64) | 8,320 + 8,256 = 16,576 |
| **predictor 합계** | | | **37,632** |

**loss와 평가**

| 단계 | shape |
|---|---|
| target_full | (B, 64, 64) |
| target_repr (gather 9개) | (B, 9, 64) |
| predicted_norm, target_norm | (B, 9, 64) |
| `reduce_sum(..., axis=-1)` (토큰별 cosine) | (B, 9) |
| loss, cosine | () 스칼라 |
| `extract_features` reps → 평균 | (b, 64, 64) → (b, 64) |
| jepa/random train features | (10000, 64) |
| jepa/random test features | (5000, 64) |
| Linear probe Dense(10) | (N, 64) → (N, 10), 파라미터 64·10 + 10 = 650 |
| 사전학습 step 수 | 10000 // 128 = 78 step/epoch, 5 epoch = 390 step |
| probe fit 분할 | train 8,000 / val 2,000 (`validation_split=0.2`, 뒤쪽 20%) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-49. [I-JEPA] 노트북 결과 수치 (I-JEPA 출력값)

**검색 키워드:** 결과, 정확도, loss 값, linear probe accuracy

| 항목 | 값 | 출처 |
|---|---|---|
| `Patch grid` | 8 x 8 | 코드로 결정되는 값 |
| `Number of patches` | 64 | 코드로 결정되는 값 |
| `x_train.shape, y_train.shape` | (50000, 32, 32, 3) (50000,) | CIFAR-10 고정 |
| `x_test.shape, y_test.shape` | (10000, 32, 32, 3) (10000,) | CIFAR-10 고정 |
| `Patch tensor` | (4, 64, 48) | 코드로 결정되는 값 |
| `Context / Target` | 55 / 9 | 코드로 결정되는 값 |
| `Online encoder params` | 74,304 | 직접 계산 (12-48) |
| `Predictor params` | 37,632 | 직접 계산 (12-48) |
| `SSL images` | (10000, 32, 32, 3) | 코드로 결정되는 값 |
| feature shape | (10000, 64), (5000, 64) | 코드로 결정되는 값 |
| 사전학습 epoch별 loss, cosine | **노트북에 출력 저장 안 됨** | 직접 실행해서 기록 |
| Random / Mini I-JEPA Linear Probe 정확도 | **노트북에 출력 저장 안 됨** | 직접 실행해서 기록 |

> 정확도를 해석할 때: CIFAR-10은 10 class라 찍기 정확도는 약 0.10입니다. Random encoder도 위치별 patch 정보를 평균한 feature라 0.10보다는 높게 나옵니다. 노트북 설명대로 짧은 사전학습에서는 JEPA와 Random의 차이가 작을 수 있습니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-50. [VLM] 실습 소개와 자료 출처 (비전-언어 모델: CLIP/SigLIP 제로샷, BLIP 캡션, VQA, Florence-2 (L21))

> 수업 GitHub `labs/L21_01_CLIP_SigLIP_ZeroShot.ipynb`, `L21_02_BLIP_Caption_VQA.ipynb`, `L21_03_Florence2_Multitask.ipynb` 세 노트북을 정리했습니다.
> 세 실습 모두 **학습(fine-tuning) 없이 사전학습 모델을 불러와 추론만** 합니다. 라이브러리는 **PyTorch + HuggingFace transformers** (CLIP은 OpenAI `clip` 패키지)입니다. Keras가 아닙니다.
> 이 환경에서는 torch/transformers를 실행할 수 없어 **모든 코드 블록은 문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요. Colab에서는 **런타임 → 런타임 유형 변경 → T4 GPU**를 먼저 켜는 것을 권장합니다.
> 원본 노트북에는 실행 출력이 저장되어 있지 않습니다. 결과 표(12-55)에는 출력 **형식**만 적었습니다.

**검색 키워드:** VLM, vision-language, CLIP, SigLIP, BLIP, Florence-2, zero-shot, 제로샷, 캡션, captioning, VQA, 질의응답, object detection, grounding, 프롬프트, prompt, prompt ensembling, 프롬프트 앙상블, transformers, AutoProcessor, from_pretrained, generate, 이미지 URL, 업로드, Google Drive

**모델 이름 빠른 표 (복붙용)**

| 용도 | 노트북 모델 | 불러오는 코드 | 다른 후보 (변형 출제용) |
|---|---|---|---|
| CLIP (OpenAI 패키지) | `"ViT-B/32"` | `clip.load("ViT-B/32", device=device)` | `"ViT-B/16"`, `"ViT-L/14"`, `"ViT-L/14@336px"`, `"RN50"`, `"RN101"` (`clip.available_models()`) |
| CLIP (HuggingFace) | (노트북 없음) | `CLIPModel`, `CLIPProcessor` | `"openai/clip-vit-base-patch32"`, `"openai/clip-vit-base-patch16"`, `"openai/clip-vit-large-patch14"` |
| SigLIP | `"google/siglip-base-patch16-224"` | `AutoModel`, `AutoProcessor` | `"google/siglip-base-patch16-384"`, `"google/siglip-large-patch16-384"`, `"google/siglip-so400m-patch14-384"`, `"google/siglip2-base-patch16-224"` |
| BLIP 캡션 | `"Salesforce/blip-image-captioning-base"` | `BlipProcessor`, `BlipForConditionalGeneration` | `"Salesforce/blip-image-captioning-large"` |
| BLIP VQA | `"Salesforce/blip-vqa-base"` | `BlipProcessor`, `BlipForQuestionAnswering` | `"Salesforce/blip-vqa-capfilt-large"` |
| BLIP 이미지-텍스트 매칭 | (노트북 없음) | `BlipForImageTextRetrieval` | `"Salesforce/blip-itm-base-coco"` |
| Florence-2 | `"microsoft/Florence-2-base-ft"` | `AutoProcessor`, `AutoModelForMultimodalLM` (`trust_remote_code=True`) | `"microsoft/Florence-2-large-ft"`, `"microsoft/Florence-2-base"`, `"microsoft/Florence-2-large"` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-51. [VLM] 한눈에 보기 (L21 세 실습 비교: CLIP, SigLIP, BLIP, Florence-2)

**검색 키워드:** 한눈에, 비교, dual encoder, alignment, generative VLM, multitask

| | Lab 1: CLIP / SigLIP | Lab 2: BLIP | Lab 3: Florence-2 |
|---|---|---|---|
| 하는 일 | 후보 문장 중 이미지와 가장 맞는 것 고르기 (**zero-shot 분류**) | 이미지 → 문장 생성 (**캡션**), 이미지 + 질문 → 답 (**VQA**) | task token 하나로 캡션, 물체 검출, phrase grounding 등 (**multitask**) |
| 구조 | 이미지 encoder + 텍스트 encoder (dual-encoder), 같은 embedding 공간 | 이미지 encoder + 텍스트 decoder (생성) | 이미지 encoder + seq2seq (encoder-decoder) 언어 모델, 좌표도 `<loc_k>` token으로 생성 |
| 입력 | 이미지 1장 + 후보 텍스트 N개 | 이미지 (+ 질문) | 이미지 + task prompt (`<CAPTION>`, `<OD>`, ...) (+ 텍스트) |
| 출력 | 후보별 점수 (1, N) | 생성 token id → `decode` → 문자열 | 생성 텍스트 → `post_process_generation` → dict (문자열 또는 bboxes, labels) |
| 점수 | CLIP: cosine → softmax (합 1), SigLIP: sigmoid (각각 독립, 합 ≠ 1) | 없음 (생성) | 없음 (생성) |
| 사전학습 손실 | CLIP: softmax 대조 손실(InfoNCE), SigLIP: pairwise sigmoid 손실 | ITC + ITM + LM | 다양한 task를 sequence generation으로 통합 |
| 핵심 함수 | `clip.tokenize`, `encode_image`, `encode_text`, `processor(text=, images=, padding="max_length")` | `processor(images=, text=)`, `model.generate(max_new_tokens=)`, `processor.decode(skip_special_tokens=True)` | `processor(text=, images=)`, `model.generate(num_beams=3, do_sample=False)`, `batch_decode(skip_special_tokens=False)`, `post_process_generation(task=, image_size=)` |

**흐름 정리 (노트북 마지막 정리 셀)**

```text
CLIP / SigLIP  → Image-Text Alignment         → Zero-Shot Classification
BLIP           → Image-Grounded Language Gen  → Caption / VQA
Florence-2     → Unified Multitask VLM        → Caption / Detection / Grounding
```

**CLIP vs SigLIP 점수 차이 (시험 단골)**

```text
CLIP:   s_k = cos(img, text_k)                p_k = softmax(s)_k            Σ p_k = 1  (후보끼리 경쟁)
        (공식 구현은 s_k에 logit_scale = 100을 곱한 뒤 softmax)
SigLIP: l_k = t · cos(img, text_k) + b        p_k = sigmoid(l_k)            각 p_k 독립, Σ p_k ≠ 1
        (t = logit_scale.exp(), b = logit_bias, 둘 다 학습된 값. logits_per_image에 이미 포함)
→ 두 모델은 확률 값 자체보다 '순위'를 비교한다
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-52. [VLM] NumPy로 softmax vs sigmoid, logit scale 효과 직접 계산

```python
import numpy as np

cos = np.array([0.30, 0.24, 0.18, 0.21, 0.19])          # 예시 cosine (이미지 vs 후보 5개)

def softmax(z):
    e = np.exp(z - z.max())                             # 오버플로 방지
    return e / e.sum()

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print("softmax(cos)       :", softmax(cos).round(3))         # [0.216 0.203 0.191 0.197 0.193] 거의 평평
print("softmax(100*cos)   :", softmax(100 * cos).round(3))   # [0.997 0.002 0. 0. 0.] 1등이 거의 1 → 뚜렷
print("sum                :", softmax(100 * cos).sum())       # 1.0
t, b = 10.0, -10.0                                            # SigLIP 초기값 예시 (학습 후 값은 모델마다 다름)
print("sigmoid(t*cos + b) :", sigmoid(t * cos + b).round(4))  # 각각 독립, 합 ≠ 1
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-53. [VLM] [Lab 1] shape 추적표 (CLIP ViT-B/32, SigLIP base)

**검색 키워드:** shape, CLIP 512, SigLIP 768, 77 토큰, 64 토큰

| 단계 | CLIP ViT-B/32 | SigLIP base-patch16-224 |
|---|---|---|
| 이미지 전처리 | `clip_preprocess(image)` (3, 224, 224) → `unsqueeze(0)` (1, 3, 224, 224) | `inputs["pixel_values"]` (1, 3, 224, 224) |
| 텍스트 토큰 | `clip.tokenize(5문장)` (5, 77) | `inputs["input_ids"]` (5, 64) (`padding="max_length"`) |
| 이미지 embedding | `encode_image` (1, 512) | `get_image_features` (1, 768) |
| 텍스트 embedding | `encode_text` (5, 512) | `get_text_features` (5, 768) |
| 점수 | `image_features @ text_features.T` (1, 5) | `outputs.logits_per_image` (1, 5), `logits_per_text` (5, 1) |
| 확률 | `softmax(dim=-1)` (1, 5), 합 1 | `sigmoid` (1, 5), 각각 0~1 |
| patch 수 | (224/32)² = 49 + CLS | (224/16)² = 196 |
| dtype | cuda면 fp16, cpu면 fp32 | fp32 (기본) |

정확한 shape은 환경에 따라 직접 확인합니다:

```python
print(image_input.shape, text_tokens.shape, image_features.shape, text_features.shape)
print({k: v.shape for k, v in inputs.items()})
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-54. [VLM] Florence-2 shape 정리

| 단계 | shape / 값 |
|---|---|
| `processor(text=prompt, images=image)["pixel_values"]` | (1, 3, 768, 768) (Florence-2 기본 입력 해상도, `print`로 확인) |
| `input_ids` | (1, Lp) (task token은 processor가 내부적으로 자연어 질문으로 바꿔 토큰화) |
| `generated_ids` | (1, L) |
| `batch_decode(..., skip_special_tokens=False)[0]` | `"</s><s>...<loc_k>...</s>"` 형태 문자열 |
| `post_process_generation(...)` | `{task_prompt: 문자열 또는 dict}` |
| `bboxes` | 리스트 길이 = 검출 수, 각 `[x1, y1, x2, y2]` pixel 좌표 (float) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-55. [VLM] 노트북 결과 수치 (L21 출력 형식)

**검색 키워드:** 결과, 출력 예, CLIP 결과, BLIP 결과, Florence 결과

원본 노트북 세 개 모두 **실행 출력이 저장되어 있지 않습니다**. 수치(확률, 캡션 문장, box 좌표)는 직접 실행해서 확인합니다. 출력 형식은 다음과 같습니다.

| 노트북 셀 | 출력 형식 |
|---|---|
| L21_01 셀 3 (CLIP) | `클래스 라벨: ['a cat', 'a dog', 'a car', 'a person', 'a tree']` 다음 `=== CLIP 분류 결과 ===` 아래 `a cat          : xx.xx%` 5줄 (내림차순, 합 100%) |
| L21_01 셀 4 (prompt) | `short    → <1등 prompt> (xx.xx%)` 형식 3줄 (short, article, photo) |
| L21_01 셀 5 (SigLIP) | `=== SigLIP 분류 결과 ===` 아래 5줄, 합이 100%가 아님 |
| L21_02 셀 5 | `Generated caption:` 다음 영어 소문자 캡션 한 줄 |
| L21_02 셀 7 | `Question: ...` / `Answer  : ...` / `-----` 3번 반복 |
| L21_03 셀 6 | `Raw model output:` (`</s><s>...</s>` 문자열), `Parsed result:` `{'<CAPTION>': '...'}` |
| L21_03 셀 7 | `{'<OD>': {'bboxes': [[x1, y1, x2, y2], ...], 'labels': [...]}}` |
| L21_03 셀 9 | `Phrase: dog`, `{'<CAPTION_TO_PHRASE_GROUNDING>': {'bboxes': [...], 'labels': ['dog', ...]}}` |

> 참고: 9-16의 참고처럼 노트북 CLIP 셀은 logit scale 없이 softmax해서 확률이 20% 근처로 평평하게 나오는 것이 정상입니다. 순위로 판단합니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-56. [VAE] 실습 소개와 자료 출처 (VAE MNIST (L22))

> 수업 GitHub `labs/L22_VAE_MNIST.ipynb` 정리입니다. MNIST로 **2차원 latent VAE**를 만들고, reconstruction, latent space 산점도, prior sampling 생성, latent grid(manifold), latent interpolation까지 합니다.
> 노트북 코드는 그대로 두고 줄마다 한국어 주석을 붙였습니다. 여러 줄로 쪼개진 인자는 주석을 달기 위해 한 줄로 모은 곳이 있지만 내용은 같습니다.
> 이 환경에서는 TensorFlow가 없어 **문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.
> **검색 키워드:** VAE, Variational Autoencoder, 변분 오토인코더, Sampling, reparameterization, 재매개변수화, KL divergence, KL loss, reconstruction loss, 재구성 손실, ELBO, z_mean, z_log_var, latent space, 잠재 공간, manifold, interpolation, 보간, prior, N(0, I), train_step, test_step, GradientTape, β-VAE, beta, CVAE

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-57. [VAE] 한눈에 보기 (VAE overview, 입력→출력 shape)

**검색 키워드:** VAE 요약, VAE 구조, encoder decoder, 하이퍼파라미터, LATENT_DIM, BATCH_SIZE, EPOCHS

| 항목 | 내용 |
|---|---|
| 목적 | 이미지 x를 **latent 분포 q(z\|x) = N(μ(x), diag σ²(x))** 로 보내고, 그 분포에서 뽑은 z로 x를 복원. 학습 후 z ~ N(0, I)에서 새 이미지 생성 |
| 데이터 | `keras.datasets.mnist` (train 60000장, test 10000장, 28×28 흑백). **라벨은 학습에 안 씀** (산점도 색칠에만 사용) |
| 전처리 | `/255.0` 으로 [0, 1] 스케일 (decoder가 sigmoid, 손실이 BCE라서), `np.expand_dims(axis=-1)` 로 (N, 28, 28) → (N, 28, 28, 1) |
| 입력 → 출력 | encoder: (B, 28, 28, 1) → `z_mean` (B, 2), `z_log_var` (B, 2), `z` (B, 2) / decoder: (B, 2) → (B, 28, 28, 1) |
| 모델 | Dense VAE. encoder: Flatten → Dense(256, relu) → Dense(128, relu) → Dense(2) ×2 → Sampling / decoder: Dense(128, relu) → Dense(256, relu) → Dense(784, sigmoid) → Reshape |
| 손실 | total = reconstruction(BCE를 픽셀 합, 배치 평균) + KL(−0.5·Σ(1 + log σ² − μ² − σ²), 배치 평균) |
| 학습 방식 | `keras.Model`을 상속한 `VAE` 클래스에 **custom `train_step` / `test_step`** (GradientTape) |
| 옵티마이저 | Adam(learning_rate=1e-3) |
| 하이퍼파라미터 | `SEED = 42`, `LATENT_DIM = 2`, `BATCH_SIZE = 128`, `EPOCHS = 15` |
| 지표(로그 키) | `total_loss`, `reconstruction_loss`, `kl_loss`, 검증은 `val_total_loss`, `val_reconstruction_loss`, `val_kl_loss` |
| 시각화 | 원본 vs 복원 10장, 2D latent 산점도(색=숫자), N(0, I) 샘플 20장, 15×15 latent grid, 두 테스트 이미지 사이 10단계 보간 |

```text
x (28×28×1)
 → Encoder → μ(x), log σ²(x)
 → z = μ + σ ⊙ ε,  ε ~ N(0, I)       ← Sampling 레이어 (reparameterization trick)
 → Decoder → x_hat (28×28×1, sigmoid)
손실 = BCE(x, x_hat) 픽셀 합 + KL(q(z|x) ‖ N(0, I))
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-58. [VAE] 손실 수식 (reconstruction BCE, KL divergence, ELBO)

- **Reconstruction (BCE, 픽셀 합):**
  L_recon = −Σᵢ [ xᵢ·log x̂ᵢ + (1 − xᵢ)·log(1 − x̂ᵢ) ],  i = 1..784 픽셀
  코드: `binary_crossentropy(data, reconstruction)` 이 픽셀별 값 (batch, 28, 28)을 주고, `reduce_sum(axis=(1,2))` 로 784개를 더한 뒤 배치 평균.
  주의: `keras.losses.binary_crossentropy` (소문자 함수)는 **마지막 축만 평균**하고 배치 축은 남깁니다. 반면 `keras.losses.BinaryCrossentropy()` (대문자 클래스)는 기본으로 전체를 평균해 스칼라 하나를 줍니다. 클래스를 쓰면 픽셀 합이 아니라 픽셀 평균이 되어 KL에 비해 recon 비중이 784배 작아집니다.
- **KL divergence (가우시안 닫힌 형태):**
  D_KL( N(μ, σ²) ‖ N(0, 1) ) = −½ · Σⱼ ( 1 + log σⱼ² − μⱼ² − σⱼ² ),  j = 1..LATENT_DIM
  코드: `-0.5 * reduce_mean(reduce_sum(1 + z_log_var - square(z_mean) - exp(z_log_var), axis=1))`
  μ = 0, σ = 1이면 KL = 0. μ가 0에서 멀어지거나 σ가 1에서 멀어지면 커집니다.
- **ELBO 관계:** log p(x) ≥ E_q[log p(x\|z)] − D_KL(q(z\|x) ‖ p(z)) = ELBO. VAE loss = −ELBO = recon + KL. 이를 최소화하면 ELBO가 최대가 됩니다.

KL 식을 NumPy로 직접 확인 (손계산 문제 대비, 실행 가능):

```python
import numpy as np

def kl_gaussian(mu, log_var):
    """mu, log_var: (batch, latent_dim) → 샘플별 KL (batch,)"""
    return -0.5 * np.sum(1 + log_var - mu ** 2 - np.exp(log_var), axis=1)

mu = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
log_var = np.array([[0.0, 0.0], [0.0, 0.0], [np.log(4.0), 0.0]])
print(kl_gaussian(mu, log_var))
# 1행: μ=0, σ²=1 → 0.0
# 2행: μ=(1,-1), σ²=1 → -0.5*((1+0-1-1)+(1+0-1-1)) = -0.5*(-2) = 1.0
# 3행: σ1²=4 → -0.5*(1 + ln4 - 0 - 4) = -0.5*(-3 + 1.3863) = 0.8069
# → [0.     1.     0.8069]
print(kl_gaussian(mu, log_var).mean())   # 배치 평균 = 0.6023 (코드의 reduce_mean과 같음)

def bce_sum(x, x_hat, eps=1e-7):
    """x, x_hat: (batch, H, W) → 샘플별 BCE 합 (batch,)"""
    x_hat = np.clip(x_hat, eps, 1 - eps)
    return -np.sum(x * np.log(x_hat) + (1 - x) * np.log(1 - x_hat), axis=(1, 2))

x = np.array([[[1.0, 0.0], [1.0, 0.0]]])        # (1, 2, 2)
x_hat = np.array([[[0.9, 0.1], [0.8, 0.2]]])
print(bce_sum(x, x_hat))   # -(ln0.9 + ln0.9 + ln0.8 + ln0.8) = 0.2107 + 0.4463 = [0.657]
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-59. [VAE] shape 추적표 (encoder, decoder summary)

**검색 키워드:** VAE summary, 파라미터 수, encoder 파라미터, decoder 파라미터, output shape

노트북 파일에 `summary()` 출력이 저장되어 있지 않아서, 아래 파라미터 수는 **레이어 구조로 계산한 값**입니다 (Dense 파라미터 = 입력 × 출력 + 출력).

**Encoder** (`encoder.summary()`)

| 레이어 | 입력 shape | 출력 shape | 파라미터 수 | 계산 |
|---|---|---|---|---|
| encoder_input (InputLayer) | | (None, 28, 28, 1) | 0 | |
| Flatten | (None, 28, 28, 1) | (None, 784) | 0 | 28·28·1 |
| Dense(256, relu) | (None, 784) | (None, 256) | 200,960 | 784·256 + 256 |
| Dense(128, relu) | (None, 256) | (None, 128) | 32,896 | 256·128 + 128 |
| z_mean (Dense 2) | (None, 128) | (None, 2) | 258 | 128·2 + 2 |
| z_log_var (Dense 2) | (None, 128) | (None, 2) | 258 | 128·2 + 2 |
| Sampling | [(None, 2), (None, 2)] | (None, 2) | 0 | |
| **합계** | | | **234,372** | 모두 trainable |

**Decoder** (`decoder.summary()`)

| 레이어 | 입력 shape | 출력 shape | 파라미터 수 | 계산 |
|---|---|---|---|---|
| z_sampling (InputLayer) | | (None, 2) | 0 | |
| Dense(128, relu) | (None, 2) | (None, 128) | 384 | 2·128 + 128 |
| Dense(256, relu) | (None, 128) | (None, 256) | 33,024 | 128·256 + 256 |
| Dense(784, sigmoid) | (None, 256) | (None, 784) | 201,488 | 256·784 + 784 |
| Reshape | (None, 784) | (None, 28, 28, 1) | 0 | |
| **합계** | | | **234,896** | 384 + 33,024 + 201,488, 모두 trainable |

VAE 전체 학습 파라미터 = 234,372 + 234,896 = **469,268**.

LATENT_DIM을 바꾸면 달라지는 곳: z_mean, z_log_var = 128·d + d 씩, decoder 첫 Dense = d·128 + 128.

| LATENT_DIM | encoder 합계 | decoder 합계 |
|---|---|---|
| 2 | 234,372 | 234,896 |
| 10 | 236,436 | 235,920 |
| 20 | 239,016 | 237,200 |

중간 텐서 shape (배치 128 기준):

| 텐서 | shape |
|---|---|
| 입력 배치 `data` | (128, 28, 28, 1) |
| `z_mean`, `z_log_var`, `z` | (128, 2) |
| `reconstruction` | (128, 28, 28, 1) |
| `bce` = `binary_crossentropy(data, reconstruction)` | (128, 28, 28) |
| `reduce_sum(bce, axis=(1,2))` | (128,) |
| `reconstruction_loss` | () 스칼라 |
| `1 + z_log_var - μ² - exp(z_log_var)` | (128, 2) |
| `reduce_sum(..., axis=1)` → `kl_loss` | (128,) → () |
| `z_mean_all` (테스트 전체) | (10000, 2) |
| `z_grid` / `decoded_grid` | (225, 2) / (225, 28, 28, 1) |
| `figure` (grid 캔버스) | (420, 420) |
| `z_interp` / `interp_images` | (10, 2) / (10, 28, 28, 1) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-60. [VAE] 노트북 결과 수치 (VAE 결과)

**검색 키워드:** VAE 결과, VAE loss 값, reconstruction loss 값, KL 값

| 항목 | 값 | 출처 |
|---|---|---|
| x_train / x_test shape | (60000, 28, 28, 1) / (10000, 28, 28, 1) | 노트북 1절 코드 (MNIST 고정 크기) |
| Pixel range | 0.0 ~ 1.0 | 노트북 1절 코드 |
| step 수 / epoch | 469 (= ⌈60000 / 128⌉) | 계산 |
| encoder / decoder 파라미터 | 234,372 / 234,896 | 계산 (12-59) |
| total, reconstruction, KL loss 값 | **노트북 파일에 출력이 저장되어 있지 않음** | 직접 실행해서 확인 |

수업 노트북(`.ipynb`)은 출력이 지워진 상태로 올라와 있어 손실 숫자를 옮길 수 없습니다. 지어내지 않았습니다. 실행 후 마지막 epoch 값을 아래로 뽑아 답안에 쓰면 됩니다.

```python
for k, v in history.history.items():
    print(f"{k:28s} 마지막 epoch = {v[-1]:.4f}")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-61. [GAN] 실습 소개와 자료 출처 (GAN: DCGAN MNIST, ProGAN 사전학습 모델 (L23))

> 수업 GitHub `labs/L23_01_DCGAN_MNIST.ipynb` (DCGAN을 직접 구현해 MNIST 생성)와 `labs/L23_02_ProGAN_Pretrained.ipynb` (TensorFlow Hub의 사전학습 ProGAN으로 128×128 얼굴 이미지 생성) 정리입니다.
> 노트북 코드는 그대로 두고 줄마다 한국어 주석을 붙였습니다. 여러 줄로 쪼개진 인자는 주석을 달기 위해 한 줄로 모은 곳이 있지만 내용은 같습니다.
> 이 환경에서는 TensorFlow가 없어 **문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.
> **검색 키워드:** GAN, DCGAN, Generator, Discriminator, 생성자, 판별자, Conv2DTranspose, transposed convolution, strided convolution, LeakyReLU, BatchNormalization, non-saturating loss, minimax, alternating training, train_step, GradientTape 두 개, fixed_noise, mode collapse, latent interpolation, latent arithmetic, ProGAN, progressive growing, fade-in, minibatch standard deviation, tensorflow_hub, hub.KerasLayer, progan-128, seed

**L23 두 실습 비교**

| | DCGAN (Lab 1) | ProGAN (Lab 2) |
|---|---|---|
| 하는 일 | G, D를 직접 만들고 번갈아 학습 | 학습된 모델을 불러와 추론만 |
| 데이터 | MNIST 60000장, [-1, 1] 스케일 | 없음 (latent vector만 입력) |
| latent | z ∈ R¹⁰⁰ | z ∈ R⁵¹² |
| 출력 | 28×28×1 흑백 (tanh, -1~1) | 128×128×3 RGB (0~1) |
| 핵심 코드 | `train_step` (GradientTape 2개, optimizer 2개) | `hub.KerasLayer('https://tfhub.dev/google/progan-128/1')` |
| 시각화 | epoch별 fixed_noise 생성, loss 곡선, 25장 생성, 10단계 보간 | seed별 생성 4장, 8단계 보간 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-62. [GAN] DCGAN 한눈에 보기 (DCGAN overview, 입력→출력 shape)

**검색 키워드:** DCGAN 요약, DCGAN 구조, generator 구조, discriminator 구조, 하이퍼파라미터

| 항목 | 내용 |
|---|---|
| 목적 | 무작위 z ∈ R¹⁰⁰ → 손글씨 숫자 이미지 생성. G는 D를 속이고, D는 진짜/가짜를 구별 |
| 데이터 | `keras.datasets.mnist` train 60000장만 사용 (라벨, test 안 씀) |
| 전처리 | `(x - 127.5) / 127.5` 로 **[-1, 1]** (G 마지막이 tanh라서), `expand_dims` 로 (60000, 28, 28, 1), `tf.data` shuffle → batch(256, drop_remainder=True) → prefetch |
| Generator | z (B, 100) → Dense(7·7·128, no bias) → BN → ReLU → Reshape (7, 7, 128) → ConvT(64, 5, s2) → BN → ReLU (14, 14, 64) → ConvT(1, 5, s2, tanh) → (B, 28, 28, 1) |
| Discriminator | (B, 28, 28, 1) → Conv(64, 5, s2) → LeakyReLU(0.2) → Dropout(0.3) (14, 14, 64) → Conv(128, 5, s2) → LeakyReLU → Dropout (7, 7, 128) → Flatten 6272 → Dense(1) **logit** (B, 1) |
| 손실 | `BinaryCrossentropy(from_logits=True)`. D: BCE(1, real) + BCE(0, fake). G: BCE(1, fake) = **non-saturating loss** −log D(G(z)) |
| 옵티마이저 | G, D 각각 `Adam(learning_rate=2e-4, beta_1=0.5)` (DCGAN 논문 설정) |
| 학습 방식 | `@tf.function train_step`: GradientTape 2개로 G, D 기울기를 따로 구해 각자 업데이트. 직접 쓴 epoch 루프 |
| 하이퍼파라미터 | `SEED = 42`, `LATENT_DIM = 100`, `BATCH_SIZE = 256`, `EPOCHS = 10` |
| 지표 | epoch 평균 G loss, D loss (정확도 같은 지표 없음, 이미지로 품질 판단) |
| 시각화 | 학습 전 출력 16장, epoch 1, 5, 10의 fixed_noise 16장, loss 곡선, 새 이미지 25장(seed=123), z1(seed=111)→z2(seed=222) 10단계 보간 |

```text
z ~ N(0, I) (B,100) ─▶ Generator ─▶ fake (B,28,28,1) ─┐
                                                      ├─▶ Discriminator ─▶ logit (B,1)
real (B,28,28,1), [-1,1] ─────────────────────────────┘
D 목표: real → 1, fake → 0          G 목표: fake → 1 (D를 속이기)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-63. [GAN] GAN 손실 수식 (minimax, non-saturating)

**검색 키워드:** discriminator_loss, generator_loss, non-saturating loss, saturating loss, minimax, from_logits, BCE logit, GAN train_step, GradientTape 두 개, Conv2DTranspose 출력 크기



- 원래 GAN 목표 (minimax):
  min_G max_D  E_x[log D(x)] + E_z[log(1 − D(G(z)))]
- **Discriminator 손실** (최소화 형태):
  L_D = −log D(x) − log(1 − D(G(z)))  = BCE(1, D(x)) + BCE(0, D(G(z)))
  코드: `cross_entropy(ones, real_logits) + cross_entropy(zeros, fake_logits)`
- **Generator 손실, 원래 (saturating, minimax):** min_G log(1 − D(G(z)))
- **Generator 손실, 실습 (non-saturating):** min_G −log D(G(z)) = BCE(1, D(G(z)))
  코드: `cross_entropy(tf.ones_like(fake_logits), fake_logits)` → 가짜에 정답 1을 붙여 BCE
- 둘은 목표가 같지만 (D(G(z))를 키우기) **학습 초반 기울기 크기가 다릅니다.** 초반에는 D가 가짜를 쉽게 알아봐 D(G(z)) ≈ 0입니다. logit을 l, D = σ(l)이라 하면
  - saturating: ∂/∂l log(1 − σ(l)) = −σ(l) ≈ 0 → **기울기가 거의 없음 (weak signal)**
  - non-saturating: ∂/∂l [−log σ(l)] = −(1 − σ(l)) ≈ −1 → **강한 기울기 (strong signal)**

확인 코드 (NumPy, 실행 가능):

```python
import numpy as np
sig = lambda l: 1 / (1 + np.exp(-l))
print(f"{'logit':>6} {'D(G(z))':>8} {'|grad| saturating':>18} {'|grad| non-sat':>15}")
for l in [-6.0, -3.0, 0.0, 3.0]:
    d = sig(l)
    print(f"{l:>6.1f} {d:>8.4f} {d:>18.4f} {1 - d:>15.4f}")
#  logit  D(G(z))  |grad| saturating  |grad| non-sat
#   -6.0   0.0025             0.0025          0.9975   ← 학습 초반 (D가 가짜를 잘 알아봄)
#   -3.0   0.0474             0.0474          0.9526
#    0.0   0.5000             0.5000          0.5000
#    3.0   0.9526             0.9526          0.0474
```

`from_logits=True`의 의미: D의 마지막 Dense(1)에 sigmoid가 없으므로 출력은 logit(실수 전체)입니다. BCE가 내부에서 sigmoid를 같이 계산해 수치적으로 안정합니다. D에 `activation="sigmoid"`를 넣었다면 반드시 `from_logits=False`로 바꿔야 합니다.

BCE(logit) 직접 계산 (손계산 대비):

```python
import numpy as np
def bce_logits(y, l):
    p = 1 / (1 + np.exp(-l))
    return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))

real_logits = np.array([2.0, 1.0])
fake_logits = np.array([-1.0, 0.0])
d_loss = bce_logits(np.ones(2), real_logits) + bce_logits(np.zeros(2), fake_logits)
g_loss = bce_logits(np.ones(2), fake_logits)
print(round(d_loss, 4), round(g_loss, 4))
# real: −log σ(2) = 0.1269, −log σ(1) = 0.3133 → 평균 0.2201
# fake: −log(1−σ(−1)) = 0.3133, −log(1−σ(0)) = 0.6931 → 평균 0.5032
# d_loss = 0.7233,  g_loss = mean(−log σ(−1), −log σ(0)) = mean(1.3133, 0.6931) = 1.0032
```

이상적인 균형 상태 (D(x) = D(G(z)) = 0.5)의 손실값: D loss = 2·ln 2 ≈ **1.386**, G loss = ln 2 ≈ **0.693**. 학습 중 값이 이 근처를 오가면 둘이 비슷한 속도로 학습 중입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-64. [GAN] Conv2DTranspose / Conv2D 출력 크기 계산

- `padding="same"`: Conv2D 출력 = ⌈입력 / stride⌉, Conv2DTranspose 출력 = 입력 × stride
  - G: 7 →(ConvT s2) 14 →(ConvT s2) 28
  - D: 28 →(Conv s2) 14 →(Conv s2) 7
- `padding="valid"`: Conv2D 출력 = ⌊(입력 − k) / s⌋ + 1, Conv2DTranspose 출력 = (입력 − 1)·s + k
- 파라미터: Conv2D = k·k·C_in·C_out + C_out(bias), Conv2DTranspose도 같은 식 (`use_bias=False`면 bias 없음), BN = 4·C (γ, β 학습 / 이동평균, 이동분산 비학습)

```python
def conv_out(n, k, s, padding="same", transpose=False):
    if padding == "same":
        return n * s if transpose else -(-n // s)
    return (n - 1) * s + k if transpose else (n - k) // s + 1

print(conv_out(7, 5, 2, transpose=True), conv_out(14, 5, 2, transpose=True))   # 14 28
print(conv_out(28, 5, 2), conv_out(14, 5, 2))                                  # 14 7
print(conv_out(7, 5, 2, "valid", True))                                        # 17 (valid면 28이 안 나옴)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-65. [GAN] DCGAN shape 추적표 (Generator, Discriminator summary)

**검색 키워드:** DCGAN summary, generator 파라미터, discriminator 파라미터, Conv2DTranspose 파라미터

노트북에 `summary()` 출력이 저장되어 있지 않아서 아래 값은 **레이어 구조로 계산한 값**입니다.

**Generator**

| 레이어 | 출력 shape | 파라미터 수 | 계산 |
|---|---|---|---|
| Input | (None, 100) | 0 | |
| Dense(6272, use_bias=False) | (None, 6272) | 627,200 | 100·6272 |
| BatchNormalization | (None, 6272) | 25,088 | 4·6272 (학습 12,544 + 비학습 12,544) |
| ReLU | (None, 6272) | 0 | |
| Reshape | (None, 7, 7, 128) | 0 | |
| Conv2DTranspose(64, 5, s2, use_bias=False) | (None, 14, 14, 64) | 204,800 | 5·5·128·64 |
| BatchNormalization | (None, 14, 14, 64) | 256 | 4·64 (학습 128 + 비학습 128) |
| ReLU | (None, 14, 14, 64) | 0 | |
| Conv2DTranspose(1, 5, s2, tanh) | (None, 28, 28, 1) | 1,601 | 5·5·64·1 + 1 |
| **합계** | | **858,945** | 학습 가능 846,273 / 비학습 12,672 |

**Discriminator**

| 레이어 | 출력 shape | 파라미터 수 | 계산 |
|---|---|---|---|
| Input | (None, 28, 28, 1) | 0 | |
| Conv2D(64, 5, s2) | (None, 14, 14, 64) | 1,664 | 5·5·1·64 + 64 |
| LeakyReLU(0.2), Dropout(0.3) | (None, 14, 14, 64) | 0 | |
| Conv2D(128, 5, s2) | (None, 7, 7, 128) | 204,928 | 5·5·64·128 + 128 |
| LeakyReLU(0.2), Dropout(0.3) | (None, 7, 7, 128) | 0 | |
| Flatten | (None, 6272) | 0 | 7·7·128 |
| Dense(1) | (None, 1) | 6,273 | 6272 + 1 |
| **합계** | | **212,865** | 모두 학습 가능 |

**train_step 안의 텐서 (배치 256)**

| 텐서 | shape |
|---|---|
| `real_images` | (256, 28, 28, 1) |
| `noise` | (256, 100) |
| `fake_images` | (256, 28, 28, 1) |
| `real_logits`, `fake_logits` | (256, 1) |
| `gen_loss`, `disc_loss` | () 스칼라 |
| `fixed_noise` / `new_noise` | (16, 100) / (25, 100) |
| `z1`, `z2` / `z_interp` | (1, 100) / (10, 100) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-66. [GAN] DCGAN 노트북 결과 수치

**검색 키워드:** DCGAN 결과, G loss 값, D loss 값

| 항목 | 값 | 출처 |
|---|---|---|
| Training data shape | (60000, 28, 28, 1) | 노트북 1절 코드 |
| Pixel range | -1.0 ~ 1.0 | 노트북 1절 코드 |
| step 수 / epoch | 234 (= 60000 // 256, 마지막 96장 버림) | 계산 |
| G / D 파라미터 | 858,945 / 212,865 | 계산 (12-65) |
| epoch별 G loss, D loss | **노트북 파일에 출력이 저장되어 있지 않음** | 직접 실행해서 확인 |
| 균형 상태 기준값 | D loss = 2 ln 2 ≈ 1.386, G loss = ln 2 ≈ 0.693 | 수식 (12-63) |

손실 숫자는 지어내지 않았습니다. 실행 후 아래로 표를 만들어 답안에 씁니다.

```python
print(f"{'epoch':>5} {'G loss':>8} {'D loss':>8}")
for i, (g, d) in enumerate(zip(gen_loss_history, disc_loss_history), 1):
    print(f"{i:>5} {g:>8.4f} {d:>8.4f}")
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-67. [GAN] ProGAN 한눈에 보기 (Pretrained ProGAN, TensorFlow Hub)

**검색 키워드:** ProGAN 요약, progan-128, tensorflow_hub, hub.KerasLayer, latent_dim 512, 128x128, progressive growing, fade-in, minibatch standard deviation

| 항목 | 내용 |
|---|---|
| 목적 | **학습 없이** TF Hub의 사전학습 ProGAN 생성기로 128×128 RGB 이미지 생성, seed별 비교, latent 보간 |
| 모델 | `hub.KerasLayer('https://tfhub.dev/google/progan-128/1')` (TF 튜토리얼 제목 기준 CelebA 얼굴로 학습된 Progressive GAN) |
| 입력 → 출력 | z: (B, 512) float32 → 이미지 (B, 128, 128, 3), 값 0~1 |
| latent | `latent_dim = 512`, `tf.random.normal([1, latent_dim], seed=...)` |
| 사용 seed | 기본 예제 123456789 (강의자료 그대로), 비교 12345, 11111, 2026, 77777, 보간 12345 → 11111 |
| 보간 | `alphas = np.linspace(0, 1, 8)` → (8, 512) → (8, 128, 128, 3) |
| 손실, 학습 | 없음 (추론만) |
| 강의 핵심 (구현 안 함) | Progressive Growing (4×4 → 8×8 → … → 1024×1024로 층을 점점 추가), Fade-in (새 해상도 층을 α로 서서히 섞음), Minibatch std (D가 배치 다양성을 보게 해 mode collapse 완화) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-68. [GAN] shape 추적표 (ProGAN)

| 텐서 | shape | 비고 |
|---|---|---|
| `latent_vector` | (1, 512) | `tf.random.normal([1, latent_dim], seed=123456789)` |
| `generated_image` | (1, 128, 128, 3) | 노트북 2절 출력 "Generated tensor shape" |
| `.numpy().reshape(128, 128, 3)` | (128, 128, 3) | imshow용. `[0]`과 같음 |
| `z_start`, `z_end` | (1, 512) | |
| `z_interp` | (8, 512) | 리스트 8개를 axis=0으로 concat |
| `interpolated_images` | (8, 128, 128, 3) | 노트북 4절 출력 "Interpolated images" |
| `interpolated_images[i]` | (128, 128, 3) | |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-69. [GAN] 노트북 결과 수치 (ProGAN)

| 항목 | 값 | 출처 |
|---|---|---|
| Latent dimension | 512 | 노트북 1절 코드 |
| Generated tensor shape | (1, 128, 128, 3) | 노트북 2절 (모델 출력 형식, 노트북 마크다운 "output은 128×128×3 RGB image") |
| Interpolated images | (8, 128, 128, 3) | 노트북 4절 (8단계) |
| 생성 이미지 자체 | 노트북 파일에 출력이 저장되어 있지 않음 | 직접 실행해서 확인 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-70. [VQ-VAE] 실습 소개와 자료 출처 (VQ-VAE 이미지 토큰 (L24))

> 수업 GitHub `labs/L24_VQVAE_Image_Tokens_Playground.ipynb` (VQ-VAE Image Tokens Playground, AI Programming 마지막 실습)를 정리했습니다.
> Fashion-MNIST 28×28 이미지를 작은 VQ-VAE로 압축해 **7×7 = 49개의 정수 token(codebook index)** 으로 바꾸고, token을 고치거나(edit), 섞거나(remix), 무작위로 만들어(random) decoder로 다시 이미지를 만듭니다. 마지막에 왜 **prior model(PixelCNN, Transformer)** 이 필요한지, VQ-VAE → VQGAN → DALL·E 연결을 봅니다.
> 이 환경에서는 TensorFlow를 실행할 수 없어 **모든 코드 블록은 문법 검사만** 했습니다. 처음 쓸 때 한 번 실행해 보세요.
> 원본 노트북에는 실행 출력이 저장되어 있지 않습니다. 12-73의 파라미터 수는 **레이어 정의로 직접 계산한 값**이고, 손실, 사용 code 수 등은 직접 실행해서 채워야 합니다.

**검색 키워드:** VQ-VAE, vector quantization, 벡터 양자화, codebook, 코드북, image token, 이미지 토큰, VectorQuantizer, straight-through estimator, STE, commitment loss, codebook loss, stop_gradient, nearest neighbor, argmin, token map, token edit, token remix, random tokens, codebook usage, perplexity, prior, PixelCNN, Transformer prior, VQGAN, DALL·E, Fashion-MNIST

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-71. [VQ-VAE] 한눈에 보기 (VQ-VAE overview, 데이터, shape, 손실)

**검색 키워드:** 한눈에, 개요, VQ-VAE 구조, VAE vs VQ-VAE, 49 토큰

| 항목 | 내용 |
|---|---|
| 무엇을 하나 | 이미지를 **이산(discrete) token** 으로 압축했다가 복원. token을 직접 편집해 decoder로 이미지 생성 |
| 데이터 | Fashion-MNIST (`keras.datasets.fashion_mnist`), train 60,000 / test 10,000, 28×28 흑백, 10 class (학습에는 라벨 사용 안 함) |
| 전처리 | `/255.0` → 0~1 float32, `np.expand_dims(-1)` → (N, 28, 28, 1) |
| 설정 | `LATENT_DIM = 32`(code 벡터 차원), `NUM_CODES = 64`(codebook 크기), `COMMITMENT_COST = 0.25`(β), `BATCH_SIZE = 128`, `EPOCHS = 10`, Adam 2e-3 |
| Encoder | Conv(32, k4, s2, relu) → Conv(64, k4, s2, relu) → Conv(32, k1): (28, 28, 1) → (7, 7, 32) |
| Vector Quantizer | 각 위치의 32차원 벡터 z_e를 codebook(64 × 32)에서 **가장 가까운 벡터**로 교체, 그 번호가 token |
| Decoder | ConvT(64, k4, s2, relu) → ConvT(32, k4, s2, relu) → Conv(1, k3, sigmoid): (7, 7, 32) → (28, 28, 1) |
| 손실 | 재구성 MSE + codebook loss + 0.25 × commitment loss (`add_loss`로 quantizer 안에서 더함) |
| 학습 | `vqvae.fit(x_train, x_train, validation_data=(x_test, x_test))`: 입력 = 정답 (자기 복원) |
| 결과물 | 이미지 1장 → **7×7 정수 token map (0~63)** = 49개 image token |

**입력 → 출력 shape 흐름**

```text
image          (B, 28, 28, 1)
encoder z_e    (B, 7, 7, 32)          연속 latent
flat_z         (B·49, 32)
distances      (B·49, 64)             각 latent와 64개 code 사이 거리²
indices        (B, 7, 7)  int         ← image token map (값 0~63)
z_q            (B, 7, 7, 32)          codebook[indices]
decoder        (B, 28, 28, 1)         복원 이미지
token sequence (49,)                  token_map.flatten()
```

**VAE vs VQ-VAE (노트북 2절)**

| | VAE (L22) | VQ-VAE (L24) |
|---|---|---|
| latent | 연속값 z ~ N(μ, σ²) | codebook의 유한한 벡터 중 하나 (이산) |
| encoder 출력 | μ, log σ² | z_e (연속) → 최근접 code → z_q |
| 손실 | 재구성 + KL | 재구성 + codebook + β·commitment |
| 샘플링 | z ~ N(0, I) → decoder | token map을 **prior model**로 생성 → decoder (무작위 token은 잘 안 됨) |
| 미분 | reparameterization trick | straight-through estimator |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-72. [VQ-VAE] shape 추적표 (VQ-VAE 레이어별 입력/출력, 파라미터 수)

**검색 키워드:** shape 추적, summary, 파라미터 수, 35456, 65921, 103425, 2048

노트북에는 `summary()` 출력이 저장되어 있지 않아서 아래 파라미터 수는 **레이어 정의로 직접 계산한 값**입니다. (Conv 파라미터 = k·k·C_in·C_out + C_out)

**Encoder**

| 레이어 | 출력 shape | 파라미터 수 (계산) |
|---|---|---|
| Input | (None, 28, 28, 1) | 0 |
| Conv2D(32, k4, s2, same, relu) | (None, 14, 14, 32) | 4·4·1·32 + 32 = 544 |
| Conv2D(64, k4, s2, same, relu) | (None, 7, 7, 64) | 4·4·32·64 + 64 = 32,832 |
| Conv2D(32, k1, same) | (None, 7, 7, 32) | 1·1·64·32 + 32 = 2,080 |
| **합계** | | **35,456** |

**Decoder**

| 레이어 | 출력 shape | 파라미터 수 (계산) |
|---|---|---|
| Input | (None, 7, 7, 32) | 0 |
| Conv2DTranspose(64, k4, s2, same, relu) | (None, 14, 14, 64) | 4·4·32·64 + 64 = 32,832 |
| Conv2DTranspose(32, k4, s2, same, relu) | (None, 28, 28, 32) | 4·4·64·32 + 32 = 32,800 |
| Conv2D(1, k3, same, sigmoid) | (None, 28, 28, 1) | 3·3·32·1 + 1 = 289 |
| **합계** | | **65,921** |

**VQ-VAE 전체 (`vqvae.summary()`)**

| 레이어 | 출력 shape | 파라미터 수 (계산) |
|---|---|---|
| input | (None, 28, 28, 1) | 0 |
| encoder (Functional) | (None, 7, 7, 32) | 35,456 |
| vector_quantizer (VectorQuantizer) | (None, 7, 7, 32) | 64·32 = 2,048 |
| decoder (Functional) | (None, 28, 28, 1) | 65,921 |
| **Total params** | | **103,425** (전부 trainable) |

**Quantizer 내부와 Playground**

| 단계 | shape |
|---|---|
| flat_z | (B·49, 32) |
| ‖z‖² | (B·49, 1) |
| ‖e‖² | (64,) |
| z·eᵀ | (B·49, 64) |
| distances | (B·49, 64) |
| argmin indices | (B·49,) → reshape (B, 7, 7) |
| z_q = gather | (B, 7, 7, 32) |
| `token_map` (sample 1장) | (7, 7) |
| `token_maps` (5장) | (5, 7, 7) |
| `usage_indices` | (5000, 7, 7) → ravel 245,000개 |
| `counts` | (64,) |
| `edited_tokens[None, ...]` | (1, 7, 7) |
| `random_token_maps` | (12, 7, 7) |
| `token_sequence` | (49,) |
| 압축 비율 | 784 pixel(각 0~1 실수) → 49 token(각 6 bit, 2⁶ = 64) |
| step 수 | 60000 / 128 = 469 step/epoch (마지막 배치 96장) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-73. [VQ-VAE] 노트북 결과 수치 (VQ-VAE 출력값)

**검색 키워드:** 결과, used codes, loss 값, token map 값

| 항목 | 값 | 출처 |
|---|---|---|
| `Codebook size` / `Code dimension` | 64 / 32 | 코드로 결정되는 값 |
| `x_train` / `x_test` | (60000, 28, 28, 1) / (10000, 28, 28, 1) | Fashion-MNIST 고정 |
| `Pixel range` | 0.0 ~ 1.0 | 정규화 결과 |
| encoder / decoder / vqvae params | 35,456 / 65,921 / 103,425 | 직접 계산 (12-72) |
| `Class:` (sample_id = 0) | Ankle boot | Fashion-MNIST test 첫 라벨 = 9 |
| `Token map shape` | (7, 7) | 코드로 결정되는 값 |
| `Token sequence length` | 49 | 코드로 결정되는 값 |
| epoch별 loss / val_loss | **노트북에 출력 저장 안 됨** | 직접 실행해서 기록 |
| token map 숫자, `Used codes: ? / 64` | **노트북에 출력 저장 안 됨** | 직접 실행해서 기록 (학습마다 달라짐) |

> token 번호 자체에는 사람이 읽을 수 있는 의미가 없습니다(노트북 11절). 같은 이미지라도 다시 학습하면 번호가 달라집니다. 중요한 것은 **모든 이미지가 같은 codebook을 공유**한다는 점입니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 12-74. [VQ-VAE] VQ-VAE → VQGAN → DALL-E 연결 정리 (노트북 17절, 20절)

**검색 키워드:** VQGAN, DALL-E, DALL·E, PixelCNN prior, Transformer prior, autoregressive, 2단계 학습, stage 1 stage 2

| | Stage 1 (tokenizer) | Stage 2 (prior) | 비고 |
|---|---|---|---|
| VQ-VAE | Image → Encoder → discrete token → Decoder (재구성 + codebook + commitment 손실) | **PixelCNN** prior: token map에서 다음 token 예측 | 오늘 실습은 Stage 1만 |
| VQGAN | VQ-VAE + **perceptual loss + adversarial(GAN) loss**로 더 선명한 복원, 더 좋은 token | **Transformer** prior: Image Tokens → Next Image Token | |
| DALL·E | 이미지를 token으로 (dVAE / VQ 계열) | **Text tokens + Image tokens** 을 한 sequence로 이은 autoregressive Transformer → 새 image token → Image Decoder | text는 condition |

```text
VAE      Image → Continuous Latent → Decoder
VQ-VAE   Image → Discrete Codebook Indices → Image Tokens → Decoder
VQGAN    Better Image Tokens + Transformer Prior
DALL·E   [Text Tokens] + [Image Tokens] → Autoregressive Transformer → New Image Tokens → Image Decoder
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 13. 자주 나는 오류와 해결

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-1. 자주 나는 오류와 해결 (기말 범위 공통)

| 오류 메시지 (일부) | 원인 | 해결 |
|---|---|---|
| `ValueError: Input 0 of layer ... is incompatible ... expected shape=(None, 28, 28, 1), found shape=(None, 28, 28)` | CNN에 채널 축이 없는 흑백 이미지를 넣음 | `x = x[..., None]` 또는 `np.expand_dims(x, -1)` 로 (N, 28, 28, 1) 만들기 |
| `logits and labels must have the same first dimension` / `Shapes (None, 10) and (None, 1) are incompatible` | 라벨 형태와 손실 짝이 틀림 | 정수 라벨 → `sparse_categorical_crossentropy`, 원핫 라벨 → `categorical_crossentropy` |
| `Received a label value of 10 which is outside the valid range of [0, 10)` | 출력 클래스 수보다 라벨 값이 큼 | 마지막 `Dense(클래스 수)` 확인, 라벨이 0부터 시작하는지 확인 |
| `ValueError: ... is not a Keras tensor` / `KerasTensor ... cannot be used as input to a TensorFlow function` | Keras 3 모델 안에서 `tf.*` 함수를 바로 호출하거나 `keras`와 `tf.keras`를 섞음 | 한쪽으로 통일. 모델 안 연산은 `keras.ops.*` 또는 사용자 정의 `layers.Layer`의 `call` 안에서 |
| `Unknown layer: 'TransformerBlock'` (load_model 시) | 사용자 정의 레이어를 모름 | `keras.models.load_model(path, custom_objects={...})`, 클래스에 `get_config` 구현 |
| `ResourceExhaustedError: OOM when allocating tensor` / `CUDA out of memory` | GPU 메모리 부족 | `batch_size`를 줄이기, 이미지 크기 줄이기, 런타임 다시 시작 후 필요한 셀만 실행, `torch.cuda.empty_cache()` |
| `Incompatible shapes: [32,10,64] vs. [32,12,64]` (Transformer) | 위치 임베딩 길이와 입력 시퀀스 길이 불일치 | `maxlen`/`seq_len`을 데이터 길이와 같게, `pad_sequences(maxlen=...)` 확인 |
| `Dimensions must be equal ... key_dim` / residual 덧셈 shape 오류 | 잔차 연결(x + attn(x))에서 두 텐서의 마지막 차원이 다름 | 어텐션 출력 차원과 `embed_dim` 일치, FFN 마지막 `Dense(embed_dim)` |
| HuggingFace `OSError: ... is not a valid model identifier` | 모델 이름 오타, 인터넷 문제 | 노트북에 적힌 모델 이름을 그대로 복사 (예: `openai/clip-vit-base-patch32`) |
| `RuntimeError: Expected all tensors to be on the same device` (PyTorch) | 모델은 GPU, 입력은 CPU | `inputs = {k: v.to(device) for k, v in inputs.items()}` 와 `model.to(device)` |
| `Please use trust_remote_code=True` (Florence-2) | 원격 코드가 필요한 모델 | `from_pretrained(..., trust_remote_code=True)` |
| 학습 손실이 `nan` | 학습률이 너무 큼, log(0), 정규화 안 된 입력 | 학습률 낮추기, 입력을 0~1 또는 −1~1로 스케일, `log(x + 1e-7)` |
| GAN 생성 이미지가 계속 노이즈 | D가 너무 강함, 학습률 문제 | 노트북 하이퍼파라미터 그대로(학습률, beta_1=0.5), 생성기 출력 활성화(tanh)와 입력 스케일(−1~1) 짝 확인 |
| VAE 결과가 흐릿함 | 정상 동작(재구성 손실 평균화) | 평가용으로는 정상. KL 가중치(β)를 줄이면 덜 흐려짐 |
| 시계열 예측이 데이터 누수 | 섞어서 분할, 전체 데이터로 scaler fit | 시간 순서 분할, train 구간으로만 `scaler.fit` |
| Colab 런타임 끊김 후 변수 없음 | 세션 초기화 | 위 셀부터 다시 실행. 모델 학습 결과는 `model.save` 해두기 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-2. [CNN] 자주 나는 오류와 해결 (CNN, transfer learning errors)

**검색 키워드:** 오류, 에러, shape mismatch, expected ndim=4, Input 0 of layer, incompatible shapes, logits and labels, NameError reduce_lr, OOM, ResourceExhaustedError, 정확도 10%, EfficientNet 정확도 낮음

| 증상 (오류 메시지) | 원인 | 해결 |
|---|---|---|
| `expected min_ndim=4, found ndim=3` / `expected shape=(None, 28, 28, 1), found (None, 28, 28)` | CNN에 채널 축 없는 `(N, 28, 28)` 입력 | `X = X.reshape(-1, 28, 28, 1)` 또는 `X[..., None]` |
| `expected shape=(None, 784), found (None, 28, 28, 1)` | FC 모델에 4차원 입력 (셀 순서 꼬임) | `X.reshape(-1, 784)` 또는 모델 앞에 `Flatten()` |
| `Shapes (None, 1) and (None, 10) are incompatible` | 정수 라벨인데 `categorical_crossentropy` | `to_categorical` 하거나 `sparse_categorical_crossentropy` |
| `Received a label value of ... outside the valid range` / logits and labels 크기 오류 | 원핫 라벨인데 `sparse_...` 사용, 또는 클래스 수와 `Dense` 개수 불일치 | 라벨 형태와 손실 짝 맞추기, `Dense(클래스 수)` |
| `NameError: name 'reduce_lr' is not defined` | 4.3 콜백 셀을 건너뜀 | 콜백 정의 셀부터 다시 실행 |
| `NameError: name 'EarlyStopping' is not defined` | import 셀을 안 돌림 | import 셀 실행 |
| `ValueError: The filepath provided must end in .keras` | Keras 3에서 `ModelCheckpoint("best.h5")` 등 | `.keras` 확장자 (가중치만이면 `save_weights_only=True` + `.weights.h5`) |
| 정확도가 0.1 근처에서 안 오름 | 픽셀을 /255 안 함, 라벨과 이미지 순서 섞임, lr 너무 큼 | 스케일 확인 `X.max()`, 라벨 확인 |
| `Negative dimension size` / 출력 크기 0 | `valid` conv나 pooling을 너무 많이 해서 크기 소진 | `padding="same"`, pooling 횟수 줄이기 |
| `imshow` 오류 `Invalid shape (28, 28, 1)` | 흑백 이미지에 채널 축이 남음 | `.squeeze()` |
| CIFAR 라벨 출력 `[6]` 같은 배열 | `y_train.shape == (50000, 1)` | `int(y_train[i, 0])` 또는 `y_train.squeeze()` |
| 층 이름이 `conv2d_7` 처럼 번호가 계속 증가 | 같은 세션에서 모델 여러 번 생성 | `K.clear_session()` (기능에는 문제 없음) |
| **전이학습** 정확도가 이상하게 낮음 (EfficientNet) | 입력을 /255 해서 넣음 (EfficientNet은 0~255 기대) | /255 제거. ResNet50, VGG16, MobileNetV2는 각자 `preprocess_input` |
| `ResourceExhaustedError` / OOM / Colab 세션 다운 | 50,000장을 미리 224로 리사이즈해 RAM 초과, 또는 배치가 큼 | tf.data에서 배치마다 리사이즈, `BATCH_SIZE=32`, `IMG_SIZE` 줄이기 |
| 미세조정 후 정확도가 급락 | lr이 너무 큼, BN을 풀었음, stage 1 없이 바로 전체 학습 | lr 1e-5, BN 동결, `base(x, training=False)`, stage 1 먼저 |
| trainable을 바꿨는데 효과 없음 | `compile`을 다시 안 함 | `trainable` 변경 후 **반드시 다시 compile** |
| `validation_split is only supported for Tensors or NumPy arrays` | tf.data Dataset에 `validation_split` 사용 | 직접 나눈 `validation_data=val_ds` |
| 가중치 다운로드 실패 (`URL fetch failure`) | Colab 네트워크 일시 오류 | 다시 실행, 또는 런타임 재시작 |
| 학습이 매우 느림 | CPU 런타임 | 런타임 → 런타임 유형 변경 → GPU, `tf.config.list_physical_devices("GPU")` 확인 |
| `AttributeError: module 'keras' has no attribute ...` / tf.keras와 keras 혼용 | `import keras`(Keras 3)와 `tf.keras`, `tensorflow.keras`를 섞음 | 한 가지로 통일 (이 문서는 `tensorflow.keras`) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-3. [CIFAR-10 TensorBoard] 자주 나는 오류와 해결 (TensorBoard, Colab)

**검색 키워드:** TensorBoard 안 뜸, No dashboards are active, reload_ext, 포트, 로그 폴더, 매직 명령 SyntaxError, histogram 안 보임, Graphs 비어 있음, run 너무 많음

| 증상 | 원인 | 해결 |
|---|---|---|
| `No dashboards are active for the current data set.` | `--logdir` 경로가 틀림, 아직 학습 전 | `!ls -R logs/fit`로 폴더 확인, 학습 후 실행, 경로를 `log_dir`과 맞춤 |
| `The tensorboard extension is already loaded` | `%load_ext`를 두 번 실행 | `%reload_ext tensorboard` |
| `SyntaxError` at `%load_ext` / `%tensorboard` | `.py` 스크립트나 일반 파이썬에서 매직 사용 | Colab/Jupyter 셀에서만. 스크립트면 터미널 `tensorboard --logdir logs/fit` |
| 화면이 이전 결과만 보여 줌 / 새 run이 안 보임 | TensorBoard 프로세스 재사용, 새로고침 안 됨 | 오른쪽 위 새로고침 버튼, 또는 `%tensorboard --logdir logs/fit --port 6007`(다른 포트) |
| Histograms, Distributions 탭이 없음 | `histogram_freq=0`(기본값) | `TensorBoard(log_dir=log_dir, histogram_freq=1)` |
| validation 곡선이 없음 | `validation_split`/`validation_data` 없이 fit | 검증 데이터 지정 (`histogram_freq>0`도 검증 데이터 있을 때 정상 동작) |
| run이 너무 많아 곡선이 뒤섞임 | 같은 `logs/fit`에 계속 누적 | `!rm -rf logs/fit` 후 다시, 또는 run 이름을 붙여 필터 (Runs 검색창 정규식) |
| 같은 폴더에 두 번 기록되어 곡선이 겹쳐 꺾임 | `log_dir`을 고정 문자열로 써서 재실행 | 시각(`strftime`)을 붙인 새 폴더 |
| `NameError: name 'datetime' is not defined` | import 셀 안 돌림 | `import datetime` |
| `AttributeError: module 'datetime' has no attribute 'now'` | `from datetime import datetime` 후 `datetime.datetime.now()` 혼용 | `import datetime` → `datetime.datetime.now()`, 또는 `from datetime import datetime` → `datetime.now()` |
| `Shapes (None, 10) and (None, 10, 10)` / 라벨 shape 오류 | 전처리 셀을 두 번 실행해 원핫을 두 번 적용 | 데이터 로드 셀부터 다시 실행 |
| `ValueError: ... filepath must end in .keras` | Keras 3에서 `.h5` 체크포인트 | `"cifar10_cnn_best.keras"` |
| 학습이 매우 느림 (CIFAR-10) | CPU 런타임, `histogram_freq=1`의 오버헤드 | GPU 런타임, 필요하면 `histogram_freq=5` |
| Colab에서 TensorBoard 창이 빈 화면 | 브라우저 서드파티 쿠키 차단 | 쿠키 허용, 또는 로그를 zip으로 받아 로컬 실행 (2-9 (5)), 또는 `history`로 직접 그림 (6-3) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-4. [LSTM 텍스트] 자주 나는 오류와 해결 (IMDB LSTM)

**검색 키워드:** LSTM 오류, pad_sequences import 오류, ValueError object array, mask 오류, cuDNN

| 증상 | 원인 | 해결 |
|---|---|---|
| `ValueError: Failed to convert a NumPy array to a Tensor (Unsupported object type list)` | `pad_sequences` 전 리스트 배열을 그대로 `fit` | `pad_sequences`로 `(N, MAX_LEN)` 정수 배열로 만든 뒤 학습 |
| `ImportError: cannot import name 'pad_sequences'` | Keras 3 / 버전 차이 | `from keras.utils import pad_sequences` 또는 `from tensorflow.keras.utils import pad_sequences` |
| `InvalidArgumentError: indices[...] = 10000 is not in [0, 10000)` | `num_words`보다 큰 ID, 또는 `Embedding` 입력 차원이 작음 | `load_data(num_words=V)`와 `Embedding(V, ...)`의 V를 같게. 직접 인코딩할 때 `idx + 3 < V` 검사 |
| 정확도가 0.5 근처에서 안 오름 | post padding + `mask_zero=False`, 또는 SimpleRNN 기울기 소실 | `mask_zero=True` 유지, 또는 `padding="pre"`; LSTM/GRU 사용 |
| `ValueError: Input 0 of layer "lstm_1" is incompatible ... expected ndim=3, found ndim=2` | LSTM을 쌓을 때 아래층에 `return_sequences=True` 누락 | 마지막 LSTM 빼고 전부 `return_sequences=True` |
| 학습이 매우 느림 | `recurrent_dropout>0` 또는 `activation` 변경으로 cuDNN 비활성, CPU 런타임 | `recurrent_dropout` 제거, Colab 런타임 → GPU |
| `binary_crossentropy`인데 `Dense(2, softmax)` 사용 시 shape 오류 | 출력과 손실 짝 불일치 | 이진: `Dense(1, sigmoid)` + `binary_crossentropy` / 2클래스 softmax: `Dense(2, softmax)` + `sparse_categorical_crossentropy` |
| 단일 예측에서 `expected shape=(None, 200), found shape=(200,)` | 배치 차원 없음 | `X_test[i:i+1]` 또는 `X_test[i][None, :]` |
| Reuters에서 loss가 `nan`이거나 shape 오류 | 정수 라벨에 `categorical_crossentropy` | 정수 라벨이면 `sparse_categorical_crossentropy` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-5. [Transformer 텍스트] 자주 나는 오류와 해결 (Transformer text)

**검색 키워드:** keras.ops 오류, MultiHeadAttention 오류, mask 오류, Transformer 저장 오류, key_dim, OOM

| 증상 | 원인 | 해결 |
|---|---|---|
| `AttributeError: module 'keras' has no attribute 'ops'` | TF 2.15 이하 (Keras 2) | Colab 기본(TF 2.16+, Keras 3) 사용. 구버전이면 `keras.ops.arange` → `tf.range`, `keras.ops.expand_dims` → `tf.expand_dims`, `keras.ops.where` → `tf.where`, `keras.ops.max` → `tf.reduce_max` |
| `import keras`와 `from tensorflow import keras`를 섞어 쓴 뒤 `ValueError: ... not a Keras tensor / layer` | Keras 3와 `tf_keras`(legacy) 혼용, 특히 ViT 실습에서 `TF_USE_LEGACY_KERAS=1`을 설정한 런타임 | 이 실습은 Keras 3로. ViT 실습 후라면 **런타임 재시작** 후 실행 |
| `TypeError: ... __init__() got an unexpected keyword argument 'name'/'trainable'` (모델 저장 후 불러올 때) | 사용자 정의 레이어 `__init__`이 `**kwargs`를 받지 않음, `get_config` 없음 | 학습 후 바로 평가하면 문제 없음. 저장하려면 `model.save_weights("w.weights.h5")` → 같은 코드로 모델을 다시 만들고 `load_weights` |
| `InvalidArgumentError: indices[...] = 200 is not in [0, 200)` | 입력 길이가 `max_len`보다 김 (위치 임베딩 표 밖) | `pad_sequences(maxlen=MAX_LEN)`과 `TokenAndPositionEmbedding(MAX_LEN, ...)`을 같게 |
| `indices[...] = 10000 is not in [0, 10000)` | 어휘 크기 불일치 | `load_data(num_words=VOCAB_SIZE)`와 임베딩 `vocab_size` 일치 |
| head 수를 바꿨는데 결과가 이상함 / shape 오류 | `embed_dim % num_heads != 0` | `EMBED_DIM`을 head 수의 배수로 (32→heads 2,4,8) |
| `Exception: Layer 'transformer_encoder' ... does not support masking` 경고 | 사용자 레이어에 `supports_masking = True` 누락 | 노트북처럼 `self.supports_masking = True`와 `compute_mask` 추가 |
| loss가 `nan` (mixed precision 사용 시) | float16에서 −1e9 overflow | mixed precision을 끄거나 `-1e4`로 |
| `ResourceExhaustedError` (OOM) | MAX_LEN, batch, embed_dim을 크게 키움 (attention은 T²) | `batch_size` 줄이기, `MAX_LEN` 줄이기 |
| Reuters `ValueError: Shapes (None, 1) and (None, 46) are incompatible` | 정수 라벨에 `categorical_crossentropy` | `sparse_categorical_crossentropy` (또는 `to_categorical`) |
| IMDB 정확도 0.5에 머묾 | lr 너무 큼 / 출력층과 손실 불일치 | `Dense(1, sigmoid)` + `binary_crossentropy`, Adam 기본 lr |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-6. [ViT 전이학습] 자주 나는 오류와 해결 (ViT, Hugging Face, Keras 3)

**검색 키워드:** ViT 오류, Keras 3 is not yet supported, tf-keras, safetensors 오류, TFViTForImageClassification ImportError, OOM, pixel_values shape

| 증상 | 원인 | 해결 |
|---|---|---|
| `ValueError: Your currently installed version of Keras is Keras 3, but this is not yet supported in Transformers. Please install the backwards-compatible tf-keras package` | TF 2.16+ 기본 Keras 3 | `%pip install tf-keras==<TF와 같은 버전>` + **tensorflow import 전에** `os.environ["TF_USE_LEGACY_KERAS"] = "1"` + 런타임 재시작 |
| 환경변수를 설정했는데도 같은 오류 | 이미 `import tensorflow`를 한 세션 | Runtime → Restart session 후 환경변수 셀부터 다시 |
| `ImportError: cannot import name 'TFViTForImageClassification'` | transformers 5.x (TF 지원 제거) | `transformers==4.57.1`로 고정 설치 후 재시작 |
| safetensors 관련 로딩 오류 (PyTorch 가중치 변환 실패) | 기본으로 safetensors를 먼저 시도 | `use_safetensors=False` (fixed_v2) |
| `size mismatch for classifier` 류 오류 | 헤드 크기(체크포인트) ≠ `num_labels` | `ignore_mismatched_sizes=True` |
| `Some weights of TFViTForImageClassification were not initialized ... ['classifier']` | 새 헤드가 무작위 초기화됨 | **정상 경고**. 그래서 fine-tuning함 |
| tensorflow / tf-keras 버전 충돌 (`AttributeError`, `ImportError` in tf_keras) | 두 패키지 버전 불일치 | `tensorflow==2.21.0`, `tf-keras==2.21.0`처럼 같게 |
| `load_dataset("cifar10")`에서 `ValueError: Invalid pattern: '**' ...` | 오래된 datasets + 새 fsspec 조합 | `"datasets>=4.0,<5.0" "fsspec"` 설치 후 재시작 |
| `ValueError: ... expected shape (None, 3, 224, 224)` 또는 conv 채널 오류 | 이미지를 `(224, 224, 3)`로 넣음 | TF ViT 입력은 **채널 우선** `(B, 3, 224, 224)`. 직접 전처리 시 `tf.transpose(img, [2, 0, 1])` |
| `KeyError` / `TypeError ... unexpected keyword` | 입력 dict 키가 `pixel_values`가 아님 | `{"pixel_values": ...}` |
| loss가 이상하게 크거나 학습이 안 됨 | `from_logits=False` 사용 (HF 출력은 logits) | `SparseCategoricalCrossentropy(from_logits=True)` |
| `ResourceExhaustedError: OOM` | ViT-Base + batch 16 + 224×224, 또는 CPU 런타임 RAM 초과 | GPU 런타임, `batch(8)`, 장수 줄이기, 5-9-3 on-the-fly 전처리 |
| 학습이 매우 느림 | CPU 런타임 | Runtime → Change runtime type → T4 GPU |
| 같은 세션에서 4장/6장 Keras 3 코드가 `keras.ops` 오류 | `TF_USE_LEGACY_KERAS=1` 세션 | ViT 실습 후에는 **런타임 재시작** 후 다른 실습 실행 |
| `HTTPError 401/404` 모델 다운로드 실패 | 체크포인트 이름 오타, 인터넷 끊김 | 이름 확인 (`google/vit-base-patch16-224-in21k`), 런타임 인터넷 확인 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-7. [IK Transformer] 자주 나는 오류와 해결 (Transformer IK)

**검색 키워드:** IK 오류, Drive 경로 오류, Lambda 저장 오류, PE shape 오류, inverse_transform 오류

| 증상 | 원인 | 해결 |
|---|---|---|
| `FileNotFoundError: .../datasetIRB2400.csv` | Drive에 파일이 없거나 폴더 이름이 다름 | 경로 확인 (`MyDrive/Colab Notebooks/data/`), 또는 GitHub raw URL로 읽기 (3-8) |
| `ModuleNotFoundError: google.colab` | Colab이 아닌 환경 | `drive.mount` 줄 삭제, URL/로컬 경로 사용 |
| `Incompatible shapes: [64,20,64] vs. [1,30,64]` | `TIME_STEPS`를 바꿨는데 `SinusoidalPositionalEncoding`을 옛 길이로 만듦 | PE 층을 `SinusoidalPositionalEncoding(TIME_STEPS, EMBED_DIM)`로 다시 생성 |
| `ValueError: Input 0 ... expected shape=(None, 30, 6), found (None, 30, 12)` | 입력 열 수를 바꾸고 `Input(shape=(T, 6))` 그대로 | `Input(shape=(TIME_STEPS, X.shape[1]))` |
| `ValueError: non-broadcastable ... inverse_transform` | 스케일러가 본 열 수와 예측 열 수가 다름 | `scaler_Y`는 6열 Y로 fit, 예측도 `(N, 6)`이어야 함 |
| 모델 저장 후 `load_model`에서 Lambda 관련 `ValueError: ... safe_mode` | Keras 3는 Lambda 역직렬화를 기본 차단 | `keras.models.load_model(path, safe_mode=False, custom_objects={...})` 또는 6-4-4 `LastToken` 사용, 가장 쉬운 방법은 `save_weights`/`load_weights` |
| 사용자 레이어 저장 오류 (`get_config` 없음) | `__init__`에 `**kwargs` 없음 | 가중치만 저장 (`model.save_weights("ik.weights.h5")`) |
| MAE가 이상하게 작음 (0.x) | 표준화 공간에서 MAE 계산 | 반드시 `scaler_Y.inverse_transform` 후 계산 |
| val loss가 바로 증가 | 과적합 (PDF 결과와 같음) | 정상. `restore_best_weights=True`로 best 복원, dropout/규제 강화 |
| epoch이 매우 오래 걸림 (3,281 step) | CPU 런타임, 작은 batch | GPU 런타임, `batch_size=256`, 6-8-8 subset |
| `train_test_split`으로 섞어서 나눔 | 시간 순서 분할 규칙 위반 (윈도우 겹침 누수) | 인덱스로 순서대로 자르기 (셀 4) |
| 4장과 이름이 같은 `TransformerEncoder` 충돌 | 같은 세션에서 두 실습의 클래스를 연달아 정의 | 나중에 정의한 것이 덮어씀. IK 셀 8을 다시 실행하거나 이름을 `IKEncoder`로 |
| ViT 실습 뒤 `keras.ops` 오류 | `TF_USE_LEGACY_KERAS=1` 세션 | 런타임 재시작 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-8. [시계열 Decoder] 자주 나는 오류와 해결 (Decoder-only 시계열)

| 증상 | 원인 | 해결 |
|---|---|---|
| `FileNotFoundError: .../ETTh1.csv` | Drive에 파일이 없거나 마운트 안 함 | GitHub raw URL `https://raw.githubusercontent.com/dearyonghoon/course-ai-programming-2026/main/data/ETTh1.csv`로 읽기 |
| `ValueError: Expected 2D array, got 1D array` (StandardScaler) | `df['OT'].values` (1차원) 사용 | `df[['OT']].values` (대괄호 2개) 또는 `.reshape(-1, 1)` |
| `Input 0 ... expected shape=(None, 119, 1), found shape=(None, 96, 1)` | 학습 입력에 과거 96개만 넣음 | 학습은 `X_train` (119 길이), 추론만 과거 96 + 버퍼 사용 |
| `Incompatible shapes: [64,24,1] vs [64,119,1]` | 학습에 `backbone`을 씀 | 학습은 `model` (Lambda로 24개만), 추론은 `backbone` |
| `TypeError: call() got an unexpected keyword argument 'use_causal_mask'` | 오래된 TF(2.9 이하) | Colab 최신 런타임 사용, 또는 [7-7-3](#5-24-시계열-decoder-causal-mask를-직접-만들어-넘기기-attention_mask-tril)처럼 `attention_mask` 직접 전달 |
| 추론 결과가 학습 성능보다 훨씬 나쁨 | exposure bias (정상 현상) 또는 출력 위치 잘못 읽음 | 출력 위치는 `CONTEXT_LEN − 1 + step`, 입력 위치는 `CONTEXT_LEN + step`인지 확인 |
| Residual 예측이 이상하게 0 근처 | baseline을 다시 더하지 않음 | `next_value = baseline + residual`, 평가는 절대값 `y_test`로 |
| Residual 버퍼에 residual을 넣음 | 다음 입력은 절대값이어야 함 | `buffer[:, input_position, 0] = next_value` (baseline 더한 값) |
| `TypeError: 'tensorflow...EagerTensor' object does not support item assignment` | tf 텐서에 `buffer[:, i] = v` | 04a처럼 `tf.concat`으로 이어 붙이거나 04b처럼 NumPy 배열 사용 |
| `@tf.function` 경고 "retracing" | 배치 크기마다 다시 추적 | `reduce_retracing=True` (노트북 방식) |
| 변형에서 CONTEXT_LEN을 바꿨는데 결과가 그대로 | `@tf.function` 함수가 예전 전역값으로 이미 추적됨 | 추론 함수 셀을 다시 실행해 새로 정의 |
| OOM (GPU 메모리 부족) | 추론 배치 512 × 길이 119 × 24번 | `EVAL_BATCH_SIZE`를 256, 128로 줄이기 |
| `inverse_transform` 오류 `X has 24 features, but StandardScaler is expecting 1` | (N, 24)를 그대로 넣음 | `.reshape(-1, 1)`로 넣고 `.reshape(원래 shape)`로 되돌리기 |
| `model.save` 후 `load_model`에서 Lambda 오류 | Keras 3는 Lambda 직렬화가 안전하지 않다고 막음 | `save_weights` / `load_weights` 사용, 또는 `keras.config.enable_unsafe_deserialization()` 후 로드 |
| 같은 코드인데 결과 수치가 교안과 다름 | GPU 비결정성, 시드 방식 차이 | 직접 실행한 값을 보고, Last-Value baseline(1.4597°C)으로 정상 여부 판단 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-9. [시계열 Enc-Dec] 자주 나는 오류와 해결 (Encoder-Decoder)

| 증상 | 원인 | 해결 |
|---|---|---|
| `ValueError: could not convert string to float: '2016-07-01 00:00:00'` | `aux_columns`에 `date`가 들어감 | `if c not in ['date', target_column]` 확인 |
| `Input 0 of layer ... expected shape (None, 96, 6), found (None, 119, 1)` | fit 입력 리스트 순서가 반대 | `model.fit([X_enc, X_dec], ...)`: 모델 정의 `[encoder_inputs, decoder_inputs]` 순서와 같게 |
| `TypeError: DecoderBlock.call() missing 1 required positional argument: 'encoder_outputs'` | decoder 블록에 encoder 출력을 안 넘김 | `decoder1(dec, encoder_outputs)` |
| cross-attention 출력 길이가 96으로 나옴 | `query`와 `value`를 바꿔 넣음 | `query=x`(decoder), `key=value=encoder_outputs` |
| inference 결과가 학습 안 된 것처럼 엉망 | inference용 decoder를 **새 레이어**로 만듦 | 학습에 쓴 레이어 객체(`decoder_projection`, `decoder_position`, `decoder1`, `decoder2`, `residual_head`)를 재사용 |
| `encoded_context_input` shape 오류 | EMBED_DIM을 바꾼 뒤 셀 10을 다시 안 돌림 | `keras.Input(shape=(CONTEXT_LEN, EMBED_DIM))` 셀 재실행 |
| `inverse_transform` 오류 `expecting 6 features` | `aux_scaler`로 OT를 복원 | OT 복원은 `ot_scaler` |
| 평가 MAE가 0.2 근처 (°C 같지 않음) | 표준화 단위 값을 °C로 착각 | `ot_scaler.inverse_transform` 후 계산한 값이 °C |
| OOM | 추론 배치 512 | `EVAL_BATCH_SIZE = 256` 또는 128 |
| `@tf.function` 함수가 변형 후에도 예전 길이로 동작 | 전역 `CONTEXT_LEN`, `PRED_LEN`을 추적 시점에 고정 | 함수 정의 셀 다시 실행 |
| `model.save` / `load_model`에서 Lambda, 사용자 레이어 오류 | Keras 3 직렬화 제한 | `save_weights` / `load_weights` 사용 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-10. [시계열 Patch] 자주 나는 오류와 해결 (Patch Transformer)

| 증상 | 원인 | 해결 |
|---|---|---|
| `Incompatible shapes: [64,24] vs [64,24,1]` 또는 손실이 이상하게 큼 | FS1에서 `y_train_res` (N,24,1)을 그대로 넣음 | `y_train_res[..., 0]` → (N, 24) |
| `expected shape=(None, 11, 16), found shape=(None, 96, 1)` | patch 변환 없이 `X_train` 투입 | `create_patches(X_train, ...)` 결과 사용 |
| `expected shape=(None, 11, 16), found (None, 7, 11, 16)` | FS2에서 CI 변환을 빠뜨림 | `to_channel_independent_inputs` 후 `X_train_ci` 사용 |
| 학습은 되는데 OT 성능이 엉망 | CI 변환에서 y를 transpose 없이 reshape → X, y 짝이 어긋남 | `np.transpose(y_res, (0, 2, 1)).reshape(B*C, H)` |
| 예측 복원 후 채널이 섞임 | `pred_ci.reshape(B, H, C)`로 바로 reshape | `reshape(B, C, H)` 후 `transpose(0, 2, 1)` |
| `ValueError: X has 1 features, but StandardScaler is expecting 7` | FS2 7열 scaler로 OT만 `inverse_transform` | `y * scaler.scale_[OT_IDX] + scaler.mean_[OT_IDX]` |
| `NameError: name 'display' is not defined` | Colab/Jupyter 밖에서 실행 | `print(results.round(4))` 또는 `from IPython.display import display` |
| FS3 결과가 수십 °C씩 틀림 | RevIN 역변환에 train_mean/std 사용 | test는 `test_mean`, `test_std` (같은 윈도우의 통계) |
| FS3 Normalized 값이 FS1/FS2와 비교 불가 | RevIN 공간 값으로 지표 계산 | 원래 단위로 복원 후 `report_scaler`(train global) 기준으로 다시 정규화 |
| `RuntimeWarning: divide by zero` (RevIN) | 윈도우 안 값이 모두 같아 분산 0 | `eps`(1e-5) 더하기 (노트북 방식) |
| PATCH_LEN을 바꿨는데 `create_patches` 결과 개수가 이상 | 함수가 전역 `LOOKBACK` 사용, `N_PATCHES` 재계산 안 함 | `N_PATCHES = (LOOKBACK − PATCH_LEN) // STRIDE + 1` 다시 실행 |
| `LearnedPositionalEmbedding` 인덱스 오류 | PE `max_len`(11)보다 patch 수가 많음 | `LearnedPositionalEmbedding(N_PATCHES, EMBED_DIM)`로 새로 만들기 |
| OOM (FS2/FS3) | 학습 샘플 84,525개, predict 배치 512 | `batch_size` 줄이기, `model.predict(..., batch_size=256)` |
| Drive 경로 오류 `Path(...)` | Drive 미마운트 | GitHub raw URL 문자열로 `pd.read_csv` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-11. [I-JEPA] 자주 나는 오류와 해결 (I-JEPA)

**검색 키워드:** 오류, 에러, extract_patches 4D, set_weights 오류, Unknown variable, None gradient, Keras 3, dtype

| 증상 / 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `extract_patches` 에서 `input must be 4-dimensional` | 흑백 (N, 28, 28) 또는 이미지 1장 (32, 32, 3) 을 넣음 | `np.expand_dims(x, -1)` 또는 `x[None]`, `x[:1]`로 배치 축 유지 |
| `ValueError: You called set_weights(weights) on layer ... with a weight list of length 0` 류 | 서브클래싱 모델을 호출(build)하기 전에 `set_weights` | 셀 7처럼 dummy 입력으로 한 번씩 호출 후 복사 |
| `Layer ... weight shape (48, 64) is not compatible with provided weight shape (16, 64)` | 데이터셋/patch 크기를 바꾸고 모델을 다시 안 만듦 | 상수 수정 → patchify, 클래스, 셀 7 모두 다시 실행 |
| `KeyError: The optimizer cannot recognize variable ...` (Keras 3) | 모델을 새로 만든 뒤 예전 optimizer를 재사용 | 모델을 다시 만들면 `optimizer = keras.optimizers.Adam(...)`도 다시 만듦 |
| `No gradients provided for any variable` | `variables`에 target encoder를 넣었거나 loss가 GradientTape 밖에서 계산됨 | `compute_jepa_loss` 호출을 `with tf.GradientTape()` 안에 둠, variables는 online + predictor |
| `InvalidArgumentError: indices[...] = 64 is not in [0, 64)` | block이 grid를 벗어남 (`TARGET_BLOCK > GRID_SIZE`), 또는 GRID 바꾸고 함수 기본값 그대로 | `sample_block_indices(grid_size=GRID_SIZE, block_size=...)` 인자를 맞춤, block ≤ grid |
| `Cannot convert ... uint8 ... to float32` / Dense dtype 오류 | `/255.0` 전처리 없이 uint8을 넣음 | `astype("float32") / 255.0` |
| EMA `assign` 에서 shape 불일치 | 두 encoder 구조(EMBED_DIM, depth)가 다르거나 weights 순서가 다름 | 같은 인자로 두 encoder 생성, 같은 순서로 build |
| loss가 거의 0, cosine이 거의 1에 바로 도달 | 붕괴(collapse) 또는 m이 너무 작음 | `stop_gradient` 확인, EMA m을 0.99~0.999로, predictor가 target pixel을 보지 않는지 확인 |
| 학습이 매우 느림 | eager 루프 + `float(loss)` 동기화, CPU 런타임 | 런타임 → 런타임 유형 변경 → GPU, 6-13 참고의 `tf.function` 사용 |
| `from_logits` 경고, 정확도 이상 | Dense(10)에 softmax를 붙이고 `from_logits=True` | 둘 중 하나만: logits + `from_logits=True` (노트북 방식) |
| `NameError: all_indices` | 셀 7을 건너뛰고 셀 8 이후 실행 | 셀 순서대로 실행 (`extract_features`도 전역 `all_indices` 사용) |
| `ValueError` from `y_train` shape (N,1) | `squeeze()` 빠짐 | `y_train = y_train.squeeze()` (sparse CE는 (N,)도 (N,1)도 되지만 인덱싱/비교에서 문제) |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-12. [VLM] 자주 나는 오류와 해결 (HuggingFace 로딩, CUDA, dtype, Florence 후처리)

**검색 키워드:** 오류, ModuleNotFoundError clip, AutoModelForMultimodalLM ImportError, trust_remote_code, sentencepiece, CUDA out of memory, device mismatch, Half Float, 403 Forbidden, UnidentifiedImageError, context length 77

| 증상 / 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `ModuleNotFoundError: No module named 'clip'` 또는 `clip.load` 없음 | `pip install clip`(다른 패키지) 설치, 또는 설치 셀 안 돌림 | `!pip install -q "git+https://github.com/openai/CLIP.git"` |
| `ImportError: cannot import name 'AutoModelForMultimodalLM'` | Colab 기본 transformers가 오래됨 | `!pip install -q -U transformers accelerate` 후 **런타임 → 세션 다시 시작**, 다시 import |
| (위 해결 후에도 Florence 로딩 실패) | 버전 조합 문제 | `print(transformers.__version__)` 확인. 참고: 예전 방식은 `AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)` (+ `pip install timm einops`)이며 환경에 따라 동작이 다르므로 노트북 방식이 우선 |
| `trust_remote_code` 확인 질문 / `ValueError: ... requires you to execute the configuration file` | repo 사용자 코드 허용 필요 | `from_pretrained(..., trust_remote_code=True)` (processor, model 둘 다) |
| `SiglipTokenizer requires the SentencePiece library` | sentencepiece 미설치 | `!pip install -q sentencepiece protobuf` 후 세션 재시작 |
| SigLIP 점수가 이상하게 낮거나 순위가 이상함 | `padding="max_length"` 빠짐 | processor 호출에 `padding="max_length"` 넣기 |
| `RuntimeError: Expected all tensors to be on the same device` | 모델은 cuda, 입력은 cpu (또는 반대) | `processor(...).to(device)` / Florence는 `.to(model.device)` |
| `RuntimeError: Input type (float) and bias type (c10::Half) should be the same` | 모델 fp16, 입력 fp32 | `inputs.to(device, torch.float16)` (BatchFeature는 실수 텐서만 변환) |
| `torch.cuda.OutOfMemoryError: CUDA out of memory` | 모델 여러 개 동시에 올림, large 모델 | 안 쓰는 모델 `del model; import gc; gc.collect(); torch.cuda.empty_cache()`, fp16, base 모델, 배치 줄이기 |
| `HTTPError: 403 Forbidden` (pexels 등) | 사이트가 스크립트 요청 차단 | `requests.get(url, headers={"User-Agent": "Mozilla/5.0"})` 또는 다른 URL, 업로드 방식(3-13) |
| `PIL.UnidentifiedImageError: cannot identify image file` | URL이 이미지 파일이 아니라 웹페이지(HTML) | 이미지 우클릭 → "이미지 주소 복사"로 `.jpg/.png` 직접 주소 사용, 11-2 (b) 함수로 content-type 확인 |
| `ValueError: ... too long for context length 77` | CLIP 텍스트 77 token 초과 | `clip.tokenize(texts, truncate=True)` 또는 문장 줄이기 |
| 채널 오류 (RGBA 4채널, 흑백 1채널) | PNG 투명 채널, 흑백 이미지 | `.convert("RGB")` 항상 붙이기 |
| Florence `bboxes`가 빈 리스트 / 좌표 이상 | `skip_special_tokens=True`로 decode해서 `<loc_k>` token이 지워짐 | `batch_decode(..., skip_special_tokens=False)` (노트북 방식) |
| Florence `KeyError: '<OD>'` | `post_process_generation(task=)`와 꺼내는 키가 다름 | 결과 dict 키 = 넘긴 task 문자열 그대로 |
| Florence grounding이 엉뚱함 | task token과 문구 사이에 공백 등 형식 오류, task 철자 오류 | `"<CAPTION_TO_PHRASE_GROUNDING>" + "dog"`, task 이름 철자 확인(꺾쇠 포함) |
| BLIP 답에 `[SEP]` 등 특수 토큰 출력 | `skip_special_tokens` 빠짐 | `decode(out[0], skip_special_tokens=True)` |
| `generate` 경고: `do_sample is False but temperature is set` | greedy인데 temperature 지정 | `do_sample=True`로 하거나 temperature 제거 |
| `num_return_sequences has to be smaller or equal to num_beams` | beam 수보다 많은 문장 요청 | `num_beams ≥ num_return_sequences` 또는 `do_sample=True` |
| 모델 다운로드가 느리거나 `HF_TOKEN` 경고 | 익명 다운로드 (공개 모델이라 경고만) | 무시해도 됨. 막히면 런타임 재시작 후 다시 실행 |
| CPU 런타임에서 매우 느림 | GPU 미사용 | 런타임 → 런타임 유형 변경 → T4 GPU, 이후 **모든 셀 다시 실행** |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-13. [VAE] 자주 나는 오류와 해결 (VAE)

**검색 키워드:** VAE 오류, VAE error, NotImplementedError call, not built, KL nan, loss nan, shape mismatch decoder, Sampling custom_objects, validation_data

| 증상 / 에러 메시지 | 원인 | 해결 |
|---|---|---|
| `vae.predict(x)` 또는 `vae(x)` 에서 `NotImplementedError` / `Model.call()` 관련 에러 | `VAE` 클래스에 `call`이 없음 (노트북은 train_step, test_step만 정의) | 예측은 `encoder.predict`, `decoder.predict`를 따로 씀. 꼭 필요하면 아래 `call` 추가 |
| `vae.summary()` 에서 "This model has not yet been built" | 서브클래스 모델은 호출 전에는 shape를 모름 | `encoder.summary()`, `decoder.summary()`로 확인 |
| 손실이 음수가 되거나 이상하게 큼 | 입력을 255로 안 나눔 (BCE는 정답이 0~1이어야 함) | `x.astype("float32") / 255.0` |
| `kl_loss`가 `nan`/`inf` | `exp(z_log_var)`가 너무 큼 (학습률 큼, 초반 폭주) | 학습률 낮추기, 또는 `z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)` 를 compute_losses 첫 줄 뒤에 추가 |
| `ValueError: Input 0 of layer "decoder" is incompatible ... expected shape=(None, 10), found shape=(225, 2)` | LATENT_DIM을 바꿨는데 2D grid/산점도 코드를 그대로 씀 | 12-8-2의 PCA, 차원 고정 grid 사용 |
| `Exception encountered when calling Reshape ... total size` | 데이터 크기를 바꿨는데 `Dense(28*28)`, `Reshape((28,28,1))`를 그대로 둠 | `Dense(H*W*C)`, `Reshape((H, W, C))`로 맞춤 |
| reconstruction loss가 수백이 아니라 0.1 근처 | `keras.losses.BinaryCrossentropy()`(클래스, 전체 평균)를 씀 | 노트북처럼 `keras.losses.binary_crossentropy` 함수 + `reduce_sum(axis=(1,2))` |
| `reduce_sum(bce, axis=(1, 2))` 에서 axis 에러 | 입력을 (B, 784)로 펴서 넣어 bce가 (B,)가 됨 | 펴진 입력이면 BCE가 이미 평균된 상태 → `binary_crossentropy(x, x_hat) * 784` 또는 입력을 (B,28,28,1)로 유지 |
| 진행 막대의 loss가 epoch마다 리셋되지 않고 계속 이어짐 | `metrics` property를 빼먹음 | `@property def metrics(self): return [...]` 추가 |
| KL annealing 콜백에서 β를 바꿨는데 효과 없음 | β를 파이썬 float로 둬서 그래프에 상수로 굳음 | `tf.Variable` + `.assign()` (12-8-4) |
| `load_model` 에서 `Unknown layer: 'Sampling'` | 사용자 정의 레이어 | `custom_objects={"Sampling": Sampling}` 또는 클래스 위에 `@keras.saving.register_keras_serializable()` |
| `save_weights` 에서 "filename must end in `.weights.h5`" | Keras 3 규칙 | 파일명을 `xxx.weights.h5` |
| `AttributeError: module 'keras' has no attribute ...` / `tf_keras` 객체와 섞임 에러 | `import keras`(Keras 3)와 `tf_keras`(Keras 2)를 섞음 | 한 노트북에서는 `from tensorflow import keras` 하나로 통일 (TF 2.16+에서는 Keras 3) |
| 학습이 너무 느림 | Colab CPU 런타임 | 런타임 → 런타임 유형 변경 → GPU. Dense VAE는 CPU로도 epoch당 수 초~수십 초 |

`VAE`에 `call`을 추가하는 법 (노트북에는 없음, `vae.predict(x)`로 복원 이미지를 바로 얻고 싶을 때):

```python
class VAEWithCall(VAE):
    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z_mean, training=training)    # 평균 μ로 결정적 복원

vae = VAEWithCall(encoder, decoder, name="vae")
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
history = vae.fit(x_train, validation_data=x_test, epochs=EPOCHS, batch_size=BATCH_SIZE)
recon = vae.predict(x_test[:10], verbose=0)   # (10, 28, 28, 1)
```

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-14. [GAN] 자주 나는 오류와 해결 (DCGAN, ProGAN)

**검색 키워드:** GAN 오류, LeakyReLU alpha negative_slope, from_logits, tf.function 변수 생성 에러, optimizer 공유 에러, retracing, mode collapse, D loss 0, tensorflow_hub 오류, hub.KerasLayer Keras 3, tfhub.dev, imshow clip 경고

**DCGAN**

| 증상 / 에러 메시지 | 원인 | 해결 |
|---|---|---|
| `TypeError: LeakyReLU.__init__() got an unexpected keyword argument 'negative_slope'` | TF 2.15 이하(Keras 2)에서는 인자 이름이 `alpha` | `layers.LeakyReLU(alpha=0.2)`. 반대로 Keras 3에서 `alpha=`를 쓰면 경고 또는 에러 → `negative_slope=0.2` |
| `ValueError: tf.function only supports singleton tf.Variables created on the first call` | `train_step` 안에서 모델이나 옵티마이저를 새로 만듦, 또는 모델을 새로 만든 뒤 예전 `@tf.function`을 재사용 | 모델, 옵티마이저는 함수 밖에서 만들고, 모델을 새로 만들면 `train_step`도 다시 정의 (13-7 1번의 `run_dcgan`처럼) |
| `KeyError` / `ValueError: Unknown variable ...` (옵티마이저) | G와 D가 옵티마이저 하나를 같이 씀 (Keras 3 옵티마이저는 처음 본 변수 목록으로 build됨) | 노트북처럼 `generator_optimizer`, `discriminator_optimizer` 두 개 |
| 학습 첫 epoch 끝에서 느려지거나 retracing 경고 | 마지막 배치 크기가 달라 tf.function이 다시 trace | `.batch(BATCH_SIZE, drop_remainder=True)` (노트북 설정) |
| D loss가 0 근처, G loss가 계속 커짐 | D가 너무 강함 (G 기울기 소실) | label smoothing(13-8-4), D 학습률 낮추기, Dropout 유지, G를 더 자주 업데이트 |
| 생성 이미지가 모두 같은 숫자 / 거의 같은 이미지 | mode collapse | 13-7 5번으로 확인. 학습률 낮추기, batch 크기 조정, epoch 더 학습, 재시작(seed 변경) |
| 생성 이미지가 전부 회색 또는 반전된 것처럼 보임 | 실제 데이터를 [0,1]로 넣었는데 G는 tanh(-1~1) / imshow에 vmin, vmax 누락 | 데이터 `(x - 127.5) / 127.5`, 표시할 때 `vmin=-1, vmax=1` 또는 `(img + 1) / 2` |
| D에 `activation="sigmoid"`를 넣었더니 학습이 안 됨 | `from_logits=True`와 이중 sigmoid | sigmoid를 빼거나 `BinaryCrossentropy(from_logits=False)` |
| `ValueError: Input 0 of layer "Discriminator" is incompatible ... expected shape=(None, 28, 28, 1), found shape=(None, 32, 32, 3)` | 데이터를 CIFAR로 바꾸고 D 입력 shape를 그대로 둠 | 13-8-2처럼 G, D 둘 다 바꿈 |
| `Reshape` 에러 "total size of new array must be unchanged" | Dense 출력 수와 Reshape 크기가 다름 | `Dense(h * w * c)` ↔ `Reshape((h, w, c))` |
| G 출력이 28이 아니라 다른 크기 | Conv2DTranspose `padding="valid"` 또는 stride 다름 | `padding="same"`, `strides=2` (7→14→28) |
| `fixed_noise`의 shape가 G 입력과 안 맞음 | LATENT_DIM을 바꾸고 fixed_noise를 다시 안 만듦 | `fixed_noise = tf.random.normal([16, LATENT_DIM], seed=SEED)` 재실행 |
| CPU에서 epoch당 수 분 | Colab CPU | 런타임 유형 GPU. 시험 시간이 부족하면 `EPOCHS`를 줄이고 그 사실을 답안에 적기 |
| `float(gen_loss)` 가 느림 | 매 step GPU → CPU 복사 | 그대로 둬도 됨 (노트북 방식). 빠르게 하려면 `keras.metrics.Mean`에 누적 |

**ProGAN**

| 증상 / 에러 메시지 | 원인 | 해결 |
|---|---|---|
| `ModuleNotFoundError: No module named 'tensorflow_hub'` | 미설치 | `!pip install -q tensorflow-hub` 후 import |
| `ModuleNotFoundError: No module named 'tf_keras'` (import tensorflow_hub 때) | TF 2.16+에서 tensorflow_hub는 Keras 2 패키지 `tf_keras`가 필요 | `!pip install -q tf-keras` 후 런타임 재시작 (Colab에는 보통 설치되어 있음) |
| `ValueError: Only instances of keras.Layer can be added to a Sequential model` / `hub.KerasLayer`를 Keras 3 모델에 넣을 때 타입 에러 | `hub.KerasLayer`는 Keras 2(`tf_keras`) 레이어라 Keras 3 `keras.Sequential`에 넣을 수 없음 | 노트북처럼 **모델에 넣지 말고 `module(z)`로 직접 호출**, 또는 13-13-1의 `hub.load(...).signatures["default"]` |
| tfhub.dev URL 다운로드 실패, 리다이렉트 관련 에러 | tfhub.dev 모델은 Kaggle Models로 옮겨져 리다이렉트됨 (네트워크, 버전 문제) | 런타임 재시작 후 재시도, `pip install -U tensorflow-hub`, 13-13-1 방식으로 시도 |
| `ValueError: cannot reshape array of size 393216 into shape (128,128,3)` | 배치가 8장인데 `.reshape(128, 128, 3)` | 한 장씩 `images[i]` 또는 `images.numpy()[i]`. reshape는 B=1일 때만 |
| `Clipping input data to the valid range for imshow with RGB data ([0..1] for floats...)` 경고 | 출력에 0~1을 살짝 벗어난 값 | `np.clip(img, 0, 1)` (경고일 뿐 실행은 됨) |
| 입력 shape 에러 (expected 512) | z를 (512,)처럼 1차원으로 넣거나 100차원으로 넣음 | 반드시 (B, 512) float32 → `tf.random.normal([1, 512])` |
| 같은 seed인데 이미지가 바뀜, 보간 시작 이미지가 "Seed 12345" 그림과 다름 | `tf.random.normal(seed=...)`의 내부 카운터 (같은 seed로 두 번째 호출하면 다른 값) | `tf.random.stateless_normal([1, 512], seed=[s, 0])` (13-13-3) |
| GPU 메모리 부족 (OOM) | 한 번에 너무 많은 z (예: 256장) | 16~32장씩 나눠 호출 |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 13-15. [VQ-VAE] 자주 나는 오류와 해결 (VQ-VAE)

**검색 키워드:** 오류, 에러, IndexError recon, shape mismatch decoder, Conv2D 3차원 입력, add_loss, codebook collapse, tab20 색, int dtype

| 증상 / 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `IndexError: index 10 is out of bounds` (셀 10) | `sample_id ≥ 10`인데 셀 9의 `recon`은 앞 10장뿐 | `n`을 키우거나 `decode_token_maps(token_map[None])[0]`로 복원 (11-17 과제 1) |
| `ValueError: Input 0 of layer "encoder" is incompatible ... expected ndim=4, found ndim=3` | `expand_dims` 누락, 또는 `x_test[0]`처럼 배치 축 없이 넣음 | `np.expand_dims(x, -1)`, `x_test[i:i+1]` 슬라이싱 |
| decoder에서 `expected shape=(None, 7, 7, 32), found shape=(7, 7, 32)` | token map (7, 7)을 배치 축 없이 decode | `edited_tokens[None, ...]` 처럼 (1, 7, 7)로 |
| `Incompatible shapes` / decoder 입력 채널 오류 | `LATENT_DIM`을 바꾸고 encoder/decoder/quantizer 일부만 다시 만듦 | 상수 변경 후 셀 3~6 모두 다시 실행 |
| `InvalidArgumentError: indices[...] = 64 is not in [0, 64)` | token 값이 `NUM_CODES` 이상 (직접 만든 map, `randint(high=NUM_CODES+1)`) | 값 범위 0 ~ NUM_CODES−1, `np.random.randint(0, NUM_CODES, ...)` |
| `TypeError: Value passed to parameter 'indices' has DataType float32` | token map을 float로 만듦 | `.astype(np.int32)` 또는 `tf.convert_to_tensor(..., dtype=tf.int32)` (decode_token_maps가 처리) |
| loss가 이상하게 큼 / val_loss가 MSE보다 큼 | `add_loss`의 VQ 손실이 total에 포함됨 (정상) | 순수 재구성은 6-19 참고처럼 따로 계산 |
| `Used codes`가 매우 적음 (예: 10/64) | codebook collapse (초기 codebook이 encoder 출력 범위와 멀거나 lr 큼) | 14-14-7 dead code 재초기화, lr 낮추기, β 조정, epoch 늘리기 |
| token map 그림에서 다른 번호가 같은 색 | `cmap="tab20"`은 20색 반복 | `cmap="viridis", vmin=0, vmax=NUM_CODES-1` 또는 숫자 표시 (7-34) |
| 모델 다시 불러올 때 `Unknown layer: VectorQuantizer` | 사용자 정의 레이어 직렬화 정보 없음 | `save_weights`/`load_weights` 또는 `get_config` + `custom_objects` (14-14-10) |
| `NameError: recon` / `tokens_a` | 셀 순서 건너뜀 | 셀 9 → 10, 셀 14 → 15 순서로 실행 |
| tf.keras 2.x에서 `add_loss` 관련 경고/오류 | Keras 버전 차이 | Colab 기본(Keras 3)에서는 그대로 동작. 오류 시 `import keras` 대신 `from tensorflow import keras`로 통일 (혼용 금지) |
| GPU 메모리 부족 (prior 학습, CIFAR-10) | 배치 큼 | `batch_size` 줄이기, `encoder.predict(..., batch_size=256)` |

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

---

## 14. 꼭 기억할 것, 시험 전 체크리스트

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-1. 시험 전 체크리스트 (기말)

**시작할 때**
- [ ] Colab 새 노트북, **런타임 → 런타임 유형 변경 → T4 GPU**
- [ ] AI 기능 끄기: **도구 → 설정 → AI 지원** → '생성형 AI 기능 숨기기' 체크, '인라인 완성 표시' 체크 해제
- [ ] 2장 import 실행, GPU 확인
- [ ] HuggingFace 모델을 쓰는 문제면 **모델 로딩 셀부터 먼저 실행** (다운로드 시간)

**문제를 받으면**
- [ ] 어느 실습의 변형인지 찾기: 맨 위 **실습별 바로가기** 표에서 실습 줄을 찾음
- [ ] 그 실습의 **전체 코드**(9장)를 통째로 붙여넣고, 문제에서 바뀐 부분만 **변형 출제 대비**(10장)를 보고 고치기
- [ ] 문제에서 val을 나누라고 하면 `validation_split` 대신 `validation_data=(X_val, y_val)` (1장)
- [ ] 분류 문제는 y를 스케일링하지 않기, 회귀는 y를 스케일링했으면 `inverse_transform`으로 원래 단위 지표 출력
- [ ] 데이터 shape 출력해서 확인 (`print(x_train.shape, y_train.shape)`)
- [ ] 라벨 형태 ↔ 손실 짝 (정수 → sparse, 원핫 → categorical, 회귀 → mse/mae)
- [ ] 시계열은 시간 순서 분할 + train으로만 scaler fit

**학습할 때**
- [ ] 처음엔 `epochs`를 작게(1~2) 돌려서 오류 없는지 확인 → 그다음 문제 조건대로
- [ ] `EarlyStopping(restore_best_weights=True)` 쓸지 문제 조건 확인
- [ ] 결과 출력 형식이 문제에서 요구한 그대로인지 (소수점, 단위, 그래프 제목)

**제출 전**
- [ ] 요구한 출력(정확도, 손실, 그래프, 생성 이미지)이 셀 출력에 남아 있는지
- [ ] 노트북 저장 (`Ctrl+S`), 파일 이름 규칙 확인

**헷갈리기 쉬운 것 (기말 범위)**
- Conv2D 출력 크기 = (N − F + 2P) / S + 1, `padding='same'` + stride 1 이면 크기 유지
- GAP(`GlobalAveragePooling2D`)는 (H, W, C) → (C,), 학습 파라미터 0개
- Embedding 입력은 정수 인덱스 (N, maxlen), 출력은 (N, maxlen, embed_dim)
- `MultiHeadAttention(num_heads, key_dim)` 호출은 `mha(query, value, key)` 순서이고, self-attention은 `mha(x, x)`
- causal mask: 디코더가 미래 시점을 못 보게 (`use_causal_mask=True`)
- VAE 손실 = 재구성 손실 + KL, 샘플링은 z = μ + σ·ε (reparameterization)
- GAN: D 학습 때 진짜=1, 가짜=0 / G 학습 때 가짜에 라벨 1 (non-saturating), D 가중치는 G 학습 때 고정
- VQ-VAE: 인코더 출력 → 코드북에서 가장 가까운 벡터로 교체, straight-through로 기울기 전달

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-2. [CNN] 꼭 기억할 것 (CNN, transfer learning summary)

**검색 키워드:** 꼭 기억, 요약, 정리, 핵심

- 전처리 3종: `astype("float32") / 255.0`, `to_categorical(y, 10)`, CNN 입력은 `reshape(-1, 28, 28, 1)` (FC는 `reshape(-1, 784)`). CIFAR-10은 이미 `(N, 32, 32, 3)`이고 라벨은 `(N, 1)`.
- 원핫 라벨 ↔ `categorical_crossentropy`, 정수 라벨 ↔ `sparse_categorical_crossentropy`, 출력은 `Dense(10, softmax)`.
- Basic CNN(valid, 28→26→24→12, Flatten 9216, 1,200,074) vs Deeper CNN(same, 28→14→7, Flatten 6272, 897,130): **층이 많아도 pooling으로 Flatten을 줄이면 파라미터가 줄어든다.**
- Conv → BN → ReLU 순서, BN 앞 conv는 `use_bias=False`, Conv 출력 크기 O = ⌊(I + 2P − K)/S⌋ + 1.
- 학습 설정: `validation_split=0.25`(뒤 25%), epoch 30, batch 200(FC, Basic) / 128(Deeper), EarlyStopping(`restore_best_weights=True`), ModelCheckpoint(`.keras`), ReduceLROnPlateau(factor 0.5, min_lr 1e-5).
- PDF 결과: FC 0.9798 < Basic CNN 0.9883 < Deeper CNN 0.9937.
- 오분류 분석: `y_pred = argmax(predict)`, `np.where(y_pred != y_true)[0]`, 4×5 격자 `True | Pred`. Fashion-MNIST는 Shirt, T-shirt/top, Pullover, Coat끼리 많이 헷갈린다.
- 전이학습: `EfficientNetB3(weights="imagenet", include_top=False)` + `base.trainable = False`(stage 1, 슬라이드) → GAP + Dense 헤드 학습 → 뒤쪽 층만 풀고 BN 동결, lr 1e-5로 **재컴파일** 후 미세조정(stage 2). EfficientNet 입력은 0~255 그대로.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-3. [CIFAR-10 TensorBoard] 꼭 기억할 것 (TensorBoard)

**검색 키워드:** 꼭 기억, TensorBoard 요약

- 콜백 3줄: `log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")` → `tensorboard_cb = TensorBoard(log_dir=log_dir, histogram_freq=1)` → `fit(..., callbacks=[tensorboard_cb, early_stopping, checkpoint])`.
- 실행 2줄 (학습 후, Colab 셀): `%load_ext tensorboard`, `%tensorboard --logdir logs/fit` (두 번째부터 `%reload_ext`).
- 시각을 붙인 폴더 = 실행마다 새 run → TensorBoard에서 run끼리 비교.
- 탭: Scalars(loss, accuracy), Graphs(모델 그래프), Histograms/Distributions(`histogram_freq=1` 필요), Time Series(run 비교).
- 과적합 시작 = validation loss 최저점 epoch, `np.argmin(history.history["val_loss"]) + 1`.
- CIFAR-10: `(50000, 32, 32, 3)`, 라벨 `(50000, 1)` → 원핫 `(50000, 10)`, 시각화 제목은 `class_names[int(y_train[i, 0])]`, `imshow`는 cmap 없이.
- 모델: [Conv32-BN-ReLU ×2, Pool, Dropout 0.25] → [Conv64 ×2, Pool, Dropout 0.25] → Flatten 4096 → Dense 128 → Dropout 0.5 → Dense 10, Total 591,850 params. 학습 `validation_split=0.25, epochs=30, batch_size=128`, EarlyStopping patience 8.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-4. [LSTM 텍스트] 꼭 기억할 것 (IMDB LSTM)

1. **Token ID는 크기에 의미가 없는 vocabulary index**이고, `Embedding(V, d)`가 E ∈ ℝ^(V×d)의 행을 꺼내 학습 가능한 벡터로 바꿉니다 (파라미터 V×d).
2. `pad_sequences(..., maxlen=200, padding="post", truncating="post")`로 `(N, 200)`을 만들고, post padding이면 `Embedding(..., mask_zero=True)`로 0을 무시합니다.
3. `LSTM(32)`는 기본으로 **마지막 hidden state** `(batch, 32)`만 반환합니다. 층을 쌓거나 풀링하려면 `return_sequences=True`.
4. 이진 분류는 `Dense(1, sigmoid)` + `binary_crossentropy`, 다중 분류(Reuters 46)는 `Dense(46, softmax)` + `sparse_categorical_crossentropy`.
5. LSTM 파라미터 = 4(DH + H² + H), GRU = 3(DH + H² + 2H), SimpleRNN = DH + H² + H, Bidirectional은 2배. `MAX_LEN`은 파라미터 수와 무관합니다.
6. LSTM은 cₜ = fₜ⊙cₜ₋₁ + iₜ⊙c̃ₜ 의 덧셈 경로로 Vanilla RNN의 기울기 소실을 완화합니다.
7. 16강 교안 결과: Test accuracy 0.8522, Test loss 0.3587.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-5. [Transformer 텍스트] 꼭 기억할 것 (Transformer text)

1. 흐름: **Token + Position Embedding → Encoder(MHSA → Add&Norm → FFN → Add&Norm) → Masked Max Pooling → Dropout → Classifier**.
2. Self-attention은 순서를 모르므로 **위치 임베딩**을 토큰 임베딩에 더합니다 (`Embedding(max_len, d)` + `keras.ops.arange`).
3. **Padding mask**: `mask_zero=True`/`compute_mask`로 `(B, T)` mask를 만들고, attention에는 `expand_dims(mask, 1)` → `(B, 1, T)`, pooling에서는 PAD를 −1e9로 바꿔 제외합니다.
4. `key_dim = embed_dim // num_heads` (32 // 2 = 16), attention score shape `(B, heads, T, T)`.
5. **같은 인코더, 다른 classifier**: IMDB `Dense(1, sigmoid)` + BCE, Reuters `Dense(46, softmax)` + sparse CCE.
6. Lab4 PDF 결과: IMDB **0.8482**, Reuters **0.7729**. IMDB는 epoch 2 이후 val loss 증가로 조기 종료.
7. 파라미터 대부분은 토큰 임베딩(320,000)입니다. 인코더 블록 하나는 8,544개.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-6. [ViT 전이학습] 꼭 기억할 것 (ViT 전이학습)

1. 흐름: **CIFAR-10 32×32 → processor(224×224, mean/std 0.5, 채널 우선) → 사전학습 ViT-Base/16 → 새 10-class head → 작은 lr(5e-5)로 3 epoch fine-tuning**.
2. ViT: 224×224를 16×16 패치 **196개** + [CLS] = **197 토큰**, 768차원, 12층. 분류는 [CLS] 출력으로.
3. `from_pretrained(checkpoint, num_labels=10, ignore_mismatched_sizes=True, use_safetensors=False)`: 백본은 유지, 헤드만 새로 초기화, TF `tf_model.h5` 사용.
4. HF 모델 출력은 **logits** → `SparseCategoricalCrossentropy(from_logits=True)`, 예측은 `argmax(logits)`.
5. fixed_v2 핵심 수정: **버전 고정**(`transformers==4.57.1`, `tf-keras`), **`TF_USE_LEGACY_KERAS=1`을 tensorflow import 전에**, `ignore_mismatched_sizes`, `use_safetensors=False`, shuffle/prefetch.
6. 설치 후 **런타임 재시작**. 이 세션에서는 Keras 3 코드(4장, 6장)를 같이 돌리지 않습니다.
7. 노트북과 PDF 모두 결과 수치가 없습니다. 1,000장, 3 epoch라 성능 경쟁 실험이 아닙니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-7. [IK Transformer] 꼭 기억할 것 (Transformer IK)

1. **연속값 입력은 `Embedding` 대신 `Dense(EMBED_DIM)` projection** (6 → 64), 위치는 **sinusoidal PE**(파라미터 0)로 더합니다.
2. 데이터는 시계열이 아니지만 **시간 순서 분할 70/15/15**, **scaler는 train에만 fit**, **윈도우는 분할마다 따로** (train/test 윈도우 겹침 방지).
3. `create_sequences`: X[i : i+30] → Y[i+29] (마지막 시점 정답), 개수 N − 30 + 1.
4. Many-to-one: 인코더 출력 `(B, 30, 64)`에서 **`x[:, -1, :]` 마지막 토큰**만 회귀 헤드(Dense 64 → Dense 6)에 넣습니다.
5. 평가는 **`scaler_Y.inverse_transform` 후 rad 단위 MAE**, 관절별로 `np.mean(np.abs(Y_true − Y_pred), axis=0)`.
6. PDF 결과: overall **1.2858**, q3 0.0696(최소) ~ q6 3.4395(최대). Train loss는 감소, val loss는 초기 이후 증가 → **overfitting**.
7. 설정: EMBED 64, heads 4, FFN 128, 블록 2, Adam 1e-4, MSE, batch 64, patience 10, 파라미터 71,942.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-8. [시계열 Decoder] 꼭 기억할 것 (Decoder-only 시계열)

1. Decoder 입력은 **과거 96 + 정답 미래 앞 23 = 119**, target은 **한 칸 밀린 미래 24**입니다. 손실은 마지막 24개 위치(95~118)에서만 계산합니다.
2. `use_causal_mask=True`로 위치 i는 0~i만 봅니다. 그래서 teacher forcing으로 정답을 입력에 넣어도 누수가 없고, 추론 때 버퍼 뒤쪽을 0으로 채워도 됩니다.
3. 추론은 **24번 반복**: 출력 위치 `CONTEXT_LEN − 1 + step`을 읽고, 입력 위치 `CONTEXT_LEN + step`에 씁니다.
4. 학습(정답 입력)과 추론(자기 예측 입력)이 달라 **exposure bias → 오차 누적, drift**가 생깁니다.
5. Residual은 r(t+k) = x(t+k) − x(t)를 학습하고 x̂ = x(t) + r̂로 복원합니다. baseline x(t)는 24 step 내내 고정이고, 버퍼에는 **복원한 절대값**을 넣습니다.
6. 교안 결과 MAE: Direct 5.93°C, Residual 2.13°C, Last-Value 1.46°C. **Last-Value baseline을 반드시 같이 보고**합니다.
7. Chronological split 70/15/15, 스케일러는 train에만 fit, 윈도우는 split 안에서 따로 만듭니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-9. [시계열 Enc-Dec] 꼭 기억할 것 (Encoder-Decoder)

1. **Encoder 입력 = 과거 96시간 보조변수 6개 `(96, 6)`**, **Decoder 입력 = OT 119개 `(119, 1)`**, 출력 = residual 24개.
2. Decoder 블록 = **causal self-attention → cross-attention → FFN**, LayerNorm 3개. Encoder 블록은 마스크 없는 self-attention.
3. Cross-attention: **Query = decoder, Key/Value = encoder 출력**. 출력 길이는 query 길이(119), 가중치 shape (B, 4, 119, 96).
4. 추론은 `encoder_model`로 context를 **1번**, `decoder_model`을 **24번**. 학습한 레이어 객체를 재사용해 가중치를 공유합니다.
5. Residual: r = x(t+k) − x(t), 예측 x̂ = x(t) + r̂, 버퍼에는 절대값을 넣습니다.
6. 교안 결과 MAE: Enc-Dec 1.68°C < Dec-only 2.13°C, 하지만 Last Value 1.46°C가 가장 좋습니다.
7. OT scaler와 aux scaler는 따로, 둘 다 train에만 fit. °C 복원은 `ot_scaler`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-10. [시계열 Patch] 꼭 기억할 것 (Patch Transformer)

1. **N_PATCHES = (LOOKBACK − PATCH_LEN) // STRIDE + 1 = (96 − 16) // 8 + 1 = 11.** 모델 입력 `(B, 11, 16)`, patch 하나가 token 하나.
2. 구조: Dense(16→64) → Learned PE(11) → TransformerEncoder × 2 → **Flatten(704) → Dense(24)**. 24개를 한 번에 출력(direct multi-horizon)이라 자기회귀 오차 누적이 없고 causal mask도 필요 없습니다. 파라미터 85,656.
3. Target은 residual(마지막 관측값 기준), 예측 = `X_test[:, -1, :] + pred`.
4. Channel Independence: `(B, C, N, P) → (B·C, N, P)`, y는 **`transpose(0, 2, 1)` 후** `(B·C, H)`. 복원은 `reshape(B, C, H) → transpose(0, 2, 1)`. 채널끼리 attention은 없고 파라미터만 공유합니다.
5. RevIN: 윈도우, 채널별 μ, σ (shape `(B, 1, C)`)로 입력과 정답을 정규화, 예측은 `(baseline_norm + pred) · σ + μ`로 복원. 정답도 입력 윈도우 통계를 씁니다.
6. FS2/FS3의 평가는 **OT 열만**(`OT_IDX = 6`). FS2는 `scaler.mean_[6]`, `scale_[6]`로 °C 복원, FS3는 `report_scaler`로 보고용 정규화.
7. 노트북 값: FS1 MAE 1.3808°C, FS2 1.3584°C로 **Last Value 1.4597°C를 이깁니다**(7, 8장 모델은 못 이김).

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-11. [I-JEPA] 꼭 기억할 것 (I-JEPA)

**검색 키워드:** 꼭 기억할 것, 요약, I-JEPA 핵심

1. **JEPA는 pixel이 아니라 latent representation을 예측합니다** (MAE는 pixel 복원).
2. **Context encoder는 visible patch(55개)만**, **target encoder는 전체 64 patch**를 입력받고 출력에서 target 9개 위치만 `tf.gather`로 고릅니다.
3. **Predictor는 Q = target 위치 query(mask token + 위치 임베딩), K = V = context representation** 인 cross-attention이라 target 내용을 보지 않습니다.
4. 손실은 L2 정규화 후 MSE, target 쪽은 `tf.stop_gradient`. 단위벡터이므로 loss = (2 − 2·cos)/D.
5. **Target encoder는 역전파가 아니라 EMA**: θt ← 0.99·θt + 0.01·θo. 학습 변수는 `online_encoder + predictor`만.
6. 서브클래싱 모델은 **dummy 호출로 build한 뒤** `set_weights`로 target = online 복사, `trainable = False`.
7. 표현 품질은 **Linear Probe**(고정 encoder → patch 평균 64차원 → Dense(10), SCCE from_logits=True, Adam 1e-2)로 Random encoder와 비교합니다. loss 감소가 곧 좋은 표현은 아닙니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-12. [VLM] 꼭 기억할 것 (L21 VLM)

**검색 키워드:** 꼭 기억할 것, 요약, VLM 핵심

1. 세 실습 모두 **fine-tuning 없이 추론만**: `from_pretrained` → `.eval()` → `torch.no_grad()` 안에서 실행, 입력은 `processor(...).to(device)`.
2. **CLIP**: `clip.load("ViT-B/32")` → `encode_image`/`encode_text` (512차원) → L2 정규화 → `@ .T` cosine → softmax(합 1). 공식 방식은 ×100(logit scale). **text prompt가 곧 class**라 prompt 표현, 프롬프트 앙상블이 점수에 영향.
3. **SigLIP**: `AutoModel`/`AutoProcessor("google/siglip-base-patch16-224")`, `padding="max_length"` 필수, `torch.sigmoid(outputs.logits_per_image)` → 후보마다 **독립 점수(합 ≠ 1)**, 그래서 CLIP과는 **순위**를 비교.
4. **BLIP**: 캡션은 `BlipForConditionalGeneration("Salesforce/blip-image-captioning-base")`, VQA는 `BlipForQuestionAnswering("Salesforce/blip-vqa-base")` + `text=question`, 둘 다 `generate(max_new_tokens=)` → `decode(skip_special_tokens=True)`. 정보 없는 질문에도 답을 지어냄.
5. **Florence-2**: `"microsoft/Florence-2-base-ft"`, `trust_remote_code=True`, task token(`<CAPTION>`, `<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>` + 문구)으로 task 선택, `generate(num_beams=3, do_sample=False)` → `batch_decode(skip_special_tokens=False)` → `post_process_generation(task=, image_size=(W, H))` → dict.
6. bbox는 `[x1, y1, x2, y2]` pixel 좌표, `patches.Rectangle((x1, y1), x2 − x1, y2 − y1)`로 그림.
7. 이미지는 어떤 방법(URL, 업로드, Drive)이든 **PIL `.convert("RGB")`** 로 만들면 모든 processor에 그대로 들어갑니다.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-13. [VAE] 꼭 기억할 것 (VAE)

**검색 키워드:** VAE 핵심, VAE 요약, 꼭 기억할 것 L22

1. VAE encoder는 z 한 점이 아니라 **분포의 파라미터 μ(x), log σ²(x)** 를 출력합니다 (노트북 원문: latent point가 아니라 latent distribution을 학습).
2. **Reparameterization trick** z = μ + σ ⊙ ε (ε ~ N(0, I), σ = exp(½ log σ²)) 덕분에 sampling을 거쳐도 기울기가 encoder까지 전달됩니다.
3. 손실 = **Reconstruction(BCE 픽셀 합) + KL(−½ Σ(1 + log σ² − μ² − σ²))**, 둘 다 배치 평균. recon은 복원, KL은 q(z|x)를 prior N(0, I)에 가깝게 정리.
4. 손실에 μ, log σ²가 필요해서 `compile(loss=...)`가 아니라 **custom `train_step`(GradientTape) + `metrics` property** 로 학습하고, `fit(x_train, validation_data=x_test)` 처럼 라벨 없이 호출합니다.
5. 입력은 **[0, 1]** 스케일 (decoder sigmoid, BCE와 맞춤). 복원 시각화는 `decoder.predict(z_mean)`.
6. 생성은 학습 후 **z ~ N(0, I) → decoder**. LATENT_DIM = 2라서 산점도, 15×15 grid(±2.5), 보간을 그릴 수 있고, 차원을 바꾸면 2D 그림 코드는 바꿔야 합니다.
7. β-VAE: total = recon + β·KL. β = 0이면 AE(빈 latent 영역 생김), β < 1과 KL annealing은 posterior collapse 완화.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-14. [GAN] 꼭 기억할 것 (GAN, DCGAN, ProGAN)

**검색 키워드:** GAN 핵심, DCGAN 요약, ProGAN 요약, 꼭 기억할 것 L23

1. **Generator: z → image**, **Discriminator: image → real/fake logit**. GAN은 두 네트워크를 **번갈아(경쟁하며)** 학습하고, 손실이 꾸준히 줄지 않으므로 loss와 생성 이미지를 함께 봅니다.
2. DCGAN: G는 **Conv2DTranspose(stride 2)** 로 7 → 14 → 28 upsampling + BN + ReLU + 마지막 **tanh**, D는 **strided Conv2D** (pooling 없음) + LeakyReLU(0.2) + Dropout + Dense(1) logit.
3. 데이터는 tanh에 맞춰 **[-1, 1]** (`(x − 127.5) / 127.5`), 표시는 `vmin=-1, vmax=1`.
4. 손실은 `BinaryCrossentropy(from_logits=True)`. D: BCE(1, real) + BCE(0, fake). G: BCE(1, fake) = **non-saturating** −log D(G(z)) (초반 기울기가 강함).
5. `train_step`은 **GradientTape 2개, optimizer 2개** (`Adam(2e-4, beta_1=0.5)`), G 기울기는 G 변수로만, D 기울기는 D 변수로만.
6. 문제: **mode collapse**(다양성 부족), training instability, 하이퍼파라미터 민감. latent **interpolation** z(α) = (1−α)z₁ + αz₂ 와 **arithmetic** 은 latent 공간이 의미 있게 연속적임을 보여 줍니다.
7. ProGAN 실습: `hub.KerasLayer('https://tfhub.dev/google/progan-128/1')`, `latent_dim = 512`, z (B, 512) → (B, 128, 128, 3) [0, 1]. 학습은 안 하고, progressive growing, fade-in, minibatch std는 **학습 방법**이라 추론에서는 보이지 않습니다.
8. 같은 seed로 항상 같은 이미지가 필요하면 `tf.random.stateless_normal(..., seed=[s, 0])`.

<p align="right"><a href="#top">⬆ 맨 위로</a></p>

### 14-15. [VQ-VAE] 꼭 기억할 것 (VQ-VAE)

**검색 키워드:** 꼭 기억할 것, 요약, VQ-VAE 핵심

1. **VQ-VAE는 continuous latent 대신 discrete codebook(64 × 32)을 씁니다.** 28×28 이미지 → encoder (7, 7, 32) → **7×7 = 49개 정수 token(0~63)**.
2. **Quantization = 각 latent 벡터를 가장 가까운 codebook 벡터로**: `distances = ‖z‖² + ‖e‖² − 2 z·eᵀ` → `tf.argmin(axis=1)` → `tf.gather(codebook, indices)`.
3. 손실 = 재구성 MSE + **codebook loss** mean((sg(z_e) − z_q)²) + **β·commitment loss** mean((z_e − sg(z_q))²), β = 0.25. VQ 손실은 `self.add_loss`로 넣어 `compile(loss="mse")`만으로 합쳐집니다.
4. **Straight-through**: `z_q_st = z_e + tf.stop_gradient(z_q − z_e)` (순전파는 z_q, 역전파는 z_e로 gradient 통과).
5. token 다루기: `quantizer.get_code_indices(encoder.predict(x))` → (N, 7, 7), `decode_token_maps(maps)` → (N, 28, 28, 1). 1장은 `[None, ...]`로 배치 축.
6. **Random token 조합은 spatial structure를 모르기 때문에** 좋은 이미지가 안 나옵니다 → token sequence 구조를 배우는 **prior model**(PixelCNN → VQGAN/DALL·E의 Transformer)이 필요합니다.
7. **DALL·E는 text와 image를 모두 token sequence로** 다뤄 하나의 autoregressive Transformer로 생성합니다. `token_map.flatten()` (49,)이 그 출발점입니다.

---


<p align="right"><a href="#top">⬆ 맨 위로</a></p>