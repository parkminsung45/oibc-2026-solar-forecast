# Settlement-Aware Day-Ahead Solar Forecasting and Composition of Two Aggregated Resources

Minsung Park, Sumin Cho (UNIST 산업공학과)

2026 POSTECH OIBC Big Data Challenge × 제6회 POSTECH–UNIST–KAIST AI & 데이터사이언스 경진대회 · **Poster Session**

[포스터 PDF](poster/OIBC2026_poster.pdf) | [솔루션 코드](solution) | [대회 페이지](https://dataen.ai/challenge/2026)

<a href="poster/OIBC2026_poster.pdf"><img src="poster/OIBC2026_poster.png" width="100%" alt="OIBC 2026 poster"></a>

<br>

## 문제

태양광 발전소 253곳(42,655 kW)을 두 집합자원 G1, G2로 나누고, 각 집합의 시간별 발전량을 하루 전 17시까지 나온 정보만으로 예측한다. 평가 기간은 2025-06부터 1년(8,760시간)이고 그동안의 발전량은 공개되지 않는다.

점수는 정산금이다.

```
S = Σ SMP(t)·Y(t)  −  0.10 · Σg Σt SMP(t)·k(t)·|Ŷg(t) − Yg(t)|      k = 3 (11~15시), 그 외 1
```

앞의 수익 항은 어떻게 나누고 예측하든 바뀌지 않는다. 그래서 실제로 줄일 수 있는 건 **가격과 시간대로 가중된 집합별 절대오차**뿐이고, 모델 선택부터 발전소 배정까지 전부 이 페널티를 기준으로 봤다. 아래 페널티 수치는 모두 검증 구간 값이다.

포스터에서 다룬 질문은 세 가지다.

1. 일기예보는 과거 발전량(지속성, AR)이 설명하지 못하는 부분을 얼마나 설명하나?
2. 시간 순서를 지킨 검증에서 실제로 페널티를 줄이는 전처리와 모델은 무엇인가?
3. 발전소 배정과 별도의 전지구 예보모델(GFS)은 그 위에 무엇을 더해 주나?

<br>

## 방법

| 단계&nbsp;&nbsp;&nbsp; | 내용 |
| :-- | :-- |
| 입력 | 예보 A·B의 10시·17시 발표분, 태양 기하로 계산한 청천일사 `csky`, 발전소 용량과 ID, NOAA GFS 0.5° (D−1 00Z) 지역 통계 |
| 특징 | 앞뒤 1시간, 일·지역 평균, 발표 간 변화량, `csky·(1 − 운량)`, 패널 입사각, 적설, A–B 예보 차이 |
| 모델 | LightGBM(특징 283개), MLP + 발전소 임베딩, GRU(발전소-일 시퀀스)를 같은 가중치로 평균 |
| 배정 | out-of-fold 오차로 국소탐색(이동 + 교환). G1 135곳 22.65 MW, G2 118곳 20.00 MW |
| 보정 | GFS Ridge 보정 × 0.25 |

타깃은 설비이용률을 청천일사로 나눈 값 `CF / max(csky, 0.02)`이다. 이렇게 하면 해의 고도 때문에 생기는 주기가 빠지고 날씨 때문에 생기는 변동이 남는다. 24시간 자기상관이 0.88에서 0.51로 떨어졌다.

<img src="poster/figures/exploratory.png" width="80%">

검증은 학습 구간을 1년씩 늘리는 방식으로 했다 (Fold A: 2023-05까지 학습, Fold B: 2024-05까지 학습). 시드만 바꿔도 두 폴드 합이 약 ±200만 원 흔들려서, 앙상블과 사후 보정은 **두 폴드 모두 좋아지거나, 합이 50만 원 이상 줄면서 일 단위 블록 부트스트랩 95% 신뢰구간이 0 아래일 때만** 채택했다.

<br>

## 결과

### 신호는 과거 발전량이 아니라 일기예보에 있다

| 모델 | 페널티 A + B (백만 원) |
| :-- | --: |
| Persistence (전날 같은 시각) | 554.0 |
| Climatology (발전소 × 월 × 시간) | 550.6 |
| AR(2), 일 단위 청천지수 | 507.2 |
| Ridge, 예보 특징 | 292.5 |
| LightGBM, 주최측 베이스라인 | 241.2 |
| LightGBM | 210.3 |
| Ensemble GBDT + MLP | 201.1 |
| **MLP + GRU + LightGBM (제출)** | **191.1** |

시계열 베이스라인보다 62–66%, 주최측 베이스라인보다 21% 낮다.

<img src="poster/figures/model_comparison.png" width="80%">

### 대부분의 사후 보정은 노이즈를 맞춘다

집합×월 편향 보정과 패널 노후 보정은 페널티를 오히려 늘렸고, 한 해로 다시 찾은 배정은 다른 해에서 368만 원 나빠졌다. 신뢰구간이 전부 0 아래에 있던 사후 보정은 독립적인 GFS 예보를 쓴 것 하나였다 (−2.10, 95% CI −3.52 ~ −0.60).

<img src="poster/figures/ablation.png" width="80%">

### 배정의 효과는 작다

Fold A 기준으로 참조 배정 47.07, 최적화 배정 47.03이고, 전체를 한 덩어리로 봤을 때의 하한이 46.44다. 발전소끼리 워낙 같이 움직여서(일별 상관 중앙값 0.86) 배정으로 줄일 수 있는 폭 자체가 크지 않다.

### 남은 오차

일별 오차에 자기상관은 남아 있지 않다(Ljung–Box lag 1 p = 0.89, 0.62). 페널티의 83%가 k = 3인 다섯 시간에 몰려 있고, 가장 나쁜 날의 손실은 중앙값인 날의 7배다.

<img src="poster/figures/residuals.png" width="80%">

### 최종 리더보드

| 순위 | 정산금 S |
| --: | --: |
| 54위 | 6,471,687,455원 |

<br>

## 저장소 구성

```
.
├── poster/                    포스터 PDF, 이미지, 그림
├── solution/                  예측·구성 파이프라인 (solution/README.md)
└── 01_participant_dataset/    주최측 데이터 설명, 베이스라인
```

- `solution/`은 포스터 표의 "Ensemble GBDT + MLP"(201.1)까지의 코드다. GRU와 GFS 보정 코드는 포함되어 있지 않다.
- 원본 데이터(`*.parquet`, `sites.csv`, `smp.csv`)는 대회 규정과 용량 때문에 포함하지 않는다. 대회 페이지에서 받아 `01_participant_dataset/` 아래에 두면 된다.
