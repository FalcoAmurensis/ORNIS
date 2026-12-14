# ORNIS

**Ornithological Recognition Network and Inference System**

ORNIS는 Jetson, Raspberry 등 플랫폼에 카메라를 설치하여 새를 탐지하고 종을 식별해 관측 기록을 남기는 조류 관측 플랫폼입니다. 
연결된 Edge device에서 영상을 분석하고 관리 서버에서 여러 기기의 관측 기록을 모아 검토할 수 있습니다. 
ORNIS Atlas에서는 실제 관측 기록을 기반으로 가상 테라리움을 시뮬레이션할 수 있습니다. 

학습에 필요한 자원과 데이터 구축에 애로가 있어 현재 식별할 수 있는 새는 [50종](configs/species-50.json)이며, 이는 서울의 주택가 근처에서 흔히 볼 수 있는 새들로 선정하였습니다.  [Model Research](#ornis-model-research)에서는 연산 성능과 메모리가 제한된 기기에서 정확도와 처리 속도를 함께 높이기 위해 진행한 실험을 소개합니다.

[English](.github/README.md) · [영문 단일 파일 다운로드](README.md?raw=1) · [시작하기](#시작하기) · [카메라 없이 데모 실행](#카메라-없이-데모-실행) · [Inference Benchmark](#inference-benchmark)

## 시스템 구조

```mermaid
flowchart TD
    Camera[카메라] --> Edge[엣지 기기]
    Model[추론 엔진] --> Edge
    Edge -->|관측 기록| Server[관리 서버]
    Server -->|모델 패키지와 설정| Edge
    Server -->|관측 기록| Atlas[ORNIS Atlas]
    Research[모델 연구와 데이터 엔진] -->|배포용 모델| Server
```

## 구성 요소

### 엣지 기기와 추론 엔진

엣지 기기는 영상 수집부터 관측 기록 저장과 서버 동기화까지 담당합니다. 
새의 위치를 찾는 탐지 모델과 종을 판별하는 분류 모델이 구동되며, 두 모델을 버전별 패키지로 관리해 따로 교체할 수 있습니다.

- USB·CSI 카메라, 동영상 파일 입력
- PyTorch, ONNX Runtime, TensorRT/Vulkan 추론
- 신뢰도에 따른 종 판정과 연속 프레임의 관측 통합
- 기기 내 기록 저장, 업로드 대기열 관리와 전송 실패 시 재시도
- 원격 모델 배포, 기기 설정과 자원 사용량 모니터링
- Jetson TX2, Jetson Nano, RTX GPU, CPU 환경별 배포 설정
- 구형 Jetson에서 TensorRT 8.2를 실행하기 위한 C++ 네이티브 어댑터

```mermaid
flowchart LR
    Detect[새 탐지] --> Crop[탐지 영역별 종 분류]
    Crop --> Track[연속 프레임에서 같은 개체 추적]
    Track --> Store[추적 종료 후 관측 기록 저장]
```

같은 개체를 추적하는 동안 종 분류 신뢰도가 가장 높았던 이미지를 남깁니다. 이때의 신뢰도도 분류 임계값에 못 미치면 종을 미상으로 기록합니다.

### 관리 서버

FastAPI와 SQLite로 구현한 관리 서버에서 관측 기록, 모델 버전, 기기별 배포 상태를 관리합니다. 웹 대시보드에서 다음 작업을 할 수 있습니다.

- 관측 이력과 사진 확인, 종별 통계 조회, 관측 결과 검수
- 모델 버전 등록과 배포
- 기기의 주기적인 상태 보고 확인과 목표 설정·실제 배포 상태 비교

기록 변경 등 보호된 작업에는 API 토큰 인증(자체설정)이 필요합니다.

![Atlas 링크와 검수 대기 중인 합성 관측 두 건이 표시된 BirdCam 대시보드](.github/assets/readme/dashboard-demo.png)

화면의 두 기록은 통합 데모에서 모의 탐지기와 분류기로 생성했습니다. Atlas 링크를 누르면 같은 서버에서 지도가 열립니다.

### ORNIS Atlas

Atlas는 관측 기록을 바탕으로 가상 생태계를 만들고 변화 과정을 저장합니다. 각 종이 어디에 정착하고 얼마나 넓은 영역를 차지하는지는 방문 빈도, 관측 후 지난 시간, 서식지 적합도와 종 간 경쟁에 따라 달라집니다. 오래된 관측일수록 영향이 줄어듭니다.

- 시드에 따른 지형 생성과 중심점을 기준으로 부채꼴처럼 나뉘는 영역의 변화
- 종별 서식지 선호도와 지형지물의 lifecycle 반영
- 날씨와 시간, 계절을 동기화해 지도에 반영(공공데이터 api)
- SQLite에 월드 상태 저장, 같은 조건에서 같은 결과를 내는 일 단위 시뮬레이션, 사건 이력 조회와 재생
- 픽셀 아트 지도, 새 애니메이션과 월드 편집 도구
- 관리 서버의 관측 데이터베이스를 읽기 전용으로 연결

Atlas의 영토는 실제 방문 기록을 바탕으로 가상 세계에서 계산한 결과입니다.

![ORNIS Atlas 2.5 겨울 장면 재생 화면. 영토 네 곳과 새 세 종이 물그릇을 네 차례 방문하는 시뮬레이션](.github/assets/readme/atlas-simulation.png)

### 모델 연구와 데이터 엔진

데이터 엔진은 학습에 쓸 사진을 수집하고 정리합니다. 

- 사진 수집과 검수, 탐지 영역 crop,, 데이터셋 버전 관리
- 분류 모델의 Backbone과 입력 해상도 비교
- Knowledge Distillation, Teacher 모델 평가와 요인 실험
- 분류 오류 분석, 지연 시간과 메모리 측정, 모델 내보내기

BirdTrace, BioCLIP, PlumaDINO는 연구 과정에서 평가하거나 활용한 외부 모델입니다. ORNIS의 추론 엔진은 이들과 별도로 구현했습니다.

## 저장소 구조

| 경로 | 역할 |
| --- | --- |
| `Edge/` | 카메라 입력, 관측과 전송, 기기 설정과 배포 |
| `Model/` | 추론 엔진, 모델 패키지와 내보내기 도구 |
| `Atlas/` | 생태 시뮬레이션, 시각화와 그래픽 자산 |
| `src/bird_data/` | 데이터셋 수집과 관리 |
| `src/server/` | 관리 서버와 웹 대시보드 |
| `src/demo/` | 통합 데모 |
| `src/compare/` | 추론 성능 비교 |
| `src/tools/` | 모델 내보내기에 사용하는 학습·검증 도구 |
| `configs/` | 공통 조류 종 목록과 설정 |
| `docker/` | 서버와 엣지용 컨테이너 빌드 |

## 시작하기

기본 개발 환경은 Python 3.11 이상입니다. 로컬에서는 Docker와 Docker Compose 없이도 데모를 실행할 수 있습니다. GPU나 Jetson을 사용하려면 하드웨어에 맞는 런타임 라이브러리가 필요합니다.

### 설치

```bash
git clone https://github.com/FalcoAmurensis/ORNIS.git
cd ORNIS
python -m venv .venv
```

Linux에서는 `source .venv/bin/activate`, PowerShell에서는 `.\.venv\Scripts\Activate.ps1`로 가상 환경을 활성화합니다. 저장소 루트에서 엣지와 서버 패키지를 설치합니다.

```bash
python -m pip install -e ".[birdcam-edge,birdcam-server]"
```

패키지 이름, 명령어와 환경 변수에는 기존 구현에서 쓰던 `birdcam` 이름을 유지했습니다.

### 카메라 없이 데모 실행

통합 데모는 합성 영상과 모의 모델로 서버와 엣지 기기를 함께 실행합니다. 데모를 실행할 터미널에서 `BIRDCAM_API_TOKEN`을 설정합니다. 토큰에는 영문과 숫자 등 출력 가능한 ASCII 문자를 사용합니다.

| 셸 | 토큰 설정 방법 |
| --- | --- |
| PowerShell | `$env:BIRDCAM_API_TOKEN = Read-Host "로컬 데모 API 토큰"` |
| Bash | `read -rs -p "Demo API token: " BIRDCAM_API_TOKEN`을 실행한 뒤 `export BIRDCAM_API_TOKEN` 실행 |

```bash
python -m birdcam.demo
```

[대시보드](http://127.0.0.1:8000/)에서 관측 결과를 확인합니다. 데모 데이터는 `build/birdcam-demo/`에 저장됩니다. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

### 서버와 엣지 배포

데모와 Compose 서버는 기본으로 8000번 포트를 사용합니다. 데모를 종료한 뒤 `BIRDCAM_API_TOKEN`을 설정한 상태에서 관리 서버를 시작합니다. Compose에서는 [env.example](env.example)을 `.env`로 복사해 토큰을 입력해도 됩니다. 기존 `.env`가 있다면 해당 파일의 설정을 확인하세요.

```bash
docker compose up --build server
```

웹캠으로 관측하려면 탐지·분류 모델 패키지를 `models/`에 넣고 [웹캠 설정 파일](Edge/configs/local-webcam.toml)에 모델 경로, 카메라 입력과 서버 주소를 지정합니다. 모델에 맞는 패키지도 설치합니다.

- PyTorch와 Ultralytics는 `python -m pip install -e ".[detector]"`로 설치합니다.
- ONNX Runtime은 `python -m pip install -e ".[birdcam-onnx]"`로 설치합니다.

다른 터미널에서 가상 환경을 활성화하고 서버와 같은 API 토큰을 설정한 뒤 엣지 프로세스를 실행합니다.

```bash
birdcam-edge --config Edge/configs/local-webcam.toml
```

플랫폼별 설정은 `compose.jetson-cpu.yaml`, `compose.jetson-trt.yaml`, `compose.rtx.yaml`에 있습니다. Jetson TensorRT의 기본 입력은 합성 영상이므로 실제 카메라를 연결할 때는 입력 설정을 변경합니다.

Jetson TensorRT 빌드에 필요한 파일은 다음 두 가지입니다.

| 파일 | 준비 도구 |
| --- | --- |
| `build/birdcam-jetson-cpu-runtime-aarch64.tar.gz` | `Edge/tools/pack_jetson_cpu_runtime.py` |
| `build/birdcam-jetson-native/libbirdcam_trt82.so` | `Edge/native/jetson/cross-build.sh` |

Jetson Nano 2GB용 배포 키트는 `Edge/tools/pack_jetson_kit.py`로 만들고, Compose 설정에 `Edge/docker/jetson-nano.compose.yaml`을 추가로 적용합니다.

### ORNIS Atlas와 Terrarium

BirdCam 서버는 `/`에서 [대시보드](http://127.0.0.1:8000/)를, `/atlas/`에서 [Atlas](http://127.0.0.1:8000/atlas/)를 제공합니다. 두 화면은 서로 연결되어 있습니다. 월드를 편집할 때는 BirdCam API 토큰을 사용합니다.

월드 데이터베이스는 서버 데이터 디렉터리에 저장됩니다. Compose에서 기본 경로는 `/data/atlas/world.sqlite`입니다. 기존 월드와 관측 기록을 연결하려면 서버에 다음 환경 변수를 설정합니다.

- `BIRDCAM_ATLAS_WORLD_DB`에 기존 월드 데이터베이스 경로를 지정합니다.
- `BIRDCAM_ATLAS_BIRDCAM_DB`에 BirdCam 관측 데이터베이스 경로를 지정합니다.

Compose에서는 서버 컨테이너에 환경 변수를 전달하고 컨테이너에 마운트된 저장소의 경로를 사용합니다. `compose.atlas-v25.yaml`을 추가로 적용하면 별도의 Atlas 2.5 월드를 `/data/birdcam.db`와 연결합니다.

대시보드의 [Terrarium](http://127.0.0.1:8000/terrarium/) 또는 Atlas의 **지도 도구 → 테라리움**에서 같은 월드를 입체 지형으로 볼 수 있습니다. 설정에서 원형 지형(A)과 자연 섬(B), 35°와 48°를 조합해 [네 가지 화면](.github/terrarium.md) 중 하나를 고릅니다. 처음에는 자연 섬을 35°로 보여 주며(B35), 장식 밀도는 낮고 영토선은 꺼져 있습니다. 화면과 장식 밀도, 영토선 설정은 브라우저별로 저장됩니다. 지도 도구에서 기존 화면으로 돌아가거나 네 화면을 한꺼번에 비교할 수도 있습니다.

Atlas만 실행하려면 저장소 루트에서 다음 명령을 실행합니다.

```bash
python Atlas/tools/serve_ornis_atlas.py --init-seed 42
```

[로컬 지도](http://127.0.0.1:8765/)를 엽니다. 기존 관측 데이터베이스를 연결하려면 `--birdcam-db`로 경로를 지정합니다. 기상 관측 정보를 불러오려면 `KMA_API_KEY` 또는 `KMA_SERVICE_KEY`를 설정합니다.

오프라인으로 보려면 다음 명령으로 그래픽 자산을 검증하고 화면을 생성합니다.

```bash
python -m Atlas.tools.ornis.art_v25.build
```

`Atlas/previews/art-v25/`에서 `ornis_atlas.html`을 열면 지도가 표시됩니다. `bird_asset_viewer.html`에서 종별 애니메이션을, `ornis-world-assets.html`에서 사계절 월드 자산을, `ornis_time_simulation.html`에서 시각·계절·날씨별 지도를 확인할 수 있습니다.

### 데이터와 모델 도구

```bash
bird-data init --workspace ./workspace
bird-data doctor --workspace ./workspace
birdcam-export --help
```

`bird-data init`으로 로컬 작업 공간을 만들고 `bird-data doctor`로 상태를 점검합니다. `birdcam-export --help`에서 모델 내보내기 명령을 확인할 수 있습니다. EfficientNet-B2 분류기의 옵션은 `birdcam-export ce-classifier --help`로 확인합니다.

## 동작 확인

[통합 데모](#카메라-없이-데모-실행)를 기본 포트에서 실행한 뒤 브라우저에서 확인합니다.

1. [서버 상태](http://127.0.0.1:8000/health)를 열면 `{"status":"ok"}`가 표시됩니다.
2. 합성 영상에서 새가 화면을 벗어나면 [관측 목록](http://127.0.0.1:8000/#observations)에 새 기록이 추가됩니다.
3. 대시보드에서 [Atlas](http://127.0.0.1:8000/atlas/)를 열고 지도에 있는 링크로 대시보드에 돌아올 수 있습니다.

## 개발 현황

데이터 엔진, 추론 엔진, 엣지 실행 환경, 관리 서버와 Atlas 시뮬레이션의 주요 기능을 구현했습니다. 장기간의 현장 운영, 기기별 호환성, 새로운 환경에서의 모델 성능, 관측이 계속 쌓일 때의 시뮬레이션 동작은 추가 검증이 필요합니다.

학습 데이터셋, 모델 가중치, 체크포인트, 운영 데이터베이스와 인증 정보는 저장소 밖에서 관리합니다. 서버와 Atlas는 로컬 또는 신뢰할 수 있는 네트워크에서 사용하도록 설계했습니다. 외부에 공개하려면 접근 제어를 보강하고 보안 검토를 거쳐야 합니다.

<a id="ornis-model-research" name="ornis-model-research"></a>

## Model Research

엣지 기기에서의 조류 분류 정확도와 추론 시간 비교. Backbone 선정과 Knowledge Distillation(KD) 실험 이후 Atto 경량화와 Advanced KD를 통한 정확도 개선에 집중

### Baseline Selection

21종을 대상으로 학습 사진 수와 fine-tuning 범위 비교. 검증 결과를 바탕으로 종당 1,200장씩 총 25,200장으로 Backbone 전체를 fine-tuning한 MobileNetV2를 **B0**로 선정

### Backbone Selection

50종으로 확장한 뒤에도 종당 1,200장 유지. 학습 60,000장, 검증 4,455장, 테스트 4,451장으로 데이터 분할

- 모델 선정 기준은 종별 가중치가 동일한 **검증 Macro-F1**
- 성능 비교 기준은 전체 사진의 정답 비율인 **테스트 Top-1**
- 탐지 누락을 포함한 카메라 전체 성능은 별도 평가 대상

224 × 224 입력과 Cross Entropy(CE) 조건에서 Backbone 5개를 seed 42·43·44로 각각 학습. **ConvNeXt-Tiny(B1)**의 평균 Top-1은 88.45%로, 50종으로 재학습한 MobileNetV2(83.24%) 대비 5.21%p 향상

![Backbone 5종 비교 · 점은 학습 seed, 마름모는 평균, 막대는 촬영 그룹별 재표집으로 구한 95% 신뢰구간입니다.](.github/assets/readme/backbone-comparison.png)

점은 seed별 결과, 마름모는 평균, 막대는 촬영 그룹 단위로 재표집한 95% 신뢰구간

### Resolution & KD Experiment

BirdTrace(FastViT-MA36)를 Teacher로 사용. MobileNetV2에서 검증 점수가 가장 높았던 KD03을 포함해 B1의 두 해상도에서 CE 단독(KD00), Logit KD(KD01), Relational KD(KD02), 두 기법의 조합(KD03)을 비교

| B1 입력 · seed 42 | KD00 · CE | KD01 · Logit | KD02 · Relational | KD03 · Both |
| --- | ---: | ---: | ---: | ---: |
| 224 × 224 | 88.52% | 90.27% | 88.81% | 90.36% |
| 384 × 384 | 90.86% | **91.89%** | 90.63% | 91.69% |

검증 Macro-F1과 테스트 Top-1 모두 **384 × 384 Logit KD**에서 최고점 기록. seed 42 기준 해상도 변경만으로 정답 104장 증가, 같은 해상도에서 Logit KD 적용으로 46장 추가 증가. 이때 선정한 `B1-384-KD01-s42`를 Atto의 Teacher로 사용

![MobileNetV2의 초기 KD 실험 · 검증에서 선택한 KD03은 3,783장, 테스트 1위인 KD01은 3,789장을 맞혔습니다.](.github/assets/readme/initial-kd.png)

MobileNetV2 초기 KD 실험의 정답 수는 KD03(검증 기준 선정) 3,783장, KD01(테스트 Top-1 최고) 3,789장

### Atto Experiment

B1의 파라미터 수는 2,790만 개, ConvNeXt V2 Atto는 340만 개. Atto의 초기 가중치와 입력 해상도(384 × 384)를 고정하고 Teacher에 따른 성능 차이 비교

| Atto | Teacher | 정답 수 | 테스트 Top-1 |
| --- | --- | ---: | ---: |
| Z00 | 없음 · CE | 3,887 | 87.33% |
| Z01 | BirdTrace | 3,976 | 89.33% |
| **Z02** | **B1 KD01** | **4,005** | **89.98%** |

B1을 Teacher로 사용한 **Z02**의 정답 수는 BirdTrace를 사용한 Z01 대비 29장 증가. B1 대비 정답 수는 85장 감소, CPU 추론 시간 중앙값은 254.57ms에서 **69.45ms**로 단축

### Advanced KD

Teacher는 BirdTrace, Student는 ConvNeXt-Tiny로 고정. SDD(Scale-Decoupled Distillation), CTKD(Curriculum Temperature Knowledge Distillation), LS(Logit Standardization), EA-KD(Entropy-based Adaptive Knowledge Distillation)의 16가지 조합과 CE 대조군 비교

| 384 × 384 · seed 42 | 검증 Macro-F1 | 테스트 Top-1 | 정답 수 |
| --- | ---: | ---: | ---: |
| CE | 90.38% | 90.81% | 4,042 |
| Vanilla KD | 92.76% | 91.98% | 4,094 |
| KD11001 · SDD + CTKD | **93.21%** | 92.41% | 4,113 |
| KD01001 · CTKD | 93.02% | **92.72%** | 4,127 |
| SDD + CTKD + LS + EA-KD | 90.63% | 90.77% | 4,040 |

검증 Macro-F1 기준 **KD11001** 선정. 테스트 정답 수는 BirdTrace보다 2장 적은 4,113장. 초기 17개 모델 중 초기 17개 모델 중 테스트 Top-1은 CTKD만 추가한 KD01001이 92.72%로 최고 기록. 네 기법을 모두 적용한 경우 Vanilla KD 대비 정답 54장 감소

![Student 모델 17개의 학습 곡선 · 처음 24 epoch는 Classifier Head만 학습하고, 이후 최대 30 epoch 동안 전체 모델을 fine-tuning했습니다.](.github/assets/readme/advanced-kd-learning.png)

Student 17개의 학습 곡선. Classifier Head만 24 epoch 학습한 뒤 전체 모델을 최대 30 epoch까지 fine-tuning

![Student 모델 17개의 테스트 결과 · 점선은 BirdTrace의 Top-1입니다.](.github/assets/readme/advanced-kd-test.png)

Student 17개의 테스트 결과. 점선은 BirdTrace의 Top-1

![기법별 효과와 상호작용 · 다른 조건에 걸쳐 평균한 Top-1 변화는 CTKD +0.24%p, LS −0.62%p였습니다.](.github/assets/readme/advanced-kd-effects.png)

기법별 효과와 상호작용. 다른 기법의 조합에 걸쳐 평균한 Top-1 변화량은 CTKD +0.24%p, LS −0.62%p

### KD Head Training

백본을 고정하고 분류기 헤드를 CE만으로 학습하거나 Vanilla KD(CE와 온도 2의 BirdTrace 로짓 증류)로 학습했다. 전체 미세조정에서는 각 기본형의 설정을 유지했다. 두 계열 모두 CE와 CTKD를 사용하고, KD11001 계열에만 SDD를 추가했다. 마지막 열은 같은 테스트 사진 4,451장에서 각 기본형 대비 정답 수 변화다.

| 모델 | 검증 Macro-F1 | 테스트 Top-1 | 테스트 Macro-F1 | 정답 수 | 기본형 대비 |
| --- | ---: | ---: | ---: | ---: | ---: |
| KD11001 | **93.21%** | 92.41% | 92.31% | 4,113 | — |
| KD11001-CE | 92.87% | 92.65% | 92.52% | 4,124 | +11 |
| KD11001-Vanilla | 92.60% | 92.50% | 92.38% | 4,117 | +4 |
| KD01001 | 93.02% | 92.72% | 92.60% | 4,127 | — |
| KD01001-CE | 93.02% | 92.54% | 92.35% | 4,119 | −8 |
| **KD01001-Vanilla** | 93.19% | **92.83%** | **92.70%** | **4,132** | +5 |

**KD01001-Vanilla**가 테스트 두 지표에서 모두 1위를 기록했다. KD01001의 오답 41장을 바로잡고 36장을 새로 틀려 정답이 5장 늘었다. Vanilla KD는 KD11001에서도 정답이 4장 늘었다. CE는 KD11001에서 11장 늘고 KD01001에서 8장 줄었다.

![KD01001 검증 곡선. 두 변형 모두 미세조정 13 epoch에서 최고점을 기록하고 18 epoch에서 종료했다.](.github/assets/readme/kd01001-probes.png)

KD01001의 두 변형 모두 헤드 4 epoch와 미세조정 13 epoch를 선택했다. 빈 원은 선택한 체크포인트를 나타낸다.

![KD11001 검증 곡선. 기본형의 검증 Macro-F1이 가장 높았다.](.github/assets/readme/kd11001-probes.png)

검증 Macro-F1은 여섯 모델 중 KD11001이 가장 높았다. 두 기본형은 헤드를 24 epoch 학습했고, 네 변형은 모두 7 epoch에서 멈췄다.

![기본형 대비 테스트 Top-1과 Macro-F1 변화. 네 변형 모두 두 지표의 95% 신뢰구간이 0을 포함한다.](.github/assets/readme/kd-probe-changes.png)

KD01001-Vanilla의 Top-1은 **0.11%p** 올랐다. 그룹 부트스트랩 95% 신뢰구간은 −0.27~+0.50%p다. 단일 seed 결과이며 기본형과 변형의 GPU, 헤드 학습 기간이 다르고 KD11001 계열은 SDD 캐시도 달랐다. 모델 교체 전 독립 검증이 필요하다. 아래 Jetson TX2 측정값은 기존 **KD11001**에만 해당한다.

### KD01001-Vanilla와 BirdTrace 비교

같은 사진 4,451장을 50종 중 하나로 분류했을 때 **KD01001-Vanilla가 교사 BirdTrace보다 17장 더 맞혔다.** 학생만 맞힌 사진은 108장, 교사만 맞힌 사진은 91장이었다.

| 모델 | 정답 수 | Top-1 | Macro-F1 | Top-3 | 최저 종별 재현율 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BirdTrace | 4,115 | 92.45% | 92.37% | 95.80% | 58.89% |
| KD01001-Vanilla | 4,132 | 92.83% | 92.70% | 96.25% | 84.44% |

![BirdTrace 대비 학생 6개의 Top-1 차이와 KD01001-Vanilla의 정답 순증 17장에 대한 개똥지빠귀의 기여도](.github/assets/readme/kd01001-birdtrace.png)

Top-1 차이는 +0.38%p였고 그룹 부트스트랩 95% 신뢰구간은 −0.23~+1.02%p였다. 결과를 종별로 나눠 보니 **개똥지빠귀 90장 중 KD01001-Vanilla는 80장, BirdTrace는 53장**을 맞혔다. 나머지 49종을 합치면 BirdTrace가 10장 더 맞혔다.

### Inference Benchmark

| 모델 | Teacher | 테스트 Top-1 | CPU 중앙값 | 가중치 |
| --- | --- | ---: | ---: | ---: |
| Atto Z02 | B1 KD01 | 89.98% | 69.45 ms | 13.0 MiB |
| B1 KD01 | BirdTrace | 91.89% | 254.57 ms | 106.3 MiB |
| KD11001 | BirdTrace | 92.41% | 252.47 ms | 106.3 MiB |
| KD01001-Vanilla | BirdTrace | **92.83%** | 249.82 ms | 106.3 MiB |
| BirdTrace | — | 92.45% | 458.74 ms | 212.1 MiB |

표에서 CPU 추론 시간이 가장 짧은 모델은 **Atto Z02**다. **KD01001-Vanilla**의 CPU 추론 시간 중앙값은 249.82ms로 KD11001의 252.47ms와 비슷했다. i5-13600KF 단일 스레드에서 같은 사진 256장을 한 장씩 처리했다. 학생 모델은 PyTorch, BirdTrace는 ONNX Runtime을 사용했다.

![학생 모델의 검증 곡선과 모델별 테스트 Top-1, Macro-F1, CPU 추론 시간](.github/assets/readme/atto-comparison.png)

점선 화살표는 교사에서 학생으로 향한다. KD01001-Vanilla는 8번째 epoch부터, 다른 학생은 25번째부터 전체 미세조정을 시작했다. CPU 막대의 회색 구간은 디코딩과 전처리이며 숫자는 추론 시간이다.

![RTX 4070 SUPER에서 측정한 모델별 Top-1, 추론 시간, 처리량과 GPU 메모리 증가량](.github/assets/readme/b1-inference-comparison.png)

RTX 4070 SUPER에서 **KD01001-Vanilla**의 FP32 배치 1 추론 시간 중앙값은 3.31ms, 처리량은 초당 268.8장이었다. 기존 모델과 같은 256장을 사용해 별도 세션에서 5회 측정했다.

### Jetson TX2 Benchmark

TensorRT 8.2.1에서 KD11001을 batch size 1로 실행. 16회 예열 후 동일한 이미지 256장을 3회씩 처리. PNG 디코딩부터 전처리, 기기 간 전송, 추론, Top-3 출력까지 측정하고 카메라 촬영과 탐지는 제외

TensorRT의 FP16 자동 선택 시 분류 시간 중앙값은 181.99ms에서 **141.31ms**로 22.35% 단축. FP32 대비 테스트 4,451장 중 정답 2장 감소. 신뢰도 임계값 0.70에서 8장의 종 판정 채택 여부 변경

![Jetson TX2의 정밀도별 평균 처리 시간과 처리량. 추론 단독과 전체 분류 구간 비교](.github/assets/readme/kd11001-tx2-timing.png)

### Reproducibility

저장소에 [50종 순서](configs/species-50.json)와 [모델 변환 도구](src/tools/) 포함. 실험 스크립트, 데이터 분할 정보, Teacher 예측과 체크포인트는 `b1-kd-resolution-factorial`, `atto-384`, `runpod-advanced-kd-50-s42`에 별도 보관

Atto·Advanced KD·후속 KD 실험은 촬영 그룹 3,248개를 단위로 paired bootstrap을 10,000회 수행해 95% 신뢰구간 산출. 각 연구에서 하나의 seed만 사용해 테스트 표본 구성에 따른 불확실성만 반영
