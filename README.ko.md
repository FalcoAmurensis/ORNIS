# BirdCam

BirdCam은 조류 사진을 수집·검수하고, 카메라에 들어온 새를 탐지·분류해 관측 기록을 만드는 Python 프로젝트입니다. ORNIS Atlas에서는 관측 기록을 불러와 종별 방문 이력을 확인할 수 있습니다.

데이터 확보와 모델 학습 여건에 한계가 있어 현재는 [조류 50종](configs/species-50.json)만 식별할 수 있습니다.

| 폴더 | 내용 |
|---|---|
| `Edge/` | 카메라 입력, 관측·전송, 기기 설정, Jetson 배포 도구와 네이티브 어댑터 |
| `Model/` | 탐지·분류 추론, ONNX·TensorRT 실행, 모델 패키지와 모의 모델 |
| `src/` | 데이터 CLI, 관리 서버와 대시보드, 데모, 추론 비교와 모델 변환 도구 |
| `Atlas/` | 생태 시뮬레이션, 도감과 편집기, 새·월드 자산, 오프라인 화면 생성 도구 |
| `configs/` | 학습·평가와 Atlas가 공유하는 종 목록 |

## 카메라 없이 데모 실행

Python 3.11 이상에서 저장소 루트를 열고 다음 명령을 실행합니다. 아래는 PowerShell 예시입니다. 토큰 입력란에는 영문과 숫자 등 출력 가능한 ASCII 문자를 사용합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[birdcam-edge,birdcam-server]"
$env:BIRDCAM_API_TOKEN = Read-Host "로컬 데모 API 토큰"
python -m birdcam.demo
```

브라우저에서 [로컬 대시보드](http://127.0.0.1:8000/)를 엽니다. 데모는 합성 프레임과 모의 모델로 관측을 생성하며 데이터를 `build/birdcam-demo/`에 보관합니다. 새가 화면을 벗어나면 [관측 목록](http://127.0.0.1:8000/#observations)에 기록이 추가됩니다. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

## 데이터와 모델

- `bird-data init --workspace ./workspace`로 로컬 데이터 작업공간을 만듭니다. `bird-data doctor --workspace ./workspace`로 상태를 확인합니다.
- `birdcam-export --help`에서 모델 내보내기 명령을 확인할 수 있습니다. 웹캠으로 관측하려면 탐지·분류 모델 패키지를 `models/`에 두고 `Edge/configs/local-webcam.toml`에 모델 경로와 카메라, 서버 주소를 설정합니다.
- PyTorch 모델은 `python -m pip install -e ".[detector]"`, ONNX 모델은 `python -m pip install -e ".[birdcam-onnx]"`로 실행에 필요한 패키지를 설치합니다.
- 데모와 Compose 서버는 기본으로 8000번 포트를 사용합니다. 데모를 종료하고 토큰을 설정한 뒤 `docker compose up --build server`로 서버를 시작합니다. 별도 터미널에서 같은 토큰으로 `birdcam-edge --config Edge/configs/local-webcam.toml`을 실행합니다.
- Jetson TensorRT 배포에는 보드에 맞는 ARM64 런타임과 네이티브 라이브러리가 필요합니다. [배포 안내](.github/README.md#server-and-edge-deployment)에서 빌드 도구와 파일 경로를 확인할 수 있습니다.
- [모델 연구와 지식 증류](.github/README.md#ornis-model-research)에서 [ConvNeXt V2 Atto 실험](.github/README.md#convnext-v2-atto), [모델별 학습 경과와 교사·학생 관계, 정확도 및 CPU 성능](.github/README.md#model-progress), [KD11001의 분류 헤드 학습 비교](.github/README.md#kd11001-linear-probes), [Jetson TX2 정밀도별 결과](.github/README.md#jetson-tx2-precision)를 확인할 수 있습니다. 실험 스크립트, 데이터셋, 예측 기록과 체크포인트는 별도로 보관합니다.

## ORNIS Atlas와 Terrarium

데모와 관리 서버에서 [BirdCam 대시보드](http://127.0.0.1:8000/)와 [Atlas](http://127.0.0.1:8000/atlas/)를 오갈 수 있습니다. 월드를 편집할 때는 BirdCam API 토큰을 사용합니다. 기존 월드와 관측 기록을 연결하려면 서버에 `BIRDCAM_ATLAS_WORLD_DB`와 `BIRDCAM_ATLAS_BIRDCAM_DB`를 각각 설정합니다.

대시보드의 [Terrarium](http://127.0.0.1:8000/terrarium/) 또는 Atlas의 **지도 도구 → 테라리움**에서 같은 월드를 입체 지형으로 볼 수 있습니다. 오른쪽 위 **설정**에서 원형 지형(A)과 자연 섬(B)의 35°·48° 화면을 고르고 장식 밀도와 영토선을 조절합니다. 처음에는 B35, 낮은 밀도, 영토선 끄기로 열립니다. 선택은 브라우저별로 저장됩니다. [화면과 비교 방법](.github/terrarium.md)

Atlas만 실행하려면 저장소 루트에서 다음 명령을 실행하고 [로컬 지도](http://127.0.0.1:8765/)를 엽니다.

```sh
python Atlas/tools/serve_ornis_atlas.py --init-seed 42
```

오프라인으로 보려면 `python -m Atlas.tools.ornis.art_v25.build`를 실행한 뒤 `Atlas/previews/art-v25/ornis_atlas.html`을 브라우저에서 엽니다. 같은 폴더의 `bird_asset_viewer.html`에서 종별 애니메이션을, `ornis-world-assets.html`에서 사계절 월드 자산을, `ornis_time_simulation.html`에서 시각·계절·날씨별 지도를 확인할 수 있습니다.
