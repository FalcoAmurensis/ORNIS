# BirdCam

BirdCam은 조류 사진을 수집·검수하고, 카메라에 들어온 새를 탐지·분류해 관측 기록을 만드는 Python 프로젝트입니다. ORNIS Atlas에서는 관측 기록을 불러와 종별 방문 이력을 확인할 수 있습니다.

| 폴더 | 내용 |
|---|---|
| `Edge/` | 카메라 입력, 관측·전송, 기기 설정, Jetson 배포 도구와 네이티브 어댑터 |
| `Model/` | 탐지·분류 추론, ONNX·TensorRT 실행, 모델 패키지와 모의 모델 |
| `src/` | 데이터 CLI, 관리 서버와 대시보드, 데모, 학습·평가 도구 |
| `Atlas/` | 오프라인 도감과 편집기, 새·월드 자산, 빌드 및 브라우저 검사 도구 |
| `configs/` | 학습·평가와 Atlas가 공유하는 종 목록 |

## 카메라 없이 데모 실행

Python 3.11 이상에서 저장소 루트를 열고 다음 명령을 실행합니다. PowerShell 예시입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[birdcam-edge,birdcam-server]"
$env:BIRDCAM_API_TOKEN = Read-Host "로컬 데모 API 토큰"
python -m birdcam.demo
```

브라우저에서 [로컬 대시보드](http://127.0.0.1:8000/)를 엽니다. 데모는 합성 프레임과 모의 모델로 관측을 생성하며 데이터를 `build/birdcam-demo/`에 보관합니다. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

## 데이터와 모델

- `bird-data init --workspace ./workspace`로 로컬 데이터 작업공간을 만듭니다. `bird-data doctor --workspace ./workspace`로 상태를 확인합니다.
- `birdcam-export --help`에서 모델 내보내기 명령을 확인할 수 있습니다. 실제 가중치는 로컬 `models/`에 두고, 기기에 맞는 `Edge/configs/`의 TOML 파일을 `birdcam-edge --config`에 전달합니다.
- Compose 서버는 토큰을 설정한 뒤 `docker compose up --build server`로 시작합니다. Jetson 배포에는 보드에 맞는 ARM64 런타임과 네이티브 라이브러리가 필요합니다.
- 학습·평가 도구는 `src/tools/`에 있습니다. 과거 실험을 재현하려면 해당 데이터, 체크포인트, 실험별 의존성을 준비해야 합니다.

## ORNIS Atlas

저장소 루트에서 다음 명령을 실행합니다.

```sh
python Atlas/tools/pack_sprite_atlas.py
python Atlas/tools/ornis/build_world_gallery.py
python Atlas/tools/ornis/build_time_simulation.py
python Atlas/tools/validate_bird_assets.py
```

생성된 `Atlas/previews/ornis_atlas.html`을 브라우저에서 열면 됩니다. 같은 폴더의 `bird_asset_viewer.html`에서 종별 애니메이션을, `ornis-world-assets.html`에서 사계절 월드 자산을, `ornis_time_simulation.html`에서 시각·계절·날씨별 지도를 확인할 수 있습니다.
