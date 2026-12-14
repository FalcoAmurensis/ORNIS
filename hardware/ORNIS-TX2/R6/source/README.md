# ORNIS TX2 Field R6 형상과 검사 결과 재생성

Python 3.12 환경에서 동봉한 requirements.txt의 버전으로 실행했습니다. `source` 폴더를 별도의 빈 작업 폴더 아래로 복사해 그 작업 폴더에서 실행합니다. 스크립트가 같은 이름의 결과물을 덮어쓸 수 있습니다. 기존 제작 파일을 보존하세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r source/requirements.txt
.\.venv\Scripts\python.exe source/case.py
.\.venv\Scripts\python.exe source/cut.py
.\.venv\Scripts\python.exe source/service.py
.\.venv\Scripts\python.exe source/layout.py
```

- `case.py`가 기본 M12 본체, M16·K25 대체 본체, 공통 뚜껑과 고정틀, 조립 STEP, 시험편을 생성합니다. 단품의 닫힌 형상·체적과 주요 조립 동작을 검사합니다. 탭 가공과 실물 테스트는 별도입니다.
- `cut.py`는 패킹과 창의 DXF·SVG, 받침대용 구멍 DXF를 만듭니다. `service.py`는 나사, 렌치, 전원 인입부, 접촉면의 공간을 조사합니다.
- `routes.py`의 보간선이 전선 중심선입니다. `layout.py`는 외함과 필름형 안테나 두 개, 동축 케이블과 글랜드 공간을 포함한 REF 도면 세 개를 만듭니다. 이 도면에서 전기 부품은 제작 대상이 아닙니다.
- mm 기준입니다. 카메라 창을 정면에서 볼 때 +X는 오른쪽, +Y는 뒤쪽, +Z는 위쪽입니다. 원점은 금속판 중심 바로 아래의 설치면입니다. NVIDIA STEP 좌표를 (Y − 90, 90 − X, Z + 10.5)로 변환했습니다. 외함과 금속판 중심은 서로 다릅니다. 조립은 `cad/ORNIS_TX2_Field_R6.step`에서 확인하세요. STL·3MF에는 출력용 회전 및 원점 이동이 적용됐습니다.

## 공식 예시 보드로 추가 검사

[NVIDIA P2771 ZIP](https://developer.nvidia.com/downloads/jetson-tx2-developer-kit-p2771-3d-cad-step-model)에서 `P2771_DevKit_3D_CAD_STEP_model.stp`를 추출해서 작업 폴더의 `vendor` 폴더에 넣으세요. NVIDIA 원본은 동봉하지 않았습니다. 참조 STEP의 SHA-256은 `cd3cd864267b78b7b4a4ade1810ed7408be923214440be779cce8c4d66b2331c`입니다. 부품 색인을 사용하므로 판본이나 부품 순서가 다르면 검사 대상을 먼저 재정의해야 합니다.

```powershell
.\.venv\Scripts\python.exe source/survey.py
.\.venv\Scripts\python.exe source/fit.py
.\.venv\Scripts\python.exe source/harness.py
.\.venv\Scripts\python.exe source/terminal_access.py
.\.venv\Scripts\python.exe source/swivel.py
.\.venv\Scripts\python.exe source/straight.py
.\.venv\Scripts\python.exe source/economy.py
```

- `survey.py`가 `tmp`에 원본 부품의 목록과 필요한 형상을 추출합니다. `fit.py`는 조립품에서 보드 삽입, 밀봉부 접촉, S4와 카메라의 예시 시야를 검사합니다. `harness.py`는 케이블 굽힘과 거리 표본을 계산합니다.
- `terminal_access.py`는 모듈 단자의 추정 위치 위로 Ø3 공간이 비는지 봅니다. `cad/terminal_access.json`의 양수는 위에서 접근하면 냉각부와 겹칠 수 있다는 경고입니다. 실제 연결부 치수와 도구 접근이 확인된 경우에만 작업하세요.
- `swivel.py`가 소형 직결형 대안의 공간과 각도 오차를 계산하고 `options/RP/REF_R6_RP_inboard.step`을 생성합니다. 순정 단자 끝 위치, 중심 접점, 힌지 위치, 회전 유지력 및 실물 간격은 별도로 확인하세요.

- `straight.py`가 기존 나사식 포트에 일자형 안테나를 가정하고 Ø11 범위에 대해 두 가지 DC 경로를 대조합니다. 특정 모델의 도면은 아닙니다. `cad/optional_straight.json`에 기준 좌표, 확인한 돌출 길이와 예시 전원선 경로의 간격이 남습니다.
- `economy.py`는 TE 2108792-1 한 쌍을 양쪽 벽에 가로로 배치합니다. 추가 발주 없이 기존 본체를 쓰며, 비금속 벽 외의 주위 부품에 대해 제조사 치수보다 넓힌 60 × 30 × 깊이 18 mm 영역, 배선 경로와 상대적인 조립 여유를 검사합니다. `options/TE/REF_R6_TE_2108792_1.step`과 `cad/optional_TE.json`이 결과입니다.

이 코드는 제작 형상과 형상 검사 결과를 다시 만듭니다. 별도 제작한 시각화, 수동 대조도, 발주서와 구매표는 최신 형상과 함께 확인해야 합니다. 치수를 바꾸면 연결되는 형상·사용 부품·허용 오차·배선·문서도 수정하세요. 예를 들어 창을 옮기면 개구뿐 아니라 받침, 고정틀, 가이드, 패킹, 뚜껑 걸림턱과 카메라 대조도에도 영향을 줍니다.

