# FIELD R5 형상 재생성

Python 3.12와 requirements.txt의 버전으로 확인했습니다. 이 폴더를 별도의 작업 폴더 아래 source라는 이름으로 복사합니다. 명령은 그 작업 폴더에서 실행합니다. 기존 출력물이 있으면 같은 이름의 파일을 덮어쓰므로 원본은 보존하세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r source/requirements.txt
.\.venv\Scripts\python.exe source/case.py
.\.venv\Scripts\python.exe source/cut.py
.\.venv\Scripts\python.exe source/service.py
```

- case.py가 print, fit, cad 폴더에 STL, STEP, 3MF, 검사 JSON을 생성합니다. cut.py는 cut 폴더의 재단 파일과 cad 폴더의 RF 가공 윤곽을 생성하며 그 모양을 대조합니다. service.py는 출력한 STEP에서 받침대 나사와 렌치, 단자 주변의 정비 공간을 검사합니다.
- 좌표는 mm입니다. 카메라 창을 정면으로 볼 때 +X는 오른쪽, +Y는 후면, +Z는 위쪽입니다. XY 원점은 거의 PCB 중심이며, Z=0은 받침대와 맞닿는 면입니다.
- 조립 좌표계는 P2771 원본 좌표 (X,Y,Z)에서 (Y − 90, 90 − X, Z + 10.5)으로 변환합니다. 단품 STL 및 3MF는 출력 자세와 원점이 바뀝니다. 조립 좌표는 ORNIS_TX2_Field_R5.step에서 확인하세요.
- case.py의 수치와 생성 함수는 이 시제품에 맞춘 것입니다. 치수를 바꾸면 연관 형상, 공차와 검사 가정도 확인해야 합니다. 예를 들어 창 중심을 옮기면 고정틀, 받침, 가이드, 패킹, 뚜껑의 걸림턱, 시야 검사까지 함께 수정합니다. 표준 크기 자동 변경 도구는 아닙니다.

## 선택 검증

[NVIDIA 배포 ZIP](https://developer.nvidia.com/downloads/jetson-tx2-developer-kit-p2771-3d-cad-step-model)에서 P2771_DevKit_3D_CAD_STEP_model.stp를 추출해 작업 폴더의 vendor 폴더에 둡니다. 원본은 동봉하지 않았습니다. 해당 STEP의 SHA-256은 cd3cd864267b78b7b4a4ade1810ed7408be923214440be779cce8c4d66b2331c입니다. 부품 순서와 위치가 바뀐 파일은 검사 조건을 새로 정의해야 합니다.

```powershell
.\.venv\Scripts\python.exe source/survey.py
.\.venv\Scripts\python.exe source/fit.py
.\.venv\Scripts\python.exe source/harness.py
```

survey.py가 임시 tmp 폴더에 NVIDIA 부품의 목록과 필요한 형상을 추출합니다. fit.py는 case.py에서 내보낸 STEP을 다시 읽어 보드와 조립부의 간섭 및 패킹 접촉 면적을 확인합니다. harness.py는 routes.py의 예시 배선 경로를 샘플링해 굽힘 반경과 간격을 계산합니다. 예시 RF 경로는 패널 단자 안쪽에서 최소 14.5 mm를 직선으로 둡니다. 3D 뷰어, 렌더링, PDF는 제공된 R5 형상을 표현한 별도 자료입니다. 본 소스의 재생성 대상은 제작용 CAD, 메쉬, 재단 파일과 형상 검사 결과입니다.
