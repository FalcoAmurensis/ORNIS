# ORNIS Terrarium 2.5D 렌더링 비교

2026-12-12 · Atlas 2.5와 Terrarium 운영 배포 · 네 가지 화면 모두 지원

## 운영 서버에서 열기

BirdCam 대시보드의 **Terrarium**을 누르거나 서버의 `/terrarium/`을 연다. Atlas의 **지도 도구 → 테라리움**에서도 열 수 있다. 왼쪽 위 **Atlas**로 돌아가면 같은 월드를 지도에서 이어서 본다.

![운영 월드에서 B35를 선택한 화면](assets/terrarium/live-settings.png)

- 오른쪽 위 **설정 → 지형과 각도**에서 원형 지형 A35·A48, 자연 섬 B35·B48을 바로 전환한다. 처음에는 B35, 장식 밀도 낮음, 영토선 끄기로 열린다. [모바일 설정 화면](assets/terrarium/live-mobile.png)에서는 섬 아래에 설정이 표시된다.
- 브라우저가 이 서버 주소에 대해 `localStorage`의 `ornis.terrarium.v1`에 세 항목을 저장한다. 저장이 차단되면 경고를 표시하고 현재 화면에서 계속 사용할 수 있다. 월드와 다른 기기의 화면 설정은 바뀌지 않는다.
- **PNG 저장**은 설정 패널을 제외한 현재 장면을 2000×1440으로 저장한다. **화면만 보기**에서 화면을 누르거나 Esc를 누르면 조작부가 다시 나타난다. 일반 화면에서 Esc는 열린 설정을 먼저 닫고 다시 누르면 Atlas로 돌아간다.

## 지형과 각도 비교

A는 원형 지형, B는 자연 섬입니다. 같은 지형에서 35°와 48°를 비교하려면 아래 표의 화면 이름을 선택하세요.

| 지형 | 35° | 48° |
| --- | --- | --- |
| 원형 | [A35](assets/terrarium/A35.png) | [A48](assets/terrarium/A48.png) |
| 자연 섬 | [B35](assets/terrarium/B35.png) | [B48](assets/terrarium/B48.png) |

![네 가지 지형과 각도 비교](assets/terrarium/comparison.png)
