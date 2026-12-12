"""Numeric settings shared by the server, editor and simulator (distances in tiles)."""

import math

# Enlarged canopies already rule out some sites near the coast and bowl.
TREE_SCALE = 1.25
TREE_RETENTION = 0.65
TREE_MAX_DAYS = 21
TREE_FADE_DAYS = 3
TREE_GAP_DAYS = 3

# Default, inclusive minimum, inclusive maximum, editor help.
SCHEMA = {
    "half_life": (7.0, 0.25, 365, "정상 관측일 기준 방문 점수 반감기"),
    "unoccupied_score": (9.0, 0.01, 1000, "미점유지에 배정하는 점수"),
    "minimum_unoccupied": (0.08, 0, 1, "항상 비워 둘 면적 비율"),
    "change_budget": (64, 1, 2000, "한 틱에서 변경할 최대 점유 타일 수"),
    "smoothing": (0.65, 0.01, 1, "면적 차이 중 한 번에 해소할 비율"),
    "tick_interval": (1, 1, 30, "영역 갱신 주기(일), 관측 및 생명주기는 매일 처리"),
    "minimum_size": (3, 1, 100, "반올림한 목표가 이보다 작으면 철수"),
    "ownership_inertia": (0.65, 0, 5, "장기 점유 타일의 방어 가중치"),
    "recolonization": (0.9, 0, 1, "재정착 시 마지막 거점 인접지 선호"),
    "minimum_centroid_distance": (10, 0, 50, "신규 거점 간 선호 간격"),
    "centroid_weight": (1.0, 0, 5, "거점 근접도 가중치"),
    "habitat_weight": (1.0, 0, 5, "현재 서식지 일치도 가중치"),
    "connectivity": (1.5, 0, 5, "같은 종 인접 타일 가중치"),
    "noise_weight": (0.35, 0, 5, "시드 공간 노이즈 가중치"),
    "area_demand": (0.7, 0, 5, "부족한 면적의 경쟁 가중치"),
    "competition": (0.6, 0, 5, "인접 경쟁 종에 대한 감점"),
    "irregularity": (0.45, 0, 1, "각도 경계의 공간적 변동"),
    "unoccupied_preference": (1.0, 0, 5, "미점유지 확장 가산점"),
    "transition_rate": (0.09, 0, 1, "일일 서식지 전이 확률"),
    "vegetation_growth": (1.0, 0, 5, "식생 성장률 배율"),
    "density": (0.045, 0, 1, "타일별 지물 정착 후보 비율"),
    "tree_site_ratio": (TREE_RETENTION, 0, 1, "자동으로 나무를 심을 후보지 비율"),
    "tree_max_days": (
        TREE_MAX_DAYS,
        0,
        3650,
        "자동 나무의 최대 수명(일). 0이면 수명 제한 해제",
    ),
    "ecotone_width": (2, 0, 8, "경계에서 이웃 서식지를 유지하는 거리"),
    "primary_probability": (0.68, 0, 1, "대표 서식지 선택 확률"),
    "mobility": (0.8, 0, 1, "거점 이동 허용 정도"),
    "max_movement": (2.0, 0, 10, "한 번에 이동할 최대 타일 거리"),
    "search_radius": (4, 1, 20, "거점 후보 탐색 반경"),
    "centroid_inertia": (0.35, 0, 1, "현재 거점에서 멀어질 때의 감점"),
    "origin_attraction": (0.25, 0, 2, "최초 거점에 대한 인력"),
    "improvement_threshold": (0.04, 0, 1, "이동에 필요한 최소 적합도 증가"),
    "relocation_grace": (3, 1, 90, "개선 후보가 유지되어야 하는 일수"),
    "return_preference": (0.5, 0, 1, "재정착 시 최초 거점에 부여할 비중"),
    "radial_weight": (4.0, 0, 10, "방사형 적합도 가중치. Radial Bias와 곱해 적용"),
    "radial_bias": (0.5, 0, 1, "물그릇 중심 부채꼴 선호 강도"),
    "angular_inertia": (0.8, 0, 1, "이전 선호 방향 유지 비율"),
    "angular_drift": (0.06, 0, 3.15, "틱당 최대 방향 변화(라디안)"),
    "sector_softness": (0.45, 0.01, 2, "부채꼴 바깥에서 선호도가 감소하는 각도"),
    "radial_connectivity": (0.25, 0, 3, "물그릇 인접도 가중치"),
    "attraction_weight": (1.0, 0, 5, "기반 지형 적합도 가중치"),
    "artifact_weight": (0.8, 0, 5, "지물 유인 가중치"),
    "artifact_radius": (4, 1, 16, "지물 영향 반경"),
    "artifact_falloff": (2.0, 0.1, 6, "거리 감쇠 지수"),
    "max_influence": (0.4, 0, 1, "지물 영향의 합산 상한"),
    "hydrology_weight": (0.9, 0, 5, "수계 적합도 가중치"),
    "directional_growth": (1.0, 0, 4, "환경에 따른 방향성 성장 배율"),
    "snapshot_interval": (1, 1, 365, "전체 동적 상태 저장 간격(일)"),
}
RATES = {
    "tree": 0.003,
    "shrub": 0.012,
    "reed": 0.04,
    "grass": 0.08,
    "perch": 0.025,
    "nest": 0.09,
    "path": 0.035,
    "rock": 0.0,
}
for kind, decay in RATES.items():
    for name, definition in {
        "decay": (decay, 0, 1, "일일 쇠퇴량"),
        "growth": (0.035 if kind != "grass" else 0.15, 0, 1, "일일 성장량"),
        "recovery": (0.07, 0, 1, "일일 회복량"),
        "grace": (4, 0, 365, "쇠퇴 유예일"),
        "remnant": (21, 0, 3650, "잔해 보존일"),
        "suitability": (0.48, 0, 1, "유지에 필요한 환경 적합도"),
        "enabled": (int(kind != "rock"), 0, 1, "생명주기 사용(0 또는 1)"),
    }.items():
        SCHEMA[kind + "." + name] = definition
DEFAULT = {k: v[0] for k, v in SCHEMA.items()}


def validate(values):
    if not isinstance(values, dict):
        raise ValueError("설정 객체가 필요합니다.")
    for key, val in values.items():
        if key not in SCHEMA:
            raise ValueError("알 수 없는 설정")
        default, lo, hi, _ = SCHEMA[key]
        if (
            type(val) not in (float, int)
            or not math.isfinite(val)
            or not lo <= val <= hi
        ):
            raise ValueError(key + " 범위 오류")
        if type(default) is int and type(val) is not int:
            raise ValueError(key + " 정수가 필요합니다.")
    return values
