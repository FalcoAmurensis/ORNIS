#!/usr/bin/env bash

container=birdcam-jetson-docker-edge-1

if ! command -v docker >/dev/null 2>&1; then
    printf 'Docker 명령을 찾을 수 없습니다. TX2에서 실행하세요.\n' >&2
    exit 1
fi

docker_command=(docker)
if ! docker info >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
    printf 'Docker에 관리자 권한으로 접속합니다. 필요하면 TX2 암호를 입력하세요.\n'
    docker_command=(sudo docker)
fi

if ! "${docker_command[@]}" container inspect --format '{{.Name}}' "$container" >/dev/null; then
    printf 'BirdCam Edge 컨테이너에 접근할 수 없습니다: %s\n' "$container" >&2
    exit 1
fi

while true; do
    printf '\nORNIS · BirdCam Edge 관리\n'
    printf '1) 시작\n2) 종료\n3) 상태 확인\n4) 최근 로그 50줄\n0) 메뉴 닫기\n'
    read -r -p '선택: ' choice || exit 0

    case "$choice" in
        1) "${docker_command[@]}" start "$container" ;;
        2) "${docker_command[@]}" stop "$container" ;;
        3) "${docker_command[@]}" ps -a --filter "name=^/${container}$" \
            --format 'table {{.Names}}\t{{.Status}}' ;;
        4) "${docker_command[@]}" logs --timestamps --tail 50 "$container" ;;
        0) exit 0 ;;
        *) printf '0~4 중에서 선택하세요.\n' ;;
    esac
done
