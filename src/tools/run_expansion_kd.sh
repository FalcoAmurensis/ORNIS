#!/usr/bin/env bash
# Run from the repository root in the WSL CUDA environment used for B0.
set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: bash src/tools/run_expansion_kd.sh ROSTER SOURCE_MANIFEST CACHE_DIR EXPERIMENT_DIR [trainer options]" >&2
    exit 2
fi
roster=$1
source_manifest=$2
cache=$3
experiment=$4
shift 4
dataset=$(dirname "$source_manifest")
student_python=${BIRDCAM_STUDENT_PYTHON:-/home/thkim0/vpython/bin/python}
teacher_python=${BIRDCAM_TEACHER_PYTHON:-/usr/bin/python3}
teacher_libs=${BIRDCAM_TEACHER_LIBS:-workspace/models/birdtrace-fastvit-ma36}
cuda_libs=${BIRDCAM_CUDA_LIBS:-/home/thkim0/vpython/lib/python3.10/site-packages/nvidia}
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run_teacher() {
    env OPENBLAS_NUM_THREADS=1 PYTHONPATH="$teacher_libs/ort-cu13-py312:$teacher_libs/kd-graph-py312" \
        LD_LIBRARY_PATH="$cuda_libs/cu13/lib:$cuda_libs/cudnn/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$teacher_python" -u "$@"
}
"$student_python" -u src/tools/crop_expansion.py --source-manifest "$source_manifest"
run_teacher src/tools/expanded_kd_cache.py --manifest "$dataset/manifest.jsonl" \
    --taxonomy "$roster" --image-root . --output "$cache"
"$student_python" -u src/tools/train_expanded_kd.py --manifest "$dataset/manifest.jsonl" \
    --taxonomy "$roster" --image-root . --cache "$cache" --output "$experiment" --device cuda "$@"
run_teacher src/tools/evaluate_expansion_teacher.py --experiment "$experiment" \
    --manifest "$dataset/manifest.jsonl" --taxonomy "$roster"
"$student_python" -u src/tools/report_expanded_kd.py --experiment "$experiment" --dataset "$dataset" \
    --source-manifest "$source_manifest" --cache "$cache" --taxonomy "$roster" --model-id "$(basename "$experiment")"
