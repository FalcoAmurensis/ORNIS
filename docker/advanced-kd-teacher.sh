#!/bin/sh
set -eu
libs=/usr/local/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$libs/cu13/lib:$libs/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/opt/birdtrace/ort:/opt/birdtrace/graph${PYTHONPATH:+:$PYTHONPATH}"
exec python "$@"
