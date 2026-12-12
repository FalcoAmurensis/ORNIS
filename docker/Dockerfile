FROM python:3.11-slim-bookworm AS source
WORKDIR /opt/birdcam
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml ./
COPY src/common/ src/common/
COPY src/bird_data/ src/bird_data/
COPY Model/birdcam/ Model/birdcam/
COPY Edge/edge/ Edge/edge/
COPY Edge/jetson_board/ Edge/jetson_board/
COPY src/server/ src/server/
COPY src/demo/ src/demo/
COPY src/compare/ src/compare/
COPY Edge/configs/ Edge/configs/
COPY Model/examples/ Model/examples/
COPY Atlas/ Atlas/

FROM source AS birdcam-server
RUN pip install --no-cache-dir '.[birdcam-server]'
ENV BIRDCAM_SERVER_DATA=/data
EXPOSE 8000
CMD ["python","-m","uvicorn","birdcam.server:create_app","--factory","--host","0.0.0.0","--port","8000"]

FROM source AS birdcam-jetson-cpu
COPY Edge/docker/jetson-cpu-constraints.txt /tmp/jetson-cpu-constraints.txt
RUN pip install --no-cache-dir -c /tmp/jetson-cpu-constraints.txt '.[birdcam-onnx]' opencv-python-headless requests
ENTRYPOINT ["python","-m","birdcam.edge"]
CMD ["--config","/opt/birdcam/Edge/configs/jetson.toml"]

FROM source AS birdcam-edge
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
ARG EDGE_EXTRAS=birdcam-edge
RUN pip install --no-cache-dir ".[${EDGE_EXTRAS}]"
ENTRYPOINT ["python","-m","birdcam.edge"]
CMD ["--config","/configs/edge.toml"]

# x86 development target. Torch uses CUDA and ONNX Runtime uses the CPU provider.
FROM birdcam-edge AS birdcam-rtx
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir '.[detector,birdcam-onnx-export]'

FROM birdcam-edge AS default-edge
