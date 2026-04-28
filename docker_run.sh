#!/bin/bash
# Script to build and run the RL_MANIPULATION Docker container with GPU support

IMAGE_NAME="rl_manipulation:latest"

echo "[INFO] Building Docker image..."
# 如果你想使用主机的 VPN 代理，可以通过取消下面的注释来构建，注意把 7890 换成你的代理端口
# docker build --network host --build-arg HTTP_PROXY="http://127.0.0.1:7890" --build-arg HTTPS_PROXY="http://127.0.0.1:7890" -t $IMAGE_NAME .
docker build -t $IMAGE_NAME .

echo "[INFO] Running Docker container..."
# -it: Interactive terminal
# --gpus all: Expose all GPUs
# --rm: Remove container after exit
# -v: Mount current directory to /app for live code edits
# --network host: Use host network
docker run -it --rm \
    --gpus all \
    --network host \
    -e DISPLAY=$DISPLAY \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e __NV_PRIME_RENDER_OFFLOAD=1 \
    -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v $(pwd):/app \
    $IMAGE_NAME "$@"
