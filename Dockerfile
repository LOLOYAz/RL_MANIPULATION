FROM docker.m.daocloud.io/pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Setup timezone
ENV TZ=Asia/Shanghai
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Change APT source to Tencent Cloud mirror
RUN sed -i 's/archive.ubuntu.com/mirrors.tencent.com/g' /etc/apt/sources.list && \
    sed -i 's/security.ubuntu.com/mirrors.tencent.com/g' /etc/apt/sources.list

# Install system dependencies for MuJoCo and visualization
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    libglew-dev \
    libosmesa6-dev \
    libglfw3 \
    libglib2.0-0 \
    libegl1-mesa-dev \
    libegl1 \
    libgl1 \
    libxext6 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# Setup working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install python dependencies with Tencent PyPI mirror
RUN pip config set global.index-url https://mirrors.tencent.com/pypi/simple/ && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Environment variables for headless MuJoCo rendering
ENV MUJOCO_GL="egl"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# Set python path so modules resolve properly
ENV PYTHONPATH="/app"

# Default command
CMD ["python3", "-u", "rl_manipulation/scripts/train.py", "--test"]
