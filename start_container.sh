#!/bin/bash
# 910B 上启动 profiling 容器并运行采集脚本

set -e

IMAGE="quay.io/ascend/vllm-ascend:nightly-releases-v0.20.2rc-a3-openeuler.0603"
CONTAINER_NAME="profiling-910b"
PROJECT_DIR="/root/projects/profiling"

# 检查镜像是否已下载
if ! docker images --format '{{.Repository}}:{{.Tag}}' | grep -q "nightly-releases-v0.20.2rc-a3-openeuler.0603"; then
    echo "镜像未找到，请先执行: docker pull $IMAGE"
    exit 1
fi

# 停掉旧容器
docker rm -f $CONTAINER_NAME 2>/dev/null || true

echo "启动容器 $CONTAINER_NAME ..."
docker run -d \
    --name $CONTAINER_NAME \
    --network host \
    --privileged \
    --security-opt seccomp=unconfined \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/addons:/usr/local/Ascend/addons \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/tools:/usr/local/Ascend/tools \
    -e ASCEND_DEVICE_ID=0 \
    -e HOME=/root \
    $IMAGE \
    sleep 3600

echo "等待容器启动 ..."
sleep 3

# 创建项目目录
docker exec $CONTAINER_NAME mkdir -p $PROJECT_DIR

# 复制脚本到容器
docker cp profile_op.py $CONTAINER_NAME:$PROJECT_DIR/

echo "容器已启动: $CONTAINER_NAME"
echo "运行命令: docker exec $CONTAINER_NAME python3 $PROJECT_DIR/profile_op.py"
