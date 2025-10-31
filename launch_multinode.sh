#!/bin/bash
# 多节点分布式推理启动脚本

# 配置参数
MODEL_PATH="/dev/shm/models/LLaDA2.0-flash-preview-fused"
MASTER_ADDR="10.128.0.25"  # 主节点IP
MASTER_PORT=12346
NNODES=2
NPROC_PER_NODE=8

echo "=== 多节点分布式推理启动 ==="
echo "模型路径: $MODEL_PATH"
echo "主节点: $MASTER_ADDR:$MASTER_PORT"
echo "节点数: $NNODES"
echo "每节点GPU数: $NPROC_PER_NODE"
echo "总GPU数: $((NNODES * NPROC_PER_NODE))"
echo

# 检查当前节点IP来确定node_rank
CURRENT_IP=$(hostname -I | awk '{print $1}')
if [ "$CURRENT_IP" = "10.128.0.25" ]; then
    NODE_RANK=0
    echo "当前节点是主节点 10.128.0.25 (rank=0)"
elif [ "$CURRENT_IP" = "10.128.0.37" ]; then
    NODE_RANK=1
    echo "当前节点是工作节点 10.128.0.37 (rank=1)"
else
    echo "未知节点IP: $CURRENT_IP"
    exit 1
fi

# 启动节点（假设conda环境已激活）
echo "启动节点 $NODE_RANK..."

# 验证环境
echo "Python版本: $(python --version)"
echo "当前conda环境: $CONDA_DEFAULT_ENV"

python test_speed_llada2_multinode.py \
    --model_path $MODEL_PATH \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --nproc_per_node $NPROC_PER_NODE \
    --num_iter 3 \
    --gen_len 16 \
    --block_length 4 \
    --gpu_memory_utilization 0.8
