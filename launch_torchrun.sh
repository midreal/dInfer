#!/bin/bash
# 使用torchrun启动多节点推理

# 配置参数
MODEL_PATH="/dev/shm/models/LLaDA2.0-flash-preview-fused"
MASTER_ADDR="10.128.0.25"  # gcp-A100-16 的IP
MASTER_PORT=12346

echo "=== 使用torchrun启动多节点推理 ==="
echo "请在两台机器上分别运行以下命令:"
echo

echo "在主节点 (10.128.0.25) 上运行:"
echo "conda activate dinfer-rio"
echo "torchrun \\"
echo "  --nproc_per_node=8 \\"
echo "  --nnodes=2 \\"
echo "  --node_rank=0 \\"
echo "  --master_addr=$MASTER_ADDR \\"
echo "  --master_port=$MASTER_PORT \\"
echo "  test_speed_llada2_multinode.py \\"
echo "  --model_path $MODEL_PATH \\"
echo "  --master_addr $MASTER_ADDR \\"
echo "  --master_port $MASTER_PORT \\"
echo "  --nnodes 2 \\"
echo "  --node_rank 0 \\"
echo "  --nproc_per_node 8 \\"
echo "  --num_iter 3 \\"
echo "  --gen_len 16 \\"
echo "  --block_length 4 \\"
echo "  --gpu_memory_utilization 0.8"
echo

echo "在工作节点上运行:"
echo "conda activate dinfer-rio"
echo "torchrun \\"
echo "  --nproc_per_node=8 \\"
echo "  --nnodes=2 \\"
echo "  --node_rank=1 \\"
echo "  --master_addr=$MASTER_ADDR \\"
echo "  --master_port=$MASTER_PORT \\"
echo "  test_speed_llada2_multinode.py \\"
echo "  --model_path $MODEL_PATH \\"
echo "  --master_addr $MASTER_ADDR \\"
echo "  --master_port $MASTER_PORT \\"
echo "  --nnodes 2 \\"
echo "  --node_rank 1 \\"
echo "  --nproc_per_node 8 \\"
echo "  --num_iter 3 \\"
echo "  --gen_len 16 \\"
echo "  --block_length 4 \\"
echo "  --gpu_memory_utilization 0.8"
