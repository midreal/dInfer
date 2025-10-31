#!/bin/bash
# 多节点分布式推理环境设置脚本

# 节点配置
export MASTER_ADDR="10.128.0.25"  # 主节点IP (第一台机器)
export MASTER_PORT="12346"           # 通信端口
export WORLD_SIZE=16                 # 总GPU数 (8+8)
export NCCL_DEBUG=INFO              # NCCL调试信息

# 网络优化
export NCCL_SOCKET_IFNAME=eth0      # 网络接口
export NCCL_IB_DISABLE=1            # 禁用InfiniBand (如果没有)
export NCCL_P2P_DISABLE=1           # 禁用P2P (跨节点)

echo "多节点环境变量已设置:"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT" 
echo "WORLD_SIZE: $WORLD_SIZE"
