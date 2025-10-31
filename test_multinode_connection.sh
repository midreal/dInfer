#!/bin/bash
# 测试多节点连接和环境

TARGET_IP="10.128.0.37"
TARGET_USER="4dtc"
MASTER_IP="10.128.0.25"
PORT="12346"

echo "=== 测试多节点连接 ==="

# 测试SSH连接
echo "1. 测试SSH连接到 $TARGET_IP..."
if ssh -o ConnectTimeout=5 $TARGET_USER@$TARGET_IP "echo 'SSH连接成功'"; then
    echo "✅ SSH连接正常"
else
    echo "❌ SSH连接失败"
    exit 1
fi

# 测试网络连通性
echo "2. 测试网络连通性..."
if ping -c 3 $TARGET_IP > /dev/null; then
    echo "✅ 网络ping正常"
else
    echo "❌ 网络ping失败"
fi

# 测试端口连通性
echo "3. 测试端口 $PORT 连通性..."
if timeout 5 bash -c "</dev/tcp/$MASTER_IP/$PORT" 2>/dev/null; then
    echo "✅ 端口 $PORT 可达"
else
    echo "⚠️  端口 $PORT 不可达（正常，服务未启动）"
fi

# 检查目标机器环境
echo "4. 检查目标机器环境..."
ssh $TARGET_USER@$TARGET_IP << 'EOF'
echo "=== 目标机器环境检查 ==="

# 检查conda环境
if [ -d "/opt/conda/envs/dinfer-rio" ]; then
    echo "✅ dinfer-rio环境存在"
    source /opt/conda/envs/dinfer-rio/bin/activate
    python --version
    python -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>/dev/null || echo "❌ PyTorch未安装"
    python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "❌ CUDA不可用"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 || echo "❌ nvidia-smi失败"
else
    echo "❌ dinfer-rio环境不存在"
fi

# 检查代码目录
if [ -d "/home/4dtc/rio/dInfer" ]; then
    echo "✅ 代码目录存在"
    ls -la /home/4dtc/rio/dInfer/test_speed_llada2_multinode.py 2>/dev/null || echo "❌ 多节点脚本不存在"
else
    echo "❌ 代码目录不存在"
fi

# 检查模型文件
if [ -d "/dev/shm/models/LLaDA2.0-flash-preview-fused" ]; then
    echo "✅ 模型文件存在"
    echo "模型大小: $(du -sh /dev/shm/models/LLaDA2.0-flash-preview-fused | cut -f1)"
else
    echo "❌ 模型文件不存在"
fi
EOF

echo "=== 连接测试完成 ==="
