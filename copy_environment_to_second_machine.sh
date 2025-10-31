#!/bin/bash
# 将环境和代码复制到第二台机器的脚本

TARGET_IP="10.128.0.37"
TARGET_USER="4dtc"
SOURCE_ENV_PATH="/opt/conda/envs/dinfer-rio"
SOURCE_CODE_PATH="/home/4dtc/rio/dInfer"

echo "=== 复制环境到第二台机器 $TARGET_IP ==="

# 步骤1: 测试连接
echo "1. 测试SSH连接..."
if ! ssh -o ConnectTimeout=10 $TARGET_USER@$TARGET_IP "echo 'SSH连接成功'"; then
    echo "❌ SSH连接失败，请检查网络和SSH配置"
    exit 1
fi

# 步骤2: 安装conda-pack（如果没有）
echo "2. 安装conda-pack..."
conda install conda-pack -y

# 步骤3: 打包conda环境
echo "3. 打包conda环境..."
conda pack -n dinfer-rio -o /tmp/dinfer-rio.tar.gz --compress
echo "环境包大小: $(du -h /tmp/dinfer-rio.tar.gz | cut -f1)"

# 步骤4: 传输环境包
echo "4. 传输环境包到目标机器..."
scp /tmp/dinfer-rio.tar.gz $TARGET_USER@$TARGET_IP:/tmp/

# 步骤5: 传输代码和模型
echo "5. 传输代码目录..."
rsync -avz --progress --exclude='*.pyc' --exclude='__pycache__' \
    $SOURCE_CODE_PATH/ $TARGET_USER@$TARGET_IP:$SOURCE_CODE_PATH/

# 步骤6: 检查目标机器是否有模型文件
echo "6. 检查模型文件..."
if ssh $TARGET_USER@$TARGET_IP "[ -d /dev/shm/models/LLaDA2.0-flash-preview-fused ]"; then
    echo "✅ 模型文件已存在于目标机器"
else
    echo "⚠️  模型文件不存在，需要手动复制模型"
    echo "可以运行: rsync -avz --progress /dev/shm/models/ $TARGET_USER@$TARGET_IP:/dev/shm/models/"
fi

# 步骤7: 在目标机器上设置环境
echo "7. 在目标机器上设置环境..."
ssh $TARGET_USER@$TARGET_IP << 'EOF'
echo "在目标机器上执行环境设置..."

# 创建环境目录
sudo mkdir -p /opt/conda/envs/dinfer-rio
sudo chown $USER:$USER /opt/conda/envs/dinfer-rio

# 解压环境
echo "解压conda环境..."
cd /tmp
tar -xzf dinfer-rio.tar.gz -C /opt/conda/envs/dinfer-rio

# 激活环境并修复
echo "修复环境路径..."
source /opt/conda/envs/dinfer-rio/bin/activate
conda-unpack

# 重新安装本地包
echo "重新安装dinfer包..."
cd /home/4dtc/rio/dInfer
pip install -e . --force-reinstall

# 测试环境
echo "测试环境..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"

echo "✅ 环境设置完成"
EOF

echo "8. 清理临时文件..."
rm /tmp/dinfer-rio.tar.gz
ssh $TARGET_USER@$TARGET_IP "rm -f /tmp/dinfer-rio.tar.gz"

echo "=== 环境复制完成 ==="
echo "现在可以在两台机器上运行多节点推理了："
echo "  主节点 (10.128.0.25): ./launch_multinode.sh"
echo "  工作节点 (10.128.0.37): ./launch_multinode.sh"
