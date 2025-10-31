#!/bin/bash
# 复制模型文件到第二台机器

TARGET_IP="10.128.0.37"
TARGET_USER="4dtc"
MODEL_PATH="/dev/shm/models/LLaDA2.0-flash-preview-fused"

echo "=== 复制模型到第二台机器 ==="

# 检查源模型是否存在
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ 源模型路径不存在: $MODEL_PATH"
    exit 1
fi

# 显示模型大小
echo "模型大小: $(du -sh $MODEL_PATH | cut -f1)"

# 在目标机器创建目录
echo "在目标机器创建模型目录..."
ssh $TARGET_USER@$TARGET_IP "sudo mkdir -p /dev/shm/models && sudo chown $USER:$USER /dev/shm/models"

# 复制模型文件
echo "开始复制模型文件（这可能需要较长时间）..."
rsync -avz --progress --compress \
    $MODEL_PATH/ \
    $TARGET_USER@$TARGET_IP:$MODEL_PATH/

# 验证复制结果
echo "验证模型文件..."
SOURCE_SIZE=$(du -sb $MODEL_PATH | cut -f1)
TARGET_SIZE=$(ssh $TARGET_USER@$TARGET_IP "du -sb $MODEL_PATH | cut -f1")

if [ "$SOURCE_SIZE" = "$TARGET_SIZE" ]; then
    echo "✅ 模型复制成功，大小匹配"
else
    echo "⚠️  模型大小不匹配，可能复制不完整"
    echo "源文件大小: $SOURCE_SIZE 字节"
    echo "目标文件大小: $TARGET_SIZE 字节"
fi

echo "=== 模型复制完成 ==="
