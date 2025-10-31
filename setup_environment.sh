#!/bin/bash
# dinfer-rio环境快速安装脚本

echo "=== 创建 dinfer-rio 环境 ==="

# 创建conda环境
conda create -n dinfer-rio python=3.9 -y

# 激活环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate dinfer-rio

# 安装PyTorch和相关包
echo "安装PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装transformers和相关包
echo "安装Transformers..."
pip install transformers tokenizers accelerate

# 安装vLLM
echo "安装vLLM..."
pip install vllm

# 安装其他依赖
echo "安装其他依赖..."
pip install tqdm numpy scipy

# 安装dinfer（如果是本地包）
echo "安装dinfer..."
cd /home/4dtc/rio/dInfer
pip install -e .

echo "=== 环境安装完成 ==="
echo "使用 'conda activate dinfer-rio' 激活环境"
