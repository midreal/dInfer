# LLaDA2.0-flash-preview 转换和测试指南

本指南介绍如何将 `inclusionAI/LLaDA2.0-flash-preview` 模型转换为 dInfer 兼容的 FusedMoE 格式并进行性能测试。

## 模型特点

LLaDA2.0-flash-preview 相比原 LLaDA-MoE-7B-A1B 有以下重要差异：

- **专家数量**: 256个专家 (vs 8个)
- **架构**: LLaDA2MoeModelLM (vs OlmoeForCausalLM)  
- **分层结构**: 前1层为密集层，后31层为MoE层
- **专家选择**: 每次选择8个专家 (vs 2个)
- **分组路由**: 支持分组限制的top-k选择

## 转换步骤

### 1. 准备模型

确认模型已下载到 HuggingFace 缓存：

```bash
# 检查模型是否存在
ls ~/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/
```

### 2. 运行转换脚本

```bash
cd /home/4dtc/rio/dInfer

# 转换模型
python tools/transfer_llada2.py \
  --input ~/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/snapshots/0e245a7cb98e741baeac9bb46af74bc8e6db48f7 \
  --output /dev/shm/models/LLaDA2.0-flash-preview-fused \
  --device cpu
```

**参数说明:**
- `--input`: 原始模型路径
- `--output`: 融合模型保存路径  
- `--device`: 转换使用的设备 (cpu/cuda)
- `--modeling`: 融合模型文件名 (默认: modeling_fused_llada2_moe)

### 3. 验证转换结果

转换完成后检查输出目录：

```bash
ls -la /dev/shm/models/LLaDA2.0-flash-preview-fused/

# 应该包含:
# - config.json
# - pytorch_model.bin (或 .safetensors)
# - tokenizer相关文件
# - modeling_fused_llada2_moe.py
# - fuse_moe.py
# - configuration_llada2_moe.py
```

## 性能测试

### 修改测试脚本

需要修改 `test_speed.py` 以支持 LLaDA2.0：

```python
# 在 test_speed.py 中修改模型加载部分
from dinfer.model import FusedLLaDA2MoeModelLM  # 替换原来的导入

# 在 main 函数中修改模型创建
model = FusedLLaDA2MoeModelLM(config=model_config).eval()
```

### 运行基准测试

```bash
# 单GPU测试
python test_speed.py \
  --model_path /dev/shm/models/LLaDA2.0-flash-preview-fused \
  --gpu 0 \
  --num_iter 3

# 多GPU测试 (推荐)
python test_speed.py \
  --model_path /dev/shm/models/LLaDA2.0-flash-preview-fused \
  --gpu 0,1,2,3,4,5,6,7 \
  --use_tp \
  --num_iter 5
```

## 预期性能

基于 LLaDA2.0 的更大专家规模 (256 vs 8)，预期性能特点：

**优势:**
- 更强的模型能力
- 更好的生成质量
- 支持更复杂的任务

**挑战:**
- 更高的内存需求
- 可能需要更多GPU才能达到1000 TPS
- 路由开销可能增加

**建议配置:**
- **8×H800**: 目标 800-1200 TPS
- **4×H800**: 目标 400-600 TPS  
- **单GPU**: 目标 50-100 TPS

## 故障排查

### 转换阶段问题

**问题1: 内存不足**
```bash
# 解决方案: 使用CPU转换
python tools/transfer_llada2.py --device cpu ...
```

**问题2: 专家权重缺失**
```bash
# 检查原始模型结构
python -c "
from transformers import AutoConfig
config = AutoConfig.from_pretrained('~/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/snapshots/0e245a7cb98e741baeac9bb46af74bc8e6db48f7', trust_remote_code=True)
print(f'Experts: {config.num_experts}')
print(f'Dense layers: {config.first_k_dense_replace}')
"
```

### 测试阶段问题

**问题1: 模型加载失败**
```bash
# 检查融合模型配置
python -c "
from transformers import AutoConfig
config = AutoConfig.from_pretrained('/dev/shm/models/LLaDA2.0-flash-preview-fused', trust_remote_code=True)
print(config.architectures)
"
```

**问题2: CUDA OOM**
```bash
# 减少生成长度或使用更多GPU
python test_speed.py --gen_len 512 --gpu 0,1,2,3,4,5,6,7
```

## 性能优化建议

1. **使用更多GPU**: LLaDA2.0需要更多计算资源
2. **调整批次大小**: 根据GPU内存调整
3. **优化缓存策略**: 使用 `--cache dual`
4. **调整专家选择**: 可能需要调整 `threshold` 参数

## 下一步

1. 完成模型转换
2. 运行基准测试
3. 根据结果调整参数
4. 对比 LLaDA2.0 vs 原版性能
5. 分析专家利用率和路由效率

---

**注意**: LLaDA2.0 的256个专家使其成为一个大规模模型，请确保有足够的计算资源进行测试。
