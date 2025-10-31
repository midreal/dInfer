# LLaDA-MoE-7B-A1B 推理速度测试指南

本指南介绍如何测试 LLaDA-MoE-7B-A1B 模型的推理速度，验证是否能达到 1000 token/s 的性能。

## 文件说明

- `test_speed_simple.py` - 单GPU快速测试脚本（推荐先用这个测试）
- `test_speed.py` - 多GPU完整测试脚本（用于正式基准测试）

## 快速开始

### 1. 单GPU快速测试

首先用单GPU快速测试一下模型是否正常工作：

```bash
python test_speed_simple.py
```

**预期输出：**
- 模型加载信息
- 预热阶段
- 基准测试结果
- 如果单GPU能达到 ~100-200 TPS 说明模型工作正常

**注意：** 单GPU不太可能达到 1000 TPS，这只是为了验证模型能正常工作。

### 2. 多GPU完整测试

要真正达到 1000 TPS，需要使用多个GPU（推荐8个GPU）：

```bash
# 使用8个GPU进行测试
python test_speed.py \
    --model_path /dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused \
    --gpu 0,1,2,3,4,5,6,7 \
    --num_iter 5 \
    --use_tp
```

### 3. 参数说明

**test_speed.py 参数：**

```bash
--model_path   模型路径（默认：/dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused）
--gpu          GPU IDs，逗号分隔（默认：0,1,2,3,4,5,6,7）
--num_iter     测试迭代次数（默认：5）
--gen_len      生成长度（默认：1024）
--block_length 块长度（默认：64）
--threshold    解码阈值（默认：0.9）
--cache        缓存策略：'', 'prefix', 'dual'（默认：dual）
--use_tp       启用张量并行（需要多GPU）
```

### 4. 不同GPU配置测试

#### 测试单GPU性能：
```bash
python test_speed.py --gpu 0 --num_iter 3
```

#### 测试4个GPU性能：
```bash
python test_speed.py --gpu 0,1,2,3 --use_tp --num_iter 5
```

#### 测试8个GPU性能（推荐，最有可能达到1000 TPS）：
```bash
python test_speed.py --gpu 0,1,2,3,4,5,6,7 --use_tp --num_iter 5
```

## 预期的性能指标

根据 dInfer 的 benchmark 结果：

- **8×H800 GPU**: 预计可达到 1000+ TPS
- **4×H800 GPU**: 预计可达到 400-600 TPS
- **1×H800 GPU**: 预计可达到 100-200 TPS

**关键指标：**
- **TPS (Tokens Per Second)**: 每秒生成的token数（目标：≥1000）
- **FPS (Forward Passes Per Second)**: 每秒前向传播次数
- **TPF (Tokens Per Forward)**: 每次前向传播生成的token数

## 性能优化建议

如果达不到目标TPS，可以尝试：

1. **增加GPU数量**：使用更多GPU（推荐8个）
2. **启用张量并行**：添加 `--use_tp` 参数
3. **优化缓存策略**：使用 `--cache dual`（默认）
4. **调整生成参数**：
   ```bash
   --gen_len 1024       # 生成长度
   --block_length 64    # 块长度（可以尝试128）
   --threshold 0.9      # 阈值（可以尝试0.85或0.95）
   ```

## 故障排查

### 问题1：CUDA out of memory
**解决：** 减少生成长度或使用更多GPU
```bash
python test_speed.py --gen_len 512  # 减少生成长度
```

### 问题2：模型路径错误
**解决：** 确保模型已正确转换
```bash
# 检查模型是否存在
ls -lh /dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused
```

### 问题3：多GPU通信错误
**解决：** 确保所有GPU在同一机器上且支持NCCL
```bash
# 检查CUDA设备
nvidia-smi
```

## 示例输出

成功的输出应该类似：

```
Benchmark Results:
================================================================================
Iterations: 5
Forward passes: 245
Cache updates: 28
Total tokens generated: 5120
Total time: 4.85s
Tokens per second (TPS): 1055.67
Forward passes per second (FPS): 50.52
Tokens per forward (TPF): 20.90
================================================================================
✅ SUCCESS: Achieved 1055.67 TPS, exceeding 1000 TPS target!
================================================================================
```

## 更多信息

- 完整文档：查看 `README.md` 和 `summary.md`
- 基准测试：`benchmarks/` 目录下有更多测试脚本
- 论文：https://arxiv.org/abs/2510.08666
