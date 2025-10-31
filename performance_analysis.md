# 性能分析报告

## 测试结果

```
TPS: 255.94 (目标: 1000+)
TPF: 1.94 (每次forward只生成不到2个token)
Forward passes: 415
Total tokens: 805
```

## 问题诊断

### 主要问题：**TPF（Tokens Per Forward）太低**

正常值应该在 **10-20**，您的测试只有 **1.94**，这意味着：
- 每次扩散迭代只解码了极少数token
- 算法效率没有充分利用
- 可能只使用了1个GPU而不是8个GPU

### 可能的原因

#### 1. **没有启用多GPU并行**

检查方法：
```bash
# 查看实际启动了多少个进程
ps aux | grep test_speed
```

**问题**：从命令行看，您可能只使用了1个GPU运行，而不是8个GPU。

**解决**：确保运行命令包含所有GPU并启用张量并行：
```bash
python test_speed.py \
    --gpu 0,1,2,3,4,5,6,7 \
    --use_tp  # 这个参数很重要！
```

#### 2. **阈值设置过低导致解码过早停止**

当前threshold=0.9可能过于严格，导致：
- 只有少数高置信度的token被解码
- 大部分token仍然被mask
- 需要更多次迭代

**建议**：尝试降低阈值或增加迭代次数

#### 3. **Cache策略可能不够高效**

当前使用dual cache，但可能需要：
- 调整cache更新频率
- 优化cache刷新策略

#### 4. **编译优化未生效**

模型编译可能需要更多warmup时间。

## 验证步骤

### Step 1: 确认GPU使用情况

```bash
# 运行时监控GPU使用
watch -n 0.5 nvidia-smi

# 应该看到8个GPU都在工作
```

### Step 2: 尝试不同的参数配置

```bash
# 配置1：降低阈值
python test_speed.py \
    --gpu 0,1,2,3,4,5,6,7 \
    --use_tp \
    --threshold 0.85 \
    --num_iter 5

# 配置2：增加block_length
python test_speed.py \
    --gpu 0,1,2,3,4,5,6,7 \
    --use_tp \
    --block_length 128 \
    --num_iter 5

# 配置3：使用滑动窗口
python test_speed.py \
    --gpu 0,1,2,3,4,5,6,7 \
    --use_tp \
    --sliding \
    --prefix_look 16 \
    --after_look 16 \
    --warmup_times 4
```

## 预期性能（8×A100）

根据dInfer论文和benchmark：
- **TPS**: 应该达到 **800-1200**
- **TPF**: 应该在 **15-25**
- **总时间**: 5次迭代应该在 **1-2秒**（而不是3.15秒）

## 立即检查

### 1. 检查实际命令

请确认您运行的完整命令，特别是是否包含 `--use_tp`：
```bash
# 正确的命令（8个GPU + 张量并行）
python test_speed.py --gpu 0,1,2,3,4,5,6,7 --use_tp --num_iter 5
```

### 2. 查看进程数

```bash
# 应该看到8个Python进程
ps aux | grep test_speed | wc -l
```

### 3. 检查日志

在输出中应该看到：
```
[Rank 0] ...
[Rank 1] ...
...
[Rank 7] ...
```

如果没有看到多个rank的输出，说明只用了1个GPU。

## 快速修复方案

### 方案A：确保使用多GPU

修改测试脚本，强制启用TP：

```python
# 在test_speed.py中，找到这部分：
args.tp_size = len(gpus)

# 改为：
args.tp_size = len(gpus)
args.use_tp = True  # 强制启用
```

### 方案B：使用benchmark脚本

使用项目自带的benchmark脚本可能配置更好：

```bash
cd benchmarks
python benchmark_ep.py \
    --model_name /dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused \
    --gpu 0,1,2,3,4,5,6,7 \
    --use_tp
```

## 总结

**最可能的原因**：只使用了1个GPU而没有启用多GPU并行。

**立即行动**：
1. 检查命令是否包含 `--use_tp`
2. 确认有8个进程在运行
3. 尝试运行上面的配置2或配置3

**如果仍然达不到1000 TPS，可能需要**：
- 使用不同的解码策略（hierarchy decoding）
- 调整batch size
- 优化block_length和threshold参数
