# LLaDA2 设备不匹配问题修复指南

## 问题描述

```
Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
```

所有推理迭代都失败，成功率 0/5。

## 根本原因

模型的某些参数或缓冲区（buffers）仍然在 CPU 上，而不是在 GPU 上。这通常发生在：

1. **权重加载顺序错误**：
   - 如果先调用 `load_weights()` 再 `.to(device)`
   - `load_weights()` 可能加载到 CPU，然后 `.to()` 可能不完整

2. **新初始化的参数**：
   - 模型创建时新初始化的参数默认在 CPU
   - `load_weights(strict=False)` 会跳过某些层

3. **缓冲区（Buffers）未移动**：
   - `nn.Module.register_buffer()` 注册的张量可能未正确移动

4. **张量并行后的问题**：
   - `tensor_parallel()` 可能创建新的参数或修改设备

## 修复方案

### 1. 修改权重加载顺序（已实现）

```python
# ❌ 错误方式：
model.load_weights(path)  # 加载到 CPU
model = model.to(device)  # 可能不完整

# ✅ 正确方式：
model = model.to(device)  # 先移动架构到 GPU
model.load_weights(path)  # 权重直接加载到 GPU（因为模型已在 GPU）
```

### 2. 验证所有参数设备（已实现）

```python
# 检查参数
cpu_params = [name for name, p in model.named_parameters() if p.device.type == 'cpu']
if cpu_params:
    print(f"Found {len(cpu_params)} CPU parameters")
    for name, param in model.named_parameters():
        if param.device.type == 'cpu':
            param.data = param.data.to(device)

# 检查 buffers
for name, buffer in model.named_buffers():
    if buffer.device != device:
        buffer.data = buffer.data.to(device)
```

### 3. Warmup 失败时调试（已实现）

当 warmup 失败时，脚本现在会自动检查并报告哪些参数/buffers 仍在 CPU。

## 使用修复后的脚本

```bash
python test_speed_llada2_final.py \
    --model_path /dev/shm/models/LLaDA2.0-flash-preview-fused \
    --gpu 0,1,2,3,4,5,6,7 \
    --num_iter 5
```

**预期输出**：

```
Moving model architecture to device: cuda:0...
✅ Model architecture on device: cuda:0
Loading model weights directly to GPU...
✅ Weights loaded successfully to GPU
✅ All parameters are on cuda:0

Starting benchmark...
Warming up...
[成功完成 warmup]
```

如果仍有问题，会看到：

```
🔍 Debugging device placement:
❌ Found 10 parameters on CPU:
    - model.layers.0.mlp.w1
    - model.layers.0.mlp.w2
    ...
```

## 其他可能的修复

### 如果 `load_weights()` 不支持直接加载到 GPU

修改 `modeling_fused_llada2_moe_fixed.py` 中的 `load_weights` 方法：

```python
def load_weights(self, model_path, torch_dtype=torch.bfloat16):
    # 获取模型当前设备
    model_device = next(self.parameters()).device
    
    # 使用 safetensors 直接加载到目标设备
    with safetensors.safe_open(weight_file, framework="pt", device=str(model_device)) as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)  # 直接在目标设备上
```

### 如果使用标准的 `load_state_dict`

```python
# 加载到 CPU
state_dict = torch.load(weight_file, map_location='cpu')

# 手动移动每个张量到目标设备
for key in state_dict:
    state_dict[key] = state_dict[key].to(device)

# 再加载
model.load_state_dict(state_dict, strict=False)
```

## 验证修复

运行测试后，检查：

1. ✅ **Warmup 成功**：不应该看到 "Warmup failed"
2. ✅ **所有迭代成功**：Successful iterations: 5/5
3. ✅ **有 TPS 输出**：Tokens per second (TPS): > 0
4. ✅ **有生成文本**：Generated text 部分应该有内容

## 常见陷阱

1. **不要在 `to(device)` 后重新赋值模型**：
   ```python
   model = model.to(device)
   model = SomeWrapper(model)  # ❌ 可能重新创建在 CPU 的参数
   ```

2. **张量并行后要重新检查设备**：
   ```python
   model.tensor_parallel(tp_size)
   # 可能需要重新验证设备
   ```

3. **确保 dinfer 的组件也在正确设备**：
   ```python
   dllm = BlockWiseDiffusionLLM(model, ...)
   # BlockWiseDiffusionLLM 内部不应该创建 CPU 张量
   ```

## 调试技巧

### 1. 打印所有参数的设备

```python
for name, param in model.named_parameters():
    print(f"{name}: {param.device}")
```

### 2. 在推理前添加钩子

```python
def check_device_hook(module, input, output):
    if isinstance(input, tuple):
        for i, inp in enumerate(input):
            if isinstance(inp, torch.Tensor):
                assert inp.device.type == 'cuda', f"Input {i} is on {inp.device}"

model.register_forward_hook(check_device_hook)
```

### 3. 检查特定层

```python
# 检查 MoE 层的权重
for i, layer in enumerate(model.model.layers):
    if hasattr(layer.mlp, 'w1'):
        print(f"Layer {i} MoE w1 device: {layer.mlp.w1.device}")
        print(f"Layer {i} MoE w2 device: {layer.mlp.w2.device}")
```

## 参考

- PyTorch 设备管理：https://pytorch.org/docs/stable/notes/cuda.html
- 分布式训练设备问题：https://pytorch.org/tutorials/intermediate/ddp_tutorial.html
