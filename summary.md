# dInfer 项目总结

## 项目概述

dInfer 是一个高效的扩散语言模型（Diffusion Language Models, dLLM）推理框架。该项目旨在提供模块化的推理系统，将推理过程分解为四个核心组件：模型、扩散迭代管理器、解码策略和KV缓存管理。

### 核心特性

1. **高性能推理**：在8个H800 GPU的单个节点上，达到超过1100 TPS（每秒生成的token数）
2. **算法优化**：实现了软扩散迭代算法、分层解码、credit解码等多种先进算法
3. **系统级优化**：
   - 支持张量并行（TP）和专家并行（EP）
   - 集成PyTorch编译和NVIDIA CUDA Graphs
   - 引入循环展开机制消除CUDA流气泡
4. **模型支持**：支持LLaDA和LLaDA-MoE等多种扩散语言模型变体

## 项目架构

### 目录结构

```
dInfer/
├── python/dinfer/              # 核心代码包
│   ├── model/                  # 模型实现
│   │   ├── configuration_llada.py      # LLaDA配置
│   │   ├── configuration_olmoe.py      # OLMoE配置
│   │   ├── modeling_llada.py           # LLaDA模型实现
│   │   ├── modeling_fused_olmoe.py     # 融合的OLMoE模型
│   │   ├── modeling_llada_fastdllm.py  # Fast-dLLM适配器
│   │   └── tp_linear.py                # 张量并行线性层
│   └── decoding/               # 解码策略
│       ├── parallel_strategy.py        # 并行解码策略
│       ├── generate_uniform.py        # 均匀生成
│       ├── generate_hierarchy.py      # 分层生成
│       ├── generate_dist.py           # 分布式生成
│       ├── generate_cache.py          # 缓存生成
│       ├── generate_fastdllm.py       # Fast-dLLM生成
│       ├── generate_merge.py          # 合并生成
│       └── utils.py                   # 工具函数
├── benchmarks/                 # 基准测试
│   ├── benchmark_dataset.py           # 数据集基准测试
│   ├── benchmark_dataset_fastdllm.py  # Fast-dLLM基准测试
│   ├── benchmark_ep.py                # 专家并行基准测试
│   └── benchmark.py                   # 标准基准测试
├── tools/                      # 工具脚本
│   ├── transfer.py                    # 模型转换工具
│   ├── fuse_moe.py                   # MoE融合工具
│   └── configuration_lladamoe.py     # MoE配置
├── tests/                      # 测试代码
└── setup.py                    # 安装配置
```

### 核心组件

#### 1. 模型组件 (model/)

**LLaDAModel**（`modeling_llada.py`）
- 实现LLaDA模型的核心架构
- 包含注意力机制、多层感知机、旋转位置编码等
- 支持灵活的注意力掩码和缓存管理

**FusedOlmoeForCausalLM**（`modeling_fused_olmoe.py`）
- 融合的专家混合模型（MoE）实现
- 优化了专家并行计算
- 支持GPU高效执行

**配置类**
- `LLaDAConfig`：LLaDA模型配置
- `OLMoEConfig`：OLMoE模型配置
- 包含模型维度、层数、注意力头数等参数

#### 2. 解码组件 (decoding/)

**并行解码策略**（`parallel_strategy.py`）
- `ThresholdParallelDecoder`：基于阈值的并行解码
- `CreditThresholdParallelDecoder`：带credit的阈值并行解码
- `HierarchyDecoder`：分层解码器

**生成引擎**（`generate_uniform.py`）
- `BlockWiseDiffusionLLM`：块式扩散LLM
  - 将生成序列分成块
  - 在每个块上运行扩散迭代
  - 支持early_stop和最大展开次数
- `SlidingWindowDiffusionLLM`：滑动窗口扩散LLM
  - 使用滑动窗口进行连续生成
  - 适合长文本生成
- `BlockWiseDiffusionLLMCont`：连续块式扩散LLM

**核心解码流程**：
1. 初始化token数组（使用mask_id填充）
2. 创建块迭代器
3. 对每个块执行扩散迭代：
   - 前向传播获取logits
   - 解码策略决定哪些token需要更新
   - 使用KV缓存优化性能
4. 重复迭代直到所有mask被替换或达到停止条件

**工具类**：
- `BlockIteratorFactory`：块迭代器工厂
- `KVCacheFactory`：KV缓存工厂，支持'prefix'、'dual'等缓存策略

#### 3. 关键算法

**软扩散迭代**
- 在扩散过程中平滑去噪
- 减少生成了不连贯的文本

**分层解码**
- 在token序列中识别候选区域
- 使用confidence阈值决定解码顺序
- 支持top-k选择和阈值过滤

**Credit解码**
- 为token分配credit值
- 优先解码高credit的token
- 提升并行效率

**Vicinity刷新策略**
- KV缓存管理
- 解决缓存陈旧问题
- 在需要时更新缓存

#### 4. 系统优化

**张量并行（TP）**
- 在多个GPU间分布模型参数和计算
- 线性层支持TP（`tp_linear.py`）
- 减少单卡内存压力

**专家并行（EP）**
- MoE模型的特殊优化
- 在多个GPU间分布专家
- 提升专家利用率

**编译优化**
- 使用`@torch.compile`装饰关键函数
- 动态形状支持
- 减少Python开销

**循环展开**
- 在单次迭代中处理多个扩散步骤
- 消除CUDA流之间的气泡
- 提升GPU利用率

## 使用方式

### 安装

```bash
git clone https://github.com/inclusionAI/dInfer.git
cd dInfer
pip install .
```

### 依赖

- Python >= 3.8
- PyTorch
- transformers == 4.53.0
- vllm == 0.9.1
- scipy
- tqdm

### 基本使用

#### 1. 下载模型

```bash
pip install -U huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

# 下载LLaDA-MoE模型
hf download inclusionAI/LLaDA-MoE-7B-A1B-Instruct \
  --repo-type model \
  --local-dir /path/to/LLaDA-MoE-7B-A1B-Instruct
```

#### 2. 模型转换

将HuggingFace格式转换为FusedMoE格式：

```bash
python tools/transfer.py \
  --input /path/to/LLaDA-MoE-7B-A1B-Instruct \
  --output /path/to/LLaDA-MoE-7B-A1B-Instruct-fused
```

#### 3. 运行推理

```python
import os
import torch
from transformers import AutoTokenizer, AutoConfig
from vllm import distributed
from vllm.config import ParallelConfig
from vllm.config import VllmConfig, set_current_vllm_config

from dinfer.model import FusedOlmoeForCausalLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM

# 初始化模型
model_path = "/path/to/LLaDA-MoE-7B-A1B-Instruct-fused"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 分布式初始化
device = torch.device(0)
os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12346'
distributed.init_distributed_environment(1, 0, 'env://', 0, 'nccl')
distributed.initialize_model_parallel(1, backend='nccl')
parallel_config = ParallelConfig(enable_expert_parallel=True)

with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = FusedOlmoeForCausalLM(config=model_config).eval()
    model.load_weights(model_path, torch_dtype=torch.bfloat16)
    model = model.to(device)

# 创建解码器和推理引擎
decoder = ThresholdParallelDecoder(
    temperature=0,
    threshold=0.9,
    mask_id=156895,
    eos_id=156892
)
dllm = BlockWiseDiffusionLLM(
    model, 
    decoder, 
    BlockIteratorFactory(True), 
    cache_factory=KVCacheFactory('dual')
)

# 生成文本
prompt = "问题：Lily每小时可以跑12公里，持续4小时。之后每小时可以跑6公里。她8小时能跑多少公里？"
messages = [{"role": "user", "content": prompt}]
prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
input_ids = tokenizer(prompt_text)['input_ids']
input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

# 生成
result = dllm.generate(input_ids, gen_length=1024, block_length=64)
print(tokenizer.decode(result[0, input_ids.shape[1]:], skip_special_tokens=False))
```

### 参数说明

**ThresholdParallelDecoder**
- `temperature`：采样温度
- `threshold`：解码阈值，confidence > threshold的token会被解码
- `mask_id`：掩码token ID
- `eos_id`：结束符token ID

**BlockWiseDiffusionLLM**
- `model`：语言模型
- `decoder`：解码器
- `iterator_factory`：块迭代器工厂
- `cache_factory`：KV缓存工厂
- `early_stop`：是否早停
- `maximum_unroll`：最大展开次数
- `expected_tpf`：期望的tokens per forward

**generate方法**
- `prompt`：输入提示词（tensor）
- `gen_length`：生成长度
- `block_length`：块长度

### 运行基准测试

```bash
# 数据集基准测试
python benchmarks/benchmark_dataset.py

# 专家并行基准测试
python benchmarks/benchmark_ep.py

# Fast-dLLM对比测试
python benchmarks/benchmark_dataset_fastdllm.py
```

## 性能表现

根据README，dInfer在多个基准测试上表现优异：

- **HumanEval**：超过1100 TPS（batch size 1）
- **综合表现**：在8×H800 GPU上，六个基准测试平均超过800 TPS
- **相比Fast-dLLM**：10×+ 加速，同时保持精度
- **相比vLLM+Qwen2.5-3B**：在LLaDA-MoE上提供2-3×加速，质量相当

## 技术亮点

1. **模块化设计**：清晰的组件划分，易于扩展和定制
2. **多级并行**：张量并行和专家并行的组合使用
3. **智能缓存**：vicinity刷新策略解决KV缓存陈旧问题
4. **编译优化**：PyTorch编译减少Python开销
5. **循环展开**：消除CUDA流气泡，提升GPU利用率

## 适用场景

- 需要高质量文本生成的应用
- 对推理速度有严格要求的场景
- 使用LLaDA或LLaDA-MoE模型的项目
- 需要大规模GPU集群推理的场景
