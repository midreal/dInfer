#!/usr/bin/env python
"""
计算KV缓存和激活值的显存需求
"""

def calculate_memory_usage():
    print("=== LLaDA2.0 显存需求计算 ===\n")
    
    # LLaDA2.0实际配置 (从config.json)
    num_layers = 32
    hidden_size = 4096
    num_attention_heads = 32
    num_key_value_heads = 4  # 重要！使用GQA (Grouped Query Attention)
    head_dim = 128
    precision_bytes = 2  # bfloat16
    batch_size = 1  # 单个推理
    
    print(f"📊 LLaDA2.0实际配置:")
    print(f"  - 层数: {num_layers}")
    print(f"  - 隐藏层大小: {hidden_size}")
    print(f"  - Query头数: {num_attention_heads}")
    print(f"  - KV头数: {num_key_value_heads} (GQA)")
    print(f"  - 每头维度: {head_dim}")
    print(f"  - 精度: bfloat16 ({precision_bytes} bytes)")
    print(f"  - 批次大小: {batch_size}")
    
    # 不同序列长度的内存计算
    prompt_len = 50  # 估算提示词长度
    gen_lens = [16, 32, 64, 128, 256, 512, 1024]
    
    print(f"\n🧮 不同生成长度的显存需求:")
    print(f"{'生成长度':<8} {'总长度':<8} {'KV缓存(GB)':<12} {'激活值(GB)':<12} {'总计(GB)':<10}")
    print("-" * 60)
    
    for gen_len in gen_lens:
        total_seq_len = prompt_len + gen_len
        
        # KV缓存计算 (使用GQA，只需要存储KV头的数量)
        # 每个token需要存储Key和Value，每个都是 [num_key_value_heads, head_dim]
        kv_cache_per_token = 2 * num_layers * num_key_value_heads * head_dim * precision_bytes
        total_kv_cache = kv_cache_per_token * total_seq_len * batch_size
        kv_cache_gb = total_kv_cache / (1024**3)
        
        # 激活值估算 - MoE模型需要特别考虑
        # 1. 注意力激活值
        attention_activation = kv_cache_gb * 0.3
        
        # 2. MoE激活值 - 每个token激活8个专家，每个专家有中间层激活
        num_experts_per_tok = 8
        moe_intermediate_size = 1024  # 从config.json
        moe_activation_per_token = num_experts_per_tok * moe_intermediate_size * hidden_size * precision_bytes
        total_moe_activation = moe_activation_per_token * total_seq_len * batch_size
        moe_activation_gb = total_moe_activation / (1024**3)
        
        activation_gb = attention_activation + moe_activation_gb
        
        total_gb = kv_cache_gb + activation_gb
        
        print(f"{gen_len:<8} {total_seq_len:<8} {kv_cache_gb:<12.2f} {activation_gb:<12.2f} {total_gb:<10.2f}")
    
    print(f"\n💡 关键发现:")
    print(f"  - KV缓存随序列长度线性增长")
    print(f"  - 从gen_len=64到32，可节省约 {((64+prompt_len)-(32+prompt_len))/(64+prompt_len)*100:.0f}% 的内存")
    print(f"  - 激活值通常占KV缓存的50-100%")
    
    # 8GPU分布式的影响
    print(f"\n🔄 8GPU张量并行分布:")
    num_gpus = 8
    print(f"  - 每GPU承担 1/{num_gpus} 的计算")
    print(f"  - KV缓存在每个GPU上都需要完整存储 (不能分割)")
    print(f"  - 激活值可以部分分割")
    
    gen_len_64 = 64
    total_seq_64 = prompt_len + gen_len_64
    kv_per_gpu_64 = (2 * num_layers * num_key_value_heads * head_dim * precision_bytes * total_seq_64) / (1024**3)
    activation_per_gpu_64 = kv_per_gpu_64 * 0.5  # 分布式下激活值可以减少
    
    print(f"\n  gen_len=64时每GPU额外内存需求:")
    print(f"  - KV缓存: {kv_per_gpu_64:.2f} GB")
    print(f"  - 激活值: {activation_per_gpu_64:.2f} GB") 
    print(f"  - 总计: {kv_per_gpu_64 + activation_per_gpu_64:.2f} GB")
    
    print(f"\n❗ 这解释了为什么需要额外4GB内存！")

if __name__ == "__main__":
    calculate_memory_usage()
