#!/usr/bin/env python
"""
分析不同block_length对内存的影响
"""

def analyze_block_length_impact():
    print("=== Block Length 内存影响分析 ===\n")
    
    # LLaDA2.0配置
    hidden_size = 4096
    num_experts_per_tok = 8
    moe_intermediate_size = 1024
    precision_bytes = 2  # bfloat16
    
    # 不同的block_length设置
    block_lengths = [8, 16, 32, 64, 128, 256]
    gen_len = 32  # 固定生成长度
    
    print(f"📊 不同Block Length的内存需求 (gen_len={gen_len}):")
    print(f"{'Block Length':<12} {'激活内存(MB)':<15} {'相对节省':<10}")
    print("-" * 40)
    
    baseline_memory = None
    
    for block_len in block_lengths:
        # 计算每个块的激活内存
        # 主要是MoE专家的激活值
        block_activation = (
            block_len * 
            num_experts_per_tok * 
            moe_intermediate_size * 
            hidden_size * 
            precision_bytes
        )
        
        block_activation_mb = block_activation / (1024**2)
        
        if baseline_memory is None:
            baseline_memory = block_activation_mb
            relative_save = "baseline"
        else:
            save_ratio = (baseline_memory - block_activation_mb) / baseline_memory * 100
            relative_save = f"-{save_ratio:.1f}%"
        
        print(f"{block_len:<12} {block_activation_mb:<15.1f} {relative_save:<10}")
    
    print(f"\n💡 关键发现:")
    print(f"  - Block Length 与激活内存成正比")
    print(f"  - 从64减少到16，可节省75%的块激活内存")
    print(f"  - 从32减少到8，可节省75%的块激活内存")
    
    print(f"\n🔍 推荐设置:")
    print(f"  - 内存紧张: block_length=8 或 16")
    print(f"  - 平衡性能: block_length=32")
    print(f"  - 追求速度: block_length=64 (如果内存足够)")
    
    print(f"\n⚠️  注意事项:")
    print(f"  - 更小的block_length可能影响生成质量")
    print(f"  - 需要在内存和性能之间找到平衡")
    print(f"  - 对于你的情况，建议尝试 block_length=8")

if __name__ == "__main__":
    analyze_block_length_impact()
