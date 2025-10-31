#!/usr/bin/env python
"""
比较两个LLaDA模型的配置差异
"""
from transformers import AutoConfig

def compare_models():
    # LLaDA-MoE-7B-A1B-Instruct 配置
    config1_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA-MoE-7B-A1B-Instruct/snapshots/783d3467f108d28ac0a78d3e41af16ab05cabd8d"
    
    # LLaDA2.0-flash-preview 配置
    config2_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/snapshots/0e245a7cb98e741baeac9bb46af74bc8e6db48f7"
    
    print("=== 模型配置对比 ===")
    
    try:
        config1 = AutoConfig.from_pretrained(config1_path, trust_remote_code=True)
        print(f"\n🔹 LLaDA-MoE-7B-A1B-Instruct:")
        print(f"  - 层数: {config1.num_hidden_layers}")
        print(f"  - 专家数: {config1.num_experts}")
        print(f"  - 隐藏层大小: {config1.hidden_size}")
        print(f"  - 中间层大小: {config1.intermediate_size}")
        print(f"  - MoE中间层大小: {getattr(config1, 'moe_intermediate_size', 'N/A')}")
        print(f"  - 每token专家数: {getattr(config1, 'num_experts_per_tok', 'N/A')}")
        print(f"  - Dense层数: {getattr(config1, 'first_k_dense_replace', 'N/A')}")
        
    except Exception as e:
        print(f"❌ 加载LLaDA-MoE-7B配置失败: {e}")
    
    try:
        config2 = AutoConfig.from_pretrained(config2_path, trust_remote_code=True)
        print(f"\n🔹 LLaDA2.0-flash-preview:")
        print(f"  - 层数: {config2.num_hidden_layers}")
        print(f"  - 专家数: {config2.num_experts}")
        print(f"  - 隐藏层大小: {config2.hidden_size}")
        print(f"  - 中间层大小: {config2.intermediate_size}")
        print(f"  - MoE中间层大小: {getattr(config2, 'moe_intermediate_size', 'N/A')}")
        print(f"  - 每token专家数: {getattr(config2, 'num_experts_per_tok', 'N/A')}")
        print(f"  - Dense层数: {getattr(config2, 'first_k_dense_replace', 'N/A')}")
        print(f"  - 共享专家数: {getattr(config2, 'num_shared_experts', 'N/A')}")
        
    except Exception as e:
        print(f"❌ 加载LLaDA2.0配置失败: {e}")
    
    # 计算理论参数量差异
    if 'config1' in locals() and 'config2' in locals():
        print(f"\n=== 参数量估算 ===")
        
        # LLaDA-MoE-7B 参数估算
        experts1 = config1.num_experts
        layers1 = config1.num_hidden_layers
        hidden1 = config1.hidden_size
        intermediate1 = getattr(config1, 'moe_intermediate_size', config1.intermediate_size)
        
        # 每个专家的参数量 (gate_proj + up_proj + down_proj)
        params_per_expert1 = hidden1 * intermediate1 * 2 + intermediate1 * hidden1
        total_expert_params1 = experts1 * params_per_expert1 * layers1
        
        print(f"🔹 LLaDA-MoE-7B:")
        print(f"  - 每专家参数: {params_per_expert1:,}")
        print(f"  - 专家总参数: {total_expert_params1:,}")
        print(f"  - 专家总参数(GB): {total_expert_params1 * 2 / 1024**3:.1f}")  # bfloat16
        
        # LLaDA2.0 参数估算
        experts2 = config2.num_experts
        layers2 = config2.num_hidden_layers
        hidden2 = config2.hidden_size
        intermediate2 = getattr(config2, 'moe_intermediate_size', config2.intermediate_size)
        
        params_per_expert2 = hidden2 * intermediate2 * 2 + intermediate2 * hidden2
        total_expert_params2 = experts2 * params_per_expert2 * (layers2 - getattr(config2, 'first_k_dense_replace', 0))
        
        print(f"🔹 LLaDA2.0:")
        print(f"  - 每专家参数: {params_per_expert2:,}")
        print(f"  - 专家总参数: {total_expert_params2:,}")
        print(f"  - 专家总参数(GB): {total_expert_params2 * 2 / 1024**3:.1f}")  # bfloat16
        
        print(f"\n=== 大小差异分析 ===")
        ratio = total_expert_params2 / total_expert_params1
        print(f"🔍 专家参数比例: {ratio:.1f}x")
        print(f"🔍 理论大小比例: {ratio:.1f}x")

if __name__ == "__main__":
    compare_models()
