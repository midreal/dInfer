#!/usr/bin/env python
"""
简化版权重对比脚本：直接加载state_dict对比权重精度和大小
"""
import torch
from transformers import AutoModel, AutoConfig
from safetensors import safe_open
import os

def compare_weights_simple():
    print("=== 简化版专家权重精度对比 ===")
    
    # 模型路径
    original_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA-MoE-7B-A1B-Instruct/snapshots/783d3467f108d28ac0a78d3e41af16ab05cabd8d"
    fused_path = "/dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused"
    
    print(f"📂 原始模型: {original_path}")
    print(f"📂 Fused模型: {fused_path}")
    
    try:
        # 加载原始模型配置
        print("\n🔄 加载原始模型配置...")
        original_config = AutoConfig.from_pretrained(original_path, trust_remote_code=True)
        print(f"✅ 原始模型配置加载成功")
        print(f"  - 层数: {original_config.num_hidden_layers}")
        print(f"  - 专家数: {original_config.num_experts}")
        
        # 加载原始模型的第一个safetensors文件
        print("\n🔄 加载原始模型权重...")
        original_safetensors = os.path.join(original_path, "model-00001-of-00003.safetensors")
        original_weights = {}
        
        with safe_open(original_safetensors, framework="pt", device="cpu") as f:
            for key in f.keys():
                if "layers.1.mlp.experts.0" in key:  # 第1层第0个专家
                    original_weights[key] = f.get_tensor(key)
                    print(f"  📦 {key}: {f.get_tensor(key).shape}, dtype: {f.get_tensor(key).dtype}")
        
        # 加载fused模型配置
        print("\n🔄 加载Fused模型配置...")
        fused_config_path = os.path.join(fused_path, "config.json")
        if not os.path.exists(fused_config_path):
            print(f"❌ Fused模型配置文件不存在")
            return
            
        # 加载fused模型的safetensors文件
        print("\n🔄 加载Fused模型权重...")
        fused_safetensors = os.path.join(fused_path, "model-00001-of-00007.safetensors")
        fused_weights = {}
        
        with safe_open(fused_safetensors, framework="pt", device="cpu") as f:
            for key in f.keys():
                if "layers.1.mlp.w1" in key or "layers.1.mlp.w2" in key:  # 第1层的融合权重
                    fused_weights[key] = f.get_tensor(key)
                    print(f"  📦 {key}: {f.get_tensor(key).shape}, dtype: {f.get_tensor(key).dtype}")
        
        # 对比分析
        print(f"\n=== 权重对比分析 ===")
        
        # 查找对应的原始权重
        test_expert = 0
        original_gate_key = f"model.layers.1.mlp.experts.{test_expert}.gate_proj.weight"
        original_up_key = f"model.layers.1.mlp.experts.{test_expert}.up_proj.weight"
        original_down_key = f"model.layers.1.mlp.experts.{test_expert}.down_proj.weight"
        
        fused_w1_key = "model.layers.1.mlp.w1"
        fused_w2_key = "model.layers.1.mlp.w2"
        
        print(f"🔍 对比第1层第{test_expert}个专家:")
        
        # 检查原始权重
        if original_gate_key in original_weights and original_up_key in original_weights:
            gate_weight = original_weights[original_gate_key]
            up_weight = original_weights[original_up_key]
            
            print(f"  📊 原始权重:")
            print(f"    - gate_proj: {gate_weight.shape}, dtype: {gate_weight.dtype}, 参数量: {gate_weight.numel():,}")
            print(f"    - up_proj: {up_weight.shape}, dtype: {up_weight.dtype}, 参数量: {up_weight.numel():,}")
            
            original_total_params = gate_weight.numel() + up_weight.numel()
            
            if original_down_key in original_weights:
                down_weight = original_weights[original_down_key]
                print(f"    - down_proj: {down_weight.shape}, dtype: {down_weight.dtype}, 参数量: {down_weight.numel():,}")
                original_total_params += down_weight.numel()
            
            print(f"  📊 原始专家总参数量: {original_total_params:,}")
        
        # 检查fused权重
        if fused_w1_key in fused_weights:
            fused_w1 = fused_weights[fused_w1_key]
            print(f"  📊 Fused权重:")
            print(f"    - w1 (全部专家): {fused_w1.shape}, dtype: {fused_w1.dtype}")
            
            # 提取第test_expert个专家的w1
            if len(fused_w1.shape) >= 3:  # [num_experts, hidden_size, intermediate_size]
                expert_w1 = fused_w1[test_expert]
                print(f"    - w1[{test_expert}]: {expert_w1.shape}, dtype: {expert_w1.dtype}, 参数量: {expert_w1.numel():,}")
                
                fused_total_params = expert_w1.numel()
                
                if fused_w2_key in fused_weights:
                    fused_w2 = fused_weights[fused_w2_key]
                    expert_w2 = fused_w2[test_expert]
                    print(f"    - w2[{test_expert}]: {expert_w2.shape}, dtype: {expert_w2.dtype}, 参数量: {expert_w2.numel():,}")
                    fused_total_params += expert_w2.numel()
                
                print(f"  📊 Fused专家总参数量: {fused_total_params:,}")
                
                # 对比参数量
                if 'original_total_params' in locals():
                    if original_total_params == fused_total_params:
                        print("✅ 参数量一致，没有精度变化导致的大小增加")
                    else:
                        ratio = fused_total_params / original_total_params
                        print(f"❌ 参数量不一致，比例: {ratio:.2f}x")
                        
                        # 分析可能的原因
                        if ratio > 1:
                            print("🔍 可能原因：")
                            print("  - 数据类型转换 (如 bfloat16 -> float32)")
                            print("  - 权重重组时的填充")
                            print("  - 额外的元数据存储")
        
        # 检查文件大小
        print(f"\n=== 文件大小对比 ===")
        
        # 原始模型文件大小
        original_size = 0
        for file in os.listdir(original_path):
            if file.endswith('.safetensors'):
                file_path = os.path.join(original_path, file)
                original_size += os.path.getsize(file_path)
        
        # Fused模型文件大小  
        fused_size = 0
        for file in os.listdir(fused_path):
            if file.endswith('.safetensors'):
                file_path = os.path.join(fused_path, file)
                fused_size += os.path.getsize(file_path)
        
        print(f"📊 原始模型文件大小: {original_size / 1024**3:.2f} GB")
        print(f"📊 Fused模型文件大小: {fused_size / 1024**3:.2f} GB")
        
        if original_size > 0:
            size_ratio = fused_size / original_size
            print(f"📊 大小比例: {size_ratio:.2f}x")
            
            if abs(size_ratio - 1.0) < 0.01:
                print("✅ 文件大小基本一致")
            elif size_ratio > 1.1:
                print("❌ Fused模型明显更大")
            else:
                print("✅ 大小差异在合理范围内")
                
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    compare_weights_simple()
