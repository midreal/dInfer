#!/usr/bin/env python
"""
对比原始模型和fused模型中相同专家层的权重大小和精度
"""
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoConfig
import os

def compare_expert_precision():
    # 模型路径
    original_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA-MoE-7B-A1B-Instruct/snapshots/783d3467f108d28ac0a78d3e41af16ab05cabd8d"
    fused_path = "/dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused"
    
    print("=== 专家权重精度对比 ===")
    
    # 检查fused模型是否存在
    if not os.path.exists(fused_path):
        print(f"❌ Fused模型不存在: {fused_path}")
        return
    
    print(f"📂 原始模型: {original_path}")
    print(f"📂 Fused模型: {fused_path}")
    
    try:
        # 加载原始模型
        print("\n🔄 加载原始模型...")
        original_config = AutoConfig.from_pretrained(original_path, trust_remote_code=True)
        original_model = AutoModel.from_pretrained(original_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
        original_state_dict = original_model.state_dict()
        
        print(f"✅ 原始模型加载成功")
        print(f"  - 层数: {original_config.num_hidden_layers}")
        print(f"  - 专家数: {original_config.num_experts}")
        
        # 加载fused模型
        print("\n🔄 加载Fused模型...")
        fused_config = AutoConfig.from_pretrained(fused_path, trust_remote_code=True)
        fused_model = AutoModelForCausalLM.from_pretrained(fused_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
        fused_state_dict = fused_model.state_dict()
        
        print(f"✅ Fused模型加载成功")
        
        # 选择要对比的层和专家
        test_layer = 1  # 第1层（MoE层）
        test_expert = 0  # 第0个专家
        
        print(f"\n=== 对比第{test_layer}层第{test_expert}个专家 ===")
        
        # 原始模型中的专家权重键名
        original_keys = {
            'gate': f"model.layers.{test_layer}.mlp.experts.{test_expert}.gate_proj.weight",
            'up': f"model.layers.{test_layer}.mlp.experts.{test_expert}.up_proj.weight", 
            'down': f"model.layers.{test_layer}.mlp.experts.{test_expert}.down_proj.weight"
        }
        
        # Fused模型中的融合权重键名
        fused_keys = {
            'w1': f"model.layers.{test_layer}.mlp.w1",  # [gate_proj, up_proj]融合
            'w2': f"model.layers.{test_layer}.mlp.w2"   # down_proj
        }
        
        print("🔍 检查原始模型权重:")
        original_weights = {}
        total_original_params = 0
        
        for name, key in original_keys.items():
            if key in original_state_dict:
                weight = original_state_dict[key]
                original_weights[name] = weight
                params = weight.numel()
                total_original_params += params
                print(f"  ✅ {name}: {weight.shape}, dtype: {weight.dtype}, 参数量: {params:,}")
            else:
                print(f"  ❌ {name}: 键名不存在 - {key}")
        
        print("\n🔍 检查Fused模型权重:")
        fused_weights = {}
        total_fused_params = 0
        
        for name, key in fused_keys.items():
            if key in fused_state_dict:
                weight = fused_state_dict[key]
                fused_weights[name] = weight
                if name == 'w1':
                    # w1包含所有专家的[gate_proj, up_proj]
                    expert_w1 = weight[test_expert]  # 取第test_expert个专家
                    params = expert_w1.numel()
                    print(f"  ✅ {name}[{test_expert}]: {expert_w1.shape}, dtype: {expert_w1.dtype}, 参数量: {params:,}")
                elif name == 'w2':
                    # w2包含所有专家的down_proj
                    expert_w2 = weight[test_expert]  # 取第test_expert个专家
                    params = expert_w2.numel()
                    print(f"  ✅ {name}[{test_expert}]: {expert_w2.shape}, dtype: {expert_w2.dtype}, 参数量: {params:,}")
                total_fused_params += params
            else:
                print(f"  ❌ {name}: 键名不存在 - {key}")
        
        # 验证权重一致性
        print(f"\n=== 权重一致性验证 ===")
        
        if 'w1' in fused_weights and 'gate' in original_weights and 'up' in original_weights:
            fused_w1 = fused_weights['w1'][test_expert]  # 第test_expert个专家的w1
            
            # w1应该是[gate_proj, up_proj]的拼接
            gate_size = original_weights['gate'].shape[0]
            fused_gate = fused_w1[:gate_size]
            fused_up = fused_w1[gate_size:]
            
            # 检查gate_proj
            gate_match = torch.allclose(fused_gate, original_weights['gate'], rtol=1e-5)
            print(f"🔍 Gate权重匹配: {'✅' if gate_match else '❌'}")
            
            # 检查up_proj
            up_match = torch.allclose(fused_up, original_weights['up'], rtol=1e-5)
            print(f"🔍 Up权重匹配: {'✅' if up_match else '❌'}")
        
        if 'w2' in fused_weights and 'down' in original_weights:
            fused_w2 = fused_weights['w2'][test_expert]  # 第test_expert个专家的w2
            
            # 检查down_proj
            down_match = torch.allclose(fused_w2, original_weights['down'], rtol=1e-5)
            print(f"🔍 Down权重匹配: {'✅' if down_match else '❌'}")
        
        # 参数量对比
        print(f"\n=== 参数量对比 ===")
        print(f"🔹 原始模型单个专家参数量: {total_original_params:,}")
        print(f"🔹 Fused模型单个专家参数量: {total_fused_params:,}")
        
        if total_original_params == total_fused_params:
            print("✅ 参数量一致，没有精度变化")
        else:
            ratio = total_fused_params / total_original_params if total_original_params > 0 else 0
            print(f"❌ 参数量不一致，比例: {ratio:.2f}x")
        
        # 检查整体模型大小
        print(f"\n=== 整体模型大小对比 ===")
        
        original_total_params = sum(p.numel() for p in original_model.parameters())
        fused_total_params = sum(p.numel() for p in fused_model.parameters())
        
        print(f"🔹 原始模型总参数量: {original_total_params:,}")
        print(f"🔹 Fused模型总参数量: {fused_total_params:,}")
        
        if original_total_params == fused_total_params:
            print("✅ 总参数量一致")
        else:
            ratio = fused_total_params / original_total_params
            print(f"❌ 总参数量不一致，比例: {ratio:.2f}x")
            
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    compare_expert_precision()
