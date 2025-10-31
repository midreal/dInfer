#!/usr/bin/env python
"""
调试脚本：检查LLaDA2.0模型的实际权重键名结构
"""
import torch
from transformers import AutoConfig, AutoModel

def debug_model_keys(model_path):
    print(f"Loading model from: {model_path}")
    
    # 加载配置和模型
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    state_dict = model.state_dict()
    
    print(f"\nModel config:")
    print(f"  - num_hidden_layers: {config.num_hidden_layers}")
    print(f"  - num_experts: {config.num_experts}")
    print(f"  - first_k_dense_replace: {getattr(config, 'first_k_dense_replace', 'Not found')}")
    
    print(f"\nTotal parameters: {len(state_dict)}")
    
    # 查找所有包含 'expert' 的键名
    expert_keys = [key for key in state_dict.keys() if 'expert' in key.lower()]
    print(f"\nFound {len(expert_keys)} expert-related keys")
    
    if expert_keys:
        print("\nFirst 10 expert keys:")
        for key in expert_keys[:10]:
            print(f"  {key}")
    
    # 查找MLP相关的键名
    mlp_keys = [key for key in state_dict.keys() if 'mlp' in key.lower()]
    print(f"\nFound {len(mlp_keys)} MLP-related keys")
    
    if mlp_keys:
        print("\nFirst 10 MLP keys:")
        for key in mlp_keys[:10]:
            print(f"  {key}")
    
    # 查找第1层的所有键名（应该是MoE层）
    layer1_keys = [key for key in state_dict.keys() if 'layers.1.' in key]
    print(f"\nLayer 1 keys ({len(layer1_keys)} total):")
    for key in layer1_keys:
        print(f"  {key}")
    
    # 查找第2层的所有键名
    layer2_keys = [key for key in state_dict.keys() if 'layers.2.' in key]
    print(f"\nLayer 2 keys ({len(layer2_keys)} total):")
    for key in layer2_keys[:5]:  # 只显示前5个
        print(f"  {key}")
    if len(layer2_keys) > 5:
        print(f"  ... and {len(layer2_keys) - 5} more")

if __name__ == "__main__":
    model_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/snapshots/0e245a7cb98e741baeac9bb46af74bc8e6db48f7"
    debug_model_keys(model_path)
