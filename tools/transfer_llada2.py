#!/usr/bin/env python
"""
LLaDA2.0-flash-preview 模型转换脚本
将标准的 LLaDA2MoeModelLM 转换为 FusedLLaDA2MoE 格式以支持 dInfer
"""

import sys
import os
import shutil
import argparse
import torch
from transformers import AutoConfig, AutoTokenizer

try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_dir = os.getcwd() 

# 添加当前目录和父目录到 Python 路径，以便导入模块
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from modeling_fused_llada2_moe_fixed import FusedLLaDA2MoeModelLM
from transformers import AutoTokenizer, AutoModel

def convert_and_save(
    input_path: str,
    output_path: str,
    modeling_file_name: str,
    device: str = "cpu"
):
    """
    将标准的 LLaDA2MoeModelLM 转换为 FusedLLaDA2MoeModelLM
    通过融合 MoE 专家权重来优化推理性能
    """
    print(f"Loading LLaDA2.0 model from {input_path}...")
    config = AutoConfig.from_pretrained(input_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(input_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    state_dict = model.state_dict()

    num_layers = config.num_hidden_layers
    num_experts = config.num_experts
    first_k_dense_replace = config.first_k_dense_replace
    
    print(f"Model config found:")
    print(f"  - {num_layers} layers")
    print(f"  - {num_experts} experts per MoE layer")
    print(f"  - First {first_k_dense_replace} layers are dense")
    print(f"  - MoE layers start from layer {first_k_dense_replace}")

    print("Building fused LLaDA2.0 model...")
    fused_model = FusedLLaDA2MoeModelLM(config).to(device).to(torch.bfloat16)
    fused_state_dict = fused_model.state_dict()

    print("Mapping and fusing expert weights...")
    
    # 处理每一层
    for i in range(num_layers):
        # 前 first_k_dense_replace 层是普通的 MLP，不需要融合
        if i < first_k_dense_replace:
            print(f"  Layer {i}: Dense MLP (no fusion needed)")
            continue
            
        print(f"  Layer {i}: Fusing {num_experts} experts...")
        # 尝试两种可能的键名格式
        layer_prefix_with_model = f"model.layers.{i}.mlp."
        layer_prefix_without_model = f"layers.{i}.mlp."
        
        # 检查哪种格式存在
        test_key_with_model = f"{layer_prefix_with_model}experts.0.gate_proj.weight"
        test_key_without_model = f"{layer_prefix_without_model}experts.0.gate_proj.weight"
        
        if test_key_with_model in state_dict:
            layer_prefix = layer_prefix_with_model
            print(f"    Using format: model.layers.{i}.mlp.*")
        elif test_key_without_model in state_dict:
            layer_prefix = layer_prefix_without_model  
            print(f"    Using format: layers.{i}.mlp.*")
        else:
            print(f"    Error: Neither key format found for layer {i}")
            continue
        
        # 检查是否存在专家权重
        expert_keys = [key for key in state_dict.keys() if f"{layer_prefix}experts." in key]
        if not expert_keys:
            print(f"    Warning: No expert weights found for layer {i}, skipping...")
            continue
        
        # 收集所有专家的权重
        gate_weights = []
        up_weights = []
        down_weights = []
        
        for j in range(num_experts):
            gate_key = f"{layer_prefix}experts.{j}.gate_proj.weight"
            up_key = f"{layer_prefix}experts.{j}.up_proj.weight"
            down_key = f"{layer_prefix}experts.{j}.down_proj.weight"
            
            if gate_key in state_dict and up_key in state_dict and down_key in state_dict:
                gate_weights.append(state_dict[gate_key].to(device))
                up_weights.append(state_dict[up_key].to(device))
                down_weights.append(state_dict[down_key].to(device))
            else:
                print(f"    Warning: Missing weights for expert {j} in layer {i}")
        
        if len(gate_weights) != num_experts:
            print(f"    Error: Expected {num_experts} experts, found {len(gate_weights)}")
            continue
        
        # 融合专家权重
        # w1 = [gate_proj, up_proj] 拼接
        combined_w1 = torch.stack([torch.cat([g, u], dim=0) for g, u in zip(gate_weights, up_weights)])
        # w2 = down_proj
        combined_w2 = torch.stack(down_weights)
        
        # 保存融合后的权重到正确的键名
        fused_state_dict[f"{layer_prefix}w1"] = combined_w1
        fused_state_dict[f"{layer_prefix}w2"] = combined_w2
        
        print(f"    Fused w1 shape: {combined_w1.shape}")
        print(f"    Fused w2 shape: {combined_w2.shape}")
    
    print("Copying non-expert parameters...")
    # 复制所有非专家参数，处理键名映射
    for key in state_dict:
        if 'experts' not in key:
            # 处理特殊的键名映射
            if key == 'word_embeddings.weight':
                fused_state_dict['embed_tokens.weight'] = state_dict[key]
                print(f"  Mapped {key} -> embed_tokens.weight")
            elif key in fused_state_dict:
                fused_state_dict[key] = state_dict[key]
            else:
                print(f"  Warning: Key {key} not found in fused model, skipping...")

    # 加载融合后的权重
    print("Loading fused weights into model...")
    try:
        fused_model.load_state_dict(fused_state_dict, strict=False)
        print("✅ Successfully loaded fused weights")
    except Exception as e:
        print(f"❌ Error loading fused weights: {e}")
        return

    print("Updating model configuration for fused model...")
    if not hasattr(fused_model.config, "auto_map"):
        fused_model.config.auto_map = {}

    fused_model_class_name = FusedLLaDA2MoeModelLM.__name__
    full_module_class_path = f"{modeling_file_name}.{fused_model_class_name}"

    fused_model.config.auto_map["AutoModelForCausalLM"] = full_module_class_path
    if "AutoModel" in fused_model.config.auto_map:
        fused_model.config.auto_map.pop("AutoModel")
    fused_model.config.architectures = [fused_model_class_name]

    print(f"Saving fused model to {output_path}")
    os.makedirs(output_path, exist_ok=True)
    fused_model.save_pretrained(output_path)
    
    # 保存 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(input_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)

    print("Copying custom modeling files to output directory...")
    # 优先从父目录（dInfer 根目录）复制文件
    parent_dir = os.path.dirname(current_dir)
    source_files = [
        # 优先从父目录查找 fixed 版本
        os.path.join(parent_dir, f"{modeling_file_name}.py"),
        os.path.join(current_dir, "fuse_moe.py"),
        os.path.join(current_dir, "configuration_llada2_moe.py"),
        # 如果父目录没有，从当前目录查找
        os.path.join(current_dir, "configuration_lladamoe.py")
    ]

    # 复制文件，并去重
    copied_files = set()
    for src_file in source_files:
        basename = os.path.basename(src_file)
        if basename in copied_files:
            continue  # 跳过已复制的文件
        
        if os.path.exists(src_file):
            dest_file = os.path.join(output_path, basename)
            try:
                shutil.copy2(src_file, dest_file) 
                print(f"  ✅ Copied {basename} from {os.path.dirname(src_file)}")
                copied_files.add(basename)
            except Exception as e:
                print(f"  ❌ Error copying {basename}: {e}")
        else:
            print(f"  ⚠️  Source file not found: {src_file}")

    print("✅ LLaDA2.0 conversion completed!")
    print(f"✅ Fused model saved to: {output_path}")
    print("\n📋 Next steps:")
    print("1. Test the converted model with test_speed.py")
    print("2. Adjust model_path in test script to point to the fused model")
    print("3. Run performance benchmarks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert LLaDA2.0-flash-preview to FusedMoE format')
    parser.add_argument('--input',  type=str, required=True, 
                       help='Path to original LLaDA2.0 model')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save fused model')
    parser.add_argument('--modeling', type=str, default='modeling_fused_llada2_moe_fixed',
                       help='Name of the fused modeling file')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use for conversion (cpu/cuda)')
    
    args = parser.parse_args()

    input_path = args.input.rstrip('/')
    output_path = args.output

    print(f"\n{'='*60}")
    print(f"🚀 Starting LLaDA2.0 FusedMoE conversion")
    print(f"{'='*60}")
    print(f"📂 Input:  {input_path}")
    print(f"📁 Output: {output_path}")
    print(f"🖥️  Device: {args.device}")
    print(f"{'='*60}\n")
    
    convert_and_save(
        input_path=input_path,
        output_path=output_path,
        modeling_file_name=args.modeling,
        device=args.device
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Conversion completed: {input_path} -> {output_path}")
    print(f"{'='*60}")