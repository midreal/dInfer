#!/usr/bin/env python
"""
检查模型索引文件中的键名模式
"""
import json

def check_model_index():
    index_path = "/home/4dtc/.cache/huggingface/hub/models--inclusionAI--LLaDA2.0-flash-preview/snapshots/0e245a7cb98e741baeac9bb46af74bc8e6db48f7/model.safetensors.index.json"
    
    with open(index_path, 'r') as f:
        index_data = json.load(f)
    
    weight_map = index_data.get("weight_map", {})
    
    print(f"Total weights in index: {len(weight_map)}")
    
    # 查找包含 model.layers 的键
    model_layers_keys = [key for key in weight_map.keys() if "model.layers" in key]
    print(f"\nKeys with 'model.layers': {len(model_layers_keys)}")
    
    if model_layers_keys:
        print("First 5 'model.layers' keys:")
        for key in model_layers_keys[:5]:
            print(f"  {key}")
    
    # 查找只包含 layers 的键
    layers_only_keys = [key for key in weight_map.keys() if key.startswith("layers.") and "model." not in key]
    print(f"\nKeys with 'layers.' only: {len(layers_only_keys)}")
    
    if layers_only_keys:
        print("First 5 'layers.' only keys:")
        for key in layers_only_keys[:5]:
            print(f"  {key}")
    
    # 查找专家权重
    expert_keys = [key for key in weight_map.keys() if "expert" in key.lower()]
    print(f"\nExpert keys: {len(expert_keys)}")
    
    if expert_keys:
        print("First 5 expert keys:")
        for key in expert_keys[:5]:
            print(f"  {key}")
    
    # 查找第1层的键
    layer1_keys = [key for key in weight_map.keys() if ".1." in key or "layers.1." in key or "model.layers.1." in key]
    print(f"\nLayer 1 related keys: {len(layer1_keys)}")
    
    if layer1_keys:
        print("First 10 Layer 1 keys:")
        for key in layer1_keys[:10]:
            print(f"  {key}")

if __name__ == "__main__":
    check_model_index()
