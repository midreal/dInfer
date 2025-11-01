#!/usr/bin/env python
"""
快速诊断模型设备放置问题
"""

import torch
from transformers import AutoConfig
from dinfer.model import FusedOlmoeForCausalLM
import sys

def check_model_devices(model_path, device='cuda:0'):
    """检查模型所有组件的设备"""
    
    print(f"🔍 Loading config from: {model_path}")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    
    # 添加必要的属性
    if not hasattr(config, 'attention_bias'):
        config.attention_bias = False
    if not hasattr(config, 'dense_intermediate_size'):
        config.dense_intermediate_size = getattr(config, 'intermediate_size', 11008)
    if not hasattr(config, 'expert_intermediate_size'):
        config.expert_intermediate_size = getattr(config, 'moe_intermediate_size', 4096)
    if not hasattr(config, 'shared_expert_intermediate_size'):
        config.shared_expert_intermediate_size = getattr(config, 'shared_expert_intermediate_size', None)
    
    print(f"\n📦 Creating model...")
    model = FusedOlmoeForCausalLM(config=config).eval()
    
    print(f"\n📍 Moving model to {device}...")
    model = model.to(device)
    
    print(f"\n🔍 Checking parameter devices...")
    cpu_params = []
    gpu_params = []
    
    for name, param in model.named_parameters():
        if param.device.type == 'cpu':
            cpu_params.append((name, param.shape, param.dtype))
        else:
            gpu_params.append((name, param.shape, param.dtype))
    
    print(f"\n✅ GPU Parameters: {len(gpu_params)}")
    if len(gpu_params) <= 10:
        for name, shape, dtype in gpu_params:
            print(f"   {name}: {shape} ({dtype}) on GPU")
    
    if cpu_params:
        print(f"\n❌ CPU Parameters: {len(cpu_params)}")
        for name, shape, dtype in cpu_params[:20]:
            print(f"   {name}: {shape} ({dtype}) STILL ON CPU!")
        if len(cpu_params) > 20:
            print(f"   ... and {len(cpu_params) - 20} more on CPU")
    else:
        print(f"\n✅ All {len(gpu_params)} parameters are on GPU!")
    
    print(f"\n🔍 Checking buffer devices...")
    cpu_buffers = []
    gpu_buffers = []
    
    for name, buffer in model.named_buffers():
        if buffer.device.type == 'cpu':
            cpu_buffers.append((name, buffer.shape, buffer.dtype))
        else:
            gpu_buffers.append((name, buffer.shape, buffer.dtype))
    
    print(f"\n✅ GPU Buffers: {len(gpu_buffers)}")
    
    if cpu_buffers:
        print(f"\n❌ CPU Buffers: {len(cpu_buffers)}")
        for name, shape, dtype in cpu_buffers[:20]:
            print(f"   {name}: {shape} ({dtype}) STILL ON CPU!")
    else:
        print(f"\n✅ All {len(gpu_buffers)} buffers are on GPU!")
    
    # 尝试加载权重
    print(f"\n📥 Loading weights from {model_path}...")
    try:
        model.load_weights(model_path, torch_dtype=torch.bfloat16)
        print(f"✅ Weights loaded successfully")
    except Exception as e:
        print(f"❌ Error loading weights: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 再次检查设备
    print(f"\n🔍 Checking parameter devices after loading weights...")
    cpu_params_after = []
    
    for name, param in model.named_parameters():
        if param.device.type == 'cpu':
            cpu_params_after.append((name, param.shape, param.dtype))
    
    if cpu_params_after:
        print(f"\n❌ Found {len(cpu_params_after)} parameters on CPU after loading:")
        for name, shape, dtype in cpu_params_after[:20]:
            print(f"   {name}: {shape} ({dtype}) ON CPU!")
        
        print(f"\n🔧 Attempting to fix by moving to {device}...")
        for name, param in model.named_parameters():
            if param.device.type == 'cpu':
                param.data = param.data.to(device)
        
        for name, buffer in model.named_buffers():
            if buffer.device.type == 'cpu':
                buffer.data = buffer.data.to(device)
        
        # 验证修复
        still_cpu = [name for name, p in model.named_parameters() if p.device.type == 'cpu']
        if still_cpu:
            print(f"❌ Still {len(still_cpu)} parameters on CPU!")
        else:
            print(f"✅ All parameters now on GPU!")
    else:
        print(f"✅ All parameters are on GPU after loading!")
    
    # 测试简单推理
    print(f"\n🧪 Testing simple forward pass...")
    try:
        input_ids = torch.tensor([[1, 2, 3, 4, 5]]).to(device)
        with torch.no_grad():
            output = model(input_ids)
        print(f"✅ Forward pass successful!")
        print(f"   Output shape: {output.logits.shape}")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"Diagnosis complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "/dev/shm/models/LLaDA2.0-flash-preview-fused"
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    print(f"{'='*60}")
    print(f"Device Placement Diagnostics")
    print(f"{'='*60}")
    print(f"Model path: {model_path}")
    print(f"Target device: {device}")
    print(f"{'='*60}\n")
    
    check_model_devices(model_path, device)
