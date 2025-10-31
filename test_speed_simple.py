#!/usr/bin/env python
"""
LLaDA-MoE-7B-A1B 推理速度快速测试脚本 (单GPU版本)
用于快速验证模型是否正常工作
"""

import torch
import time
from transformers import AutoTokenizer, AutoConfig
import os

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12346'

from dinfer.model import FusedOlmoeForCausalLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM
from vllm import distributed
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config


def main():
    model_path = '/dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused'
    
    print(f"Loading model from: {model_path}")
    
    # 初始化单GPU
    device_id = 0
    device = torch.device(device_id)
    torch.cuda.set_device(device_id)
    
    # 初始化分布式（单进程）
    distributed.init_distributed_environment(1, 0, 'env://', 0, 'nccl')
    distributed.initialize_model_parallel(1, backend='nccl')
    
    # 配置专家并行
    parallel_config = ParallelConfig(enable_expert_parallel=True)
    
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        # 加载模型配置
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        
        # 创建模型
        print("Creating model...")
        model = FusedOlmoeForCausalLM(config=model_config).eval()
        model.load_weights(model_path, torch_dtype=torch.bfloat16)
        
        # 编译模型
        print("Compiling model...")
        model.forward = torch.compile(
            model.forward,
            mode='reduce-overhead',
            fullgraph=False,
            dynamic=True
        )
        
        model = model.to(device)
        
        # 加载tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        # 测试提示词
        prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she can run 6 kilometers per hour. How many kilometers can she run in 8 hours?"
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        input_ids = tokenizer(prompt_text)['input_ids']
        input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
        
        print(f'Prompt length: {input_ids.shape[1]}')
        
        # 创建解码器
        decoder = ThresholdParallelDecoder(
            temperature=0,
            threshold=0.9,
            mask_id=156895,
            eos_id=156892
        )
        
        # 创建推理引擎
        cache_factory = KVCacheFactory('dual')
        dllm = BlockWiseDiffusionLLM(
            model,
            decoder,
            BlockIteratorFactory(True),
            cache_factory=cache_factory,
            early_stop=True
        )
        
        # Warmup
        print("\nWarming up...")
        for i in range(2):
            dllm.generate(input_ids, gen_length=1024, block_length=64)
        
        # 正式测试
        print("\nStarting benchmark...")
        num_iter = 5
        gen_len = 1024
        block_len = 64
        
        start_time = time.time()
        total_tokens = 0
        
        for i in range(num_iter):
            print(f"  Iteration {i+1}/{num_iter}...")
            out = dllm.generate(input_ids, gen_length=gen_len, block_length=block_len)
            total_tokens += out.shape[1] - input_ids.shape[1]
        
        elapsed_time = time.time() - start_time
        
        # 计算指标
        tps = total_tokens / elapsed_time
        total_forward = dllm.num_forwards
        fps = total_forward / elapsed_time
        tpf = total_tokens / total_forward if total_forward > 0 else 0
        
        # 输出结果
        print("\n" + "="*80)
        print("Benchmark Results:")
        print("="*80)
        print(f"Total iterations: {num_iter}")
        print(f"Forward passes: {total_forward}")
        print(f"Total tokens: {total_tokens}")
        print(f"Time elapsed: {elapsed_time:.2f}s")
        print(f"Tokens per second (TPS): {tps:.2f}")
        print(f"Forward passes per second (FPS): {fps:.2f}")
        print(f"Tokens per forward (TPF): {tpf:.2f}")
        print("="*80)
        
        if tps >= 1000:
            print(f"✅ SUCCESS: {tps:.2f} TPS >= 1000 TPS")
        else:
            print(f"⚠️  {tps:.2f} TPS < 1000 TPS (需要更多GPU来达到目标)")
        
        # 显示生成结果
        generated_text = tokenizer.decode(
            out[0, input_ids.shape[1]:],
            skip_special_tokens=False
        )
        print("\nGenerated text:")
        print("-"*80)
        print(generated_text)
        print("-"*80)


if __name__ == '__main__':
    main()
