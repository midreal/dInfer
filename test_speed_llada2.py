#!/usr/bin/env python
"""
LLaDA2.0-flash-preview 推理速度测试脚本
测试目标：验证是否能达到 1000 token/s 的推理速度
"""

import torch
import torch.distributed as dist
import os
import time
import tqdm

# 设置 CUDA 内存分配器以减少碎片化和优化内存使用
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'
from transformers import AutoTokenizer, AutoConfig
from vllm import distributed
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config, get_current_vllm_config
from multiprocessing import Process
import argparse

# 禁用 tokenizer 并行以 avoid warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# 导入 LLaDA2.0 专用的模型
import sys
sys.path.append('/home/4dtc/rio/dInfer/tools')
from modeling_fused_llada2_moe import FusedLLaDA2MoeModelLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM, HierarchyDecoder


def benchmark_inference(rank, model, tokenizer, args):
    """
    执行推理基准测试
    
    Args:
        rank: 进程 rank
        model: 模型
        tokenizer: tokenizer
        args: 参数配置
    """
    device = model.device
    
    # 测试提示词
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she can run 6 kilometers per hour. How many kilometers can she run in 8 hours?"
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(prompt_text)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    
    prompt_len = input_ids.shape[1]
    total_len = prompt_len + args.gen_len
    
    if rank == 0:
        print(f'Prompt length: {prompt_len}, Total length: {total_len}')
    
    # 创建解码器和推理引擎
    if args.use_hierarchy and args.low_threshold is not None:
        decoder = HierarchyDecoder(
            temperature=0,
            threshold=args.threshold,
            low_threshold=args.low_threshold,
            mask_id=156895,
            eos_id=156892
        )
    else:
        decoder = ThresholdParallelDecoder(
            temperature=0,
            threshold=args.threshold,
            mask_id=156895,
            eos_id=156892
        )
    
    if args.cache == 'dual':
        cache_factory = KVCacheFactory('dual')
    elif args.cache == 'prefix':
        cache_factory = KVCacheFactory('prefix')
    else:
        cache_factory = None
    
    dllm = BlockWiseDiffusionLLM(
        model,
        decoder,
        BlockIteratorFactory(True),
        cache_factory=cache_factory,
        early_stop=True
    )
    
    # Warmup - 使用torch.no_grad()节省显存
    if rank == 0:
        print('Warming up...')
    with torch.no_grad():
        for i in range(2):
            _ = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
            # 立即清理显存
            torch.cuda.empty_cache()
    
    # 正式测试
    dist.barrier()
    if rank == 0:
        print(f'Starting benchmark with {args.num_iter} iterations...')
    
    prev_forwards = dllm.num_forwards
    prev_cache_updates = dllm.cache_updates
    start_time = time.time()
    
    total_tokens = 0
    first_output = None  # 只保存第一个输出用于展示
    
    # 使用torch.no_grad()进行推理
    with torch.no_grad():
        for i in tqdm.trange(args.num_iter) if rank == 0 else range(args.num_iter):
            out = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
            total_tokens += out.shape[1] - input_ids.shape[1]
            if i == 0:
                first_output = out.clone()  # 只保存第一个输出
            # 每次迭代后清理显存
            del out
            if i % 1 == 0:  # 每次都清理
                torch.cuda.empty_cache()
    
    stop_time = time.time()
    dist.barrier()
    
    total_forward = dllm.num_forwards - prev_forwards
    total_cache_updates = dllm.cache_updates - prev_cache_updates
    elapsed_time = stop_time - start_time
    
    # 计算指标
    tps = total_tokens / elapsed_time
    fps = total_forward / elapsed_time
    tpf = total_tokens / total_forward if total_forward > 0 else 0
    
    if rank == 0:
        print('\n' + '='*80)
        print('LLaDA2.0 Benchmark Results:')
        print('='*80)
        print(f'Model: LLaDA2.0-flash-preview-fused')
        print(f'Experts: 256 per MoE layer')
        print(f'Iterations: {args.num_iter}')
        print(f'Forward passes: {total_forward}')
        print(f'Cache updates: {total_cache_updates}')
        print(f'Total tokens generated: {total_tokens}')
        print(f'Total time: {elapsed_time:.2f}s')
        print(f'Tokens per second (TPS): {tps:.2f}')
        print(f'Forward passes per second (FPS): {fps:.2f}')
        print(f'Tokens per forward (TPF): {tpf:.2f}')
        print('='*80)
        
        # 检查是否达到目标
        if tps >= 1000:
            print(f'✅ SUCCESS: Achieved {tps:.2f} TPS, exceeding 1000 TPS target!')
        else:
            print(f'⚠️  Current: {tps:.2f} TPS, Target: 1000 TPS (Gap: {1000 - tps:.2f} TPS)')
        
        # 显示生成结果
        if first_output is not None:
            generated_text = tokenizer.decode(
                first_output[0, input_ids.shape[1]:],
                skip_special_tokens=False
            )
            print('\nGenerated text (first iteration):')
            print('-'*80)
            print(generated_text)
            print('-'*80)
        print('='*80)
    
    return tps


@torch.no_grad()
def main(world_size, rank, gpu_id, args):
    """
    主函数
    
    Args:
        world_size: 总进程数
        rank: 当前进程 rank
        gpu_id: GPU ID
        args: 参数配置
    """
    print(f'Started process: rank={rank}, gpu={gpu_id}')
    
    torch.cuda.set_device(gpu_id)
    device = torch.device(gpu_id)
    
    # 初始化分布式环境
    from vllm import distributed
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12346'
    distributed.init_distributed_environment(world_size, rank, 'env://', rank, 'nccl')
    distributed.initialize_model_parallel(args.tp_size, backend='nccl')
    
    print(f'[Rank {rank}] Loading LLaDA2.0 model from: {args.model_path}')
    
    # 启用专家并行
    parallel_config = ParallelConfig(enable_expert_parallel=True)
    
    # 设置GPU内存利用率 (必须在模型创建之前设置)
    if device.type == 'cuda':
        # 获取GPU总内存
        total_memory = torch.cuda.get_device_properties(device).total_memory
        # 设置内存分配限制
        memory_limit = int(total_memory * args.gpu_memory_utilization)
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_utilization, device)
        if rank == 0:
            print(f'GPU {device} memory limit set to {args.gpu_memory_utilization*100:.1f}% ({memory_limit / 1024**3:.2f} GB)')

    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        vllm_config = get_current_vllm_config()
        if rank == 0:
            print(f"Expert Parallel Enabled: {vllm_config.parallel_config.enable_expert_parallel}")
        
        # 加载模型配置
        model_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        
        # 创建 LLaDA2.0 模型
        model = FusedLLaDA2MoeModelLM(config=model_config)
        model.load_weights(args.model_path, torch_dtype=torch.bfloat16)
        
        # 确保所有参数都是 bfloat16，并设置为推理模式
        model = model.to(torch.bfloat16).eval()
        
        # 禁用梯度计算以节省显存
        for param in model.parameters():
            param.requires_grad = False
        
        # 如果使用多GPU，启用张量并行
        if args.tp_size > 1 and args.use_tp:
            if rank == 0:
                print(f'Enabling tensor parallel with size {args.tp_size}')
            model.tensor_parallel(args.tp_size)
        
        # 暂时禁用编译以节省显存 (可选)
        # model.forward = torch.compile(
        #     model.forward,
        #     mode='reduce-overhead',
        #     fullgraph=False,
        #     dynamic=True
        # )
        
        # 移动到设备
        model = model.to(device)
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        
        # 运行基准测试
        tps = benchmark_inference(rank, model, tokenizer, args)
        
        return tps


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    
    parser = argparse.ArgumentParser(description='测试 LLaDA2.0-flash-preview 推理速度')
    parser.add_argument('--model_path', type=str, default='/dev/shm/models/LLaDA2.0-flash-preview-fused',
                       help='LLaDA2.0 融合模型路径')
    parser.add_argument('--gpu', type=str, default='0,1,2,3,4,5,6,7',
                       help='使用的GPU IDs，逗号分隔')
    parser.add_argument('--num_iter', type=int, default=5,
                       help='测试迭代次数')
    parser.add_argument('--gen_len', type=int, default=1024,
                       help='生成长度')
    parser.add_argument('--block_length', type=int, default=64,
                       help='块长度')
    parser.add_argument('--threshold', type=float, default=0.85,
                       help='解码阈值')
    parser.add_argument('--cache', type=str, default='dual',
                       choices=['', 'prefix', 'dual'],
                       help='KV缓存策略')
    parser.add_argument('--use_tp', action='store_true',
                       help='启用张量并行')
    parser.add_argument('--use_hierarchy', action='store_true',
                       help='使用分层解码')
    parser.add_argument('--low_threshold', type=float, default=None,
                       help='分层解码的低阈值')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.1,
                       help='GPU内存利用率 (0.0-1.0，默认0.1即10%)')
    
    args = parser.parse_args()
    
    # 解析GPU列表
    gpus = [int(gpu) for gpu in args.gpu.split(',')]
    args.tp_size = len(gpus)
    
    # 如果使用多个GPU，自动启用TP
    if len(gpus) > 1:
        args.use_tp = True
    
    print('LLaDA2.0 Test Configuration:')
    print(f'  Model path: {args.model_path}')
    print(f'  GPUs: {gpus}')
    print(f'  Num iterations: {args.num_iter}')
    print(f'  Generation length: {args.gen_len}')
    print(f'  Block length: {args.block_length}')
    print(f'  Threshold: {args.threshold}')
    print(f'  Cache strategy: {args.cache}')
    print(f'  Tensor parallel: {args.use_tp}')
    print()
    
    # 启动进程
    if len(gpus) == 1:
        main(1, 0, gpus[0], args)
    else:
        processes = []
        for i, gpu in enumerate(gpus):
            p = Process(target=main, args=(len(gpus), i, gpu, args))
            p.daemon = True
            processes.append(p)
            p.start()
        
        for p in processes:
            p.join()
