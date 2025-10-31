#!/usr/bin/env python
"""
LLaDA2.0 多节点分布式推理脚本
支持跨多台机器的分布式推理
"""

import torch
import torch.distributed as dist
import os
import time
import tqdm
import argparse
from multiprocessing import Process

# 设置 CUDA 内存分配器
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

from transformers import AutoTokenizer, AutoConfig
from vllm import distributed
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config, get_current_vllm_config

# 禁用 tokenizer 并行
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# 导入 LLaDA2.0 专用的模型
import sys
sys.path.append('/home/4dtc/rio/dInfer/tools')
from modeling_fused_llada2_moe import FusedLLaDA2MoeModelLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM, HierarchyDecoder


def init_distributed_environment(rank, world_size, master_addr, master_port):
    """
    初始化多节点分布式环境
    """
    # 设置分布式环境变量
    os.environ['MASTER_ADDR'] = master_addr
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RANK'] = str(rank)
    
    # 初始化进程组
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    print(f'[Rank {rank}] Distributed environment initialized')
    print(f'  - World size: {world_size}')
    print(f'  - Master: {master_addr}:{master_port}')


def benchmark_inference(rank, model, tokenizer, args):
    """执行推理基准测试"""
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
    
    # 创建解码器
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
    
    # 创建缓存工厂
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
    
    # Warmup
    if rank == 0:
        print('Warming up...')
    with torch.no_grad():
        for i in range(2):
            _ = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
            torch.cuda.empty_cache()
    
    # 同步所有进程
    dist.barrier()
    if rank == 0:
        print(f'Starting benchmark with {args.num_iter} iterations...')
    
    prev_forwards = dllm.num_forwards
    prev_cache_updates = dllm.cache_updates
    start_time = time.time()
    
    total_tokens = 0
    first_output = None
    
    # 推理测试
    with torch.no_grad():
        for i in tqdm.trange(args.num_iter) if rank == 0 else range(args.num_iter):
            out = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
            total_tokens += out.shape[1] - input_ids.shape[1]
            if i == 0:
                first_output = out.clone()
            del out
            if i % 1 == 0:
                torch.cuda.empty_cache()
    
    stop_time = time.time()
    dist.barrier()
    
    # 计算性能指标
    total_forward = dllm.num_forwards - prev_forwards
    total_cache_updates = dllm.cache_updates - prev_cache_updates
    elapsed_time = stop_time - start_time
    
    tps = total_tokens / elapsed_time
    fps = total_forward / elapsed_time
    tpf = total_tokens / total_forward if total_forward > 0 else 0
    
    if rank == 0:
        print('\n' + '='*80)
        print('LLaDA2.0 Multi-Node Benchmark Results:')
        print('='*80)
        print(f'Model: LLaDA2.0-flash-preview-fused')
        print(f'Nodes: {args.nnodes}')
        print(f'Total GPUs: {args.world_size}')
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


def main(local_rank, node_rank, args):
    """主函数"""
    # 计算全局rank
    global_rank = node_rank * args.nproc_per_node + local_rank
    
    print(f'Started process: node_rank={node_rank}, local_rank={local_rank}, global_rank={global_rank}')
    
    # 设置CUDA设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    
    # 初始化分布式环境
    init_distributed_environment(global_rank, args.world_size, args.master_addr, args.master_port)
    
    # 设置GPU内存利用率
    if device.type == 'cuda':
        total_memory = torch.cuda.get_device_properties(device).total_memory
        memory_limit = int(total_memory * args.gpu_memory_utilization)
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_utilization, device)
        if global_rank == 0:
            print(f'GPU {device} memory limit set to {args.gpu_memory_utilization*100:.1f}% ({memory_limit / 1024**3:.2f} GB)')

    # 启用专家并行
    parallel_config = ParallelConfig(enable_expert_parallel=True)
    
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        vllm_config = get_current_vllm_config()
        if global_rank == 0:
            print(f"Expert Parallel Enabled: {vllm_config.parallel_config.enable_expert_parallel}")
        
        # 加载模型配置
        model_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        
        # 创建模型
        model = FusedLLaDA2MoeModelLM(model_config)
        model.load_weights(args.model_path, torch_dtype=torch.bfloat16)
        
        # 设置为推理模式并禁用梯度
        model = model.to(torch.bfloat16).eval()
        for param in model.parameters():
            param.requires_grad = False
        
        # 启用张量并行
        if args.world_size > 1:
            if global_rank == 0:
                print(f'Enabling tensor parallel with size {args.world_size}')
            model.tensor_parallel(args.world_size)
        
        # 移动到设备
        model = model.to(device)
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        
        # 运行基准测试
        tps = benchmark_inference(global_rank, model, tokenizer, args)
        
        return tps


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='多节点LLaDA2.0推理测试')
    parser.add_argument('--model_path', type=str, default='/dev/shm/models/LLaDA2.0-flash-preview-fused',
                       help='LLaDA2.0 融合模型路径')
    parser.add_argument('--master_addr', type=str, required=True,
                       help='主节点IP地址')
    parser.add_argument('--master_port', type=int, default=12346,
                       help='主节点端口')
    parser.add_argument('--nnodes', type=int, required=True,
                       help='节点数量')
    parser.add_argument('--node_rank', type=int, required=True,
                       help='当前节点rank (0为主节点)')
    parser.add_argument('--nproc_per_node', type=int, default=8,
                       help='每个节点的GPU数量')
    parser.add_argument('--num_iter', type=int, default=3,
                       help='测试迭代次数')
    parser.add_argument('--gen_len', type=int, default=32,
                       help='生成长度')
    parser.add_argument('--block_length', type=int, default=8,
                       help='块长度')
    parser.add_argument('--threshold', type=float, default=0.85,
                       help='解码阈值')
    parser.add_argument('--cache', type=str, default='dual',
                       choices=['', 'prefix', 'dual'],
                       help='KV缓存策略')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.8,
                       help='GPU内存利用率')
    parser.add_argument('--use_hierarchy', action='store_true',
                       help='使用分层解码')
    parser.add_argument('--low_threshold', type=float, default=None,
                       help='分层解码的低阈值')
    
    args = parser.parse_args()
    
    # 计算总GPU数
    args.world_size = args.nnodes * args.nproc_per_node
    
    print('Multi-Node LLaDA2.0 Configuration:')
    print(f'  Model path: {args.model_path}')
    print(f'  Master: {args.master_addr}:{args.master_port}')
    print(f'  Nodes: {args.nnodes}')
    print(f'  Node rank: {args.node_rank}')
    print(f'  GPUs per node: {args.nproc_per_node}')
    print(f'  Total GPUs: {args.world_size}')
    print(f'  Memory utilization: {args.gpu_memory_utilization*100:.1f}%')
    print()
    
    # 启动多进程
    torch.multiprocessing.set_start_method('spawn')
    processes = []
    
    for local_rank in range(args.nproc_per_node):
        p = Process(target=main, args=(local_rank, args.node_rank, args))
        p.daemon = True
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()
