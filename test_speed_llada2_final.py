#!/usr/bin/env python
"""
LLaDA2.0-flash-preview-fused 推理速度测试脚本 - 最终版本
修复所有已知问题，确保模型能够正确运行
"""

import torch
import torch.distributed as dist
import os
import sys
import time
import tqdm
import json
import shutil
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置环境变量
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # 异步执行

from transformers import AutoTokenizer
from vllm import distributed
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config, get_current_vllm_config
from multiprocessing import Process
import argparse

# 导入 dinfer 组件
try:
    from dinfer import BlockIteratorFactory, KVCacheFactory
    from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM, HierarchyDecoder
except ImportError as e:
    print(f"Error importing dinfer components: {e}")
    print("Please ensure dinfer is properly installed")
    sys.exit(1)

# 导入 LLaDA2 模型
try:
    # 添加当前目录到 Python 路径以导入 modeling_fused_llada2_moe_fixed
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    from modeling_fused_llada2_moe_fixed import FusedLLaDA2MoeModelLM
    print("✅ Successfully imported FusedLLaDA2MoeModelLM")
except ImportError as e:
    print(f"Error importing FusedLLaDA2MoeModelLM: {e}")
    print("Please ensure modeling_fused_llada2_moe_fixed.py is in the current directory")
    sys.exit(1)


def prepare_llada2_model(model_path):
    """
    准备 LLaDA2 模型文件，使其与 dinfer 兼容
    """
    model_path = Path(model_path)
    
    # 复制修复后的模型文件到模型目录
    fixed_modeling_file = Path(__file__).parent / "modeling_fused_llada2_moe_fixed.py"
    if fixed_modeling_file.exists():
        target_file = model_path / "modeling_fused_llada2_moe.py"
        shutil.copy2(fixed_modeling_file, target_file)
        print(f"Copied fixed modeling file to {target_file}")
    
    # 检查配置文件并修复
    config_file = model_path / "config.json"
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # 确保使用正确的架构和自动映射
        config["architectures"] = ["FusedOlmoeForCausalLM"]
        config["auto_map"] = {
            "AutoConfig": "configuration_llada2_moe.LLaDA2MoeConfig",
            "AutoModelForCausalLM": "modeling_fused_llada2_moe_fixed.FusedLLaDA2MoeModelLM"
        }
        
        # 添加兼容性字段
        if "model_type" not in config:
            config["model_type"] = "llada2_moe"
        
        if "moe_layer_freq" not in config:
            # 根据 first_k_dense_replace 生成 moe_layer_freq
            first_k = config.get("first_k_dense_replace", 1)
            num_layers = config.get("num_hidden_layers", 32)
            config["moe_layer_freq"] = [0] * first_k + [1] * (num_layers - first_k)
        
        # 保存更新的配置
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print("Updated config.json for compatibility")
    
    return True


def benchmark_inference(rank, model, tokenizer, args):
    """
    执行推理基准测试
    """
    device = model.device
    
    # 测试提示词
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she can run 6 kilometers per hour. How many kilometers can she run in 8 hours?"
    
    # 应用聊天模板
    try:
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except:
        # 如果聊天模板失败，直接使用原始文本
        prompt_text = prompt
    
    input_ids = tokenizer(prompt_text, return_tensors="pt")['input_ids'].to(device)
    
    prompt_len = input_ids.shape[1]
    total_len = prompt_len + args.gen_len
    
    if rank == 0:
        print(f'Prompt length: {prompt_len}, Total length: {total_len}')
    
    # 创建解码器和推理引擎
    eos_id = tokenizer.eos_token_id or 156892
    mask_id = tokenizer.mask_token_id or eos_id
    
    if args.use_hierarchy and args.low_threshold is not None:
        decoder = HierarchyDecoder(
            temperature=0,
            threshold=args.threshold,
            low_threshold=args.low_threshold,
            mask_id=mask_id,
            eos_id=eos_id
        )
    else:
        decoder = ThresholdParallelDecoder(
            temperature=0,
            threshold=args.threshold,
            mask_id=mask_id,
            eos_id=eos_id
        )
    
    # 缓存工厂
    cache_factory = None
    if args.cache == 'dual':
        cache_factory = KVCacheFactory('dual')
    elif args.cache == 'prefix':
        cache_factory = KVCacheFactory('prefix')
    
    # 创建推理引擎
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
    
    try:
        for i in range(2):
            _ = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
    except Exception as e:
        print(f"Warmup failed: {e}")
        
        # 调试：检查模型设备
        if rank == 0:
            print("\n🔍 Debugging device placement:")
            cpu_params = []
            for name, param in model.named_parameters():
                if param.device.type == 'cpu':
                    cpu_params.append(name)
            
            if cpu_params:
                print(f"❌ Found {len(cpu_params)} parameters on CPU:")
                for name in cpu_params[:20]:  # 只显示前20个
                    print(f"    - {name}")
                if len(cpu_params) > 20:
                    print(f"    ... and {len(cpu_params) - 20} more")
            else:
                print(f"✅ All model parameters are on GPU")
            
            # 检查 buffers
            cpu_buffers = []
            for name, buffer in model.named_buffers():
                if buffer.device.type == 'cpu':
                    cpu_buffers.append(name)
            
            if cpu_buffers:
                print(f"❌ Found {len(cpu_buffers)} buffers on CPU:")
                for name in cpu_buffers[:20]:
                    print(f"    - {name}")
            else:
                print(f"✅ All model buffers are on GPU")
        
        # 不要继续执行，因为设备不匹配会导致所有推理失败
        return 0.0
    
    # 正式测试
    dist.barrier()
    if rank == 0:
        print(f'Starting benchmark with {args.num_iter} iterations...')
    
    prev_forwards = dllm.num_forwards
    prev_cache_updates = dllm.cache_updates
    start_time = time.time()
    
    total_tokens = 0
    outputs = []
    errors = 0
    
    for i in tqdm.trange(args.num_iter) if rank == 0 else range(args.num_iter):
        try:
            out = dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
            total_tokens += out.shape[1] - input_ids.shape[1]
            if i == 0:
                outputs.append(out)
        except Exception as e:
            errors += 1
            if rank == 0:
                print(f"\nError in iteration {i}: {e}")
            continue
    
    stop_time = time.time()
    dist.barrier()
    
    total_forward = dllm.num_forwards - prev_forwards
    total_cache_updates = dllm.cache_updates - prev_cache_updates
    elapsed_time = stop_time - start_time
    successful_iters = args.num_iter - errors
    
    # 计算指标
    if successful_iters > 0:
        tps = total_tokens / elapsed_time
        fps = total_forward / elapsed_time
        tpf = total_tokens / total_forward if total_forward > 0 else 0
    else:
        tps = fps = tpf = 0
    
    if rank == 0:
        print('\n' + '='*80)
        print('LLaDA2 Benchmark Results:')
        print('='*80)
        print(f'Model: LLaDA2.0-flash-preview-fused')
        print(f'Total iterations: {args.num_iter}')
        print(f'Successful iterations: {successful_iters}')
        print(f'Failed iterations: {errors}')
        print(f'Forward passes: {total_forward}')
        print(f'Cache updates: {total_cache_updates}')
        print(f'Total tokens generated: {total_tokens}')
        print(f'Total time: {elapsed_time:.2f}s')
        print(f'Tokens per second (TPS): {tps:.2f}')
        print(f'Forward passes per second (FPS): {fps:.2f}')
        print(f'Tokens per forward (TPF): {tpf:.2f}')
        print('='*80)
        
        # 显示生成结果
        if outputs and len(outputs) > 0:
            try:
                generated_text = tokenizer.decode(
                    outputs[0][0, input_ids.shape[1]:],
                    skip_special_tokens=False
                )
                print('\nGenerated text (first iteration):')
                print('-'*80)
                print(generated_text)
                print('-'*80)
            except Exception as e:
                print(f"Error decoding output: {e}")
        print('='*80)
    
    return tps


@torch.no_grad()
def main(world_size, rank, gpu_id, args):
    """
    主函数 - 使用 FusedLLaDA2MoeModelLM 运行 LLaDA2
    """
    print(f'Started process: rank={rank}, gpu={gpu_id}')
    
    # 设置 CUDA 设备
    torch.cuda.set_device(gpu_id)
    device = torch.device(f'cuda:{gpu_id}')
    
    # 准备模型文件
    if rank == 0:
        prepare_llada2_model(args.model_path)
    
    # 初始化分布式环境
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12347'
    
    try:
        distributed.init_distributed_environment(world_size, rank, 'env://', rank, 'nccl')
        distributed.initialize_model_parallel(args.tp_size, backend='nccl')
    except Exception as e:
        print(f"[Rank {rank}] Error initializing distributed environment: {e}")
        return None
    
    print(f'[Rank {rank}] Loading LLaDA2 model from: {args.model_path}')
    
    # 启用专家并行
    parallel_config = ParallelConfig(enable_expert_parallel=True)
    
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        vllm_config = get_current_vllm_config()
        if rank == 0:
            print(f"Expert Parallel Enabled: {vllm_config.parallel_config.enable_expert_parallel}")
        
        # 加载配置
        from transformers import AutoConfig
        try:
            # 先尝试标准方式加载
            model_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
            
            # FusedLLaDA2MoeModelLM 需要的基本配置 - 非常简化
            # 只设置最必要的属性
            
            if not hasattr(model_config, 'clip_qkv'):
                model_config.clip_qkv = None
            if not hasattr(model_config, 'norm_topk_prob'):
                model_config.norm_topk_prob = True
            if not hasattr(model_config, 'pad_token_id'):
                model_config.pad_token_id = 156892
            if not hasattr(model_config, 'pruned_heads'):
                model_config.pruned_heads = {}
            if not hasattr(model_config, 'eos_token_id'):
                model_config.eos_token_id = 156892
            if not hasattr(model_config, 'bos_token_id'):
                model_config.bos_token_id = 156891
                
        except Exception as e:
            print(f"[Rank {rank}] Error loading config: {e}")
            return None
        
        if rank == 0:
            print(f"\nModel Configuration:")
            print(f"  Model type: {model_config.model_type}")
            print(f"  Hidden size: {model_config.hidden_size}")
            print(f"  Num layers: {model_config.num_hidden_layers}")
            print(f"  Num experts: {model_config.num_experts}")
            print(f"  Experts per token: {model_config.num_experts_per_tok}")
            print(f"  MoE layer frequency: First {sum(1 for x in model_config.moe_layer_freq if x == 0)} dense, then MoE")
        
        # 创建模型 - 使用 FusedLLaDA2MoeModelLM
        try:
            model = FusedLLaDA2MoeModelLM(config=model_config).eval()
            if rank == 0:
                print("\nModel created successfully using FusedLLaDA2MoeModelLM")
        except Exception as e:
            print(f"[Rank {rank}] Error creating model: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # ⭐ 关键修复：先移动模型架构到 GPU，再加载权重
        try:
            if rank == 0:
                print(f"Moving model architecture to device: {device}...")
            model = model.to(device)
            if rank == 0:
                print(f'✅ Model architecture on device: {device}')
        except Exception as e:
            print(f"[Rank {rank}] Error moving model to device: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # 加载权重 - 此时模型已在 GPU，权重会直接加载到 GPU
        try:
            if rank == 0:
                print("Loading model weights directly to GPU...")
            model.load_weights(args.model_path, torch_dtype=torch.bfloat16)
            if rank == 0:
                print("✅ Weights loaded successfully to GPU")
        except Exception as e:
            print(f"[Rank {rank}] Error loading weights: {e}")
            import traceback
            traceback.print_exc()
            # 不要继续，权重加载是必须的
            return None
        
        # 验证所有参数都在正确的设备上
        try:
            cpu_params = []
            for name, param in model.named_parameters():
                if param.device.type == 'cpu':
                    cpu_params.append(name)
            
            if cpu_params:
                if rank == 0:
                    print(f"⚠️ Warning: Found {len(cpu_params)} parameters still on CPU, moving them...")
                    if len(cpu_params) <= 10:
                        for name in cpu_params:
                            print(f"    - {name}")
                
                # 强制移动所有参数到正确的设备
                for name, param in model.named_parameters():
                    if param.device != device:
                        param.data = param.data.to(device)
                
                # 同样检查 buffers
                for name, buffer in model.named_buffers():
                    if buffer.device != device:
                        buffer.data = buffer.data.to(device)
                
                if rank == 0:
                    print(f"✅ All parameters moved to {device}")
            else:
                if rank == 0:
                    print(f"✅ All parameters are on {device}")
        except Exception as e:
            print(f"[Rank {rank}] Error verifying device placement: {e}")
            import traceback
            traceback.print_exc()
        
        # 启用张量并行
        if args.tp_size > 1 and args.use_tp:
            try:
                if rank == 0:
                    print(f'\nEnabling tensor parallel with size {args.tp_size}')
                model.tensor_parallel(args.tp_size)
            except Exception as e:
                print(f"[Rank {rank}] Error enabling tensor parallel: {e}")
        
        # 模型编译优化
        if args.enable_compile:
            try:
                if rank == 0:
                    print('\nCompiling model for optimization...')
                model.forward = torch.compile(
                    model.forward,
                    mode='reduce-overhead',
                    fullgraph=False,
                    dynamic=True
                )
                if rank == 0:
                    print('Model compiled successfully')
            except Exception as e:
                print(f"[Rank {rank}] Warning: Model compilation failed: {e}")
        
        # 加载 tokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
            if rank == 0:
                print(f'Tokenizer loaded successfully')
        except Exception as e:
            print(f"[Rank {rank}] Error loading tokenizer: {e}")
            return None
        
        # 同步所有进程
        dist.barrier()
        
        # 运行基准测试
        try:
            if rank == 0:
                print("\nStarting benchmark...")
            tps = benchmark_inference(rank, model, tokenizer, args)
            return tps
        except Exception as e:
            print(f"[Rank {rank}] Error during benchmark: {e}")
            import traceback
            traceback.print_exc()
            return None


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    
    parser = argparse.ArgumentParser(description='测试 LLaDA2.0-flash-preview-fused 推理速度（最终版本）')
    parser.add_argument('--model_path', type=str, default='/dev/shm/models/LLaDA2.0-flash-preview-fused',
                       help='LLaDA2 模型路径')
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
    parser.add_argument('--enable_compile', action='store_true',
                       help='启用模型编译优化')
    
    args = parser.parse_args()
    
    # 解析GPU列表
    gpus = [int(gpu) for gpu in args.gpu.split(',')]
    args.tp_size = len(gpus)
    
    # 如果使用多个GPU，自动启用TP
    if len(gpus) > 1:
        args.use_tp = True
    
    print('LLaDA2 Final Test Configuration:')
    print(f'  Model path: {args.model_path}')
    print(f'  GPUs: {gpus}')
    print(f'  Tensor parallel size: {args.tp_size}')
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
