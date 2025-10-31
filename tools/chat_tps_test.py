#!/usr/bin/env python
"""
交互式对话测试脚本：逐轮打印生成的 TPS。

用法示例：
  python tools/chat_tps_test.py \
    --model_path /dev/shm/models/LLaDA-MoE-7B-A1B-Instruct-fused \
    --gen_len 512 --block_length 64 --threshold 0.9 --cache dual

提示：在提示符输入内容并回车，输入空行或 `exit` 退出。
"""

import os
import time
import argparse
import torch
from transformers import AutoTokenizer, AutoConfig
from vllm import distributed
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config

from dinfer.model import FusedOlmoeForCausalLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder, BlockWiseDiffusionLLM


os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.setdefault('MASTER_ADDR', 'localhost')
os.environ.setdefault('MASTER_PORT', '12346')


def build_engine(model_path: str,
                 device_id: int,
                 threshold: float,
                 cache: str,
                 compile_model: bool = True) -> tuple[BlockWiseDiffusionLLM, AutoTokenizer]:
    device = torch.device(device_id)
    torch.cuda.set_device(device_id)

    # 初始化（单进程单卡）
    distributed.init_distributed_environment(1, 0, 'env://', 0, 'nccl')
    distributed.initialize_model_parallel(1, backend='nccl')

    parallel_config = ParallelConfig(enable_expert_parallel=True)
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model = FusedOlmoeForCausalLM(config=model_config).eval()
        model.load_weights(model_path, torch_dtype=torch.bfloat16)

        if compile_model:
            model.forward = torch.compile(
                model.forward,
                mode='reduce-overhead',
                fullgraph=False,
                dynamic=True,
            )

        model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        decoder = ThresholdParallelDecoder(
            temperature=0,
            threshold=threshold,
            mask_id=156895,
            eos_id=156892,
        )

        if cache in ('prefix', 'dual'):
            cache_factory = KVCacheFactory(cache)
        else:
            cache_factory = None

        dllm = BlockWiseDiffusionLLM(
            model,
            decoder,
            BlockIteratorFactory(True),
            cache_factory=cache_factory,
            early_stop=True,
        )

        return dllm, tokenizer, device


def generate_turn(dllm: BlockWiseDiffusionLLM,
                  tokenizer: AutoTokenizer,
                  device: torch.device,
                  messages: list[dict],
                  gen_len: int,
                  block_length: int) -> tuple[str, float, int, float]:
    # 构造对话模板
    prompt_text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    input_ids = tokenizer(prompt_text)['input_ids']
    input_ids = torch.tensor(input_ids, device=device).unsqueeze(0)

    start = time.time()
    out = dllm.generate(input_ids, gen_length=gen_len, block_length=block_length)
    elapsed = time.time() - start

    gen_tokens = out.shape[1] - input_ids.shape[1]
    tps = gen_tokens / elapsed if elapsed > 0 else 0.0

    reply = tokenizer.decode(
        out[0, input_ids.shape[1]:], skip_special_tokens=False
    )
    return reply, tps, gen_tokens, elapsed


def main():
    parser = argparse.ArgumentParser(description='交互式对话 TPS 测试')
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型路径（已 fuse 的 FusedMoE 格式）')
    parser.add_argument('--device', type=int, default=0, help='GPU id')
    parser.add_argument('--gen_len', type=int, default=512, help='最大生成长度')
    parser.add_argument('--block_length', type=int, default=64, help='块长度')
    parser.add_argument('--threshold', type=float, default=0.9, help='解码阈值')
    parser.add_argument('--cache', type=str, default='dual', choices=['', 'prefix', 'dual'], help='KV 缓存策略')
    parser.add_argument('--no_compile', action='store_true', help='禁用 torch.compile')
    args = parser.parse_args()

    print(f'[Load] model: {args.model_path}')
    dllm, tokenizer, device = build_engine(
        args.model_path,
        args.device,
        args.threshold,
        args.cache,
        compile_model=not args.no_compile,
    )

    # 轻量预热，稳定首次时延
    warmup_messages = [{"role": "user", "content": "Hello"}]
    _ = generate_turn(dllm, tokenizer, device, warmup_messages, 16, args.block_length)

    print('\n进入对话（输入空行或 "exit" 退出）:')
    messages: list[dict] = []
    turn_id = 1
    while True:
        try:
            user_inp = input(f'User[{turn_id}]: ').strip()
        except EOFError:
            break
        if user_inp == '' or user_inp.lower() == 'exit':
            break

        messages.append({"role": "user", "content": user_inp})
        reply, tps, gen_tokens, elapsed = generate_turn(
            dllm, tokenizer, device, messages, args.gen_len, args.block_length
        )

        # 把 assistant 回复加入历史，便于多轮
        messages.append({"role": "assistant", "content": reply})

        print(f'Assistant[{turn_id}]:\n{reply}\n')
        print(f'统计: tokens={gen_tokens}, time={elapsed:.3f}s, TPS={tps:.2f}')
        print('-' * 80)
        turn_id += 1


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()



