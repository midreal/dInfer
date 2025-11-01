"""
FusedLLaDA2MoE model implementation for dInfer
基于 LLaDA2.0-flash-preview 的融合 MoE 实现
修复导入问题，使用 vllm 的 fused_moe
"""

import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import (
    MoeModelOutputWithPast,
    MoeCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_13
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.import_utils import is_torch_fx_available
from transformers.generation.utils import GenerationMixin

# 使用 vllm 的 fused_moe
try:
    from vllm.model_executor.layers.fused_moe import fused_moe
except ImportError:
    # 如果 vllm 导入失败，尝试从 dInfer 导入
    try:
        from dinfer.model.layers.fused_moe import fused_moe
    except ImportError:
        # 最后尝试从本地导入
        try:
            from fuse_moe import fused_moe
        except ImportError:
            print("Warning: Could not import fused_moe from any source")
            fused_moe = None

if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

if is_torch_fx_available():
    if not is_torch_greater_or_equal_than_1_13:
        import torch.fx
    _prepare_4d_causal_attention_mask = torch.fx.wrap(_prepare_4d_causal_attention_mask)

logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "LLaDA2MoeConfig"


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class LLaDA2MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LLaDA2MoeRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LLaDA2MoeRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = max_position_embeddings

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class FusedLLaDA2MoeSparseMoeBlock(nn.Module):
    """
    融合的稀疏 MoE 块，使用 fused_moe 进行高效推理
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        
        # 融合的专家权重
        self.w1 = nn.Parameter(torch.empty(self.num_experts, self.intermediate_size * 2, self.hidden_size))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.intermediate_size))
        
        # 门控网络 - 使用与原始模型相同的结构
        self.gate = nn.Module()
        self.gate.weight = nn.Parameter(torch.empty((self.num_experts, self.hidden_size)))
        self.gate.expert_bias = nn.Parameter(torch.zeros((self.num_experts)))
        
        # 共享专家（如果有）
        if config.num_shared_experts is not None and config.num_shared_experts > 0:
            self.shared_experts_gate = nn.Linear(self.hidden_size, config.moe_intermediate_size * config.num_shared_experts, bias=False)
            self.shared_experts_up = nn.Linear(self.hidden_size, config.moe_intermediate_size * config.num_shared_experts, bias=False)
            self.shared_experts_down = nn.Linear(config.moe_intermediate_size * config.num_shared_experts, self.hidden_size, bias=False)
        
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        identity = hidden_states
        bsz, seq_len, h = hidden_states.shape
        
        # 门控选择
        hidden_states_flat = hidden_states.view(-1, h)
        router_logits = F.linear(hidden_states_flat, self.gate.weight, self.gate.expert_bias)
        
        # 简化的 top-k 选择（不使用分组）
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        topk_weights, topk_ids = torch.topk(routing_weights, self.num_experts_per_tok, dim=-1)
        
        # 归一化权重
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        
        # 检查是否有 fused_moe
        if fused_moe is not None:
            # 使用 fused_moe 进行高效推理
            y = fused_moe(
                hidden_states_flat,
                self.w1,  # gate + up weights
                self.w2,  # down weights  
                topk_weights,
                topk_ids,
                renormalize=True,
            )
        else:
            # 如果没有 fused_moe，使用简单的循环实现
            y = torch.zeros_like(hidden_states_flat)
            for i in range(self.num_experts_per_tok):
                expert_idx = topk_ids[:, i]
                expert_weight = topk_weights[:, i].unsqueeze(-1)
                
                # 收集每个专家的输入
                for e in range(self.num_experts):
                    expert_mask = (expert_idx == e)
                    if expert_mask.any():
                        expert_input = hidden_states_flat[expert_mask]
                        # 执行专家计算
                        gate_up = F.linear(expert_input, self.w1[e])
                        gate, up = gate_up.chunk(2, dim=-1)
                        gate = self.act_fn(gate)
                        expert_output = F.linear(gate * up, self.w2[e])
                        # 加权累加
                        y[expert_mask] += expert_weight[expert_mask] * expert_output
        
        y = y.view(bsz, seq_len, h)
        
        # 添加共享专家输出（如果有）
        if hasattr(self, 'shared_experts_gate'):
            shared_gate = self.act_fn(self.shared_experts_gate(identity))
            shared_up = self.shared_experts_up(identity)
            shared_output = self.shared_experts_down(shared_gate * shared_up)
            y = y + shared_output
            
        return y, (router_logits.view(bsz, seq_len, -1), topk_ids.view(bsz, seq_len, -1))


# 简化的模型类，只包含必要的组件
class FusedLLaDA2MoeModelLM(PreTrainedModel):
    """
    简化的 FusedLLaDA2MoE 模型，专门用于 dInfer
    """
    config_class = None  # 将在运行时动态设置
    base_model_prefix = "model"
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        
        # 基本组件
        pad_token_id = getattr(config, 'pad_token_id', 156892)  # 使用默认值
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, pad_token_id)
        self.norm = LLaDA2MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # 解码器层
        self.layers = nn.ModuleList([
            self._make_layer(config, layer_idx) 
            for layer_idx in range(config.num_hidden_layers)
        ])
        
        # RoPE
        self.rotary_emb = LLaDA2MoeRotaryEmbedding(
            int(config.partial_rotary_factor * (config.hidden_size // config.num_attention_heads)),
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        
        self.post_init()
    
    def _make_layer(self, config, layer_idx):
        """创建完整的解码器层"""
        layer = nn.Module()
        
        # 注意力机制 - 匹配原始模型的键名结构
        layer.attention = nn.Module()
        head_dim = config.hidden_size // config.num_attention_heads
        layer.attention.query_key_value = nn.Linear(
            config.hidden_size, 
            (config.num_attention_heads + 2 * config.num_key_value_heads) * head_dim, 
            bias=getattr(config, "use_qkv_bias", False)
        )
        layer.attention.query_layernorm = LLaDA2MoeRMSNorm(head_dim, eps=config.rms_norm_eps)
        layer.attention.key_layernorm = LLaDA2MoeRMSNorm(head_dim, eps=config.rms_norm_eps)
        layer.attention.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        
        # MoE 或普通 MLP
        if (config.num_experts is not None and layer_idx >= config.first_k_dense_replace):
            layer.mlp = FusedLLaDA2MoeSparseMoeBlock(config)
        else:
            # 普通 MLP
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            layer.mlp.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
            layer.mlp.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
            layer.mlp.act_fn = ACT2FN[config.hidden_act]
            
            # 为普通 MLP 添加 forward 方法
            def mlp_forward(hidden_states):
                gate = layer.mlp.act_fn(layer.mlp.gate_proj(hidden_states))
                up = layer.mlp.up_proj(hidden_states)
                down = layer.mlp.down_proj(gate * up)
                return down, None  # 返回 None 作为路由信息
            layer.mlp.forward = mlp_forward
        
        # 层归一化
        layer.input_layernorm = LLaDA2MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        layer.post_attention_layernorm = LLaDA2MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        return layer
    
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings
    
    def load_weights(self, model_path, torch_dtype=torch.bfloat16):
        """
        加载预训练权重 - 直接加载到模型当前设备
        """
        print(f"Loading weights from {model_path}")
        import safetensors
        import os
        from pathlib import Path
        
        # 获取模型当前设备
        model_device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device("cpu")
        print(f"Loading weights directly to device: {model_device}")
        
        # 查找权重文件
        weight_files = []
        model_dir = Path(model_path)
        
        if (model_dir / "model.safetensors").exists():
            weight_files = [model_dir / "model.safetensors"]
        else:
            # 查找分片文件
            pattern = "model-*-of-*.safetensors"
            weight_files = sorted(model_dir.glob(pattern))
        
        if not weight_files:
            print(f"Warning: No weight files found in {model_path}")
            return
        
        print(f"Found {len(weight_files)} weight files")
        
        # 加载权重 - 直接加载到目标设备
        state_dict = {}
        for weight_file in weight_files:
            print(f"Loading {weight_file.name}")
            with safetensors.safe_open(weight_file, framework="pt", device=str(model_device)) as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
        
        # 应用权重
        missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"Missing keys: {len(missing_keys)}")
            if len(missing_keys) < 10:
                for key in missing_keys:
                    print(f"  - {key}")
        
        if unexpected_keys:
            print(f"Unexpected keys: {len(unexpected_keys)}")
            if len(unexpected_keys) < 10:
                for key in unexpected_keys:
                    print(f"  - {key}")
        
        # 转换数据类型
        if torch_dtype:
            self.to(torch_dtype)
        
        print(f"Loaded {len(state_dict)} tensors successfully")
    
    def tensor_parallel(self, tp_size):
        """
        启用张量并行
        """
        print(f"Enabling tensor parallel with size {tp_size}")
        
        # 简化的张量并行实现
        try:
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
            
            rank = get_tensor_model_parallel_rank()
            world_size = get_tensor_model_parallel_world_size()
            
            if world_size == 1:
                return
            
            print(f"Tensor parallel rank: {rank}/{world_size}")
            
            # 这里可以添加更多的张量并行逻辑
            # 对于演示目的，我们保持简单
            
        except Exception as e:
            print(f"Warning: Tensor parallel initialization failed: {e}")
    
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
        """
        简化的前向传播
        """
        if input_ids is None:
            return None
        
        # 输入嵌入
        hidden_states = self.embed_tokens(input_ids)
        
        # 通过每一层
        for i, layer in enumerate(self.layers):
            # 层归一化
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            
            # 注意力（简化版本，这里只是占位）
            # 实际实现需要完整的注意力机制
            attn_output = hidden_states  # 简化：直接传递
            
            # 添加残差
            hidden_states = residual + attn_output
            
            # MLP
            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            
            if hasattr(layer.mlp, 'forward') and callable(layer.mlp.forward):
                mlp_output, _ = layer.mlp(hidden_states)
            else:
                # 兼容没有定义 forward 的情况
                mlp_output = hidden_states
            
            hidden_states = residual + mlp_output
        
        # 最终层归一化
        hidden_states = self.norm(hidden_states)
        
        # 语言模型头
        logits = self.lm_head(hidden_states)
        
        return MoeCausalLMOutputWithPast(logits=logits)


# 配置类兼容性设置
def setup_llada2_config():
    """设置 LLaDA2MoeConfig 的兼容性"""
    try:
        from configuration_llada2_moe import LLaDA2MoeConfig
        FusedLLaDA2MoeModelLM.config_class = LLaDA2MoeConfig
    except ImportError:
        print("Warning: Could not import LLaDA2MoeConfig")


# 自动设置配置
setup_llada2_config()
