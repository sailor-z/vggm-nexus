"""Camera-pair conditioning and packed cross-attention of tree nodes to their target frame.

Each attention block attends a variable number of tree nodes per target frame (a packed segment) to the tokens of that
frame's whole feature map. The memory, not the query, carries the camera pair: it is layer-normalised and modulated by
(1 + gamma, beta) computed from the (source, target) camera-pair condition of the segment.

The attention is PyTorch's native variable-length attention (torch.nn.attention.varlen, PyTorch 2.13) on a CUDA GPU
of compute capability 8.0 or newer, with the projections, the attention and the MLP under bf16 autocast, as the
released model was trained and run.
"""
import torch
import torch.nn.functional as F
from torch import nn

# torch.nn.attention.varlen runs PyTorch's FlashAttention kernels (aten._flash_attention_forward), which refuse GPUs
# older than Ampere ("FlashAttention only supports Ampere GPUs or newer.").
MIN_COMPUTE_CAPABILITY = (8, 0)
REQUIREMENT = ("PyTorch 2.13 (torch.nn.attention.varlen) and a CUDA GPU of compute capability 8.0 or newer "
               "(Ampere or newer)")


def varlen_available() -> bool:
    """Whether this torch provides native variable-length attention (torch.nn.attention.varlen, PyTorch 2.13)."""
    try:
        from torch.nn.attention.varlen import varlen_attn
    except (ImportError, AttributeError):
        return False
    return callable(varlen_attn)


def require_varlen(device: torch.device) -> None:
    """Refuse, with a clear error, a PyTorch without varlen attention, inputs off the GPU, or a GPU older than
    MIN_COMPUTE_CAPABILITY."""
    if not varlen_available():
        raise RuntimeError(f"the decoder's attention needs {REQUIREMENT}; this PyTorch {torch.__version__} has no "
                           "torch.nn.attention.varlen")
    if torch.device(device).type != "cuda":
        raise RuntimeError(f"the decoder's attention needs {REQUIREMENT}; the inputs are on {device}")
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability < MIN_COMPUTE_CAPABILITY:
        raise RuntimeError(f"the decoder's attention needs {REQUIREMENT}; this GPU, "
                           f"{torch.cuda.get_device_name(device)}, has compute capability {capability[0]}."
                           f"{capability[1]}")


class CameraPairConditioner(nn.Module):
    """Frame embeddings from the camera tokens, and one condition per (frame, target frame) pair."""

    def __init__(self, camera_token_dim: int, condition_dim: int) -> None:
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.LayerNorm(camera_token_dim),
            nn.Linear(camera_token_dim, condition_dim),
            nn.GELU(),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * condition_dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )

    def build_pairs(self, frame_embeddings: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        """frame_embeddings [K,T,D] (one virtual clip per target), target_idx [K] -> pair conditions [K,T,D]."""
        batch_size, num_frames = frame_embeddings.shape[:2]
        batch_idx = torch.arange(batch_size, device=frame_embeddings.device)
        target = frame_embeddings[batch_idx, target_idx][:, None, :]
        target = target.expand(-1, num_frames, -1)
        raw_pairs = torch.cat([frame_embeddings, target, target - frame_embeddings], dim=-1)
        return self.pair_mlp(raw_pairs)


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class MultiheadProjections(nn.Module):
    """The Q/K/V input projection (packed weight rows: query, key, value, as nn.MultiheadAttention's in_proj_weight)
    and the output projection.

    The queries, keys and values are attention_dim wide, the features dim; num_heads heads share attention_dim.
    Only the query and value projections have a bias. A key bias adds q.b to every logit of a query alike, which the
    softmax removes, so the model has none.
    """

    def __init__(self, dim: int, attention_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * attention_dim, dim))
        self.q_bias = nn.Parameter(torch.zeros(attention_dim))
        self.v_bias = nn.Parameter(torch.zeros(attention_dim))
        self.out_proj = nn.Linear(attention_dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)


class CameraKVAttentionBlock(nn.Module):
    """Cross-attention with camera-pair AdaLN on the keys and values, then an MLP; both residual with LayerScale.

    dim: width of the features; attention_dim: of the queries, keys and values; the MLP is mlp_ratio times as wide."""

    def __init__(self, dim: int, attention_dim: int, num_heads: int, condition_dim: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)
        self.attn = MultiheadProjections(dim, attention_dim, num_heads)
        self.norm_ffn = nn.LayerNorm(dim)
        hidden_dim = mlp_ratio * attention_dim
        self.mlp = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))
        self.condition_modulation = nn.Linear(condition_dim, 2 * dim)
        self.ls1 = LayerScale(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, queries, memory, segments):
        """queries [N,C], packed in segments; memory [K,L,C], one target frame per row.

        segments = (memory_index [G], conditions [G,Dc], cu_queries int32 [G+1], max_queries): segment g holds
        queries cu_queries[g]:cu_queries[g+1] and attends memory[memory_index[g]] modulated by conditions[g].
        """
        memory_index, conditions, cu_queries, max_queries = segments
        width, heads = self.attn.q_bias.shape[0], self.attn.num_heads
        normalized_queries = self.norm_q(queries)
        normalized_memory = self.norm_m(memory.index_select(0, memory_index))
        modulation = self.condition_modulation(conditions.to(self.condition_modulation.weight.dtype)).to(memory.dtype)
        gamma, beta = modulation.chunk(2, dim=-1)
        normalized_memory = (1.0 + gamma[:, None]) * normalized_memory + beta[:, None]

        weight, v_bias = self.attn.in_proj_weight, self.attn.v_bias
        memory_length = memory.shape[1]
        cu_memory = torch.arange(memory_index.numel() + 1, dtype=torch.int32, device=memory.device) * memory_length
        with _bf16(queries):
            q = F.linear(normalized_queries, weight[:width], self.attn.q_bias)
            # Keys and values in one product, as the model was trained; the keys' bias part is zero.
            kv = F.linear(normalized_memory.flatten(0, 1), weight[width:],
                          torch.cat((torch.zeros_like(v_bias), v_bias)))
            k, v = kv.chunk(2, dim=-1)
            q, k, v = (value.reshape(-1, heads, width // heads) for value in (q, k, v))
            attended = packed_attention(q.to(v.dtype), k.to(v.dtype), v, cu_queries, cu_memory,
                                        max_queries, memory_length)
            attention = self.attn.out_proj(attended.reshape(-1, width))
        attention = attention.to(queries.dtype)
        queries = queries + self.ls1(attention)
        normalized_ffn = self.norm_ffn(queries)
        with _bf16(queries):
            update = self.mlp(normalized_ffn)
        update = update.to(queries.dtype)
        return queries + self.ls2(update)


def _bf16(reference: torch.Tensor):
    """bf16 autocast without a cache of the weight casts (the Backbone's scope explains why)."""
    return torch.autocast(reference.device.type, dtype=torch.bfloat16, cache_enabled=False)


def packed_attention(q, k, v, cu_q, cu_k, max_q: int, max_k: int):
    """Attention within aligned segments of [total, heads, head_dim] queries and keys/values (varlen attention)."""
    from torch.nn.attention.varlen import varlen_attn
    return varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, scale=None, window_size=(-1, -1))
