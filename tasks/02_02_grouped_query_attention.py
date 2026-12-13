"""
Task 2.2 - Grouped-query causal self-attention (GQA)

Same contract as MultiHeadAttention: map x (B, T, d_model) -> (B, T, d_model),
causal (attend to self + earlier tokens), no padding, 0 < T <= context_length,
TorchTune RoPE always applied (even head_dim required).

What's new vs MultiHeadAttention (task 02):
- Query heads H and key/value heads G can differ. G divides H; each KV head is
  shared by n_rep = H // G query heads.
- W_key / W_value project to G * D, not H * D (= d_model). W_query and out_proj
  are unchanged.
- After RoPE, K/V are expanded from G -> H heads (repeat_interleave) so the
  score / value matmuls keep the familiar (B, H, ...) layout.
- Special cases: G == H is plain MHA; G == 1 is multi-query attention (MQA).

Interview walkthrough (H = num_heads, G = num_kv_heads, D = d_model // H):
1. Project Q to (B, T, H, D) and K/V to (B, T, G, D). RoPE on Q and K only,
   then transpose to (B, H|G, T, D).
2. NEW: expand K/V along the head axis: (B, G, T, D) -> (B, H, T, D).
3. Q @ K^T -> (B, H, T, T); apply causal mask; scale by 1/sqrt(D); softmax; dropout.
4. weights @ V, merge heads, out_proj — same as MultiHeadAttention.

KV cache / inference win: store G heads instead of H (G <= H). Score memory is
still O(B H T^2) after expansion in this educational implementation.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtune.modules import RotaryPositionalEmbeddings

torch.manual_seed(0)


# %%
# ---- Solution ----
class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_model,
        context_length,
        num_heads,
        num_kv_heads=None,
        dropout=0.0,
        bias=False,
    ):
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model <= 0 or d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be positive and divisible by num_heads ({num_heads})"
            )

        # NEW vs MultiHeadAttention: optional num_kv_heads (default = num_heads => MHA).
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if num_kv_heads <= 0 or num_kv_heads > num_heads:
            raise ValueError(
                f"num_kv_heads must be in [1, num_heads], got {num_kv_heads} with num_heads={num_heads}"
            )
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads  # NEW: G
        self.n_rep = num_heads // num_kv_heads  # NEW: query heads per KV head
        self.head_dim = d_model // num_heads
        if self.head_dim % 2:
            raise ValueError(f"RoPE requires an even head dimension, got {self.head_dim}")
        self.rope = RotaryPositionalEmbeddings(dim=self.head_dim, max_seq_len=context_length)

        self.W_query = nn.Linear(d_model, d_model, bias=bias)
        # NEW vs MultiHeadAttention: K/V out features are G * D, not H * D.
        kv_dim = num_kv_heads * self.head_dim
        self.W_key = nn.Linear(d_model, kv_dim, bias=bias)
        self.W_value = nn.Linear(d_model, kv_dim, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x):
        # Steps (same as MultiHeadAttention except K/V head count + expand):
        # 1. compute qkv (Q: H heads, K/V: G heads)
        # 2. RoPE on Q and K
        # 3. NEW: expand K/V from G -> H
        # 4. causal mask + scaled softmax + dropout
        # 5. context + out projection
        B, T, _ = x.shape  # x: (B, T, d_model)
        H, G, D = self.num_heads, self.num_kv_heads, self.head_dim
        max_tokens = self.mask.size(0)
        if T > max_tokens:
            raise ValueError(f"Sequence length {T} exceeds context length {max_tokens}")

        queries = self.W_query(x).reshape(B, T, H, D)
        keys = self.W_key(x).reshape(B, T, G, D)  # NEW: G heads, not H
        queries = self.rope(queries)  # (B, T, H, D)
        keys = self.rope(keys)  # (B, T, G, D)

        queries = queries.transpose(1, 2)  # (B, H, T, D)
        keys = keys.transpose(1, 2)  # (B, G, T, D)
        values = self.W_value(x).reshape(B, T, G, D).transpose(1, 2)  # (B, G, T, D)

        # NEW vs MultiHeadAttention: share each KV head across n_rep query heads.
        if self.n_rep > 1:
            keys = keys.repeat_interleave(self.n_rep, dim=1)  # (B, H, T, D)
            values = values.repeat_interleave(self.n_rep, dim=1)  # (B, H, T, D)

        # From here on, identical to MultiHeadAttention (all tensors use H heads).
        attn_scores = queries @ keys.transpose(-2, -1)  # (B, H, T, T)
        attn_scores = attn_scores.masked_fill(self.mask[:T, :T], float("-inf"))

        attn_weights = torch.softmax(attn_scores / D**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = attn_weights @ values  # (B, H, T, D)
        context = context.transpose(1, 2).reshape(B, T, self.d_model)
        return self.out_proj(context)


# %%
# ---- Live-coding check: compare with PyTorch's causal attention ----
B, T, d_model = 2, 4, 8
H, G = 4, 2  # NEW: G < H (two query heads share each KV head)
D = d_model // H
attn = GroupedQueryAttention(d_model, context_length=8, num_heads=H, num_kv_heads=G)
attn.eval()
x = torch.randn(B, T, d_model)
out = attn(x)

# SDPA does not apply RoPE itself; expand K/V the same way as forward.
q = attn.rope(attn.W_query(x).reshape(B, T, H, D)).transpose(1, 2)
k = attn.rope(attn.W_key(x).reshape(B, T, G, D)).transpose(1, 2)
v = attn.W_value(x).reshape(B, T, G, D).transpose(1, 2)
k = k.repeat_interleave(H // G, dim=1)
v = v.repeat_interleave(H // G, dim=1)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
ref = ref.transpose(1, 2).reshape(B, T, d_model)
ref = attn.out_proj(ref)

torch.testing.assert_close(out, ref)
print(
    f"Output shape: {tuple(out.shape)}; GQA (H={H}, G={G}) matches PyTorch SDPA"
)
