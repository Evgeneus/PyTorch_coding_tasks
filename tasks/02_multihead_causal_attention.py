"""
Task 2 - Multi-head causal self-attention

Map x (B, T, d_model) to (B, T, d_model). Each token can attend to itself
and earlier tokens. Assumes no padding and T <= context_length.
Based on rasbt/LLMs-from-scratch (ch03 MultiHeadAttention).

Interview walkthrough (H = number of heads, D = d_model // H):
1. Project Q/K/V and split features into heads: (B, T, d_model) -> (B, H, T, D).
2. Compute Q @ K^T: (B, H, T, T). Slice the registered causal mask to [:T, :T]
   and fill future scores with -inf so their softmax weights are zero.
3. Divide by sqrt(D), take softmax over keys (dim=-1), then apply dropout.
4. Compute weights @ V, merge the heads per token, and use out_proj to mix them.

Attention core: O(B H T^2 D) compute and O(B H T^2) score memory.
Sanity check: compare with PyTorch's causal SDPA using the same weights.

In production, prefer F.scaled_dot_product_attention(..., is_causal=True).
It handles causal masking and can select a fused kernel (e.g. FlashAttention)
that is faster and uses less memory by not storing the full (B, H, T, T)
score tensor. Pass dropout_p=0.0 at inference; SDPA does not check eval mode.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# %%
# ---- Solution ----
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, context_length, num_heads, dropout=0.0, bias=False):
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model <= 0 or d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be positive and divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        # Production alternative: pack the three projections into one matmul.
        # self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.W_query = nn.Linear(d_model, d_model, bias=bias)
        self.W_key = nn.Linear(d_model, d_model, bias=bias)
        self.W_value = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x):
        # Steps:
        # 1. compute qkv 
        # 2. att scores (apply rope)
        # 3. apply mask
        # 4. att weights (scaled dot prod)
        # 5. dropout
        # 6. compute context
        # 7. out projection
        B, T, _ = x.shape  # x: (B, T, d_model)
        H, D = self.num_heads, self.head_dim
        max_tokens = self.mask.size(0)
        if T > max_tokens:
            raise ValueError(f"Sequence length {T} exceeds context length {max_tokens}")

        # With the packed projection, split Q/K/V before reshaping into heads:
        # three tensors of shape (B, T, d_model) each.
        # queries, keys, values = self.W_qkv(x).chunk(3, dim=-1)
        # Q, K, V each go from (B, T, d_model) -> (B, T, H, D) -> (B, H, T, D).
        queries = self.W_query(x).reshape(B, T, H, D).transpose(1, 2)
        keys = self.W_key(x).reshape(B, T, H, D).transpose(1, 2)
        values = self.W_value(x).reshape(B, T, H, D).transpose(1, 2)

        # Optional: apply RoPE positional rotations to Q and K (not V) here.
        # (B, H, T, D) @ (B, H, D, T) -> (B, H, T, T)
        attn_scores = queries @ keys.transpose(-2, -1)
        # The (T, T) mask broadcasts across batches and heads.
        attn_scores = attn_scores.masked_fill(self.mask[:T, :T], float("-inf"))

        attn_weights = torch.softmax(attn_scores / D**0.5, dim=-1)  # (B, H, T, T)
        attn_weights = self.dropout(attn_weights)  # (B, H, T, T)

        context = attn_weights @ values  # (B, H, T, D): mix values within each head
        context = context.transpose(1, 2)  # (B, T, H, D): group heads by token
        context = context.reshape(B, T, self.d_model)  # (B, T, H * D): merge heads
        out = self.out_proj(context)  # (B, T, d_model)
        return out


# %%
# ---- Live-coding check: compare with PyTorch's causal attention ----
B, T, d_model = 2, 4, 8
H = 2
D = d_model // H
attn = MultiHeadAttention(d_model, context_length=8, num_heads=H)
attn.eval()
x = torch.randn(B, T, d_model)
out = attn(x)

# Use the same weights and keep heads separate for SDPA.
q = attn.W_query(x).reshape(B, T, H, D).transpose(1, 2)
k = attn.W_key(x).reshape(B, T, H, D).transpose(1, 2)
v = attn.W_value(x).reshape(B, T, H, D).transpose(1, 2)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
ref = ref.transpose(1, 2).reshape(B, T, d_model)
ref = attn.out_proj(ref)

torch.testing.assert_close(out, ref)
print(f"Output shape: {tuple(out.shape)}; matches PyTorch SDPA")
