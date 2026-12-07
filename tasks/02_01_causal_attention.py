"""
Task 2.1 - Single-head causal self-attention

Map x (B, T, d_model) to (B, T, d_model). Each token can attend to itself
and earlier tokens. Assumes no padding.

Unlike multi-head attention, Q/K/V already have the shape we need:
(B, T, d_model). There are no heads to split or merge.

In production, prefer F.scaled_dot_product_attention(..., is_causal=True).
It handles causal masking and can select a fused kernel (e.g. FlashAttention)
that is faster and uses less memory by not storing the full T x T scores.
Use a singleton head axis (B, 1, T, d_model) for fused backends that require 4D
inputs. Pass dropout_p=0.0 at inference; SDPA does not check eval mode.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


# %%
# ---- Solution ----
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, dropout=0.0, bias=False):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, T, _ = x.shape
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # Optional: apply RoPE positional rotations to Q and K (not V) here.
        scores = q @ k.transpose(-2, -1)  # (B, T, T)
        scores = scores / q.size(-1)**0.5

        future_mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(diagonal=1)
        scores = scores.masked_fill(future_mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)  # normalize over keys
        weights = self.dropout(weights)
        return weights @ v  # (B, T, d_model)


# %%
# ---- Live-coding check: compare with PyTorch's causal attention ----
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, d_model = 2, 4, 8
    x = torch.randn(B, T, d_model)
    attn = CausalSelfAttention(d_model)
    attn.eval()
    out = attn(x)

    q, k, v = attn.w_q(x), attn.w_k(x), attn.w_v(x)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    torch.testing.assert_close(out, ref)
    print(f"Output shape: {tuple(out.shape)}; matches PyTorch SDPA")
