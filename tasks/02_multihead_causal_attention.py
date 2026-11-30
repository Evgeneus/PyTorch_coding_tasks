"""
Task 2 - Multi-head causal self-attention with padding mask

Implement an nn.Module: x (B, T, d_in), attention_mask (B, T) with 1 = real
token -> (B, T, d_out). Structure follows rasbt/LLMs-from-scratch (ch03
MultiHeadAttention) plus a key-padding mask.

Interview notes:
- Shapes: q, k, v (B, T, d_out) -> view (B, T, H, D) -> transpose (B, H, T, D);
  scores (B, H, T, T); merge back with transpose(1, 2).reshape(B, T, d_out).
- Causal mask as a registered buffer: triu(ones(ctx, ctx), diagonal=1), True =
  future = blocked. A buffer moves with .to(device); slice [:T, :T] per batch.
- Padding: also block pad KEYS -> blocked = causal | ~attention_mask[:, None, None, :]
  with shape (B, 1, T, T), broadcast over heads.
- Use finfo.min instead of -inf when padding is involved: with left padding a
  pad query row has no valid key, softmax over all -inf = NaN. Zero those
  output rows; they are padding anyway (and must be masked in the loss).
- Scale by 1/sqrt(head_dim), not by d_out. Dropout goes on the attention weights.
- Cost: O(B H T^2 D) compute, O(B H T^2) memory for scores.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x, attention_mask=None):
        b, num_tokens, _ = x.shape
        split = lambda t: t.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries, keys, values = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        attn_scores = queries @ keys.transpose(2, 3)                       # (b, H, T, T)
        blocked = self.mask[:num_tokens, :num_tokens]                      # (T, T)
        if attention_mask is not None:
            blocked = blocked | ~attention_mask.bool()[:, None, None, :]   # (b, 1, T, T)
        attn_scores = attn_scores.masked_fill(blocked, torch.finfo(attn_scores.dtype).min)

        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        out = self.out_proj(context)
        if attention_mask is not None:
            out = out * attention_mask[..., None].to(out.dtype)            # zero pad positions
        return out


# %%
# ---- Checks ----
def sdpa_reference(mha, x, attention_mask=None):
    """Same weights, PyTorch's fused kernel."""
    b, T, _ = x.shape
    split = lambda t: t.view(b, T, mha.num_heads, mha.head_dim).transpose(1, 2)
    q, k, v = split(mha.W_query(x)), split(mha.W_key(x)), split(mha.W_value(x))
    if attention_mask is None:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        allowed = ~mha.mask[:T, :T] & attention_mask.bool()[:, None, None, :]
        additive = torch.zeros(allowed.shape, device=x.device).masked_fill(~allowed, torch.finfo(x.dtype).min)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=additive)
    out = mha.out_proj(y.transpose(1, 2).reshape(b, T, mha.d_out))
    return out if attention_mask is None else out * attention_mask[..., None]


B, T, C, H = 3, 8, 32, 4
attn = MultiHeadAttention(C, C, context_length=16, num_heads=H).to(device).eval()
x = torch.randn(B, T, C, device=device)

# 1) No padding vs SDPA is_causal
assert torch.allclose(attn(x), sdpa_reference(attn, x), atol=1e-4)

# 2) Mixed right and left padding vs SDPA with the same additive mask
attention_mask = torch.tensor(
    [[1, 1, 1, 1, 1, 1, 1, 1],
     [1, 1, 1, 1, 1, 0, 0, 0],    # right padded
     [0, 0, 0, 1, 1, 1, 1, 1]],   # left padded
    device=device,
)
y = attn(x, attention_mask)
assert not y.isnan().any()
assert torch.allclose(y, sdpa_reference(attn, x, attention_mask), atol=1e-4)
assert torch.all(y[attention_mask == 0] == 0)

# 3) -inf masking would produce NaN on the fully masked left-pad rows
scores = torch.zeros(1, 1, 3, 3).masked_fill(torch.ones(1, 1, 3, 3, dtype=torch.bool), float("-inf"))
assert scores.softmax(-1).isnan().all()

# 4) Padding invariance: left-padded sample == the same tokens without padding
assert torch.allclose(y[2:3, 3:], attn(x[2:3, 3:]), atol=1e-5)

# 5) Causality: perturbing token 5 leaves outputs 0..4 unchanged
x2 = x.clone()
x2[:, 5] += 1.0
assert torch.allclose(attn(x2)[:, :5], attn(x)[:, :5], atol=1e-6)

# 6) Gradients are finite with fully masked rows, and left pads influence nothing
x_req = x.clone().requires_grad_()
attn(x_req, attention_mask).sum().backward()
assert torch.isfinite(x_req.grad).all()
assert torch.all(x_req.grad[2, :3] == 0)

# 7) The mask buffer follows the module across devices and is part of state_dict
assert attn.mask.device.type == torch.device(device).type and "mask" in attn.state_dict()

print("All checks passed")
