"""
B4 - Scaled dot-product attention (single head)

Task: implement Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + mask) V and
check against F.scaled_dot_product_attention.

Interview notes:
- Q: (B, Tq, d), K: (B, Tk, d), V: (B, Tk, dv). Scores: (B, Tq, Tk).
- Softmax over the KEY axis (last dim): each query gets a distribution over keys.
- Why 1/sqrt(d): if q, k have iid unit-variance entries, q.k has variance d.
  Without scaling, logits grow with d, softmax saturates, gradients vanish.
- Cost: O(Tq * Tk * d) time, O(Tq * Tk) memory for the score matrix
  (FlashAttention avoids materialising it).
"""

# %%
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def sdpa(q, k, v, mask=None, causal=False):
    """mask: bool, True = may attend, broadcastable to (..., Tq, Tk)."""
    d = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    if causal:
        Tq, Tk = scores.shape[-2:]
        causal_m = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(diagonal=Tk - Tq)
        mask = causal_m if mask is None else mask & causal_m
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


# %%
B, Tq, Tk, d, dv = 2, 4, 6, 8, 5
q = torch.randn(B, Tq, d, device=device)
k = torch.randn(B, Tk, d, device=device)
v = torch.randn(B, Tk, dv, device=device)

out, w = sdpa(q, k, v)
assert out.shape == (B, Tq, dv) and w.shape == (B, Tq, Tk)
assert torch.allclose(w.sum(-1), torch.ones(B, Tq, device=device), atol=1e-6)
assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-4)

# Causal with Tq == Tk
x = torch.randn(B, 6, d, device=device)
out_c, w_c = sdpa(x, x, x, causal=True)
assert torch.allclose(out_c, F.scaled_dot_product_attention(x, x, x, is_causal=True), atol=1e-4)
assert torch.triu(w_c, diagonal=1).abs().max() == 0

# Boolean key mask
mask = torch.rand(B, Tq, Tk, device=device) > 0.3
mask[..., 0] = True  # keep at least one key per row
out_m, _ = sdpa(q, k, v, mask=mask)
assert torch.allclose(out_m, F.scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-4)

# Gradient check in float64
qd, kd, vd = (t.detach().double().cpu().requires_grad_() for t in (q, k, v))
assert torch.autograd.gradcheck(lambda a, b, c: sdpa(a, b, c)[0], (qd, kd, vd))


# %%
# Why scale by sqrt(d): variance of q.k grows linearly with d
for dim in (16, 256, 4096):
    qq, kk = torch.randn(10_000, dim), torch.randn(10_000, dim)
    dots = (qq * kk).sum(-1)
    print(f"d={dim:5d}  var(q.k)={dots.var():8.1f}  var(q.k/sqrt(d))={(dots / math.sqrt(dim)).var():.3f}")

# Unscaled logits saturate the softmax
dim = 1024
qq, kk = torch.randn(1, dim), torch.randn(32, dim)
print("max weight unscaled:", (qq @ kk.T).softmax(-1).max().item())
print("max weight scaled:  ", (qq @ kk.T / math.sqrt(dim)).softmax(-1).max().item())

print("All checks passed")
