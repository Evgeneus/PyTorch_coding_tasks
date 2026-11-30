"""
B11 - RMSNorm + SwiGLU + Llama-style pre-norm block

Interview notes:
- RMSNorm(x) = x / sqrt(mean(x^2) + eps) * g. No mean subtraction, no bias.
  Cheaper than LayerNorm and works as well in practice.
- SwiGLU FFN: W2( SiLU(W1 x) * (W3 x) ). Three matrices, so the hidden size is
  shrunk to ~ 2/3 * 4C (rounded up to a multiple of 256 in Llama) to keep the
  parameter count close to a 4C GELU MLP.
- Llama block (pre-norm, no biases anywhere):
      h = x + Attn(RMSNorm(x))          # causal, RoPE on q and k
      out = h + SwiGLU(RMSNorm(h))
- Grouped-query attention (GQA): n_kv_heads < n_heads, each K/V head is shared
  by n_heads / n_kv_heads query heads (repeat_interleave). Shrinks the KV cache.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def llama_hidden_dim(dim, multiple_of=64):
    """2/3 * 4C, rounded up. Real configs just store it (Llama-3-8B: 4096 -> 14336)."""
    hidden = int(2 * 4 * dim / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rope_cos_sin(T, head_dim, base=10000.0, device=None):
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    freqs = torch.outer(torch.arange(T, device=device).float(), inv_freq)  # (T, D/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads=None):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))


class LlamaBlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads=None):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, llama_hidden_dim(dim))

    def forward(self, x, cos, sin):
        h = x + self.attn(self.attn_norm(x), cos, sin)
        return h + self.ffn(self.ffn_norm(h))


# %%
# RMSNorm vs nn.RMSNorm
C = 64
x = torch.randn(2, 9, C, device=device) * 4
ours = RMSNorm(C).to(device)
with torch.no_grad():
    ours.weight.copy_(torch.randn(C))
ref = nn.RMSNorm(C, eps=1e-6).to(device)
with torch.no_grad():
    ref.weight.copy_(ours.weight)
assert torch.allclose(ours(x), ref(x), atol=1e-5)
rms = RMSNorm(C).to(device)(x).pow(2).mean(-1).sqrt()
assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)

# SwiGLU hidden size and parameter budget vs 4C GELU MLP
assert llama_hidden_dim(4096, multiple_of=256) == 11008    # Llama-2-7B intermediate_size
ffn = SwiGLU(C, llama_hidden_dim(C)).to(device)
swiglu_params = sum(p.numel() for p in ffn.parameters())
gelu_params = 2 * 4 * C * C
print(f"SwiGLU hidden={ffn.w1.out_features}, params={swiglu_params} vs GELU MLP ~{gelu_params}")
assert abs(swiglu_params - gelu_params) / gelu_params < 0.15  # rounding up to multiple_of
y = ffn(x)
assert torch.allclose(y, ffn.w2(F.silu(ffn.w1(x)) * ffn.w3(x)))

# Llama block (with GQA: 8 query heads, 2 kv heads)
T = 9
block = LlamaBlock(C, n_heads=8, n_kv_heads=2).to(device)
cos, sin = rope_cos_sin(T, C // 8, device=device)
out = block(x, cos, sin)
assert out.shape == x.shape
assert all(m.bias is None for m in block.modules() if isinstance(m, nn.Linear))

# Causality: changing a future token does not change earlier outputs
x2 = x.clone()
x2[:, 5:] += torch.randn_like(x2[:, 5:])
out2 = block(x2, cos, sin)
assert torch.allclose(out[:, :5], out2[:, :5], atol=1e-5)
assert not torch.allclose(out[:, 5:], out2[:, 5:], atol=1e-3)

# GQA with n_kv_heads == n_heads is plain MHA: KV projection sizes differ
mha_block = LlamaBlock(C, n_heads=8).to(device)
print("K proj params  MHA:", mha_block.attn.wk.weight.numel(), " GQA:", block.attn.wk.weight.numel())
assert block.attn.wk.weight.numel() * 4 == mha_block.attn.wk.weight.numel()

# Gradients flow everywhere
out.sum().backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters())

print("All checks passed")
