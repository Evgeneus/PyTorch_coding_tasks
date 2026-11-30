"""
B8 - LayerNorm from scratch

y = (x - mean) / sqrt(var + eps) * gamma + beta, statistics over the last
dim(s) (the feature dim), per token. Compare with nn.LayerNorm.

Interview notes:
- Normalises each token's feature vector independently: no dependence on batch
  size or other tokens (unlike BatchNorm) -> works for variable-length sequences
  and at inference with batch size 1.
- Uses the BIASED variance (divide by N, unbiased=False).
- eps inside the sqrt; default 1e-5.
- gamma initialised to 1, beta to 0 -> identity-like at init.
- In mixed precision, compute statistics in fp32.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, bias=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y.to(dtype)


# %%
B, T, C = 4, 7, 32
x = torch.randn(B, T, C, device=device) * 3 + 5

ours = LayerNorm(C).to(device)
ref = nn.LayerNorm(C).to(device)
with torch.no_grad():
    ours.weight.copy_(torch.randn(C))
    ours.bias.copy_(torch.randn(C))
    ref.weight.copy_(ours.weight)
    ref.bias.copy_(ours.bias)

assert torch.allclose(ours(x), ref(x), atol=1e-5)
assert torch.allclose(ours(x), F.layer_norm(x, (C,), ours.weight, ours.bias, 1e-5), atol=1e-5)

# Normalised output (before affine) has mean 0 and var 1 per token
plain = LayerNorm(C).to(device)
y = plain(x)
assert torch.allclose(y.mean(-1), torch.zeros(B, T, device=device), atol=1e-5)
assert torch.allclose(y.var(-1, unbiased=False), torch.ones(B, T, device=device), atol=1e-3)

# Gradients wrt input and parameters match
x1 = x.clone().requires_grad_()
x2 = x.clone().requires_grad_()
g = torch.randn_like(x)
(ours(x1) * g).sum().backward()
(ref(x2) * g).sum().backward()
assert torch.allclose(x1.grad, x2.grad, atol=1e-4)
assert torch.allclose(ours.weight.grad, ref.weight.grad, atol=1e-4)
assert torch.allclose(ours.bias.grad, ref.bias.grad, atol=1e-4)

# Per-token: changing one token does not change another token's output
x3 = x.clone()
x3[0, 0] += 100
assert torch.allclose(ours(x3)[0, 1:], ours(x)[0, 1:])

# bf16 input
xb = x.bfloat16()
assert ours(xb).dtype == torch.bfloat16
assert torch.allclose(ours(xb).float(), ref(xb.float()), atol=5e-2)

print("All checks passed")
