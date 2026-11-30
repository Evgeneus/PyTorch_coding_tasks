"""
B5 - Numerically stable softmax and log-softmax from scratch

Interview notes:
- softmax(x)_i = exp(x_i) / sum_j exp(x_j). Naively exp(1000) = inf -> NaN.
- Shift invariance: softmax(x) = softmax(x - c). Use c = max(x) so the largest
  exponent is exp(0) = 1 and nothing overflows.
- log_softmax(x) = x - logsumexp(x),  logsumexp(x) = m + log(sum exp(x - m)).
  Computing log(softmax(x)) instead underflows: softmax -> 0, log(0) = -inf.
- Masked entries (-inf) are fine as long as at least one entry is finite.
- Gradient of log_softmax: d/dx_j log p_i = delta_ij - p_j.
"""

# %%
import torch

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def softmax_naive(x, dim=-1):
    e = torch.exp(x)
    return e / e.sum(dim, keepdim=True)


def softmax(x, dim=-1):
    m = x.amax(dim, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim, keepdim=True)


def logsumexp(x, dim=-1, keepdim=False):
    m = x.amax(dim, keepdim=True)
    out = m + torch.log(torch.exp(x - m).sum(dim, keepdim=True))
    return out if keepdim else out.squeeze(dim)


def log_softmax(x, dim=-1):
    return x - logsumexp(x, dim, keepdim=True)


# %%
x = torch.randn(4, 10, device=device) * 5
assert torch.allclose(softmax(x), torch.softmax(x, -1), atol=1e-6)
assert torch.allclose(log_softmax(x), torch.log_softmax(x, -1), atol=1e-5)
assert torch.allclose(logsumexp(x), torch.logsumexp(x, -1), atol=1e-5)

# Large logits: naive overflows, stable version is fine
big = torch.tensor([[1000.0, 1001.0, 1002.0]], device=device)
print("naive softmax:", softmax_naive(big))
print("stable softmax:", softmax(big))
assert softmax_naive(big).isnan().any()
assert torch.allclose(softmax(big), torch.softmax(big, -1))

# Very negative logits: log(softmax) underflows to -inf, log_softmax does not
spread = torch.tensor([[0.0, -200.0]], device=device)
print("log(softmax):", torch.log(softmax(spread)), " log_softmax:", log_softmax(spread))
assert torch.isinf(torch.log(softmax(spread))).any()
assert torch.allclose(log_softmax(spread), torch.log_softmax(spread, -1))

# Masked (-inf) entries
masked = torch.tensor([[1.0, float("-inf"), 2.0]], device=device)
assert torch.allclose(softmax(masked), torch.softmax(masked, -1))
assert softmax(masked)[0, 1] == 0

# Other dims and low precision
y = torch.randn(3, 5, 7, device=device)
assert torch.allclose(softmax(y, dim=1), torch.softmax(y, 1), atol=1e-6)
yb = (y * 30).bfloat16()
assert torch.allclose(softmax(yb.float(), -1), torch.softmax(yb.float(), -1), atol=1e-6)

# Gradients match autograd of the built-in, and the analytic Jacobian
xd = torch.randn(3, 6, dtype=torch.double, requires_grad=True)
assert torch.autograd.gradcheck(log_softmax, (xd,))
assert torch.autograd.gradcheck(softmax, (xd,))
p = softmax(xd[0].detach())
J = torch.autograd.functional.jacobian(lambda z: log_softmax(z), xd[0].detach())
assert torch.allclose(J, torch.eye(6, dtype=torch.double) - p[None, :])

print("All checks passed")
