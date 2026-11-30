"""
B10 - Feed-forward network (GELU MLP)

FFN(x) = W2 GELU(W1 x + b1) + b2, hidden = 4 * C (GPT-2 / BERT).

Interview notes:
- Applied per token, independently (the "position-wise" FFN).
- GELU(x) = x * Phi(x) (exact, erf) or the tanh approximation used by GPT-2:
  0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
- Params: 2 * 4C^2 + 4C + C = 8C^2 + 5C, about 2/3 of a block's parameters.
- Dropout on the FFN output (residual dropout), not between W1 and W2 in GPT-2.
"""

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def gelu_exact(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_mult=4, dropout=0.0, approximate="tanh"):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_mult * dim)
        self.fc2 = nn.Linear(hidden_mult * dim, dim)
        self.drop = nn.Dropout(dropout)
        self.act = gelu_tanh if approximate == "tanh" else gelu_exact

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


# %%
x = torch.linspace(-6, 6, 1001, device=device)
assert torch.allclose(gelu_exact(x), F.gelu(x), atol=1e-6)
assert torch.allclose(gelu_tanh(x), F.gelu(x, approximate="tanh"), atol=1e-6)
print("max |exact - tanh| =", (gelu_exact(x) - gelu_tanh(x)).abs().max().item())

C = 32
ffn = FeedForward(C).to(device)
inp = torch.randn(2, 5, C, device=device)
out = ffn(inp)
assert out.shape == inp.shape

ref = ffn.fc2(F.gelu(ffn.fc1(inp), approximate="tanh"))
assert torch.allclose(out, ref, atol=1e-6)

n_params = sum(p.numel() for p in ffn.parameters())
assert n_params == 8 * C * C + 5 * C, n_params
print(f"params = {n_params} = 8C^2 + 5C for C={C}")

# Position-wise: perturbing token 0 leaves token 1 unchanged
inp2 = inp.clone()
inp2[:, 0] += 1.0
assert torch.allclose(ffn(inp2)[:, 1:], out[:, 1:])

print("All checks passed")
