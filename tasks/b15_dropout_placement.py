"""
B15 - Dropout placement (attention weights, residual paths)

Where dropout goes in a GPT-2 style block (all with the same p):
  1. Embedding dropout: after tok_emb + pos_emb.
  2. Attention dropout: on the attention PROBABILITIES (after softmax, before @ V).
  3. Residual dropout: on the output of each sub-layer (after attn out-proj and
     after the MLP down-proj), BEFORE adding to the residual stream.
Where it does NOT go:
  - On the residual stream itself (x = dropout(x + f(x)) would drop the
    identity path), on LayerNorm outputs, or on logits.

Interview notes:
- Inverted dropout: in train mode, zero with prob p and scale survivors by
  1/(1-p) so E[output] = input. In eval mode it is the identity.
- After attention dropout, rows no longer sum to 1 (only in expectation).
- F.scaled_dot_product_attention(dropout_p=p) applies (2) internally; pass
  dropout_p only when self.training, otherwise you drop at inference too.
- Modern LLM pre-training often uses p = 0 (single epoch over huge data);
  dropout matters more for fine-tuning on small datasets (e.g. LoRA dropout).
"""

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_heads, p):
        super().__init__()
        self.n_heads, self.p = n_heads, p
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(p)    # (2) on attention probabilities
        self.resid_drop = nn.Dropout(p)   # (3) on the sub-layer output

    def forward(self, x, use_sdpa=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        if use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0
            )
        else:
            att = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = att.masked_fill(~causal, float("-inf")).softmax(-1)
            y = self.attn_drop(att) @ v
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, dim, n_heads, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, p)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim),
            nn.Dropout(p),                # (3) residual dropout on MLP output
        )

    def forward(self, x, use_sdpa=False):
        x = x + self.attn(self.ln1(x), use_sdpa)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab=50, dim=32, n_heads=4, max_len=16, p=0.1):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(max_len, dim)
        self.emb_drop = nn.Dropout(p)     # (1) embedding dropout
        self.block = Block(dim, n_heads, p)
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids, use_sdpa=False):
        h = self.emb_drop(self.tok(ids) + self.pos(torch.arange(ids.size(1), device=ids.device)))
        return self.head(self.ln_f(self.block(h, use_sdpa)))


# %%
# Inverted dropout semantics
p = 0.3
drop = nn.Dropout(p)
x = torch.ones(1_000_000, device=device)
y = drop(x)
frac_zero = (y == 0).float().mean().item()
print(f"zeroed fraction {frac_zero:.3f} (p={p}), survivors scaled to {y[y != 0][0].item():.4f} = 1/(1-p)")
assert abs(frac_zero - p) < 0.01
assert torch.allclose(y[y != 0], torch.full_like(y[y != 0], 1 / (1 - p)))
assert abs(y.mean().item() - 1.0) < 0.01  # expectation preserved
drop.eval()
assert torch.equal(drop(x), x)

# Attention dropout breaks "rows sum to 1" in train mode only
probs = torch.randn(4, 8, 8, device=device).softmax(-1)
attn_drop = nn.Dropout(0.5)
row_sums = attn_drop(probs).sum(-1)
print("row sums after attention dropout:", row_sums[0, :4].tolist())
assert not torch.allclose(row_sums, torch.ones_like(row_sums))

# Count dropout sites in the model: embedding + attention probs + 2 residual = 4
model = TinyGPT().to(device)
n_dropouts = sum(isinstance(m, nn.Dropout) for m in model.modules())
assert n_dropouts == 4, n_dropouts

ids = torch.randint(0, 50, (2, 16), device=device)
model.train()
assert not torch.equal(model(ids), model(ids))          # stochastic in train
model.eval()
with torch.no_grad():
    assert torch.equal(model(ids), model(ids))          # deterministic in eval
    # SDPA path gives the same result as the manual path in eval
    assert torch.allclose(model(ids), model(ids, use_sdpa=True), atol=1e-4)

# Mistake: dropping the residual stream itself kills the identity path
x = torch.randn(10_000, 32, device=device)
f = lambda t: torch.zeros_like(t)                       # a sub-layer that outputs nothing
good = x + nn.Dropout(0.5)(f(x))                        # residual dropout: x survives intact
bad = nn.Dropout(0.5)(x + f(x))                         # stream dropout: x itself gets zeroed
assert torch.equal(good, x)
print("fraction of residual stream destroyed by stream dropout:", (bad == 0).float().mean().item())

print("All checks passed")
