"""
B9 - Token embeddings + learned positional embeddings

Task: the input layer of a GPT-2 style LM: h = tok_emb[ids] + pos_emb[positions].

Interview notes:
- nn.Embedding(V, C) is a lookup table == one_hot(ids) @ W, just cheaper.
- Positions are 0..T-1 by default; with a KV cache, decode step t uses
  position past_len + t (pass an offset or explicit position_ids).
- With LEFT padding, real tokens should start at position 0:
  position_ids = cumsum(attention_mask) - 1 (pads clamped to 0).
- Learned positions cannot extrapolate beyond max_len (assert it).
- GPT-2: init N(0, 0.02), dropout after the sum.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, dim, max_len, dropout=0.0):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, ids, position_ids=None, past_len=0):
        B, T = ids.shape
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=ids.device).expand(B, T)
        assert int(position_ids.max()) < self.max_len, "sequence longer than max_len"
        return self.drop(self.tok_emb(ids) + self.pos_emb(position_ids))


def position_ids_from_mask(attention_mask):
    """Left-padding aware positions: first real token gets position 0."""
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


# %%
V, C, L = 50, 16, 32
emb = InputEmbedding(V, C, L).to(device)
ids = torch.randint(0, V, (2, 10), device=device)

h = emb(ids)
assert h.shape == (2, 10, C)

# Equals one-hot matmul + positional rows
manual = F.one_hot(ids, V).float() @ emb.tok_emb.weight + emb.pos_emb.weight[:10]
assert torch.allclose(h, manual, atol=1e-6)

# Same token at different positions gets different vectors
same = torch.full((1, 3), 7, device=device)
hs = emb(same)
assert not torch.allclose(hs[0, 0], hs[0, 1])

# KV-cache style: embedding token by token with past_len == embedding all at once
step_by_step = torch.cat([emb(ids[:, t : t + 1], past_len=t) for t in range(10)], dim=1)
assert torch.allclose(step_by_step, h)

# Left padding: positions start at the first real token
mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device=device)
pos = position_ids_from_mask(mask)
print("position_ids for left-padded batch:\n", pos)
assert pos.tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]
x = torch.randint(0, V, (2, 5), device=device)
x[0, 2:] = x[1, :3]
out = emb(x, position_ids=pos)
assert torch.allclose(out[0, 2:], out[1, :3])  # same tokens, same positions -> same vectors

# Too-long input raises
try:
    emb(torch.zeros(1, L + 1, dtype=torch.long, device=device))
    raise RuntimeError("expected failure")
except AssertionError as e:
    print("long input ->", e)

# Gradient only flows to rows that were used
emb.zero_grad()
emb(torch.tensor([[3, 3, 5]], device=device)).sum().backward()
used = emb.tok_emb.weight.grad.abs().sum(-1).nonzero().flatten().tolist()
assert used == [3, 5]

print("All checks passed")
