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

position_ids and past_len: when positions are NOT 0..T-1
---------------------------------------------------------
The default assumes a token's position in the text == its index in `ids`.
That holds when `ids` is the whole sequence starting at the first real token.
Otherwise a token gets a position it never had in training -> bad outputs.
past_len is inference-only; position_ids is mostly inference, plus packing.

1) KV-cache decoding -> past_len (inference only)
    emb([[The, cat, sat]])           # prefill: positions [0, 1, 2], default OK
    # model predicts "on"; K/V of the 3 prompt tokens are cached
    emb([[on]], past_len=3)          # feed ONLY the new token -> position [3]
    emb([[on]])                      # WRONG: position [0], "on" looks like word 1
   Without a cache you re-feed [The, cat, sat, on] each step and the default
   is right, but every step recomputes everything. Training never needs it.

2) Left padding -> position_ids (batched generation)
   Prompts are left-padded so new tokens append at the same column for all rows:
    row 0: [Hi,  there, friend]   mask [1, 1, 1]
    row 1: [PAD, PAD,   Hello ]   mask [0, 0, 1]
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    # row 0: [0, 1, 2]
    # row 1: [-1, -1, 0] -> clamp -> [0, 0, 0]   "Hello" at 0, like training
   Pad positions don't matter (attention masks them); clamp keeps indices valid.
   Without it, a prompt's output depends on how much padding its batch adds.

3) Left padding + KV cache -> per-row position_ids, hence shape (B, T)
    emb([[tok0], [tok1]], position_ids=[[3], [1]])   # rows have different next pos
   A scalar past_len can't express this; generation code (HF, vLLM) tracks
   position_ids per row. past_len is the no-padding special case.

4) Sequence packing -> position_ids (training, common in SFT)
    ids:          [A1, A2, A3, B1, B2]   # doc A then doc B in one row
    position_ids: [ 0,  1,  2,  0,  1]   # B restarts at 0
   Usually paired with a block-diagonal attention mask (or FlashAttention varlen
   cu_seqlens) so B can't attend to A. Some pretraining skips the reset.

Right padding in training needs neither: [Hi, there, PAD, PAD] -> [0, 1, 2, 3];
real tokens start at 0, pads are masked and ignored in the loss (-100).

    Situation                      Phase            Pass
    full seqs / right padding      training         nothing (default)
    KV-cache decode, no padding    inference        past_len
    left-padded batch              inference        position_ids from mask
    left padding + KV cache        inference        position_ids per row
    packed documents               training (SFT)   position_ids reset per doc

With RoPE the same rules apply, but positions go to the Q/K rotation in
attention instead of pos_emb.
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
        """ids (B, T) -> (B, T, dim). Positions default to 0..T-1, right for training.

        Pass these only when a token's true position differs from its index in ids:
        - past_len: tokens already processed, e.g. KV-cache decoding feeds just the
          new token, so with past_len=3 it gets position 3, not 0.
        - position_ids (B, T): explicit positions, e.g. with left padding
          [PAD, Hi, there] -> [0, 0, 1], so real tokens start at 0. Overrides past_len.
        """
        B, T = ids.shape
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=ids.device).expand(B, T)
        assert int(position_ids.max()) < self.max_len, "sequence longer than max_len"
        return self.drop(self.tok_emb(ids) + self.pos_emb(position_ids))


class InputEmbeddingTrainingOnly(nn.Module):
    """Training-only version: positions are always 0..T-1 (no KV cache, no padding)."""

    def __init__(self, vocab_size, dim, max_len, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):
        T = ids.size(1)
        if T > self.pos_emb.num_embeddings:
            raise ValueError(f"Sequence length {T} exceeds max_len {self.pos_emb.num_embeddings}")
        positions = torch.arange(T, device=ids.device)  # (T,), broadcasts over the batch
        return self.drop(self.tok_emb(ids) + self.pos_emb(positions))


def position_ids_from_mask(attention_mask):
    """Left-padding aware positions: first real token gets position 0."""
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


# %%
V, C, L = 50, 16, 32
emb = InputEmbedding(V, C, L).to(device)
ids = torch.randint(0, V, (2, 10), device=device)

h = emb(ids)
assert h.shape == (2, 10, C)

# Simple training version matches the full one with the same weights
simple = InputEmbeddingTrainingOnly(V, C, L).to(device)
simple.load_state_dict(emb.state_dict())
assert torch.allclose(simple(ids), h)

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
