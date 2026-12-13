"""
Task 5 - Sampling loop (temperature, top-k, top-p, batched EOS)

Implement:
  - temperature scaling, apply_topk, apply_top_p (nucleus) on logits (B, V)
  - sample_next(logits, ...) -> (B,) token ids
  - generate(model, prompt_ids, ...) with per-row EOS handling

Interview notes:
- Order (as in HF): temperature -> top-k -> top-p -> softmax -> multinomial.
  rasbt's ch05 generate does top-k BEFORE temperature: same result, since top-k
  is invariant to positive scaling. top-p is NOT (temperature changes the mass).
- Context crop (rasbt): feed idx[:, -context_size:] so generation can run past
  the model's positional-embedding length.
- temperature == 0 -> greedy (argmax); avoid dividing by 0.
- top-k: keep the k largest logits, set the rest to -inf.
- top-p: sort desc, keep the smallest prefix whose cumulative prob >= p.
  Rule: drop token i if the mass BEFORE it already reaches p. The top token is
  always kept. Scatter the filtered logits back to vocab order.
- Batched EOS: `finished` mask; once a row is done, force pad tokens and stop
  when all rows are done. Return lengths / completion mask for RL.
"""

# %%
import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
NEG_INF = float("-inf")


# %%
def apply_topk(logits, k=None):
    if k is None:
        return logits
    if k < 1:
        raise ValueError("k must be > 0")
    top_values = torch.topk(logits, k=k, dim=-1).values[:, -1].unsqueeze(-1)  # (B, 1)
    mask = logits < top_values                                                # (B, V)
    logits = logits.masked_fill(mask, value=float("-inf"))                    # (B, V)
    return logits


def apply_top_p(logits, p):
    # logits: (B, V)
    if p is None or p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)  # both (B, V)
    probs = sorted_logits.softmax(dim=-1)                         # (B, V)
    mass_before = probs.cumsum(dim=-1) - probs                    # (B, V)
    remove = mass_before >= p                                    # (B, V); top token is kept
    sorted_logits = sorted_logits.masked_fill(remove, NEG_INF)    # (B, V)
    return torch.full_like(logits, NEG_INF).scatter(-1, sorted_idx, sorted_logits)  # (B, V)


def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if temperature == 0:
        return logits.argmax(dim=-1)                     # (B,)
    logits = logits.float()                              # (B, V)
    logits = logits / temperature                        # (B, V)
    logits = apply_topk(logits, top_k)                   # (B, V)
    logits = apply_top_p(logits, top_p)                  # (B, V)
    probs = logits.softmax(dim=-1)                       # (B, V)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)  # (B,)


# %% Simple sample_next example
B, V = 2, 128
logits = torch.randn(B, V, device=device)
next_ids = sample_next(logits, temperature=0.8, top_k=20, top_p=0.9)
print(next_ids)


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, eos_id, pad_id,
             temperature=1.0, top_k=None, top_p=None, context_size=None):
    """Returns (sequences (B, T0 + n), completion_mask (B, n) with 1 for generated tokens incl. EOS)."""
    model.eval()
    ids = prompt_ids                                             # (B, T0)
    B = ids.size(0)
    finished = torch.zeros(B, dtype=torch.bool, device=ids.device)  # (B,)
    gen_mask = []                                                # list of (B,) tensors
    for _ in range(max_new_tokens):
        idx_cond = ids if context_size is None else ids[:, -context_size:]  # (B, T_ctx)
        logits = model(idx_cond)[:, -1]                           # (B, V)
        nxt = sample_next(logits, temperature, top_k, top_p)            # (B,)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)  # (B,)
        gen_mask.append(~finished)                                # each: (B,)
        ids = torch.cat([ids, nxt[:, None]], dim=1)                # (B, current_T + 1)
        finished = finished | (nxt == eos_id)                     # (B,)
        if finished.all():
            break
    return ids, torch.stack(gen_mask, dim=1).long()               # (B, T0 + n), (B, n)


# %%
# Unit tests for the filters
logits = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0]], device=device)

out = apply_topk(logits, 2)
assert torch.isfinite(out).sum() == 2 and torch.isfinite(out[0, :2]).all()

probs = logits.softmax(-1)[0]                  # [0.536, 0.197, 0.120, 0.073, 0.027]
out = apply_top_p(logits, 0.7)                 # 0.536 < 0.7, 0.536 + 0.197 >= 0.7 -> keep 2
assert torch.isfinite(out).sum() == 2
out = apply_top_p(logits, 0.5)                 # top token alone already >= 0.5
assert torch.isfinite(out).sum() == 1
out = apply_top_p(logits[:, [3, 0, 4, 1, 2]], 0.7)  # unsorted input -> scatter back correctly
assert torch.isfinite(out).tolist() == [[False, True, False, True, False]]
assert torch.equal(apply_top_p(logits, 1.0), logits)

# Temperature: lower T sharpens, higher T flattens
ent = lambda z: -(z.softmax(-1) * z.log_softmax(-1)).sum()
assert ent(logits / 0.5) < ent(logits) < ent(logits / 2.0)

# Empirical sampling distribution matches the filtered distribution
torch.manual_seed(0)
big = torch.randn(1, 50, device=device).expand(200_000, 50)
samples = sample_next(big, temperature=0.8, top_k=10, top_p=0.9)
target = apply_top_p(apply_topk(big[:1] / 0.8, 10), 0.9).softmax(-1)[0]
empirical = torch.bincount(samples, minlength=50).float() / samples.numel()
assert (empirical[target == 0] == 0).all(), "sampled a filtered-out token"
assert (empirical - target).abs().max() < 0.01
print("support size after top-k=10, top-p=0.9:", int((target > 0).sum()))

# Greedy == temperature 0
assert torch.equal(sample_next(big[:4], temperature=0), big[:4].argmax(-1))


# %%
# Batched generation with EOS on a toy "model": fixed random bigram logits
class BigramLM(nn.Module):
    def __init__(self, V, eos_id):
        super().__init__()
        table = torch.randn(V, V) * 2
        table[:, eos_id] += 1.0  # make EOS reasonably likely so sequences end
        self.register_buffer("table", table)

    def forward(self, ids):
        return self.table[ids]  # (B, T, V)


V, EOS, PAD = 20, 1, 0
lm = BigramLM(V, EOS).to(device)
prompts = torch.randint(2, V, (6, 3), device=device)
torch.manual_seed(123)
seqs, gen_mask = generate(lm, prompts, max_new_tokens=30, eos_id=EOS, pad_id=PAD,
                          temperature=1.0, top_k=8, top_p=0.95)
print(seqs)
completion = seqs[:, prompts.size(1):]
for row, m in zip(completion.tolist(), gen_mask.tolist()):
    if EOS in row:
        e = row.index(EOS)
        assert all(t == PAD for t in row[e + 1:]), row      # pads after EOS
        assert m[: e + 1] == [1] * (e + 1) and sum(m) == e + 1
assert torch.equal(seqs[:, :3], prompts)

# Reproducible with the same global seed
torch.manual_seed(7)
a, _ = generate(lm, prompts, 20, EOS, PAD, top_p=0.9)
torch.manual_seed(7)
b, _ = generate(lm, prompts, 20, EOS, PAD, top_p=0.9)
assert torch.equal(a, b)

# Greedy generation: every generated (non-pad) token is the argmax given the previous token
greedy, gmask = generate(lm, prompts, 10, EOS, PAD, temperature=0)
T0 = prompts.size(1)
for t in range(gmask.size(1)):
    prev, tok, live = greedy[:, T0 + t - 1], greedy[:, T0 + t], gmask[:, t].bool()
    assert torch.equal(tok[live], lm.table[prev[live]].argmax(-1))
    assert (tok[~live] == PAD).all()

# Top-k commutes with temperature, top-p does not
z = torch.randn(4, 50, device=device)
assert torch.equal(torch.isfinite(apply_topk(z / 0.5, 5)), torch.isfinite(apply_topk(z, 5)))
assert not torch.equal(torch.isfinite(apply_top_p(z / 0.5, 0.9)), torch.isfinite(apply_top_p(z, 0.9)))


# Context crop: a model with a 4-token context can still generate 20 tokens
class ShortContextLM(BigramLM):
    def forward(self, ids):
        assert ids.size(1) <= 4, f"context overflow: {ids.size(1)}"
        return super().forward(ids)


short_lm = ShortContextLM(V, EOS).to(device)
short_lm.table.copy_(lm.table)
cropped, _ = generate(short_lm, prompts, 20, EOS, PAD, temperature=0, context_size=4)
full, _ = generate(lm, prompts, 20, EOS, PAD, temperature=0)
assert torch.equal(cropped, full)                              # bigram only looks at the last token

print("All checks passed")
