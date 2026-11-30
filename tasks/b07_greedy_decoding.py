"""
B7 - Greedy decoding loop

Task: given a causal LM, generate tokens greedily (argmax) for a batch of
prompts, stopping each sequence at EOS. Train a tiny model on a known pattern
first so we can check the output.

Interview notes:
- Loop: logits = model(ids)[:, -1]; next = argmax; ids = cat([ids, next]).
- Wrap in torch.no_grad() and model.eval().
- Batched EOS: keep a `finished` flag per row; once finished, emit pad.
  Stop early when all rows are finished.
- Without a KV cache each step re-runs the whole prefix: O(T^2) forwards
  (see task 08 for the cached version).
- rasbt ch04 generate_text_simple crops the context: idx[:, -context_size:].
  Without it, generating past the positional-embedding length crashes.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Vocab: 0 = PAD, 1 = EOS, 2..11 = digits 0..9.
# Training language: count up from a start digit until 9, then EOS. e.g. "3 4 5 6 7 8 9 <eos>"
PAD, EOS, OFFSET, N_DIGITS = 0, 1, 2, 10
V = OFFSET + N_DIGITS


# %%
# ---- Given: tiny model trained on a counting pattern ----
class TinyCausalLM(nn.Module):
    """Embedding + causal self-attention + MLP head; enough for this pattern."""

    def __init__(self, vocab, dim=64, max_len=32):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=128, batch_first=True, dropout=0.0)
        self.body = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids):
        T = ids.size(1)
        h = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=ids.device)
        return self.head(self.body(h, mask=mask, is_causal=True))


def make_batch(B, T=12):
    ids = torch.full((B, T), PAD, dtype=torch.long)
    for i in range(B):
        start = torch.randint(0, N_DIGITS, ()).item()
        seq = [OFFSET + d for d in range(start, N_DIGITS)] + [EOS]
        ids[i, : len(seq)] = torch.tensor(seq)
    return ids.to(device)


model = TinyCausalLM(V).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(300):
    ids = make_batch(64)
    logits = model(ids[:, :-1])
    labels = ids[:, 1:].masked_fill(ids[:, 1:] == PAD, -100)
    loss = F.cross_entropy(logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f"final train loss {loss.item():.4f}")


# %%
# ---- Solution ----
@torch.no_grad()
def greedy_decode(model, prompt_ids, max_new_tokens, eos_id, pad_id, context_size=None):
    """prompt_ids: (B, T0), all prompts the same length (no padding needed)."""
    model.eval()
    ids = prompt_ids
    finished = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
    for _ in range(max_new_tokens):
        idx_cond = ids if context_size is None else ids[:, -context_size:]
        next_tok = model(idx_cond)[:, -1].argmax(dim=-1)            # (B,)
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
        ids = torch.cat([ids, next_tok[:, None]], dim=1)
        finished |= next_tok == eos_id
        if finished.all():
            break
    return ids


def to_str(row):
    out = []
    for t in row.tolist():
        out.append("<eos>" if t == EOS else "_" if t == PAD else str(t - OFFSET))
    return " ".join(out)


prompts = torch.tensor([[OFFSET + 2], [OFFSET + 6], [OFFSET + 8]], device=device)
out = greedy_decode(model, prompts, max_new_tokens=12, eos_id=EOS, pad_id=PAD)
for row in out:
    print(to_str(row))

# Every row counts up to 9 then EOS, then pads
for row, start in zip(out.tolist(), (2, 6, 8)):
    expected = [OFFSET + d for d in range(start, N_DIGITS)] + [EOS]
    assert row[: len(expected)] == expected, row
    assert all(t == PAD for t in row[len(expected):])
# Loop stopped as soon as the longest row finished
assert out.size(1) == len(range(2, N_DIGITS)) + 1

# Generating past the 32-position context: crashes without the crop, works with it
try:
    greedy_decode(model, prompts, max_new_tokens=40, eos_id=-1, pad_id=PAD)
    raise AssertionError("expected an IndexError from the positional embedding")
except IndexError:
    pass
long_out = greedy_decode(model, prompts, max_new_tokens=40, eos_id=-1, pad_id=PAD, context_size=32)
assert long_out.shape == (3, 41)

print("All checks passed")
