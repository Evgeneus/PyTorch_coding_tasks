"""
B1 - Next-token targets: shifting inputs and labels

Task: given a batch of token ids, build (inputs, labels) for causal LM training
and compute the loss. Show both common conventions and what goes wrong if the
shift is forgotten.

Interview notes:
- Position t predicts token t+1. A sequence of length T yields T-1 predictions.
- Convention A (explicit shift):  inputs = ids[:, :-1], labels = ids[:, 1:].
- Convention B (Hugging Face): labels = ids.clone() with pads set to -100, the
  model shifts internally: logits[:, :-1] vs labels[:, 1:].
- Padding must be excluded from the loss (ignore_index=-100).
- Forgetting the shift means "predict the token you are looking at": the model
  learns to copy and the loss goes to ~0 while learning nothing useful.
- Pre-training data (rasbt ch02 GPTDatasetV1): slide a window of max_length
  over one long token stream; target = the same window shifted by one.
  stride == max_length -> no overlap (no duplicated targets between samples).
"""

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
IGNORE = -100


# %%
def make_targets_explicit(input_ids, attention_mask):
    """Convention A: returns inputs (B, T-1) and labels (B, T-1)."""
    inputs = input_ids[:, :-1]
    labels = input_ids[:, 1:].clone()
    labels[attention_mask[:, 1:] == 0] = IGNORE
    return inputs, labels


def make_labels_hf(input_ids, attention_mask):
    """Convention B: labels aligned with input_ids, shift happens in the loss."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = IGNORE
    return labels


def causal_lm_loss_hf(logits, labels):
    """logits (B, T, V), labels (B, T) aligned with inputs."""
    shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE)


# %%
# Toy batch with right padding (pad id 0)
input_ids = torch.tensor([[5, 6, 7, 8, 9], [3, 4, 2, 0, 0]], device=device)
attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], device=device)

inputs, labels = make_targets_explicit(input_ids, attention_mask)
print("inputs:\n", inputs)
print("labels:\n", labels)
assert inputs.shape == labels.shape == (2, 4)
assert labels[0].tolist() == [6, 7, 8, 9]
assert labels[1].tolist() == [4, 2, IGNORE, IGNORE]

# Both conventions give the same loss for any model output
V = 10
logits_full = torch.randn(2, 5, V, device=device)
loss_a = F.cross_entropy(
    logits_full[:, :-1].reshape(-1, V), labels.reshape(-1), ignore_index=IGNORE
)
loss_b = causal_lm_loss_hf(logits_full, make_labels_hf(input_ids, attention_mask))
assert torch.allclose(loss_a, loss_b), (loss_a, loss_b)
print(f"loss (explicit shift) = {loss_a:.4f}, loss (HF style) = {loss_b:.4f}")


# %%
# Sliding-window dataset over a token stream (rasbt GPTDatasetV1, on token ids)
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids, self.target_ids = [], []
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


stream = list(range(100, 121))                                # 21 tokens
ds = GPTDatasetV1(stream, max_length=4, stride=4)
assert len(ds) == 5
x0, y0 = ds[0]
assert x0.tolist() == [100, 101, 102, 103] and y0.tolist() == [101, 102, 103, 104]
assert ds[1][0].tolist() == [104, 105, 106, 107]              # stride 4 -> no overlap
xb, yb = next(iter(DataLoader(ds, batch_size=2, shuffle=False, drop_last=True)))
assert xb.shape == yb.shape == (2, 4) and torch.equal(xb[:, 1:], yb[:, :-1])
assert len(GPTDatasetV1(stream, max_length=4, stride=1)) == 17


# %%
# Demonstrate the bug: without the shift, the model can just copy its input.
# Data is uniformly random, so the best achievable correct loss is log(V).
class PositionwiseLM(nn.Module):
    """Sees only the current token; enough to exploit the missing shift."""

    def __init__(self, vocab, dim=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids):
        return self.head(self.emb(ids))


def train(shifted: bool, steps=300, V=16, T=32, B=64):
    model = PositionwiseLM(V).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        ids = torch.randint(0, V, (B, T), device=device)
        if shifted:
            x, y = ids[:, :-1], ids[:, 1:]
        else:
            x, y = ids, ids  # BUG: label == input
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return loss.item()


V = 16
loss_correct = train(shifted=True, V=V)
loss_buggy = train(shifted=False, V=V)
print(f"log(V) = {math.log(V):.3f}")
print(f"correct shift final loss = {loss_correct:.3f}  (cannot beat log V on random data)")
print(f"missing shift final loss = {loss_buggy:.3f}  (suspiciously low -> label leak)")
assert loss_correct > math.log(V) - 0.1
assert loss_buggy < 0.2

print("All checks passed")
