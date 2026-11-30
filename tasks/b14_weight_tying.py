"""
B14 - Weight tying between embedding and LM head

    self.lm_head.weight = self.tok_emb.weight     # same Parameter object

Interview notes:
- nn.Embedding(V, C).weight is (V, C); nn.Linear(C, V).weight is (V, C) as well
  (out_features x in_features), so the shapes match without a transpose.
- Saves V * C parameters (e.g. 50k * 4096 = 200M in a 7B model). Used by GPT-2,
  T5, Gemma; Llama does NOT tie.
- The single tensor receives gradients from both uses (input lookup + output
  projection) and they add up.
- model.parameters() de-duplicates shared params -> optimizer sees it once.
  state_dict() still lists both keys pointing to the same storage.
- Tie BEFORE creating the optimizer. Tying after .to(device) is fine because it
  is the same Parameter object; re-tie after operations that replace params.
- Usually lm_head has no bias when tied.
"""

# %%
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class TinyLM(nn.Module):
    def __init__(self, vocab, dim, tie=True):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.body = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids):
        return self.lm_head(self.body(self.tok_emb(ids)))


def count(model):
    return sum(p.numel() for p in model.parameters())


# %%
V, C = 100, 32
tied = TinyLM(V, C, tie=True).to(device)
untied = TinyLM(V, C, tie=False).to(device)

# 1) Same object, same storage
assert tied.lm_head.weight is tied.tok_emb.weight
assert tied.lm_head.weight.data_ptr() == tied.tok_emb.weight.data_ptr()

# 2) Parameter saving: exactly V * C
print(f"untied params: {count(untied)}, tied params: {count(tied)}, saved: {count(untied) - count(tied)}")
assert count(untied) - count(tied) == V * C

# 3) Gradient = grad from the embedding use + grad from the head use
with torch.no_grad():
    untied.load_state_dict(tied.state_dict())  # copy values; untied keeps 2 separate tensors
ids = torch.randint(0, V, (4, 6), device=device)
y = torch.randint(0, V, (4, 6), device=device)
F.cross_entropy(tied(ids).reshape(-1, V), y.reshape(-1)).backward()
F.cross_entropy(untied(ids).reshape(-1, V), y.reshape(-1)).backward()
expected = untied.tok_emb.weight.grad + untied.lm_head.weight.grad
assert torch.allclose(tied.tok_emb.weight.grad, expected, atol=1e-6)

# 4) Optimizer step updates both "views" together
opt = torch.optim.SGD(tied.parameters(), lr=0.1)
opt.step()
assert torch.equal(tied.lm_head.weight, tied.tok_emb.weight)

# 5) state_dict has both keys; loading into a fresh tied model keeps the tie
sd = tied.state_dict()
assert "tok_emb.weight" in sd and "lm_head.weight" in sd
buf = io.BytesIO()
torch.save(sd, buf)
buf.seek(0)
fresh = TinyLM(V, C, tie=True).to(device)
fresh.load_state_dict(torch.load(buf, map_location=device))
assert fresh.lm_head.weight is fresh.tok_emb.weight
assert torch.equal(fresh.tok_emb.weight, tied.tok_emb.weight)

print("All checks passed")
