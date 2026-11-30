"""
Task 12 - Bradley-Terry reward model

Bradley-Terry: P(a > b) = sigmoid(r(a) - r(b)).
Training from preference pairs (chosen, rejected):
    L = -log sigmoid(r(x, y_w) - r(x, y_l))

Part A: classic BT over a fixed set of items (recover latent skills).
Part B: neural reward model over token sequences: backbone -> hidden state of
        the LAST real token -> scalar head. This is the RLHF reward model.

Interview notes:
- Rewards are identifiable only up to an additive constant (only differences
  enter the loss). Normalise / centre rewards before RL; an auxiliary
  centering term  lambda * (r_w + r_l)^2  keeps them near zero.
- Last-token pooling with right padding: idx = attention_mask.sum(1) - 1.
  Taking position -1 would read a pad token. (With left padding: -1 is right.)
- Llama-2 margin variant: L = -log sigmoid(r_w - r_l - m(strength)).
- Chosen and rejected go through the model in one concatenated batch.
- Metric: pairwise accuracy on held-out pairs (r_w > r_l).
- Link to DPO: DPO's implicit reward beta * log(pi / ref) is plugged into the
  same BT likelihood, so no separate reward model is trained.

Reference: natolambert/rlhf-book code/reward_models (train_preference_rm.py):
same last-token pooling, bias-free linear head, -logsigmoid(r_c - r_r).
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
def bt_loss(r_chosen, r_rejected, margin=None, center_coef=0.0):
    diff = r_chosen - r_rejected
    if margin is not None:
        diff = diff - margin
    loss = -F.logsigmoid(diff).mean()
    if center_coef > 0:
        loss = loss + center_coef * ((r_chosen + r_rejected) ** 2).mean()
    return loss


# Unit checks
z = torch.zeros(4)
assert torch.allclose(bt_loss(z, z), torch.log(torch.tensor(2.0)))
assert bt_loss(torch.full((4,), 5.0), z) < 0.01
assert bt_loss(torch.full((4,), 1.0), z, margin=torch.ones(4)) > bt_loss(torch.full((4,), 1.0), z)


# %%
# ---- Part A: BT over items ----
n_items, n_comparisons = 20, 20_000
true_skill = torch.randn(n_items, device=device)
i = torch.randint(0, n_items, (n_comparisons,), device=device)
j = torch.randint(0, n_items, (n_comparisons,), device=device)
keep = i != j
i, j = i[keep], j[keep]
i_wins = torch.rand(len(i), device=device) < torch.sigmoid(true_skill[i] - true_skill[j])
winner, loser = torch.where(i_wins, i, j), torch.where(i_wins, j, i)

skill = torch.zeros(n_items, device=device, requires_grad=True)
opt = torch.optim.Adam([skill], lr=0.05)
for _ in range(500):
    loss = bt_loss(skill[winner], skill[loser])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

learned = skill.detach() - skill.detach().mean()
target = true_skill - true_skill.mean()
corr = torch.corrcoef(torch.stack([learned, target]))[0, 1].item()
print(f"Part A: corr(learned, true skill) = {corr:.3f}, mean abs error = {(learned - target).abs().mean():.3f}")
assert corr > 0.97


# %%
# ---- Part B: neural reward model on variable-length sequences ----
# Given: toy preference data. Hidden "true" reward: (#good tokens - #bad tokens) / length.  Token 3 = good, token 4 = bad.
V, PAD, GOOD, BAD, MAX_LEN = 16, 0, 3, 4, 12


def true_reward(ids, mask):
    good = ((ids == GOOD) & mask.bool()).sum(1).float()
    bad = ((ids == BAD) & mask.bool()).sum(1).float()
    return (good - bad) / mask.sum(1)


def random_sequences(n, g=None):
    lengths = torch.randint(4, MAX_LEN + 1, (n,), generator=g)
    ids = torch.randint(1, V, (n, MAX_LEN), generator=g)
    mask = (torch.arange(MAX_LEN)[None] < lengths[:, None]).long()
    ids = ids * mask                                              # right padding with PAD = 0
    return ids.to(device), mask.to(device)


def make_pairs(n, g=None):
    a, ma = random_sequences(n, g)
    b, mb = random_sequences(n, g)
    p_a = torch.sigmoid(5 * (true_reward(a, ma) - true_reward(b, mb)))   # BT labeller
    a_wins = (torch.rand(n, generator=g).to(device) < p_a)[:, None]
    chosen, rejected = torch.where(a_wins, a, b), torch.where(a_wins, b, a)
    m_c, m_r = torch.where(a_wins, ma, mb), torch.where(a_wins, mb, ma)
    return chosen, m_c, rejected, m_r


# Solution: backbone + last-token pooling + scalar head
class RewardModel(nn.Module):
    def __init__(self, vocab=V, dim=64, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, dim)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(n_layers)
        )
        self.ln = nn.LayerNorm(dim)
        self.value_head = nn.Linear(dim, 1, bias=False)          # a bias cancels in r_w - r_l

    def forward(self, ids, attention_mask):
        T = ids.size(1)
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=ids.device)
        for layer in self.layers:
            x = layer(x, src_mask=causal, is_causal=True)
        h = self.ln(x)                                            # (B, T, C)
        last = attention_mask.sum(1) - 1                          # index of the last real token
        pooled = h[torch.arange(ids.size(0), device=ids.device), last]
        return self.value_head(pooled).squeeze(-1)                # (B,)


rm = RewardModel().to(device)
opt = torch.optim.AdamW(rm.parameters(), lr=1e-3)
for step in range(1, 601):
    c, mc, r, mr = make_pairs(128)
    rewards = rm(torch.cat([c, r]), torch.cat([mc, mr]))          # one forward for both
    r_c, r_r = rewards.chunk(2)
    loss = bt_loss(r_c, r_r, center_coef=1e-3)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(f"step {step}  loss {loss.item():.4f}  train acc {(r_c > r_r).float().mean():.3f}")


# %%
g = torch.Generator().manual_seed(123)
rm.eval()
with torch.no_grad():
    a, ma = random_sequences(4000, g)
    b, mb = random_sequences(4000, g)
    ta, tb = true_reward(a, ma), true_reward(b, mb)
    pa, pb = rm(a, ma), rm(b, mb)
    distinct = (ta - tb).abs() > 0.05
    acc = ((pa > pb) == (ta > tb))[distinct].float().mean().item()
    corr = torch.corrcoef(torch.stack([pa, ta]))[0, 1].item()
print(f"Part B: held-out pairwise accuracy vs true ordering = {acc:.3f}, corr(reward, true) = {corr:.3f}")
assert acc > 0.9
assert corr > 0.9

# Pooling must ignore padding: appending pads does not change the reward
with torch.no_grad():
    short_ids, short_mask = a[:8, :6] * ma[:8, :6], ma[:8, :6]
    padded_ids = torch.cat([short_ids, torch.zeros(8, 6, dtype=torch.long, device=device)], 1)
    padded_mask = torch.cat([short_mask, torch.zeros(8, 6, dtype=torch.long, device=device)], 1)
    assert torch.allclose(rm(short_ids, short_mask), rm(padded_ids, padded_mask), atol=1e-5)

print("All checks passed")
