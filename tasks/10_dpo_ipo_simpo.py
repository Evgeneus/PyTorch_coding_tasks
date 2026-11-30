"""
Task 10 - DPO loss (+ IPO and SimPO)

Inputs per preference pair (x, y_w = chosen, y_l = rejected):
  sequence log-probs (summed over RESPONSE tokens only) under the policy and
  under a frozen reference model.

DPO:    h = [log pi(y_w) - log ref(y_w)] - [log pi(y_l) - log ref(y_l)]
        L = -log sigmoid(beta * h)
        implicit reward r(y) = beta * (log pi(y) - log ref(y))
        cDPO / label smoothing eps: L = -(1-eps) log s(beta h) - eps log s(-beta h)
IPO:    L = (h - 1 / (2 beta))^2  - regresses the margin to a finite target, so
        it does not push h -> infinity on deterministic preferences
        (overfitting failure of DPO). The paper calls beta "tau".
SimPO:  no reference model; length-normalised log-probs:
        L = -log sigmoid(beta * (avg_logp(y_w) - avg_logp(y_l) - gamma_beta_ratio))
        Paper writes the margin as gamma = beta * gamma_beta_ratio; the official
        code and rlhf-book use the ratio form (beta ~ 2, ratio ~ 0.25 - 0.5).

Reference: natolambert/rlhf-book code/direct_alignment/loss.py (same formulas)
and rasbt/LLMs-from-scratch ch07/04_preference-tuning-with-dpo.

Interview notes:
- Sum vs mean of response log-probs: DPO is defined on the SUM (rlhf-book
  default); rasbt's notebook averages over tokens, which removes the length
  bias but changes the effective beta. IPO / SimPO use the average.
- At init policy == ref -> h = 0 -> DPO loss = log 2 = 0.693.
- dL/dh = -beta * sigmoid(-beta h): pairs the model already ranks correctly
  get small weight (built-in hard-example weighting).
- Concatenate chosen and rejected into one batch -> one forward pass.
- Reference log-probs can be precomputed once (ref is frozen).
- beta: small (0.1) = weak KL constraint, large = stays close to ref.
- Typical failure: chosen AND rejected log-probs both decrease (only the
  margin is optimised); watch the chosen log-prob, consider adding an SFT
  term on the chosen response (RPO).
"""

# %%
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
def sequence_logps(logits, input_ids, response_mask, average=False):
    """
    logits (B, T, V) for input_ids (B, T); response_mask (B, T) = 1 on response tokens.
    Returns sum (or mean) of log p(token_t | <t) over response tokens.
    """
    logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    m = response_mask[:, 1:].float()
    total = (logp * m).sum(-1)
    return total / m.sum(-1).clamp(min=1) if average else total


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1, label_smoothing=0.0):
    h = (pi_c - ref_c) - (pi_r - ref_r)
    logits = beta * h
    loss = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    metrics = {
        "reward_chosen": (beta * (pi_c - ref_c)).detach().mean().item(),
        "reward_rejected": (beta * (pi_r - ref_r)).detach().mean().item(),
        "accuracy": (h > 0).float().mean().item(),
        "margin": logits.detach().mean().item(),
    }
    return loss.mean(), metrics


def ipo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1):
    """Use length-averaged log-probs (as in the IPO paper / TRL)."""
    h = (pi_c - ref_c) - (pi_r - ref_r)
    return ((h - 1 / (2 * beta)) ** 2).mean(), {"accuracy": (h > 0).float().mean().item()}


def simpo_loss(avg_pi_c, avg_pi_r, beta=2.0, gamma_beta_ratio=0.25):
    """avg_*: length-normalised policy log-probs. No reference model."""
    logits = beta * (avg_pi_c - avg_pi_r - gamma_beta_ratio)
    return -F.logsigmoid(logits).mean(), {"accuracy": (avg_pi_c > avg_pi_r).float().mean().item()}


# %%
# ---- Unit tests ----
B = 8
pi_c, pi_r = torch.randn(B, device=device), torch.randn(B, device=device)

# Policy == reference -> log 2, gradient = -beta / 2 per pair (on chosen), +beta / 2 (on rejected)
pc = pi_c.clone().requires_grad_()
pr = pi_r.clone().requires_grad_()
loss, _ = dpo_loss(pc, pr, pi_c, pi_r, beta=0.1)
assert abs(loss.item() - math.log(2)) < 1e-6
loss.backward()
assert torch.allclose(pc.grad, torch.full_like(pc, -0.1 / 2 / B))
assert torch.allclose(pr.grad, torch.full_like(pr, +0.1 / 2 / B))

# Matches the explicit formula and decreases with the margin
ref_c, ref_r = torch.randn(B, device=device), torch.randn(B, device=device)
loss, m = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.5)
manual = -torch.log(torch.sigmoid(0.5 * ((pi_c - ref_c) - (pi_r - ref_r)))).mean()
assert torch.allclose(loss, manual, atol=1e-6)
l_small, _ = dpo_loss(torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
l_big, _ = dpo_loss(torch.tensor([5.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
assert l_big < l_small

# Label smoothing: loss no longer goes to 0 for huge margins
l_ls, _ = dpo_loss(torch.tensor([100.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]),
                   beta=1.0, label_smoothing=0.1)
assert l_ls > 1.0

# IPO: zero loss exactly at h = 1/(2 beta), and it penalises overshooting
target = 1 / (2 * 0.1)
z = torch.zeros(1)
assert ipo_loss(torch.tensor([target]), z, z, z, beta=0.1)[0].item() == 0
assert ipo_loss(torch.tensor([3 * target]), z, z, z, beta=0.1)[0] > 0

# SimPO ratio form == paper form with gamma = beta * gamma_beta_ratio
paper = -F.logsigmoid(2.0 * (pi_c - pi_r) - 2.0 * 0.25).mean()
assert torch.allclose(simpo_loss(pi_c, pi_r, beta=2.0, gamma_beta_ratio=0.25)[0], paper, atol=1e-6)

# SimPO: length normalisation -> repeating the same per-token log-probs gives the same loss
logits = torch.randn(2, 9, 20, device=device)
ids = torch.randint(0, 20, (2, 9), device=device)
mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1]], device=device)
s = sequence_logps(logits, ids, mask)
a = sequence_logps(logits, ids, mask, average=True)
assert torch.allclose(a, s / mask[:, 1:].sum(-1))
ref_lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
assert torch.allclose(s, (ref_lp * mask[:, 1:]).sum(-1), atol=1e-5)


# %%
# ---- End-to-end demo on a toy preference dataset (given scaffolding) ----
# Prompt: 2 random tokens. Chosen response: 4 EVEN tokens. Rejected: 4 ODD tokens.
V, P, R = 16, 2, 4


class TinyLM(nn.Module):
    def __init__(self, vocab=V, dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids):
        return self.head(self.rnn(self.emb(ids))[0])


def make_pairs(n, g=None):
    prompt = torch.randint(0, V, (n, P), generator=g)
    chosen = torch.randint(0, V // 2, (n, R), generator=g) * 2
    rejected = torch.randint(0, V // 2, (n, R), generator=g) * 2 + 1
    c = torch.cat([prompt, chosen], 1).to(device)
    r = torch.cat([prompt, rejected], 1).to(device)
    mask = torch.cat([torch.zeros(n, P), torch.ones(n, R)], 1).long().to(device)
    return c, r, mask


def batch_logps(model, c, r, mask, average=False):
    """Chosen and rejected in ONE forward pass."""
    ids = torch.cat([c, r], 0)
    lp = sequence_logps(model(ids), ids, torch.cat([mask, mask], 0), average)
    return lp.chunk(2)


def train(method, steps=200, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    policy = TinyLM().to(device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(steps):
        c, r, mask = make_pairs(64)
        if method == "simpo":
            pc, pr = batch_logps(policy, c, r, mask, average=True)
            loss, _ = simpo_loss(pc, pr)
        else:
            avg = method == "ipo"
            pc, pr = batch_logps(policy, c, r, mask, average=avg)
            with torch.no_grad():
                rc, rr = batch_logps(ref, c, r, mask, average=avg)
            loss, _ = dpo_loss(pc, pr, rc, rr, beta=0.1) if method == "dpo" else ipo_loss(pc, pr, rc, rr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return policy, ref


g = torch.Generator().manual_seed(1)
c_val, r_val, m_val = make_pairs(512, g)
for method in ("dpo", "ipo", "simpo"):
    policy, ref = train(method)
    with torch.no_grad():
        pc, pr = batch_logps(policy, c_val, r_val, m_val)
        rc, rr = batch_logps(ref, c_val, r_val, m_val)
        _, metrics = dpo_loss(pc, pr, rc, rr, beta=0.1)
        # how much probability mass the policy now puts on even tokens after the prompt
        probs = policy(c_val[:, :P]).softmax(-1)[:, -1]
        even_mass = probs[:, 0::2].sum(-1).mean().item()
    print(f"{method:6s} val pref-acc={metrics['accuracy']:.3f}  "
          f"chosen_reward={metrics['reward_chosen']:+.3f}  rejected_reward={metrics['reward_rejected']:+.3f}  "
          f"P(even next token)={even_mass:.3f}")
    assert metrics["accuracy"] > 0.95
    assert metrics["reward_chosen"] > metrics["reward_rejected"]
    assert even_mass > 0.8

print("All checks passed")
