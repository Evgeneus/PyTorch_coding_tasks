"""
Task 9 - GRPO loss (+ DAPO and Dr. GRPO variants)

GRPO (DeepSeekMath): for each prompt sample a GROUP of G completions, score
them, and use the group as the baseline (no value network):
    A_i = (r_i - mean(r)) / (std(r) + eps)        same A for every token of completion i
    ratio_t = pi_theta(o_t | ...) / pi_old(o_t | ...)
    L_pg = -min(ratio_t * A, clip(ratio_t, 1 - eps, 1 + eps) * A)     (PPO clip)
    L_kl = beta * KL_k3(pi_theta || pi_ref),  k3 = expm1(ref - logp) - (ref - logp)
    loss = mean over sequences of (mean over tokens of (L_pg + L_kl))

Reference: natolambert/rlhf-book code/policy_gradients (loss.py, utils.py).
Same structure: masked_mean, clip_eps_lo / clip_eps_hi, approx_kl3 via expm1.

DAPO (ByteDance, 2025):
  - clip-higher: eps_low = 0.2, eps_high = 0.28 (lets low-prob tokens grow; fights entropy collapse)
  - token-level loss: sum over ALL tokens in the batch / total tokens (long
    sequences are not down-weighted)
  - dynamic sampling: drop groups whose rewards are all equal (A = 0, no signal)
  - overlong reward shaping: soft penalty near the max length; no KL term
Dr. GRPO ("Understanding R1-Zero-like training", 2025):
  - no std normalisation (it up-weights too-easy / too-hard prompts)
  - no per-sequence length normalisation: divide by a CONSTANT (e.g. G * max_len)
    -> removes the bias where long wrong answers are penalised less per token

Interview notes:
- logp / old_logp / ref_logp are per-token log-probs of the SAMPLED tokens,
  shape (N, T) with N = B * G, plus a completion mask (N, T).
- old_logp comes from the rollout policy (detached). With one update per
  rollout batch ratio == 1 and clipping is inactive; clipping matters for
  multiple PPO epochs / off-policy minibatches.
- k3 is an unbiased, always non-negative per-sample estimator of KL(pi || ref).
  Write it with expm1: exp(x) - 1 - x cancels catastrophically for |x| << 1
  (float32 returns 0 or even negative values).
- Where the KL goes: GRPO adds it to the LOSS per token. PPO / RLOO / REINFORCE
  subtract beta * KL from the REWARD before computing advantages.
- RLOO advantage: A_i = r_i - mean_{j != i} r_j = G / (G - 1) * (r_i - mean(r)).
- rlhf-book's Dr. GRPO only drops the std (keeps per-sequence mean); the paper
  also replaces 1/|o_i| with a constant, which is what "constant" does here.
- Sequence-level relatives (one line each on top of this code):
    GSPO:  ratio = exp(masked_mean(logp - old_logp, dim=-1)), clip on that
    CISPO: loss = -clamp(ratio, max=1 + eps_hi).detach() * A * logp  (never drops tokens)
"""

# %%
import copy

import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def group_advantages(rewards, normalize_std=True, eps=1e-8):
    """rewards (B, G) -> advantages (B, G)."""
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    if normalize_std:
        return centered / (rewards.std(dim=1, keepdim=True) + eps)
    return centered


def rloo_advantages(rewards):
    """Leave-one-out baseline. rewards (B, G) -> advantages (B, G)."""
    G = rewards.size(1)
    return G / (G - 1) * (rewards - rewards.mean(dim=1, keepdim=True))


def masked_mean(x, mask, dim=None, eps=1e-8):
    return (x * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(eps)


def kl_k3(logp, ref_logp):
    """Per-token k3 estimator of KL(pi || ref) for tokens sampled from pi."""
    log_ratio = ref_logp - logp
    return torch.expm1(log_ratio) - log_ratio


def grpo_loss(logp, old_logp, advantages, mask, ref_logp=None, beta=0.0,
              clip_eps_lo=0.2, clip_eps_hi=0.2, aggregation="seq_mean", max_len=None):
    """
    logp, old_logp, ref_logp, mask: (N, T); advantages: (N,).
    aggregation:
      "seq_mean"   GRPO:      mean_i [ sum_t l_it / |o_i| ]
      "token_mean" DAPO:      sum_it l_it / sum_i |o_i|
      "constant"   Dr. GRPO:  sum_it l_it / (N * max_len)
    """
    mask = mask.float()
    ratio = torch.exp(logp - old_logp)
    adv = advantages[:, None]
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip_eps_lo, 1 + clip_eps_hi) * adv
    per_token = -torch.min(unclipped, clipped)
    if ref_logp is not None and beta > 0:
        per_token = per_token + beta * kl_k3(logp, ref_logp)

    if aggregation == "seq_mean":
        loss = masked_mean(per_token, mask, dim=-1).mean()
    elif aggregation == "token_mean":
        loss = masked_mean(per_token, mask)
    elif aggregation == "constant":
        loss = (per_token * mask).sum() / (mask.size(0) * (max_len or mask.size(1)))
    else:
        raise ValueError(aggregation)

    with torch.no_grad():
        is_clipped = ((ratio < 1 - clip_eps_lo) & (adv < 0)) | ((ratio > 1 + clip_eps_hi) & (adv > 0))
        stats = {"clip_frac": masked_mean(is_clipped.float(), mask).item()}
    return loss, stats


VARIANTS = {
    "grpo":    dict(normalize_std=True,  aggregation="seq_mean",   clip_eps_lo=0.2, clip_eps_hi=0.2,  beta=0.04),
    "dapo":    dict(normalize_std=True,  aggregation="token_mean", clip_eps_lo=0.2, clip_eps_hi=0.28, beta=0.0),
    "dr_grpo": dict(normalize_std=False, aggregation="constant",   clip_eps_lo=0.2, clip_eps_hi=0.2,  beta=0.0),
}


def dynamic_sampling_filter(rewards):
    """DAPO: keep only groups with non-zero reward variance. rewards (B, G) -> bool (B,)."""
    return rewards.std(dim=1) > 0


def overlong_penalty(lengths, max_len, cache_len):
    """DAPO soft overlong punishment: 0 up to max_len - cache_len, then linear down to -1 at max_len."""
    start = max_len - cache_len
    return -((lengths - start).clamp(min=0) / cache_len).clamp(max=1.0)


# %%
# ---- Unit tests ----
r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.2, 0.4, 0.6]], device=device)
a = group_advantages(r)
assert torch.allclose(a.mean(1), torch.zeros(3, device=device), atol=1e-6)
assert torch.all(a[1] == 0)                                   # no signal from a uniform group
assert torch.allclose(a[0].std(), torch.tensor(1.0, device=device), atol=1e-3)
assert dynamic_sampling_filter(r).tolist() == [True, False, True]
assert torch.allclose(group_advantages(r, normalize_std=False)[2], torch.tensor([-0.3, -0.1, 0.1, 0.3], device=device))
loo = torch.stack([r[:, i] - torch.cat([r[:, :i], r[:, i + 1:]], 1).mean(1) for i in range(4)], 1)
assert torch.allclose(rloo_advantages(r), loo, atol=1e-6)

# On-policy (ratio == 1): gradient wrt logp is -A * mask / normalizer
N, T = 4, 5
mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]], device=device)
adv = torch.tensor([1.0, -1.0, 0.5, 2.0], device=device)
old = torch.randn(N, T, device=device)
logp = old.clone().requires_grad_()
loss, _ = grpo_loss(logp, old, adv, mask, aggregation="token_mean")
loss.backward()
assert torch.allclose(logp.grad, -adv[:, None] * mask / mask.sum(), atol=1e-6)

# Clipping: no gradient once the ratio has moved past the trust region in the advantage's direction
def grad_at(ratio_value, adv_value, clip_eps_lo=0.2, clip_eps_hi=0.28):
    lp = torch.tensor([[torch.log(torch.tensor(ratio_value)).item()]], device=device, requires_grad=True)
    l, _ = grpo_loss(lp, torch.zeros(1, 1, device=device), torch.tensor([adv_value], device=device),
                     torch.ones(1, 1, device=device), clip_eps_lo=clip_eps_lo, clip_eps_hi=clip_eps_hi)
    l.backward()
    return lp.grad.item()

assert grad_at(1.25, +1.0) != 0          # inside clip-higher range (1.28) -> still learning
assert grad_at(1.30, +1.0) == 0          # A > 0, ratio > 1 + eps_high -> clipped
assert grad_at(0.70, -1.0) == 0          # A < 0, ratio < 1 - eps_low  -> clipped
assert grad_at(0.70, +1.0) != 0          # A > 0 but ratio dropped: pessimistic bound keeps the gradient
assert grad_at(1.30, -1.0) != 0          # A < 0 but ratio grew: keep pushing it down

# Length bias: two WRONG answers (A = -1), short (2 tokens) and long (10 tokens)
mask_lb = torch.zeros(2, 10, device=device)
mask_lb[0, :2] = 1
mask_lb[1, :10] = 1
adv_lb = torch.tensor([-1.0, -1.0], device=device)
for agg in ("seq_mean", "token_mean", "constant"):
    lp = torch.zeros(2, 10, device=device, requires_grad=True)
    loss, _ = grpo_loss(lp, lp.detach(), adv_lb, mask_lb, aggregation=agg)
    loss.backward()
    per_token_push = lp.grad[0, 0].item(), lp.grad[1, 0].item()
    print(f"{agg:10s} per-token gradient: short={per_token_push[0]:.3f} long={per_token_push[1]:.3f}")
    if agg == "seq_mean":
        assert abs(per_token_push[0]) > abs(per_token_push[1])   # long wrong answers penalised less
    else:
        assert abs(per_token_push[0] - per_token_push[1]) < 1e-7

# k3 KL: zero at ref, >= 0, and unbiased for KL(pi || ref) under samples from pi
p = torch.tensor([0.5, 0.3, 0.2], device=device)
q = torch.tensor([0.2, 0.3, 0.5], device=device)
samples = torch.multinomial(p, 200_000, replacement=True)
est = kl_k3(p.log()[samples], q.log()[samples]).mean()
exact = (p * (p.log() - q.log())).sum()
assert torch.allclose(est, exact, atol=0.01), (est, exact)
assert (kl_k3(p.log()[samples], q.log()[samples]) >= 0).all()
assert kl_k3(p.log(), p.log()).abs().max() == 0

# expm1 keeps k3 ~ x^2 / 2 accurate for tiny log-ratios (fp32); the naive form does not
x = torch.tensor([1e-4, -1e-4, 3e-4, 1e-5])
naive = torch.exp(x) - x - 1
stable = kl_k3(torch.zeros_like(x), x)
assert torch.allclose(stable, x**2 / 2, rtol=1e-3)
assert not torch.allclose(naive, x**2 / 2, rtol=1e-1)
print(f"k3 at log-ratio 1e-4: naive={naive[0].item():.3e} stable={stable[0].item():.3e} exact~{5e-9:.3e}")

# Overlong shaping
lens = torch.tensor([100, 800, 900, 1000, 1200], device=device)
assert overlong_penalty(lens, 1024, 256).tolist() == [0.0, -0.125, -0.515625, -0.90625, -1.0]


# %%
# ---- End-to-end demo: GRPO on a toy sequence task ----
# Prompt: one token p in [1, V). Desired completion: p, p+1, p+2, ... (mod V), length L.
# Reward: fraction of completion tokens that are correct.
V, L, G, B = 10, 6, 8, 16


class GRUPolicy(nn.Module):
    def __init__(self, vocab=V, dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.rnn = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids, h=None):
        out, h = self.rnn(self.emb(ids), h)
        return self.head(out), h


@torch.no_grad()
def rollout(policy, prompts):
    ids, h, toks = prompts[:, None], None, []
    for _ in range(L):
        logits, h = policy(ids, h)
        ids = torch.multinomial(logits[:, -1].softmax(-1), 1)
        toks.append(ids)
    return torch.cat(toks, 1)                                    # (N, L)


def sequence_logprobs(policy, prompts, completions):
    inp = torch.cat([prompts[:, None], completions[:, :-1]], 1)
    logits, _ = policy(inp)
    return torch.log_softmax(logits.float(), -1).gather(-1, completions[..., None]).squeeze(-1)


def reward(prompts, completions):
    target = (prompts[:, None] + torch.arange(L, device=device)) % V
    return (completions == target).float().mean(-1)


def train_grpo(variant, steps=150, ppo_epochs=2, lr=3e-3, seed=0):
    cfg = VARIANTS[variant]
    torch.manual_seed(seed)
    policy = GRUPolicy().to(device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    curve = []
    for step in range(steps):
        prompts = torch.randint(1, V, (B,), device=device).repeat_interleave(G)     # (B*G,)
        comps = rollout(policy, prompts)
        rew = reward(prompts, comps).view(B, G)
        curve.append(rew.mean().item())
        keep = dynamic_sampling_filter(rew) if variant == "dapo" else torch.ones(B, dtype=torch.bool, device=device)
        if keep.sum() == 0:
            continue
        adv = group_advantages(rew, cfg["normalize_std"])[keep].flatten()
        sel = keep.repeat_interleave(G)
        prompts, comps = prompts[sel], comps[sel]
        mask = torch.ones_like(comps)
        with torch.no_grad():
            old_logp = sequence_logprobs(policy, prompts, comps)
            ref_logp = sequence_logprobs(ref, prompts, comps)
        for _ in range(ppo_epochs):
            logp = sequence_logprobs(policy, prompts, comps)
            loss, stats = grpo_loss(logp, old_logp, adv, mask, ref_logp=ref_logp, beta=cfg["beta"],
                                    clip_eps_lo=cfg["clip_eps_lo"], clip_eps_hi=cfg["clip_eps_hi"],
                                    aggregation=cfg["aggregation"], max_len=L)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return curve


for variant in VARIANTS:
    curve = train_grpo(variant)
    start, end = sum(curve[:5]) / 5, sum(curve[-5:]) / 5
    print(f"{variant:8s} mean reward: first 5 steps {start:.3f} -> last 5 steps {end:.3f}")
    assert end > 0.6 and end > start + 0.4, (variant, start, end)

print("All checks passed")
