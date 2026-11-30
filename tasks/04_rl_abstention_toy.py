"""
Task 4 - Toy RL loop: teach a policy when to abstain

Setup (a contextual bandit that mimics the LLM situation):
- Each question has a hidden probability p that the (frozen) base model's
  answer is correct. The policy sees a calibrated confidence feature for the
  question (here: p itself; in an LLM: e.g. the answer's mean token log-prob,
  or agreement across samples).
- Actions: ANSWER or ABSTAIN ("I don't know").
- If it answers, the answer is correct with probability p.

Reward schemes:
  accuracy-only:   correct +1, wrong 0,       abstain 0
  penalise wrong:  correct +1, wrong -lambda, abstain 0

Expected reward of answering = p - lambda (1 - p); abstaining = 0.
  -> accuracy-only (lambda = 0): answering always wins, so the policy learns to
     ALWAYS GUESS. This is why accuracy-only benchmarks / RL rewards push
     models to hallucinate instead of saying "I don't know".
  -> with a penalty: answer iff p > lambda / (1 + lambda).
     lambda = 1 -> threshold 0.5, lambda = 3 -> threshold 0.75.

Algorithm: REINFORCE with a batch-mean baseline
    loss = -mean( (r - mean(r)) * log pi(a | x) )
(GRPO uses the same idea with a per-prompt group baseline, see task 9.)
Same loss as rlhf-book code/policy_gradients/loss.py ReinforceLoss:
    -masked_mean(log_probs * advantages)
"""

# %%
import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
ANSWER, ABSTAIN = 0, 1


# %%
# ---- Given: policy network and question sampler ----
class AbstentionPolicy(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def forward(self, confidence):
        x = (confidence[:, None] - 0.5) * 4  # roughly standardise the input
        return self.net(x)  # logits over {ANSWER, ABSTAIN}


def sample_questions(n):
    return torch.rand(n, device=device)  # hidden p_correct per question


# ---- Solution ----
def reward_fn(action, correct, wrong_penalty):
    r_answer = torch.where(correct, 1.0, -wrong_penalty)
    return torch.where(action == ANSWER, r_answer, torch.zeros_like(r_answer))


def train(wrong_penalty, steps=1500, batch=512, lr=3e-2, seed=0):
    torch.manual_seed(seed)
    policy = AbstentionPolicy().to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for step in range(steps):
        p = sample_questions(batch)
        dist = torch.distributions.Categorical(logits=policy(p))
        action = dist.sample()
        correct = torch.rand(batch, device=device) < p            # environment
        r = reward_fn(action, correct, wrong_penalty)
        advantage = r - r.mean()
        loss = -(advantage * dist.log_prob(action)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return policy


@torch.no_grad()
def evaluate(policy, wrong_penalty, n=20_000):
    p = sample_questions(n)
    action = torch.distributions.Categorical(logits=policy(p)).sample()
    correct = torch.rand(n, device=device) < p
    answered = action == ANSWER
    r = reward_fn(action, correct, wrong_penalty)
    return {
        "answer_rate": answered.float().mean().item(),
        "accuracy_when_answering": (correct & answered).sum().item() / max(answered.sum().item(), 1),
        "hallucination_rate": (~correct & answered).float().mean().item(),  # wrong answers / all questions
        "mean_reward": r.mean().item(),
    }


@torch.no_grad()
def answer_prob(policy, p_values):
    return policy(p_values).softmax(-1)[:, ANSWER]


# %%
grid = torch.linspace(0.05, 0.95, 19, device=device)
results = {}
for name, lam in [("accuracy-only", 0.0), ("penalty lambda=1", 1.0), ("penalty lambda=3", 3.0)]:
    policy = train(lam)
    stats = evaluate(policy, lam)
    probs = answer_prob(policy, grid)
    learned = grid[probs > 0.5]
    thr = learned.min().item() if len(learned) else float("nan")
    results[name] = (lam, policy, probs)
    print(f"\n== {name}  (theory: answer iff p > {lam / (1 + lam):.2f})")
    print("   " + "  ".join(f"{k}={v:.3f}" for k, v in stats.items()))
    print(f"   learned threshold ~ {thr:.2f}")
    print("   P(answer | p):", " ".join(f"{v:.2f}" for v in probs.tolist()))


# %%
# Checks
_, pol_acc, probs_acc = results["accuracy-only"]
assert probs_acc.min() > 0.9, "accuracy-only reward should make the policy always answer"

for name in ("penalty lambda=1", "penalty lambda=3"):
    lam, pol, probs = results[name]
    thr = lam / (1 + lam)
    far_below = grid < thr - 0.15
    far_above = grid > thr + 0.15
    assert (probs[far_below] < 0.1).all(), (name, probs)
    assert (probs[far_above] > 0.9).all(), (name, probs)

# Abstention trades coverage for far fewer hallucinations
acc_stats = evaluate(pol_acc, 1.0)
pen_stats = evaluate(results["penalty lambda=1"][1], 1.0)
print(f"\nhallucination rate: accuracy-only policy {acc_stats['hallucination_rate']:.3f} "
      f"vs penalised policy {pen_stats['hallucination_rate']:.3f}")
assert pen_stats["hallucination_rate"] < 0.5 * acc_stats["hallucination_rate"]
assert pen_stats["mean_reward"] > acc_stats["mean_reward"]   # under the penalised metric

print("All checks passed")
