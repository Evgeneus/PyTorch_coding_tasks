"""
Task 1 - Per-token log-probs, cross-entropy from scratch, masked SFT loss

Parts:
  (a) log_softmax from scratch (stable, via logsumexp).
  (b) per_token_logprobs(logits, labels): log p(label_t | prefix) via gather.
      This is the building block of SFT, DPO (sum over response), GRPO/PPO
      (per-token ratios).
  (c) cross_entropy(logits, targets, ignore_index) without F.cross_entropy /
      F.log_softmax / F.nll_loss. Check against F.cross_entropy.
  (d) masked SFT loss: shift, mask out prompt + padding, average over the
      supervised tokens only.

Interview notes:
- CE = -log softmax(z)[y] = logsumexp(z) - z_y.
- dCE/dz = softmax(z) - onehot(y)  (check this with autograd).
- Do the log-softmax in fp32 even if logits are bf16; at V = 128k bf16 has
  ~3 significant digits and log-probs get noisy.
- Memory: (B, T, V) log-probs is huge (8 x 4096 x 128k x 4 bytes = 16 GB).
  gather the label log-prob right away; logsumexp(z) - z_y avoids
  materialising the full log-softmax.
- Normalisation choice matters: mean over all supervised tokens in the batch
  (token-level, default) vs mean per sequence then over sequences
  (sequence-level, upweights short answers). Under gradient accumulation,
  normalise by the total number of tokens across micro-batches.
- Perplexity = exp(mean token CE) (rasbt ch05). Uniform guess -> perplexity V.
- rasbt ch05 calc_loss_batch: F.cross_entropy(logits.flatten(0, 1), target.flatten()).
"""

# %%
import torch
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
IGNORE = -100


# %%
def log_softmax(logits, dim=-1):
    m = logits.amax(dim=dim, keepdim=True).detach()  # shift is a constant, any value works
    shifted = logits - m
    return shifted - torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))


def per_token_logprobs(logits, labels):
    """logits (B, T, V), labels (B, T) -> (B, T) log p(labels). Labels must be valid ids."""
    logp = log_softmax(logits.float(), dim=-1)
    return logp.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def per_token_logprobs_lowmem(logits, labels):
    """Same result without materialising the (B, T, V) log-softmax: z_y - logsumexp(z)."""
    logits = logits.float()
    z_y = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return z_y - torch.logsumexp(logits, dim=-1)


def cross_entropy(logits, targets, ignore_index=IGNORE, reduction="mean"):
    """logits (N, V), targets (N,). Mirrors F.cross_entropy for 2-D inputs."""
    valid = targets != ignore_index
    safe_targets = targets.masked_fill(~valid, 0)  # gather needs a valid index
    nll = -log_softmax(logits.float(), dim=-1).gather(-1, safe_targets[:, None]).squeeze(-1)
    nll = nll * valid
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return nll.sum() / valid.sum().clamp(min=1)


def sft_loss(logits, input_ids, loss_mask, normalize="token"):
    """
    logits:    (B, T, V) model outputs for input_ids
    input_ids: (B, T)
    loss_mask: (B, T) 1 where the token at that position should be PREDICTED
               (assistant response tokens), 0 for prompt / padding.
    Position t predicts token t+1, so shift everything by one.
    """
    logits = logits[:, :-1]
    labels = input_ids[:, 1:]
    mask = loss_mask[:, 1:].float()
    logp = per_token_logprobs(logits, labels)  # (B, T-1)
    if normalize == "token":
        return -(logp * mask).sum() / mask.sum().clamp(min=1)
    if normalize == "sequence":
        per_seq = -(logp * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        return per_seq.mean()
    raise ValueError(normalize)


# %%
B, T, V = 3, 7, 11
logits = torch.randn(B, T, V, device=device) * 3
labels = torch.randint(0, V, (B, T), device=device)

# (a) log_softmax
assert torch.allclose(log_softmax(logits), torch.log_softmax(logits, -1), atol=1e-5)

# (b) per-token log-probs, both versions
lp = per_token_logprobs(logits, labels)
ref = torch.log_softmax(logits, -1).gather(-1, labels[..., None]).squeeze(-1)
assert torch.allclose(lp, ref, atol=1e-5)
assert torch.allclose(per_token_logprobs_lowmem(logits, labels), ref, atol=1e-5)
assert (lp <= 0).all()

# (c) cross-entropy vs F.cross_entropy, incl. ignore_index and reductions
flat_logits, flat_targets = logits.reshape(-1, V), labels.reshape(-1).clone()
flat_targets[::3] = IGNORE
for red in ("mean", "sum", "none"):
    ours = cross_entropy(flat_logits, flat_targets, reduction=red)
    theirs = F.cross_entropy(flat_logits, flat_targets, ignore_index=IGNORE, reduction=red)
    assert torch.allclose(ours, theirs, atol=1e-5), red

# Gradient of CE wrt logits = (softmax - onehot) / N
z = torch.randn(5, V, device=device, requires_grad=True)
y = torch.randint(0, V, (5,), device=device)
cross_entropy(z, y).backward()
expected = (torch.softmax(z.detach(), -1) - F.one_hot(y, V).float()) / 5
assert torch.allclose(z.grad, expected, atol=1e-6)

# bf16 logits: computing in fp32 matters
big_logits = torch.randn(4, 32000, device=device) * 10
yb = torch.randint(0, 32000, (4,), device=device)
exact = F.cross_entropy(big_logits.double(), yb)
naive_bf16 = -torch.log_softmax(big_logits.bfloat16(), -1).gather(-1, yb[:, None]).mean()
ours_fp32 = cross_entropy(big_logits.bfloat16(), yb)
print(f"CE exact={exact:.5f}  ours(bf16 in, fp32 math)={ours_fp32:.5f}  bf16 math={naive_bf16.float():.5f}")
assert (ours_fp32 - exact).abs() < (naive_bf16.double() - exact).abs() + 1e-3

# (d) masked SFT loss: prompt of length 3, response, then right padding
input_ids = torch.randint(0, V, (B, T), device=device)
loss_mask = torch.tensor(
    [[0, 0, 0, 1, 1, 1, 1],
     [0, 0, 1, 1, 1, 0, 0],   # padded after position 4
     [0, 0, 0, 0, 1, 1, 0]],
    device=device,
)
loss = sft_loss(logits, input_ids, loss_mask)

# Reference: build labels with -100 and use F.cross_entropy
ref_labels = input_ids.clone()
ref_labels[loss_mask == 0] = IGNORE
ref_loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), ref_labels[:, 1:].reshape(-1), ignore_index=IGNORE)
assert torch.allclose(loss, ref_loss, atol=1e-5)
print(f"masked SFT loss (token-mean)    = {loss:.4f}")
print(f"masked SFT loss (sequence-mean) = {sft_loss(logits, input_ids, loss_mask, 'sequence'):.4f}")

# Changing prompt or pad tokens' targets does not change the loss
ids2 = input_ids.clone()
ids2[0, 1:3] = (ids2[0, 1:3] + 1) % V   # positions 1, 2 are prompt (mask 0)
ids2[1, 5:] = (ids2[1, 5:] + 1) % V     # padding
assert torch.allclose(sft_loss(logits, ids2, loss_mask), loss)

print("All checks passed")
