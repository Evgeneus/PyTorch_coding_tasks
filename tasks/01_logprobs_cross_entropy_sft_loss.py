"""
Task 1 - Per-token log-probs, cross-entropy from scratch, masked SFT loss

Parts:
  (a) softmax from scratch (numerically stable).
  (b) token_log_probs(logits, labels): log p(label_t | prefix) via gather.
      Stable log-softmax is implemented inside. Building block of SFT, DPO
      (sum over response), GRPO/PPO (per-token ratios).
  (c) masked SFT loss: shift, mask out prompt + padding, average over the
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


# %%
def softmax(logits, dim=-1):
    """
    for one logit x: e_x / sum(e_x_i)
    B, T, V
    """
    logits = logits.float()
    m = logits.amax(dim=dim, keepdim=True)
    x = logits - m
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


B, T, V = 2, 8, 128
logits = torch.randn(B, T, V)
# test
out_softmax = softmax(logits)
ref_softmax = F.softmax(logits, dim=-1)
torch.allclose(out_softmax, ref_softmax)


# %%
def token_log_probs(logits, labels, dim=-1):
    """
    1) compute softmax
    2) select target probs
    3) apply log
    logits: B, T, V
    labels: B, T
    -> B, T

    log softmax = x - log(sum of e_x_i)
    -> for numerical stability better to implement log softmax inside
    """
    logits = logits.float()
    m = logits.amax(dim=dim, keepdim=True)
    x = logits - m
    exp_x = torch.exp(x)
    log_softmax = x - torch.log(exp_x.sum(dim=dim, keepdim=True))

    res = log_softmax.gather(dim=dim, index=labels.unsqueeze(dim)).squeeze(dim)
    return res


B, T, V = 2, 8, 128
logits = torch.randn(B, T, V)
labels = torch.randint(0, V, (B, T))
res_token_logprobs = token_log_probs(logits, labels)

print(res_token_logprobs)


# %%
def sft_loss(logits, input_ids, loss_mask):
    """
    1) shift logits - remove last token
    2) create labels - remove first id
    3) shift mask - remove the first elem
    4) ce for one token = - log p_target -> compute token_log_probs
    5) apply mask, then average
    """
    inputs = logits[:, :-1]
    labels = input_ids[:, 1:]
    mask = loss_mask[:, 1:]  # B, T-1
    tok_logprobs = token_log_probs(inputs, labels)  # B, T-1
    return -(tok_logprobs * mask).sum() / mask.sum().clamp(min=1)


B, T, V = 2, 8, 128
input_ids = torch.randint(0, V, (B, T))
logits = torch.randn(B, T, V)
loss_mask = torch.ones(B, T)
loss = sft_loss(logits, input_ids, loss_mask)
ref_loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), input_ids[:, 1:].reshape(-1))
torch.allclose(ref_loss, loss)
