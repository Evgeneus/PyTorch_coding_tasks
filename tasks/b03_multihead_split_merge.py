"""
B3 - Multi-head split/merge (reshape and transpose of heads)

Task: split (B, T, C) into heads (B, H, T, D) with C = H * D, and merge back.
Verify a full multi-head attention against nn.MultiheadAttention.

Interview notes:
- Split:  x.view(B, T, H, D).transpose(1, 2)        -> (B, H, T, D)
- Merge:  x.transpose(1, 2).contiguous().view(B, T, C)  (or .reshape)
- WRONG:  x.view(B, H, T, D) - same numel, no error, but mixes tokens across
  heads. Shape-correct, semantically garbage: the classic silent bug.
- .view needs contiguous memory; after transpose use .contiguous() or .reshape.
- Each head works on a different D-sized slice of the channel dimension.
- Fused QKV (rasbt ch03 MHAPyTorchClass, GPT-2 c_attn): one Linear(C, 3C), then
  qkv.view(B, T, 3, H, D).permute(2, 0, 3, 1, 4) -> (3, B, H, T, D); q, k, v = qkv.
"""

# %%
import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def split_heads(x, n_heads):
    B, T, C = x.shape
    return x.view(B, T, n_heads, C // n_heads).transpose(1, 2)


def merge_heads(x):
    B, H, T, D = x.shape
    return x.transpose(1, 2).contiguous().view(B, T, H * D)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, causal=False):
        q = split_heads(self.q_proj(x), self.n_heads)
        k = split_heads(self.k_proj(x), self.n_heads)
        v = split_heads(self.v_proj(x), self.n_heads)
        scores = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5  # (B, H, T, T)
        if causal:
            T = x.size(1)
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
        return self.out_proj(merge_heads(scores.softmax(-1) @ v))


# %%
B, T, C, H = 2, 5, 16, 4
x = torch.randn(B, T, C, device=device)

# 1) split -> merge is the identity
assert torch.equal(merge_heads(split_heads(x, H)), x)

# 2) Head h of token t holds channels [h*D, (h+1)*D) of token t
D = C // H
xs = split_heads(x, H)
assert torch.equal(xs[1, 2, 3], x[1, 3, 2 * D : 3 * D])

# 3) The wrong reshape mixes tokens (no error is raised!)
wrong = x.view(B, H, T, D)
assert not torch.equal(wrong, xs)
print("wrong view, head 0 / pos 1 holds token 0's channels:",
      torch.equal(wrong[0, 0, 1], x[0, 0, D : 2 * D]))

# 4) Attention outputs (B, H, T, D) are contiguous in that layout, so .view right
#    after transpose fails; .contiguous() or .reshape is required
attn_out = xs.contiguous()
try:
    attn_out.transpose(1, 2).view(B, T, C)
    raise AssertionError("expected an error")
except RuntimeError as e:
    print("view after transpose ->", str(e)[:60], "...")
assert torch.equal(attn_out.transpose(1, 2).reshape(B, T, C), x)

# 5) Compare with nn.MultiheadAttention by copying weights
ours = MultiHeadAttention(C, H).to(device)
ref = nn.MultiheadAttention(C, H, batch_first=True).to(device)
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([ours.q_proj.weight, ours.k_proj.weight, ours.v_proj.weight]))
    ref.in_proj_bias.copy_(torch.cat([ours.q_proj.bias, ours.k_proj.bias, ours.v_proj.bias]))
    ref.out_proj.weight.copy_(ours.out_proj.weight)
    ref.out_proj.bias.copy_(ours.out_proj.bias)

out_ref, _ = ref(x, x, x, need_weights=False)
assert torch.allclose(ours(x), out_ref, atol=1e-4)

block_future = torch.ones(T, T, dtype=torch.bool, device=device).triu(1)  # True = block
out_ref_causal, _ = ref(x, x, x, attn_mask=block_future, need_weights=False)
assert torch.allclose(ours(x, causal=True), out_ref_causal, atol=1e-4)

# 6) Fused QKV projection + permute gives the same q, k, v as three projections
qkv_proj = nn.Linear(C, 3 * C).to(device)
with torch.no_grad():
    qkv_proj.weight.copy_(ref.in_proj_weight)
    qkv_proj.bias.copy_(ref.in_proj_bias)
q, k, v = qkv_proj(x).view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
assert torch.allclose(q, split_heads(ours.q_proj(x), H), atol=1e-6)
assert torch.allclose(v, split_heads(ours.v_proj(x), H), atol=1e-6)

print("All checks passed")
