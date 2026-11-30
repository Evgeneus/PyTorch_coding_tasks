"""
B2 - Causal mask + padding mask, combined

Task: build the attention mask for a batch with padding and use it in
attention. Verify against F.scaled_dot_product_attention (SDPA).

Interview notes:
- Causal: query i may attend to key j only if j <= i  -> lower-triangular.
- Padding: no query may attend to a padded key -> mask over the KEY axis.
- Combined boolean mask (True = may attend): causal[None, None] & key_ok[:, None, None, :]
  with shape (B, 1, T, T), broadcast over heads.
- Additive form: 0 where allowed, -inf (or finfo.min) where blocked, added to scores.
- Conventions differ! SDPA bool mask: True = attend.
  nn.MultiheadAttention attn_mask / key_padding_mask: True = BLOCK.
- SDPA: `is_causal=True` and `attn_mask` cannot both be passed; with padding,
  build the combined mask yourself.
- Rows that are fully masked (e.g. a left-pad query whose only visible key is a
  pad) give softmax over all -inf = NaN. Use finfo.min instead of -inf, or
  zero those rows; their outputs are ignored anyway.
- rasbt ch03 stores the causal mask as a buffer: triu(ones(ctx, ctx), 1)
  (True = BLOCK), sliced to [:T, :T] and applied with masked_fill_(-inf).
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def causal_mask(T, device=None):
    """(T, T) bool, True = may attend."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))


def combined_mask(attention_mask):
    """attention_mask (B, T) with 1 = real token -> (B, 1, T, T) bool, True = may attend."""
    B, T = attention_mask.shape
    key_ok = attention_mask.bool()[:, None, None, :]  # (B, 1, 1, T)
    return causal_mask(T, attention_mask.device)[None, None] & key_ok


def to_additive(bool_mask, dtype):
    """True -> 0, False -> most negative finite value (avoids NaN on fully masked rows)."""
    return torch.zeros(bool_mask.shape, dtype=dtype, device=bool_mask.device).masked_fill(
        ~bool_mask, torch.finfo(dtype).min
    )


def attention(q, k, v, bool_mask):
    """q, k, v: (B, H, T, D)."""
    scores = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5
    scores = scores + to_additive(bool_mask, scores.dtype)
    return scores.softmax(dim=-1) @ v


# %%
B, H, T, D = 2, 4, 6, 8
q, k, v = (torch.randn(B, H, T, D, device=device) for _ in range(3))

# 1) No padding: our causal mask == SDPA is_causal=True
no_pad = torch.ones(B, T, dtype=torch.long, device=device)
ours = attention(q, k, v, combined_mask(no_pad))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert torch.allclose(ours, ref, atol=1e-4), (ours - ref).abs().max()

# 2) Right padding: sample 1 has 2 pad tokens at the end
right_pad = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], device=device)
m = combined_mask(right_pad)
print("combined mask for sample 1 (True = attend):\n", m[1, 0].int())
ours = attention(q, k, v, m)
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
valid = right_pad.bool()[:, None, :, None]  # compare only real query rows
assert torch.allclose(ours * valid, ref * valid, atol=1e-4)

# 3) Left padding: first query rows of sample 1 see ONLY pad keys -> fully masked
left_pad = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], device=device)
m = combined_mask(left_pad)
naive_scores = (q @ k.transpose(-2, -1)).masked_fill(~m, float("-inf"))
print("NaN rows with -inf masking:", naive_scores.softmax(-1).isnan().any().item())
ours = attention(q, k, v, m)  # finfo.min -> no NaN
assert not ours.isnan().any()
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=to_additive(m, q.dtype))
valid = left_pad.bool()[:, None, :, None]
assert torch.allclose(ours * valid, ref * valid, atol=1e-4)

# 4) Padding keys really get zero weight
probs = (q @ k.transpose(-2, -1) / D**0.5 + to_additive(m, q.dtype)).softmax(-1)
assert probs[1, :, 2:, :2].abs().max() < 1e-6  # real queries never look at pad keys
assert torch.triu(probs[0], diagonal=1).abs().max() < 1e-6  # no future leakage

# 5) nn.MultiheadAttention uses the OPPOSITE convention (True = block)
mha = nn.MultiheadAttention(embed_dim=H * D, num_heads=H, batch_first=True).to(device)
x = torch.randn(B, T, H * D, device=device)
out_mha, _ = mha(
    x, x, x,
    attn_mask=~causal_mask(T, device),          # True = block future
    key_padding_mask=~right_pad.bool(),         # True = block pad
    need_weights=False,
)
# Re-implement with our mask and MHA's weights
Wq, Wk, Wv = mha.in_proj_weight.chunk(3)
bq, bk, bv = mha.in_proj_bias.chunk(3)
split = lambda t: t.view(B, T, H, D).transpose(1, 2)
qq, kk, vv = split(x @ Wq.T + bq), split(x @ Wk.T + bk), split(x @ Wv.T + bv)
o = attention(qq, kk, vv, combined_mask(right_pad)).transpose(1, 2).reshape(B, T, H * D)
out_ours = mha.out_proj(o)
valid = right_pad.bool()[:, :, None]
assert torch.allclose(out_mha * valid, out_ours * valid, atol=1e-4)

print("All checks passed")
