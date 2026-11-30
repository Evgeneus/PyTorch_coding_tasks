"""
Task 6 - Rotary Position Embeddings (RoPE)

Idea: rotate each 2-D pair of q / k features by an angle proportional to the
token position m:  theta_i = base^(-2i / D),  angle = m * theta_i.
Then <R_m q, R_n k> = <q, R_{n-m} k>: attention scores depend only on the
relative offset n - m. Applied to q and k only (not v), per head, after the
projections, before the dot product.

Structure follows rasbt/LLMs-from-scratch (Llama 3 / Qwen 3 code):
  compute_rope_params(head_dim, theta_base, context_length) -> cos, sin  (ctx, D)
  apply_rope(x, cos, sin, offset)  with x (B, H, T, D)
cos / sin are precomputed once and stored as non-persistent buffers on the model.

Two layouts (an easy-to-get-subtly-wrong detail):
  - split-halves / "rotate_half" (HF, rasbt):  pairs (x_i, x_{i + D/2})
  - interleaved (original paper, Meta repo):    pairs (x0, x1), (x2, x3), ...
Same maths, different pairing of dims: they match up to a fixed permutation of
head dims (HF permutes q/k weights when converting Meta checkpoints). Mixing
them up silently breaks a pretrained model.

Interview notes:
- Compute cos / sin in fp32; cast the result back to x.dtype.
- KV cache: decode step t must use positions offset .. offset + T - 1
  (offset = number of cached tokens), not 0.
- Left padding: use per-row position_ids = cumsum(attention_mask) - 1 and
  gather cos / sin rows with them instead of slicing.
- base = 10_000 originally; Llama 3 uses 500_000 plus frequency scaling for
  long context (NTK / YaRN style).
- RoPE preserves vector norms (pure rotation).
"""

# %%
import torch

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
def compute_rope_params(head_dim, theta_base=10_000, context_length=4096):
    assert head_dim % 2 == 0, "head_dim must be even"
    inv_freq = 1.0 / theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim)   # (D/2,)
    positions = torch.arange(context_length).float()
    angles = positions[:, None] * inv_freq[None, :]                                    # (ctx, D/2)
    angles = torch.cat([angles, angles], dim=1)                                        # (ctx, D)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin, offset=0):
    """x: (B, H, T, D). Split-halves layout."""
    _, _, seq_len, head_dim = x.shape
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
    cos = cos[offset : offset + seq_len][None, None]                                   # (1, 1, T, D)
    sin = sin[offset : offset + seq_len][None, None]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


# Bonus: interleaved layout with the same cos / sin tables (first half holds the unique angles)
def apply_rope_interleaved(x, cos, sin, offset=0):
    _, _, seq_len, head_dim = x.shape
    cos = cos[offset : offset + seq_len, : head_dim // 2]
    sin = sin[offset : offset + seq_len, : head_dim // 2]
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)
    return out.flatten(-2).to(x.dtype)


# %%
# ---- Checks ----
B, H, T, D = 2, 3, 16, 8
cos, sin = compute_rope_params(D, context_length=4096)
cos, sin = cos.to(device), sin.to(device)
q = torch.randn(B, H, T, D, device=device)
k = torch.randn(B, H, T, D, device=device)

for rope in (apply_rope, apply_rope_interleaved):
    # Norm preserved, position 0 is the identity
    assert torch.allclose(rope(q, cos, sin).norm(dim=-1), q.norm(dim=-1), atol=1e-4)
    assert torch.allclose(rope(q, cos, sin)[..., 0, :], q[..., 0, :], atol=1e-6)

    # Relative property: score(m, n) depends only on n - m (Toeplitz score matrix)
    qv, kv = torch.randn(D, device=device), torch.randn(D, device=device)
    S = rope(qv.expand(1, 1, T, D), cos, sin)[0, 0] @ rope(kv.expand(1, 1, T, D), cos, sin)[0, 0].T
    for diag_offset in range(-3, 4):
        d = torch.diagonal(S, offset=diag_offset)
        assert torch.allclose(d, d[0].expand_as(d), atol=1e-4), diag_offset

    # Shifting all positions leaves q.k scores unchanged
    s0 = rope(q, cos, sin) @ rope(k, cos, sin).transpose(-2, -1)
    s1 = rope(q, cos, sin, offset=100) @ rope(k, cos, sin, offset=100).transpose(-2, -1)
    assert torch.allclose(s0, s1, atol=1e-3)

    # KV-cache style: rotating token t alone with offset=t == slice of the full rotation
    full = rope(q, cos, sin)
    step = torch.cat([rope(q[:, :, t : t + 1], cos, sin, offset=t) for t in range(T)], dim=2)
    assert torch.allclose(full, step, atol=1e-6)

# Layouts are equivalent up to a fixed permutation of head dims ...
to_halves = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)]).to(device)    # [0,2,4,6,1,3,5,7]
assert torch.allclose(apply_rope(q[..., to_halves], cos, sin),
                      apply_rope_interleaved(q, cos, sin)[..., to_halves], atol=1e-5)
# ... but NOT interchangeable on the same weights
assert not torch.allclose(apply_rope(q, cos, sin), apply_rope_interleaved(q, cos, sin), atol=1e-3)

# bf16 input: tables stay fp32, output is cast back
out = apply_rope(q.bfloat16(), cos, sin, offset=4000)
assert out.dtype == torch.bfloat16
assert torch.allclose(out.float(), apply_rope(q.bfloat16().float(), cos, sin, offset=4000), atol=2e-2)

print("inverse frequencies:", (1.0 / 10_000 ** (torch.arange(0, D, 2).float() / D)).tolist())
print("All checks passed")
