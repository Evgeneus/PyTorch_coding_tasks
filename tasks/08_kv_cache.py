"""
Task 8 - KV cache: full pass vs incremental decode

Cache past K and V so each decode step only projects the newest token.
Prefill (or a full forward) runs the whole sequence once; decode appends
one token at a time. torch.cat is simple but copies the prefix each step;
production caches often write into preallocated slots instead.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F


# %%
# ---- Solution ----
class KVCache:
    def __init__(self):
        self.k = None
        self.v = None

    def update(self, k_new, v_new):
        """Append new keys/values. Shapes: [B, H, T_new, D]."""
        if self.k is None:
            self.k = k_new
            self.v = v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        return self.k, self.v

    def reset(self):
        self.k = None
        self.v = None


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        """x: [B, T, d_model]. Pass a cache to prefill it or decode one token at a time."""
        B, T, _ = x.shape  # x: [B, T, d_model]

        # [B, T, d_model] -> [B, T, 3 * d_model] -> three [B, T, d_model]
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        # [B, T, d_model] -> [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            if T > 1 and cache.k is not None and cache.k.size(2) > 0:
                raise ValueError("Pass one token at a time after the cache is populated")
            # [B, num_heads, P+T, head_dim] (P = past length)
            k, v = cache.update(k, v)

        # A single query can see all keys because none are in the future.
        # Multi-token prefill / full pass: causal mask over the current sequence.
        # q: [B, num_heads, T, head_dim], k/v: [B, num_heads, S, head_dim]
        # -> out: [B, num_heads, T, head_dim] (S = P+T if cached else T)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=T > 1,
        )

        # [B, num_heads, T, head_dim] -> [B, T, d_model]
        out = out.transpose(1, 2).reshape(B, T, self.d_model)
        return self.out_proj(out)  # [B, T, d_model]



# %%
# ---- Check: full attention vs cached decoding ----
def test_kv_cache():
    torch.manual_seed(42)

    B, T, C, H = 2, 8, 64, 4
    attn = MultiHeadAttention(d_model=C, num_heads=H, dropout=0.0).eval()
    x = torch.randn(B, T, C)

    with torch.no_grad():
        out_full = attn(x)

        cache = KVCache()
        outputs = []
        for t in range(T):
            out_t = attn(x[:, t : t + 1, :], cache=cache)
            outputs.append(out_t)
        out_cached = torch.cat(outputs, dim=1)

    assert out_full.shape == out_cached.shape == (B, T, C)
    assert torch.allclose(out_full, out_cached, atol=1e-5)
    print("Full vs cached match; max abs diff:", (out_full - out_cached).abs().max().item())


if __name__ == "__main__":
    test_kv_cache()
