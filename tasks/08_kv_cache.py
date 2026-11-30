"""
Task 8 - KV cache: prefill + incremental decode

Without a cache, generating n tokens re-runs the full prefix every step
(O(n^2) token-forwards). With a cache we keep each layer's K and V:
  prefill: run the whole prompt once, store K, V of shape (B, H, T_prompt, D)
  decode:  feed ONLY the new token (B, 1), compute its q, k, v, append k, v to
           the cache, attend q over all cached keys.

Structure follows rasbt/LLMs-from-scratch (pkg kv_cache/gpt2.py): GPT-2 style
model, cache as a list of (k, v) per layer concatenated with torch.cat, skip
the forward pass after the last generated token. Here the cache is passed in
and returned (like HF past_key_values) instead of stored on the module, so the
past length is read from the cache rather than a mutable current_pos counter.

If you are handed a working GPT, adding the cache is four changes:
  1. attention: cat past (k, v) before attending and return the new (k, v)
  2. attention: causal mask rows [-num_tokens:] of the (S, S) mask
  3. model: positions start at past_len; thread the per-layer cache through
  4. generate: prefill once, then feed only the newest token

Details interviewers probe:
- Positions: new tokens use positions past_len .. past_len + T - 1 (for RoPE:
  apply_rope(..., offset=past_len), see task 6).
- Causal mask with a cache: queries are the LAST T of S = past_len + T
  positions -> take the last T rows of the (S, S) mask:
      torch.triu(ones(S, S), diagonal=1)[-T:, :]
  For a single decode token that row is all False (it sees everything cached).
- Guard against exceeding context_length (learned position table).
- Memory: 2 (K, V) * n_layers * B * S * n_kv_heads * head_dim * bytes.
  Llama-2-7B, 4k context, bf16: 2 * 32 * 4096 * 32 * 128 * 2 B = 2 GB per sequence.
  GQA / MQA shrink n_kv_heads; paged attention (vLLM) avoids fragmentation;
  production caches are preallocated (static shapes, CUDA graphs).
- Batched prompts of different lengths: left padding + position_ids from
  cumsum(attention_mask) - 1 + key padding mask (extension, not shown).
"""

# %%
import time

import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        b, num_tokens, _ = x.shape
        split = lambda t: t.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries, keys, values = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))

        if cache is not None:
            keys = torch.cat([cache[0], keys], dim=2)
            values = torch.cat([cache[1], values], dim=2)
        new_cache = (keys, values)

        seq_len = keys.size(2)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
        causal_mask = causal_mask[-num_tokens:, :]                         # rows of the new queries

        attn_scores = (queries @ keys.transpose(2, 3)).masked_fill(causal_mask, -torch.inf)
        attn_weights = self.dropout(torch.softmax(attn_scores / self.head_dim**0.5, dim=-1))
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context), new_cache


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(cfg["emb_dim"], cfg["emb_dim"], cfg["n_heads"], cfg["drop_rate"])
        self.ff = nn.Sequential(nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), nn.GELU(approximate="tanh"),
                                nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]))
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, cache=None):
        a, new_cache = self.att(self.norm1(x), cache)
        x = x + self.drop_shortcut(a)
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x, new_cache


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg["n_layers"]))
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, cache=None):
        """cache: None or list of (k, v) per layer. Returns logits and the updated cache."""
        _, seq_len = in_idx.shape
        start_pos = 0 if cache is None else cache[0][0].size(2)
        if start_pos + seq_len > self.cfg["context_length"]:
            raise ValueError(f"sequence length {start_pos + seq_len} exceeds context_length")
        pos = torch.arange(start_pos, start_pos + seq_len, device=in_idx.device)
        x = self.drop_emb(self.tok_emb(in_idx) + self.pos_emb(pos))
        new_cache = []
        for i, block in enumerate(self.trf_blocks):
            x, layer_cache = block(x, None if cache is None else cache[i])
            new_cache.append(layer_cache)
        return self.out_head(self.final_norm(x)), new_cache


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens):
    model.eval()
    logits, cache = model(idx)                                             # prefill
    for step in range(max_new_tokens):
        next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)              # (B, 1)
        idx = torch.cat([idx, next_idx], dim=1)
        if step + 1 < max_new_tokens:                                      # no forward after the last token
            logits, cache = model(next_idx, cache)                         # decode one token
    return idx, cache


@torch.no_grad()
def generate_no_cache(model, idx, max_new_tokens):
    model.eval()
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.cfg["context_length"]:])
        idx = torch.cat([idx, logits[:, -1].argmax(dim=-1, keepdim=True)], dim=1)
    return idx


# %%
# ---- Checks ----
CFG = {"vocab_size": 64, "context_length": 64, "emb_dim": 64, "n_heads": 4, "n_layers": 3, "drop_rate": 0.0}
# float64 so tiny numeric differences between the two code paths cannot flip an argmax
model = GPTModel(CFG).to(device).double().eval()

# 1) Prefill + one-token-at-a-time decode gives the same logits as one full forward
ids = torch.randint(0, CFG["vocab_size"], (2, 12), device=device)
with torch.no_grad():
    full_logits, _ = model(ids)
    logits, cache = model(ids[:, :5])                                      # prefill 5 tokens
    step_logits = [logits]
    for t in range(5, 12):
        logits, cache = model(ids[:, t : t + 1], cache)
        step_logits.append(logits)
assert torch.allclose(full_logits, torch.cat(step_logits, dim=1), atol=1e-8)
assert cache[0][0].shape == (2, 4, 12, 16)                                 # (B, H, S, D)

# 2) Chunked prefill (several new tokens on top of an existing cache) also matches
with torch.no_grad():
    _, c = model(ids[:, :4])
    chunk_logits, _ = model(ids[:, 4:9], c)
assert torch.allclose(chunk_logits, full_logits[:, 4:9], atol=1e-8)

# 3) Greedy generation: cached == uncached
prompt = torch.randint(0, CFG["vocab_size"], (3, 6), device=device)
n_new = 10
out_cache, cache = generate_with_cache(model, prompt, n_new)
out_nocache = generate_no_cache(model, prompt, n_new)
assert torch.equal(out_cache, out_nocache)
print("generated:\n", out_cache)

# 4) Cache size matches the memory formula (last token is never fed back)
S = prompt.size(1) + n_new - 1
elems = sum(k.numel() + v.numel() for k, v in cache)
assert elems == 2 * CFG["n_layers"] * prompt.size(0) * S * CFG["emb_dim"]
print(f"cache: {CFG['n_layers']} layers x (K, V) x {tuple(cache[0][0].shape)} = {elems} values")

# 5) Exceeding the context length is caught
try:
    generate_with_cache(model, prompt, CFG["context_length"])
    raise AssertionError("expected ValueError")
except ValueError as e:
    print("long generation ->", e)


# %%
# 6) Speed: cached decode is much faster for long generations
fast_cfg = dict(CFG, emb_dim=128, n_layers=4, context_length=256)
model_f = GPTModel(fast_cfg).to(device).eval()
ids = torch.randint(0, CFG["vocab_size"], (4, 64), device=device)
for fn in (generate_no_cache, generate_with_cache):
    t0 = time.perf_counter()
    fn(model_f, ids, 128)
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"{fn.__name__:20s} {time.perf_counter() - t0:.2f}s")

print("All checks passed")
