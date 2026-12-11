"""
B13 - Full decoder-only block (attention + MLP + norms + residuals)

Task: write a GPT-style pre-norm decoder block, stack it into a small
decoder-only LM, and show it learns a task that REQUIRES attention (copying
the first half of the sequence into the second half).

Structure follows rasbt/LLMs-from-scratch ch04 (GPTModel / TransformerBlock):
    shortcut = x; x = norm1(x); x = att(x); x = drop_shortcut(x); x = x + shortcut
    shortcut = x; x = norm2(x); x = ff(x);  x = drop_shortcut(x); x = x + shortcut
Model:
    tok_emb + pos_emb -> drop_emb -> N x TransformerBlock -> final_norm -> out_head

Interview notes:
- Shapes: (B, T, C) in and out of every block, so blocks stack (nn.Sequential).
- Params per block ~ 12 C^2 (4 C^2 attention + 8 C^2 MLP).
- Dropout: on attention weights (inside MHA), after each sub-layer before the
  residual add, and after the embeddings (see B15).
- TransformerBlockV2 is a standalone alternative with nn.MultiheadAttention,
  RMSNorm, and SwiGLU. GPTModel below uses the original TransformerBlock.
- out_head has no bias; GPT-2 ties it to tok_emb (see B14), rasbt keeps them
  separate in the from-scratch model and ties when loading GPT-2 weights.
- PyTorch default init works at this scale; GPT-2 uses N(0, 0.02) and scales
  residual output projections by 1/sqrt(2 * n_layers) for deep stacks.
- Causality must hold for the whole model: output t depends only on inputs <= t.
"""

# %%
import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out, self.num_heads, self.head_dim = d_out, num_heads, d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, _ = x.shape
        split = lambda t: t.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries, keys, values = split(self.W_query(x)), split(self.W_key(x)), split(self.W_value(x))
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = self.dropout(torch.softmax(attn_scores / self.head_dim**0.5, dim=-1))
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(cfg["emb_dim"], cfg["emb_dim"], cfg["context_length"],
                                      cfg["drop_rate"], cfg["n_heads"], cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.drop_shortcut(self.att(self.norm1(x)))
        x = x + shortcut
        shortcut = x
        x = self.drop_shortcut(self.ff(self.norm2(x)))
        return x + shortcut


# %%
# ---- Standalone implementation (no GPTModel config needed) ----
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, bias=False):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.up = nn.Linear(dim, hidden_dim, bias=bias)
        self.down = nn.Linear(hidden_dim, dim, bias=bias)
        self.silu = nn.SiLU()

    def forward(self, x):
        return self.down(self.silu(self.gate(x)) * self.up(x))


class TransformerBlockV2(nn.Module):
    """Causal pre-norm block: (B, T, d_model) -> (B, T, d_model)."""

    def __init__(self, d_model, n_heads, d_ff, max_seq, dropout=0.0, bias=False):
        super().__init__()

        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, bias=bias, batch_first=True
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, bias=bias)
        self.dropout = nn.Dropout(dropout)

        mask = torch.ones(max_seq, max_seq, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        T = x.size(1)
        max_seq = self.mask.size(0)
        if T > max_seq:
            raise ValueError(f"Sequence length {T} exceeds max_seq {max_seq}")

        h = self.norm1(x)
        # MultiheadAttention needs an explicit mask; is_causal is a hint.
        h, _ = self.attn(
            h, h, h, attn_mask=self.mask[:T, :T], is_causal=True, need_weights=False
        )
        x = x + self.dropout(h)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


# %%
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        _, seq_len = in_idx.shape
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.trf_blocks(self.drop_emb(x))
        return self.out_head(self.final_norm(x))


# %%
# ---- Checks ----
V, N = 16, 8                                   # vocab size, length of the segment to copy
CFG = {"vocab_size": V, "context_length": 2 * N, "emb_dim": 64, "n_heads": 4, "n_layers": 2,
       "drop_rate": 0.0, "qkv_bias": False}
model = GPTModel(CFG).to(device)
print(f"params: {sum(p.numel() for p in model.parameters()):,}")

# Shapes, per-block param count, causality at init
x = torch.randint(0, V, (2, 2 * N), device=device)
logits = model(x)
assert logits.shape == (2, 2 * N, V)
C = CFG["emb_dim"]
block_params = sum(p.numel() for p in model.trf_blocks[0].parameters())
assert abs(block_params - 12 * C * C) / (12 * C * C) < 0.02
x2 = x.clone()
x2[:, 10:] = (x2[:, 10:] + 1) % V
assert torch.allclose(model(x2)[:, :10], logits[:, :10], atol=1e-5)


def copy_batch(B=64):
    a = torch.randint(0, V, (B, N), device=device)
    ids = torch.cat([a, a], dim=1)
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    targets[:, : N - 1] = -100                 # first half is random -> not learnable
    return inputs, targets


opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
for step in range(1, 1001):
    inputs, targets = copy_batch()
    loss = nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")

model.eval()
with torch.no_grad():
    inputs, targets = copy_batch(512)
    pred = model(inputs).argmax(-1)
    m = targets != -100
    acc = (pred[m] == targets[m]).float().mean().item()
print(f"copy accuracy on second half: {acc:.3f}")
assert acc > 0.95

print("All checks passed")
