"""
B12 - Residual connections: pre-norm vs post-norm block

    Post-norm (original Transformer, BERT):  x = LN(x + F(x))
    Pre-norm  (GPT-2, Llama):                x = x + F(LN(x)),  plus a final LN

Interview notes:
- Pre-norm keeps a clean identity path from the output to the input:
  dL/dx_l = dL/dx_L * prod(I + dF_i/dx). Gradients reach early layers without
  passing through any LayerNorm -> stable for deep stacks, tolerates high LR
  and little or no warmup.
- Post-norm puts a LN on the residual path after every block. Xiong et al. 2020
  ("On Layer Normalization in the Transformer Architecture") show that the
  gradients at the top layers are large at init, so post-norm needs LR warmup
  or it diverges / gets stuck.
- Pre-norm downside: the residual stream's norm grows with depth, so later
  layers contribute relatively less; you need the final LN before the LM head.
- Post-norm can reach slightly better quality when it trains well; DeepNorm
  and similar rescalings try to get both.

Experiment below: 12-layer models on a copy task, Adam at a high LR.
Post-norm without warmup trains badly; adding warmup fixes it; pre-norm is fine
without warmup. Takes ~20 s on CPU.
"""

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
class SubLayers(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def self_attn(self, x):
        T = x.size(1)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)  # True = block
        return self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]


class PostNormBlock(SubLayers):
    def forward(self, x):
        x = self.ln1(x + self.self_attn(x))
        return self.ln2(x + self.mlp(x))


class PreNormBlock(SubLayers):
    def forward(self, x):
        x = x + self.self_attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Stack(nn.Module):
    def __init__(self, block_cls, n_layers, vocab, dim=64, n_heads=4, max_len=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(block_cls(dim, n_heads) for _ in range(n_layers))
        self.final_ln = nn.LayerNorm(dim) if block_cls is PreNormBlock else nn.Identity()
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids, return_stream_norms=False):
        x = self.emb(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        norms = []
        for blk in self.blocks:
            x = blk(x)
            norms.append(x.norm(dim=-1).mean().item())
        logits = self.head(self.final_ln(x))
        return (logits, norms) if return_stream_norms else logits


# %%
V, N = 32, 8  # vocab, length of the segment to copy


def copy_batch(B=32):
    a = torch.randint(0, V, (B, N), device=device)
    return torch.cat([a, a], dim=1)  # second half repeats the first


def train(block_cls, lr=3e-3, warmup=0, steps=400, n_layers=12, seed=0):
    torch.manual_seed(seed)
    model = Stack(block_cls, n_layers, V).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if warmup else 1.0
    )
    recent = []
    for _ in range(steps):
        ids = copy_batch()
        logits = model(ids[:, :-1])
        # only the copied half is predictable
        loss = F.cross_entropy(logits[:, N:].reshape(-1, V), ids[:, N + 1 :].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent = (recent + [loss.item()])[-20:]
    return model, sum(recent) / len(recent)


post, loss_post = train(PostNormBlock)
_, loss_post_warm = train(PostNormBlock, warmup=200)
pre, loss_pre = train(PreNormBlock)
print(f"post-norm, no warmup : {loss_post:.3f}")
print(f"post-norm, warmup    : {loss_post_warm:.3f}")
print(f"pre-norm,  no warmup : {loss_pre:.3f}")
assert loss_pre < loss_post - 0.5
assert loss_post_warm < loss_post - 0.5


# %%
# Residual stream norm: grows with depth in pre-norm, pinned by LN in post-norm
ids = copy_batch()
with torch.no_grad():
    _, n_pre = Stack(PreNormBlock, 24, V).to(device)(ids, return_stream_norms=True)
    _, n_post = Stack(PostNormBlock, 24, V).to(device)(ids, return_stream_norms=True)
print(f"stream norm at init, layer 1 -> 24: pre-norm {n_pre[0]:.1f} -> {n_pre[-1]:.1f}, "
      f"post-norm {n_post[0]:.1f} -> {n_post[-1]:.1f}")
assert n_pre[-1] > 1.2 * n_pre[0]
assert abs(n_post[-1] - n_post[0]) < 1.0


# %%
# Why residuals at all (rasbt ch04 ExampleDeepNeuralNetwork): without shortcuts
# the gradient vanishes towards the first layer of a plain deep MLP.
class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(a, b), nn.GELU()) for a, b in zip(layer_sizes[:-1], layer_sizes[1:])
        )

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = x + out if self.use_shortcut and x.shape == out.shape else out
        return x


def layer_grad_means(use_shortcut):
    torch.manual_seed(123)
    net = ExampleDeepNeuralNetwork([3, 3, 3, 3, 3, 1], use_shortcut)
    loss = F.mse_loss(net(torch.tensor([[1.0, 0.0, -1.0]])), torch.tensor([[0.0]]))
    loss.backward()
    return [layer[0].weight.grad.abs().mean().item() for layer in net.layers]


plain, shortcut = layer_grad_means(False), layer_grad_means(True)
print("mean |grad| per layer, plain:   ", " ".join(f"{g:.5f}" for g in plain))
print("mean |grad| per layer, shortcut:", " ".join(f"{g:.5f}" for g in shortcut))
assert plain[0] < 0.1 * plain[-1]                    # vanishing towards the input
assert shortcut[0] > 100 * plain[0]

print("All checks passed")
