"""
Task 11 - LoRA layer from scratch (+ merge / unmerge, injection into a model)

    y = W0 x + (alpha / r) * B A x,   A: (r, in), B: (out, r),   W0 frozen

Interview notes:
- Init: A ~ Kaiming-uniform, B = 0  -> the adapter starts as an exact no-op.
  (Both zero would give zero gradients for A and B forever.)
- scaling = alpha / r keeps the update magnitude roughly independent of r
  when you change r (rsLoRA uses alpha / sqrt(r) for large ranks).
- Trainable params per layer: r * (in + out) instead of in * out.
- Dropout is applied to the INPUT of the LoRA branch only.
- Merge for inference: W = W0 + scaling * B A -> zero extra latency.
  Unmerge to keep training or swap adapters. Merge in fp32, then cast, to avoid
  bf16 rounding of the small delta.
- Typical targets: attention q, k, v, o projections (and the MLP for
  best quality). Optimizer only gets the LoRA params.
- rasbt appendix E writes it as LoRALayer (A, B) + LinearWithLoRA wrapper and
  replace_linear_with_lora(model) recursing over named_children - same thing.
"""

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---- Solution ----
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def delta_weight(self):
        return (self.lora_B @ self.lora_A) * self.scaling       # (out, in)

    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            out = out + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return out

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            w = self.base.weight
            w.copy_((w.float() + self.delta_weight().float()).to(w.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            w = self.base.weight
            w.copy_((w.float() - self.delta_weight().float()).to(w.dtype))
            self.merged = False


def inject_lora(model, target_names, r=8, alpha=16, dropout=0.0):
    """Replace every nn.Linear whose attribute name is in target_names by a LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in target_names:
                setattr(module, name, LoRALinear(child, r, alpha, dropout))
    return model


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


# %%
# ---- Given: toy block to adapt ----
class TinyAttentionBlock(nn.Module):
    def __init__(self, dim=64, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.up = nn.Linear(dim, 4 * dim)
        self.down = nn.Linear(4 * dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        sp = lambda t: t.view(B, T, self.n_heads, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(sp(self.q_proj(x)), sp(self.k_proj(x)), sp(self.v_proj(x)), is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(x)))


# %%
# ---- Checks ----
# 1) Single layer: no-op at init, frozen base, parameter count
base = nn.Linear(32, 48).to(device)
lora = LoRALinear(base, r=4, alpha=8).to(device)
x = torch.randn(10, 32, device=device)
assert torch.allclose(lora(x), base(x))
trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
assert trainable == ["lora_A", "lora_B"]
assert sum(p.numel() for p in lora.parameters() if p.requires_grad) == 4 * (32 + 48)

# Only B gets a gradient at the very first step (B = 0 kills dL/dA), and base gets none
lora(x).pow(2).sum().backward()
assert lora.lora_B.grad.abs().sum() > 0 and lora.lora_A.grad.abs().sum() == 0
assert base.weight.grad is None

# 2) Learn a low-rank update of a frozen layer: target = W0 + rank-4 delta
torch.manual_seed(0)
layer = LoRALinear(nn.Linear(32, 48).to(device), r=4, alpha=4).to(device)
true_delta = (torch.randn(48, 4, device=device) @ torch.randn(4, 32, device=device)) * 0.3
W0 = layer.base.weight.detach().clone()
opt = torch.optim.Adam([p for p in layer.parameters() if p.requires_grad], lr=1e-2)
for step in range(1500):
    xb = torch.randn(128, 32, device=device)
    yb = xb @ (W0 + true_delta).T + layer.base.bias.detach()
    loss = F.mse_loss(layer(xb), yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f"low-rank fit MSE: {loss.item():.2e}")
assert loss.item() < 1e-3
assert torch.equal(layer.base.weight, W0)                        # base untouched during training

# 3) Merge == unmerged output; unmerge restores W0
xb = torch.randn(16, 32, device=device)
before = layer(xb)
layer.merge()
assert torch.allclose(layer(xb), before, atol=1e-5)
assert torch.allclose(layer.base.weight, W0 + layer.delta_weight(), atol=1e-6)
layer.unmerge()
assert torch.allclose(layer.base.weight, W0, atol=1e-6)


# %%
# 4) Inject into a block on q and v only, fine-tune, then merge back into plain nn.Linear
torch.manual_seed(0)
block = TinyAttentionBlock().to(device)
teacher = TinyAttentionBlock().to(device)                         # target behaviour to adapt to
total = sum(p.numel() for p in block.parameters())
inject_lora(block, {"q_proj", "v_proj", "o_proj"}, r=8, alpha=16)
n_train = sum(p.numel() for p in block.parameters() if p.requires_grad)
print(f"trainable params: {n_train} / {total} ({100 * n_train / total:.1f}%)")
assert n_train == 3 * 8 * (64 + 64)
assert isinstance(block.q_proj, LoRALinear) and isinstance(block.k_proj, nn.Linear)

opt = torch.optim.AdamW([p for p in block.parameters() if p.requires_grad], lr=3e-3)
x = torch.randn(32, 10, 64, device=device)
with torch.no_grad():
    y = teacher(x)
    loss0 = F.mse_loss(block(x), y).item()
for _ in range(300):
    loss = F.mse_loss(block(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f"adaptation MSE: {loss0:.4f} -> {loss.item():.4f}")
assert loss.item() < 0.7 * loss0

with torch.no_grad():
    out_adapter = block(x)
    for m in block.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    assert torch.allclose(block(x), out_adapter, atol=1e-5)

sd = lora_state_dict(block)
print("adapter checkpoint tensors:", len(sd), "values:", sum(v.numel() for v in sd.values()))
assert len(sd) == 6

print("All checks passed")
