"""
Task 7 - Training loop: warmup-cosine / WSD schedule, gradient accumulation,
bf16 autocast, gradient clipping, checkpoint / resume

Structure follows rasbt/LLMs-from-scratch (appendix D train_model): the LR is
computed from the global step and written into optimizer.param_groups every
step. That keeps resume trivial: no scheduler state, just the step counter.

Interview notes:
- Schedules (step = optimizer step, not micro-batch):
    warmup-cosine: linear warmup to peak, cosine decay to min_lr.
    WSD (warmup-stable-decay): warmup, flat at peak for most of training, short
      decay (last 10-20%) to min. You can branch a "cooldown" from any stable
      checkpoint and keep pre-training without a fixed horizon.
- Gradient accumulation: loss / accum_steps per micro-batch, one optimizer
  step. With variable token counts per micro-batch, normalise by the TOTAL
  number of tokens in the accumulated batch instead.
- Mixed precision: autocast(bf16) needs no loss scaling (fp32 exponent range).
  fp16 (e.g. Colab T4, no native bf16) needs GradScaler. Weights and optimizer
  state stay fp32.
- Clip AFTER scaler.unscale_ and BEFORE optimizer.step.
- Checkpoint = model + optimizer (+ scaler) + step + RNG states. With
  torch.optim.lr_scheduler you must also save scheduler.state_dict().
  rasbt saves {"model_state_dict", "optimizer_state_dict"} in ch05.
"""

# %%
import math
import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = device == "cuda" and torch.cuda.get_device_capability()[0] < 8   # no native bf16 (e.g. T4)
AMP_DTYPE = torch.float16 if USE_FP16 else torch.bfloat16
print(f"device={device}, autocast dtype={AMP_DTYPE}, GradScaler={USE_FP16}")

CFG = {
    "vocab_size": 32, "half_len": 8, "emb_dim": 64, "n_layers": 2, "n_heads": 4, "drop_rate": 0.1,
    "micro_batch": 32, "accum_steps": 2, "total_steps": 300, "warmup_steps": 30,
    "peak_lr": 3e-3, "min_lr": 3e-4, "weight_decay": 0.1, "grad_clip": 1.0,
    "schedule": "cosine", "decay_frac": 0.2, "seed": 0,
}


# %%
# ---- Given: toy model and data ----
class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(2 * cfg["half_len"], cfg["emb_dim"])
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(cfg["emb_dim"], cfg["n_heads"], 4 * cfg["emb_dim"], cfg["drop_rate"],
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(cfg["n_layers"])
        )
        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, idx):
        T = idx.size(1)
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        for block in self.blocks:
            x = block(x, src_mask=mask, is_causal=True)
        return self.out_head(self.final_norm(x))


def get_batch(cfg, step, micro):
    """Copy task; deterministic in (step, micro) so a resumed run sees the same data."""
    g = torch.Generator().manual_seed(cfg["seed"] * 1_000_003 + step * cfg["accum_steps"] + micro)
    a = torch.randint(0, cfg["vocab_size"], (cfg["micro_batch"], cfg["half_len"]), generator=g)
    ids = torch.cat([a, a], dim=1).to(device)
    inputs, targets = ids[:, :-1], ids[:, 1:].clone()
    targets[:, : cfg["half_len"] - 1] = -100                                    # random half is unlearnable
    return inputs, targets


# %%
# ---- Solution ----
def get_lr(step, cfg):
    peak, min_lr, warmup, total = cfg["peak_lr"], cfg["min_lr"], cfg["warmup_steps"], cfg["total_steps"]
    if step < warmup:
        return peak * (step + 1) / warmup
    if cfg["schedule"] == "cosine":
        progress = (step - warmup) / max(1, total - warmup)
        return min_lr + (peak - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
    decay_start = int(total * (1 - cfg["decay_frac"]))                        # WSD
    if step < decay_start:
        return peak
    progress = (step - decay_start) / max(1, total - decay_start)
    return peak - (peak - min_lr) * progress


def calc_loss_batch(inputs, targets, model):
    with torch.autocast(device_type=device, dtype=AMP_DTYPE):
        logits = model(inputs)
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)


def save_checkpoint(path, model, optimizer, scaler, step):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "step": step,                                                          # next step to run
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, path)


def load_checkpoint(path, model, optimizer, scaler):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scaler.load_state_dict(ckpt["scaler_state_dict"])
    torch.set_rng_state(ckpt["rng_cpu"].cpu())
    if ckpt["rng_cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
    return ckpt["step"]


def train(cfg, stop_at=None, ckpt_path=None, resume=False, log_every=0):
    torch.manual_seed(cfg["seed"])
    model = TinyGPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device, enabled=USE_FP16)
    start = load_checkpoint(ckpt_path, model, optimizer, scaler) if resume else 0
    stop_at = cfg["total_steps"] if stop_at is None else stop_at

    losses = []
    model.train()
    for step in range(start, stop_at):
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(cfg["accum_steps"]):
            loss = calc_loss_batch(*get_batch(cfg, step, micro), model) / cfg["accum_steps"]
            scaler.scale(loss).backward()
            step_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        losses.append(step_loss)
        if log_every and (step + 1) % log_every == 0:
            print(f"step {step + 1:4d}  loss {step_loss:.4f}  lr {lr:.2e}")

    if ckpt_path:
        save_checkpoint(ckpt_path, model, optimizer, scaler, stop_at)
    return model, losses


# %%
# ---- Checks ----
# 1) Schedules (warmup 10, total 100, peak 1.0, min 0.1)
sched_cfg = dict(CFG, peak_lr=1.0, min_lr=0.1, warmup_steps=10, total_steps=100)
cos = [get_lr(s, sched_cfg) for s in range(100)]
wsd = [get_lr(s, dict(sched_cfg, schedule="wsd")) for s in range(100)]
assert cos[0] == 0.1 and cos[9] == 1.0 and cos[10] == 1.0 and abs(cos[55] - 0.55) < 1e-9
assert all(w == 1.0 for w in wsd[9:80]) and wsd[99] < 0.15
print("cosine:", " ".join(f"{cos[s]:.2f}" for s in range(0, 100, 10)))
print("wsd:   ", " ".join(f"{wsd[s]:.2f}" for s in range(0, 100, 10)))

# Same warmup-cosine as torch.optim.lr_scheduler
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.SGD([p], lr=1.0)
builtin = torch.optim.lr_scheduler.SequentialLR(
    opt,
    [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=9),
     torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90, eta_min=0.1)],
    milestones=[10],
)
builtin_lrs = []
for _ in range(100):
    builtin_lrs.append(opt.param_groups[0]["lr"])
    opt.step()
    builtin.step()
assert max(abs(a - b) for a, b in zip(builtin_lrs, cos)) < 1e-6

# 2) Gradient accumulation == one big batch (fp32, dropout off)
torch.manual_seed(0)
model = TinyGPT(dict(CFG, drop_rate=0.0)).to(device).eval()
x, y = get_batch(dict(CFG, micro_batch=32), 0, 0)
loss_fp32 = lambda xb, yb: F.cross_entropy(model(xb).flatten(0, 1), yb.flatten(), ignore_index=-100)
model.zero_grad()
loss_fp32(x, y).backward()
g_full = [p.grad.clone() for p in model.parameters()]
model.zero_grad()
for xc, yc in zip(x.chunk(4), y.chunk(4)):
    (loss_fp32(xc, yc) / 4).backward()
assert all(torch.allclose(a, p.grad, atol=1e-5) for a, p in zip(g_full, model.parameters()))

# 3) It learns
model, losses = train(CFG, log_every=100)
first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
assert last < 0.3 * first, (first, last)

# 4) Stop + resume from a checkpoint == uninterrupted run (dropout on, so RNG state matters)
short = dict(CFG, total_steps=40, warmup_steps=5)
with tempfile.TemporaryDirectory() as d:
    ckpt = os.path.join(d, "ckpt.pt")
    full_model, full_losses = train(short)
    train(short, stop_at=20, ckpt_path=ckpt)
    resumed_model, resumed_losses = train(short, ckpt_path=ckpt, resume=True)
assert len(resumed_losses) == 20
assert all(abs(a - b) < 1e-6 for a, b in zip(full_losses[20:], resumed_losses)), "losses diverged"
for (name, a), b in zip(full_model.state_dict().items(), resumed_model.state_dict().values()):
    assert torch.allclose(a, b, atol=1e-6), name
print("resume reproduces the uninterrupted run exactly")

print("All checks passed")
