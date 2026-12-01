"""
B6 - Basic training loop (forward, loss, backward, optimizer step, zero_grad, eval)

Task: train a small MLP classifier on synthetic data with a proper
train / validation split and show that it learns.

Interview notes - the five lines that matter, in order:
    logits = model(x)                 # forward
    loss = loss_fn(logits, y)         # loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                   # grads accumulate into .grad
    optimizer.step()
- Forgetting zero_grad -> gradients accumulate across steps.
- model.train() / model.eval() switch dropout and batchnorm behaviour.
- torch.no_grad() (or torch.inference_mode()) for eval: no graph, less memory.
- Use loss.item() for logging so you do not keep the graph alive.
- Shuffle train data, not validation data.
"""

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
def make_spirals(n_per_class=500, n_classes=3, noise=0.2):
    """Classic non-linearly-separable toy dataset."""
    xs, ys = [], []
    for c in range(n_classes):
        r = torch.linspace(0.0, 1.0, n_per_class)
        t = torch.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + torch.randn(n_per_class) * noise
        xs.append(torch.stack([r * torch.sin(t), r * torch.cos(t)], dim=1))
        ys.append(torch.full((n_per_class,), c))
    return torch.cat(xs), torch.cat(ys)


X, y = make_spirals()
perm = torch.randperm(len(X))
X, y = X[perm], y[perm]
n_train = int(0.8 * len(X))
train_ds = TensorDataset(X[:n_train], y[:n_train])
val_ds = TensorDataset(X[n_train:], y[n_train:])
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=256, shuffle=False)


# %%
class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 128, n_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)

model = MLPClassifier().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)


def train_one_epoch():
    model.train()
    total, n = 0.0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


@torch.no_grad()
def evaluate():
    model.eval()
    total, correct, n = 0.0, 0, 0
    for xb, yb in val_dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(-1) == yb).sum().item()
        n += len(xb)
    return total / n, correct / n


# %%
_, acc0 = evaluate()
print(f"before training: val_acc={acc0:.3f}")
for epoch in range(1, 61):
    train_loss = train_one_epoch()
    if epoch % 10 == 0:
        val_loss, val_acc = evaluate()
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

_, final_acc = evaluate()
assert final_acc > 0.9, final_acc

# eval() really makes the model deterministic (dropout off)
model.eval()
xb = X[:16].to(device)
with torch.no_grad():
    assert torch.equal(model(xb), model(xb))
model.train()
with torch.no_grad():
    assert not torch.equal(model(xb), model(xb))

print("All checks passed")
