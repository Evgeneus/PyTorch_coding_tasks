# PyTorch Tensor Shapes, Dimensions, Indexing and Reshaping

A practical guide to understanding tensors, their dimensions, indexing, and shape manipulation, with examples relevant to deep learning and LLM training.

## 1. What is a tensor?

A tensor is a multidimensional array of numbers.

- **0D:** scalar — one number.
- **1D:** vector — a sequence of numbers.
- **2D:** matrix — rows and columns.
- **3D:** a collection of matrices.
- **4D:** a collection of 3D tensors.

```python
import torch

scalar = torch.tensor(5)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
tensor_3d = torch.randn(2, 3, 4)

print(scalar.shape)    # torch.Size([])
print(vector.shape)    # torch.Size([3])
print(matrix.shape)    # torch.Size([2, 3])
print(tensor_3d.shape) # torch.Size([2, 3, 4])
```

The shape tells you the size of every dimension. For `(2, 3, 4)`, there are 2 blocks, each containing 3 rows, each containing 4 values. The total number of elements is `2 * 3 * 4 = 24`.

## 2. Rows, columns, and dimensions

Consider this 2D tensor:

```python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

Its shape is `(2, 3)`: 2 rows and 3 columns.

```text
          Columns
          0  1  2

Row 0  -> 1  2  3
Row 1  -> 4  5  6
```

```python
x.shape       # (2, 3)
x.shape[0]    # 2: number of rows
x.shape[1]    # 3: number of columns

x[0, 0]       # 1
x[0, 1]       # 2
x[1, 0]       # 4
x[1, 2]       # 6
```

A dimension (also called an axis) is one of the positions in the shape. For `torch.randn(2, 3, 4)`, dimension 0 has size 2, dimension 1 has size 3, and dimension 2 has size 4.

```python
x = torch.randn(2, 3, 4)
x.shape[0]  # 2
x.shape[1]  # 3
x.shape[2]  # 4
```

The words “row” and “column” are most natural for 2D tensors. For higher-dimensional tensors, it is clearer to talk about dimensions or axes and state what each one represents.

## 3. Understanding batch dimensions

A batch is a group of samples processed together.

For tabular data, suppose each sample has 3 features and we process 32 samples:

```python
x = torch.randn(32, 3)
print(x.shape)  # (32, 3)
```

Interpretation:

- Dimension 0: batch size — 32 samples.
- Dimension 1: features — 3 values per sample.

A common convention for image batches is:

```text
Batch × Channels × Height × Width
```

```python
images = torch.randn(32, 3, 224, 224)
# (32, 3, 224, 224)
```

This represents 32 RGB images, each 224 pixels high and 224 pixels wide. PyTorch convolutional layers commonly use NCHW layout.

**Important:** Dimension meanings are conventions, not properties built into a tensor. A tensor with shape `(32, 3)` does not inherently know that dimension 0 is a batch. You must know how the data is organized.

## 4. Sequence tensors in LLMs

A common hidden-state shape in transformer models is:

```text
Batch × Sequence Length × Hidden Dimension
```

For example:

```python
hidden_states = torch.randn(8, 128, 768)
print(hidden_states.shape)  # (8, 128, 768)
```

Interpretation:

- 8 sequences in the batch.
- 128 token positions per sequence.
- 768 features for each token representation.

Navigate it as:

```python
hidden_states[batch, token, feature]

hidden_states[0]       # First sequence: (128, 768)
hidden_states[0, 0]    # First token: (768,)
hidden_states[0, 0, 0] # One scalar
```

Another common tensor is the logits:

```python
logits = torch.randn(8, 128, 50_000)
```

Its shape is `(batch, sequence_length, vocabulary_size)`. `logits[0, 5]` contains the vocabulary scores for the sixth position in the first sequence and has shape `(50000,)`.

## 5. Indexing: navigating tensors

Use this example:

```python
x = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])
```

### Individual elements

```python
x[0, 0]  # 10
x[1, 2]  # 60
x[2, 1]  # 80
```

For a 2D tensor, use `x[row, column]`.

### Rows and columns

```python
x[0]     # First row: tensor([10, 20, 30])
x[1]     # Second row: tensor([40, 50, 60])

x[:, 0]  # First column: tensor([10, 40, 70])
x[:, 1]  # Second column: tensor([20, 50, 80])
```

The colon `:` means “take everything along this dimension.”

### Slices

```python
x[0, 1:3]  # tensor([20, 30])
x[:, 1:3]  # All rows, columns 1 and 2
```

Python slices include the start index and exclude the end index.

### Indexing a 3D tensor

```python
x = torch.randn(2, 3, 4)

x[0]       # First block: (3, 4)
x[0, 1]    # Second row of first block: (4,)
x[0, 1, 2] # Scalar
x[:, 0, :] # First row from every block: (2, 4)
x[:, :, 0] # First column from every block: (2, 3)
```

**Shape rule: Selecting a dimension with an integer index removes that dimension. Using a slice such as** `:` **keeps the dimension.**

## How to understand `dim` in PyTorch

Whenever you see a PyTorch operation that accepts a `dim` argument, don't try to memorize what `dim=0`, `dim=1`, or `dim=2` means. Instead, ask yourself two questions:

### 1. What does the operation do to the dimension?

An operation can:

- **Remove a dimension:** `sum()`, `mean()`, `max()` — reduce the values along that axis. By default, the dimension disappears from the output shape.
- **Remove a dimension of size 1:** `squeeze()` — remove the specified axis, but only if its size is exactly 1.
- **Insert a new dimension:** `unsqueeze()` — add a new axis of size 1 at the specified position.
- **Preserve or rearrange dimensions:** `transpose()`, `permute()` — keep the dimensions but change their order.

### 2. What happens to the shape at that position?

Think of `dim` as referring to a position in the tensor's shape.

For example, consider:

```
x = torch.randn(2, 3)
# shape: (2, 3)
```

The dimensions are:

- `dim=0`: size 2
- `dim=1`: size 3

Now consider different operations:

```
x.sum(dim=0)       # shape: (3,)    — dimension 0 is reduced and removed
x.sum(dim=1)       # shape: (2,)    — dimension 1 is reduced and removed

x.unsqueeze(0)     # shape: (1, 2, 3) — inserts a dimension at position 0
x.unsqueeze(1)     # shape: (2, 1, 3) — inserts a dimension at position 1

x.squeeze(0)       # shape: (2, 3)  — unchanged, because size at dim 0 is 2
x.squeeze(1)       # shape: (2, 3)  — unchanged, because size at dim 1 is 3
```

For `squeeze()`, neither dimension can be removed because neither has size 1.

### The mental model

`dim` **tells you WHICH axis the operation acts on, not necessarily HOW the operation acts on it.**

For example:

- `sum(dim=0)` means: combine values along axis 0, then remove that axis.
- `squeeze(dim=0)` means: remove axis 0, but only if its size is 1.
- `unsqueeze(dim=0)` means: insert a new size-1 axis at position 0.

The same `dim=0` refers to the same axis position, but each operation treats that axis differently.

**Practical tip:** Before applying any operation, write down the input shape. Then determine what happens to the specified dimension and write down the output shape. This habit will help you understand almost any PyTorch tensor operation without memorizing individual cases.

### Softmax: `dim` is the axis that sums to 1

`softmax(dim=d)` does **not** change the shape. It turns values along axis `d` into a probability distribution (they sum to 1). Pick the axis whose values should compete with each other.

```python
logits = torch.randn(32, 10)  # (batch, classes)
torch.softmax(logits, dim=1)  # each of 32 rows → 10 probs that sum to 1
torch.softmax(logits, dim=0)  # each of 10 columns → 32 probs that sum to 1 (wrong for classification)
```

Common trap: people hear “softmax over the vector” and reach for `dim=0`. For shape `(batch, classes)`, the class vector lives along **dim 1** (size 10), not dim 0 (size 32). Name the axes first; `dim` is whichever one should become “one distribution.”

Also use `keepdim=True` when writing softmax by hand: `sum(dim=d)` removes axis `d`, so `(B, C) / (B,)` won’t line up. You need `(B, C) / (B, 1)`.

### Numerically stable softmax

Naive `exp(x) / exp(x).sum(...)` overflows when logits are large. Subtract the max first:

```python
def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)
```

**Why this is valid — shift invariance.** Softmax only cares about *differences* between scores, not absolute level. For any constant `c` added to a whole distribution:

```text
softmax(x - c)_i = exp(x_i - c) / Σ_j exp(x_j - c)
                 = (exp(x_i) / exp(c)) / (Σ_j exp(x_j) / exp(c))
                 = exp(x_i) / Σ_j exp(x_j)
                 = softmax(x)_i
```

So `softmax(x) = softmax(x - c)`. Choosing `c = max(x)` along `dim` makes the largest entry `0`, so every `exp` is in `[0, 1]` — no overflow. (`torch.softmax` already does this.)

## 6. `unsqueeze()`: adding a dimension

`unsqueeze(dim)` inserts a new dimension of size 1.

```python
x = torch.tensor([1, 2, 3])
print(x.shape)  # (3,)

a = x.unsqueeze(0)
print(a.shape)  # (1, 3)

b = x.unsqueeze(1)
print(b.shape)  # (3, 1)
```

Conceptually:

```text
Original (3,):       [1, 2, 3]

unsqueeze(0), (1, 3):
[[1, 2, 3]]

unsqueeze(1), (3, 1):
[[1],
 [2],
 [3]]
```

A common use is adding a batch dimension to one sequence:

```python
tokens = torch.tensor([10, 20, 30, 40])
tokens = tokens.unsqueeze(0)
print(tokens.shape)  # (1, 4): one sequence, four tokens
```

For a tensor with `N` dimensions, valid insertion positions range from `0` to `N`. Negative dimensions can also be used.

## 7. `squeeze()`: removing dimensions of size 1

`squeeze()` removes dimensions whose size is 1.

```python
x = torch.randn(1, 3, 1, 4)
print(x.shape)  # (1, 3, 1, 4)

y = x.squeeze()
print(y.shape)  # (3, 4)
```

You can specify which dimension to try to remove:

```python
x.squeeze(0).shape  # (3, 1, 4)
x.squeeze(2).shape  # (1, 3, 4)
```

If the specified dimension is not size 1, it is not removed.

### A common pitfall

```python
x = torch.randn(1, 128, 768)
x.squeeze().shape  # (128, 768)
```

This also removes the batch dimension. If the batch size can be 1, that may break later code. Prefer explicitly specifying the dimension you intend to remove, such as `x.squeeze(-1)` when the last dimension is a singleton.

## 8. `reshape()`: changing the shape

`reshape()` changes the shape while preserving the order of the elements.

Think of it as:

1. Flatten in storage order → one long sequence
2. Refill that sequence into the new shape, left-to-right, row by row (last dim fills first)

```python
x = torch.tensor([1, 2, 3, 4, 5, 6])

y = x.reshape(2, 3)
# tensor([[1, 2, 3],
#         [4, 5, 6]])

z = x.reshape(3, 2)
# tensor([[1, 2],
#         [3, 4],
#         [5, 6]])
```

The total number of elements must stay the same:

```python
x = torch.randn(2, 3, 4)  # 24 elements

x.reshape(6, 4)   # Valid
x.reshape(24)     # Valid
x.reshape(2, 12)  # Valid
# x.reshape(5, 5) # Error: would require 25 elements
```

### Using `-1`

One dimension can be inferred automatically:

```python
x = torch.randn(2, 3, 4)

x.reshape(6, -1).shape  # (6, 4)
x.reshape(-1, 4).shape  # (6, 4)
```

Only one dimension can be `-1` in a reshape call.

### LLM example: combine batch and sequence

```python
hidden_states = torch.randn(8, 128, 768)

tokens = hidden_states.reshape(-1, 768)
print(tokens.shape)  # (1024, 768)
```

This combines the 8 batch entries and 128 token positions into 1024 token representations, each with 768 features.

## 9. `view()` versus `reshape()`

Both can change a tensor's shape.

```python
x = torch.randn(2, 3, 4)
y = x.view(6, 4)
z = x.reshape(6, 4)
```

The key difference:

- `view()` requires a compatible memory layout (strides).
- `reshape()` returns a view when possible, or makes a copy when necessary.

A transpose or permute often produces a non-contiguous tensor:

```python
x = torch.randn(2, 3)
y = x.transpose(0, 1)

print(y.is_contiguous())  # Often False
```

You can make it contiguous before using `view()`:

```python
y = y.contiguous()
z = y.view(3, 2)
```

For most everyday code, `reshape()` is a convenient default. Use `view()` when you understand and want its memory-layout constraints.

## 10. `transpose()` and `permute()`: reordering dimensions

Unlike `reshape()`, these operations change the order of dimensions.

### `transpose()`

`transpose(dim0, dim1)` swaps two dimensions:

```python
x = torch.randn(2, 3)
y = x.transpose(0, 1)

print(x.shape)  # (2, 3)
print(y.shape)  # (3, 2)
```

For a matrix, this swaps rows and columns.

### `permute()`

`permute()` specifies the new order of all dimensions:

```python
x = torch.randn(2, 3, 4)
y = x.permute(2, 0, 1)

print(y.shape)  # (4, 2, 3)
```

The new dimension order is old dimension 2, then old dimension 0, then old dimension 1.

### Image example

```python
images = torch.randn(32, 3, 224, 224)  # B, C, H, W

images_nhwc = images.permute(0, 2, 3, 1)
print(images_nhwc.shape)  # (32, 224, 224, 3): B, H, W, C
```

Reshape preserves linear order; transpose/permute preserve which slice belongs together along each named axis.

## 11. `flatten()`: combining dimensions

`flatten()` combines dimensions into one.

```python
x = torch.randn(2, 3, 4)

x.flatten().shape                 # (24,)
x.flatten(start_dim=1).shape      # (2, 12)
```

`start_dim=1` preserves dimension 0 and combines all later dimensions.

For an image batch:

```python
images = torch.randn(32, 3, 224, 224)
features = images.flatten(start_dim=1)

print(features.shape)  # (32, 150528)
```

Each image becomes one long vector while the batch dimension remains intact.

## 12. `cat()` versus `stack()`

### `torch.cat()`: join along an existing dimension

```python
a = torch.tensor([[1, 2]])
b = torch.tensor([[3, 4]])

c = torch.cat([a, b], dim=0)
# tensor([[1, 2],
#         [3, 4]])
print(c.shape)  # (2, 2)

d = torch.cat([a, b], dim=1)
# tensor([[1, 2, 3, 4]])
print(d.shape)  # (1, 4)
```

### `torch.stack()`: create a new dimension

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

c = torch.stack([a, b], dim=0)
# tensor([[1, 2, 3],
#         [4, 5, 6]])
print(c.shape)  # (2, 3)
```

Remember:

- `cat()` joins along an existing dimension.
- `stack()` adds a new dimension.
- For `cat()`, the input shapes must match in every dimension except the concatenation dimension.
- For `stack()`, all input shapes must match.

### Intuition for `dim`

**Core intuition:**

- `cat(dim=d)` → **grows** dimension `d` (the dim already exists)
- `stack(dim=d)` → **inserts** a brand new dimension at position `d`

**`cat` — think "extend along a dimension"**

`dim` tells you which axis gets longer. All other axes stay the same.

```python
a = torch.randn(3, 4)
b = torch.randn(3, 4)

torch.cat([a, b], dim=0).shape  # (6, 4)  ← dim0 grew: 3+3
torch.cat([a, b], dim=1).shape  # (3, 8)  ← dim1 grew: 4+4
```

Mental check: **the index after `dim=` is the axis that changes.**

**`stack` — think "add a new grouping level"**

`dim` tells you *where* to insert a new axis of size `N` (number of tensors). All other axes shift.

```python
a = torch.tensor([1, 2, 3])  # (3,)
b = torch.tensor([4, 5, 6])  # (3,)

torch.stack([a, b], dim=0).shape  # (2, 3)  ← new dim at front
torch.stack([a, b], dim=1).shape  # (3, 2)  ← new dim at back
```

**Side-by-side comparison**

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

torch.cat([a, b], dim=0)
# tensor([1, 2, 3, 4, 5, 6])   shape (6,)  — extended

torch.stack([a, b], dim=0)
# tensor([[1, 2, 3],            shape (2, 3) — new outer dim
#         [4, 5, 6]])

torch.stack([a, b], dim=1)
# tensor([[1, 4],               shape (3, 2) — new inner dim
#         [2, 5],
#         [3, 6]])
```

**Quick rule for predicting output shape**

`cat`: copy the input shape, replace `shape[dim]` with the sum:
```
(3, 4) cat dim=0  → (3+3, 4) = (6, 4)
```

`stack`: copy the input shape, insert `N` at position `dim`:
```
(3, 4) stack N=2 dim=0 → (2, 3, 4)
(3, 4) stack N=2 dim=1 → (3, 2, 4)
(3, 4) stack N=2 dim=2 → (3, 4, 2)
```

### LLM examples

**`cat` — combine batches of sequences**

You have two mini-batches of token sequences with the same sequence length and hidden size. `cat` along `dim=0` merges them into one larger batch:

```python
batch1 = torch.randn(4, 128, 768)  # (B, T, D): 4 sequences
batch2 = torch.randn(8, 128, 768)  # (B, T, D): 8 sequences

combined = torch.cat([batch1, batch2], dim=0)
print(combined.shape)  # (12, 128, 768)  ← batch grew
```

**`cat` — extend the sequence (append tokens)**

A common pattern when prepending a system prompt or CLS token:

```python
cls_token  = torch.randn(4,   1, 768)  # (B,   1, D)
user_input = torch.randn(4, 127, 768)  # (B, 127, D)

seq = torch.cat([cls_token, user_input], dim=1)
print(seq.shape)  # (4, 128, 768)  ← sequence grew
```

**`cat` — build KV cache (grow sequence over decoding steps)**

At each new token, append the new key/value to the cache:

```python
k_cache = torch.randn(4, 8, 10, 64)  # (B, H, T_past, D)
k_new   = torch.randn(4, 8,  1, 64)  # (B, H,       1, D)

k_cache = torch.cat([k_cache, k_new], dim=2)
print(k_cache.shape)  # (4, 8, 11, 64)  ← T grew by 1
```

**`stack` — build a batch from individual sequences**

You have a list of separately processed sequences and want to form a batch:

```python
seq1 = torch.randn(128, 768)  # (T, D) — one sequence
seq2 = torch.randn(128, 768)
seq3 = torch.randn(128, 768)

batch = torch.stack([seq1, seq2, seq3], dim=0)
print(batch.shape)  # (3, 128, 768)  ← new batch dim at front
```

**`stack` — collect per-layer hidden states**

Each transformer layer outputs `(B, T, D)`. Stack them to get a tensor of all layers:

```python
layer_outputs = [torch.randn(4, 128, 768) for _ in range(12)]  # 12 layers

all_layers = torch.stack(layer_outputs, dim=0)
print(all_layers.shape)  # (12, 4, 128, 768)  ← new layers dim at front

# or stack at dim=1 to keep batch first
all_layers = torch.stack(layer_outputs, dim=1)
print(all_layers.shape)  # (4, 12, 128, 768)  ← (B, num_layers, T, D)
```

## 13. Broadcasting: operations between different shapes

Broadcasting lets PyTorch perform operations on compatible shapes without explicitly repeating values.

```python
x = torch.randn(2, 3)
y = torch.tensor([10, 20, 30])

z = x + y
print(z.shape)  # (2, 3)
```

The vector `y` is applied to each row of `x`.

Broadcasting compares dimensions from right to left. Two dimensions are compatible if they are equal or one of them is 1. Missing leading dimensions are treated as size 1.

Examples:

```text
(2, 3) + (3,)    -> (2, 3)  valid
(2, 3) + (1, 3)  -> (2, 3)  valid
(2, 3) + (2, 1)  -> (2, 3)  valid
(2, 3) + (4,)    -> error   incompatible
```

### Why `unsqueeze()` is useful for broadcasting

Suppose each row of `x` should be multiplied by one corresponding value:

```python
x = torch.randn(2, 3)
y = torch.randn(2)

z = x * y.unsqueeze(1)
```

Shapes:

```text
x:              (2, 3)
y:              (2,)
y.unsqueeze(1): (2, 1)
z:              (2, 3)
```

Each value in `y` is broadcast across one row.

A typical LLM example:

```python
hidden_states = torch.randn(4, 128, 768)
weights = torch.randn(4, 128)

weighted = hidden_states * weights.unsqueeze(-1)
print(weighted.shape)  # (4, 128, 768)
```

The weight for each batch/token position is applied to all 768 features.

## 14. Common shapes in deep learning and LLMs

| Use case | Typical shape | Meaning |
|---|---|---|
| Scalar | `()` | One value |
| Vector | `(D,)` | D values/features |
| Tabular data | `(B, D)` | Batch, features |
| Images | `(B, C, H, W)` | Batch, channels, height, width |
| Text token IDs | `(B, S)` | Batch, sequence length |
| LLM hidden states | `(B, S, H)` | Batch, sequence, hidden size |
| LLM logits | `(B, S, V)` | Batch, sequence, vocabulary |
| Attention scores | `(B, Heads, S, S)` | Batch, heads, query positions, key positions |
| Q/K/V | `(B, Heads, S, HeadDim)` | Batch, heads, sequence, head dimension |

Where:

- `B` = batch size
- `S` = sequence length
- `H` = hidden dimension
- `V` = vocabulary size
- `C` = image channels
- `Heads` = number of attention heads

The letter `H` can mean hidden size or image height depending on context.

### Transformer attention example

Suppose the hidden size is 512, with 8 attention heads and 64 features per head:

```python
B = 2
S = 128
num_heads = 8
head_dim = 64

hidden_states = torch.randn(B, S, num_heads * head_dim)
print(hidden_states.shape)  # (2, 128, 512)

x = hidden_states.reshape(B, S, num_heads, head_dim)
print(x.shape)  # (2, 128, 8, 64)

x = x.permute(0, 2, 1, 3)
print(x.shape)  # (2, 8, 128, 64)
```

The final layout is:

```text
Batch × Heads × Sequence × HeadDim
```

This is a common layout for transformer attention computations.

## 15. Shape operations cheat sheet

| Operation | What it does | Example |
|---|---|---|
| `x.shape` | Returns dimensions | `(2, 3)` |
| `x.ndim` | Number of dimensions | `2` |
| `x.size(0)` | Size of one dimension | `2` |
| `x[0]` | Selects index 0 on dimension 0 | Removes that dimension |
| `x[:, 0]` | Selects index 0 on dimension 1 | Keeps dimension 0 |
| `unsqueeze(dim)` | Adds a size-1 dimension | `(3,)` → `(1, 3)` |
| `squeeze(dim)` | Removes a size-1 dimension | `(1, 3)` → `(3,)` |
| `reshape()` | Changes shape | `(6,)` → `(2, 3)` |
| `view()` | Reshapes with compatible strides | `(6,)` → `(2, 3)` |
| `transpose(a, b)` | Swaps two dimensions | `(2, 3)` → `(3, 2)` |
| `permute()` | Reorders dimensions | `(2, 3, 4)` → `(4, 2, 3)` |
| `flatten()` | Combines dimensions | `(2, 3, 4)` → `(24,)` |
| `cat()` | Joins along an existing dimension | `(1, 3)` + `(1, 3)` → `(2, 3)` |
| `stack()` | Joins along a new dimension | `(3,)` + `(3,)` → `(2, 3)` |

## 16. Ten mental models to remember

1. **Inspect shapes frequently.**
   ```python
    print(x.shape)
    print(x.ndim)
   ```
2. **Dimensions are positional.** Know what each axis represents in the specific tensor you are using.
3. **Integer indexing removes a dimension.**
   ```python
    x = torch.randn(8, 128, 768)
    x[0].shape       # (128, 768)
    x[0, 0].shape    # (768,)
   ```
4. `unsqueeze()` **adds a dimension.**
5. `squeeze()` **removes dimensions of size 1.**
6. `reshape()` **changes shape but does not reorder the sequence of values.**
7. `permute()` **changes the order of dimensions.**
8. `cat()` **joins along an existing dimension;** `stack()` **creates a new one.**
9. **Broadcasting applies operations across compatible shapes.**
10. **Track the batch dimension.** Accidentally removing or moving it can cause bugs in training code.

## 17. Exercises: test your understanding

Try to predict every output shape before running the code.

### Exercise 1: Basic indexing

```python
x = torch.randn(4, 5, 6)

a = x[0]
b = x[0, 0]
c = x[:, 0, :]
d = x[:, :, 0]
e = x[1:3]
```

What are the shapes of `a`, `b`, `c`, `d`, and `e`?

### Exercise 2: Unsqueeze and squeeze

```python
x = torch.randn(5)

a = x.unsqueeze(0)
b = x.unsqueeze(1)
c = a.squeeze()
d = b.unsqueeze(0)
```

What is the shape of each tensor?

### Exercise 3: Reshape

```python
x = torch.randn(2, 3, 4)

a = x.reshape(6, 4)
b = x.reshape(2, -1)
c = x.flatten(start_dim=1)
d = x.reshape(-1)
```

What are their shapes?

### Exercise 4: Permute

```python
x = torch.randn(8, 128, 768)

a = x.permute(0, 2, 1)
b = x.permute(2, 0, 1)
c = x.transpose(1, 2)
```

What are their shapes? What does each dimension represent?

### Exercise 5: LLM training

```python
input_ids = torch.randint(0, 50_000, (4, 128))

hidden_states = torch.randn(4, 128, 768)
logits = torch.randn(4, 128, 50_000)
```

Answer:

1. What does `input_ids[0]` represent?
2. What does `hidden_states[0, 10]` represent?
3. What is the shape of `logits[:, -1, :]`?
4. What is the shape of `hidden_states.reshape(-1, 768)`?
5. What does `logits[0, 0].argmax()` return?

### Exercise 6: Broadcasting

```python
x = torch.randn(4, 128, 768)
y = torch.randn(4, 128)

z = x * y.unsqueeze(-1)
```

What is the shape of `z`? Why is `unsqueeze(-1)` needed?

## 18. Suggested learning strategy

Do not try to memorize every operation at once. Practice this sequence:

1. Create a tensor and inspect its shape.
2. Identify what each dimension represents.
3. Index into it and predict the resulting shape.
4. Add or remove dimensions with `unsqueeze()` and `squeeze()`.
5. Change its shape with `reshape()`.
6. Change dimension order with `permute()`.
7. Practice broadcasting with real model tensors.

The goal is to look at `(B, S, H)` or `x[:, -1, :]` in a PyTorch training implementation and immediately understand what it means and what shape comes out.

**Best starting point:** Master sections 1–8 and exercises 1–3 before moving on to broadcasting and transformer attention shapes.
