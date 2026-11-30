"""
Task 3 - Multi-turn SFT collation with assistant-only loss mask

Given chat conversations (list of {"role", "content"}), produce a padded batch:
    input_ids      (B, T)
    attention_mask (B, T)   1 = real token
    labels         (B, T)   token id where we train, -100 elsewhere
Labels are aligned with input_ids (HF convention); the loss shifts them.

Rules:
- Train ONLY on assistant content + the end-of-turn token after it (so the
  model learns to stop). Not on system / user turns, not on role headers.
- ALL assistant turns in a multi-turn conversation are supervised.
- Truncate to max_len; drop examples with zero supervised tokens after
  truncation (they would give 0/0 or just waste compute).
- Pad to the longest sequence in the batch; pads get attention_mask 0 and
  label -100.

A tiny word-level tokenizer with chat special tokens keeps this
self-contained. With HF, the same logic is usually built from
tokenizer.apply_chat_template(..., return_assistant_tokens_mask=True) or by
tokenizing turn by turn.

Other conventions:
- rasbt ch07 custom_collate_fn: pre-shifted targets (inputs = ids[:-1],
  targets = ids[1:]); the first pad (end of text) stays a target, the rest
  become -100; optional prompt masking is an exercise.
- rlhf-book instruction_tuning: supervises only the FINAL assistant turn
  (labels = [-100] * prompt_len + response) and skips rows without targets.

Abstention: SFT data for hallucination reduction includes assistant answers
like "I don't know"; they are supervised exactly like any other answer.
"""

# %%
import torch
import torch.nn.functional as F

torch.manual_seed(0)
IGNORE = -100


# %%
# ---- Given: toy chat tokenizer ----
class ChatTokenizer:
    SPECIAL = ["<pad>", "<bos>", "<eot>", "<|system|>", "<|user|>", "<|assistant|>"]

    def __init__(self):
        self.vocab = {t: i for i, t in enumerate(self.SPECIAL)}
        self.pad_id = self.vocab["<pad>"]
        self.bos_id = self.vocab["<bos>"]
        self.eot_id = self.vocab["<eot>"]
        self.role_id = {r: self.vocab[f"<|{r}|>"] for r in ("system", "user", "assistant")}

    def encode(self, text):
        ids = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
            ids.append(self.vocab[w])
        return ids

    def decode(self, ids):
        inv = {i: t for t, i in self.vocab.items()}
        return " ".join(inv[i] for i in ids)


# ---- Solution ----
def tokenize_conversation(tok, messages):
    """
    Layout:  <bos> [<|role|> content <eot>]*
    Returns input_ids and a per-token train mask (1 = supervised).
    """
    ids, mask = [tok.bos_id], [0]
    for msg in messages:
        header = [tok.role_id[msg["role"]]]
        body = tok.encode(msg["content"]) + [tok.eot_id]
        ids += header + body
        train_on = 1 if msg["role"] == "assistant" else 0
        mask += [0] * len(header) + [train_on] * len(body)
    return ids, mask


def collate(tok, conversations, max_len=None):
    examples = []
    for conv in conversations:
        ids, mask = tokenize_conversation(tok, conv)
        if max_len is not None:
            ids, mask = ids[:max_len], mask[:max_len]
        if sum(mask) == 0:
            continue
        examples.append((ids, mask))
    assert examples, "no example has supervised tokens"

    T = max(len(ids) for ids, _ in examples)
    B = len(examples)
    input_ids = torch.full((B, T), tok.pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    labels = torch.full((B, T), IGNORE, dtype=torch.long)
    for i, (ids, mask) in enumerate(examples):
        n = len(ids)
        ids_t = torch.tensor(ids)
        input_ids[i, :n] = ids_t
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.where(torch.tensor(mask, dtype=torch.bool), ids_t, IGNORE)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def causal_lm_loss(logits, labels):
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=IGNORE
    )


# %%
# ---- Checks ----
conversations = [
    [
        {"role": "system", "content": "You are a helpful assistant ."},
        {"role": "user", "content": "What is the capital of France ?"},
        {"role": "assistant", "content": "Paris ."},
        {"role": "user", "content": "And of Germany ?"},
        {"role": "assistant", "content": "Berlin ."},
    ],
    [
        {"role": "user", "content": "Who won the 2031 world cup ?"},
        {"role": "assistant", "content": "I don't know ; that is beyond what I can verify ."},
    ],
    [
        {"role": "user", "content": "Say hi"},
        {"role": "assistant", "content": "hi"},
    ],
]

tok = ChatTokenizer()
batch = collate(tok, conversations)
ids, am, lab = batch["input_ids"], batch["attention_mask"], batch["labels"]
print("shapes:", {k: tuple(v.shape) for k, v in batch.items()})

for i in range(ids.size(0)):
    n = am[i].sum().item()
    supervised = [t for t, l in zip(ids[i, :n].tolist(), lab[i, :n].tolist()) if l != IGNORE]
    print(f"[{i}] full : {tok.decode(ids[i, :n].tolist())}")
    print(f"[{i}] train: {tok.decode(supervised)}")

# Supervised tokens == assistant contents + <eot>, for every assistant turn
for i, conv in enumerate(conversations):
    expected = []
    for m in conv:
        if m["role"] == "assistant":
            expected += tok.encode(m["content"]) + [tok.eot_id]
    got = ids[i][lab[i] != IGNORE].tolist()
    assert got == expected, (got, expected)

# Role headers, user/system content and padding are never supervised
for role_id in tok.role_id.values():
    assert (lab == role_id).sum() == 0
assert torch.all(lab[am == 0] == IGNORE)
assert torch.all(ids[am == 0] == tok.pad_id)
# Labels equal input_ids wherever they are not ignored
assert torch.equal(lab[lab != IGNORE], ids[lab != IGNORE])

# Truncation: conversation 0 has no assistant token within 14 tokens -> dropped;
# conversation 1 keeps a partially supervised answer
short = collate(tok, conversations, max_len=14)
print("examples kept with max_len=14:", short["input_ids"].size(0))
assert short["input_ids"].shape == (2, 14)
assert (short["labels"] != IGNORE).sum(dim=1).tolist() == [3, 2]

# The loss only depends on supervised positions
V = len(tok.vocab)
logits = torch.randn(*ids.shape, V)
loss = causal_lm_loss(logits, lab)
logits2 = logits.clone()
pred_positions = torch.zeros_like(lab, dtype=torch.bool)
pred_positions[:, :-1] = lab[:, 1:] != IGNORE      # position t predicts label t+1
logits2[~pred_positions] = torch.randn_like(logits2[~pred_positions])
assert torch.allclose(loss, causal_lm_loss(logits2, lab))
print(f"loss = {loss:.4f} over {(lab != IGNORE).sum().item()} supervised tokens")

print("All checks passed")
