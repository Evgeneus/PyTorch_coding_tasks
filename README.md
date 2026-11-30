# PyTorch coding tasks for LLM post-training

Self-contained PyTorch solutions to 27 short coding tasks on transformers,
training, inference and post-training (SFT, preference tuning, RL). Each task
is sized for a 30-minute live-coding round.

Every file in `tasks/` has the same layout:

1. A docstring with the task, the key formulas and notes on common pitfalls.
2. The solution.
3. Checks: comparisons against PyTorch built-ins (`F.cross_entropy`,
   `F.scaled_dot_product_attention`, `nn.MultiheadAttention`, `nn.LayerNorm`,
   `nn.RMSNorm`, `torch.optim.lr_scheduler`, ...) and small end-to-end
   training runs that show the code actually learns.

A file prints `All checks passed` when everything works.

## Running

Locally:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cd tasks
../.venv/bin/python 02_multihead_causal_attention.py
```

All files run on CPU in a few seconds (the slowest, `07` and `b12`, take about
20 s). They also run on GPU and in Google Colab: upload or paste a file into a
notebook cell. The `# %%` markers split each file into cells. On GPUs without
bf16 support (for example the Colab T4), task 7 switches to fp16 with a
`GradScaler` automatically.

Run everything:

```bash
cd tasks
for f in *.py; do ../.venv/bin/python "$f" > /dev/null && echo "PASS $f" || echo "FAIL $f"; done
```

## Main tasks

| # | Task | Area |
| --- | --- | --- |
| [01](tasks/01_logprobs_cross_entropy_sft_loss.py) | Per-token log-probs, cross-entropy from scratch, masked SFT loss | Post-training |
| [02](tasks/02_multihead_causal_attention.py) | Multi-head causal self-attention with a padding mask | Architecture |
| [03](tasks/03_sft_collation_assistant_mask.py) | Multi-turn SFT collation with an assistant-only loss mask | Data |
| [04](tasks/04_rl_abstention_toy.py) | Toy RL loop: teach a policy when to abstain | RL / hallucination |
| [05](tasks/05_sampling_loop.py) | Sampling loop: temperature, top-k, top-p, batched EOS | Inference |
| [06](tasks/06_rope.py) | Rotary position embeddings (RoPE) | Architecture |
| [07](tasks/07_training_loop.py) | Training loop: warmup-cosine / WSD schedule, gradient accumulation, bf16, checkpoint and resume | Training |
| [08](tasks/08_kv_cache.py) | KV cache: prefill and incremental decode | Inference |
| [09](tasks/09_grpo_loss.py) | GRPO loss, with DAPO and Dr. GRPO variants | RL |
| [10](tasks/10_dpo_ipo_simpo.py) | DPO loss, with IPO and SimPO | Preference tuning |
| [11](tasks/11_lora.py) | LoRA layer from scratch, with merge and unmerge | Fine-tuning |
| [12](tasks/12_bradley_terry_reward_model.py) | Bradley-Terry reward model | RL |

## Basic transformer tasks (warm-ups)

| # | Task |
| --- | --- |
| [B1](tasks/b01_next_token_targets.py) | Next-token targets: shifting inputs and labels |
| [B2](tasks/b02_causal_padding_mask.py) | Causal mask and padding mask, combined |
| [B3](tasks/b03_multihead_split_merge.py) | Multi-head split and merge (reshape and transpose of heads) |
| [B4](tasks/b04_sdpa_single_head.py) | Scaled dot-product attention, single head |
| [B5](tasks/b05_stable_softmax.py) | Numerically stable softmax and log-softmax from scratch |
| [B6](tasks/b06_basic_training_loop.py) | Basic training loop: forward, loss, backward, optimizer step, eval |
| [B7](tasks/b07_greedy_decoding.py) | Greedy decoding loop |
| [B8](tasks/b08_layernorm.py) | LayerNorm from scratch |
| [B9](tasks/b09_token_positional_embeddings.py) | Token embeddings and learned positional embeddings |
| [B10](tasks/b10_ffn_gelu.py) | Feed-forward network (GELU MLP) |
| [B11](tasks/b11_rmsnorm_swiglu_llama_block.py) | RMSNorm, SwiGLU and a Llama-style pre-norm block with GQA |
| [B12](tasks/b12_prenorm_vs_postnorm.py) | Residual connections: pre-norm vs post-norm |
| [B13](tasks/b13_decoder_block.py) | Full decoder-only GPT block and model |
| [B14](tasks/b14_weight_tying.py) | Weight tying between the embedding and the LM head |
| [B15](tasks/b15_dropout_placement.py) | Dropout placement: attention weights and residual paths |

## References

The solutions follow the structure and conventions of:

- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) for
  attention, RoPE, the KV cache, the GPT model, the training loop and decoding.
- [natolambert/rlhf-book](https://github.com/natolambert/rlhf-book/tree/main/code)
  for GRPO / DAPO / Dr. GRPO, advantages, DPO / IPO / SimPO and the reward model.

Where a solution deliberately differs from these references, the docstring
says so.
