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

For practice, the "Write this" column below lists what you would write in a
30-minute round. Where a file needs a toy model, data generator or demo loop,
it is labelled `Given` or lives in the checks; an interviewer would usually
hand you those. The checks show how to verify the result and are optional to
type out.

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

| # | Task | Area | Write this |
| --- | --- | --- | --- |
| [01](tasks/01_logprobs_cross_entropy_sft_loss.py) | Per-token log-probs, cross-entropy from scratch, masked SFT loss | Post-training | `log_softmax`, `per_token_logprobs`, `cross_entropy`, `sft_loss` |
| [02](tasks/02_multihead_causal_attention.py) | Multi-head causal self-attention with a padding mask | Architecture | `MultiHeadAttention` |
| [03](tasks/03_sft_collation_assistant_mask.py) | Multi-turn SFT collation with an assistant-only loss mask | Data | `tokenize_conversation`, `collate` |
| [04](tasks/04_rl_abstention_toy.py) | Toy RL loop: teach a policy when to abstain | RL / hallucination | `reward_fn`, the REINFORCE loop in `train` |
| [05](tasks/05_sampling_loop.py) | Sampling loop: temperature, top-k, top-p, batched EOS | Inference | `apply_top_k`, `apply_top_p`, `sample_next`, `generate` |
| [06](tasks/06_rope.py) | Rotary position embeddings (RoPE) | Architecture | `compute_rope_params`, `apply_rope` |
| [07](tasks/07_training_loop.py) | Training loop: warmup-cosine / WSD schedule, gradient accumulation, bf16, checkpoint and resume | Training | `get_lr`, `train` (accumulation, autocast, clipping), `save_checkpoint` / `load_checkpoint` |
| [08](tasks/08_kv_cache.py) | KV cache: prefill and incremental decode | Inference | cache in `MultiHeadAttention` and `GPTModel.forward`, `generate_with_cache` |
| [09](tasks/09_grpo_loss.py) | GRPO loss, with DAPO and Dr. GRPO variants | RL | `group_advantages`, `kl_k3`, `grpo_loss` |
| [10](tasks/10_dpo_ipo_simpo.py) | DPO loss, with IPO and SimPO | Preference tuning | `sequence_logps`, `dpo_loss`, `ipo_loss`, `simpo_loss` |
| [11](tasks/11_lora.py) | LoRA layer from scratch, with merge and unmerge | Fine-tuning | `LoRALinear` (forward, merge), `inject_lora` |
| [12](tasks/12_bradley_terry_reward_model.py) | Bradley-Terry reward model | RL | `bt_loss`, `RewardModel.forward` (last-token pooling) |

## Basic transformer tasks (warm-ups)

| # | Task | Write this |
| --- | --- | --- |
| [B1](tasks/b01_next_token_targets.py) | Next-token targets: shifting inputs and labels | `make_targets_explicit`, `causal_lm_loss_hf`, `GPTDatasetV1` |
| [B2](tasks/b02_causal_padding_mask.py) | Causal mask and padding mask, combined | `causal_mask`, `combined_mask`, `attention` |
| [B3](tasks/b03_multihead_split_merge.py) | Multi-head split and merge (reshape and transpose of heads) | `split_heads`, `merge_heads` |
| [B4](tasks/b04_sdpa_single_head.py) | Scaled dot-product attention, single head | `sdpa` |
| [B5](tasks/b05_stable_softmax.py) | Numerically stable softmax and log-softmax from scratch | `softmax`, `logsumexp`, `log_softmax` |
| [B6](tasks/b06_basic_training_loop.py) | Basic training loop: forward, loss, backward, optimizer step, eval | `train_one_epoch`, `evaluate` |
| [B7](tasks/b07_greedy_decoding.py) | Greedy decoding loop | `greedy_decode` |
| [B8](tasks/b08_layernorm.py) | LayerNorm from scratch | `LayerNorm` |
| [B9](tasks/b09_token_positional_embeddings.py) | Token embeddings and learned positional embeddings | `InputEmbedding` |
| [B10](tasks/b10_ffn_gelu.py) | Feed-forward network (GELU MLP) | `gelu_tanh`, `FeedForward` |
| [B11](tasks/b11_rmsnorm_swiglu_llama_block.py) | RMSNorm, SwiGLU and a Llama-style pre-norm block with GQA | `RMSNorm`, `SwiGLU`, `LlamaBlock` |
| [B12](tasks/b12_prenorm_vs_postnorm.py) | Residual connections: pre-norm vs post-norm | `PreNormBlock`, `PostNormBlock` |
| [B13](tasks/b13_decoder_block.py) | Full decoder-only GPT block and model | `MultiHeadAttention`, `TransformerBlock`, `GPTModel` |
| [B14](tasks/b14_weight_tying.py) | Weight tying between the embedding and the LM head | `TinyLM` with tied weights |
| [B15](tasks/b15_dropout_placement.py) | Dropout placement: attention weights and residual paths | dropout sites in `CausalSelfAttention`, `Block`, `TinyGPT` |

## References

The solutions follow the structure and conventions of:

- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) for
  attention, RoPE, the KV cache, the GPT model, the training loop and decoding.
- [natolambert/rlhf-book](https://github.com/natolambert/rlhf-book/tree/main/code)
  for GRPO / DAPO / Dr. GRPO, advantages, DPO / IPO / SimPO and the reward model.

Where a solution deliberately differs from these references, the docstring
says so.
