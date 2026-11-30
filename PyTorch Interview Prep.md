# PyTorch Interview Prep

*Aleph Alpha - Senior AI Researcher, LLM post-training*

## Main tasks

| # | Task | Area | Priority | Difficulty | Why |
| --- | --- | --- | --- | --- | --- |
| 1 | Per-token log-probs, cross-entropy from scratch, masked SFT loss | Post-training | 3 | Medium | Reported Aleph Alpha question (CE without built-ins); base of SFT, DPO, GRPO; check: `F.cross_entropy` |
| 2 | Multi-head causal self-attention (padding mask) | Architecture | 3 | Hard | Reported Aleph Alpha question; check: `F.scaled_dot_product_attention` |
| 3 | Multi-turn SFT collation with assistant-only loss mask | Data | 3 | Medium | Everyday post-training work; Kolibri SFT includes abstention data |
| 4 | Toy RL loop: teach a policy when to abstain | RL / Hallucination | 3 | Medium | Shows why accuracy-only rewards make models guess; fits in 30 min |
| 5 | Sampling loop (temperature, top-k, top-p, batched EOS) | Inference | 3 | Medium | Common follow-up task and needed for rollouts |
| 6 | RoPE | Architecture | 2 | Medium | Used in every modern LLM; easy to get subtly wrong |
| 7 | Training loop (warmup-cosine / WSD schedule, grad accumulation, bf16, checkpoint/resume) | Training | 2 | Hard | Expected in practical training roles; check: `torch.optim.lr_scheduler` |
| 8 | KV cache: prefill + incremental decode | Inference | 2 | Hard | Needed for fast inference and RL rollouts |
| 9 | GRPO loss (+ DAPO / Dr. GRPO variants) | RL | 2 | Hard | Core RL post-training algorithm but heavy for short live coding |
| 10 | DPO loss (+ IPO / SimPO) | RL | 2 | Hard | Standard preference tuning; often discussed even if not fully coded |
| 11 | LoRA layer from scratch (+ merge) | Fine-tuning | 2 | Medium | Useful practical fine-tuning skill |
| 12 | Bradley-Terry reward model | RL | 1 | Medium | Background for RLHF and learned rewards |

## Basic transformer tasks (warm-ups)

| # | Task | Priority | Difficulty | Why |
| --- | --- | --- | --- | --- |
| B1 | Next-token targets: shifting inputs and labels | 3 | Easy | Off-by-one errors here silently break training |
| B2 | Causal mask + padding mask, combined | 3 | Medium | Most common source of bugs in attention code; check: SDPA `is_causal=True` |
| B3 | Multi-head split/merge (reshape and transpose of heads) | 3 | Medium | Shape handling is what interviewers watch closely; check: `nn.MultiheadAttention` |
| B4 | Scaled dot-product attention (single head) | 3 | Easy | The core operation; check: `F.scaled_dot_product_attention` |
| B5 | Numerically stable softmax and log-softmax from scratch | 3 | Easy | Underlies attention and every loss; check: `torch.softmax`, `torch.log_softmax` |
| B6 | Basic training loop in PyTorch (forward, loss, backward, optimizer step, zero_grad, eval) | 3 | Medium | Needed in almost every coding task to show the model actually learns |
| B7 | Greedy decoding loop | 3 | Easy | Simplest way to check the model generates |
| B8 | LayerNorm from scratch | 3 | Easy | Basic building block; check: `nn.LayerNorm` |
| B9 | Token embeddings + learned positional embeddings | 2 | Easy | First layer of any language model |
| B10 | Feed-forward network (GELU MLP) | 2 | Easy | Second half of every block |
| B11 | RMSNorm + SwiGLU + Llama-style pre-norm block | 2 | Medium | Standard modern decoder block; check: `nn.RMSNorm` |
| B12 | Residual connections: pre-norm vs post-norm block | 2 | Medium | Explains training stability of deep transformers |
| B13 | Full decoder-only block (attention + MLP + norms + residuals) | 2 | Hard | Unit you stack to make a decoder-only LLM |
| B14 | Weight tying between embedding and LM head | 2 | Easy | Common parameter-saving detail |
| B15 | Dropout placement (attention weights, residual paths) | 2 | Medium | Frequent "where does dropout go?" question |
