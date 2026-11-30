# System design 1: the Auto Router decision model

> **Prompt:** "Design the router behind `model: auto`. For every request it picks which
> model serves it. The catalog has eight open-source models whose input prices span
> more than 20x, cached input is up to 50x cheaper than fresh input, frontier models
> are available on customers' own keys, and a coding agent can fire hundreds of
> requests per task. The target is frontier-level task success at a fraction of the
> token cost."

This is the most likely prompt for the Senior Applied ML Engineer (Model Router)
role. The interviewer cares most about how you frame the prediction problem and the
objective, and how you handle cost, speed and uncertainty. The proxy and serving
fleet belong to platform engineers, so cover them only as much as the model needs.

---

## 0. How to run the 45-60 minutes

| Time | Block | What you produce |
| --- | --- | --- |
| 0-5 min | Clarify | Scope, traffic shape, latency budget, success definition |
| 5-10 min | Requirements and numbers | Functional and non-functional requirements, back-of-envelope |
| 10-15 min | High-level architecture | Request path diagram, where the router sits |
| 15-25 min | Problem formulation | What we predict, the objective, the decision rule |
| 25-35 min | Model and features | Baseline, main model, training data, calibration |
| 35-45 min | Serving and deployment | Latency budget, fallbacks, exploration, config vs weights |
| 45-55 min | Evaluation and rollout | Offline gate, shadow, A/B (pointer to doc 2) |
| 55-60 min | Failure modes, extensions | Drift, new models, budgets, what I'd do next |

Say the plan out loud at the start, then follow it. Draw the architecture early and
keep coming back to it.

---

## 1. Clarifying questions (with the assumptions I'd state)

Ask these, then commit to assumptions so the interview keeps moving.

**Traffic and product**
1. What share of traffic is single-turn chat/API and what share is agentic coding
   sessions? *Assume most tokens come from agent sessions (Kimchi Coding, Claude Code
   harness), with many short API calls on top.*
2. Peak requests per second, and how many requests in a typical agent task?
   *Assume about 2-5k RPS at peak and 50-500 requests per agent task.*
3. Do we route each request independently, or can we keep a session on one model?
   *Assume we may hold state per session.*
4. Who is the user of the decision: the end developer, or an org admin with a budget?
   *Both. Developers feel quality and speed, admins feel spend.*

**Constraints**
5. How much latency can the router add? *Assume p99 <= 15 ms added on the request
   path, with a hard timeout and a fallback model.*
6. Hard constraints: per-org/team allowlists, vision, context window, tool-calling
   support, data residency, bring-your-own-key (BYOK) providers? *All exist and are
   applied as filters before scoring.*
7. Are there budgets the router must respect (per key, team, org)? *Yes, budgets
   exist in the product. Assume a soft monthly budget can shift the trade-off.*

**Definition of success**
8. What does "frontier-level task success" mean, measured how? *Pass rate on a
   production-parity benchmark (tests pass, task graded), compared against a frontier
   baseline such as Opus/Sonnet, plus online proxies.*
9. What is the cost metric? *Billed dollars per completed task, with fresh input,
   cached input and output tokens priced separately.*
10. Does wall-clock time matter? *Yes. On deadline-bound agent work a slower model
    completes fewer steps, so speed changes success, not just latency.*

**Data**
11. What labeled data exists today? *Benchmark rollouts where every model ran every
    task (RouterBench-style matrix), per-request production records in ClickHouse,
    and "user switched model after Auto" override events.*
12. Can production prompts be used for training? *Assume yes for opted-in orgs,
    with retention limits. BYOK traffic may be excluded.*

---

## 2. Requirements

**Functional**
- Input: an OpenAI- or Anthropic-compatible request with `model: auto`, plus caller
  identity (org, team, key) and session context.
- Output: a model, a reasoning effort level, and optionally a fallback chain.
- Respect hard filters: allowlist, modality, context length, tool support, provider
  availability.
- Explain each decision afterwards: log the scores, chosen model, alternatives and
  router version for analytics and debugging.

**Non-functional**
- Added latency p99 <= 15 ms; the router must never block a request (timeout leads to
  the default model).
- Availability at least as high as the proxy itself: the router is in the critical path.
- Decisions are reproducible from logs (same version + same features = same decision,
  apart from logged exploration randomness).
- Prices, budgets, allowlists and trade-off weights change without retraining.
- New models can be added within days, not a full retrain cycle.

**Back-of-envelope**
- 5k RPS x 1 router inference per request = 5k inferences/s. A ~30-100M parameter
  encoder over 512 tokens takes a few ms on a GPU with dynamic batching, or ~5-10 ms
  on CPU with ONNX/int8. A handful of GPU replicas, or CPU pods with autoscaling, is
  enough.
- Cost of a wrong decision vs cost of the router: one routed request saves cents,
  the router inference costs a fraction of a cent, so a slightly bigger router is
  fine if it is more accurate. Its latency is the real constraint.
- **Switching cost example** (illustrative prices): an agent session at 100k context
  tokens. Staying on model A with a warm prefix cache: 100k x $0.02/M = $0.002 per
  step. Switching to model B means paying the prefill fresh: 100k x $1/M = $0.10, about
  50x more for that step, plus extra time to first token. A switch only pays off if the
  remaining steps save more than that.
- **Speed example**: a task with a 10-minute wall-clock budget, 1,000 output tokens
  per step. At 90 tok/s a step takes ~11 s of decoding, at 30 tok/s ~33 s. The slow
  model gets about a third of the steps, so its success under the deadline is lower
  even if its per-step quality is the same.

---

## 3. High-level architecture

```mermaid
flowchart LR
    C["Client / harness<br/>model: auto"] --> P["Proxy<br/>auth, budgets, allowlist"]
    P --> F["Feature assembly"]
    S[("Session state<br/>current model, cache warmth,<br/>failures, overrides")] --> F
    L[("Live fleet stats<br/>concurrency, TTFT,<br/>decode tok/s per model")] --> F
    F --> R["Router model<br/>per-model predictions"]
    R --> D["Decision policy<br/>constraints + utility"]
    K[("Config<br/>prices, lambda, epsilon,<br/>exploration rate")] --> D
    D -->|"model + effort"| P
    P --> M1["OSS models on<br/>Kimchi fleet"]
    P --> M2["Frontier models<br/>on customer keys"]
    P -.->|"async log"| Q["Event stream"]
    Q --> CH[("ClickHouse<br/>request records")]
    CH --> T["Training + eval<br/>pipelines"]
    T -->|"new version<br/>after gate"| R
```

Points to say while drawing:
- The proxy, streaming and fleet are platform-owned. I own the **router model**, the
  **decision policy**, and what gets **logged**.
- Predictions and the policy are separate boxes on purpose. The model predicts
  quality, length and speed. The policy turns predictions plus prices, budgets and
  weights into a choice. A price change becomes a config change, not a retrain.
- Everything the router saw and decided is logged, including the propensity of the
  chosen action, so we can evaluate counterfactual policies later.

---

## 4. Problem formulation

### 4.1 Action space
An action is a pair `(model m, reasoning effort e)` from the feasible set
`A(x) = { (m, e) : m allowed for caller, supports modality, context fits, ... }`.

### 4.2 What we predict for each candidate action
For request (or task) `x` and action `a`:

| Quantity | Symbol | Why |
| --- | --- | --- |
| Probability of success | `p(x, a)` | Quality: task solved, tests pass, answer correct |
| Output tokens | `n_out(x, a)` | Output tokens dominate cost on reasoning models, and drive decode time |
| Input tokens split | `n_fresh, n_cached` | Cached input is up to 50x cheaper; depends on session state |
| Time to first token | `ttft(x, a, load)` | Prefill time, much lower with a prefix-cache hit |
| Decode speed | `tps(a, load)` | Depends on current serving concurrency, not a constant per model |

Expected cost:

```text
cost(x, a) = n_fresh * price_in(a) + n_cached * price_cached(a) + E[n_out] * price_out(a)
```

Expected wall-clock time for a step:

```text
time(x, a) = ttft(x, a, load) + E[n_out] / tps(a, load)
```

### 4.3 The objective
Two equivalent ways to state it. Pick the constrained one in the interview because it
matches the product promise ("quality never below frontier").

**Constrained (preferred):**

```text
choose a* = argmin_a  cost(x, a)
            subject to  LCB[p(x, a)] >= p(x, frontier) - epsilon
                        time(x, a)  <= deadline budget (if any)
```

`LCB` is a lower confidence bound, so uncertainty makes us more conservative.
`epsilon` is the allowed quality gap, set by product, for example 1 percentage point.

**Scalarized utility (useful for Pareto curves):**

```text
U(x, a) = V * p(x, a) - lambda * cost(x, a) - mu * time(x, a)
```

Sweeping `lambda` traces the cost-quality Pareto front. `lambda` can also be tuned per
org to hit a budget (see section 9).

### 4.4 Why naive cost-per-token is wrong
- It ignores **output length**: a cheap model that thinks for 8k tokens can cost more
  than an expensive model that answers in 500.
- It ignores **cache economics**: switching models mid-session throws away the warm
  prefix.
- It ignores **speed as correctness**: on deadline-bound agent work, a slow model does
  less work, so success drops.
- It ignores **retries**: a cheap model that fails and gets retried, or makes the user
  override to a frontier model, costs both models.

### 4.5 Decision granularity for agent sessions
Routing every tool call independently is a mistake: it destroys the prefix cache and
gives an inconsistent agent. Make decisions at **decision points**:

```mermaid
stateDiagram-v2
    [*] --> SessionStart
    SessionStart --> Routed: full routing decision
    Routed --> ToolLoop: agent steps
    ToolLoop --> ToolLoop: stay on model, reuse cache
    ToolLoop --> NewUserTurn: user sends a new message
    ToolLoop --> FailureSignal: tests fail, tool errors, loops
    NewUserTurn --> Routed: re-route with switch cost
    FailureSignal --> Escalate: switch to stronger model
    Escalate --> ToolLoop
    ToolLoop --> [*]: task done
```

At a re-route decision, switching from current model `a` to `b` happens only if:

```text
U_remaining(b) - U_remaining(a) > switch_cost(a -> b)
switch_cost = context_tokens * (price_in(b) - price_cached(a)) + lambda_time * extra_prefill_time
```

Add hysteresis (a margin) so the router does not flip back and forth.

---

## 5. Data for training

| Source | What it gives | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Benchmark rollouts (RouterBench-class harness) | Outcome of **every** model on **every** task | Clean, graded labels; full information; no selection bias | Distribution differs from production; small; can be contaminated |
| Production request records (ClickHouse) | Tokens, cache hits, TTFT, decode speed, concurrency, errors, finish reason | Real distribution, huge volume | Only the chosen model's outcome is observed (bandit feedback); success labels are proxies |
| Override signals | User switched model after an Auto decision | Direct negative signal on the decision | Biased toward power users; a switch is not always about quality |
| Outcome proxies | Tests passed, edits accepted, session continued, retries, abandonment | Closer to what users experience | Noisy and delayed; need credit assignment |
| Exploration traffic | Randomized decisions with logged propensities | Enables unbiased counterfactual estimates | Costs money and some quality; must be capped |

Infra failures (timeouts, rate limits, 5xx, truncated streams) must be separated from
task failures before anything becomes a label. That pipeline is design 3.

---

## 6. Features

| Group | Examples | Notes |
| --- | --- | --- |
| Prompt content | Embedding of the latest user turn and system prompt; language; code vs prose; presence of stack traces, diffs, test output | Truncate to the last ~512-1k tokens for latency |
| Request shape | Total context length, number of messages, number of tools defined, images present, requested max tokens | Cheap and strong |
| Session state | Turn index, steps so far, current model, prefix-cache warmth, failures so far, previous overrides in session | Key for agentic routing |
| Harness / client | Kimchi Coding vs Claude Code vs raw API; task type hints in the system prompt | Different harnesses need different capabilities |
| Caller priors | Org/team historical override rate, preferred models, budget pressure | Use with care: risk of memorizing orgs; regularize |
| Live serving | Concurrency, queue depth, recent TTFT and decode tok/s per model | Real-time feature from platform; drives speed predictions |
| Model descriptors | Price, size, context window, benchmark scores by task family | Lets the model generalize to new models |

Features I would **not** use as model inputs: raw customer identifiers as one-hot
(memorization, privacy), and anything only known after the response (leakage).

---

## 7. Modeling

### 7.1 Ladder of approaches (say this, then pick)

| Step | Approach | Why it exists |
| --- | --- | --- |
| v0 | Rules: long prompt -> fast default, images -> vision model, otherwise mid-tier | Baseline and fallback; this is roughly what the public docs describe for edge cases |
| v1 | Gradient-boosted trees on handcrafted features, one success model per candidate | Fast, strong on tabular features, easy to debug |
| v2 | kNN over prompt embeddings against the benchmark matrix | Simple, works with little training, used in RouterBench-style baselines |
| v3 | Matrix factorization of (prompt, model) success, as in RouteLLM | Shares strength across models, handles a new model with few rollouts |
| **v4 (target)** | **Shared encoder + per-model heads (multi-task), with model embeddings** | One forward pass scores all models; predicts success and output length together |
| v5 | Contextual bandit on top (Thompson sampling / LinUCB on the last layer) | Learns online from production; principled exploration |

### 7.2 Target architecture

```mermaid
flowchart TB
    X1["Latest turn + system prompt<br/>(truncated tokens)"] --> ENC["Small text encoder<br/>~30-100M params"]
    X2["Tabular features<br/>length, session, harness, load"] --> MLP1["Feature MLP"]
    ENC --> H["Request representation h(x)"]
    MLP1 --> H
    ME["Model embedding e(m)<br/>learned + descriptors"] --> J["Interaction<br/>h(x) combined with e(m)"]
    H --> J
    J --> O1["Success logit<br/>p(x, m)"]
    J --> O2["Output length<br/>log-normal mean and variance"]
    J --> O3["Uncertainty<br/>ensemble spread"]
```

- **Success head:** binary cross-entropy. On benchmark data every `(x, m)` pair is
  labeled. On production data only the chosen model is labeled, so mask the other
  heads and weight by inverse propensity (clipped) to correct selection bias.
- **Output length head:** regression on `log(n_out)` (Gaussian on the log scale), or
  quantile regression to also get p90 length for deadline checks.
- **Model embedding:** a learned vector per model plus a projection of its
  descriptors (price, size, benchmark profile). A new model starts from its descriptor
  projection and a few hundred benchmark rollouts, then fine-tunes its learned part.
- **Speed model:** a separate, small tabular model built with platform telemetry:
  `tps = f(model, concurrency, context length, GPU type)`. It changes on a different
  schedule (fleet changes) than the quality model.
- **Reasoning effort:** treat `(model, effort)` as separate arms that share the model
  embedding plus an effort embedding.

### 7.3 Training recipe
1. Pre-train heads on the benchmark matrix (full information, clean labels).
2. Fine-tune on production outcomes with IPS weighting and with infra failures
   removed.
3. Add override events as extra negative labels for the chosen model, with a lower
   weight than verified outcomes.
4. Split by **time** and hold out **task families and repos**, so evaluation measures
   generalization and not memorization.
5. Train a small ensemble (3-5 seeds) to get an uncertainty estimate.

### 7.4 Calibration
The policy compares probabilities **across models**, so they must be calibrated per
model, not just ranked well.
- Temperature scaling or isotonic regression per model head on a fresh held-out set.
- Track expected calibration error (ECE) per model and per task family.
- Re-calibrate more often than you retrain: calibration drifts first when traffic
  changes.

### 7.5 Abstention and safe escalation
- If the ensemble spread is high, or the lower confidence bound of the cheap model is
  below the threshold, **send it to the strong model**. Defaulting to quality is the
  safe failure mode for this product.
- **Conformal risk control:** on a calibration set, choose the decision threshold so
  that the expected quality loss compared with frontier stays below `epsilon` with a
  finite-sample guarantee. This makes "quality never dips below frontier" a measured,
  tunable property.
- **Cascades with verifiers:** coding agents produce their own checks (tests, linters,
  compiler errors). Start cheap, escalate on a failed check. Count the cost of the
  failed attempt in the objective.

---

## 8. Serving and deployment

### 8.1 Request-path latency budget (p99)

| Step | Budget |
| --- | --- |
| Session state lookup (in-memory / Redis) | 1 ms |
| Feature extraction and tokenization (truncated) | 2 ms |
| Encoder inference (GPU with micro-batching, or CPU ONNX int8) | 5-8 ms |
| Heads for all candidates + policy | < 1 ms |
| Slack | 3 ms |
| **Total** | **<= 15 ms** |

### 8.2 Request flow with fallbacks

```mermaid
sequenceDiagram
    participant C as Client
    participant P as Proxy
    participant R as Router service
    participant M as Chosen model
    C->>P: request, model=auto
    P->>P: auth, budget check, allowlist filter
    alt prompt very long or no candidates scorable
        P->>M: fast default model
    else normal path
        P->>R: features + candidate set (timeout 15 ms)
        alt router answers in time
            R-->>P: model, effort, scores, propensity
        else timeout or error
            P->>P: use default model
        end
        P->>M: forward request
    end
    M-->>C: stream response
    P-)P: async log decision, scores, version, outcome
```

### 8.3 Deployment units
- **Weights** (router model) are versioned artifacts in a model registry, deployed
  through GitLab CI only after the evaluation gate in doc 2 passes.
- **Config** (prices, `lambda`, `epsilon`, exploration rate, allowlists, defaults) is
  hot-reloaded separately and versioned. Changing a price must not need a model
  release.
- **Shadow mode** is built into the router service: it can run version N+1 next to N,
  log both decisions and serve only N.
- **Per-request logging:** router version, config version, candidate set, all
  predicted values, chosen action, propensity, and whether it was an exploration
  action.
- **Scaling:** stateless router pods behind the proxy, autoscaled on RPS; session state
  lives in a shared store.

### 8.4 Exploration
- 1-2% of eligible **sessions** (not requests) get a randomized choice among *safe*
  candidates (those whose lower confidence bound is near the threshold).
- Never explore to models predicted to be clearly bad, and never on customers that
  opted out.
- Log the propensity of each action. This makes off-policy evaluation possible.
- Treat exploration cost as a budget line ("the price of learning"), reviewed monthly.

---

## 9. Budgets and the cost-quality knob

An org with a monthly budget `B` wants the best quality within it. Treat `lambda` as a
Lagrange multiplier per org, updated online:

```text
lambda_org <- max(0, lambda_org + eta * (spend_rate_org - B / period))
```

When spend runs hot, `lambda` rises and the router picks cheaper models. When there is
headroom, it relaxes toward pure quality. Hard budget stops stay in the proxy (platform
enforcement). The router only shifts the trade-off.

---

## 10. Evaluation and rollout (summary, details in doc 2)

- **Offline:** production-parity benchmark, paired router-vs-router comparison, error
  bars, holdouts by task family, Pareto curves against best single model and oracle.
- **Counterfactual on production logs:** inverse propensity scoring / doubly robust
  estimates, using the exploration data.
- **Online:** shadow, then A/B randomized by user or session, guardrails on override
  rate, success proxies, cost per user and p95 wall-clock. Ramp 1% -> 5% -> 25% -> 100%.
- **Long-term holdback:** a small share keeps a fixed frontier model so we can verify
  that "estimated savings" do not come with hidden quality loss.

---

## 11. Monitoring

| Signal | Why |
| --- | --- |
| Route share per model, per org | Sudden shifts mean drift or a bug |
| Override rate after Auto | Most direct user-facing quality signal |
| Success proxies per model and task family | Quality by segment |
| ECE of success predictions on fresh labels | Calibration drift comes before accuracy loss |
| Predicted vs actual cost and output length | Detects length-model drift (new model versions think longer) |
| Router latency p50/p99, timeout rate, fallback rate | The router must not hurt the request path |
| Cache hit rate in routed sessions | Detects stickiness bugs |

---

## 12. Failure modes and how the design handles them

| Failure | Mitigation |
| --- | --- |
| Router service down or slow | Hard timeout, default model, alert |
| Overloaded model looks "bad" in labels | Infra vs task failure labels (doc 3), concurrency as a feature |
| A provider silently updates a model | Monitor per-model success and length drift; pin versions where possible |
| New model added | Descriptor embedding + benchmark rollouts + shadow before routing to it |
| Router learns "always cheap" on easy-looking prompts that hide hard tasks | Session-level failure signals, escalation, LCB-based constraint |
| Feedback loop: the router never picks model X, so never learns X improved | Exploration with propensities, periodic benchmark re-runs |
| Prompt injection trying to steer routing ("use the best model") | Router features ignore instruction text about model choice; hard constraints are not model outputs |

---

## 13. Likely follow-ups and short answers

- **"Add a new model by Friday."** Run the benchmark matrix on it, fit its model
  embedding from descriptors plus rollouts, recalibrate its head, shadow it, then
  allow a capped route share and widen it as online data arrives.
- **"Cut router latency from 15 ms to 3 ms."** Distill the encoder into a smaller one,
  cache embeddings per session (only the new turn changes), skip scoring inside a tool
  loop (decisions only at decision points), or move to a tabular-only model for most
  traffic.
- **"Why not just use an LLM to pick the model?"** Too slow and too expensive per
  request, hard to calibrate. Useful offline as a labeler or for failure categorization.
- **"Quality dropped 3 points in production this week."** Check task mix shift,
  per-model infra error rates, provider model changes, calibration on fresh labels,
  and whether a config change (prices, `lambda`) shipped. Doc 2 has the playbook.
- **"How do you know you are saving money and not just losing quality?"** Paired
  offline evaluation against frontier, non-inferiority tests, and a long-term
  online holdback on the frontier model.

---

## 14. Cheat sheet of things to say

- "Routing is prediction plus a decision rule. I keep them separate so prices and
  budgets are config."
- "Cost depends on output length and cache state, not just price per token."
- "On deadline-bound agent work, speed is correctness: a 3x slower model completes a
  third of the steps."
- "I decide at session start, at new user turns and after failure signals, not on
  every tool call, because switching throws away the prefix cache."
- "Probabilities must be calibrated per model because the policy compares them across
  models."
- "Under uncertainty, I escalate. Over-spending a little is recoverable; a failed task
  is not."
- "I log propensities from day one so I can evaluate new policies on old traffic."
