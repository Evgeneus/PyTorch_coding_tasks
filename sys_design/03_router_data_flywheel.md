# System design 3: the router's data pipeline and retraining loop

> **Prompt:** "Turn fleet data into training signal for the router: per-request
> outcomes from production, benchmark rollouts and override feedback. Categorize
> failures (infra vs task) so poisoned labels never reach the policy. Then run the
> online loop: drift monitoring and retraining."

The interviewer wants to see that you can work with millions of messy request records
in SQL (ClickHouse), define labels carefully, handle selection bias, and close the
loop from production back to a better model. Speed-aware labels and cache economics
should come up naturally.

---

## 0. How to run the 45-60 minutes

| Time | Block | What you produce |
| --- | --- | --- |
| 0-5 min | Clarify | Which decisions the data serves, volumes, label sources |
| 5-10 min | Requirements and numbers | Data volume, freshness, retention, privacy |
| 10-18 min | Architecture | Sources, event stream, ClickHouse, label and dataset builders |
| 18-30 min | Labels | Label hierarchy, credit assignment, infra vs task failures |
| 30-38 min | Bias and data quality | Selection bias, overrides, leakage, validation checks |
| 38-48 min | Training loop and drift | Dataset versioning, retrain triggers, drift metrics |
| 48-55 min | Instrumentation asks | The per-request schema to agree with platform |
| 55-60 min | Follow-ups | New model onboarding, delayed labels, privacy |

---

## 1. Clarifying questions (with assumptions)

1. **What decision does the data feed?** *The router's per-model success, length and
   speed predictions, at session start, at new user turns and on escalation (doc 1).*
2. **Volumes?** *Assume ~100-300M requests/day, ~1-3M agent sessions/day, rows of
   ~1-2 KB of metadata each (prompt text stored separately, if at all).*
3. **Which outcome signals exist?** *Benchmark grades, test results reported by the
   harness, edits accepted, session continuation, retries, manual model switches after
   Auto, explicit thumbs where available.*
4. **How quickly must new data reach the model?** *Daily features and labels are fine
   for training; drift dashboards hourly; live serving stats in seconds (platform).*
5. **Privacy?** *Customer prompts may only be used from opted-in orgs, with retention
   limits; BYOK traffic may be metadata-only.*
6. **Who owns the logging?** *Platform engineers own the proxy and event stream; I
   define which fields and labels must be recorded.*

---

## 2. Requirements

**Functional**
- Join request records, session outcomes, override events and benchmark rollouts into
  training datasets keyed by `(task or request, model, label)`.
- Classify every failure as infra, harness, task, user or unknown, and keep infra
  failures out of quality labels.
- Produce versioned, reproducible datasets and an evaluation-ready production sample.
- Monitor drift in inputs, decisions and outcomes; trigger recalibration or retraining.

**Non-functional**
- Reproducibility: any training run can be rebuilt from a dataset version hash.
- Freshness: training data at most 24 h old; labels with delays are handled explicitly.
- Cost: ClickHouse queries on hundreds of millions of rows must run in seconds to
  minutes (partitioning by day, ordering keys on org/session/time, materialized views).
- Privacy: prompt text is separated from metadata, access-controlled, and deleted on
  schedule.

**Back-of-envelope**
- 200M requests/day x 1.5 KB = ~300 GB/day raw metadata; ClickHouse compresses
  columnar data roughly 5-10x, so ~30-60 GB/day on disk. A year of metadata is in the
  tens of TB, which is fine.
- Training sets are much smaller: decisions happen per session and per user turn, so
  ~5-10M decision points per day, and we sample from those.

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph sources["Sources"]
        P["Proxy request events<br/>tokens, cache, TTFT, tps,<br/>concurrency, errors"]
        H["Harness events<br/>tool calls, tests, edits,<br/>session end"]
        O["Override events<br/>manual model switch"]
        B["Benchmark rollouts<br/>model x task x seed"]
        X["Exploration decisions<br/>with propensities"]
    end
    P --> K["Event stream"]
    H --> K
    O --> K
    X --> K
    K --> CH[("ClickHouse<br/>raw tables")]
    B --> CH
    CH --> MV["Materialized views<br/>sessions, decision points"]
    MV --> FC["Failure classifier<br/>infra / harness / task / user"]
    FC --> LB["Label builder<br/>label hierarchy + weights"]
    LB --> DS["Dataset builder<br/>splits, versioning, hashes"]
    DS --> TR["Training + calibration"]
    TR --> EV["Eval gate (doc 2)"]
    EV --> REG["Model registry"]
    REG --> RT["Router in proxy"]
    RT --> P
    CH --> DM["Drift monitoring<br/>dashboards + alerts"]
    DM -->|"trigger"| TR
```

---

## 4. Data model (ClickHouse)

### 4.1 Core tables

```sql
-- One row per LLM request through the proxy
CREATE TABLE requests
(
    ts                 DateTime64(3),
    request_id         UUID,
    session_id         String,
    turn_index         UInt16,       -- user turn within the session
    step_index         UInt16,       -- agent step within the turn
    org_id             String,
    team_id            String,
    harness            LowCardinality(String),   -- kimchi, claude_code, api, ...
    requested_model    LowCardinality(String),   -- 'auto' or explicit
    served_model       LowCardinality(String),
    reasoning_effort   LowCardinality(String),
    router_version     LowCardinality(String),
    config_version     LowCardinality(String),
    decision_point     UInt8,        -- 1 if the router made a fresh decision here
    propensity         Float32,      -- probability of the served action
    is_exploration     UInt8,
    pred_success       Float32,      -- router prediction for the served model
    input_tokens_fresh UInt32,
    input_tokens_cached UInt32,
    output_tokens      UInt32,
    ttft_ms            UInt32,
    decode_tps         Float32,
    concurrency_at_start UInt16,     -- serving concurrency on that replica
    queue_ms           UInt32,
    status_code        UInt16,
    finish_reason      LowCardinality(String),   -- stop, length, tool_calls, error, timeout
    error_class        LowCardinality(String),   -- rate_limit, upstream_5xx, timeout, ...
    cost_usd           Float64
)
ENGINE = MergeTree
PARTITION BY toDate(ts)
ORDER BY (org_id, session_id, ts);

-- Overrides: user picked a model manually after Auto served them
CREATE TABLE overrides
(
    ts            DateTime64(3),
    session_id    String,
    from_model    LowCardinality(String),
    to_model      LowCardinality(String),
    turn_index    UInt16
)
ENGINE = MergeTree
PARTITION BY toDate(ts)
ORDER BY (session_id, ts);

-- Harness outcomes per turn: tests, edits, completion
CREATE TABLE turn_outcomes
(
    ts               DateTime64(3),
    session_id       String,
    turn_index       UInt16,
    tests_run        UInt8,
    tests_passed     UInt8,
    edits_proposed   UInt16,
    edits_accepted   UInt16,
    turn_completed   UInt8,   -- agent reported done, not cut off
    user_retried     UInt8,   -- same request re-sent
    session_continued UInt8   -- user sent another turn afterwards
)
ENGINE = MergeTree
PARTITION BY toDate(ts)
ORDER BY (session_id, turn_index);
```

Design notes to mention:
- `ORDER BY (org_id, session_id, ts)` makes per-session reconstruction cheap.
- `LowCardinality` for model names and enums saves space and speeds up group-bys.
- `router_version`, `config_version`, `propensity` and `pred_success` on every row
  make offline replay and counterfactual evaluation possible.
- `concurrency_at_start` is the field that makes speed labels honest.

### 4.2 Example queries

**Decode speed as a function of load, per model** (feeds the speed model):

```sql
SELECT
    served_model,
    intDiv(concurrency_at_start, 8) * 8 AS conc_bucket,
    count()                              AS n,
    quantile(0.5)(decode_tps)            AS p50_tps,
    quantile(0.1)(decode_tps)            AS p10_tps
FROM requests
WHERE ts >= now() - INTERVAL 7 DAY
  AND status_code = 200
  AND output_tokens >= 64
GROUP BY served_model, conc_bucket
ORDER BY served_model, conc_bucket;
```

**Override rate after Auto, by served model and harness:**

```sql
WITH auto_turns AS
(
    SELECT session_id, turn_index, any(served_model) AS model, any(harness) AS harness
    FROM requests
    WHERE ts >= now() - INTERVAL 7 DAY
      AND requested_model = 'auto'
      AND decision_point = 1
    GROUP BY session_id, turn_index
)
SELECT
    a.model,
    a.harness,
    count()                                  AS turns,
    countIf(o.session_id != '') / count()    AS override_rate
FROM auto_turns AS a
LEFT JOIN overrides AS o
    ON o.session_id = a.session_id AND o.turn_index = a.turn_index + 1
GROUP BY a.model, a.harness
ORDER BY turns DESC;
```

**Infra failure share per model per hour** (alerts and label filtering):

```sql
SELECT
    toStartOfHour(ts) AS hour,
    served_model,
    countIf(error_class IN ('rate_limit', 'upstream_5xx', 'timeout', 'stream_cut')) / count()
        AS infra_failure_rate
FROM requests
WHERE ts >= now() - INTERVAL 2 DAY
GROUP BY hour, served_model
ORDER BY hour, served_model;
```

---

## 5. Labels

### 5.1 Label hierarchy
Not all signals are equally trustworthy. Use the strongest available one, and weight
by trust:

| Tier | Signal | Typical weight | Notes |
| --- | --- | --- | --- |
| 1. Verified | Benchmark grade; tests passed after the agent's change | 1.0 | Clean, but limited coverage |
| 2. Strong proxy | Edits accepted, turn completed and session continued normally | 0.6-0.8 | Validate against tier 1 where both exist |
| 3. Negative feedback | Manual override to another model right after Auto; immediate retry | 0.5 | Strong negative for the served model, weak positive for the target |
| 4. Weak proxy | Abandonment, very long loops, repeated tool errors | 0.2-0.3 | Noisy; use mostly for monitoring |
| 5. Model-judged | LLM judge on trace samples | 0.3-0.5 | Audit a sample by humans; watch for judge bias toward its own family |

Check every proxy against verified outcomes on the overlap: "when edits are accepted,
how often do tests pass?" A proxy that does not predict verified success is not used
for training.

### 5.2 Credit assignment for agent sessions
A single request inside a 300-call trajectory has no success label of its own.

```mermaid
flowchart TB
    S["Session"] --> T1["Turn 1<br/>decision point"]
    S --> T2["Turn 2<br/>decision point"]
    T1 --> R1["steps 1..40<br/>same model"]
    T2 --> R2["steps 1..120<br/>same model, maybe escalated"]
    R1 --> L1["Turn label:<br/>tests passed, no override"]
    R2 --> L2["Turn label:<br/>override at step 80"]
```

- Label at the **turn** level (between user messages), which is also where the router
  decides. Session-level labels are for evaluation.
- If an escalation happened mid-turn, split the turn into segments and label the
  pre-escalation segment as a failure for the first model.
- Cost and time labels are sums over the turn's steps, including failed attempts.

### 5.3 Infra vs task failure classification

```mermaid
flowchart TB
    F["Turn did not succeed"] --> Q1{"Any request with rate limit,<br/>5xx, timeout or cut stream?"}
    Q1 -->|"yes"| I["INFRA<br/>excluded from quality labels,<br/>counted in reliability metrics"]
    Q1 -->|"no"| Q2{"Context overflow, tool crash,<br/>harness bug, bad tool schema?"}
    Q2 -->|"yes"| HB["HARNESS<br/>excluded, reported to platform"]
    Q2 -->|"no"| Q3{"User cancelled early<br/>or changed the task?"}
    Q3 -->|"yes"| U["USER<br/>excluded or low weight"]
    Q3 -->|"no"| Q4{"Tests failed, wrong answer,<br/>loops, gave up, override?"}
    Q4 -->|"yes"| T["TASK FAILURE<br/>negative label for the model"]
    Q4 -->|"no"| UN["UNKNOWN<br/>quarantine, sample for review"]
```

- **Rules first** (error codes, finish reasons), then a **classifier** trained on a
  hand-labeled sample of traces for the ambiguous cases, with an LLM judge as a
  helper. Humans audit a weekly sample.
- **Deadline failures** (ran out of wall-clock time) are task failures *for that model
  under that load*. Keep `concurrency_at_start` so the model learns that the same model
  fails more under heavy load, instead of learning that it is just bad.
- **Overloaded-model trap:** if a model's replicas were saturated for an hour, its
  timeouts would look like quality failures. The INFRA branch removes those, and the
  infra rate dashboard flags the window.

### 5.4 Speed and cost labels
- **Decode speed** is not a property of the model alone: it depends on batch size,
  concurrency, context length and GPU type. Store all of them, fit
  `tps = f(model, concurrency, context, gpu)`, and use it both as a live feature and to
  compute counterfactual time for models that were not chosen.
- **Cost labels** use the real fresh/cached/output split from billing. For
  counterfactual cost of another model, recompute with that model's prices and the
  cache state it would have had (usually cold on a switch).

---

## 6. Bias and data quality

### 6.1 Selection bias
The router chose which model served each request, so production data over-represents
the models it already liked, on the requests it thought they were good at.
- **Exploration** (1-2% of sessions, safe candidates only) with logged propensities.
- **Inverse propensity weighting** (clipped) when training on production outcomes.
- **Benchmark matrix** as an unbiased anchor: every model on every task.

### 6.2 Override bias
Overrides come mostly from power users with strong model preferences. Normalize per
user (a user who always switches to Opus says little about a specific decision), and
weight overrides that happen right after a visible failure higher than overrides at
session start.

### 6.3 Leakage
- No feature may use information from after the decision point (outcome, output
  length, later turns).
- Split train/validation/test **by time**, and hold out whole orgs or repos, so the
  model cannot memorize a customer's repo.
- Remove near-duplicate tasks between router training data and the evaluation sets.

### 6.4 Data validation checks (run before every dataset build)

| Check | Example rule |
| --- | --- |
| Schema and nulls | `served_model` never null; `propensity` in (0, 1] for Auto traffic |
| Volume | Daily row count within +/-30% of the 7-day median |
| Distribution | Token counts, TTFT, decode speed within historical quantile bands |
| Join coverage | >= 95% of Auto turns have an outcome row within 24 h |
| Label balance | Success rate per model within expected band; sudden jumps block the build |
| Infra share | If infra failures > threshold for a model, quarantine that window |
| Price table | Cost recomputed from tokens matches billed cost within 1% |

---

## 7. Training loop

```mermaid
flowchart LR
    D["Daily dataset build<br/>version = hash of inputs"] --> V["Validation checks"]
    V -->|"pass"| C{"Trigger?"}
    V -->|"fail"| Q["Quarantine + alert"]
    C -->|"scheduled weekly"| TR["Retrain"]
    C -->|"calibration drift"| RC["Recalibrate only"]
    C -->|"new model in catalog"| NM["Onboard model:<br/>benchmark rollouts,<br/>fit model embedding"]
    C -->|"strong input drift"| TR
    TR --> G["Eval gate (doc 2)"]
    RC --> G
    NM --> G
    G -->|"pass"| SH["Shadow -> A/B -> rollout"]
    G -->|"fail"| AN["Analyze, iterate"]
```

- **Dataset versioning:** every dataset is identified by the hash of its source
  query, time window, label rules version and failure-classifier version. Training
  runs record the dataset hash, code commit and config.
- **Cadence:** recalibration daily or on drift (cheap, low risk); full retraining
  weekly or on triggers; the release cadence follows the eval gate.
- **Delayed labels:** some outcomes (tests passed, session continued) arrive hours
  later. Build datasets with a label delay window (for example 24-48 h) and never train
  on decision points whose labels are not final yet.
- **Warm start:** fine-tune from the last production model rather than retraining from
  scratch, and compare against a from-scratch run each quarter to catch accumulated
  drift.

---

## 8. Drift monitoring

| Layer | Metric | Alert example |
| --- | --- | --- |
| Inputs | Task family mix, context length distribution, harness mix, embedding-cluster shares (PSI) | PSI > 0.2 on task-family mix week over week |
| Serving | Decode tps and TTFT per model at fixed concurrency bucket | p50 tps drop > 15% |
| Decisions | Route share per model, per org; exploration share | Share of any model moves > 10 pp in a day without a release |
| Outcomes | Success proxies per model and family; override rate | Override rate +0.5 pp over 3 days |
| Calibration | ECE per model on labels from the last 7 days | ECE above threshold -> recalibrate |
| Cost | Predicted vs realized cost and output length per model | Output length bias > 20% (model update suspected) |
| Catalog | Price changes, new or deprecated models, provider version changes | Any change -> re-solve policy, consider re-eval |

When drift fires, decide which kind it is:
- **Price or catalog change:** re-solve the decision policy (config change); retrain
  only if a new model was added.
- **Serving change:** update the speed model; quality model unaffected.
- **Input drift:** check calibration on fresh labels; recalibrate, and retrain if
  ranking quality also dropped.
- **Outcome drift without input drift:** suspect a provider model update or a harness
  change; check infra and harness failure rates first.

---

## 9. Instrumentation asks for platform engineers

The per-request record should include, as first-class fields:
1. `decode_tps`, `ttft_ms`, `queue_ms`, and **concurrency at request start** on the
   serving replica.
2. Token split: fresh input, cached input, output (and reasoning tokens if separate).
3. Router fields: `router_version`, `config_version`, candidate set, per-candidate
   predictions (or a compact top-k), chosen action, **propensity**, exploration flag.
4. Session keys: `session_id`, `turn_index`, `step_index`, `decision_point` flag.
5. Error taxonomy: normalized `error_class` across providers (rate limit, 5xx, timeout,
   stream cut, context overflow, content filter).
6. Harness outcome events: tests run/passed, edits proposed/accepted, turn completed,
   retries, session end reason.
7. Experiment assignment: experiment id and arm on every request.

---

## 10. Likely follow-ups and short answers

- **"A new model joins the catalog. What data do you need?"** Benchmark matrix
  rollouts for it (all families, several seeds, at production concurrency), speed
  curves from a load test, then shadow decisions and a capped exploration share until
  production labels accumulate.
- **"Labels are delayed by a day. Does that hurt?"** Not for training if the delay
  window is respected. For monitoring, use fast proxies (override rate, retries) and
  confirm with slower labels.
- **"A customer forbids training on their data."** Exclude their prompt content, keep
  only aggregate metadata if the contract allows it, and check the router still
  performs on their traffic through evaluation on synthetic or similar public tasks.
- **"How do you know your failure classifier is right?"** Hand-label a stratified
  weekly sample, track precision/recall of the INFRA and TASK classes, and measure how
  much the router's training labels change when the classifier changes.
- **"Why not train only on benchmark data?"** Distribution shift: production tasks,
  harnesses, context lengths and load differ. Benchmarks anchor the model; production
  data adapts it.

---

## 11. Cheat sheet of things to say

- "Labels come in tiers; I only train on proxies I have validated against verified
  outcomes."
- "Infra failures are reliability metrics, not quality labels. An overloaded model is
  not a bad model."
- "Concurrency at request time is a first-class field; without it speed labels lie."
- "I label at the turn level because that is where the router decides."
- "Production data is biased by the router's own choices; exploration, propensities
  and the benchmark matrix correct for it."
- "Price changes are config, serving changes update the speed model, input drift
  triggers recalibration first and retraining if ranking degrades."
