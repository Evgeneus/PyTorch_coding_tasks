# System design 2: the evaluation and release system for the router

> **Prompt:** "You have a new version of the routing model. Design the system that
> decides whether it ships. Nothing ships on vibes: production-parity evaluation with
> error bars, router-vs-router comparisons, holdouts by task family, then hold it to
> its numbers in live traffic. When production disagrees with the offline eval, find
> out why before the next ship."

The job description says: "You know the difference between a model that got better
and an eval that got easier." This doc is how you prove that in an interview. Expect
deep questions on statistics, counterfactual evaluation and online experiments.

---

## 0. How to run the 45-60 minutes

| Time | Block | What you produce |
| --- | --- | --- |
| 0-5 min | Clarify | What "better" means, what decisions the gate makes |
| 5-10 min | Requirements | Gate outputs, turnaround time, cost of running evals |
| 10-15 min | Evaluation layers | The pyramid from unit checks to long-term holdback |
| 15-25 min | Offline benchmark design | Production parity, eval sets, metrics, Pareto |
| 25-35 min | Statistics | Paired tests, clustering, seeds, power, non-inferiority |
| 35-42 min | Counterfactual evaluation on logs | IPS, doubly robust, support |
| 42-52 min | Online experiments | Shadow, A/B design, guardrails, ramp, rollback |
| 52-60 min | Offline vs online disagreement | Debugging playbook, pipeline in CI |

---

## 1. Clarifying questions (with assumptions)

1. **What does "better" mean?** *Lower cost per task at non-inferior success versus
   the current router and versus the frontier baseline, without worse wall-clock time.*
2. **What is the quality bar exactly?** *Success no more than `delta` (for example 1
   percentage point) below a frontier model, tested statistically, not by point
   estimate.*
3. **How often do we want to ship?** *Every 1-4 weeks. The offline gate should run in
   hours, not days.*
4. **What benchmark infrastructure exists?** *A rollout harness (RouterBench-class)
   that can run any model on any task with the real agent harness, plus ClickHouse
   with production records.*
5. **What does an eval run cost?** *Agent rollouts are expensive (tokens and GPU
   hours). Assume a budget per release, which forces a power calculation.*
6. **Can we randomize users online?** *Yes, by user or session, through a flag in the
   proxy.*
7. **Which outcome signals exist online?** *Override events, retries, session
   continuation, tests passed in agent sessions, accepted diffs where the harness
   reports them.*
8. **Are there segments that must never regress?** *Assume yes: specific large
   customers and task families such as "bug fix with tests".*

---

## 2. Requirements

**The gate must answer:**
- Is the candidate router **non-inferior on quality** to frontier and to the current
  router, overall and in every protected segment?
- Does it **save cost** (or time) by a statistically significant amount?
- Is it **calibrated** well enough for the decision policy?
- Are results **reproducible** (same data versions, same harness, same seeds)?

**Non-functional:**
- Offline gate in under ~6 hours of wall-clock time for a standard release.
- Every evaluation artifact versioned: eval set version, harness version, model
  versions, serving config, router version, config version.
- Results readable by non-authors: one report with point estimates, confidence
  intervals and a pass/fail per criterion.

---

## 3. The evaluation layers

```mermaid
flowchart TB
    L1["1. Sanity and unit checks<br/>feature parity, determinism, latency"] --> L2
    L2["2. Offline full-information benchmark<br/>every model on every task"] --> L3
    L3["3. Counterfactual eval on production logs<br/>IPS / doubly robust"] --> L4
    L4["4. Shadow in production<br/>decisions logged, not served"] --> L5
    L5["5. Online A/B<br/>randomized by user or session"] --> L6
    L6["6. Ramp to 100% + long-term holdback<br/>drift monitoring"]
```

Each layer is cheaper and faster than the next, and catches different failure types.
A candidate moves up only if it passes the layer below.

| Layer | Catches | Cost |
| --- | --- | --- |
| Sanity | Feature skew between training and serving, latency regressions, broken configs | Minutes |
| Offline benchmark | Quality and cost changes on known tasks, Pareto position | Hours, token spend |
| Counterfactual on logs | Behavior on the real production distribution | Minutes to hours, no spend |
| Shadow | Route share changes, latency in production, agreement with old router | Days, no user impact |
| A/B | Real user outcomes, overrides, cost per user | 1-2 weeks, some user risk |
| Holdback | Long-term effects, cumulative savings vs frontier | Ongoing |

---

## 4. Offline benchmark design

### 4.1 Production parity checklist
The benchmark result is only meaningful if the conditions match production:

- **Same harness:** same agent loop, system prompts, tools, retry policy, max steps.
- **Same serving regime:** the same concurrency levels as production. Decode speed
  and timeouts depend on load. A benchmark run on an idle fleet overstates slow
  models.
- **Same cache behavior:** prefix caching on, so cost accounting matches billing.
- **Same deadlines:** the same wall-clock limits the agent has in real use.
- **Same task mix:** benchmark tasks re-weighted to match production task-family
  shares.
- **Same model versions:** pinned provider versions; log them.

### 4.2 Eval set construction

```mermaid
flowchart LR
    A["Task sources<br/>public benchmarks, internal tasks,<br/>sampled production tasks"] --> B["Dedupe + contamination check<br/>vs training data and public web"]
    B --> C["Taxonomy labeling<br/>task family, language, difficulty"]
    C --> D["Split by time, repo and family"]
    D --> E1["Train / dev sets"]
    D --> E2["Frozen test set vN<br/>versioned, hashed"]
    D --> E3["Family holdouts<br/>never trained on"]
    E2 --> F["Re-weight to<br/>production mix"]
```

- **Task families** (example): bug fix with tests, feature implementation, refactor,
  test writing, code explanation/Q&A, shell and devops, non-code chat.
- **Holdouts by family:** at least one family is never in training, to measure
  generalization to new workloads.
- **Frozen and versioned:** a test set version never changes. New tasks go into vN+1,
  and both versions run for a while so results stay comparable.
- **Contamination:** dedupe by repo and by near-duplicate prompt embeddings between
  router training data and test data. Public benchmarks may be in model pre-training
  too, which inflates absolute scores for all models but matters less for the
  *relative* routing decision.

### 4.3 The full-information matrix
Run every candidate model (and effort level) on every task, several seeds each. This
gives a matrix `Y[task, model, seed]` of outcomes plus cost and time. From it:

- **Any router can be evaluated without new rollouts:** look up the outcome of the
  model it would choose. This makes router-vs-router comparisons cheap.
- **Baselines:** each single model, random routing at matched cost, and the **oracle**
  (cheapest model that solves each task).
- **Caveat:** for multi-step agent tasks, re-routing mid-session changes the
  trajectory, so the matrix only covers task-level decisions. Session-level policies
  with switching need real rollouts of the router in the loop.

### 4.4 Metrics

| Metric | Definition | Why |
| --- | --- | --- |
| Success rate | Share of tasks solved (graded) | Primary quality |
| Cost per task | Billed dollars incl. fresh/cached/output split | Primary efficiency |
| Cost per solved task | Total cost / tasks solved | Penalizes cheap failures |
| Wall-clock per task | Including deadline failures | Speed as correctness |
| Pareto curve | Success vs cost across the `lambda` sweep | Compares routers at all trade-offs |
| Cost at matched quality | Cost when success equals frontier - delta | The product number |
| Gap recovered | (router - weak) / (oracle - weak) at fixed cost | Normalizes for eval difficulty |
| APGR / CPT | RouteLLM's area-under-gap and call-percentage metrics | Comparable with literature |
| Calibration (ECE) | Per model, per family | Needed by the decision policy |
| Regret vs oracle | Oracle utility - router utility | Shows headroom |

```mermaid
quadrantChart
    title Cost vs success (illustrative)
    x-axis Low cost --> High cost
    y-axis Low success --> High success
    quadrant-1 Expensive and good
    quadrant-2 Target area
    quadrant-3 Cheap and weak
    quadrant-4 Avoid
    Frontier model: [0.9, 0.85]
    Cheapest OSS: [0.1, 0.45]
    Router v1: [0.4, 0.78]
    Router v2: [0.35, 0.83]
    Oracle: [0.2, 0.92]
```

### 4.5 "Better model" vs "easier eval"
- Re-run **all baselines and the oracle on the same eval version** in every report.
  If the frontier also jumped 5 points, the eval got easier (or a provider updated the
  model), not the router.
- Report **gap recovered** relative to the oracle, not only absolute success.
- Keep **frozen** test sets; never tune thresholds on the test set.
- Check that the improvement holds **per task family**, not only in aggregate
  (Simpson's paradox when the mix changes).
- Look for **grader changes**: a lenient test harness change can inflate pass rates.

---

## 5. Statistics: error bars that mean something

### 5.1 Paired comparisons
Both routers are evaluated on the same tasks, so compare them **per task**. For task
`i`, let `d_i = y_i(new) - y_i(old)`. The estimate is `mean(d)` and its standard error
is `sd(d) / sqrt(n)`. Because most tasks get the same outcome under both routers
(they often pick the same model), the paired variance is much smaller than the
unpaired one.

For binary outcomes, **McNemar's test** uses only discordant tasks:
`b` = new solves, old fails; `c` = old solves, new fails;
`chi2 = (b - c)^2 / (b + c)`.

### 5.2 Clustering
Tasks from the same repo or the same task template are correlated. Use a **cluster
bootstrap**: resample repos (clusters) with replacement, recompute the metric,
take the 2.5% and 97.5% quantiles. Ignoring clustering gives intervals that are too
narrow.

### 5.3 Seeds and agent variance
Agent rollouts are stochastic. The variance of a task's success has two parts:
between tasks and within task (across seeds). Run `k` seeds per task (for example 3)
and average per task first, then compute the paired difference across tasks. Report
how much of the variance is seed noise; if it dominates, more seeds help more than
more tasks.

### 5.4 Power calculation (do this before spending the eval budget)
Unpaired, at success rate `p = 0.6`:

```text
SE of one pass rate     = sqrt(p(1-p)/n)      = sqrt(0.24/500)  ~ 2.2 pp  (n = 500)
SE of a difference      = sqrt(2) * 2.2       ~ 3.1 pp  -> cannot detect 2 pp
n per arm for 2 pp diff at 80% power, alpha 0.05:
   n ~ 2 * (1.96 + 0.84)^2 * 0.24 / 0.02^2   ~ 9,400
```

Paired evaluation with 80% of tasks concordant cuts this a lot: only discordant tasks
carry signal. Estimate the discordance rate from the matrix and size the run from it.

### 5.5 Non-inferiority for the quality bar
The claim is not "the new router is better" but "the new router is **not worse** than
frontier by more than `delta`":

```text
H0: p_router - p_frontier <= -delta     (router is unacceptably worse)
H1: p_router - p_frontier >  -delta     (router is non-inferior)
Pass if the lower bound of the 95% one-sided CI for (p_router - p_frontier) > -delta
```

Cost savings get a normal superiority test (CI for cost difference excludes 0).

### 5.6 Multiple comparisons
Checking 7 task families x 3 metrics inflates false alarms. Use Holm-Bonferroni for
protected segments (strict) and Benjamini-Hochberg for exploratory slices.

### 5.7 Example gate criteria

| Criterion | Rule |
| --- | --- |
| Overall quality vs frontier | Non-inferior, delta = 1 pp, one-sided 95% |
| Overall quality vs current router | Non-inferior, delta = 0.5 pp |
| Protected families | Non-inferior each, delta = 2 pp, Holm-corrected |
| Cost per task | Lower than current router, CI excludes 0, or equal cost with higher quality |
| Wall-clock p50/p90 | No more than +5% |
| Calibration | ECE per model below threshold on dev set |
| Router latency p99 | <= 15 ms in load test |

---

## 6. Counterfactual evaluation on production logs

Production logs only show the outcome of the model the router chose. To evaluate a
new policy `pi_new` on old traffic logged under `pi_old`:

```text
IPS:   V_hat = (1/n) * sum_i  [ pi_new(a_i | x_i) / pi_old(a_i | x_i) ] * r_i
SNIPS: same, normalized by the sum of the weights (lower variance)
DR:    V_hat = (1/n) * sum_i [ r_hat(x_i, pi_new) + w_i * (r_i - r_hat(x_i, a_i)) ]
```

- `r_hat` is the router's own outcome model (the reward model). Doubly robust (DR)
  stays unbiased if either the propensities or `r_hat` are correct.
- **Support:** IPS only works where `pi_old` gave non-zero probability to the actions
  `pi_new` takes. A deterministic old router has no support for other models, which is
  why design 1 logs propensities and explores 1-2% of sessions.
- **Clip weights** (for example at 10-20) and report effective sample size.
- Rewards here are proxies (overrides, tests passed), so use OPE to **rank and screen**
  candidates, not as the final ship decision.

---

## 7. Online experiments

### 7.1 Shadow mode
The new router computes decisions on live traffic, logs them, and serves nothing.
Check:
- Agreement rate with the current router, and where they disagree (by family, org).
- Predicted cost and route share per model under the new router.
- Router latency and error rate under real load.
- Feature parity: the serving features match the training features (training-serving
  skew).

### 7.2 A/B test design

```mermaid
flowchart LR
    U["Eligible traffic<br/>model: auto"] --> H{"Hash(user_id)<br/>-> bucket"}
    H -->|"control"| A["Router vN"]
    H -->|"treatment"| B["Router vN+1"]
    H -->|"holdback 2%"| F["Fixed frontier model"]
    A --> M["Metrics pipeline<br/>ClickHouse"]
    B --> M
    F --> M
    M --> G["Sequential test<br/>+ guardrails<br/>+ auto-rollback"]
```

- **Unit of randomization: user (or session), never request.** Requests in one
  session share a prefix cache and a trajectory, so per-request randomization breaks
  both and contaminates the comparison.
- **Metrics hierarchy:**

| Type | Metrics |
| --- | --- |
| Primary | Cost per task (or per active user-day); success proxy (tests passed / task completed) |
| Guardrail | Override rate after Auto, retry rate, session abandonment, p90 wall-clock, error rate |
| Diagnostic | Route share per model, cache hit rate, output tokens per request, router latency |

- **Variance reduction:** CUPED using each user's pre-period cost and override rate.
  Heavy users dominate cost, so also report trimmed or per-user-averaged metrics.
- **Sequential testing:** use an always-valid method (mSPRT or alpha spending) so the
  team can look at results daily without inflating false positives.
- **Duration:** at least one full week to cover weekday/weekend patterns.
- **Ramp:** 1% -> 5% -> 25% -> 50% -> 100%, with automatic rollback if a guardrail
  crosses its threshold.

### 7.3 Long-term holdback
Keep about 2% of users on a fixed frontier model (where contracts allow it) and a few
percent on the previous router for a quarter. This measures the real cumulative
savings and catches slow quality erosion that a 1-week A/B misses. The "estimated
savings" shown in product analytics price Auto traffic at frontier list price; the
holdback is what checks that the quality side of that comparison holds.

---

## 8. When offline and online disagree

```mermaid
flowchart TB
    S["Online result differs<br/>from offline prediction"] --> Q1{"Task mix shifted?"}
    Q1 -->|"yes"| A1["Re-weight offline eval<br/>to current mix, add new families"]
    Q1 -->|"no"| Q2{"Serving regime differs?<br/>concurrency, TTFT, timeouts"}
    Q2 -->|"yes"| A2["Re-run benchmark at<br/>production concurrency"]
    Q2 -->|"no"| Q3{"Harness or prompt<br/>differences?"}
    Q3 -->|"yes"| A3["Align harness versions,<br/>system prompts, tools"]
    Q3 -->|"no"| Q4{"Cache economics differ?<br/>switching, hit rates"}
    Q4 -->|"yes"| A4["Fix cost accounting,<br/>check stickiness"]
    Q4 -->|"no"| Q5{"Labels differ?<br/>proxy vs graded success"}
    Q5 -->|"yes"| A5["Validate the online proxy<br/>against graded outcomes"]
    Q5 -->|"no"| A6["Check for bugs: training-serving<br/>skew, config version, provider model update"]
```

Write the root cause into the next release's checklist so the offline eval moves
closer to production every cycle.

---

## 9. The release pipeline in CI

```mermaid
flowchart LR
    C["Merge request:<br/>router change"] --> U["Unit tests +<br/>feature parity"]
    U --> T["Train or load<br/>candidate"]
    T --> O["Offline matrix eval<br/>+ OPE on logs"]
    O --> R["Auto-generated report<br/>CIs, gate pass/fail"]
    R --> H{"Human review"}
    H -->|"approve"| SH["Deploy to shadow"]
    SH --> AB["A/B ramp<br/>auto-rollback"]
    AB --> P["Promote to 100%<br/>registry tag"]
    H -->|"reject"| X["Back to iteration"]
```

- GitLab CI runs the cheap layers on every merge request; the expensive matrix runs
  nightly or on demand.
- The gate report is an artifact attached to the release: data versions, seeds, CIs,
  pass/fail per criterion.

---

## 10. Likely follow-ups and short answers

- **"The eval budget only covers 300 tasks. What do you do?"** Use paired evaluation,
  pick tasks where the routers disagree (stratified so the estimate stays unbiased),
  use the matrix for routers that make task-level decisions, and say clearly which
  effect size is detectable.
- **"Your A/B shows lower cost but override rate went up 0.3 pp. Ship?"** Not
  automatically. Check where overrides grew (which family, which model), whether the
  increase exceeds the guardrail, and what the overrides cost (an override to frontier
  eats part of the savings).
- **"How do you evaluate a router that switches models mid-session?"** The matrix is
  not enough; run real rollouts with the router in the loop at production
  concurrency, and use session-level randomization online.
- **"How do you avoid overfitting the router to the benchmark?"** Family holdouts,
  time splits, frozen test sets, OPE on production logs as a second opinion, and
  online validation.
- **"A provider updated its model and success jumped."** Baselines in every report
  catch it; pin versions; re-run the matrix for that model before attributing gains
  to the router.

---

## 11. Cheat sheet of things to say

- "Paired comparisons on the same tasks, clustered by repo, several seeds per task."
- "The quality claim is non-inferiority to frontier with a margin, not a point
  estimate."
- "I do the power calculation before I spend the eval budget."
- "Production logs are bandit feedback; I need logged propensities and doubly robust
  estimates."
- "Randomize by user or session, never by request, because of caches and trajectories."
- "Every report re-runs the baselines and the oracle, so an easier eval shows up as
  everyone improving."
- "A long-term holdback is what proves the savings are real."
