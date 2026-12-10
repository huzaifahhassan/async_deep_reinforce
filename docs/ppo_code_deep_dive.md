# PPO deep dive: the important parts of `ppo_continuous_action.py`

A detailed, section-by-section breakdown of the lines that make PPO work. It
leaves out the plumbing (argument parsing, seeding, TensorBoard, the
`--watch` visualiser). For the high-level map, read
[ppo_code_walkthrough.md](ppo_code_walkthrough.md) first.

- **Source:** [`pytorch/biped4/ppo_continuous_action.py`](../pytorch/biped4/ppo_continuous_action.py).
  The biped8 copy has the same code at the same line numbers.
- **Defaults used in the examples:** 1 env, `local_t_max` = 2048,
  `num_epochs` = 10, `num_minibatches` = 32 (64 samples each), γ = 0.99,
  λ = 0.95, ε = 0.2.

---

## Contents

**Part A: Setup**
1. [Environment wrappers](#1-environment-wrappers)
2. [The network](#2-the-network)

**Part B: Rollout (no learning)**

3. [Collecting data](#3-collecting-data)
4. [GAE: advantages and returns](#4-gae-advantages-and-returns)
5. [Flattening the batch](#5-flattening-the-batch)

**Part C: Update (learning)**

6. [The probability ratio](#6-the-probability-ratio)
7. [Advantage normalisation](#7-advantage-normalisation)
8. [The clipped policy loss](#8-the-clipped-policy-loss)
9. [The clipped value loss](#9-the-clipped-value-loss)
10. [Total loss and the optimiser step](#10-total-loss-and-the-optimiser-step)

**Part D: Monitoring**

11. [Diagnostics](#11-diagnostics)

**Reference**
- [PPO vs A3C at a glance](#ppo-vs-a3c-at-a-glance)
- [Symbols](#symbols)
- [The whole algorithm in eight lines](#the-whole-algorithm-in-eight-lines)

---

## How the data flows

```
            ┌──────────────── one iteration (repeats num_iterations times) ────────────────┐
            │                                                                               │
 env ──►  §3 COLLECT 2048 steps  ──►  §4 GAE  ──►  §5 flatten  ──►  §6–10 UPDATE  ──►  §11 log
          (store obs, action,         (A, R per    (shuffle-         10 epochs ×
           log π_old, V, r, done)      step)        ready)           32 minibatches
            │                                                                               │
            └───────────────────────── data thrown away, repeat ─────────────────────────────┘
```

Every section below uses the same layout:

> **Code**: the lines · **What it does** · **Why** · **vs A3C** · **Watch out**

---

# Part A: Setup

## 1. Environment wrappers

**Code**: [lines 119–126](../pytorch/biped4/ppo_continuous_action.py#L119-L126)

```python
env = gym.wrappers.RecordEpisodeStatistics(env)                                 # real episode return
env = gym.wrappers.ClipAction(env)
env = gym.wrappers.NormalizeObservation(env)
env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10), ...)
env = gym.wrappers.NormalizeReward(env, gamma=gamma)
env = gym.wrappers.TransformReward(env, lambda r: np.clip(r, -10, 10))
```

**What it does**

| Wrapper | Effect |
|---|---|
| `RecordEpisodeStatistics` | Records the **raw** episode return and length (it sits before normalisation) |
| `ClipAction` | Clamps the sampled action to the joint limits |
| `NormalizeObservation` | `obs → (obs − running_mean) / running_std` |
| clip obs ±10 | Caps the normalised observation |
| `NormalizeReward` | `r → r / running_std(discounted return)` |
| clip reward ±10 | Caps the scaled reward |

**Why**
- **Actions:** a Gaussian can sample any value, so the actions must be
  clamped to the joint range.
- **Observations:** joint angles (~0.1) and joint velocities (~10) live on
  very different scales. Normalising puts every input on the same footing
  for the tanh layers.
- **Rewards:** scaling them keeps the value targets around ~1. The value
  clip in §9 (±0.2) only makes sense at that scale.

**vs A3C**: the A3C code here has no normalisation at all.

**Watch out**
- **Replay needs the saved stats.** The network has never seen a raw
  observation. `save_checkpoint` ([line 139](../pytorch/biped4/ppo_continuous_action.py#L139))
  stores `obs_mean`/`obs_var`, and `ppo_replay.py` applies them.
- **`NormalizeReward` only divides; it doesn't subtract the mean.** The
  sign of the reward survives, so the alive bonus stays positive.
- **Two different rewards are on show:**
  - the **`--watch` reward plot** shows the *scaled* reward
  - the printed **`episode_reward`** is the *raw* return

---

## 2. The network

**Code**: [lines 155–196](../pytorch/biped4/ppo_continuous_action.py#L155-L196)

```python
self.value_net = Sequential(Linear(obs,64), Tanh, Linear(64,64), Tanh, Linear(64,1))        # V(s)
self.mean_net  = Sequential(Linear(obs,64), Tanh, Linear(64,64), Tanh, Linear(64,actions))  # μ(s)
self.log_std   = nn.Parameter(torch.zeros(1, action_size))                                  # one per joint

def run_policy_and_value(self, obs, action=None):
    dist = Normal(self.mean_net(obs), self.log_std.exp())
    if action is None:
        action = dist.sample()
    return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.value_net(obs)
```

**What it does**
- **Policy:** a Gaussian `π(a|s) = Normal(μ(s), σ)`.
- **Critic:** a separate value estimate `V(s)`.
- **`run_policy_and_value` has two modes:**
  - **without `action`:** sample a new action. This is used while collecting (§3).
  - **with `action`:** score a *given* action under the current weights. This is used while learning (§6).
- **`.sum(1)`:** the joints are independent Gaussians, so the action's
  probability is the product of the joints' probabilities, i.e. the sum of
  their logs.

**Why**

| Design choice | Reason |
|---|---|
| Separate actor and critic | A large value error can't damage the policy's features, so the two losses don't need careful balancing |
| `log_std` is a learned constant per joint | Simple and stable. Exploration shrinks by itself as the policy learns |
| Last layer of `mean_net` initialised with std = 0.01 | μ ≈ 0 at the start, so the first actions are neutral |
| `log_std` = 0 at the start | σ = 1, wide initial exploration |
| Orthogonal initialisation ([`layer_init`](../pytorch/biped4/ppo_continuous_action.py#L155)) | Well-scaled signals through the tanh layers from step 1 |

**vs A3C** (`model.py` `GaussianACNetwork`)

| | A3C | PPO |
|---|---|---|
| Body | shared by actor and critic | two separate networks |
| Width | 200 | 64 |
| σ | depends on the state (a network output) | one learned constant per joint |

---

# Part B: Rollout (no learning)

## 3. Collecting data

**Code**: [lines 278–294](../pytorch/biped4/ppo_continuous_action.py#L278-L294)

```python
for i in range(local_t_max):                                   # 2048 steps
    observations[i] = obs
    terminals[i]    = terminal                                 # did the PREVIOUS step end an episode?
    with torch.no_grad():
        action, log_prob, _, v = model.run_policy_and_value(obs)
        values[i] = v.flatten()                                # V(s_i)
    actions[i]   = action
    log_probs[i] = log_prob                                    # log π_old(a_i | s_i), frozen
    obs, reward, terminated, truncated, info = envs.step(action)
    terminal = terminated OR truncated
    rewards[i] = reward
```

**What it does**: plays 2048 consecutive steps with the current policy and
stores six things per step: obs, action, **log π_old**, V, reward and the
terminal flag.

**Why**
- **`log_probs[i]` is the snapshot of π_old.** It is never recomputed. All
  320 updates in this iteration measure how far the policy has moved
  relative to it (§6).
- **`values[i]`** is needed twice: by GAE (§4), and as the "old value" for
  the value clip (§9).
- **`no_grad`**: collecting is pure acting. Gradients are computed later,
  on demand.

**vs A3C**: A3C stores the same kinds of things in Python lists, but only
for 20 steps, and it recomputes the network outputs at update time.

**Watch out**
- **The index is offset by one.** `terminals[i]` means "is `observations[i]`
  the first state of a new episode?". So whether *step i* ended an episode
  is found in **`terminals[i+1]`**. GAE depends on this.
- **Hitting the time limit counts as falling.** `terminated OR truncated`
  cuts the bootstrap at the 400-step limit even though the robot could have
  kept going. This is a simplification inherited from CleanRL; A3C here
  makes the same one.

---

## 4. GAE: advantages and returns

**Code**: [lines 311–324](../pytorch/biped4/ppo_continuous_action.py#L311-L324)

```python
v_final = model.run_value(obs)                                  # V after the last step
running_advantage = 0
for i in reversed(range(local_t_max)):
    if i == local_t_max - 1:
        next_not_terminal, next_v = 1 - terminal, v_final
    else:
        next_not_terminal, next_v = 1 - terminals[i + 1], values[i + 1]
    td_error = rewards[i] + gamma * next_v * next_not_terminal - values[i]
    advantages[i] = running_advantage = td_error + gamma * gae_lambda * next_not_terminal * running_advantage
target_returns = advantages + values
```

**What it does**: walks backwards over the rollout and gives every step two
numbers:

| Output | Meaning | Used by |
|---|---|---|
| `advantages[i]` (A) | How much better this action was than the critic expected | the policy loss (§8) |
| `target_returns[i]` (R = A + V) | What V(s_i) *should* have been | the value loss (§9) |

**How it works, in three steps**
1. **TD error:** `δ_i = r_i + γ·V(s_{i+1}) − V(s_i)`, the one-step surprise.
2. **Accumulate:** `A_i = δ_i + (γλ)·A_{i+1}`. Unrolled, this is
   `A_i = δ_i + 0.94·δ_{i+1} + 0.94²·δ_{i+2} + …`
3. **Episode boundaries:** `next_not_terminal = 0` there. This drops the
   bootstrap *and* resets the running sum, so nothing leaks between episodes.

**Worked example** (3 steps, no episode end, γλ = 0.9405):

| i | r | V(s_i) | next V | δ | A |
|---|---|---|---|---|---|
| 2 | 1.0 | 5.0 | 5.2 (`v_final`) | 1 + 0.99·5.2 − 5.0 = **1.148** | **1.148** |
| 1 | 1.0 | 5.5 | 5.0 | 1 + 0.99·5.0 − 5.5 = **0.450** | 0.450 + 0.9405·1.148 = **1.530** |
| 0 | 1.0 | 6.0 | 5.5 | 1 + 0.99·5.5 − 6.0 = **0.445** | 0.445 + 0.9405·1.530 = **1.884** |

Step 0 gets credit for the good news found at steps 1 and 2, discounted by
how far away it was.

**Why**: λ sets how much the estimate trusts the real rewards versus the
critic.

| λ | Advantage becomes | Character |
|---|---|---|
| 0 | `δ_i` (one step, then trust V) | low variance, biased if V is wrong |
| **0.95** | a blend | the usual default |
| 1 | `(r_i + γr_{i+1} + … + γⁿV_final) − V(s_i)` | **exactly A3C's `R − V`**: unbiased, noisy |

**vs A3C**: A3C computes `R = r + γR` backwards from `V(s_20)`, then
`A = R − V`. GAE generalises that.

---

## 5. Flattening the batch

**Code**: [lines 327–332](../pytorch/biped4/ppo_continuous_action.py#L327-L332)

```python
batch_observations = observations.reshape((-1,) + obs_shape)    # [2048, N, …] → [2048·N, …]
batch_log_probs    = log_probs.reshape(-1)
...
```

**What it does**: merges the time and env dimensions into a single list of
samples.

**Why**: after GAE, each sample carries its own `A` and `R`. The time order
is no longer needed, so the samples can be shuffled into random minibatches.
A minibatch doesn't need to be a trajectory.

---

# Part C: Update (learning)

The loop structure ([lines 339–343](../pytorch/biped4/ppo_continuous_action.py#L339-L343)):

```python
for epoch in range(10):
    np.random.shuffle(batch_indices)
    for start in range(0, 2048, 64):              # 32 minibatches
        minibatch_indices = batch_indices[start:start + 64]
        ...                                       # §6 → §10 run once per minibatch
```

This gives **320 gradient steps per rollout**, all comparing against the
same frozen π_old.

## 6. The probability ratio

**Code**: [lines 345–348](../pytorch/biped4/ppo_continuous_action.py#L345-L348)

```python
_, new_log_prob, entropy, new_v = model.run_policy_and_value(batch_observations[mb], batch_actions[mb])
log_ratio = new_log_prob - batch_log_probs[mb]
ratio = log_ratio.exp()                                       # π_now(a|s) / π_old(a|s)
```

**What it does**: re-scores the old (state, action) pairs with the
*current* network and compares the result with the frozen snapshot.

| ratio | Meaning |
|---|---|
| 1.0 | unchanged |
| 1.3 | the action is now 30% more likely than when it was taken |
| 0.7 | it is 30% less likely |

**Why**
- **Importance sampling:** the data came from π_old, but we are improving
  π_now. The ratio corrects for that mismatch, and this is what makes
  reusing the data for 10 epochs valid.
- **Log space:** dividing two tiny probabilities underflows. Subtracting
  logs and then calling `exp` is safe.

**vs A3C**: there's no ratio in A3C. Each piece of data is used once, by the
same policy that collected it, so the ratio would always be 1.

**Watch out**: π_old means the policy at the **start of this iteration**.
It is not the policy from the previous minibatch, and not the initial
policy.

---

## 7. Advantage normalisation

**Code**: [lines 356–358](../pytorch/biped4/ppo_continuous_action.py#L356-L358)

```python
A = (A - A.mean()) / (A.std() + 1e-8)          # within each minibatch of 64
```

**What it does**: rescales the minibatch's advantages to mean 0 and std 1.

**Why**
- **The gradient size doesn't depend on the reward scale.** The learning
  rate means the same thing early and late in training.
- **It ranks actions within the batch.** About half become "better than
  average" and half "worse", even if the critic is biased.

---

## 8. The clipped policy loss

**Code**: [lines 361–363](../pytorch/biped4/ppo_continuous_action.py#L361-L363)

```python
unclipped_policy_loss = -A * ratio
clipped_policy_loss   = -A * clamp(ratio, 1 - ε, 1 + ε)
policy_loss = max(unclipped_policy_loss, clipped_policy_loss).mean()
```

**What it does**: implements the paper's objective `L = min(r·A, clip(r, 1−ε, 1+ε)·A)`.
The code negates both terms because PyTorch minimises, so `min` becomes `max`.

**The six cases (ε = 0.2):**

| Advantage | Ratio | Term picked | Gradient | Meaning |
|---|---|---|---|---|
| A > 0 | 1 ≤ r ≤ 1.2 | r·A | on | keep making the good action more likely |
| A > 0 | r > 1.2 | 1.2·A (constant) | **off** | moved enough, stop |
| A > 0 | r < 1 | r·A | on | drifted the wrong way, pull back |
| A < 0 | 0.8 ≤ r ≤ 1 | r·A | on | keep making the bad action less likely |
| A < 0 | r < 0.8 | 0.8·A (constant) | **off** | moved enough, stop |
| A < 0 | r > 1 | r·A | on | drifted the wrong way, pull back |

**Why**
- **Clip:** limits how much the policy can *gain* by moving any one sample,
  which keeps each update inside a trust region around π_old.
- **`min` with the unclipped term:** never hides a *loss*. A sample that
  drifted the wrong way always keeps its full gradient so it gets corrected.

**vs A3C**: A3C's policy loss is `−log π(a|s)·A`. PPO's `−r·A` has the same
gradient at r = 1; the clip is the only new idea.

**Watch out**: the clip is not a hard wall. A clipped sample has no gradient
of its own, but other samples can still drag it further through the shared
weights. §11 monitors this.

---

## 9. The clipped value loss

**Code**: [lines 366–378](../pytorch/biped4/ppo_continuous_action.py#L366-L378)

```python
value_loss_unclipped = (new_v - R) ** 2
clipped_v            = old_v + clamp(new_v - old_v, -ε, +ε)      # old_v = values from §3
value_loss_clipped   = (clipped_v - R) ** 2
value_loss = 0.5 * max(value_loss_unclipped, value_loss_clipped).mean()
```

**What it does**: trains V(s) towards `R` (from §4) with a squared error,
while limiting how far the prediction can usefully move from `old_v` in one
iteration.

**Worked example** (R = 3.0, old_v = 1.0, ε = 0.2):

| new_v | unclipped err² | clipped_v | clipped err² | `max` picks | Effect |
|---|---|---|---|---|---|
| 1.1 | 3.61 | 1.1 | 3.61 | either | normal gradient |
| 2.0 | 1.00 | 1.2 | 3.24 | clipped | **flat**: moved 1.0 towards R, but only 0.2 counts |
| 0.5 | 6.25 | 0.8 | 4.84 | unclipped | gradient on, pulls back towards R |

**Why**: it applies the policy clip's idea to the critic. The critic is not
rewarded for jumping far from the predictions that were used to compute the
advantages.

**vs A3C**: A3C uses a plain `(R − V)²`, which is what `--no-clip-value-loss`
gives here.

**Watch out**
- **ε is in value units here**, not a ratio. It is sensible only because
  rewards are normalised (§1). With raw rewards it would freeze the critic.
- **It may not help.** Andrychowicz et al. 2021 (*What Matters in On-Policy
  RL*) found value clipping often doesn't, and can hurt. Running with
  `--no-clip-value-loss` is a worthwhile experiment.
- **The `0.5`** makes the gradient of `0.5·err²` equal to `err`.

---

## 10. Total loss and the optimiser step

**Code**: [lines 380–386](../pytorch/biped4/ppo_continuous_action.py#L380-L386)

```python
total_loss = policy_loss - entropy_beta * entropy.mean() + value_loss_coef * value_loss
optimizer.zero_grad()
total_loss.backward()
clip_grad_norm_(model.parameters(), 0.5)
optimizer.step()
```

**What it does**: combines the three losses and takes one Adam step.

| Term | Coefficient | Role |
|---|---|---|
| `policy_loss` | 1 | improve the actor (§8) |
| `− entropy` | `entropy_beta` = 0 | an exploration bonus; off by default, because the learned σ already explores |
| `value_loss` | `value_loss_coef` = 0.5 | improve the critic (§9) |

**Why one combined loss?** The actor and critic share no weights, so summing
the losses is just a convenient way to update both with one `backward()`.

**vs A3C**

| | A3C | PPO |
|---|---|---|
| Optimiser | shared RMSProp across processes | Adam (eps = 1e-5), one process |
| Gradient clip | 40 | **0.5**: many small steps instead of one big one |
| Updates per 2048 env steps | ~100, each piece of data used once | **320**, each piece of data used 10 times |
| Learning-rate schedule | linear anneal | linear anneal ([lines 270–273](../pytorch/biped4/ppo_continuous_action.py#L270-L273)) |

---

# Part D: Monitoring

## 11. Diagnostics

**Code**: [lines 350–354](../pytorch/biped4/ppo_continuous_action.py#L350-L354), [392–397](../pytorch/biped4/ppo_continuous_action.py#L392-L397)

```python
approx_kl = ((ratio - 1) - log_ratio).mean()                    # how far π moved from π_old
clip_fractions += [(|ratio - 1| > ε).mean()]                     # share of samples the clip switched off
if target_kl is not None and approx_kl > target_kl: break        # optional early stop
explained_var = 1 - Var(R - V) / Var(R)                         # quality of the critic
```

**What to look for**

| Metric | Healthy | Warning sign | Likely fix |
|---|---|---|---|
| `approx_kl` | ~0.01–0.03 | > 0.05 | lower `initial_lr` or `num_epochs`, or set `--target-kl 0.02` |
| | | ≈ 0 | the policy isn't changing; raise the lr |
| `clipfrac` | ~0.1–0.3 | > 0.5 | updates too aggressive, same fixes as above |
| `explained_variance` | climbs towards 1 | ≤ 0 | the critic is useless and the advantages are noise; check the reward scale |

**Watch out**
- **`approx_kl` uses the k3 estimator `(r − 1) − log r`** (Schulman). It is
  always ≥ 0 and less noisy than the naive `−log r`.
- **`explained_var` uses the values from collection time**, so it scores the
  critic *before* this iteration's update.
- **In the `--watch` plot**, `approx_kl` and `clipfrac` rise across the
  epochs within an iteration (π drifts from the same π_old), then reset
  when the next iteration starts.

---

# Reference

## PPO vs A3C at a glance

| | A3C (this repo) | PPO (this file) |
|---|---|---|
| Steps per update | 20 | 2048 |
| Times each step is used | 1 | 10 (epochs) |
| Parallelism | 8 async worker processes | 1 process, optional vector envs |
| Advantage | n-step `R − V` | GAE (λ = 0.95) |
| Policy loss | `−log π · A` | clipped `−min(r·A, clip(r)·A)` |
| Value loss | `(R − V)²` | clipped `(R − V)²` |
| Stops the policy changing too much by | small steps only | ratio clip (+ optional `target_kl`) |
| Network | shared body, state-dependent σ | separate actor and critic, constant σ |
| Normalisation | none | observations and rewards |

## Symbols

| Symbol | Code name | Meaning |
|---|---|---|
| s, a, r | `obs`, `action`, `reward` | state, action, reward |
| π_old | `batch_log_probs` | the policy that collected the data (frozen per iteration) |
| π_now | `new_log_prob` | the policy being trained |
| r_t (ratio) | `ratio` | π_now(a\|s) / π_old(a\|s) |
| V(s) | `values`, `new_v` | the critic's estimate of the future return |
| δ | `td_error` | one-step surprise: r + γV(s') − V(s) |
| A | `advantages` | how much better than expected (GAE) |
| R | `target_returns` | A + V, the critic's target |
| γ | `gamma` | discount factor (0.99) |
| λ | `gae_lambda` | GAE blend (0.95) |
| ε | `clip_epsilon` | clip range (0.2) |

## The whole algorithm in eight lines

```
1. play 2048 steps; remember log π_old(a|s) and V(s) for each
2. walk backwards: δ = r + γV' − V;  A = δ + γλ·A_next;  R = A + V
3. shuffle; for 10 epochs × 32 minibatches:
4.     r = exp(log π_now − log π_old)
5.     policy_loss = −min(r·Â, clip(r, 0.8, 1.2)·Â)
6.     value_loss  = ½·max((V_now − R)², (V_clipped − R)²)
7.     Adam step on policy_loss + 0.5·value_loss, gradients clipped at 0.5
8. throw the data away, repeat
```
