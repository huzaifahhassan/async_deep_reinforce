# PPO code walkthrough: `ppo_continuous_action.py` in chunks

A high-level map of [`pytorch/biped4/ppo_continuous_action.py`](../pytorch/biped4/ppo_continuous_action.py)
(CleanRL's single-file PPO, pointed at the 4-joint biped), compared with the
A3C code in the same folder. Read this first, then go deep chunk by chunk.

The file is about 360 lines, but it's really 8 chunks. Chunks 1–3 are setup
and are similar to the A3C code. Chunks 4–8 are one big loop that repeats every
iteration.

Variable names follow the A3C code wherever the same idea exists there
(`global_t`, `local_t_max`, `parallel_size`, `v`, `log_std`, `policy_loss`,
`total_loss`, ...). PPO-only ideas get plain descriptive names. The
[renaming table](#renaming-table-cleanrl--this-file) at the end maps each name
back to the original CleanRL one.

## The big picture

```
repeat:
   1. COLLECT  – play 2048 steps with the current policy, record everything   (no learning)
   2. JUDGE    – work out, for each step, "was that action better than expected?"
   3. LEARN    – reuse those 2048 steps 10 times, in small shuffled minibatches,
                 nudging the policy – but clip so it can't move too far
   throw the data away, go again
```

How this differs from A3C:

- **When learning happens:** A3C plays 20 steps, learns once, then throws the
  data away, and 4 workers do this at the same time. PPO plays 2048 steps, then
  learns from them 10 times over.
- **Why no asynchrony:** PPO doesn't need it. The clip is what makes reusing the
  data safe.

## The chunks

### Setup (run once)

| # | Chunk | Lines | What it does | A3C equivalent |
|---|---|---|---|---|
| 1 | **Settings** (`Args`) | [34–100](../pytorch/biped4/ppo_continuous_action.py#L34-L100) | Every hyperparameter in one place; `tyro` turns each one into a `--flag` (e.g. `--max-global-time-step`) | `constants.py` |
| 2 | **Environment wrappers** (`make_env`) | [103–120](../pytorch/biped4/ppo_continuous_action.py#L103-L120) | Wraps the biped env in layers: clip actions, normalise observations and rewards to a sensible scale, record episode returns | `gym.make(ENV_ID)` in `worker.py`, which has no normalisation |
| 3 | **The network** (`PPOGaussianACNetwork`) | [123–164](../pytorch/biped4/ppo_continuous_action.py#L123-L164) | Two separate small networks: `mean_net` (Gaussian mean) and `value_net` (V(s)). `log_std` is one learnable number per joint, which doesn't depend on the state | `GaussianACNetwork` in `model.py`, which has a shared body and a std that depends on the state |
| — | **Startup** | [167–228](../pytorch/biped4/ppo_continuous_action.py#L167-L228) | Works out batch sizes, seeds, creates the envs, the Adam optimiser and empty storage arrays (`observations`, `actions`, `log_probs`, `rewards`, `terminals`, `values`) | `train.py` setup |

### The training loop (every iteration)

| # | Chunk | Lines | What it does | A3C equivalent |
|---|---|---|---|---|
| 4 | **Learning-rate decay** | [231–234](../pytorch/biped4/ppo_continuous_action.py#L231-L234) | Linearly shrinks `lr` from `initial_lr` towards 0 | `anneal_learning_rate` |
| 5 | **Collect a rollout** | [236–261](../pytorch/biped4/ppo_continuous_action.py#L236-L261) | Plays `local_t_max` (2048) steps. At each step it stores the obs, the action, **the `log_prob` of that action under the current policy**, `v`, the reward and `terminal`. No gradients | the `for i in range(LOCAL_T_MAX)` loop |
| 6 | **Advantages (GAE)** | [263–277](../pytorch/biped4/ppo_continuous_action.py#L263-L277) | Walks backwards through the 2048 steps and scores each action: "how much better than the critic expected?" Bootstraps from `v_final` | the backward `R = r + γR` loop, which is the n-step version |
| 7 | **Learn: the PPO update** | [279–340](../pytorch/biped4/ppo_continuous_action.py#L279-L340) | `num_epochs` (10) × `num_minibatches` (32) shuffled minibatches of 64 steps. For each minibatch it computes the **ratio** of new to old policy, the **clipped** `policy_loss`, the clipped `value_loss` and the entropy, adds them into `total_loss`, then takes one Adam step | `step_loss` → `total_loss.backward()` → `optimizer.step()` |
| 8 | **Diagnostics** | [342–356](../pytorch/biped4/ppo_continuous_action.py#L342-L356) | Logs to TensorBoard: losses, approx KL (how far the policy moved), clipfrac (how often the clip fired), explained variance (how good the critic is) | the `print`s in `worker.py` |

After the loop, [line 358](../pytorch/biped4/ppo_continuous_action.py#L358) onward saves the model.

## Where the new ideas live

- **Chunk 5** records `log_probs`. That snapshot of the old policy is what lets
  chunk 7 measure how far the policy has moved.
- **Chunk 6** uses GAE, which generalises the n-step return.
- **Chunk 7** reuses the same data several times with the ratio and clip. This
  is the heart of PPO.

Everything else is familiar plumbing.

## Suggested order for going deep

3 (network) → 5 (collect) → 6 (GAE) → 7 (the update) → 2 (wrappers) → 8 (diagnostics)

Chunk 2 comes late because it only makes sense once you know what normalising
rewards protects.

## Renaming table: CleanRL → this file

**Same idea as in the A3C code → A3C name**

| CleanRL | This file |
|---|---|
| `total_timesteps` | `max_global_time_step` |
| `learning_rate`, `lrnow` | `initial_lr`, `lr` |
| `num_envs` | `parallel_size` |
| `num_steps` | `local_t_max` |
| `ent_coef` | `entropy_beta` |
| `max_grad_norm` | `grad_norm_clip` |
| `global_step` | `global_t` |
| `idx` | `rank` |
| `agent` | `model` |
| `actor_logstd`, `action_mean`, `action_std`, `probs` | `log_std`, `mean`, `std`, `dist` |
| `get_value`, `get_action_and_value` | `run_value`, `run_policy_and_value` |
| `next_obs` (the current obs) | `obs` |
| `next_done`, `dones` | `terminal`, `terminals` |
| `terminations`, `truncations`, `infos` | `terminated`, `truncated`, `info` |
| `value`, `newvalue`, `next_value` | `v`, `new_v`, `v_final` |
| `step`, `t` (loop counters) | `i` |
| `pg_loss`, `v_loss`, `loss` | `policy_loss`, `value_loss`, `total_loss` |
| `returns` | `target_returns` (A3C's `step_loss` calls this `target_return`) |

**PPO-only → plain names**

| CleanRL | This file |
|---|---|
| `Agent` | `PPOGaussianACNetwork` |
| `critic`, `actor_mean` | `value_net`, `mean_net` |
| `thunk` | `make_one_env` |
| `obs` (storage), `logprobs`, `logprob` | `observations`, `log_probs`, `log_prob` |
| `update_epochs` | `num_epochs` |
| `norm_adv` | `normalize_advantages` |
| `clip_coef` | `clip_epsilon` (ε in the paper) |
| `clip_vloss` | `clip_value_loss` |
| `vf_coef` | `value_loss_coef` |
| `frac` | `lr_fraction` |
| `lastgaelam` | `running_advantage` |
| `nextnonterminal`, `nextvalues`, `delta` | `next_not_terminal`, `next_v`, `td_error` |
| `b_obs`, `b_logprobs`, `b_actions`, ... | `batch_observations`, `batch_log_probs`, `batch_actions`, ... |
| `b_inds`, `mb_inds` | `batch_indices`, `minibatch_indices` |
| `mb_advantages` | `minibatch_advantages` |
| `newlogprob`, `logratio` | `new_log_prob`, `log_ratio` |
| `pg_loss1`, `pg_loss2` | `unclipped_policy_loss`, `clipped_policy_loss` |
| `v_loss_unclipped`, `v_clipped`, `v_loss_clipped`, `v_loss_max` | `value_loss_unclipped`, `clipped_v`, `value_loss_clipped`, `value_loss_max` |
| `entropy_loss` | `mean_entropy` |
| `clipfracs` | `clip_fractions` |
| `ep` | `episode_stats` |
| `y_pred`, `y_true`, `var_y` | `predicted_values`, `true_returns`, `returns_variance` |

TensorBoard tag names (`charts/...`, `losses/...`) are unchanged.

> Line numbers refer to the file as of this walkthrough; they shift if the file is edited.
