# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy
#
# CleanRL's single-file PPO (vwxyzjn/cleanrl, cleanrl/ppo_continuous_action.py),
# pointed at this folder's 8-joint biped. Every behavioural change from the
# original is marked "# biped8:" -- the algorithm itself is untouched.
#
# Variable names are renamed to match this folder's A3C code (worker.py,
# train.py, model.py, constants.py) wherever the same idea exists there --
# e.g. global_t, local_t_max, parallel_size, entropy_beta, v, log_std,
# policy_loss, value_loss, total_loss. Ideas A3C doesn't have (GAE, the
# PPO ratio/clip, minibatches, epochs) get plain descriptive names.
#
# Run from this folder:  python ppo_continuous_action.py [--max-global-time-step N]
# Output (TensorBoard + model) goes to runs/<run_name>/, like the A3C runs.
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

import biped_env  # noqa: F401  # biped8: registers Biped8-v0 as an import side effect
from constants import ENV_ID, OBS_SIZE, ACTOR_OBS_SIZE  # biped8


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True  # biped8: on by default so a finished run isn't lost
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""
    watch: bool = False  # biped8
    """open a live window (ppo_watch.py) showing data collection and learning"""
    watch_every: int = 4  # biped8
    """with --watch, draw the robot every this many rollout steps (lower = smoother but slower)"""
    checkpoint_interval: int = 10  # biped8
    """save runs/{run_name}/checkpoints/checkpoint-<global_t>.pt every this many iterations (for ppo_visualize.py)"""
    xml_file: str = ""  # biped8
    """scene XML for the robot (path, or a file name in robots/8dof_biped/); empty = flat floor"""
    resume_checkpoint: str = ""  # biped8
    """start from this checkpoint-<global_t>.pt (weights + obs normalisation) instead of a fresh network"""

    # Algorithm specific arguments
    env_id: str = ENV_ID  # biped8: was "HalfCheetah-v4"
    """the id of the environment"""
    max_global_time_step: int = 1000000
    """total env steps to train for (CleanRL: total_timesteps)"""
    initial_lr: float = 3e-4
    """the starting learning rate of the optimizer (CleanRL: learning_rate)"""
    parallel_size: int = 1
    """the number of environments stepped side by side (CleanRL: num_envs)"""
    local_t_max: int = 4096  # biped8: doubled from CleanRL's 2048 along with the 800-step episodes
    """steps each environment plays per rollout before an update (CleanRL: num_steps)"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    num_epochs: int = 10
    """how many passes over the same rollout per update (CleanRL: update_epochs)"""
    normalize_advantages: bool = True
    """Toggles advantages normalization (CleanRL: norm_adv)"""
    clip_epsilon: float = 0.2
    """the surrogate clipping range, epsilon in the paper (CleanRL: clip_coef)"""
    clip_value_loss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper. (CleanRL: clip_vloss)"""
    entropy_beta: float = 0.0
    """coefficient of the entropy (CleanRL: ent_coef)"""
    value_loss_coef: float = 0.5
    """coefficient of the value function loss (CleanRL: vf_coef)"""
    grad_norm_clip: float = 0.5
    """the maximum norm for the gradient clipping (CleanRL: max_grad_norm)"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, rank, capture_video, run_name, gamma, watch=False, xml_file=""):
    def make_one_env():
        scene = {"xml_file": xml_file} if xml_file else {}  # biped8: e.g. the stairs scene
        if capture_video and rank == 0:
            env = gym.make(env_id, render_mode="rgb_array", **scene)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        elif watch and rank == 0:
            # biped8: off-screen frames from the robot-following camera for ppo_watch.py
            env = gym.make(env_id, render_mode="rgb_array", camera_name="track", width=360, height=360, **scene)
        else:
            env = gym.make(env_id, **scene)
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        # biped8: Gymnasium 1.x requires the observation space as a 3rd argument
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), env.observation_space)
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return make_one_env


def find_obs_normalizer(env):
    # biped8: walk down the wrapper chain to the NormalizeObservation layer
    while not isinstance(env, gym.wrappers.NormalizeObservation):
        env = env.env
    return env


def save_checkpoint(model, envs, run_name, global_t):
    # biped8: the network only ever sees *normalised* observations, so a
    # replay needs the running mean/var it was trained with, not just the
    # weights. Stats come from env 0 (each env keeps its own copy).
    checkpoint_dir = f"runs/{run_name}/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    normalizer = find_obs_normalizer(envs.envs[0])
    torch.save({
        "model": model.state_dict(),
        "obs_mean": normalizer.obs_rms.mean,
        "obs_var": normalizer.obs_rms.var,
        "obs_epsilon": normalizer.epsilon,
        "global_t": global_t,
    }, f"{checkpoint_dir}/checkpoint-{global_t}.pt")


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class PPOGaussianACNetwork(nn.Module):
    """CleanRL's `Agent`. Same job as model.py's GaussianACNetwork (Gaussian
    policy mean + state-independent log_std + value V), but the actor and
    critic are two separate networks instead of sharing a body.

    biped8: asymmetric actor-critic. The env's observation is [actor part |
    privileged part]; the actor (mean_net, the network deployed on the robot)
    reads only the first ACTOR_OBS_SIZE values -- what the real sensors give --
    while the critic (value_net, training only) reads all of them. Any other
    env (different observation size) keeps the symmetric CleanRL setup."""

    def __init__(self, envs):
        super().__init__()
        obs_size = np.array(envs.single_observation_space.shape).prod()
        self.actor_obs_size = ACTOR_OBS_SIZE if obs_size == OBS_SIZE else obs_size
        action_size = np.prod(envs.single_action_space.shape)
        self.value_net = nn.Sequential(
            layer_init(nn.Linear(obs_size, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.mean_net = nn.Sequential(
            layer_init(nn.Linear(self.actor_obs_size, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, action_size), std=0.01),
        )
        self.log_std = nn.Parameter(torch.zeros(1, action_size))

    def run_value(self, obs):
        return self.value_net(obs)

    def policy_mean(self, obs):
        return self.mean_net(obs[..., :self.actor_obs_size])

    def run_policy_and_value(self, obs, action=None):
        mean = self.policy_mean(obs)
        log_std = self.log_std.expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.value_net(obs)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.parallel_size * args.local_t_max)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.max_global_time_step // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    # biped8: Gymnasium 1.x defaults to NEXT_STEP autoreset, which inserts a
    # dummy "reset" step after every episode end into the rollout. SAME_STEP
    # restores the 0.29 behaviour this file was written for: the step that
    # ends an episode already returns the next episode's first observation.
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, rank, args.capture_video, run_name, args.gamma, args.watch, args.xml_file)
         for rank in range(args.parallel_size)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    model = PPOGaussianACNetwork(envs).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.initial_lr, eps=1e-5)

    if args.resume_checkpoint:  # biped8
        # Weights and observation normalisation come from the checkpoint. Not
        # saved there, so they start fresh: Adam's moment estimates, the
        # reward normaliser, the step counter and the lr schedule.
        checkpoint = torch.load(args.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        for env in envs.envs:
            obs_rms = find_obs_normalizer(env).obs_rms
            obs_rms.mean = checkpoint["obs_mean"].copy()
            obs_rms.var = checkpoint["obs_var"].copy()
            obs_rms.count = float(checkpoint["global_t"])  # trust the saved stats like that many samples
        print(f"resumed from {args.resume_checkpoint} (global_t={checkpoint['global_t']})")

    watcher = None  # biped8
    if args.watch:
        from ppo_watch import TrainingWatcher

        watcher = TrainingWatcher(args.local_t_max, args.num_epochs, args.num_minibatches, args.clip_epsilon)

    # ALGO Logic: Storage setup -- one row per rollout step, one column per env
    # (the A3C worker keeps the same things in Python lists: actions, rewards, values, ...)
    observations = torch.zeros((args.local_t_max, args.parallel_size) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.local_t_max, args.parallel_size) + envs.single_action_space.shape).to(device)
    log_probs = torch.zeros((args.local_t_max, args.parallel_size)).to(device)
    rewards = torch.zeros((args.local_t_max, args.parallel_size)).to(device)
    terminals = torch.zeros((args.local_t_max, args.parallel_size)).to(device)
    values = torch.zeros((args.local_t_max, args.parallel_size)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_t = 0
    start_time = time.time()
    obs, _ = envs.reset(seed=args.seed)
    obs = torch.Tensor(obs).to(device)
    terminal = torch.zeros(args.parallel_size).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            lr_fraction = 1.0 - (iteration - 1.0) / args.num_iterations # 1 - x , as iter increases so the (iter -1)/no_iterations increases and lr_fraction decreases, so the learning rate decreases over time
            lr = lr_fraction * args.initial_lr
            optimizer.param_groups[0]["lr"] = lr

        if watcher:  # biped8
            watcher.start_collection(iteration, global_t)

        for i in range(0, args.local_t_max):
            global_t += args.parallel_size
            observations[i] = obs
            terminals[i] = terminal

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, log_prob, _, v = model.run_policy_and_value(obs)
                values[i] = v.flatten()
            actions[i] = action
            log_probs[i] = log_prob

            # TRY NOT TO MODIFY: execute the game and log data.
            obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            terminal = np.logical_or(terminated, truncated)
            rewards[i] = torch.tensor(reward).to(device).view(-1)
            obs, terminal = torch.Tensor(obs).to(device), torch.Tensor(terminal).to(device)

            if watcher and watcher.open:  # biped8: env 0 only
                draw_robot = watcher.robot_open and i % args.watch_every == 0
                frame = envs.envs[0].render() if draw_robot else None
                watcher.on_collect_step(i, frame, reward[0], bool(terminal[0]))

            # biped8: in Gymnasium 1.x "final_info" is one dict of per-env
            # arrays with a "_episode" mask, not a list of per-env dicts
            if "final_info" in info and "episode" in info["final_info"]:
                episode_stats = info["final_info"]["episode"]
                for env_index in np.nonzero(info["final_info"]["_episode"])[0]:
                    print(f"global_t={global_t}, episode_reward={episode_stats['r'][env_index]}")
                    writer.add_scalar("charts/episodic_return", episode_stats["r"][env_index], global_t)
                    writer.add_scalar("charts/episodic_length", episode_stats["l"][env_index], global_t)

        # bootstrap value if not done
        with torch.no_grad():
            v_final = model.run_value(obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            running_advantage = 0
            for i in reversed(range(args.local_t_max)):
                if i == args.local_t_max - 1:
                    next_not_terminal = 1.0 - terminal
                    next_v = v_final
                else:
                    next_not_terminal = 1.0 - terminals[i + 1]
                    next_v = values[i + 1]
                td_error = rewards[i] + args.gamma * next_v * next_not_terminal - values[i]
                advantages[i] = running_advantage = td_error + args.gamma * args.gae_lambda * next_not_terminal * running_advantage
            target_returns = advantages + values

        # flatten the batch
        batch_observations = observations.reshape((-1,) + envs.single_observation_space.shape)
        batch_log_probs = log_probs.reshape(-1)
        batch_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        batch_advantages = advantages.reshape(-1)
        batch_target_returns = target_returns.reshape(-1)
        batch_values = values.reshape(-1)

        # Optimizing the policy and value network
        batch_indices = np.arange(args.batch_size)
        clip_fractions = []
        if watcher:  # biped8
            watcher.start_learning()
        for epoch in range(args.num_epochs):
            np.random.shuffle(batch_indices)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                minibatch_indices = batch_indices[start:end]

                _, new_log_prob, entropy, new_v = model.run_policy_and_value(
                    batch_observations[minibatch_indices], batch_actions[minibatch_indices])
                log_ratio = new_log_prob - batch_log_probs[minibatch_indices]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-log_ratio).mean()
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fractions += [((ratio - 1.0).abs() > args.clip_epsilon).float().mean().item()]

                minibatch_advantages = batch_advantages[minibatch_indices]
                if args.normalize_advantages:
                    minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (minibatch_advantages.std() + 1e-8)

                # Policy loss
                unclipped_policy_loss = -minibatch_advantages * ratio
                clipped_policy_loss = -minibatch_advantages * torch.clamp(ratio, 1 - args.clip_epsilon, 1 + args.clip_epsilon)
                policy_loss = torch.max(unclipped_policy_loss, clipped_policy_loss).mean()

                # Value loss
                new_v = new_v.view(-1)
                if args.clip_value_loss:
                    value_loss_unclipped = (new_v - batch_target_returns[minibatch_indices]) ** 2
                    clipped_v = batch_values[minibatch_indices] + torch.clamp(
                        new_v - batch_values[minibatch_indices],
                        -args.clip_epsilon,
                        args.clip_epsilon,
                    )
                    value_loss_clipped = (clipped_v - batch_target_returns[minibatch_indices]) ** 2
                    value_loss_max = torch.max(value_loss_unclipped, value_loss_clipped)
                    value_loss = 0.5 * value_loss_max.mean()
                else:
                    value_loss = 0.5 * ((new_v - batch_target_returns[minibatch_indices]) ** 2).mean()

                mean_entropy = entropy.mean()
                total_loss = policy_loss - args.entropy_beta * mean_entropy + value_loss * args.value_loss_coef

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm_clip)
                optimizer.step()

                if watcher and watcher.open:  # biped8
                    watcher.on_minibatch(epoch, policy_loss.item(), value_loss.item(), approx_kl.item(),
                                         clip_fractions[-1], ratio.detach().cpu().numpy())

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        predicted_values, true_returns = batch_values.cpu().numpy(), batch_target_returns.cpu().numpy()
        returns_variance = np.var(true_returns)
        explained_var = np.nan if returns_variance == 0 else 1 - np.var(true_returns - predicted_values) / returns_variance

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_t)
        writer.add_scalar("losses/value_loss", value_loss.item(), global_t)
        writer.add_scalar("losses/policy_loss", policy_loss.item(), global_t)
        writer.add_scalar("losses/entropy", mean_entropy.item(), global_t)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_t)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_t)
        writer.add_scalar("losses/clipfrac", np.mean(clip_fractions), global_t)
        writer.add_scalar("losses/explained_variance", explained_var, global_t)
        print("SPS:", int(global_t / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_t / (time.time() - start_time)), global_t)

        # biped8: periodic checkpoint (weights + obs normalisation) for ppo_visualize.py
        if iteration % args.checkpoint_interval == 0 or iteration == args.num_iterations:
            save_checkpoint(model, envs, run_name, global_t)

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(model.state_dict(), model_path)
        print(f"model saved to {model_path}")
        # biped8: CleanRL's post-training eval and Hugging Face upload live in
        # its cleanrl_utils package, which isn't part of this repo -- removed

    envs.close()
    writer.close()
