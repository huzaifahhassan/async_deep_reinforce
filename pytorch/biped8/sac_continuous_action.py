# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
#
# CleanRL's single-file SAC (vwxyzjn/cleanrl, cleanrl/sac_continuous_action.py),
# pointed at this folder's 8-joint biped, laid out like ppo_continuous_action.py
# next to it. Every behavioural change from the original is marked "# biped8:"
# -- the algorithm itself is untouched.
#
# Names follow this folder's A3C/PPO code where the same idea exists there
# (global_t, max_global_time_step, parallel_size); SAC-only ideas (replay
# buffer, twin Q networks, target networks, alpha) keep CleanRL's names.
#
# Run from this folder:  python sac_continuous_action.py [--xml-file <scene>.xml]
# Output (TensorBoard, checkpoints, model) goes to runs/<run_name>/, like the
# PPO and A3C runs. Replay a checkpoint with sac_replay.py.
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

import biped_env  # noqa: F401  # biped8: registers Biped8-v0 as an import side effect
from constants import ACTOR_OBS_SIZE, ENV_ID, OBS_SIZE  # biped8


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
    save_model: bool = True  # biped8
    """whether to save the final model into the `runs/{run_name}` folder"""
    checkpoint_interval: int = 20000  # biped8
    """save runs/{run_name}/checkpoints/checkpoint-<global_t>.pt every this many env steps"""
    xml_file: str = ""  # biped8
    """scene XML for the robot (path, or a file name in robots/8dof_biped/); empty = flat floor"""
    resume_checkpoint: str = ""  # biped8
    """start from this SAC checkpoint-<global_t>.pt (actor + Q networks + alpha) instead of fresh networks"""

    # Algorithm specific arguments
    env_id: str = ENV_ID  # biped8: was "Hopper-v4"
    """the environment id of the task"""
    max_global_time_step: int = 1000000
    """total env steps to train for (CleanRL: total_timesteps)"""
    parallel_size: int = 1
    """the number of environments stepped side by side (CleanRL: num_envs)"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 5000
    """timestep to start learning (random actions until then)"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""


def make_env(env_id, rank, capture_video, run_name, xml_file=""):
    def make_one_env():
        scene = {"xml_file": xml_file} if xml_file else {}  # biped8: e.g. the stairs scene
        if capture_video and rank == 0:
            env = gym.make(env_id, render_mode="rgb_array", **scene)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id, **scene)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(rank)
        return env

    return make_one_env


class ReplayBuffer:
    """biped8: stands in for cleanrl_utils.buffers.ReplayBuffer (a wrapper
    around Stable-Baselines3's buffer), which isn't part of this repo. Same
    job: a ring buffer of (obs, next_obs, action, reward, done) transitions
    that sample() draws uniform random minibatches from."""

    def __init__(self, size, observation_space, action_space, device, n_envs=1):
        self.size, self.device, self.n_envs = size // n_envs, device, n_envs
        obs_shape, action_shape = observation_space.shape, action_space.shape
        self.observations = np.zeros((self.size, n_envs) + obs_shape, dtype=np.float32)
        self.next_observations = np.zeros((self.size, n_envs) + obs_shape, dtype=np.float32)
        self.actions = np.zeros((self.size, n_envs) + action_shape, dtype=np.float32)
        self.rewards = np.zeros((self.size, n_envs), dtype=np.float32)
        self.dones = np.zeros((self.size, n_envs), dtype=np.float32)
        self.pos, self.full = 0, False

    def add(self, obs, next_obs, actions, rewards, terminations):
        self.observations[self.pos] = obs
        self.next_observations[self.pos] = next_obs
        self.actions[self.pos] = actions
        self.rewards[self.pos] = rewards
        self.dones[self.pos] = terminations  # only real terminations: a time-limit cut still bootstraps
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def sample(self, batch_size):
        upper = self.size if self.full else self.pos
        rows = np.random.randint(0, upper, size=batch_size)
        cols = np.random.randint(0, self.n_envs, size=batch_size)

        def to_tensor(array):
            return torch.as_tensor(array[rows, cols], device=self.device)

        return type("ReplayBufferSamples", (), {
            "observations": to_tensor(self.observations),
            "next_observations": to_tensor(self.next_observations),
            "actions": to_tensor(self.actions),
            "rewards": to_tensor(self.rewards),
            "dones": to_tensor(self.dones),
        })


# ALGO LOGIC: initialize agent here:
class SoftQNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod() + np.prod(env.single_action_space.shape),
            256,
        )
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    """biped8: asymmetric, like ppo_continuous_action.py. The env's observation
    is [actor part | privileged part]; the actor (deployed on the robot) reads
    only the first ACTOR_OBS_SIZE values -- what the real sensors give -- while
    the twin Q networks (training only) read all of them. Any other env keeps
    CleanRL's symmetric setup."""

    def __init__(self, env):
        super().__init__()
        obs_size = int(np.array(env.single_observation_space.shape).prod())
        self.actor_obs_size = ACTOR_OBS_SIZE if obs_size == OBS_SIZE else obs_size
        self.fc1 = nn.Linear(self.actor_obs_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(256, np.prod(env.single_action_space.shape))
        # action rescaling
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        x = F.relu(self.fc1(x[..., :self.actor_obs_size]))  # biped8: sensors only
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)  # From SpinUp / Denis Yarats

        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


def save_checkpoint(path, actor, qf1, qf2, qf1_target, qf2_target, log_alpha, alpha, global_t):
    # biped8: everything needed to replay (actor) or keep training (Q nets,
    # targets, alpha). SAC sees raw observations, so no normaliser to save.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "algo": "sac",
        "actor": actor.state_dict(),
        "qf1": qf1.state_dict(),
        "qf2": qf2.state_dict(),
        "qf1_target": qf1_target.state_dict(),
        "qf2_target": qf2_target.state_dict(),
        "log_alpha": None if log_alpha is None else log_alpha.detach().cpu(),
        "alpha": alpha,
        "global_t": global_t,
    }, path)


if __name__ == "__main__":

    args = tyro.cli(Args)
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
    print(f"device: {device}")  # biped8

    # env setup
    # biped8: SAME_STEP autoreset, as in ppo_continuous_action.py -- the step
    # that ends an episode returns the next episode's first observation, and
    # the real last observation is in infos["final_obs"].
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + rank, args.capture_video, run_name, args.xml_file)
         for rank in range(args.parallel_size)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    actor = Actor(envs).to(device)
    qf1 = SoftQNetwork(envs).to(device)
    qf2 = SoftQNetwork(envs).to(device)
    qf1_target = SoftQNetwork(envs).to(device)
    qf2_target = SoftQNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    # Automatic entropy tuning
    log_alpha = None
    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    learning_starts = args.learning_starts
    if args.resume_checkpoint:  # biped8
        # Networks and alpha come from the checkpoint. Not saved there, so they
        # start fresh: the replay buffer, the optimisers' moments, the step
        # counter. The buffer is refilled by the *loaded* policy, not random
        # actions, so a resumed run doesn't throw away what it learned.
        checkpoint = torch.load(args.resume_checkpoint, map_location=device, weights_only=False)
        for net, key in [(actor, "actor"), (qf1, "qf1"), (qf2, "qf2"),
                         (qf1_target, "qf1_target"), (qf2_target, "qf2_target")]:
            net.load_state_dict(checkpoint[key])
        if args.autotune and checkpoint["log_alpha"] is not None:
            with torch.no_grad():
                log_alpha.copy_(checkpoint["log_alpha"].to(device))
            alpha = log_alpha.exp().item()
        learning_starts = args.batch_size  # just enough samples to draw one batch
        print(f"resumed from {args.resume_checkpoint} (global_t={checkpoint['global_t']})")

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.parallel_size,
    )
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_t in range(args.max_global_time_step):
        # ALGO LOGIC: put action logic here
        if global_t < learning_starts and not args.resume_checkpoint:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        # biped8: in Gymnasium 1.x "final_info" is one dict of per-env arrays
        # with an "_episode" mask, not a list of per-env dicts
        if "final_info" in infos and "episode" in infos["final_info"]:
            episode_stats = infos["final_info"]["episode"]
            for env_index in np.nonzero(infos["final_info"]["_episode"])[0]:
                print(f"global_t={global_t}, episode_reward={episode_stats['r'][env_index]}")
                writer.add_scalar("charts/episodic_return", episode_stats["r"][env_index], global_t)
                writer.add_scalar("charts/episodic_length", episode_stats["l"][env_index], global_t)

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        # biped8: Gymnasium 1.x calls it "final_obs", and with SAME_STEP
        # autoreset it's there for every finished env (terminated or truncated)
        real_next_obs = next_obs.copy()
        if "final_obs" in infos:
            for idx in np.nonzero(infos["_final_obs"])[0]:
                real_next_obs[idx] = infos["final_obs"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_t > learning_starts:
            data = rb.sample(args.batch_size)
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(data.next_observations)
                qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                qf2_next_target = qf2_target(data.next_observations, next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * (min_qf_next_target).view(-1)

            qf1_a_values = qf1(data.observations, data.actions).view(-1)
            qf2_a_values = qf2(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            # optimize the model
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_t % args.policy_frequency == 0:  # TD 3 Delayed update support
                for _ in range(
                    args.policy_frequency
                ):  # compensate for the delay by doing 'actor_update_interval' instead of 1
                    pi, log_pi, _ = actor.get_action(data.observations)
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(data.observations)
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # update the target networks
            if global_t % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if global_t % 100 == 0 and global_t % args.policy_frequency == 0:  # biped8: actor_loss exists here
                writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), global_t)
                writer.add_scalar("losses/qf2_values", qf2_a_values.mean().item(), global_t)
                writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_t)
                writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_t)
                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_t)
                writer.add_scalar("losses/actor_loss", actor_loss.item(), global_t)
                writer.add_scalar("losses/alpha", alpha, global_t)
                if global_t % 1000 == 0:  # biped8: print less often than every 100 steps
                    print("SPS:", int(global_t / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(global_t / (time.time() - start_time)),
                    global_t,
                )
                if args.autotune:
                    writer.add_scalar("losses/alpha_loss", alpha_loss.item(), global_t)

        # biped8: periodic checkpoint for sac_replay.py / --resume-checkpoint
        if (global_t + 1) % args.checkpoint_interval == 0 or global_t + 1 == args.max_global_time_step:
            save_checkpoint(f"runs/{run_name}/checkpoints/checkpoint-{global_t + 1}.pt",
                            actor, qf1, qf2, qf1_target, qf2_target, log_alpha, alpha, global_t + 1)

    if args.save_model:  # biped8
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save((actor.state_dict(), qf1.state_dict(), qf2.state_dict()), model_path)
        print(f"model saved to {model_path}")

    envs.close()
    writer.close()
