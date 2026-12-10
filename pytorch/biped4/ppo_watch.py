# Live view for ppo_continuous_action.py --watch. Two windows, kept in two
# separate processes -- OpenCV's and matplotlib's (Tk) window systems crash
# Python when both run in one process on Windows, and a separate plotting
# process also means training never waits for a matplotlib redraw:
#
#   robot window (OpenCV, training process, ~5 ms per frame: ~4 ms MuJoCo
#   render + <1 ms display)
#       env 0's tracking camera while the rollout is COLLECTED; during
#       LEARNING it holds the last frame and says the robot is paused
#
#   plots window (matplotlib, its own process, fed through a queue)
#       COLLECTING  reward PPO learns from at each step (normalised +
#                   clipped by the env wrappers), episode ends in red --
#                   sent every `plot_every_steps` rollout steps
#       LEARNING    per-minibatch policy/value loss, approx KL and clip
#                   fraction for this iteration, and a histogram of the
#                   new/old policy ratio with the clip edges -- sent once
#                   per epoch
#
# Closing either window just stops that window; training carries on.
import multiprocessing as mp
import queue

import numpy as np

ROBOT_WINDOW = "PPO biped4 -- robot (env 0)"


class TrainingWatcher:
    """Lives in the training process: draws the robot, ships numbers to plot_process."""

    def __init__(self, local_t_max, num_epochs, num_minibatches, clip_epsilon,
                 plot_every_steps=256):
        import cv2  # only the training process touches OpenCV windows

        self.cv2 = cv2
        self.local_t_max = local_t_max
        self.num_minibatches = num_minibatches
        self.plot_every_steps = plot_every_steps
        self.iteration = 0
        self.last_frame = None

        self.robot_open = True
        cv2.namedWindow(ROBOT_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(ROBOT_WINDOW, 540, 540)

        self.messages = mp.Queue(maxsize=100)
        self.plotter = mp.Process(target=plot_process, daemon=True,
                                  args=(self.messages, local_t_max, num_epochs,
                                        num_minibatches, clip_epsilon))
        self.plotter.start()

    @property
    def plots_open(self):
        return self.plotter.is_alive()

    @property
    def open(self):
        return self.robot_open or self.plots_open

    # -- phase 1: data collection ------------------------------------------

    def start_collection(self, iteration, global_t):
        self.iteration = iteration
        self.rewards = []
        self.terminal_steps = []
        self.sent_upto = 0
        self._send(("collect_start", iteration, global_t))

    def on_collect_step(self, i, frame, reward, terminal):
        """frame is an RGB array to show, or None on steps that aren't drawn."""
        self.rewards.append(float(reward))
        if terminal:
            self.terminal_steps.append(i)
        if frame is not None:
            self.last_frame = frame
            self._show_robot("COLLECTING  step {}/{}".format(i + 1, self.local_t_max))
        if (i + 1) % self.plot_every_steps == 0 or i + 1 == self.local_t_max:
            self._send(("rewards", i, self.rewards[self.sent_upto:],
                        [s for s in self.terminal_steps if s >= self.sent_upto]))
            self.sent_upto = len(self.rewards)

    # -- phase 2: learning from the collected data -------------------------

    def start_learning(self):
        self.policy_losses, self.value_losses = [], []
        self.kls, self.clip_fractions = [], []
        self._show_robot("LEARNING  (robot paused)")
        self._send(("learn_start",))

    def on_minibatch(self, epoch, policy_loss, value_loss, approx_kl,
                     clip_fraction, ratio):
        self.policy_losses.append(policy_loss)
        self.value_losses.append(value_loss)
        self.kls.append(approx_kl)
        self.clip_fractions.append(clip_fraction)
        if self.robot_open:
            self._poll_robot_window()  # keep it draggable/closable
        if len(self.policy_losses) % self.num_minibatches == 0:  # end of an epoch
            n = self.num_minibatches
            self._send(("epoch", epoch, self.policy_losses[-n:], self.value_losses[-n:],
                        self.kls[-n:], self.clip_fractions[-n:], np.asarray(ratio)))

    # -- helpers -----------------------------------------------------------

    def _send(self, message):
        if not self.plots_open:
            return
        try:
            self.messages.put_nowait(message)
        except queue.Full:
            pass  # plotter is behind -- drop this update rather than slow training

    def _show_robot(self, label):
        if not self.robot_open or self.last_frame is None:
            return
        image = self.cv2.cvtColor(self.last_frame, self.cv2.COLOR_RGB2BGR)
        self.cv2.putText(image, "iter {}  {}".format(self.iteration, label), (8, 22),
                         self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                         self.cv2.LINE_AA)
        self.cv2.imshow(ROBOT_WINDOW, image)
        self._poll_robot_window()

    def _poll_robot_window(self):
        # pollKey, not waitKey(1): on Windows waitKey(1) blocks for a whole
        # timer tick (~8-15 ms), pollKey just pumps window events (~0.1 ms)
        self.cv2.pollKey()
        if self.cv2.getWindowProperty(ROBOT_WINDOW, self.cv2.WND_PROP_VISIBLE) < 1:
            self.robot_open = False
            print("robot window closed -- training continues without it")


def plot_process(messages, local_t_max, num_epochs, num_minibatches, clip_epsilon):
    """Runs in its own process: owns the matplotlib window. Exits when the
    window is closed or the training process stops."""
    import matplotlib.pyplot as plt  # only this process touches Tk

    plt.ion()
    fig = plt.figure("PPO biped4 -- collecting & learning", figsize=(11, 7))
    (ax_reward, ax_loss), (ax_ratio, ax_kl) = fig.subplots(2, 2)
    total_updates = num_epochs * num_minibatches

    ax_reward.set_title("COLLECTING: reward per step (normalised)")
    ax_reward.set_xlim(0, local_t_max)
    ax_reward.set_xlabel("rollout step i")
    (reward_line,) = ax_reward.plot([], [], lw=1)

    def reset_ratio_axes():
        ax_ratio.cla()
        ax_ratio.set_title("LEARNING: ratio = pi_new / pi_old (last minibatch)")
        ax_ratio.set_xlabel("ratio")
        ax_ratio.tick_params(labelsize=8)

    reset_ratio_axes()

    ax_loss.set_title("LEARNING: losses per minibatch")
    ax_loss.set_xlabel("minibatch update #")
    ax_loss.set_xlim(0, total_updates)
    (policy_loss_line,) = ax_loss.plot([], [], label="policy_loss", lw=1)
    (value_loss_line,) = ax_loss.plot([], [], label="value_loss", lw=1)
    ax_loss.legend(loc="upper right", fontsize=8)

    ax_kl.set_title("LEARNING: how far the policy moved")
    ax_kl.set_xlabel("minibatch update #")
    ax_kl.set_xlim(0, total_updates)
    (kl_line,) = ax_kl.plot([], [], label="approx_kl", lw=1)
    (clip_line,) = ax_kl.plot([], [], label="clip fraction", lw=1)
    ax_kl.legend(loc="upper left", fontsize=8)

    for ax in (ax_reward, ax_loss, ax_kl):
        ax.tick_params(labelsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    state = {"iteration": 0, "global_t": 0}
    rewards, end_lines = [], []
    policy_losses, value_losses, kls, clip_fractions = [], [], [], []

    def set_title(phase, detail):
        fig.suptitle("iteration {}   global_t={}   |   {}   |   {}".format(
            state["iteration"], state["global_t"], phase, detail), fontsize=11)

    def rescale(ax):
        ax.relim()
        ax.autoscale_view(scalex=False)

    set_title("waiting", "for the first rollout")
    while plt.fignum_exists(fig.number):
        try:
            message = messages.get(timeout=0.1)
        except queue.Empty:
            plt.pause(0.05)  # keep the window responsive
            continue

        kind = message[0]
        if kind == "collect_start":
            _, state["iteration"], state["global_t"] = message
            rewards.clear()
            for line in end_lines:
                line.remove()
            end_lines.clear()
            reward_line.set_data([], [])
            set_title("COLLECTING data", "step 0/{}".format(local_t_max))

        elif kind == "rewards":
            _, i, new_rewards, new_terminal_steps = message
            rewards.extend(new_rewards)
            reward_line.set_data(np.arange(len(rewards)), rewards)
            for step in new_terminal_steps:
                end_lines.append(ax_reward.axvline(step, color="red", lw=0.6, alpha=0.6))
            rescale(ax_reward)
            set_title("COLLECTING data",
                      "step {}/{}  (red lines = episode ended)".format(i + 1, local_t_max))

        elif kind == "learn_start":
            for values in (policy_losses, value_losses, kls, clip_fractions):
                values.clear()
            set_title("LEARNING", "epoch 1/{}".format(num_epochs))

        elif kind == "epoch":
            _, epoch, p, v, k, c, ratio = message
            policy_losses.extend(p)
            value_losses.extend(v)
            kls.extend(k)
            clip_fractions.extend(c)
            x = np.arange(len(policy_losses))
            policy_loss_line.set_data(x, policy_losses)
            value_loss_line.set_data(x, value_losses)
            kl_line.set_data(x, kls)
            clip_line.set_data(x, clip_fractions)
            rescale(ax_loss)
            rescale(ax_kl)
            reset_ratio_axes()
            ax_ratio.hist(ratio, bins=30, color="tab:purple")
            for edge in (1 - clip_epsilon, 1 + clip_epsilon):
                ax_ratio.axvline(edge, color="red", ls="--", lw=1)
            ax_ratio.axvline(1.0, color="black", lw=0.8)
            set_title("LEARNING", "epoch {}/{} done ({} minibatch updates)".format(
                epoch + 1, num_epochs, len(policy_losses)))

        # draw only once the queue is drained, so a burst of messages costs one redraw
        if messages.empty():
            plt.pause(0.001)
