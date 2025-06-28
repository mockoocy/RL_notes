# %% [code] {"jupyter":{"outputs_hidden":false}}
from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import time
import numpy as np
import torch
import gymnasium as gym
import torch.nn as nn
import torch.optim as optim
import os
from collections import deque
from pathlib import Path
from typing import Any, TypedDict
from torch.distributions import Categorical
from tqdm import trange
from gymnasium.wrappers import ResizeObservation, FrameStackObservation, RecordVideo

# https://stackoverflow.com/a/79198932
import ale_py

gym.register_envs(ale_py)


WEIGHTS_PATH = Path("/kaggle/working/checkpoints/dqn_breakout.pth")
WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)

ENV_NAME = "ALE/Breakout-v5"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
    force=True,
)

logger = logging.getLogger(__name__)

# %% [code] {"jupyter":{"outputs_hidden":false}}


class RLCheckpoint(TypedDict):
    model: dict[str, Any]
    optimizer: dict[str, Any]
    step: int
    episode_rewards: list[float]


def make_env(
    env_name: str,
    stack_size: int = 4,
    render_mode: str | None = None,
    record_video: bool = False,
    video_dir: str = "videos",
    video_prefix: str = "run",
) -> gym.Env:
    """
    Create and wrap a Gymnasium Atari environment.

    - Grayscale observation
    - Resize to 84x84
    - Frame-stacked
    - Optional video recording

    Returns the wrapped env.
    """
    env = gym.make(env_name, render_mode=render_mode, obs_type="grayscale")
    env = ResizeObservation(env, shape=(84, 84))
    env = FrameStackObservation(env, stack_size=stack_size)
    if record_video:
        Path(video_dir).mkdir(exist_ok=True, parents=True)
        env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=video_prefix,
            episode_trigger=lambda ep: True,
        )
    return env


def save_checkpoint(checkpoint: RLCheckpoint, save_path: str) -> None:
    """
    Save the checkpoint to a file.
    """
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    torch.save(checkpoint, save_path)


class A2C(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int], n_actions: int):
        super().__init__()
        channels, height, width = input_shape

        self.features = nn.Sequential(
            nn.Conv2d(
                channels, 32, kernel_size=8, stride=4
            ),  # -> (batch,32, (H-8)/4+1, (W-8)/4+1)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # -> (batch,64, ...)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),  # -> (batch,64, ...)
            nn.ReLU(),
            nn.Flatten(),  # -> (batch, conv_out_size)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, channels, height, width)
            conv_out_size = self.features(dummy).shape[1]

        self.actor = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.

        Returns:
            - action probabilities (policy)
            - state value (critic)
        """
        x = self.features(x)
        policy = self.actor(x)
        value = self.critic(x)
        return policy, value


@dataclass
class Step:
    state: np.ndarray  # shape (C, H, W)
    action: int
    reward: float
    value: float
    logp: torch.Tensor  # log probabilities of each action; log π(a|s)
    done: bool


class RolloutBuffer:
    def __init__(self, size: int):
        self.size = size
        self.buffer = deque(maxlen=size)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, step: Step) -> None:
        self.buffer.append(step)

    def clear(self) -> None:
        self.buffer.clear()

    def compute_returns_and_advantages(
        self, next_state_value: float, gamma: float, gae_lambda: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE) and n-step returns.
        Automatically clears the buffer after use.

        Args:
            next_state_value : float
                Value function estimate for the bootstrap state (s_{t+n})
            gamma : float
                Discount factor.
            gae_lambda : float
                Lambda parameter for GAE.

        Returns:
            returns : np.ndarray
                Discounted n-step returns.
            advantages : np.ndarray
                Generalized advantage estimates.
        """
        transitions = list(self.buffer)
        num_steps = len(transitions)

        returns = np.zeros(num_steps, dtype=np.float32)
        advantages = np.zeros(num_steps, dtype=np.float32)

        discounted_return = next_state_value
        for idx in reversed(range(num_steps)):
            transition = transitions[idx]
            is_not_terminal = 1.0 - float(transition.done)
            discounted_return = (
                transition.reward + gamma * discounted_return * is_not_terminal
            )
            returns[idx] = discounted_return

        # Compute GAE (generalized advantage estimation)
        advantage_estimate = 0.0
        for idx in reversed(range(num_steps)):
            transition = transitions[idx]
            next_value = (
                next_state_value if idx == num_steps - 1 else transitions[idx + 1].value
            )
            td_error = transition.reward + gamma * next_value - transition.value
            is_not_terminal = 1.0 - float(transition.done)
            advantage_estimate = (
                td_error + gamma * gae_lambda * advantage_estimate * is_not_terminal
            )
            advantages[idx] = advantage_estimate

        self.clear()
        return returns, advantages


# %% [code] {"jupyter":{"outputs_hidden":false}}


def train_a2c(
    env_name: str,
    n_steps: int = 5,
    max_frames: int = 2_500_000,
    max_frames_per_episode: int = 10_000,
    gamma: float = 0.99,
    lam: float = 0.95,
    lr: float = 1e-4,
    entropy_coef: float = 0.01,
    checkpoint_dir: str = "checkpoints",
    checkpoint_freq: int = 100_000,
    log_interval: int = 100,
    resume_checkpoint_path: str | None = None,
    record_video: bool = False,
) -> tuple[A2C, list[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(env_name, stack_size=4, render_mode=None, record_video=record_video)
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    model = A2C(obs_shape, n_actions).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    buffer = RolloutBuffer(n_steps)

    start_frame = 0
    episode_rewards: list[float] = []
    reward_window = deque(maxlen=log_interval)
    if resume_checkpoint_path:
        checkpoint = torch.load(resume_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_frame = checkpoint["step"]
        episode_rewards = checkpoint["episode_rewards"]
        reward_window.extend(episode_rewards[-log_interval:])
        logger.info(f"Resumed from {resume_checkpoint_path} at frame {start_frame}")

    observation, _ = env.reset()
    episode_reward = 0.0
    episode_count = 0
    steps_in_episode = 0

    for frame in trange(start_frame + 1, max_frames + 1, desc="A2C"):
        steps_in_episode += 1

        states = torch.tensor(
            observation, dtype=torch.float32, device=device
        ).unsqueeze(0)
        policy_logits, value_tensor = model(states)
        dist = Categorical(logits=policy_logits)
        action = dist.sample().item()
        log_probabilities = dist.log_prob(torch.tensor(action, device=device))

        next_obs, reward, term, trunc, _ = env.step(action)
        done = term or trunc or (steps_in_episode >= max_frames_per_episode)
        episode_reward += reward

        buffer.add(
            Step(
                state=observation,
                action=action,
                reward=reward,
                value=value_tensor.item(),
                logp=log_probabilities,
                done=done,
            )
        )

        observation = next_obs

        if done:
            episode_count += 1
            reward_window.append(episode_reward)
            episode_rewards.append(episode_reward)

            if episode_count % log_interval == 0:
                avg_reward = sum(reward_window) / len(reward_window)
                logger.info(
                    f"[Episode {episode_count - log_interval + 1}–{episode_count}] avg reward: {avg_reward:.3f}"
                )

            observation, _ = env.reset()
            episode_reward = 0.0
            steps_in_episode = 0

        if len(buffer) == buffer.size or done:
            # Compute GAE and n-step returns
            with torch.no_grad():
                if done:
                    next_value = 0.0
                else:
                    current_state_tensor = torch.tensor(
                        [observation], dtype=torch.float32, device=device
                    )
                    _, next_value_vector = model(current_state_tensor)
                    next_value = next_value_vector.item()

            transitions = list(buffer.buffer)
            returns, advantages = buffer.compute_returns_and_advantages(
                next_state_value=next_value, gamma=gamma, gae_lambda=lam
            )

            # Convert to tensors, these are used for loss computation
            transition_states = torch.tensor(
                np.stack([transition.state for transition in transitions]),
                dtype=torch.float32,
                device=device,
            )
            transition_actions = torch.tensor(
                [transition.action for transition in transitions],
                dtype=torch.int32,
                device=device,
            )
            returns_tensor = torch.tensor(returns, dtype=torch.float32, device=device)
            advantages_tensor = torch.tensor(
                advantages, dtype=torch.float32, device=device
            )
            # Forward pass
            logits_batch, values_batch = model(transition_states)
            dist_batch = Categorical(logits=logits_batch)
            logps_batch = dist_batch.log_prob(transition_actions)
            entropy_batch = dist_batch.entropy().mean()
            policy_loss = -(logps_batch * advantages_tensor).mean()
            value_loss = (values_batch.squeeze(-1) - returns_tensor).pow(2).mean()
            entropy_loss = -entropy_coef * entropy_batch
            loss = policy_loss + value_loss + entropy_loss
            # We train only each n steps.
            # Thus it is important to call optimizer.zero_grad() before loss.backward()
            # So that the gradients are not accumulated across multiple steps.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if frame % checkpoint_freq == 0:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            checkpoint_path = Path(checkpoint_dir) / f"a2c_ckpt_{frame}.pth"
            save_checkpoint(
                RLCheckpoint(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=frame,
                    episode_rewards=episode_rewards,
                ),
                checkpoint_path.as_posix(),
            )
            logger.info(f"Saved checkpoint {checkpoint_path}")

    env.close()
    return model, episode_rewards


# %% [code] {"jupyter":{"outputs_hidden":false}}

"""
Optuna 20 trials, Best trial:
12097.9s	868	2025-05-10 17:13:09 [INFO]   Value: 5.100
12097.9s	869	2025-05-10 17:13:09 [INFO]   Params:
12097.9s	870	2025-05-10 17:13:09 [INFO]     n_steps: 6
12097.9s	871	2025-05-10 17:13:09 [INFO]     lr: 5.3777639439602786e-05
12097.9s	872	2025-05-10 17:13:09 [INFO]     gamma: 0.9752546271215066
12097.9s	873	2025-05-10 17:13:09 [INFO]     lam: 0.9638508813066174
12097.9s	874	2025-05-10 17:13:09 [INFO]     entropy_coef: 0.01030493916105437
"""


trained_net, episode_rewards = train_a2c(
    ENV_NAME,
    max_frames=2_500_000,
    n_steps=6,
    lr=5.3777639439602786e-05,
    gamma=0.9752546271215066,
    lam=0.9638508813066174,
    entropy_coef=0.01030493916105437,
)

Path("checkpoints").mkdir(exist_ok=True)

# save only the weights
torch.save(trained_net.state_dict(), WEIGHTS_PATH)
logger.info("✅ Saved model weights to %s", WEIGHTS_PATH)

# %% [code] {"execution":{"iopub.status.busy":"2025-05-05T19:51:29.717085Z","iopub.execute_input":"2025-05-05T19:51:29.717406Z","iopub.status.idle":"2025-05-05T19:51:44.629309Z","shell.execute_reply.started":"2025-05-05T19:51:29.717378Z","shell.execute_reply":"2025-05-05T19:51:44.628111Z"},"jupyter":{"outputs_hidden":false}}


def record_a2c_playback(
    weights_path: str,
    env_name: str,
    episodes: int = 5,
    video_dir: str = "videos",
    prefix: str = "a2c_eval",
    delay: float = 0.05,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(video_dir).mkdir(parents=True, exist_ok=True)

    dummy_env = gym.make(env_name, render_mode="rgb_array", obs_type="grayscale")
    obs_shape = (4, 84, 84)
    n_actions = dummy_env.action_space.n
    dummy_env.close()

    model = A2C(obs_shape, n_actions).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    for ep in range(1, episodes + 1):
        base = gym.make(env_name, render_mode="rgb_array", obs_type="grayscale")
        env = ResizeObservation(base, shape=(84, 84))
        env = FrameStackObservation(env, stack_size=4)
        env = RecordVideo(
            env,
            video_folder=video_dir,
            name_prefix=f"{prefix}-ep{ep}",
            episode_trigger=lambda x: True,
        )

        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        logger.info("Recording A2C episode %d", ep)

        _ = env.render()
        time.sleep(delay)

        while not done:
            st = torch.tensor([obs], dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, _ = model(st)
                action = int(logits.argmax(dim=1).item())

            obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            total_reward += reward

            _ = env.render()
            time.sleep(delay)

        logger.info("Episode %d total reward %.2f", ep, total_reward)
        env.close()

    logger.info("All videos saved to %s", os.path.abspath(video_dir))


# %% [code] {"jupyter":{"outputs_hidden":false}}
record_a2c_playback(
    weights_path=WEIGHTS_PATH,
    env_name="ALE/Breakout-v5",
    episodes=5,
    video_dir="a2c_videos",
    prefix="breakout_a2c",
    delay=0.1,
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
import matplotlib.pyplot as plt


def plot_learning_curve(
    episode_rewards: list[float], window: int = 50, out_prefix: str = "learning_curve"
):
    # raw episode‐by‐episode
    plt.figure(figsize=(8, 4))
    plt.plot(episode_rewards, label="Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("A2C Learning Curve")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{out_prefix}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # smoothed moving average
    if len(episode_rewards) >= window:
        smoothed = [
            sum(episode_rewards[i - window : i]) / window
            for i in range(window, len(episode_rewards) + 1)
        ]
        plt.figure(figsize=(8, 4))
        plt.plot(
            range(window, len(episode_rewards) + 1),
            smoothed,
            label=f"{window}-Episode Moving Avg",
        )
        plt.xlabel("Episode")
        plt.ylabel("Average Reward")
        plt.title("Smoothed Learning Curve")
        plt.grid(True)
        plt.legend()
        plt.savefig(f"{out_prefix}_smoothed.png", dpi=150, bbox_inches="tight")
        plt.close()


# after: trained_net, episode_rewards = train_a2c(...)
plot_learning_curve(episode_rewards, window=50, out_prefix="a2c_breakout")

# %% [code] {"jupyter":{"outputs_hidden":false}}
import optuna

ENV_NAME = "ALE/Breakout-v5"


def objective(trial: optuna.Trial) -> float:
    n_steps = trial.suggest_int("n_steps", 4, 10)
    lr = trial.suggest_loguniform("lr", 5e-5, 1e-3)
    gamma = trial.suggest_uniform("gamma", 0.925, 0.99)
    lam = trial.suggest_uniform("lam", 0.925, 0.99)
    entropy_coef = trial.suggest_uniform("entropy_coef", 5e-3, 1e-1)

    _, episode_rewards = train_a2c(
        env_name=ENV_NAME,
        n_steps=n_steps,
        max_frames=150_000,
        gamma=gamma,
        lam=lam,
        lr=lr,
        entropy_coef=entropy_coef,
        checkpoint_dir="optuna_checkpoints",
        checkpoint_freq=150_000,
        log_interval=20,
        resume_checkpoint_path=None,
        record_video=False,
    )

    last_rewards = (
        episode_rewards[-20:] if len(episode_rewards) >= 20 else episode_rewards
    )
    return np.mean(last_rewards)


if __name__ == "__main__":
    study = optuna.create_study(
        direction="maximize", study_name="a2c_breakout_hp_optimization"
    )
    study.optimize(objective, n_trials=20)

    logger.info("Best trial:")
    trial = study.best_trial
    logger.info(f"  Value: {trial.value:.3f}")
    logger.info("  Params:")
    for key, val in trial.params.items():
        logger.info(f"    {key}: {val}")
