# %% [code] {"id":"NiVs76BPlZe0","execution":{"iopub.status.busy":"2025-05-03T17:27:44.752375Z","iopub.execute_input":"2025-05-03T17:27:44.752670Z","iopub.status.idle":"2025-05-03T17:27:49.284361Z","shell.execute_reply.started":"2025-05-03T17:27:44.752642Z","shell.execute_reply":"2025-05-03T17:27:49.283602Z"},"jupyter":{"outputs_hidden":false}}
import logging
import random
from collections import deque
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from gymnasium.wrappers import ResizeObservation, FrameStackObservation, RecordVideo
import os
from tqdm import trange
from typing import Literal
import sys
import time
from gymnasium import Env
from collections.abc import Callable

# %% [code] {"id":"ZsLtPs7SxZ_5","execution":{"iopub.status.busy":"2025-05-03T17:27:49.285148Z","iopub.execute_input":"2025-05-03T17:27:49.285523Z","iopub.status.idle":"2025-05-03T17:27:49.388232Z","shell.execute_reply.started":"2025-05-03T17:27:49.285493Z","shell.execute_reply":"2025-05-03T17:27:49.387597Z"},"jupyter":{"outputs_hidden":false}}
# https://stackoverflow.com/a/79198932
import ale_py

gym.register_envs(ale_py)

# %% [code] {"id":"T83nrLCxnW7Q","execution":{"iopub.status.busy":"2025-05-03T17:27:49.389009Z","iopub.execute_input":"2025-05-03T17:27:49.389303Z","iopub.status.idle":"2025-05-03T17:27:49.397179Z","shell.execute_reply.started":"2025-05-03T17:27:49.389284Z","shell.execute_reply":"2025-05-03T17:27:49.396465Z"},"jupyter":{"outputs_hidden":false}}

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


class DQN(nn.Module):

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

        # Compute flattened conv output size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, channels, height, width)
            conv_out_size = self.features(dummy).shape[1]

        # Fully connected head
        self.head = nn.Sequential(
            nn.Linear(conv_out_size, 512),  # -> (batch, 512)
            nn.ReLU(),
            nn.Linear(512, n_actions),  # -> (batch, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
          x: Tensor, shape (batch_size, channels, height, width)
             pixel values in [0,255]

        Returns:
          q_values: Tensor, shape (batch_size, n_actions)
        """
        # normalize to [0,1]
        x = x / 255.0
        # features shape: (batch_size, conv_out_size)
        features = self.features(x)
        # q_values shape: (batch_size, n_actions)
        q_values = self.head(features)
        return q_values


# %% [code] {"id":"qLcrtV36mnMm","execution":{"iopub.status.busy":"2025-05-03T17:30:37.085259Z","iopub.execute_input":"2025-05-03T17:30:37.085900Z","iopub.status.idle":"2025-05-03T17:30:37.094058Z","shell.execute_reply.started":"2025-05-03T17:30:37.085875Z","shell.execute_reply":"2025-05-03T17:30:37.093437Z"},"jupyter":{"outputs_hidden":false}}
@dataclass
class Transition:
    state: np.ndarray  # shape (channels, H, W)
    action: int
    reward: float
    next_state: np.ndarray  # shape (channels, H, W)
    done: bool


class ReplayBuffer:
    """
    Fixed-capacity ring buffer with vectorized sampling.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        device: Literal["cuda", "cpu"] = "cpu",
    ) -> None:
        self.capacity = capacity
        self.device = device
        self.pos = 0
        self.size = 0

        # Prealokowane bufory
        self.states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.uint8)

    def append(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.pos
        self.states[idx] = state
        self.next_states[idx] = next_state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = done

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)

        batch_states = self.states[idxs]
        batch_next_states = self.next_states[idxs]
        batch_actions = self.actions[idxs]
        batch_rewards = self.rewards[idxs]
        batch_dones = self.dones[idxs]

        states_tensor = torch.from_numpy(batch_states).to(self.device)
        next_states_tensor = torch.from_numpy(batch_next_states).to(self.device)
        actions_tensor = torch.from_numpy(batch_actions).to(self.device)
        rewards_tensor = torch.from_numpy(batch_rewards).to(self.device)
        dones_tensor = torch.from_numpy(batch_dones).to(self.device)

        return (
            states_tensor,
            actions_tensor,
            rewards_tensor,
            next_states_tensor,
            dones_tensor,
        )


# %% [code] {"id":"RCSVyLMpx8NQ","execution":{"iopub.status.busy":"2025-05-03T17:27:49.416844Z","iopub.execute_input":"2025-05-03T17:27:49.417380Z","iopub.status.idle":"2025-05-03T17:27:49.433217Z","shell.execute_reply.started":"2025-05-03T17:27:49.417351Z","shell.execute_reply":"2025-05-03T17:27:49.432612Z"},"jupyter":{"outputs_hidden":false}}
def make_env(
    env_name: str = ENV_NAME, stack_size: int = 4, render_mode: str | None = None
) -> gym.Env:
    env = gym.make(env_name, render_mode=render_mode, obs_type="grayscale")
    env = ResizeObservation(env, shape=(84, 84))
    # sample will be of shape (4,84,84)
    env = FrameStackObservation(env, stack_size=4)
    return env


# %% [code] {"id":"1812qsBFt0EK","execution":{"iopub.status.busy":"2025-05-03T17:27:49.433955Z","iopub.execute_input":"2025-05-03T17:27:49.434187Z","iopub.status.idle":"2025-05-03T17:27:49.453548Z","shell.execute_reply.started":"2025-05-03T17:27:49.434167Z","shell.execute_reply":"2025-05-03T17:27:49.452933Z"},"jupyter":{"outputs_hidden":false}}
def train_dqn(
    max_frames: int = 1_000_000,
    max_frames_per_episode: int = 10_000,
    batch_size: int = 32,
    lr: float = 1e-4,
    buffer_capacity: int = 100_000,
    decay_frames: int = 500_000,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.1,
    target_update_freq: int = 10_000,
    gamma: float = 0.99,
    env_factory: Callable[[], Env] = make_env,
    checkpoint_dir: str = "checkpoints",
    checkpoint_freq: int = 100_000,
    log_interval: int = 500,
    precomputed_weights_path: str | None = None,
) -> DQN:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = env_factory()

    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n
    logger.info("Observation shape %s  action space %d", obs_shape, n_actions)

    net_online = DQN(obs_shape, n_actions).to(device)
    net_target = DQN(obs_shape, n_actions).to(device)
    net_target.load_state_dict(net_online.state_dict())
    optimizer = optim.Adam(net_online.parameters(), lr=lr)
    start_frame = 0
    if precomputed_weights_path:
        checkpoint = torch.load(precomputed_weights_path, map_location=device)
        net_online.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        epsilon = checkpoint.get("epsilon", epsilon_start)
        episode_rewards = checkpoint.get("episode_rewards", [])
        start_frame = checkpoint.get("frame", 0)
        net_target.load_state_dict(net_online.state_dict())
        logger.info(
            f"Resumed from '{precomputed_weights_path}' at frame {start_frame}, {epsilon=}"
        )

    buffer = ReplayBuffer(buffer_capacity, obs_shape, device)

    epsilon = epsilon_start if start_frame < decay_frames else epsilon_end
    decay_rate = (epsilon_end / epsilon_start) ** (1.0 / decay_frames)

    state_np, _ = env.reset()
    episode_reward = 0.0
    episode_rewards: list[float] = []
    episode_count = 0
    steps_in_episode = 0
    reward_window = deque(maxlen=log_interval)

    for frame in trange(start_frame + 1, max_frames + 1):
        steps_in_episode += 1
        epsilon = max(epsilon_end, epsilon * decay_rate)

        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            # convert to Torch tensor, keep state_np unchanged
            state_t = torch.tensor(
                state_np, dtype=torch.uint8, device=device
            ).unsqueeze(0)
            with torch.no_grad():
                action = int(net_online(state_t).argmax(dim=1).item())

        next_state_np, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated or (max_frames_per_episode <= steps_in_episode)
        episode_reward += reward

        if done:
            episode_count += 1
            state_np, _ = env.reset()
            reward_window.append(episode_reward)
            episode_rewards.append(episode_reward)
            episode_reward = 0.0
            steps_in_episode = 0

            if episode_count % log_interval == 0:
                avg_reward = sum(reward_window) / len(reward_window)
                logger.info(
                    "Episodes %d–%d | Avg reward over last %d eps: %.3f",
                    episode_count - log_interval + 1,
                    episode_count,
                    log_interval,
                    avg_reward,
                )
            continue

        buffer.append(
            state=state_np,
            action=action,
            reward=reward,
            next_state=next_state_np,
            done=done,
        )

        state_np = next_state_np

        if len(buffer) >= batch_size:
            states, actions, rewards, next_states, dones = buffer.sample(batch_size)

            q_pred = net_online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            # Double-DQN target: select with online, evaluate with target
            with torch.no_grad():
                best_next = net_online(next_states).argmax(dim=1, keepdim=True)
                q_next = net_target(next_states).gather(1, best_next).squeeze(1)
                q_target = rewards + gamma * q_next * (1 - dones)

            loss = nn.functional.mse_loss(q_pred, q_target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if frame % target_update_freq == 0:
            net_target.load_state_dict(net_online.state_dict())

        if frame % checkpoint_freq == 0:
            ckpt_path = os.path.join(
                checkpoint_dir, f"dqn_checkpoint_frame_{frame}.pth"
            )
            torch.save(
                {
                    "frame": frame,
                    "model_state": net_online.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epsilon": epsilon,
                    "episode_rewards": episode_rewards,
                },
                ckpt_path,
            )
            logger.info("Saved checkpoint: %s", ckpt_path)

    env.close()
    return net_online, episode_rewards


# %% [code]
import matplotlib.pyplot as plt

gamma_list = [0.8, 0.9, 0.99]
all_rewards = {}

checkpoint_dir = Path("checkpoints_gamma")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

for gamma in gamma_list:
    print(f"\n=== Training with γ = {gamma} ===")
    model, rewards = train_dqn(max_frames=1_000_000, gamma=gamma)
    all_rewards[gamma] = rewards

    fname = checkpoint_dir / f"dqn_gamma_{gamma:.2f}.pth"
    torch.save(model.state_dict(), fname)
    print(f"Saved model weights for γ={gamma} to {fname}")

plt.figure(figsize=(12, 6))
for gamma, rewards in all_rewards.items():
    if len(rewards) >= 50:
        smoothed = [sum(rewards[i - 50 : i]) / 50 for i in range(50, len(rewards) + 1)]
        plt.plot(range(50, len(rewards) + 1), smoothed, label=f"γ = {gamma}")
    else:
        plt.plot(rewards, label=f"γ = {gamma}")

plt.xlabel("Episode")
plt.ylabel("Total Reward (Smoothed)")
plt.title("DQN Learning Curves for Different γ Values")
plt.legend(title="Gamma")
plt.grid(True)
plt.tight_layout()
# Zapisz wykres do pliku, jeśli potrzebujesz
plt.savefig("dqn_gamma_comparison.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [code] {"id":"kf_1oH3OkBMM","execution":{"iopub.status.busy":"2025-05-03T17:30:39.981218Z","iopub.execute_input":"2025-05-03T17:30:39.981963Z","iopub.status.idle":"2025-05-03T17:32:44.833867Z","shell.execute_reply.started":"2025-05-03T17:30:39.981929Z","shell.execute_reply":"2025-05-03T17:32:44.832945Z"},"jupyter":{"outputs_hidden":false}}
# trained_net, episode_rewards = train_dqn(
#     max_frames=2_500_000,
#     precomputed_weights_path="/kaggle/input/dqn_check9000/pytorch/default/1/dqn_checkpoint_frame_900000.pth"
# )

# %% [code] {"id":"9et31CuEyo4z","execution":{"iopub.status.busy":"2025-05-03T17:27:53.694253Z","iopub.status.idle":"2025-05-03T17:27:53.694502Z","shell.execute_reply.started":"2025-05-03T17:27:53.694391Z","shell.execute_reply":"2025-05-03T17:27:53.694402Z"},"jupyter":{"outputs_hidden":false}}
# from pathlib import Path
# Path("checkpoints").mkdir(exist_ok=True)

# # save only the weights
# torch.save(
#     trained_net.state_dict(),
#     WEIGHTS_PATH
# )
# logger.info("✅ Saved model weights to %s", WEIGHTS_PATH)

# %% [code] {"id":"Xqq44sCuGryB","execution":{"iopub.status.busy":"2025-05-03T17:27:53.695155Z","iopub.status.idle":"2025-05-03T17:27:53.695396Z","shell.execute_reply.started":"2025-05-03T17:27:53.695261Z","shell.execute_reply":"2025-05-03T17:27:53.695270Z"},"scrolled":true,"jupyter":{"outputs_hidden":false}}


# def record_dqn_playback(
#     weights_path : str,
#     episodes     : int    = 5,
#     video_dir    : str    = "videos",
#     prefix       : str    = "dqn_eval",
#     delay        : float  = 0.05,
# ) -> None:
#     logger = logging.getLogger(__name__)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     Path(video_dir).mkdir(parents=True, exist_ok=True)

#     base = gym.make(
#         ENV_NAME,
#         render_mode="rgb_array",
#         obs_type="grayscale",
#         frameskip=4
#     )
#     wrapped = ResizeObservation(base, shape=(84,84))
#     wrapped = FrameStackObservation(wrapped, stack_size=4)

#     env = RecordVideo(
#         wrapped,
#         video_folder=video_dir,
#         name_prefix=prefix,
#         episode_trigger=lambda ep: True  # record every episode
#     )

#     obs_shape = env.observation_space.shape   # (4,84,84)
#     n_actions = env.action_space.n
#     model = DQN(obs_shape, n_actions).to(device)
#     state_dict = torch.load(weights_path, map_location=device)
#     model.load_state_dict(state_dict)
#     model.eval()

#     for episode in range(1, episodes+1):
#         obs, _ = env.reset()
#         done = False
#         total_reward = 0.0
#         logger.info("Recording episode %d", episode)

#         # Record the first frame as well
#         frame = env.render()  # returns an RGB image that gets saved
#         time.sleep(delay)

#         while not done:
#             tensor = torch.tensor([obs], dtype=torch.float32, device=device)  # (1,4,84,84)
#             with torch.no_grad():
#                 action = int(model(tensor).argmax(dim=1).item())

#             obs, reward, term, trunc, _ = env.step(action)
#             done = term or trunc
#             total_reward += reward

#             frame = env.render()  # record this frame
#             time.sleep(delay)

#         logger.info("Episode %d total reward %.2f", episode, total_reward)

#     env.close()
#     logger.info("Videos saved to %s", os.path.abspath(video_dir))


# record_dqn_playback(
#     weights_path=WEIGHTS_PATH,
#     episodes=1,
#     video_dir="videos",
#     prefix="dqn_assault",
#     delay=0.1
# )

# %% [code] {"execution":{"iopub.status.busy":"2025-05-03T17:27:53.696990Z","iopub.status.idle":"2025-05-03T17:27:53.697286Z","shell.execute_reply.started":"2025-05-03T17:27:53.697120Z","shell.execute_reply":"2025-05-03T17:27:53.697136Z"},"jupyter":{"outputs_hidden":false}}
# import matplotlib.pyplot as plt


# plt.figure(figsize=(8,4))
# plt.plot(episode_rewards, label="Episode Reward")
# plt.xlabel("Episode")
# plt.ylabel("Total Reward")
# plt.title("DQN Learning Curve on Skiing-v5")
# plt.grid(True)
# plt.legend()
# plt.savefig("learning_curve.png", dpi=150, bbox_inches="tight")
# plt.close()

# window = 50
# if len(episode_rewards) >= window:
#     smooth = [
#         sum(episode_rewards[i-window:i]) / window
#         for i in range(window, len(episode_rewards)+1)
#     ]
#     plt.figure(figsize=(8,4))
#     plt.plot(range(window, len(episode_rewards)+1), smooth,
#              label=f"{window}-Episode Moving Avg")
#     plt.xlabel("Episode")
#     plt.ylabel("Average Reward")
#     plt.title("Smoothed Learning Curve")
#     plt.grid(True)
#     plt.legend()
#     plt.savefig("learning_curve_smoothed.png", dpi=150, bbox_inches="tight")
#     plt.close()

# print("Plots saved as learning_curve.png and learning_curve_smoothed.png")
