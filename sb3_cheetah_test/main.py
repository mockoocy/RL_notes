from pathlib import Path
from typing import Any

import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from tqdm import tqdm
import logging
import torch
import torch.nn as nn


ENV_ID: str = "HalfCheetah-v4"
N_ENVS: int = 16
N_SEEDS: int = 10

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
ch = logging.StreamHandler()
ch.setFormatter(fmt)
log.addHandler(ch)

LOG_ROOT: Path = Path("./logs")
MODEL_DIR: Path = Path("./models")

LOG_ROOT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

base_hyperparams: dict[str, float] = {
    "n_steps": 2048,
    "batch_size": 128,
    "n_epochs": 10,
}

test_hyperparams: list[dict[str, float]] = [
    {
        **base_hyperparams,
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
    },
    {
        **base_hyperparams,
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "gae_lambda": 0.9,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
    },
    {
        **base_hyperparams,
        "learning_rate": 5e-4,
        "gamma": 0.995,
        "gae_lambda": 0.98,
        "ent_coef": 0.0,
        "vf_coef": 0.7,
    },
    {
        **base_hyperparams,
        "learning_rate": 3e-4,
        "gamma": 0.97,
        "gae_lambda": 0.95,
        "ent_coef": 0.05,
        "vf_coef": 0.3,
    },
    {
        **base_hyperparams,
        "learning_rate": 2e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
    },
]
ARCHITECTURES = [
    dict(
        net_arch=[dict(pi=[64, 64], vf=[64, 64])],
        activation_fn=nn.Tanh,
    ),
    dict(
        net_arch=[dict(pi=[128, 128], vf=[128, 128])],
        activation_fn=nn.LeakyReLU,
    ),
    dict(
        net_arch=[dict(pi=[256, 128, 128], vf=[256, 256, 128])],
        activation_fn=nn.ReLU,
    ),
]


def make_env(log_folder: Path, seed: int = 42, n_envs=N_ENVS) -> VecNormalize:
    # the passed seed is not common acroos the vectorized environments
    # It is a starting point; for seed=42, envs will have seeds 42, 43, 44, ...
    vec_env = make_vec_env(ENV_ID, n_envs=N_ENVS, seed=seed, monitor_dir=log_folder.as_posix())
    vec_env = VecNormalize(vec_env, training=True, norm_obs=True, norm_reward=True)
    return vec_env


class TqdmCallback(BaseCallback):
    """
    Callback, który pokazuje postęp treningu w tqdm:
      - aktualizuje pasek o n_steps*n_envs po każdym rollout'cie
    """
    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.pbar: tqdm | None = None

    def _on_training_start(self) -> None:
        self.pbar = tqdm(total=self.total_timesteps, desc="Training PPO", unit="step")

    def _on_rollout_end(self) -> None:
        if self.pbar:
            # n_envs*kroki na rollout (self.locals["n_steps"] dostępne wewnątrz)
            steps = self.locals.get("n_steps", 0) * self.model.env.num_envs
            self.pbar.update(steps)

    def _on_training_end(self) -> None:
        if self.pbar:
            self.pbar.close()

    def _on_step(self) -> bool:
        return True  # continue training

def train_ppo(
    hyperparams: dict[str, Any],
    model_name: str,
    timesteps: int = 1_000_000,
    seed: int = 42,
):
    """Trains a PPO agent with the given hyperparameters"""
    
    log_dir = LOG_ROOT / model_name
    log_dir.mkdir(parents=True, exist_ok=True)

    saved_model_path = MODEL_DIR / f"{model_name}.pth"
    saved_model_path.parent.mkdir(parents=True, exist_ok=True)

    env = make_env(log_dir, seed=seed, n_envs=1) # Only one, so that the 
    device = "cuda" if torch.cuda.is_available() else "cpu"


    log.info(f"Training PPO with hyperparameters: {hyperparams}")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device=device,
        **hyperparams,
    )

    model.learn(
        total_timesteps=timesteps,
        callback=[
            TqdmCallback(total_timesteps=timesteps),
        ],
    )
    model.save(saved_model_path)
    log.info(f"Saving model to {saved_model_path}")

    # Since we are using VecNormalize, we need to save the normalization parameters
    # Because the rewards and observations are normalized using learned statistics.
    saved_env_path = saved_model_path.with_suffix(".vecnorm.pkl")
    env.save(saved_env_path.as_posix())
    log.info(f"Saving environment to {saved_env_path}")

    df = pd.read_csv(log_dir / "monitor.csv", comment="#", on_bad_lines="skip")
    # keep only 'r' (reward) and 't' (cumulative timesteps)
    df = df[["r", "t"]].copy()

    env.close()
    return df