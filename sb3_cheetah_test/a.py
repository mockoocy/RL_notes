import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import optuna

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy

# ──────────────────────────────────────────────────────────────
# 1. Hyperparameter‐search space definition (Optuna)
# ──────────────────────────────────────────────────────────────

def sample_ppo_hyperparameters(trial):
    """
    Define the search space for PPO hyperparameters.
    Optuna will sample values from these ranges for each trial.
    """
    return {
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-5, 1e-3),
        "gamma": trial.suggest_uniform("gamma", 0.90, 0.9999),
        "clip_range": trial.suggest_uniform("clip_range", 0.1, 0.3),
        "ent_coef": trial.suggest_loguniform("ent_coef", 1e-8, 1e-2),
        "n_steps": trial.suggest_categorical("n_steps", [128, 256, 512, 1024]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        # You can add other PPO hyperparameters here if needed
    }


# ──────────────────────────────────────────────────────────────
# 2. Custom callback to log evaluation results during training
# ──────────────────────────────────────────────────────────────

class EvalLogger(BaseCallback):
    """
    A callback that periodically evaluates the current policy on a separate
    evaluation environment and stores (timestep, mean_reward) pairs.
    """
    def __init__(self, eval_env, eval_freq: int, n_eval_episodes: int = 5, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.timesteps = []
        self.mean_rewards = []

    def _on_step(self) -> bool:
        # Check if it's time to evaluate
        if self.n_calls % self.eval_freq == 0:
            # Evaluate current policy
            mean_reward, _ = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True,
                render=False,
            )
            # Record the (timestep, mean_reward)
            self.timesteps.append(self.num_timesteps)
            self.mean_rewards.append(mean_reward)
            if self.verbose > 0:
                print(f"[Eval] Timestep: {self.num_timesteps}  Mean reward: {mean_reward:.2f}")
        return True  # Returning True allows training to continue


# ──────────────────────────────────────────────────────────────
# 3. Objective function for Optuna
# ──────────────────────────────────────────────────────────────

def objective(trial):
    """
    Optuna objective function. For each trial (i.e., a single hyperparameter set),
    we train 10 independent PPO models (with different seeds), collect the
    evaluation curve from each, compute mean + std over seeds at each evaluation
    point, and return the final mean reward as the trial’s objective value.
    """

    # 3.1 Sample a hyperparameter configuration
    hyperparams = sample_ppo_hyperparameters(trial)

    # 3.2 Common settings
    env_id = "HalfCheetah-v4"
    total_timesteps = 500_000  # Train each seed for 500k steps
    n_seeds = 10
    eval_freq = 50_000         # Evaluate every 50k steps
    n_eval_episodes = 5        # Number of episodes per evaluation

    # 3.3 Data structures to accumulate curves from all seeds
    all_timesteps = None       # Will be set after first seed
    all_rewards_per_seed = []  # List of lists: for each seed, the evaluation rewards

    # 3.4 Loop over seeds
    for seed_idx in range(n_seeds):
        seed = seed_idx  # or any scheme: e.g. 0,1,2,...,9
        # 3.4.1 Create a fresh env & eval_env per seed
        def make_env():
            env = gym.make(env_id)
            env = Monitor(env)  # Wrap with Monitor to record episode stats
            env.seed(seed)
            return env

        # NOTE: PPO with VecNormalize requires a vectorized env
        train_env = DummyVecEnv([make_env for _ in range(1)])  # Single‐environment for simplicity
        train_env = VecNormalize(train_env, training=True, norm_obs=True, norm_reward=False)
        train_env.seed(seed)

        eval_env = DummyVecEnv([make_env for _ in range(1)])
        eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)
        eval_env.seed(seed)

        # 3.4.2 Create PPO model with sampled hyperparams and the current seed
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=hyperparams["learning_rate"],
            gamma=hyperparams["gamma"],
            clip_range=hyperparams["clip_range"],
            ent_coef=hyperparams["ent_coef"],
            n_steps=hyperparams["n_steps"],
            batch_size=hyperparams["batch_size"],
            verbose=0,
            seed=seed,
        )

        # 3.4.3 Attach EvalLogger callback
        eval_logger = EvalLogger(eval_env, eval_freq=eval_freq, n_eval_episodes=n_eval_episodes, verbose=0)
        # Train the model
        model.learn(total_timesteps=total_timesteps, callback=eval_logger)

        # Convert recorded curve to numpy array and store
        seed_timesteps = np.array(eval_logger.timesteps)          # shape: (n_eval_points,)
        seed_rewards = np.array(eval_logger.mean_rewards)         # shape: (n_eval_points,)
        all_rewards_per_seed.append(seed_rewards)

        # For the first seed, store the evaluation timesteps as reference
        if all_timesteps is None:
            all_timesteps = seed_timesteps
        else:
            # Sanity check: ensure same evaluation points
            assert np.array_equal(all_timesteps, seed_timesteps), "Evaluation timesteps mismatch between seeds"

        # Cleanup to free memory
        train_env.close()
        eval_env.close()
        del model

    # 3.5 Stack rewards: shape = (n_seeds, n_eval_points)
    rewards_matrix = np.vstack(all_rewards_per_seed)

    # 3.6 Compute mean & std over seeds at each evaluation point
    mean_rewards = rewards_matrix.mean(axis=0)
    std_rewards = rewards_matrix.std(axis=0)

    # 3.7 (Optional) Store the raw curves per trial for later plotting (via study.user_attrs)
    trial.set_user_attr("timesteps", all_timesteps.tolist())
    trial.set_user_attr("mean_rewards", mean_rewards.tolist())
    trial.set_user_attr("std_rewards", std_rewards.tolist())
    trial.set_user_attr("hyperparams", hyperparams)

    # 3.8 Use the final‐evaluation mean reward as the objective to maximize
    final_mean_reward = mean_rewards[-1]
    return final_mean_reward


# ──────────────────────────────────────────────────────────────
# 4. Main: run the Optuna study and plot the top‐3 curves
# ──────────────────────────────────────────────────────────────

def main():
    # 4.1 Create directories for saving plots/models
    os.makedirs("optuna_results", exist_ok=True)

    # 4.2 Create an Optuna study (maximize reward)
    study = optuna.create_study(direction="maximize", study_name="ppo_halfcheetah_hpo")

    # 4.3 Run hyperparameter optimization for a fixed number of trials (e.g., 3 trials)
    n_trials = 3
    study.optimize(objective, n_trials=n_trials)

    # 4.4 Retrieve top‐3 trials (ordered by objective value descending)
    top_trials = sorted(study.trials, key=lambda t: t.value, reverse=True)[:3]

    # 4.5 Plot the learning curves for each of the top 3 trials
    plt.figure(figsize=(10, 6))
    colors = ["tab:blue", "tab:orange", "tab:green"]

    for idx, trial in enumerate(top_trials):
        ts = np.array(trial.user_attrs["timesteps"])
        mean_rewards = np.array(trial.user_attrs["mean_rewards"])
        std_rewards = np.array(trial.user_attrs["std_rewards"])
        label = (
            f"Trial {trial.number} | final μ={mean_rewards[-1]:.1f}  "
            f"hp: lr={trial.user_attrs['hyperparams']['learning_rate']:.3e}, "
            f"γ={trial.user_attrs['hyperparams']['gamma']:.3f}"
        )

        # Plot mean curve
        plt.plot(ts, mean_rewards, color=colors[idx], label=label)
        # Plot ±1 std as shaded region
        plt.fill_between(
            ts,
            mean_rewards - std_rewards,
            mean_rewards + std_rewards,
            color=colors[idx],
            alpha=0.3
        )

    plt.xlabel("Training Timesteps")
    plt.ylabel("Mean Reward ± 1 STD")
    plt.title("PPO Training Curves on HalfCheetah-v4 (Top 3 Hyperparameter Sets)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()

    # 4.6 Save the figure
    plot_path = os.path.join("optuna_results", "ppo_hpo_learning_curves.png")
    plt.savefig(plot_path, dpi=300)
    print(f"\n▶️ Saved combined learning‐curve plot to: {plot_path}")

    # 4.7 Optionally: print best hyperparameters
    best_trial = study.best_trial
    print("\n🏆 Best trial:")
    print(f"  Trial number: {best_trial.number}")
    print(f"  Best final mean reward: {best_trial.value:.2f}")
    print("  Best hyperparameters:")
    for key, val in best_trial.user_attrs["hyperparams"].items():
        print(f"    • {key}: {val}")

    print("\n🔧 Hyperparameter optimization completed.")

if __name__ == "__main__":
    main()
