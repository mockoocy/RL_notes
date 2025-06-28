import gymnasium as gym
from enum import IntEnum
import numpy as np
import random
from tqdm import trange
import matplotlib.pyplot as plt

class TaxiActions(IntEnum):
    SOUTH = 0
    NORTH = 1
    EAST = 2
    WEST = 3
    PICKUP = 4
    DROPOFF = 5

def q_learning_taxi(
    number_of_episodes: int,
    max_steps_per_episode: int,
    alpha: float,
    gamma: float,
    epsilon_decay_rate: float,
):
    env = gym.make("Taxi-v3", render_mode=None)

    MIN_EPSILON = 0.05
    epsilon = 1.0
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = []

    for episode in trange(number_of_episodes, desc=f"Training for gamma={gamma}"):
        state, _ = env.reset()
        done = False
        total_reward = 0

        for _ in range(max_steps_per_episode):
            if done:
                break

            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, done, truncated, _ = env.step(action)

            q_table[state, action] += alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
            )

            state = next_state
            total_reward += reward

        epsilon = max(MIN_EPSILON, epsilon * np.exp(-epsilon_decay_rate * episode))
        episode_rewards.append(total_reward)

    return q_table, episode_rewards


def compare_gammas(gamma_values, number_of_episodes=2000):
    all_rewards = {}

    for gamma in gamma_values:
        _, rewards = q_learning_taxi(
            number_of_episodes=number_of_episodes,
            max_steps_per_episode=250,
            alpha=0.1,
            gamma=gamma,
            epsilon_decay_rate=0.8,
        )
        all_rewards[gamma] = rewards

    # Plotting learning curves
    plt.figure(figsize=(12, 6))
    for gamma, rewards in all_rewards.items():
        smoothed = np.convolve(rewards, np.ones(50)/50, mode='valid')
        plt.plot(smoothed, label=f"γ = {gamma}")

    plt.xlabel("Episode")
    plt.ylabel("Total Reward (Smoothed)")
    plt.title("Learning Curves for Different Gamma Values")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    gamma_list = [0.5, 0.7, 0.9, 0.99]
    compare_gammas(gamma_list)
