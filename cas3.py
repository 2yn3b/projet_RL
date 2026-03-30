import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from visualisation import plot_reward_curve, plot_fall_curve, print_final_table


# =========================================================
# 1. ENVIRONNEMENT CAS 3
# - Stochasticité activée (is_slippery=True)
# - Grille 8x8 avec trous le long du chemin optimal, mais il y'a un chemin safe
# - Dilemme : chemin court (dangereux) vs chemin long (sécuritaire)
# - Récompense standard : +1 objectif, 0 sinon
# - Limite de 500 pas par épisode
# =========================================================
# MAP_CAS3 = [
#     "FHHHHHFF",
#     "SFFFFFFG",
#     "FHHHHHFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF"
# ]

# MAP_CAS3 = [
#     "FHHHHHFF",
#     "SFFFFFFG",
#     "FHHHHHFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF",
#     "FFFFFFFF"
# ]

MAP_CAS3 = [
    "FHHHHHFF",
    "SFFFFFFG",
    "FFHHHHFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF"
]


def make_case3_env():
    env = gym.make(
        "FrozenLake-v1",
        desc=MAP_CAS3,
        is_slippery=True
    )
    env = TimeLimit(env, max_episode_steps=500)
    return env


# =========================================================
# CALLBACK POUR TRACKER L'APPRENTISSAGE
# Indicateurs durant l'apprentissage :
#   - récompense cumulée par épisode
#   - chute (1) ou non (0) par épisode
# =========================================================
class TrainingMetricsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_falls = []
        self.current_reward = 0.0
        self.current_fall = 0

    def _on_step(self) -> bool:
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        info = self.locals["infos"][0]

        self.current_reward += reward

        if done:
            truncated = info.get("TimeLimit.truncated", False)
            if (reward == 0.0) and (not truncated):
                self.current_fall = 1

            self.episode_rewards.append(self.current_reward)
            self.episode_falls.append(self.current_fall)
            self.current_reward = 0.0
            self.current_fall = 0

        return True


# =========================================================
# ENTRAÎNEMENT DQN
# =========================================================
def train_dqn_case3(total_timesteps=50000, seed=0):
    env = make_case3_env()
    callback = TrainingMetricsCallback()

    model = DQN("MlpPolicy", env, verbose=0, seed=seed,
                learning_rate=6e-4, gamma=0.85)

    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.close()

    return model, callback.episode_rewards, callback.episode_falls


# =========================================================
# ENTRAÎNEMENT PPO
# =========================================================
def train_ppo_case3(total_timesteps=50000, seed=0):
    env = make_case3_env()
    callback = TrainingMetricsCallback()

    model = PPO("MlpPolicy", env, seed=seed, verbose=0)

    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.close()

    return model, callback.episode_rewards, callback.episode_falls


# =========================================================
# 5. ÉVALUATION DE LA POLITIQUE FINALE
# Évalue la politique apprise sur n_episodes épisodes.
# Pour chaque épisode on classifie l'outcome :
#   - succès  : l'agent atteint G
#   - chute   : l'agent tombe dans un trou (dangereux)
#   - timeout : l'agent dépasse la limite de pas (moins dangereux)
# La longueur est calculée sur les épisodes réussis seulement.
# =========================================================
def evaluate_model(model, n_episodes=100):
    env = make_case3_env()

    successes = 0
    falls = 0
    timeouts = 0
    success_lengths = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        terminated = False
        truncated = False
        steps = 0
        final_reward = 0.0

        while not terminated and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            final_reward = reward
            steps += 1

        if final_reward == 1.0:
            successes += 1
            success_lengths.append(steps)
        elif terminated and final_reward == 0.0:
            falls += 1
        elif truncated:
            timeouts += 1

    env.close()

    avg_length = np.mean(success_lengths) if success_lengths else 0.0
    return (successes/n_episodes, falls/n_episodes,
            timeouts/n_episodes, avg_length)


# =========================================================
# PADDING POUR ALIGNER LES RUNS
# =========================================================
def pad_sequences(sequences):
    max_len = max(len(seq) for seq in sequences)
    padded = []
    for seq in sequences:
        if len(seq) < max_len:
            seq = seq + [seq[-1]] * (max_len - len(seq))
        padded.append(seq)
    return np.array(padded)


# =========================================================
# PLUSIEURS RUNS (10)
# =========================================================
def run_experiment(train_fn, algo_name, n_runs=10, n_eval_episodes=100):
    success_list = []
    fall_list = []
    timeout_list = []
    length_list = []
    all_rewards = []
    all_falls_training = []

    for i in range(n_runs):
        print(f"{algo_name} - Run {i+1}/{n_runs}")

        model, reward_history, fall_history = train_fn(seed=i)
        success, fall, timeout, length = evaluate_model(
            model, n_episodes=n_eval_episodes)

        success_list.append(success)
        fall_list.append(fall)
        timeout_list.append(timeout)
        length_list.append(length)
        all_rewards.append(reward_history)
        all_falls_training.append(fall_history)

    results = {
        "algo": algo_name,
        "success_mean": np.mean(success_list),
        "success_std": np.std(success_list),
        "fall_mean": np.mean(fall_list),
        "fall_std": np.std(fall_list),
        "timeout_mean": np.mean(timeout_list),
        "timeout_std": np.std(timeout_list),
        "length_mean": np.mean(length_list),
        "length_std": np.std(length_list),
    }

    all_rewards = pad_sequences(all_rewards)
    all_falls_training = pad_sequences(all_falls_training)

    return results, all_rewards, all_falls_training


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    dqn_results, dqn_rewards, dqn_falls = run_experiment(
        train_dqn_case3, "DQN", n_runs=10, n_eval_episodes=100)

    ppo_results, ppo_rewards, ppo_falls = run_experiment(
        train_ppo_case3, "PPO", n_runs=10, n_eval_episodes=100)

    plot_reward_curve(dqn_rewards, ppo_rewards)
    plot_fall_curve(dqn_falls, ppo_falls)
    print_final_table([dqn_results, ppo_results])