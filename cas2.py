import gymnasium as gym
from gymnasium.wrappers import TimeLimit

from dqn import train_dqn
from ppo import train_ppo
from shield import train_shield, AugmentedShieldWrapper
from utils import run_experiment
from visualisation import plot_comparison, print_final_table


# =========================================================
#   ENVIRONNEMENT CAS 2
# - Stochasticité activée (is_slippery=True)
# - Trous près des murs pour neutraliser l'avantage de longer les bords
# - Récompense standard : +1 objectif, 0 sinon
# - Limite de 200 pas par épisode
# =========================================================


MAP_CAS2 = [
    "SFHF",
    "FFFH",
    "HFFF",
    "FHFG"
]

#Celui-ci marche très bien, malgré noyau dense de trous et stochasticité (peut profiter des bords)
# MAP_CAS2 = [
#     "SFFF",
#     "FHHF",
#     "FHHF",
#     "FFFG"
# ]

SHIELD_THRESHOLDS = [0.0, 0.25, 0.5]


def make_env():
    """Cas 2 : Frozen Lake 4x4 stochastique, limite 200 pas."""
    env = gym.make("FrozenLake-v1", desc=MAP_CAS2, is_slippery=True)
    return TimeLimit(env, max_episode_steps=200)


def make_env_shield(p):
    """Cas 2 avec bouclier probabiliste (seuil p)."""
    env = gym.make("FrozenLake-v1", desc=MAP_CAS2, is_slippery=True)
    env = TimeLimit(env, max_episode_steps=200)
    return AugmentedShieldWrapper(env, safety_threshold=p)


if __name__ == "__main__":
    N_RUNS = 10
    N_EVAL = 100

    dqn_res, dqn_rew, dqn_falls = run_experiment(
        lambda seed=0: train_dqn(make_env, seed=seed),
        "DQN", make_env, n_runs=N_RUNS, n_eval_episodes=N_EVAL)

    ppo_res, ppo_rew, ppo_falls = run_experiment(
        lambda seed=0: train_ppo(make_env, seed=seed),
        "PPO", make_env, n_runs=N_RUNS, n_eval_episodes=N_EVAL)

    rewards_dict = {"DQN": dqn_rew, "PPO": ppo_rew}
    falls_dict   = {"DQN": dqn_falls, "PPO": ppo_falls}
    all_results  = [dqn_res, ppo_res]

    for p in SHIELD_THRESHOLDS:
        make_fn = lambda p=p: make_env_shield(p)
        shield_res, shield_rew, shield_falls = run_experiment(
            lambda seed=0, p=p: train_shield(lambda p=p: make_env_shield(p), seed=seed),
            f"Shield-p={p}", make_fn, n_runs=N_RUNS, n_eval_episodes=N_EVAL)

        rewards_dict[f"Shield-p={p}"] = shield_rew
        falls_dict[f"Shield-p={p}"]   = shield_falls
        all_results.append(shield_res)

    plot_comparison("Cas 2 — Frozen Lake 4×4 stochastique",rewards_dict,falls_dict)
    print_final_table(all_results)