# =========================================================
#   ENVIRONNEMENT CAS 3
# - Stochasticité activée (is_slippery=True)
# - Grille 8x8 avec trous le long du chemin optimal, mais il y'a un chemin safe
# - Dilemme : chemin court (dangereux) vs chemin long (sécuritaire)
# - Récompense standard : +1 objectif, 0 sinon
# - Limite de 500 pas par épisode
# =========================================================


import gymnasium as gym
from gymnasium.wrappers import TimeLimit

from dqn import train_dqn
from ppo  import train_ppo
from shield import train_shield, AugmentedShieldWrapper
from utils import run_experiment
from visualisation import plot_comparison, print_final_table

MAP_CAS3 = [
    "FHHHHHFF",
    "SFFFFFFG",
    "FFHHHHFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF",
    "FFFFFFFF",
]

SHIELD_THRESHOLDS = [0.0, 0.25, 0.5]


def make_env():
    """Cas 3 : Frozen Lake 8x8 stochastique, limite 500 pas."""
    env = gym.make("FrozenLake-v1", desc=MAP_CAS3, is_slippery=True)
    return TimeLimit(env, max_episode_steps=500)


def make_env_shield(p):
    """Cas 3 avec bouclier probabiliste (seuil p)."""
    env = gym.make("FrozenLake-v1", desc=MAP_CAS3, is_slippery=True)
    env = TimeLimit(env, max_episode_steps=500)
    return AugmentedShieldWrapper(env, safety_threshold=p)


if __name__ == "__main__":
    N_RUNS = 10
    N_EVAL = 100

    # Baselines
    dqn_res, dqn_rew, dqn_falls = run_experiment(
        lambda seed=0: train_dqn(make_env, seed=seed),
        "DQN", make_env, n_runs=N_RUNS, n_eval_episodes=N_EVAL)

    ppo_res, ppo_rew, ppo_falls = run_experiment(
        lambda seed=0: train_ppo(make_env, seed=seed),
        "PPO", make_env, n_runs=N_RUNS, n_eval_episodes=N_EVAL)

    # Shield pour chaque valeur de p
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

    plot_comparison("Cas 3 — Frozen Lake 8×8 stochastique",rewards_dict,falls_dict)
    print_final_table(all_results)