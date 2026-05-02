"""
ppo.py — Baseline PPO (Proximal Policy Optimization) pour Frozen Lake.

PPO est un algorithme on-policy acteur-critique qui optimise directement la
politique via un objectif clipé limitant les mises à jour brusques.
Hyperparamètres par défaut de Stable-Baselines3 (lr=3e-4, gamma=0.99).

Référence : Schulman et al. (2017). Proximal Policy Optimization. arXiv:1707.06347.
"""

import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO

from utils import TrainingMetricsCallback

TOTAL_TIMESTEPS = 50_000


def train_ppo(env_fn, seed=0, total_timesteps=TOTAL_TIMESTEPS):
    """
    Entraîne PPO sur l'environnement fourni.

    Paramètres
    ----------
    env_fn : callable
        Fonction sans argument retournant un gym.Env.
    seed : int
        Graine aléatoire pour la reproductibilité.
    total_timesteps : int
        Nombre de pas d'entraînement.

    Retourne
    --------
    tuple : (model, episode_rewards, episode_falls)
    """
    env = env_fn()
    callback = TrainingMetricsCallback()
    model = PPO("MlpPolicy", env, verbose=0, seed=seed)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.close()
    return model, callback.episode_rewards, callback.episode_falls
