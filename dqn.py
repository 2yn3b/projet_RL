"""
dqn.py — Baseline DQN (Deep Q-Network) pour Frozen Lake.

DQN est un algorithme off-policy qui apprend la fonction de valeur d'action
optimale q*(s,a) via un réseau de neurones, un experience replay buffer et
un réseau cible pour stabiliser l'apprentissage.

Référence : Mnih et al. (2015). Human-level control through deep RL. Nature.
"""

import gymnasium as gym
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import DQN

from utils import TrainingMetricsCallback

LEARNING_RATE   = 6e-4
GAMMA           = 0.85
TOTAL_TIMESTEPS = 50_000


def train_dqn(env_fn, seed=0, total_timesteps=TOTAL_TIMESTEPS):
    """
    Entraîne DQN sur l'environnement fourni.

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
    model = DQN("MlpPolicy", env, verbose=0, seed=seed,learning_rate=LEARNING_RATE, gamma=GAMMA)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.close()
    return model, callback.episode_rewards, callback.episode_falls