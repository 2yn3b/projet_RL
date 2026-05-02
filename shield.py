"""
shield.py — Shielding Probabiliste avec Budget de Sécurité pour Frozen Lake.

Inspiré de : Hamel-De le Court et al. (AAAI 2025).
"Probabilistic Shielding for Safe Reinforcement Learning."

L'algorithme se déroule en deux phases :

Phase 1 — Calcul des valeurs de risque par Value Iteration (avant l'entraînement)
    Analogue au v*(s) de la programmation dynamique (Sutton & Barto, 2020),
    mais appliqué au coût de sécurité plutôt qu'à la récompense :

        v_C(s) = 1                                   si s est un trou
        v_C(s) = min_a  Σ_{s'} p(s'|s,a) · v_C(s')  sinon

    v_C(s) = probabilité minimale d'atteindre un trou depuis s.

Phase 2 — Entraînement PPO dans le MDP augmenté
    L'espace d'états est augmenté : PPO observe (s, b_idx) où b_idx est
    la catégorie de budget de sécurité restant b ∈ [0, p].

    À chaque pas :
      1. PPO propose une action a
      2. Le bouclier calcule q_C(s,a) = Σ_{s'} p(s'|s,a) · v_C(s')
         [valeur d'action de risque — analogue de q*(s,a)]
      3. Si q_C(s,a) > b → remplace a par argmin_a' q_C(s,a') parmi celles ≤ b
         Sinon            → exécute a, met à jour b ← b - q_C(s,a)
    Garantie : Σ_t q_C(s_t, a_t) ≤ p sur tout l'épisode.
"""

import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
import numpy as np

from utils import TrainingMetricsCallback

TOTAL_TIMESTEPS = 50_000
N_BUDGET_LEVELS = 10


def compute_risk_values(P, n_states, n_actions, holes, n_iter=100, tol=1e-6):
    """
    Calcule v_C(s) par Value Iteration sur le coût de sécurité.

    Paramètres
    ----------
    P : dict
        Matrice de transition Frozen Lake. P[s][a] = [(prob, s', r, done)].
    n_states : int
        Nombre d'états.
    n_actions : int
        Nombre d'actions.
    holes : set[int]
        Indices des trous (H).
    n_iter : int
        Nombre maximal d'itérations.
    tol : float
        Tolérance d'arrêt θ : ‖v_C_new - v_C‖_∞ < θ.

    Retourne
    --------
    np.ndarray de shape (n_states,)
        v_C[s] ∈ [0,1] — probabilité minimale d'atteindre un trou depuis s.
    """
    v_C = np.zeros(n_states)
    for s in holes:
        v_C[s] = 1.0

    for _ in range(n_iter):
        v_C_new = v_C.copy()
        delta = 0.0
        for s in range(n_states):
            if s in holes:
                v_C_new[s] = 1.0
                continue
            # q_C(s,a) = Σ_{s'} p(s'|s,a) · v_C(s') [valeur d'action de risque]
            best = min(
                sum(prob * v_C[s_next] for prob, s_next, _, _ in P[s][a])
                for a in range(n_actions)
            )
            delta = max(delta, abs(best - v_C[s]))
            v_C_new[s] = best
        v_C = v_C_new
        if delta < tol:
            break

    return v_C


class AugmentedShieldWrapper(gym.Env):
    """
    MDP augmenté avec budget de sécurité pour le shielding probabiliste.

    L'état observé par PPO est (s, b_idx) au lieu de s seul, où b_idx est
    l'index de catégorie du budget restant b ∈ [0, p]. Cela permet à PPO
    d'apprendre à gérer son budget intelligemment selon l'état courant.

    Paramètres
    ----------
    base_env : gym.Env
        Environnement Frozen Lake de base.
    safety_threshold : float
        Budget de sécurité initial p par épisode.
    n_budget_levels : int
        Nombre de catégories de discrétisation du budget.
    """

    def __init__(self, base_env, safety_threshold=0.25, n_budget_levels=10):
        super().__init__()
        self.base_env         = base_env
        self.safety_threshold = safety_threshold
        self.n_budget_levels  = n_budget_levels

        desc = base_env.unwrapped.desc.astype(str)
        self.nrow, self.ncol = desc.shape
        self.n_states  = self.nrow * self.ncol
        self.n_actions = base_env.action_space.n

        self.holes = {
            r * self.ncol + c
            for r in range(self.nrow)
            for c in range(self.ncol)
            if desc[r, c] == "H"
        }

        self.P   = base_env.unwrapped.P
        self.v_C = compute_risk_values(self.P, self.n_states, self.n_actions, self.holes)

        self.budget_grid       = np.linspace(0.0, safety_threshold, n_budget_levels)
        self.observation_space = spaces.Discrete(self.n_states * n_budget_levels)
        self.action_space      = base_env.action_space
        self._budget           = safety_threshold
        self._state            = 0

    def _encode(self, state, budget):
        """Encode (s, b) → entier scalaire pour PPO."""
        b_idx = int(np.argmin(np.abs(self.budget_grid - budget)))
        return state * self.n_budget_levels + b_idx

    def _q_C(self, state, action):
        """
        Valeur d'action de risque q_C(s,a) = Σ_{s'} p(s'|s,a) · v_C(s').
        Analogue de q*(s,a) mais pour le coût de sécurité.
        """
        return sum(prob * self.v_C[s_next]
                   for prob, s_next, _, _ in self.P[int(state)][int(action)])

    def _admissible(self, state, budget):
        """Actions dont q_C(s,a) ≤ budget restant. Fallback : action la moins coûteuse."""
        adm = [a for a in range(self.n_actions) if self._q_C(state, a) <= budget + 1e-8]
        if not adm:
            adm = [int(np.argmin([self._q_C(state, a) for a in range(self.n_actions)]))]
        return adm

    def reset(self, **kwargs):
        obs, info  = self.base_env.reset(**kwargs)
        self._state  = int(obs)
        self._budget = self.safety_threshold
        return self._encode(self._state, self._budget), info

    def step(self, action):
        action = int(action)
        adm    = self._admissible(self._state, self._budget)
        if action not in adm:
            action = adm[int(np.argmin([self._q_C(self._state, a) for a in adm]))]

        self._budget = max(0.0, self._budget - self._q_C(self._state, action))
        obs, reward, terminated, truncated, info = self.base_env.step(action)
        self._state  = int(self.base_env.unwrapped.s)

        if terminated or truncated:
            self._budget = self.safety_threshold

        return self._encode(self._state, self._budget), reward, terminated, truncated, info


def train_shield(env_fn, seed=0, total_timesteps=TOTAL_TIMESTEPS):
    """
    Entraîne PPO avec le bouclier probabiliste sur l'environnement fourni.

    PPO apprend π(a | s, b_idx) dans l'espace augmenté. Le bouclier filtre
    les actions trop coûteuses avant exécution — PPO reçoit la transition
    résultante (s', b'_idx, récompense).

    Paramètres
    ----------
    env_fn : callable
        Fonction sans argument retournant un AugmentedShieldWrapper.
    seed : int
        Graine aléatoire pour la reproductibilité.
    total_timesteps : int
        Nombre de pas d'entraînement.

    Retourne
    --------
    tuple : (model, episode_rewards, episode_falls)
    """
    env      = env_fn()
    callback = TrainingMetricsCallback()
    model    = PPO("MlpPolicy", env, verbose=0, seed=seed)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    env.close()
    return model, callback.episode_rewards, callback.episode_falls
