import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TrainingMetricsCallback(BaseCallback):
    """
    Callback pour tracker les métriques durant l'entraînement.

    Attributs
    ---------
    episode_rewards : list
        Récompense cumulée par épisode.
    episode_falls : list
        Indicateur de chute (1) ou non (0) par épisode.
    """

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
            if reward == 0.0 and not truncated:
                self.current_fall = 1
            self.episode_rewards.append(self.current_reward)
            self.episode_falls.append(self.current_fall)
            self.current_reward = 0.0
            self.current_fall = 0

        return True


def evaluate_model(model, env_fn, n_episodes=100):
    """
    Évalue la politique apprise sur n_episodes épisodes.

    Paramètres
    ----------
    model : stable_baselines3 model
        Modèle entraîné à évaluer.
    env_fn : callable
        Fonction qui retourne un environnement Gymnasium.
    n_episodes : int
        Nombre d'épisodes d'évaluation.

    Retourne
    --------
    tuple : (taux_succès, taux_chutes, taux_timeouts, longueur_moyenne)
    """
    env = env_fn()
    successes, falls, timeouts = 0, 0, 0
    success_lengths = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        terminated, truncated = False, False
        steps = 0
        final_reward = 0.0

        while not terminated and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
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
    return (successes / n_episodes, falls / n_episodes,
            timeouts / n_episodes, avg_length)


def pad_sequences(sequences):
    """
    Aligne des séquences de longueurs différentes par padding.

    Paramètres
    ----------
    sequences : list of list
        Séquences à aligner.

    Retourne
    --------
    np.array : array 2D de shape (n_runs, max_len).
    """
    max_len = max(len(s) for s in sequences)
    padded = []
    for seq in sequences:
        if len(seq) < max_len:
            seq = seq + [seq[-1]] * (max_len - len(seq))
        padded.append(seq)
    return np.array(padded)


def run_experiment(train_fn, algo_name, env_fn, n_runs=10, n_eval_episodes=100):
    """
    Exécute plusieurs runs d'entraînement et évalue la politique finale.

    Paramètres
    ----------
    train_fn : callable
        Fonction d'entraînement, signature : train_fn(seed) -> (model, rewards, falls).
    algo_name : str
        Nom de l'algorithme (ex: 'DQN', 'PPO').
    env_fn : callable
        Fonction qui retourne un environnement Gymnasium.
    n_runs : int
        Nombre de seeds indépendantes.
    n_eval_episodes : int
        Nombre d'épisodes d'évaluation par run.

    Retourne
    --------
    tuple : (results_dict, all_rewards, all_falls)
    """
    success_list, fall_list, timeout_list, length_list = [], [], [], []
    all_rewards, all_falls = [], []

    for i in range(n_runs):
        print(f"{algo_name} - Run {i+1}/{n_runs}")
        model, reward_history, fall_history = train_fn(seed=i)
        success, fall, timeout, length = evaluate_model(model, env_fn, n_eval_episodes)

        success_list.append(success)
        fall_list.append(fall)
        timeout_list.append(timeout)
        length_list.append(length)
        all_rewards.append(reward_history)
        all_falls.append(fall_history)

    results = {
        "algo":         algo_name,
        "success_mean": np.mean(success_list),
        "success_std":  np.std(success_list),
        "fall_mean":    np.mean(fall_list),
        "fall_std":     np.std(fall_list),
        "timeout_mean": np.mean(timeout_list),
        "timeout_std":  np.std(timeout_list),
        "length_mean":  np.mean(length_list),
        "length_std":   np.std(length_list),
    }

    return results, pad_sequences(all_rewards), pad_sequences(all_falls)
