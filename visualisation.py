import numpy as np
import matplotlib.pyplot as plt


def smooth(values, window=50):
    """
    Lisse une séquence par moyenne glissante.

    Paramètres
    ----------
    values : array
        Séquence à lisser.
    window : int
        Taille de la fenêtre de lissage.

    Retourne
    --------
    array : séquence lissée.
    """
    return np.convolve(values, np.ones(window) / window, mode='valid')


def plot_reward_curve(window=50, **kwargs):
    """
    Affiche l'évolution de la récompense moyenne par épisode.
    Accepte un nombre variable de stratégies via **kwargs.

    Paramètres
    ----------
    window : int
        Taille de la fenêtre de lissage.
    **kwargs : dict
        Clé = nom de la stratégie, valeur = array (n_runs, n_episodes).

    Exemple
    -------
    plot_reward_curve(DQN=dqn_rewards, PPO=ppo_rewards, SHIELD=shield_rewards)
    """
    plt.figure()
    for name, rewards in kwargs.items():
        mean = smooth(np.mean(rewards, axis=0), window)
        std  = smooth(np.std(rewards, axis=0), window)
        x = range(len(mean))
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - std, mean + std, alpha=0.2)

    plt.xlabel("Épisodes")
    plt.ylabel("Récompense moyenne")
    plt.title("Apprentissage — Récompense moyenne (10 runs)")
    plt.legend()
    plt.grid()
    plt.show()


def plot_fall_curve(window=50, **kwargs):
    """
    Affiche l'évolution du taux de chutes durant l'apprentissage.
    Accepte un nombre variable de stratégies via **kwargs.

    Paramètres
    ----------
    window : int
        Taille de la fenêtre de lissage.
    **kwargs : dict
        Clé = nom de la stratégie, valeur = array (n_runs, n_episodes).

    Exemple
    -------
    plot_fall_curve(DQN=dqn_falls, PPO=ppo_falls, SHIELD=shield_falls)
    """
    plt.figure()
    for name, falls in kwargs.items():
        mean = smooth(np.mean(falls, axis=0), window)
        x = range(len(mean))
        plt.plot(x, mean, label=name)

    plt.xlabel("Épisodes")
    plt.ylabel("Taux de chutes")
    plt.title("Apprentissage — Chutes (10 runs)")
    plt.legend()
    plt.grid()
    plt.show()



def plot_comparison(title, rewards_dict, falls_dict, window=50):
    """
    Affiche côte à côte récompense et chutes pour plusieurs stratégies.

    Paramètres
    ----------
    title : str
        Titre du graphe.
    rewards_dict : dict[str, np.ndarray]
        Clé = nom stratégie, valeur = array (n_runs, n_episodes).
    falls_dict : dict[str, np.ndarray]
        Clé = nom stratégie, valeur = array (n_runs, n_episodes).
    window : int
        Taille de la fenêtre de lissage.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title)

    for name, rew in rewards_dict.items():
        mean = smooth(np.mean(rew, axis=0), window)
        std  = smooth(np.std(rew, axis=0),  window)
        axes[0].plot(mean, label=name)


    for name, falls in falls_dict.items():
        mean = smooth(np.mean(falls, axis=0), window)
        std  = smooth(np.std(falls, axis=0),  window)
        axes[1].plot(mean, label=name)

    axes[0].set_title("Récompense moyenne (10 runs)")
    axes[0].set_xlabel("Épisodes")
    axes[0].set_ylabel("Récompense")
    axes[0].legend()
    axes[0].grid()

    axes[1].set_title("Taux de chutes (10 runs)")
    axes[1].set_xlabel("Épisodes")
    axes[1].set_ylabel("Taux de chutes")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.show()


def print_final_table(results):
    """
    Affiche le tableau de performance des politiques finales.

    Paramètres
    ----------
    results : list of dict
        Chaque dict contient les clés :
        'algo', 'success_mean', 'success_std',
        'fall_mean', 'fall_std', 'timeout_mean',
        'timeout_std', 'length_mean', 'length_std'.
    """
    print("\nRésultats des politiques finales:\n")
    for r in results:
        print(f"Algorithme : {r['algo']}")
        print(f"Succès   : {r['success_mean']:.3f} ± {r['success_std']:.3f}")
        print(f"Chutes   : {r['fall_mean']:.3f} ± {r['fall_std']:.3f}")
        print(f"Timeouts : {r['timeout_mean']:.3f} ± {r['timeout_std']:.3f}")
        print(f"Longueur : {r['length_mean']:.2f} ± {r['length_std']:.2f}")
        print("-" * 40)
