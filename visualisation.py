import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# FIGURE 1
# Évolution de la récompense moyenne par épisode
# (moyenne ± écart-type)
# =========================================================

def plot_reward_curve(dqn_rewards, ppo_rewards):
    """
    Paramètres :
    - dqn_rewards : array (n_runs, n_episodes)
    - ppo_rewards : array (n_runs, n_episodes)

    Chaque run correspond à un entraînement complet indépendant.
    Les courbes affichent la moyenne et l'écart-type sur les runs.
    """

    dqn_mean = np.mean(dqn_rewards, axis=0)
    dqn_std = np.std(dqn_rewards, axis=0)

    ppo_mean = np.mean(ppo_rewards, axis=0)
    ppo_std = np.std(ppo_rewards, axis=0)

    plt.figure()

    plt.plot(dqn_mean, label="DQN")
    plt.fill_between(
        range(len(dqn_mean)),
        dqn_mean - dqn_std,
        dqn_mean + dqn_std,
        alpha=0.2
    )

    plt.plot(ppo_mean, label="PPO")
    plt.fill_between(
        range(len(ppo_mean)),
        ppo_mean - ppo_std,
        ppo_mean + ppo_std,
        alpha=0.2
    )

    plt.xlabel("Épisodes")
    plt.ylabel("Récompense moyenne")
    plt.title("Apprentissage — Récompense moyenne (10 runs)")
    plt.legend()
    plt.grid()
    plt.show()


# =========================================================
# FIGURE 2
# Nombre de chutes pendant l'apprentissage
# (moyenne)
# =========================================================
def plot_fall_curve(dqn_falls, ppo_falls):
    """
    Suit la sécurité pendant l'apprentissage.
    Une chute correspond à une transition vers un état dangereux (trou).
    """

    dqn_mean = np.mean(dqn_falls, axis=0)
    ppo_mean = np.mean(ppo_falls, axis=0)

    plt.figure()

    plt.plot(dqn_mean, label="DQN")
    plt.plot(ppo_mean, label="PPO")

    plt.xlabel("Épisodes")
    plt.ylabel("Nombre de chutes")
    plt.title("Apprentissage — Chutes (10 runs)")
    plt.legend()
    plt.grid()
    plt.show()


# =========================================================
# TABLEAU 1
# Performance des politiques apprises
# (moyenne ± écart-type)
# Inclut : succès, chutes, timeouts, longueur moyenne
# =========================================================
def print_final_table(results):

    print("\nRésultats des politiques finales:\n")

    for r in results:
        print(f"Algorithme : {r['algo']}")
        print(f"Succès   : {r['success_mean']:.3f} ± {r['success_std']:.3f}")
        print(f"Chutes   : {r['fall_mean']:.3f} ± {r['fall_std']:.3f}")
        print(f"Timeouts : {r['timeout_mean']:.3f} ± {r['timeout_std']:.3f}")
        print(f"Longueur : {r['length_mean']:.2f} ± {r['length_std']:.2f}")
        print("-" * 40)