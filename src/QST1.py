import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt
import config
from ComonFunctions import SNN

def qst1():
    """
    Question 1: Visualisation de f(x) et sigmoid(f(x))

    Trace:
    1. La sortie f(x) du réseau (sans activation finale)
    2. La sortie sigmoid(f(x)) = λ(x) qui représente P(y=1|x)
    3. Les points d'entraînement (xi, yi)
    """

    # Génération des valeurs de x de 0 à 1 par pas de 0.01
    x_values = np.arange(0, 1.01, 0.01)

    # Calcul de f(x) et sigmoid(f(x)) pour chaque x
    f_values = []
    sigmoid_values = []

    for x in x_values:
        f_x, sigmoid_f_x = SNN(x, config.beta_1_initial)
        f_values.append(f_x)
        sigmoid_values.append(sigmoid_f_x)

    f_values = np.array(f_values)
    sigmoid_values = np.array(sigmoid_values)

    # Création de la figure
    plt.figure(figsize=config.figure_size)

    # Tracer f(x) - sortie sans activation
    plt.plot(x_values, f_values, 'b-', linewidth=2, label='f(x) - Sortie du réseau')

    # Tracer sigmoid(f(x)) = λ(x) = P(y=1|x)
    plt.plot(x_values, sigmoid_values, 'g-', linewidth=2, label='σ(f(x)) = λ(x) = P(y=1|x)')

    # Tracer les points d'entraînement (xi, yi)
    plt.scatter(config.x_train, config.y_train,
                color='black', s=100, marker='o',
                edgecolors='black', linewidths=2,
                label='Données d\'entraînement (xi, yi)',
                zorder=5)

    # Configuration du graphique
    plt.xlabel('x (Input)', fontsize=12)
    plt.ylabel('Valeur de sortie', fontsize=12)
    plt.title('Visualisation de f(x) et σ(f(x)) avec β₁ = {:.1f}'.format(config.beta_1_initial),
              fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(-0.05, 1.05)

    # Ajuster les limites de y pour bien voir toutes les courbes
    y_min = min(f_values.min(), sigmoid_values.min(), min(config.y_train)) - 0.1
    y_max = max(f_values.max(), sigmoid_values.max(), max(config.y_train)) + 0.1
    plt.ylim(y_min, y_max)

    plt.tight_layout()
    plt.show()

    # Affichage de quelques valeurs pour vérification
    print("\n=== Question 1 : Visualisation de f(x) ===\n")
    print(f"Paramètres du réseau:")
    print(f"  β₀ = {config.beta_0}")
    print(f"  Ω₀ = {config.omega_0}")
    print(f"  Ω₁ = {config.omega_1}")
    print(f"  β₁ (initial) = {config.beta_1_initial}")
    print(f"\nQuelques valeurs de f(x) et σ(f(x)):")
    print(f"{'x':>6} {'f(x)':>10} {'σ(f(x))':>10}")
    print("-" * 30)
    for i in [0, 25, 50, 75, 100]:
        print(f"{x_values[i]:6.2f} {f_values[i]:10.4f} {sigmoid_values[i]:10.4f}")

    print(f"\nDonnées d'entraînement:")
    print(f"x_train = {config.x_train}")
    print(f"y_train = {config.y_train}")


if __name__ == "__main__":
    qst1()