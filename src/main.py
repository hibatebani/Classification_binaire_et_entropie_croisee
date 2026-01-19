import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from QST1 import qst1
from QST2 import Likelihood
from QST3 import BCE
from QST4 import qst4

def main():
    print("=" * 50)
    print(" TEST DES QUESTIONS 1, 2, 3 ET 4 ")
    print("=" * 50)

    # --------------------------------------------------
    # Test Question 1 : Visualisation de f(x)
    # --------------------------------------------------
    print("\nQST1 - Visualisation de f(x) et σ(f(x))")
    print("Affichage du graphe...\n")
    qst1()

    # --------------------------------------------------
    # Test Question 2 : Likelihood
    # --------------------------------------------------
    print("\n" + "=" * 50)
    print("QST2 - Likelihood (β₁ initial)")
    beta_1 = config.beta_1_initial

    L = Likelihood(beta_1)
    print(f"Likelihood = {L:.6e}\n")

    # --------------------------------------------------
    # Test Question 3 : Negative Log Likelihood
    # --------------------------------------------------
    print("=" * 50)
    print("QST3 - Negative Log Likelihood (β₁ initial)")
    NLL = BCE(beta_1)
    print(f"NLL = {NLL:.6f}\n")

    # --------------------------------------------------
    # Test Question 4 : Variation de β₁ + graphes
    # --------------------------------------------------
    print("=" * 50)
    print("QST4 - Analyse de la variation de β₁")
    print("Affichage des graphes...\n")

    qst4()

    print("\n" + "=" * 50)
    print(" FIN DES TESTS ")
    print("=" * 50)

if __name__ == "__main__":
    main()
