import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import numpy as np
import matplotlib.pyplot as plt
import config
from QST2 import Likelihood
from QST3 import BCE

def analyze_beta_1():
    beta_values = np.linspace(
        config.beta_1_min,
        config.beta_1_max,
        config.beta_1_points
    )

    likelihoods = []
    nlls = []

    for beta_1 in beta_values:
        likelihoods.append(Likelihood(beta_1))
        nlls.append(BCE(beta_1))

    likelihoods = np.array(likelihoods)
    nlls = np.array(nlls)

    best_beta_L = beta_values[np.argmax(likelihoods)]
    best_beta_NLL = beta_values[np.argmin(nlls)]

   
    return beta_values, likelihoods, nlls, best_beta_L, best_beta_NLL


def graphe(beta_values, likelihoods, nlls, best_beta_L, best_beta_NLL):

   
    beta_opt = best_beta_L 

    fig, ax1 = plt.subplots(figsize=config.figure_size)

   # liklihood graph 
    color_likelihood = "tab:blue"

    ax1.plot(
        beta_values,
        likelihoods,
        color=color_likelihood,
        label="Likelihood"
    )
    ax1.set_xlabel("β₁")
    ax1.set_ylabel("Likelihood", color=color_likelihood)
    ax1.tick_params(axis='y', labelcolor=color_likelihood)

 # NLL graph 
    ax2 = ax1.twinx()
    color_nll = "tab:orange"

    ax2.plot(
        beta_values,
        nlls,
        color=color_nll,
        label="Negative Log Likelihood (NLL)"
    )
    ax2.set_ylabel("Negative Log Likelihood (NLL)", color=color_nll)
    ax2.tick_params(axis='y', labelcolor=color_nll)

  # droite de beta1
    ax1.axvline(
        beta_opt,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"β₁ optimal = {beta_opt:.2f}\n(max Likelihood = min NLL)"
    )

  
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="best"
    )

    
    plt.title("Variation du Likelihood et de la NLL en fonction de β₁")
    ax1.grid(True)

    plt.show()




def qst4():
    beta_values, likelihoods, nlls, best_beta_L, best_beta_NLL = analyze_beta_1()
    graphe(beta_values, likelihoods, nlls, best_beta_L, best_beta_NLL)
