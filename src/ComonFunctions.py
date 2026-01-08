import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import numpy as np
import config

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def SNN(x, beta_1):  # SNN : shallow neural network
    
    h_x = relu(
        np.array(config.omega_0) * x + np.array(config.beta_0)
    )

    f_x = np.dot(config.omega_1, h_x) + beta_1
    return f_x, sigmoid(f_x)
