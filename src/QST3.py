import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import numpy as np
import config
from ComonFunctions import SNN

def BCE(beta_1):
    nll = 0.0

    for x, y in zip(config.x_train, config.y_train):
        _, p = SNN(x, beta_1)

        p = np.clip(p, config.epsilon, 1 - config.epsilon)
        nll += - (y * np.log(p) + (1 - y) * np.log(1 - p))

    return nll
