import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import numpy as np
import config
from ComonFunctions import SNN

def Likelihood(beta_1):
    likelihood = 1.0

    for x, y in zip(config.x_train, config.y_train):
        _, p = SNN(x, beta_1)

        p = np.clip(p, config.epsilon, 1 - config.epsilon)# pour evite le cas de log(0) 
        likelihood *= (p ** y) * ((1 - p) ** (1 - y))

    return likelihood
