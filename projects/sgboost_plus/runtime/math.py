import numpy as np


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))
