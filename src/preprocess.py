import numpy as np


def normalize(signal):

    signal = signal - np.mean(signal)
    signal = signal / (np.std(signal) + 1e-8)

    return signal