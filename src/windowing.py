import numpy as np

def sliding_window(signal, fs, window_sec =3, overlap=0.5):
    window_size = int(window_sec * fs)
    step = int(window_size * (1-overlap))

    windows =[]

    for start in range(0, len(signal) - window_size, step):
        end = start + window_size
        windows.append(signal[start:end])

        return np.array(windows)