import numpy as np
import pywt
from scipy.stats import skew, kurtosis
from scipy.signal import welch
from scipy.spatial.distance import cdist
from numpy.lib.stride_tricks import sliding_window_view
from itertools import permutations

def stat_features(x):
    
    return{
        "mean" : np.mean(x),
        "std" : np.std(x),
        "rms" : np.sqrt(np.mean(x**2)),
        "skew" : skew(x),
        "kurt" : kurtosis(x)
        }


def wavelet_features(x):

    coeffs = pywt.wavedec(x, "db4", level=3)
    feats = {}

    for i, c in enumerate(coeffs):
        feats[f"w_energy_{i}"] = np.sum(c**2)
        
    return feats


# Sample Entropy
def sample_entropy(x, m=2, r=None):
    x = np.array(x)
    N = len(x)
    r = 0.2 * np.std(x) if r is None else r
    
    def _phi(m):
        x_windows = sliding_window_view(x, m)
        N = len(x_windows)
        C = 0
        for i in range(N):
            dist = np.max(np.abs(x_windows[i] - x_windows), axis=1)
            C += np.sum(dist <= r) -1

        return C / (N * (N - 1) + 1e-12)
    return -np.log(_phi(m+1)/_phi(m) + 1e-12)


# Approximate Entropy
def approx_entropy(x, m=2, r=None):
    x = np.array(x)
    r = 0.2 * np.std(x) if r is None else r
    def _phi(m):
        x_windows = sliding_window_view(x, m)
        N = len(x_windows)
        C = []
        for i in range(N):
            dist = np.max(np.abs(x_windows[i] - x_windows), axis=1)
            C.append(np.mean(dist <= r))
        C = np.array(C)
        return np.mean(np.log(C + 1e-12))
    return abs(_phi(m+1) - _phi(m))


# Spectral Entropy
def spectral_entropy(x, fs =1.0):
    f, Pxx = welch(x, fs=fs)
    Pxx = Pxx / np.sum(Pxx)
    return -np.sum(Pxx * np.log2(Pxx + 1e-12))


# Permutation Entropy

def permutation_entropy(x, order =3):
    x = np.array(x)
    perms = list(permutations(range(order)))
    c = np.zeros(len(perms))
    for i in range(len(x) - order +1):
        window = x[i:i+order]
        ranks = tuple(np.argsort(window))
        idx = perms.index(ranks)
        c[idx] += 1

    p = c / np.sum((c) + 1e-12)
    p = p[p > 0]
    return -np.sum(p * np.log(p))


# High Fractal Dimension
def higuchi_fd(x, kmax=10):
    x = np.array(x)

    if len(x) < 50:
        return np.nan
    kmax = min(kmax, len(x)//2)


    L = []

    for k in range(1, kmax + 1):
        LK = []
        for m in range(k):
            idx = np.arange(1, int((len(x) - m)/k))

            if len(idx) == 0:
                continue

            Lmk = np.sum(np.abs(x[m +idx*k] - x[m + (idx-1)*k]))
            LK.append(Lmk)

        if len(LK) >0:
            L.append(np.mean(LK))
    if len(L) < 2:
        return np.nan
       
    lnL = np.log(np.array(L) + 1e-12)
    lnk = np.log(1/np.arange(1, len(L) +1))
    return np.polyfit(lnk, lnL, 1)[0]



# DFA (Detrended Fluctutaion Analysis)
def dfa(x, scale_min=4, scale_max=20):
    x = np.array(x)
    x = x - np.mean(x)
    y = np.cumsum(x)

    scales = np.arange(scale_min, scale_max)
    flucts = []

    for s in scales:
        shape = len(y) // s
        rms = []

        for i in range(shape):
            segment = y[i*s:(i+1)*s]
            t = np.arange(s)
            coeff = np.polyfit(t, segment, 1)
            trend = np.polyval(coeff, t)
            rms.append(np.sqrt(np.mean((segment - trend)**2)))
        
        if len(flucts) < 2:
            return np.nan

        flucts.append(np.mean(rms))
    return np.polyfit(np.log(scales), np.log(flucts), 1)[0]



class NonlinearFeatureExtractor:
    def __init__(self):
        pass
    def transform(self, x):
        x = np.asarray(x)

        return np.array([
            sample_entropy(x),
            approx_entropy(x),
            spectral_entropy(x),
            permutation_entropy(x),
            higuchi_fd(x),
            dfa(x)
            
        ])
    
    def transform_batch(self, x):
        return np.vstack([self.transform(x)])
    

1

def extract_all(x, fs):
    feats = {}
    feats.update(stat_features(x))
    feats.update(wavelet_features(x))
    
    nonlinear = NonlinearFeatureExtractor()
    nl_feats = nonlinear.transform(x)
    feats.update({
      "sample_entropy" : nl_feats[0],
      "approx_entropy" : nl_feats[1],
      "spectral_entropy" : nl_feats[2],
      "premutation_entropy" : nl_feats[3],
      "higuchi_fd" : nl_feats[4],
      "dfa" : nl_feats[5]
    })

    return feats