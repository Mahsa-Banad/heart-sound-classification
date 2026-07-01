import os
import soundfile as sf
import pandas as pd
import requests
from pathlib import Path
from config import BASE_URL, SUBSETS
import numpy as np
DATA_DIR = "data/cache"


# -----------------------------
# Download file from PhysioNet
# -----------------------------
def _download_file(url, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if os.path.exists(local_path):
        return 
  #  print(f"[DOWNLOAD] {url}")
    
    r = requests.get(url, stream=True)
    r.raise_for_status()
    
    with open(local_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    

# -----------------------------
# Load REFERENCE.csv (labels)
# -----------------------------
def load_labels(base_url = BASE_URL, subset = "train-a"):
    """ subset example: training-a """
    folder = SUBSETS[subset]

    url = f"{base_url}/{folder}/REFERENCE.csv"
    local_path = os.path.join(DATA_DIR, folder, "REFERENCE.csv")

    _download_file(url, local_path)

    df = pd.read_csv(local_path, header=None, names=["record", "label"])
    return df





# -----------------------------
# Load a single record (PCG signal)
# -----------------------------
def load_signal(record, base_url = BASE_URL, subset ="train-a"):
    import scipy.io.wavfile as wav
    folder = SUBSETS[subset]
    url = f"{base_url}/{folder}/{record}.wav"
    local_path = os.path.join(DATA_DIR, folder, f"{record}.wav")

    _download_file(url, local_path)
    try : 
        signal, fs = sf.read(local_path)
      #  fs, signal = wav.read(local_path)
        if signal.ndim == 2:
            signal = np.mean(signal, axis=1)
        signal = np.nan_to_num(signal)
        return signal, fs
    except Exception as e: 
        print(f"[LOAD ERROR] {record} : {e}")
        return None, None
      #  return signal.astype(np.float32), fs


