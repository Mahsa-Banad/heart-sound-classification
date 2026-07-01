import pandas as pd
from data.physionet_loader import load_labels, load_signal
from src.preprocess import normalize
from src.features import extract_all
from src.train import train_model
from src.evaluate import evaluate
from src.explain import explain
from src.windowing import sliding_window
from sklearn.model_selection import train_test_split
# 0. config
subset = "train-c"
WINDOW_SEC = 3
OVERLAP = 0.5

# 1.download
labels_df = load_labels(subset=subset)
dataset = []

for i, row in labels_df.iterrows():
    record = row["record"]
    label = row["label"]
    
    try:
        
        signal, fs = load_signal(record, subset= subset)
        if signal is None:
            continue
        try : 
            signal = normalize(signal)

        
            windows = sliding_window(signal, fs, window_sec = WINDOW_SEC,overlap = OVERLAP)
            feats_list = []
            for w in windows:
                feats = extract_all(w, fs)
                feats_list.append(feats)
        
            df_w = pd.DataFrame(feats_list)
            final_feats = df_w.mean().to_dict()

            final_feats["label"] = label
            final_feats["record"] = record

            dataset.append(final_feats)
        except Exception as e:
            print(f"[FEATURE ERROR] {record}: {e}")

    except Exception as e:
        print(f"Error processing {record}: {e}")


# 3. dataframe
df = pd.DataFrame(dataset)
df["label"] = df["label"].map({
    1:0,
    -1:1
})
X = df.drop(columns=["label","record"])
y = df["label"]

# 4. split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state= 40
)

# 5. train
model = train_model(X_train, y_train)

# 6. evaluation
evaluate(model, X_test, y_test)

# 7. explain
explain(model, X_test)