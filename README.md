# Heart Sound Classification using Machine Learning

Heart Sound (PCG) classification using the PhysioNet Challenge 2016 dataset.

## Features

- Automatic PhysioNet dataset download
- Signal preprocessing
- Sliding Window segmentation
- Statistical feature extraction
- Wavelet feature extraction
- Nonlinear signal analysis
- Random Forest classifier
- SHAP explainability

---

## Dataset

PhysioNet Challenge 2016

The dataset is downloaded automatically during execution.

---

## Project Structure

```
heart-sound-classification/

│
├── data/
│ └── physionet_loader.py
│
├── src/
│ ├── preprocess.py
│ ├── windowing.py
│ ├── features.py
│ ├── train.py
│ ├── evaluate.py
│ └── explain.py
│
├── config.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/USERNAME/heart-sound-classification.git

cd heart-sound-classification

python -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

---

## Run

```bash
python main.py
```

---

## Output

The project prints

- Classification Report

- ROC-AUC

- SHAP Feature Importance

---

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- SciPy
- PyWavelets
- SHAP

---

## Dataset Citation

PhysioNet/CinC Challenge 2016