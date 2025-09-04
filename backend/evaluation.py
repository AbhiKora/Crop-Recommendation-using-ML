import os
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# Paths
# -----------------------------
MODELS_DIR = "../models"
DATA_PATH = "../data/Crop_recommendation.csv"     # <-- replace with your test data file
SAVE_DIR = "confusion_matrices"

os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------------
# Load test dataset
# -----------------------------
df = pd.read_csv(DATA_PATH)

# Feature names must match training
feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X_test = df[feature_names].values
y_test = df["label"].values   # column containing true crop labels

# -----------------------------
# Load models
# -----------------------------
def load_models():
    models = {}
    names = ["RandomForest", "XGBoost", "SVM", "MLP"]
    for name in names:
        p = os.path.join(MODELS_DIR, f"{name}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                models[name] = pickle.load(f)
    return models

models = load_models()

# -----------------------------
# Evaluate and save confusion matrices
# -----------------------------
for name, obj in models.items():
    model, scaler, le = obj if isinstance(obj, tuple) else (obj, None, None)

    # Preprocess
    X_proc = scaler.transform(X_test) if scaler is not None else X_test
    y_pred = model.predict(X_proc)

    # Handle label encoding
    if le is not None:
        y_test_enc = le.transform(y_test)
        labels = le.classes_
    else:
        y_test_enc = y_test
        labels = np.unique(np.concatenate([y_test, y_pred]))

    cm = confusion_matrix(y_test_enc, y_pred, labels=range(len(labels)))

    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", xticks_rotation=90)
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()

    # Save instead of just showing
    save_path = os.path.join(SAVE_DIR, f"{name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"✅ Saved confusion matrix for {name} at {save_path}")
