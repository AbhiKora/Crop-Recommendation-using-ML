import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# 1. Load dataset
df = pd.read_csv('../data/Crop_recommendation.csv')
X = df.drop('label', axis=1)
y = df['label']
le = LabelEncoder()
y_enc = le.fit_transform(y)

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

# 3. Feature scaling (for SVM & MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'MLP': MLPClassifier(hidden_layer_sizes=(64,64), max_iter=500, random_state=42)
}

os.makedirs('models', exist_ok=True)
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled if name in ['SVM', 'MLP'] else X_train, y_train)
    y_pred = model.predict(X_test_scaled if name in ['SVM', 'MLP'] else X_test)
    print(f"{name} accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    # Save model
    with open(f'../models/{name}.pkl', 'wb') as f:
        pickle.dump((model, scaler if name in ['SVM', 'MLP'] else None, le), f)
