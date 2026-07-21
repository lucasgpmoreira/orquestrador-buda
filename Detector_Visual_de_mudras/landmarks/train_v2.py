"""
Compare the improved geometric features (features_v2) against several
classifiers, using the SAME leak-free StratifiedGroupKFold as the baseline so
the numbers are directly comparable to train_mlp.py (baseline ~0.878).

Run:  python train_v2.py
"""

import os
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

from features_v2 import build_dataset

HERE = os.path.dirname(__file__)
data = np.load(os.path.join(HERE, "landmarks_raw.npz"), allow_pickle=True)
y, groups = data["y"], data["groups"]
classes = list(data["classes"])
X = build_dataset(data)

print(f"Samples: {len(X)}  features: {X.shape[1]}  classes: {len(classes)}  "
      f"photos: {len(set(groups))}\n")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

MODELS = {
    "MLP(128,64)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000,
                      alpha=1e-3, random_state=42)),
    "SVM-rbf": make_pipeline(
        StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=42)),
    "RandomForest": RandomForestClassifier(
        n_estimators=400, random_state=42, n_jobs=-1),
    "HistGB": HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, random_state=42),
}

best_name, best_acc, best_pred = None, -1, None
for name, model in MODELS.items():
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    acc = accuracy_score(y, pred)
    print(f"{name:16s}  acc = {acc:.3f}")
    if acc > best_acc:
        best_name, best_acc, best_pred = name, acc, pred

print(f"\n=== Best: {best_name}  ({best_acc:.3f}) — vs baseline 0.878 ===\n")
print(classification_report(y, best_pred, target_names=classes, digits=3))

print("Confusion matrix (rows=true, cols=pred):")
cm = confusion_matrix(y, best_pred)
print("             " + " ".join(f"{c[:4]:>5}" for c in classes))
for i, row in enumerate(cm):
    print(f"{classes[i][:12]:>12} " + " ".join(f"{v:5d}" for v in row))

# Fit + save the best model on all data.
final = MODELS[best_name].fit(X, y)
out = os.path.join(HERE, "mudra_v2.joblib")
joblib.dump({"model": final, "classes": classes, "features": "v2"}, out)
print(f"\nSaved best model ({best_name}) -> {out}")
