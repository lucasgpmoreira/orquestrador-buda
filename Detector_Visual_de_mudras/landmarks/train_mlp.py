"""
Train an MLP mudra classifier on the hand-landmark features.

Honest evaluation: StratifiedGroupKFold keeps every augmented variant of the
same original photo in the SAME fold, so accuracy is not inflated by the
augmentation. After CV we fit a final model on all data and save it.
"""

import os
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

HERE = os.path.dirname(__file__)
data = np.load(os.path.join(HERE, "landmarks.npz"), allow_pickle=True)
X, y, groups = data["X"], data["y"], data["groups"]
classes = list(data["classes"])

print(f"Samples: {len(X)}  features: {X.shape[1]}  classes: {len(classes)}  "
      f"unique photos: {len(set(groups))}\n")


def make_model():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000,
                      alpha=1e-3, early_stopping=False, random_state=42),
    )


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Leak-free out-of-fold predictions for the whole dataset.
y_pred = cross_val_predict(make_model(), X, y, groups=groups, cv=cv)

print("=== Grouped 5-fold cross-validation (leak-free) ===")
print(f"Overall accuracy: {accuracy_score(y, y_pred):.3f}\n")
print(classification_report(y, y_pred, target_names=classes, digits=3))

print("Confusion matrix (rows = true, cols = pred):")
cm = confusion_matrix(y, y_pred)
header = "             " + " ".join(f"{c[:4]:>5}" for c in classes)
print(header)
for i, row in enumerate(cm):
    print(f"{classes[i][:12]:>12} " + " ".join(f"{v:5d}" for v in row))

# Fit final model on everything and save.
final = make_model().fit(X, y)
out = os.path.join(HERE, "mudra_mlp.joblib")
joblib.dump({"model": final, "classes": classes}, out)
print(f"\nFinal model trained on all {len(X)} samples -> {out}")
