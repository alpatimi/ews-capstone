import json
import os
import yaml
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

df = pd.read_csv(cfg["data"]["processed_file"])
X = df.drop(columns=["ID_RECORD", "STATUS_LULUS"])
y = df["STATUS_LULUS"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=cfg["model"]["test_size"],
    random_state=cfg["project"]["random_state"],
    stratify=y
)

if cfg["model"]["use_smote"]:
    smote = SMOTE(random_state=cfg["project"]["random_state"])
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
else:
    X_train_res, y_train_res = X_train, y_train

model = RandomForestClassifier(random_state=cfg["project"]["random_state"])
model.fit(X_train_res, y_train_res)
y_pred = model.predict(X_test)

metrics = {
    "n_train_before_smote": int(len(y_train)),
    "n_train_after_smote": int(len(y_train_res)),
    "n_test": int(len(y_test)),
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "f1_score": round(float(f1_score(y_test, y_pred)), 4)
}

os.makedirs("results", exist_ok=True)
with open(cfg["outputs"]["metrics_json"], "w") as f:
    json.dump(metrics, f, indent=2)

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Tepat Waktu", "Telat"], ax=ax)
ax.set_title("Confusion Matrix - EWS Model")
plt.tight_layout()
plt.savefig(cfg["outputs"]["cm_plot"], dpi=150)
plt.close()
print("Training complete. Metrics:", metrics)
