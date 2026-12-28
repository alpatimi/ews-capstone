import os
import sys
import yaml
import numpy as np
import pandas as pd

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

mode = cfg["data"]["mode"]

if mode == "real":
    paths = cfg["data"]["real"]
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        print("ERROR: Mode 'real' aktif, tapi file berikut tidak ditemukan:")
        for m in missing:
            print(f" - {m}")
        sys.exit(1)
    print("Mode 'real': Semua file data asli ditemukan di data/raw/.")
    sys.exit(0)

# Jika mode == "synthetic" (default)
rng = np.random.default_rng(cfg["project"]["random_state"])
n = cfg["data"]["n_samples"]
ids = np.arange(1, n + 1)

df1 = pd.DataFrame({
    "ID_RECORD": ids,
    "IPS_S1": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S2": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S3": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S4": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPK": np.round(rng.uniform(2.2, 4.0, n), 2),
    "SKS_LULUS": rng.integers(55, 88, n),
})

risk_score = (3.2 - df1["IPK"]) + (75 - df1["SKS_LULUS"]) * 0.03 + rng.normal(0, 0.3, n)
label = (risk_score > 0.35).astype(int)
df2 = pd.DataFrame({
    "ID_RECORD": ids.astype(float),
    "STATUS_LULUS": label
})

df3 = pd.DataFrame({
    "ID_RECORD": ids,
    "MK_PRASYARAT_GAGAL": rng.integers(0, 4, n),
    "MK_PRASYARAT_RATA2": np.round(rng.uniform(2.0, 4.0, n), 2)
})

os.makedirs("data/synthetic", exist_ok=True)
df1.to_csv(cfg["data"]["synthetic"]["pertama"], index=False)
df2.to_csv(cfg["data"]["synthetic"]["label_akademik"], index=False)
df3.to_csv(cfg["data"]["synthetic"]["label_matkul"], index=False)
print(f"Mode 'synthetic': Generated {n} synthetic student records in data/synthetic/")
