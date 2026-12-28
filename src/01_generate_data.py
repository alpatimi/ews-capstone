import os
import yaml
import numpy as np
import pandas as pd

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

rng = np.random.default_rng(cfg["project"]["random_state"])
n = cfg["data"]["n_samples"]
ids = np.arange(1, n + 1)

# 1. dataset_pertama.csv (IPS/IPK & nilai dasar)
df1 = pd.DataFrame({
    "ID_RECORD": ids,
    "IPS_S1": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S2": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S3": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPS_S4": np.round(rng.uniform(2.0, 4.0, n), 2),
    "IPK": np.round(rng.uniform(2.2, 4.0, n), 2),
    "SKS_LULUS": rng.integers(55, 88, n),
})

# 2. dataset_label_akademik.csv (label target: 0 = Tepat Waktu, 1 = Telat Lulus)
risk_score = (3.2 - df1["IPK"]) + (75 - df1["SKS_LULUS"]) * 0.03 + rng.normal(0, 0.3, n)
label = (risk_score > 0.35).astype(int)
df2 = pd.DataFrame({
    "ID_RECORD": ids.astype(float),  # sengaja float untuk uji cleaning
    "STATUS_LULUS": label
})

# 3. dataset_label_matkul.csv (fitur mata kuliah prasyarat)
df3 = pd.DataFrame({
    "ID_RECORD": ids,
    "MK_PRASYARAT_GAGAL": rng.integers(0, 4, n),
    "MK_PRASYARAT_RATA2": np.round(rng.uniform(2.0, 4.0, n), 2)
})

os.makedirs("data/raw", exist_ok=True)
df1.to_csv(cfg["data"]["raw_pertama"], index=False)
df2.to_csv(cfg["data"]["raw_label_akademik"], index=False)
df3.to_csv(cfg["data"]["raw_label_matkul"], index=False)
print(f"Generated {n} synthetic student records in data/raw/")
