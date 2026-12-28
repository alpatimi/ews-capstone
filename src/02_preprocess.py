import os
import yaml
import pandas as pd

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

df1 = pd.read_csv(cfg["data"]["raw_pertama"])
df2 = pd.read_csv(cfg["data"]["raw_label_akademik"])
df3 = pd.read_csv(cfg["data"]["raw_label_matkul"])

# Samakan tipe merge key ID_RECORD menjadi int
for df in (df1, df2, df3):
    df["ID_RECORD"] = pd.to_numeric(df["ID_RECORD"], errors="coerce").astype("Int64")

merged = df1.merge(df2, on="ID_RECORD", how="inner").merge(df3, on="ID_RECORD", how="inner")
merged = merged.dropna()

os.makedirs("data/processed", exist_ok=True)
merged.to_csv(cfg["data"]["processed_file"], index=False)
print(f"Saved cleaned dataset: {merged.shape[0]} rows, {merged.shape[1]} cols")
