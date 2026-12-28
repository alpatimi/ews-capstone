# Early Warning System (EWS) — Graduation Delay Prediction

Reproducible machine learning pipeline to predict student graduation delays from academic performance data (IPS, IPK, prerequisite courses).

## Data Availability & Two-Dataset Mode
Due to student data privacy, this pipeline supports two dataset modes configured in `config/config.yaml`:

1. **`mode: "synthetic"` (Default / Public):** Generates synthetic data matching the schema of the three CSV datasets (`dataset_pertama.csv`, `dataset_label_akademik.csv`, `dataset_label_matkul.csv`) into `data/synthetic/`. Used by default so anyone (and GitHub Actions) can reproduce the pipeline.
2. **`mode: "real"` (Private / Local):** Runs the exact same pipeline on the real academic CSV files placed locally in `data/raw/` (ignored by Git via `.gitignore`).

- **Code License:** MIT (`LICENSE`)
- **Text/Report & Synthetic Data License:** CC-BY-4.0

## How to Reproduce

### Using Synthetic Data (Default)
```bash
git clone git@github.com:alpatimi/ews-capstone.git
cd ews-capstone
pixi install --locked
pixi run reproduce
