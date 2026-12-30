# EWS: Student Graduation Delay Prediction

A reproducible machine learning pipeline to predict undergraduate student graduation delays using Semester 1–4 academic performance records (IPS, IPK, SKS passed, and prerequisite course grades).

## Overview
This project refactors an Early Warning System (EWS) modeling workflow into a fully automated, reproducible research pipeline. It integrates data generation/validation, preprocessing and merging of three relational CSV tables, class balancing with **SMOTE**, classification with **Random Forest**, and automated **Quarto** reporting—all executed through a single command (`pixi run reproduce`).

## Project Structure
```text
ews-capstone/
├── .github/workflows/reproduce.yml   # GitHub Actions CI (clean-clone check)
├── config/config.yaml                # Centralized parameters & dataset mode switch
├── data/
│   ├── raw/                          # Local real/private CSVs (gitignored)
│   ├── synthetic/                    # Auto-generated synthetic CSVs (gitignored)
│   └── processed/                    # Merged & cleaned dataset (gitignored)
├── reports/
│   └── report.qmd                    # Literate Quarto report (computed at render)
├── results/                          # Metrics JSON & confusion matrix plot (gitignored)
├── src/
│   ├── 01_generate_data.py           # Generates synthetic data or validates real data
│   ├── 02_preprocess.py              # Cleans & merges the 3 CSV datasets
│   └── 03_train_evaluate.py          # Applies SMOTE, trains Random Forest, saves outputs
├── CITATION.cff                      # Citation metadata
├── LICENSE                           # MIT License (code)
├── pixi.toml                         # Environment & automated tasks
├── pixi.lock                         # Locked dependency versions
└── README.md
