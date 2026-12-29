"""
Retrain the MPLAD-Guard Isolation Forest model.

Run from the SIH project root:
    python retrain_model.py
"""

from ml.train_model import train_from_csv

CSV_PATH = "data/sample_mplads.csv"
MODEL_DIR = "models"

result = train_from_csv(
    CSV_PATH,
    models_dir=MODEL_DIR,
    version="IF-v1.1"
)

print("\n=== MODEL TRAINING RESULT ===")
for key, value in result.items():
    print(f"{key}: {value}")
