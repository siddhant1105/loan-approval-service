"""Training entrypoint.

Trains the pipeline, evaluates on a held-out split, refuses to publish a
model below the quality gate, and persists a versioned artifact with a
metrics sidecar for auditability.

Usage:
    python -m loan_approval.train                 # synthetic data
    python -m loan_approval.train --data loan.csv # real dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from loan_approval import __version__
from loan_approval.data import load_dataset, synthetic_dataset
from loan_approval.pipeline import build_pipeline
from loan_approval.schema import ALL_FEATURES, TARGET

MIN_ROC_AUC = 0.75  # quality gate: never ship a model worse than this


def train(data_path: str | None, out_dir: Path, seed: int = 42) -> dict:
    df = load_dataset(data_path) if data_path else synthetic_dataset()
    X, y = df[ALL_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    pipeline = build_pipeline(random_state=seed)
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, proba > 0.5)), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "positive_rate": round(float(y.mean()), 4),
    }

    if metrics["roc_auc"] < MIN_ROC_AUC:
        raise RuntimeError(
            f"Quality gate failed: ROC-AUC {metrics['roc_auc']} < {MIN_ROC_AUC}. Model not published."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(pipeline, model_path)

    manifest = {
        "package_version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_path or "synthetic",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()[:16],
        "metrics": metrics,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to loan CSV (Kaggle schema). Omit for synthetic.")
    parser.add_argument("--out", default="artifacts", type=Path)
    args = parser.parse_args()
    train(args.data, args.out)
