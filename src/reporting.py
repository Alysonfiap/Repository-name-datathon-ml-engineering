# src/reporting.py
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

def save_metrics_report(
    out_dir: Path,
    *,
    model_name: str,
    best_params: dict,
    threshold: float,
    precision: float,
    recall: float,
    f1: float,
    confusion_matrix: np.ndarray,
    n_test: int,
    positives_true: int,
    positives_pred: int,
    save_txt: bool = True,
    save_json: bool = True,
) -> None:
    payload = {
        "model": model_name,
        "best_params": best_params,
        "threshold": float(threshold),
        "metrics": {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        },
        "confusion_matrix": confusion_matrix.tolist(),
        "test_summary": {
            "n_test": int(n_test),
            "positives_true": int(positives_true),
            "positives_pred": int(positives_pred),
        },
    }

    if save_json:
        (out_dir / "metrics_summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

    if save_txt:
        cm = confusion_matrix
        txt = (
            "=========================\n"
            "      MODEL REPORT       \n"
            "=========================\n"
            f"Model: {model_name}\n"
            f"Threshold: {threshold:.4f}\n\n"
            "Metrics (classe 1):\n"
            f"  Precision: {precision:.4f}\n"
            f"  Recall:    {recall:.4f}\n"
            f"  F1:        {f1:.4f}\n\n"
            "Test summary:\n"
            f"  n_test:          {n_test}\n"
            f"  positives_true:  {positives_true}\n"
            f"  positives_pred:  {positives_pred}\n\n"
            "Confusion Matrix (TN FP / FN TP):\n"
            f"  TN={cm[0,0]}  FP={cm[0,1]}\n"
            f"  FN={cm[1,0]}  TP={cm[1,1]}\n\n"
            "Best Params:\n"
            + "\n".join([f"  {k}: {v}" for k, v in best_params.items()])
            + "\n"
        )
        (out_dir / "metrics_summary.txt").write_text(txt, encoding="utf-8")