import numpy as np
import pandas as pd

from src.modeling import escolher_threshold_por_precision, limpar_features_basico

def test_escolher_threshold_por_precision_retorna_campos_e_precision():
    y_true = np.array([0, 0, 1, 1, 1, 0, 1])
    y_proba = np.array([0.05, 0.10, 0.20, 0.80, 0.90, 0.60, 0.70])

    best = escolher_threshold_por_precision(y_true, y_proba, precision_min=0.5)

    assert isinstance(best, dict)
    assert {"threshold", "precision", "recall", "f1"} <= set(best.keys())
    assert best["threshold"] >= 0.01
    assert best["precision"] >= 0.5

def test_limpar_features_basico_remove_muito_missing_all_nan_e_const():
    df = pd.DataFrame({
        "ra": list(range(1, 11)),
        "feat_ok": list(range(10)),
        "feat_all_nan": [np.nan] * 10,
        "feat_const": [1] * 10,
        "feat_missing": [np.nan] * 9 + [1],  # 90% missing -> remove com MISSING_MAX=0.80
    })

    features = ["feat_ok", "feat_all_nan", "feat_const", "feat_missing", "ra"]
    limpas = limpar_features_basico(df, features)

    assert "feat_ok" in limpas
    assert "feat_all_nan" not in limpas
    assert "feat_const" not in limpas
    assert "feat_missing" not in limpas