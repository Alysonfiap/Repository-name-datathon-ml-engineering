import numpy as np
import pandas as pd
from src.modeling import limpar_features_basico, escolher_threshold_por_precision

def test_limpar_features_basico_remove_all_nan_e_sem_variancia():
    df = pd.DataFrame({
        "ra": [1, 2, 3],
        "nome": ["a", "b", "c"],
        "feat_all_nan": [np.nan, np.nan, np.nan],      # deve sair
        "feat_const": [1, 1, 1],                       # deve sair
        "feat_ok": [1, 2, 3],                          # deve ficar
    })

    features = ["feat_all_nan", "feat_const", "feat_ok", "nome", "ra"]
    limpas = limpar_features_basico(df, features)

    assert "feat_all_nan" not in limpas
    assert "feat_const" not in limpas
    assert "feat_ok" in limpas

def test_escolher_threshold_por_precision_retorna_dict():
    y_true = np.array([0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.4, 0.8, 0.9])

    best = escolher_threshold_por_precision(y_true, y_proba, precision_min=0.5)

    assert isinstance(best, dict)
    assert "threshold" in best
    assert 0.01 <= best["threshold"] <= 0.95