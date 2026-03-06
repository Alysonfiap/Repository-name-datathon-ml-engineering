import numpy as np
import pandas as pd
from pathlib import Path

import src.modeling as m


def test_rankear_top_features_sem_treinar_de_verdade(monkeypatch, tmp_path: Path):
    # 1) Evita escrever na pasta real OUT_DIR
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)

    # 2) Substitui RandomForestClassifier por um fake bem leve
    class FakeRF:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, X, y):
            # define importâncias fixas
            self.feature_importances_ = np.array([0.2, 0.7, 0.1])
            return self

    monkeypatch.setattr(m, "RandomForestClassifier", FakeRF)

    X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
    y_train = pd.Series([0, 1])
    features = ["a", "b", "c"]

    importances = m.rankear_top_features(X_train, y_train, features)

    assert list(importances.index) == ["b", "a", "c"]  # ordenado desc
    assert (tmp_path / "ranking_features_treino.csv").exists()


def test_treinar_hgb_tunado_sem_sklearn_pesado(monkeypatch):
    # Fake do RandomizedSearchCV (não treina nada)
    class FakeSearch:
        def __init__(self, *args, **kwargs):
            self.best_params_ = {"max_depth": 3}

        def fit(self, X, y):
            return self

        @property
        def best_estimator_(self):
            # modelo fake retornado pelo "tuning"
            return object()

    monkeypatch.setattr(m, "RandomizedSearchCV", FakeSearch)

    X = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    y = pd.Series([0, 1, 0])

    model = m.treinar_hgb_tunado(X, y)
    assert model is not None


def test_avaliar_thresholds_sem_gerar_arquivos(monkeypatch, tmp_path: Path):
    # Evita escrever na pasta real
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)

    # Evita escrever .write_text (e cobre o código sem IO real)
    # Se quiser manter os arquivos, pode remover esse patch.
    written = []

    def fake_write_text(self, text, encoding="utf-8"):
        written.append((str(self), text))
        return len(text)

    monkeypatch.setattr(Path, "write_text", fake_write_text, raising=False)

    # Modelo fake que devolve probabilidades previsíveis
    class FakeModel:
        def predict_proba(self, X):
            # 4 linhas, prob da classe 1
            p1 = np.array([0.10, 0.20, 0.80, 0.90])
            return np.column_stack([1 - p1, p1])

    X_test = pd.DataFrame({"f1": [1, 2, 3, 4]})
    y_test = pd.Series([0, 0, 1, 1])

    pmin, thr = m.avaliar_thresholds(FakeModel(), X_test, y_test)

    # A função força retornar os valores do config
    assert pmin == m.PRECISION_MIN_FINAL
    assert thr == m.THRESHOLD_FINAL
    assert len(written) > 0  # garantiu que passou no bloco de salvar relatório


def test_salvar_artefatos_na_pasta_tmp(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)

    dumped = []

    def fake_dump(obj, path):
        dumped.append(str(path))
        return None

    monkeypatch.setattr(m.joblib, "dump", fake_dump)

    m.salvar_artefatos(
        final_model={"fake": True},
        top_features=["a", "b"],
        medianas={"a": 1.0},
        thr=0.07,
    )

    assert (tmp_path / "threshold_final.txt").exists()
    # 3 dumps esperados
    assert len(dumped) == 3