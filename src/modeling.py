# src/modeling.py
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

from .config import RANDOM_STATE, TOP_N, MISSING_MAX, PRECISION_MIN_FINAL, THRESHOLD_FINAL, OUT_DIR

def limpar_features_basico(df_modelo: pd.DataFrame, features: list[str]) -> list[str]:
    cols_nao_modelo = {"ra", "nome", "turma", "programa", "fase", "data_nascimento"}
    features = [c for c in features if c not in cols_nao_modelo]

    all_nan = [f for f in features if df_modelo[f].isna().all()]
    if all_nan:
        print(f"\n🧹 Removendo {len(all_nan)} features 100% NaN (ex.: {all_nan[:10]})")
        features = [f for f in features if f not in all_nan]

    miss = df_modelo[features].isna().mean()
    too_missing = miss[miss > MISSING_MAX].index.tolist()
    if too_missing:
        print(f"\n🧹 Removendo {len(too_missing)} features com >{int(MISSING_MAX*100)}% missing (ex.: {too_missing[:10]})")
        features = [f for f in features if f not in too_missing]

    sem_var = [f for f in features if df_modelo[f].nunique(dropna=True) <= 1]
    if sem_var:
        print(f"\n🧹 Removendo {len(sem_var)} features sem variância (ex.: {sem_var[:10]})")
        features = [f for f in features if f not in sem_var]

    print(f"\n✅ Features após limpeza básica: {len(features)}")
    return features

def escolher_threshold_por_precision(y_true, y_proba, precision_min: float) -> dict:
    best = None
    for t in np.linspace(0.01, 0.95, 95):
        pred = (y_proba >= t).astype(int)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        f1v = f1_score(y_true, pred, zero_division=0)
        if prec >= precision_min:
            row = {"precision_min": precision_min, "threshold": float(t), "precision": float(prec), "recall": float(rec), "f1": float(f1v)}
            if best is None or row["recall"] > best["recall"]:
                best = row

    if best is None:
        for t in np.linspace(0.01, 0.95, 95):
            pred = (y_proba >= t).astype(int)
            prec = precision_score(y_true, pred, zero_division=0)
            rec = recall_score(y_true, pred, zero_division=0)
            f1v = f1_score(y_true, pred, zero_division=0)
            row = {"precision_min": precision_min, "threshold": float(t), "precision": float(prec), "recall": float(rec), "f1": float(f1v)}
            if best is None or row["precision"] > best["precision"]:
                best = row
    return best

def rankear_top_features(X_train: pd.DataFrame, y_train: pd.Series, features: list[str]) -> pd.Series:
    rf_rank = RandomForestClassifier(
        n_estimators=700,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_rank.fit(X_train, y_train)
    importances = pd.Series(rf_rank.feature_importances_, index=features).sort_values(ascending=False)
    importances.to_csv(OUT_DIR / "ranking_features_treino.csv", header=["importance"])
    return importances

def treinar_hgb_tunado(X_train: pd.DataFrame, y_train: pd.Series):
    hgb_param_dist = {
        "max_depth": [3, 4, 5, 6, None],
        "max_iter": [200, 400, 600, 800],
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "min_samples_leaf": [10, 20, 40, 60],
        "l2_regularization": [0.0, 0.1, 0.5, 1.0],
    }
    hgb_base = HistGradientBoostingClassifier(random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=hgb_base,
        param_distributions=hgb_param_dist,
        n_iter=25,
        scoring="average_precision",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print("\n✅ Modelo HGB treinado (best params):", search.best_params_)
    return search.best_estimator_

def avaliar_thresholds(model, X_test: pd.DataFrame, y_test: pd.Series):
    y_proba = model.predict_proba(X_test)[:, 1]
    candidates = [0.50, 0.45]
    results = []

    for pmin in candidates:
        thr_info = escolher_threshold_por_precision(y_test, y_proba, precision_min=pmin)
        thr = thr_info["threshold"]
        y_pred = (y_proba >= thr).astype(int)

        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1v = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results.append({"precision_min": pmin, "threshold": thr, "precision": prec, "recall": rec, "f1": f1v, "cm": cm})

        print(f"\n=== RESULTADO (PRECISION_MIN={pmin}) ===")
        print("Threshold:", thr)
        print("precision_1:", prec, "| recall_1:", rec, "| f1_1:", f1v)
        print("Matriz:\n", cm)

        (OUT_DIR / f"relatorio_modelo_precisionmin_{str(pmin).replace('.','_')}.txt").write_text(
            "=== CLASSIFICATION REPORT ===\n"
            + classification_report(y_test, y_pred, digits=4)
            + "\n\n=== CONFUSION MATRIX (TN FP / FN TP) ===\n"
            + str(cm)
            + f"\n\nprecision_min={pmin} | threshold={thr}\n"
            + f"precision={prec} | recall={rec} | f1={f1v}\n",
            encoding="utf-8"
        )

    best = max(results, key=lambda r: r["f1"])
    print("\n🏆 MELHOR (entre os 3) por F1:")
    print("PRECISION_MIN:", best["precision_min"])
    print("Threshold:", best["threshold"])
    print("precision_1:", best["precision"], "| recall_1:", best["recall"], "| f1_1:", best["f1"])

    # força final conversado
    return PRECISION_MIN_FINAL, THRESHOLD_FINAL

def salvar_artefatos(final_model, top_features: list[str], medianas: dict, thr: float):
    joblib.dump(final_model, OUT_DIR / "model_hgb_defasagem.joblib")
    joblib.dump(list(top_features), OUT_DIR / "top_features.joblib")
    joblib.dump(medianas, OUT_DIR / "medianas_imputacao.joblib")
    (OUT_DIR / "threshold_final.txt").write_text(f"THRESHOLD={thr}\n", encoding="utf-8")