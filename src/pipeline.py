# src/pipeline.py
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from .config import OUT_DIR, SHEETS, THRESHOLD_FINAL, TOP_N
from .etl import carregar
from .cleaning import padronizar_colunas, normalizar_fase, garantir_tipos, selecionar_colunas_finais
from .features import criar_features_temporais, criar_target_defasagem_prox_ano
from .modeling import limpar_features_basico, rankear_top_features, treinar_hgb_tunado
from .io_utils import salvar_csv


# ============================================================
# Flags (se não existir no config.py, usa defaults)
# ============================================================
try:
    from .config import SAVE_METRICS_TXT, SAVE_METRICS_JSON, SAVE_MODEL_ARTIFACTS
except Exception:
    SAVE_METRICS_TXT = True
    SAVE_METRICS_JSON = True
    SAVE_MODEL_ARTIFACTS = True


def _save_metrics(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if SAVE_METRICS_JSON:
        (out_dir / "metrics_summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if SAVE_METRICS_TXT:
        cm = payload["confusion_matrix"]
        tn, fp = cm[0]
        fn, tp = cm[1]
        txt = (
            "==============================\n"
            "        RESULTADO FINAL       \n"
            "==============================\n"
            f"Modelo:     {payload['model']}\n"
            f"Threshold:  {payload['threshold']:.4f}\n\n"
            "Métricas (classe 1):\n"
            f"  Precision: {payload['metrics']['precision']:.4f}\n"
            f"  Recall:    {payload['metrics']['recall']:.4f}\n"
            f"  F1:        {payload['metrics']['f1']:.4f}\n\n"
            "Resumo do teste:\n"
            f"  Total amostras:      {payload['test_summary']['n_test']}\n"
            f"  Positivos reais:     {payload['test_summary']['positives_true']}\n"
            f"  Positivos previstos: {payload['test_summary']['positives_pred']}\n\n"
            "Matriz de Confusão (TN FP / FN TP):\n"
            f"  TN={tn}  FP={fp}\n"
            f"  FN={fn}  TP={tp}\n\n"
            "Best Params:\n"
            + "\n".join([f"  {k}: {v}" for k, v in payload["best_params"].items()])
            + "\n"
        )
        (out_dir / "metrics_summary.txt").write_text(txt, encoding="utf-8")


def _save_artifacts(model_dir: Path, *, model, features: list[str], medians: pd.Series, threshold: float) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_dir / "model.joblib")
    joblib.dump(features, model_dir / "features.joblib")
    joblib.dump(medians.to_dict(), model_dir / "medians.joblib")
    (model_dir / "threshold.txt").write_text(f"{float(threshold)}\n", encoding="utf-8")


def _print_final(payload: dict) -> None:
    cm = payload["confusion_matrix"]
    tn, fp = cm[0]
    fn, tp = cm[1]

    prec = payload["metrics"]["precision"]
    rec = payload["metrics"]["recall"]
    f1v = payload["metrics"]["f1"]

    n_test = payload["test_summary"]["n_test"]
    pos_true = payload["test_summary"]["positives_true"]
    pos_pred = payload["test_summary"]["positives_pred"]

    bar = "█"
    def pct(x): return f"{x*100:5.1f}%"

    print("\n" + "═" * 52)
    print("✅ PIPELINE FINALIZADO — RESULTADO (FOCO NO FINAL)")
    print("═" * 52)
    print(f"📌 Modelo:     {payload['model']}")
    print(f"🎚️  Threshold:  {payload['threshold']:.4f}")

    print("\n📊 Métricas (classe 1):")
    print(f"  Precision: {prec:.4f} | {pct(prec)}  {bar * int(prec * 20)}")
    print(f"  Recall:    {rec:.4f} | {pct(rec)}  {bar * int(rec * 20)}")
    print(f"  F1:        {f1v:.4f} | {pct(f1v)}  {bar * int(f1v * 20)}")

    print("\n🧪 Teste:")
    print(f"  Total: {n_test}")
    print(f"  Positivos reais:     {pos_true} ({pos_true / n_test:.1%})")
    print(f"  Positivos previstos: {pos_pred} ({pos_pred / n_test:.1%})")

    print("\n🧩 Matriz de Confusão:")
    print("              Prev 0     Prev 1")
    print(f"Real 0 (TN/FP)   {tn:>5}     {fp:>5}")
    print(f"Real 1 (FN/TP)   {fn:>5}     {tp:>5}")

    print("\n📁 Outputs finais:")
    if SAVE_METRICS_TXT:
        print(f"  - {OUT_DIR / 'metrics_summary.txt'}")
    if SAVE_METRICS_JSON:
        print(f"  - {OUT_DIR / 'metrics_summary.json'}")
    print(f"  - {OUT_DIR / 'previsao_defasagem_2025_melhor.csv'}")

    if SAVE_MODEL_ARTIFACTS:
        print("\n🧠 Artefatos do modelo (para API):")
        print(f"  - {Path('model') / 'model.joblib'}")
        print(f"  - {Path('model') / 'features.joblib'}")
        print(f"  - {Path('model') / 'medians.joblib'}")
        print(f"  - {Path('model') / 'threshold.txt'}")

    print("═" * 52 + "\n")


def run_pipeline() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR = Path("model")

    # Silencia prints internos (cleaning/modeling/etc) e mostra só o final
    silent = io.StringIO()
    with redirect_stdout(silent):
        # ============================================================
        # 0) ETL + padronização
        # ============================================================
        dfs: list[pd.DataFrame] = []
        for sheet, ano in SHEETS:
            df = carregar(sheet, ano)
            df["ano_referencia"] = ano
            df = padronizar_colunas(df)
            df = normalizar_fase(df)
            df = garantir_tipos(df)
            df = selecionar_colunas_finais(df)
            dfs.append(df)

        df_final = pd.concat([d.dropna(axis=1, how="all") for d in dfs], ignore_index=True)

        # ============================================================
        # 1) Features + target
        # ============================================================
        df_feat = criar_features_temporais(df_final)
        df_feat = criar_target_defasagem_prox_ano(df_feat)

        df_modelo = df_feat[df_feat["target_defasagem_prox_ano"].notna()].copy()

        # ============================================================
        # 2) Lista de features
        # ============================================================
        BASE_FEATURES = [
            "idade", "fase_num",
            "inde", "iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian",
            "ipm", "ipp_port", "ipp_ing",
            "cg", "cf", "ct",
            "defasagem_atraso_bin",
            "media_indices", "desvio_indices", "qtd_missing_indices",
            "media_linguagens", "ratio_ling_mat",
            "queda_forte_media",
            "quedas_consecutivas_media",
            "media_indices_roll3_std",
            "media_indices_delta2_sum",
        ]
        auto_cols = [
            c for c in df_modelo.columns
            if any(c.endswith(suf) for suf in ["_isna", "_lag1", "_delta1", "_roll2_mean", "_roll2_std"])
        ]
        FEATURES_FULL = list(dict.fromkeys(BASE_FEATURES + auto_cols))

        for f in FEATURES_FULL:
            if f not in df_modelo.columns:
                df_modelo[f] = np.nan

        # ============================================================
        # 3) Limpeza básica de features
        # ============================================================
        FEATURES_LIMPAS = limpar_features_basico(df_modelo, FEATURES_FULL)

        # ============================================================
        # 4) Split temporal + imputação
        # ============================================================
        cols_id = ["ra", "ano_referencia", "target_defasagem_prox_ano"]
        base_limpa = df_modelo[cols_id + FEATURES_LIMPAS].copy()

        train_mask = base_limpa["ano_referencia"] == 2022
        test_mask = base_limpa["ano_referencia"] == 2023

        X_train = base_limpa.loc[train_mask, FEATURES_LIMPAS].copy()
        y_train = base_limpa.loc[train_mask, "target_defasagem_prox_ano"].astype(int).copy()

        X_test = base_limpa.loc[test_mask, FEATURES_LIMPAS].copy()
        y_test = base_limpa.loc[test_mask, "target_defasagem_prox_ano"].astype(int).copy()

        med_train = X_train.median(numeric_only=True)
        X_train_imp = X_train.fillna(med_train)
        X_test_imp = X_test.fillna(med_train)

        # ============================================================
        # 5) Top features (interno, sem print)
        # ============================================================
        importances = rankear_top_features(X_train_imp, y_train, FEATURES_LIMPAS)
        TOP_FEATURES = importances.head(TOP_N).index.tolist()

        X_train_top = X_train_imp[TOP_FEATURES].copy()
        X_test_top = X_test_imp[TOP_FEATURES].copy()

        # ============================================================
        # 6) Treino do modelo
        # ============================================================
        model = treinar_hgb_tunado(X_train_top, y_train)
        best_params = getattr(model, "get_params", lambda: {})()

        # ============================================================
        # 7) Métricas finais (somente o resultado final)
        # ============================================================
        thr = float(THRESHOLD_FINAL)

        y_proba_test = model.predict_proba(X_test_top)[:, 1]
        y_pred_test = (y_proba_test >= thr).astype(int)

        prec = precision_score(y_test, y_pred_test, zero_division=0)
        rec = recall_score(y_test, y_pred_test, zero_division=0)
        f1v = f1_score(y_test, y_pred_test, zero_division=0)
        cm = confusion_matrix(y_test, y_pred_test)

        payload = {
            "model": "HistGradientBoostingClassifier",
            "best_params": best_params,
            "threshold": thr,
            "metrics": {"precision": float(prec), "recall": float(rec), "f1": float(f1v)},
            "confusion_matrix": cm.tolist(),
            "test_summary": {
                "n_test": int(len(y_test)),
                "positives_true": int(y_test.sum()),
                "positives_pred": int(y_pred_test.sum()),
            },
        }

        # salva métricas (arquivos pequenos)
        _save_metrics(OUT_DIR, payload)

        # ============================================================
        # 8) Treino final (2022+2023) e previsão 2025 com base 2024
        # ============================================================
        final_train_mask = base_limpa["ano_referencia"].isin([2022, 2023])
        X_all = base_limpa.loc[final_train_mask, TOP_FEATURES].copy()
        y_all = base_limpa.loc[final_train_mask, "target_defasagem_prox_ano"].astype(int).copy()

        med_all = X_all.median(numeric_only=True)
        X_all_imp = X_all.fillna(med_all)

        final_model = model
        final_model.fit(X_all_imp, y_all)

        df_2024 = df_feat[df_feat["ano_referencia"] == 2024].copy()
        for f in TOP_FEATURES:
            if f not in df_2024.columns:
                df_2024[f] = np.nan

        X_2024 = df_2024[TOP_FEATURES].copy().fillna(med_all)

        proba_2025 = final_model.predict_proba(X_2024)[:, 1]
        pred_2025 = (proba_2025 >= thr).astype(int)

        df_2024["prob_defasagem_2025"] = proba_2025
        df_2024["prev_defasagem_2025"] = pred_2025

        salvar_csv(df_2024, OUT_DIR, "previsao_defasagem_2025_melhor.csv")

        # ============================================================
        # 9) Salvar artefatos do modelo (para API)
        # ============================================================
        if SAVE_MODEL_ARTIFACTS:
            _save_artifacts(
                MODEL_DIR,
                model=final_model,
                features=TOP_FEATURES,
                medians=med_all,   # pd.Series
                threshold=thr,
            )

    # Print final bonito (fora do modo silencioso)
    _print_final(payload)