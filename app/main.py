# app/main.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ============================================================
# Paths / Load artifacts
# ============================================================
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "model.joblib"
FEATURES_PATH = MODEL_DIR / "features.joblib"
MEDIANS_PATH = MODEL_DIR / "medians.joblib"
THRESHOLD_PATH = MODEL_DIR / "threshold.txt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modelo não encontrado em: {MODEL_PATH}")
if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"Features não encontrado em: {FEATURES_PATH}")
if not MEDIANS_PATH.exists():
    raise FileNotFoundError(f"Medianas não encontrado em: {MEDIANS_PATH}")
if not THRESHOLD_PATH.exists():
    raise FileNotFoundError(f"Threshold não encontrado em: {THRESHOLD_PATH}")

model = joblib.load(MODEL_PATH)
features: list[str] = joblib.load(FEATURES_PATH)
medians_dict: Dict[str, Any] = joblib.load(MEDIANS_PATH)
threshold = float(THRESHOLD_PATH.read_text(encoding="utf-8").strip())

# ============================================================
# API
# ============================================================
app = FastAPI(
    title="Defasagem 2025 - Predict API",
    version="1.0.0",
    description="API para prever risco de defasagem no próximo ano (classe 1).",
)

class PredictRequest(BaseModel):
    # recebe qualquer conjunto de campos; pode vir incompleto
    data: Dict[str, Any]

class PredictResponse(BaseModel):
    threshold: float
    probability: float
    prediction: int

def _prepare_input(payload: Dict[str, Any]) -> pd.DataFrame:
    """
    1) Cria DF com 1 linha
    2) Garante todas as colunas de features na ordem certa
    3) Converte para numérico quando possível
    4) Imputa faltantes com mediana do treino
    """
    df = pd.DataFrame([payload])

    # garante todas as features
    for f in features:
        if f not in df.columns:
            df[f] = np.nan

    # mantém só as features e na ordem correta
    X = df[features].copy()

    # tenta converter tudo para número (muito comum vir string no JSON)
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    # imputação pelas medianas salvas
    med = pd.Series(medians_dict)
    X = X.fillna(med)

    return X

@app.get("/")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "n_features": len(features),
        "threshold": threshold,
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        X = _prepare_input(req.data)

        # probabilidade classe 1
        proba = float(model.predict_proba(X)[:, 1][0])
        pred = int(proba >= threshold)

        return PredictResponse(
            threshold=float(threshold),
            probability=proba,
            prediction=pred,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao prever: {e}")