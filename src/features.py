# src/features.py
import numpy as np
import pandas as pd

def criar_features_temporais(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ra", "ano_referencia"]).copy()

    df["defasagem_atraso_bin"] = np.where(
        df["defasagem_num"].notna(),
        (df["defasagem_num"] < 0).astype(int),
        np.nan
    )

    base_inds = ["inde","iaa","ieg","ips","ipp","ida","ipv","ian","ipm","ipp_port","ipp_ing","cg","cf","ct"]
    base_inds = [c for c in base_inds if c in df.columns]

    for c in base_inds:
        df[f"{c}_isna"] = df[c].isna().astype(int)

    if base_inds:
        df["media_indices"] = df[base_inds].mean(axis=1, skipna=True)
        df["desvio_indices"] = df[base_inds].std(axis=1, skipna=True)
        df["qtd_missing_indices"] = df[[f"{c}_isna" for c in base_inds]].sum(axis=1)
    else:
        df["media_indices"] = np.nan
        df["desvio_indices"] = np.nan
        df["qtd_missing_indices"] = 0

    if "ipp_ing" in df.columns and "ipp_port" in df.columns:
        df["media_linguagens"] = df[["ipp_ing", "ipp_port"]].mean(axis=1, skipna=True)
    else:
        df["media_linguagens"] = np.nan

    if "ipm" in df.columns:
        denom = df["ipm"].replace(0, np.nan)
        df["ratio_ling_mat"] = df["media_linguagens"] / denom
    else:
        df["ratio_ling_mat"] = np.nan

    for c in base_inds + ["media_indices","desvio_indices","media_linguagens","ratio_ling_mat"]:
        df[f"{c}_lag1"] = df.groupby("ra")[c].shift(1)
        df[f"{c}_delta1"] = df[c] - df[f"{c}_lag1"]

    for c in base_inds:
        df[f"{c}_roll2_mean"] = df.groupby("ra")[c].rolling(2, min_periods=1).mean().reset_index(level=0, drop=True)
        df[f"{c}_roll2_std"] = df.groupby("ra")[c].rolling(2, min_periods=1).std().reset_index(level=0, drop=True)

    df["queda_forte_media"] = np.where(df["media_indices_delta1"] < -0.50, 1, 0)

    dec = (df["media_indices_delta1"] < 0).fillna(False)
    grp = (~dec).groupby(df["ra"]).cumsum()
    df["quedas_consecutivas_media"] = dec.groupby([df["ra"], grp]).cumcount() + 1
    df["quedas_consecutivas_media"] = df["quedas_consecutivas_media"].where(dec, 0).astype(int)

    df["media_indices_roll3_std"] = df.groupby("ra")["media_indices"].rolling(3, min_periods=1).std().reset_index(level=0, drop=True)
    df["media_indices_delta2_sum"] = df.groupby("ra")["media_indices_delta1"].rolling(2, min_periods=1).sum().reset_index(level=0, drop=True)

    return df

def criar_target_defasagem_prox_ano(df_feat: pd.DataFrame) -> pd.DataFrame:
    df_feat = df_feat.sort_values(["ra", "ano_referencia"]).copy()
    df_feat["target_defasagem_prox_ano"] = df_feat.groupby("ra")["defasagem_atraso_bin"].shift(-1)
    return df_feat