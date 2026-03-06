from __future__ import annotations

import re
import numpy as np
import pandas as pd

REN_COLS: dict[str, str] = {
    "RA": "ra", "Ra": "ra", "ra": "ra",
    "Fase": "fase", "fase": "fase",
    "Turma": "turma", "turma": "turma",
    "Nome": "nome", "Nome Anonimizado": "nome",
    "Data de Nasc": "data_nascimento",
    "Data de Nascimento": "data_nascimento",
    "Dt Nasc": "data_nascimento",
    "Idade": "idade",
    "Gênero": "genero", "Genero": "genero",
    "Ano ingresso": "ano_ingresso", "Ano Ingresso": "ano_ingresso",
    "Instituição de ensino": "instituicao",
    "Instituicao de ensino": "instituicao",
    "Instituição": "instituicao",

    "Ativo/ Inativo": "ativo", "Ativo/Inativo": "ativo", "Ativo": "ativo",
    "Indicado": "indicado",
    "Atingiu PV": "atingiu_pv",
    "Fase ideal": "fase_ideal", "Fase Ideal": "fase_ideal",
    "Defas": "defasagem", "Defasagem": "defasagem",
    "Rec Psicologia": "rec_psicologia", "Rec. Psicologia": "rec_psicologia",

    "CG": "cg", "CF": "cf", "CT": "ct",
    "IAA": "iaa", "IEG": "ieg", "IPS": "ips", "IPP": "ipp",
    "IDA": "ida", "IPV": "ipv", "IAN": "ian",

    "Matem": "ipm", "Mat": "ipm",
    "Portug": "ipp_port", "Por": "ipp_port",
    "Inglês": "ipp_ing", "Ingles": "ipp_ing", "Ing": "ipp_ing",
}

COL_FINAL: list[str] = [
    "ra", "ano_referencia", "programa", "fase", "fase_num", "turma", "nome",
    "data_nascimento", "idade", "genero", "ano_ingresso", "instituicao",
    "inde", "pedra",
    "cg", "cf", "ct",
    "iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian",
    "ipm", "ipp_port", "ipp_ing",
    "rec_psicologia", "indicado", "atingiu_pv", "fase_ideal",
    "defasagem_raw", "defasagem_num",
    "ativo",
]


def padronizar_colunas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: REN_COLS[c] for c in df.columns if c in REN_COLS})

    cols = list(df.columns)

    def find_first_matching(patterns: list[str]) -> str | None:
        for p in patterns:
            for c in cols:
                if re.fullmatch(p, str(c).strip(), flags=re.IGNORECASE):
                    return c
        return None

    col_inde = find_first_matching([
        r"INDE\s*2024", r"INDE\s*24",
        r"INDE\s*2023", r"INDE\s*23",
        r"INDE\s*2022", r"INDE\s*22",
        r"INDE",
    ])
    col_pedra = find_first_matching([
        r"Pedra\s*2024", r"Pedra\s*24",
        r"Pedra\s*2023", r"Pedra\s*23",
        r"Pedra\s*2022", r"Pedra\s*22",
        r"Pedra",
    ])

    if col_inde and "inde" not in df.columns:
        df["inde"] = df[col_inde]
    if col_pedra and "pedra" not in df.columns:
        df["pedra"] = df[col_pedra]

    return df


def normalizar_fase(df: pd.DataFrame) -> pd.DataFrame:
    if "fase" not in df.columns:
        df["fase"] = pd.NA

    def extrair_programa_e_fase(x):
        if pd.isna(x):
            return pd.NA, pd.NA, pd.NA
        s = str(x).strip().upper()
        programa = "ALFA" if "ALFA" in s else "PEDE"
        m = re.search(r"FASE\s*(\d+)", s)
        fase_num = int(m.group(1)) if m else pd.NA
        fase_txt = " ".join(s.split())
        return programa, fase_num, fase_txt

    tmp = df["fase"].apply(extrair_programa_e_fase)
    df["programa"] = tmp.apply(lambda t: t[0]).astype("string")
    df["fase_num"] = tmp.apply(lambda t: t[1])
    df["fase"] = tmp.apply(lambda t: t[2]).astype("string")
    return df


def garantir_tipos(df: pd.DataFrame) -> pd.DataFrame:
    # strings
    str_cols = [
        "ra", "turma", "nome", "genero", "instituicao", "ativo", "indicado",
        "atingiu_pv", "fase_ideal", "rec_psicologia", "programa", "fase"
    ]
    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].astype("string")

    # ✅ datas sem warning (formato explícito)
    if "data_nascimento" in df.columns:
        s = df["data_nascimento"]
        dt_br = pd.to_datetime(s, errors="coerce", format="%d/%m/%Y")  # dd/mm/aaaa
        dt_us = pd.to_datetime(s, errors="coerce", format="%m/%d/%Y")  # mm/dd/aaaa
        df["data_nascimento"] = dt_br.fillna(dt_us)

    # numéricos
    num_cols = [
        "idade", "ano_ingresso", "inde", "cg", "cf", "ct",
        "iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian",
        "ipm", "ipp_port", "ipp_ing", "pedra"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # defasagem
    if "defasagem" in df.columns:
        df["defasagem_raw"] = df["defasagem"].astype("string")
        df["defasagem_num"] = pd.to_numeric(df["defasagem_raw"], errors="coerce")
    else:
        df["defasagem_raw"] = pd.NA
        df["defasagem_num"] = np.nan

    # ano_referencia
    if "ano_referencia" in df.columns:
        df["ano_referencia"] = pd.to_numeric(df["ano_referencia"], errors="coerce").astype("Int64")

    return df


def selecionar_colunas_finais(df: pd.DataFrame) -> pd.DataFrame:
    for c in COL_FINAL:
        if c not in df.columns:
            df[c] = pd.NA
    return df[COL_FINAL]