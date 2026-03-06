import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype

from src.cleaning import (
    padronizar_colunas,
    normalizar_fase,
    garantir_tipos,
    selecionar_colunas_finais,
)

def test_padronizar_colunas_renomeia_e_cria_inde_pedra():
    df = pd.DataFrame({
        "RA": [1],
        "Fase": ["ALFA FASE 2"],
        "Turma": ["A"],
        "Data de Nascimento": ["31/12/2012"],
        "INDE 2024": [6.0],
        "Pedra 2024": ["X"],
        "Defasagem": ["-1"],
        "Ano Ingresso": ["2020"],
    })

    out = padronizar_colunas(df)

    assert "ra" in out.columns
    assert "fase" in out.columns
    assert "turma" in out.columns
    assert "data_nascimento" in out.columns
    assert "inde" in out.columns
    assert "pedra" in out.columns
    assert "defasagem" in out.columns

def test_normalizar_fase_cria_programa_fase_num():
    df = pd.DataFrame({"fase": ["ALFA FASE 2", "FASE 3", None]})
    out = normalizar_fase(df)

    assert "programa" in out.columns
    assert "fase_num" in out.columns
    assert out.loc[0, "programa"] == "ALFA"
    assert out.loc[1, "programa"] == "PEDE"
    assert int(out.loc[0, "fase_num"]) == 2
    assert int(out.loc[1, "fase_num"]) == 3

def test_garantir_tipos_converte_numeros_e_cria_defasagem_num():
    df = pd.DataFrame({
        "ra": ["1"],
        "ano_referencia": ["2022"],
        "idade": ["12"],
        "inde": ["6.5"],
        "defasagem": ["-2"],
        "data_nascimento": ["31/12/2012"],
    })

    out = garantir_tipos(df)

    assert str(out["ra"].dtype) == "string"
    assert np.issubdtype(out["idade"].dtype, np.number)
    assert np.issubdtype(out["inde"].dtype, np.number)
    assert "defasagem_num" in out.columns
    assert is_numeric_dtype(out["defasagem_num"])

def test_selecionar_colunas_finais_garante_colunas_obrigatorias():
    df = pd.DataFrame({"ra": [1], "ano_referencia": [2022]})
    out = selecionar_colunas_finais(df)

    # algumas essenciais do seu pipeline
    assert "ra" in out.columns
    assert "ano_referencia" in out.columns
    assert "defasagem_raw" in out.columns
    assert "defasagem_num" in out.columns
    assert "inde" in out.columns