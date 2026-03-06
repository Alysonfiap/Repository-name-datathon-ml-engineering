import pandas as pd
from src.features import criar_features_temporais

def test_criar_features_temporais_gera_colunas():
    df = pd.DataFrame({
        "ra": [1, 1],
        "ano_referencia": [2022, 2023],
        "defasagem_num": [0, -1],   # ✅ necessário
        "inde": [6.0, 7.0],
        "ipv": [5.5, 6.2],
        "ian": [6.1, 6.3],
    })

    df2 = criar_features_temporais(df)

    # verifica algumas colunas que sempre devem existir
    assert "defasagem_atraso_bin" in df2.columns
    assert "media_indices" in df2.columns