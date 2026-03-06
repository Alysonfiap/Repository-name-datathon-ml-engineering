import pandas as pd
from src.cleaning import garantir_tipos

def test_garantir_tipos_converte_numerico():
    df = pd.DataFrame({
        "idade": ["10", "12"],
        "ano_referencia": ["2022", "2023"]
    })

    df2 = garantir_tipos(df)

    assert df2["idade"].dtype != "object"