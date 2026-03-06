# src/etl.py
import pandas as pd
from .config import FILE_PATH

def carregar(sheet: str, ano: int) -> pd.DataFrame:
    df = pd.read_excel(FILE_PATH, sheet_name=sheet)
    df["ano_referencia"] = ano
    return df
if __name__ == "__main__":
    raise RuntimeError("Não execute src/etl.py diretamente. Rode: python main.py")