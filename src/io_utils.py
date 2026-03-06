# src/io_utils.py
from pathlib import Path
import pandas as pd

def salvar_csv(df: pd.DataFrame, path: Path, name: str):
    out = path / name
    df.to_csv(out, index=False, encoding="utf-8")
    return out