import pandas as pd
from pathlib import Path
from src.io_utils import salvar_csv

def test_salvar_csv_cria_arquivo(tmp_path: Path):
    df = pd.DataFrame({"a": [1, 2]})
    salvar_csv(df, tmp_path, "teste.csv")

    p = tmp_path / "teste.csv"
    assert p.exists()
    assert p.read_text(encoding="utf-8").strip() != ""