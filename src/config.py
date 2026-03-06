# src/config.py
from pathlib import Path

# raiz do projeto (pasta acima de src)
BASE_DIR = Path(__file__).resolve().parents[1]

FILE_PATH = Path(r"C:/Users/Alyson/Desktop/hackaton/BASE DE DADOS PEDE 2024 - DATATHON.xlsx")
SHEETS = [("PEDE2022", 2022), ("PEDE2023", 2023), ("PEDE2024", 2024)]

OUT_DIR = BASE_DIR / "saida"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TOP_N = 30

MISSING_MAX = 0.80
SALVAR_PARQUET = False
REMOVER_CORRELACAO = False

PRECISION_MIN_FINAL = 0.45
THRESHOLD_FINAL = 0.07