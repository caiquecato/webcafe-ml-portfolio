"""ETL reprodutível: carrega data/clima_planalto.csv para SQLite (data/webcafe.db)."""

from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "clima_planalto.csv"
DB_PATH = ROOT / "webcafe.db"

SCHEMA_SQL = """
DROP TABLE IF EXISTS clima_diario;
CREATE TABLE clima_diario (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    municipio TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    altitude_m REAL NOT NULL,
    data TEXT NOT NULL,
    is_hoje INTEGER NOT NULL,
    is_futuro INTEGER NOT NULL,
    tmax REAL,
    tmin REAL,
    tmed REAL,
    precipitacao REAL,
    horas_chuva REAL,
    umidade_relativa REAL,
    horas_molhamento REAL,
    temperatura_molhamento REAL,
    vento_max REAL,
    radiacao REAL,
    et0 REAL,
    UNIQUE(municipio, data)
);
CREATE INDEX idx_clima_municipio_data ON clima_diario (municipio, data);
"""


def build_database() -> None:
    df = pd.read_csv(CSV_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_SQL)
        df.to_sql("clima_diario", conn, if_exists="append", index=False)
        count = conn.execute("SELECT COUNT(*) FROM clima_diario").fetchone()[0]
    print(f"SQLite criado em {DB_PATH} com {count} registros.")


if __name__ == "__main__":
    build_database()
