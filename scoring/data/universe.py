"""Acciones que se puntuan: empresas de EE. UU. en NYSE o NASDAQ con CEDEAR.

Salen del PDF "Tabla ASEP CEDEARS".

`universo.csv` traduce el codigo del CEDEAR en BYMA al ticker de EE. UU. La
traduccion es manual porque los codigos no siempre coinciden (DISN es DIS) y
porque algunos tickers cambiaron de duenio: ACH era Aluminum Corp of China y hoy
es Accendra Health, asi que queda afuera.

`cik` es el identificador de la empresa en la SEC. Si paso a una sociedad nueva
(Exxon en 2026, Disney en 2019) lleva los dos numeros, el actual y el anterior.
"""
import pandas as pd

from scoring.config import RAIZ

COLUMNAS = ["ticker", "cedear", "empresa", "sector", "cik"]


def cargar_universo(ruta=RAIZ / "data" / "universo.csv"):
    universo = pd.read_csv(ruta, keep_default_na=False, dtype=str)
    if list(universo.columns) != COLUMNAS:
        raise ValueError(f"Columnas inesperadas en {ruta}: {list(universo.columns)}")
    for columna in ("ticker", "cedear"):
        repetidos = universo.loc[universo[columna].duplicated(), columna].tolist()
        if repetidos:
            raise ValueError(f"{columna} repetido en {ruta}: {repetidos}")
    return universo
