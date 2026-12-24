"""Lectura de config.yaml."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parent
CACHE = RAIZ.parent / "cache"


def cargar_config(ruta=RAIZ / "config.yaml"):
    with open(ruta, encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)
