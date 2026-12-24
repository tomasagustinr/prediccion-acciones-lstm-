"""Etapa 1: baja los datos, los controla y guarda la muestra.

Uso: python -m scoring.build [--actualizar]
"""
import argparse

from scoring.config import CACHE, cargar_config
from scoring.data.fundamentals import descargar_hechos, panel_balances
from scoring.data.prices import controlar_precios, descargar_precios
from scoring.data.universe import cargar_universo
from scoring.target import crear_etiquetas
from scoring.validation import walk_forward


def construir_muestra(actualizar=False):
    config, universo = cargar_config(), cargar_universo()
    tickers = list(universo["ticker"])
    precios = descargar_precios(tickers + config["contexto"], config["inicio_precios"], actualizar)
    etiquetas = crear_etiquetas(precios["Adj Close"][tickers], config)
    if actualizar:
        descargar_hechos(universo, actualizar=True)
    balances = panel_balances(universo, etiquetas.index.unique("fecha"))
    return precios, etiquetas.join(balances), config


def main():
    opciones = argparse.ArgumentParser(description=__doc__)
    opciones.add_argument("--actualizar", action="store_true", help="vuelve a bajar todo")
    precios, muestra, config = construir_muestra(opciones.parse_args().actualizar)
    muestra.to_pickle(CACHE / "muestra.pkl")

    tickers = muestra.index.unique("ticker")
    fechas = muestra.index.unique("fecha")
    control = controlar_precios(precios, tickers)
    print(f"{len(muestra)} filas, {len(tickers)} acciones, {len(fechas)} fechas "
          f"({fechas.min().date()} a {fechas.max().date()})")
    print("\nPrecios para revisar:")
    print(control[control[["huecos", "saltos", "no_positivos", "dias_atraso"]].any(axis=1)])
    print("\nBalances disponibles por anio:")
    conceptos = [c for c in muestra.columns.drop(["retorno", "supera_mediana", "sube"])
                 if not c.endswith("_previo")]
    print(muestra[conceptos].notna().groupby(muestra.index.get_level_values("fecha").year)
          .mean().round(2).to_string())
    print("\nCortes (fechas de entrenamiento | evaluacion):")
    for tramo in ("anios_tuneo", "anios_seleccion"):
        for corte in walk_forward(fechas, precios.index, config[tramo], config):
            print(f"{tramo[6:]:<10} {corte.nombre}: {len(corte.entrenamiento)} hasta "
                  f"{corte.entrenamiento[-1].date()} | {len(corte.evaluacion)} desde "
                  f"{corte.evaluacion[0].date()}")


if __name__ == "__main__":
    main()
