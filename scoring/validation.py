"""Cortes por fecha: walk-forward anual con separacion entre entrenamiento y evaluacion.

Una etiqueta de la fecha t usa precios hasta t + rezago + horizonte. Para entrenar
solo sirven las fechas cuya etiqueta ya se conocia antes de la primera fecha
evaluada. El resto se descarta (purging).
"""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Corte:
    nombre: str
    entrenamiento: pd.DatetimeIndex
    evaluacion: pd.DatetimeIndex


def fechas_conocidas(fechas, limite, dias, config):
    """Fechas cuya etiqueta termina antes de `limite`. `dias` es el calendario de mercado."""
    alcance = config["horizonte"] + config["rezago_entrada"]
    posiciones = dias.get_indexer(fechas)
    if (posiciones < 0).any():
        raise ValueError("Hay fechas que no son dias de mercado")
    return fechas[posiciones + alcance < dias.searchsorted(pd.Timestamp(limite))]


def _corte(nombre, fechas, evaluacion, dias, config):
    entrenamiento = fechas_conocidas(fechas[fechas < evaluacion[0]], evaluacion[0], dias, config)
    if len(entrenamiento) == 0:
        raise ValueError(f"Corte {nombre}: no quedan fechas para entrenar")
    return Corte(nombre, entrenamiento, evaluacion)


def _fechas_desarrollo(fechas, dias, config):
    """Fechas cuya etiqueta no toca la prueba final."""
    return fechas_conocidas(fechas, config["inicio_prueba_final"], dias, config)


def walk_forward(fechas, dias, anios, config):
    """Un corte por anio de `anios` = [primero, ultimo], con ventana de entrenamiento creciente."""
    fechas = _fechas_desarrollo(pd.DatetimeIndex(fechas).unique().sort_values(), dias, config)
    cortes = []
    for anio in range(anios[0], anios[1] + 1):
        evaluacion = fechas[fechas.year == anio]
        if len(evaluacion) == 0:
            raise ValueError(f"No hay fechas para evaluar en {anio}")
        cortes.append(_corte(str(anio), fechas, evaluacion, dias, config))
    return cortes


def separar_early_stopping(entrenamiento, dias, config, fraccion=0.15):
    """Reserva el tramo final del entrenamiento para early stopping, con la misma separacion."""
    cantidad = max(1, round(len(entrenamiento) * fraccion))
    corte = _corte("early_stopping", entrenamiento, entrenamiento[-cantidad:], dias, config)
    return corte.entrenamiento, corte.evaluacion


def prueba_final(fechas, dias, config):
    """Corte reservado. Usarlo una sola vez, con el modelo ya elegido."""
    fechas = pd.DatetimeIndex(fechas).unique().sort_values()
    evaluacion = fechas[fechas >= config["inicio_prueba_final"]]
    return _corte("prueba_final", fechas, evaluacion, dias, config)
