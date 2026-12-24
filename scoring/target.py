"""Etiquetas: si la accion supera a la mediana del universo y si sube."""
import pandas as pd


def fechas_mensuales(dias):
    """Ultimo dia de mercado de cada mes completo."""
    dias = pd.DatetimeIndex(dias)
    ultimos = pd.Series(dias, index=dias).groupby(dias.to_period("M")).max()
    return pd.DatetimeIndex(ultimos.iloc[:-1])  # el mes en curso todavia no cerro


def retorno_futuro(precios_ajustados, horizonte, rezago):
    """Retorno con dividendos desde `rezago` dias despues de la fecha, durante `horizonte` dias."""
    entrada = precios_ajustados.shift(-rezago)
    salida = precios_ajustados.shift(-rezago - horizonte)
    return salida / entrada - 1


def crear_etiquetas(precios_ajustados, config):
    """Una fila por (fecha, ticker) con los retornos futuros y las dos etiquetas.

    Una accion entra cuando junta `historia_minima` dias de precios. Las fechas
    cuyo resultado todavia no se conoce no aparecen.
    """
    futuro = retorno_futuro(precios_ajustados, config["horizonte"], config["rezago_entrada"])
    con_historia = precios_ajustados.notna().cumsum() >= config["historia_minima"]
    futuro = futuro.where(con_historia & precios_ajustados.notna())
    fechas = fechas_mensuales(precios_ajustados.index)
    futuro = futuro.loc[fechas[fechas >= config["inicio_muestra"]]]
    futuro = futuro[futuro.notna().sum(axis=1) >= config["minimo_acciones"]]

    tabla = futuro.rename_axis(index="fecha", columns="ticker").stack().dropna()
    tabla = tabla.rename("retorno").to_frame()
    mediana = tabla.groupby(level="fecha")["retorno"].transform("median")
    tabla["supera_mediana"] = (tabla["retorno"] > mediana).astype(int)
    tabla["sube"] = (tabla["retorno"] > 0).astype(int)
    return tabla
