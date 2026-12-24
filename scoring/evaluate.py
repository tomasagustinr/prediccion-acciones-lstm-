"""Metricas calculadas dentro de cada fecha, con margen de error por bloques."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc_por_fecha(tabla, score, etiqueta="supera_mediana"):
    """ROC-AUC entre las acciones de una misma fecha. El azar da 0,50."""
    resultado = {}
    for fecha, grupo in tabla.groupby(level="fecha"):
        if grupo[etiqueta].nunique() == 2:
            resultado[fecha] = roc_auc_score(grupo[etiqueta], grupo[score])
    return pd.Series(resultado, name="auc")


def ventaja_mejores(tabla, score, fraccion=0.1, costo=0.0):
    """Retorno medio de la fraccion mejor puntuada menos el del universo, por fecha.

    `costo` es el de comprar y vender, como fraccion del monto.
    """
    def ventaja(grupo):
        cantidad = max(1, round(len(grupo) * fraccion))
        mejores = grupo.nlargest(cantidad, score)["retorno"].mean()
        return mejores - grupo["retorno"].mean() - costo
    return tabla.groupby(level="fecha")[[score, "retorno"]].apply(ventaja).rename("ventaja")


def intervalo_por_bloques(serie, bloque=4, confianza=0.95, repeticiones=5000, semilla=42):
    """Media de una serie mensual e intervalo por bootstrap de bloques de meses seguidos.

    Los retornos de 3 meses de fechas vecinas se superponen, asi que sortear
    meses sueltos daria un intervalo demasiado angosto.
    """
    valores = np.asarray(serie, dtype=float)
    n = len(valores)
    if n < 2 * bloque:
        raise ValueError(f"Hacen falta al menos {2 * bloque} fechas y hay {n}")
    azar = np.random.default_rng(semilla)
    inicios = azar.integers(0, n, size=(repeticiones, -(-n // bloque)))
    indices = (inicios[:, :, None] + np.arange(bloque)) % n
    medias = valores[indices.reshape(repeticiones, -1)[:, :n]].mean(axis=1)
    cola = (1 - confianza) / 2
    bajo, alto = np.quantile(medias, [cola, 1 - cola])
    return valores.mean(), bajo, alto
