"""Balances de la SEC tal como se conocian en cada fecha.

La API companyfacts trae cada dato con la fecha en que se presento (`filed`). Un
dato entra recien al dia de mercado siguiente a esa fecha, y las correcciones
posteriores no cambian lo que se sabia antes.
"""
import gzip
import json
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import pandas as pd

from scoring.config import CACHE

URL_HECHOS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
PAUSA = 0.15  # la SEC permite hasta 10 consultas por segundo
FORMULARIOS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT")

# Cada concepto tiene varias etiquetas posibles, en orden de preferencia
FLUJOS = {
    "ventas": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
               "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
               "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "ganancia": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "resultado_operativo": ["OperatingIncomeLoss"],
    "flujo_operativo": ["NetCashProvidedByUsedInOperatingActivities",
                        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "inversion_fija": ["PaymentsToAcquirePropertyPlantAndEquipment",
                       "PaymentsToAcquireProductiveAssets"],
}
SALDOS = {
    "activos": ["Assets"],
    "patrimonio": ["StockholdersEquity",
                   "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "deuda_largo_plazo": ["LongTermDebtNoncurrent", "LongTermDebt"],
}
# Promedio del ultimo periodo. A diferencia de las acciones en circulacion de la
# caratula, suma todas las clases (Alphabet, Meta)
ACCIONES = {
    "acciones": ["WeightedAverageNumberOfDilutedSharesOutstanding",
                 "WeightedAverageNumberOfSharesOutstandingBasic"],
}
MINIMO_ACCIONES, MAXIMO_ACCIONES = 1e7, 1e11  # fuera de este rango es un error de escala
VIGENCIA_DIAS = 200  # un dato sin renovar por mas tiempo se considera faltante


def _bajar_json(url):
    # La SEC pide identificarse. SEC_USER_AGENT permite poner un contacto propio.
    agente = os.environ.get("SEC_USER_AGENT", "scoring-cedears/1.0")
    pedido = urllib.request.Request(url, headers={"User-Agent": agente, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(pedido, timeout=60) as respuesta:
        cuerpo = respuesta.read()
        if respuesta.headers.get("Content-Encoding") == "gzip":
            cuerpo = gzip.decompress(cuerpo)
    time.sleep(PAUSA)
    return json.loads(cuerpo)


def _unir_hechos(partes):
    """Junta los datos us-gaap de la empresa actual y de sus antecesoras."""
    unidos = {}
    for parte in partes:
        for etiqueta, contenido in parte["facts"].get("us-gaap", {}).items():
            destino = unidos.setdefault(etiqueta, {"units": {}})["units"]
            for unidad, datos in contenido["units"].items():
                destino.setdefault(unidad, []).extend(datos)
    return {"facts": {"us-gaap": unidos}}


def descargar_hechos(universo, actualizar=False, cache=CACHE):
    """Baja companyfacts de cada accion del universo. Devuelve {ticker: hechos}."""
    carpeta = cache / "sec"
    carpeta.mkdir(parents=True, exist_ok=True)
    hechos = {}
    for ticker, ciks in zip(universo["ticker"], universo["cik"]):
        partes = []
        for cik in ciks.split():
            archivo = carpeta / f"{cik}.json"
            if actualizar or not archivo.exists():
                archivo.write_text(json.dumps(_bajar_json(URL_HECHOS.format(cik=int(cik)))),
                                   encoding="utf-8")
            partes.append(json.loads(archivo.read_text(encoding="utf-8")))
        hechos[ticker] = _unir_hechos(partes)
    return hechos


def _registros(hechos, etiqueta, unidad):
    """Datos de una etiqueta, de balances trimestrales y anuales."""
    unidades = hechos["facts"].get("us-gaap", {}).get(etiqueta, {}).get("units", {})
    datos = pd.DataFrame(unidades.get(unidad, []))
    if datos.empty:
        return datos
    datos = datos[datos["form"].isin(FORMULARIOS)].copy()
    for columna in ("start", "end", "filed"):
        if columna in datos:
            datos[columna] = pd.to_datetime(datos[columna])
    # Con el mismo cierre, el periodo mas corto queda ultimo
    return datos.sort_values(["filed", "end"] + (["start"] if "start" in datos else []))


def _ultimos_12_meses(conocidos):
    """Suma de 12 meses con lo presentado hasta una fecha: anual + acumulado - acumulado previo.

    Devuelve (fin del periodo, valor), o None si falta alguna pieza.
    """
    vigentes = conocidos.drop_duplicates(["start", "end"], keep="last")
    dias = (vigentes["end"] - vigentes["start"]).dt.days
    anuales = vigentes[dias.between(350, 380)]
    if anuales.empty:
        return None
    anual = anuales.loc[anuales["end"].idxmax()]
    parciales = vigentes[(dias < 300) & (vigentes["end"] > anual["end"])
                         & ((vigentes["start"] - anual["end"]).dt.days.between(-7, 7))]
    if parciales.empty:
        return anual["end"], anual["val"]
    acumulado = parciales.loc[parciales["end"].idxmax()]
    un_anio = pd.Timedelta(days=365)
    tolerancia = pd.Timedelta(days=10)
    previos = vigentes[((vigentes["start"] - (acumulado["start"] - un_anio)).abs() <= tolerancia)
                       & ((vigentes["end"] - (acumulado["end"] - un_anio)).abs() <= tolerancia)]
    if previos.empty:
        return None
    return acumulado["end"], anual["val"] + acumulado["val"] - previos.iloc[-1]["val"]


def _ultimo_saldo(conocidos):
    vigentes = conocidos.drop_duplicates("end", keep="last")
    ultimo = vigentes.loc[vigentes["end"].idxmax()]
    return ultimo["end"], ultimo["val"]


def _corregir_escala(cantidad):
    """Corrige acciones informadas con miles de mas o de menos (Coca-Cola informo 4306)."""
    while 0 < cantidad < MINIMO_ACCIONES:
        cantidad *= 1000
    while cantidad > MAXIMO_ACCIONES:
        cantidad /= 1000
    return cantidad


def _ultimas_acciones(conocidos):
    fin, cantidad = _ultimo_saldo(conocidos)
    return fin, _corregir_escala(cantidad)


def _historia(hechos, etiquetas, calcular, unidad, elegir_mayor=False):
    """Valor conocido despues de cada presentacion: indice `filed`, columnas `fin` y `valor`.

    En cada fecha gana la etiqueta con el periodo mas reciente. Si empatan, gana la
    primera de la lista o, con `elegir_mayor`, la de mayor valor: sirve en ventas,
    donde algunas etiquetas cubren solo una parte (Bunge informa 11.000 millones de
    contratos y 45.000 millones en total).
    """
    por_etiqueta = []
    for etiqueta in etiquetas:
        datos = _registros(hechos, etiqueta, unidad)
        if not datos.empty:
            por_etiqueta.append({presentado: calcular(datos[datos["filed"] <= presentado])
                                 for presentado in datos["filed"].unique()})
    vigentes = [None] * len(por_etiqueta)
    filas = {}
    for presentado in sorted(set().union(*por_etiqueta)):
        for i, historia in enumerate(por_etiqueta):
            vigentes[i] = historia.get(presentado, vigentes[i])
        resultados = [v for v in vigentes if v is not None]
        if resultados:
            clave = (lambda r: r) if elegir_mayor else (lambda r: r[0])
            filas[presentado] = max(resultados, key=clave)
    return pd.DataFrame.from_dict(filas, orient="index", columns=["fin", "valor"])


def balances_por_fecha(hechos, fechas):
    """Tabla con lo que se sabia de una empresa en cada fecha.

    Incluye, para cada concepto, el valor de hace un anio (`_previo`) tal como se
    conocia entonces, y los dias desde la ultima presentacion.
    """
    fechas = pd.DatetimeIndex(fechas)
    # allow_exact_matches=False: lo presentado hoy se usa recien maniana
    base = pd.DataFrame({"fecha": fechas.astype("datetime64[ns]")})
    base["hace_un_anio"] = base["fecha"] - pd.Timedelta(days=365)
    tabla = pd.DataFrame(index=fechas)
    ultima = pd.Series(pd.NaT, index=fechas, dtype="datetime64[ns]")
    conceptos = [(n, e, _ultimos_12_meses, "USD") for n, e in FLUJOS.items()]
    conceptos += [(n, e, _ultimo_saldo, "USD") for n, e in SALDOS.items()]
    conceptos += [(n, e, _ultimas_acciones, "shares") for n, e in ACCIONES.items()]
    for nombre, etiquetas, calcular, unidad in conceptos:
        historia = _historia(hechos, etiquetas, calcular, unidad, elegir_mayor=nombre == "ventas")
        if historia.empty:
            tabla[nombre] = tabla[f"{nombre}_previo"] = float("nan")
            continue
        historia = historia.rename_axis("filed").reset_index().sort_values("filed")
        historia[["filed", "fin"]] = historia[["filed", "fin"]].astype("datetime64[ns]")
        for columna, clave in ((nombre, "fecha"), (f"{nombre}_previo", "hace_un_anio")):
            union = pd.merge_asof(base[[clave]].rename(columns={clave: "momento"}), historia,
                                  left_on="momento", right_on="filed", allow_exact_matches=False)
            vigente = (union["momento"] - union["fin"]).dt.days <= VIGENCIA_DIAS
            tabla[columna] = union["valor"].where(vigente).astype(float).to_numpy()
            if clave == "fecha":
                nuevas = pd.Series(union["filed"].to_numpy(), index=fechas)
                ultima = pd.concat([ultima, nuevas], axis=1).max(axis=1)
    tabla["dias_desde_balance"] = (pd.Series(fechas, index=fechas) - ultima).dt.days
    return tabla


def panel_balances(universo, fechas, cache=CACHE):
    """Balances de todas las acciones con indice (fecha, ticker)."""
    hechos = descargar_hechos(universo, cache=cache)
    with ProcessPoolExecutor() as procesos:
        partes = dict(zip(hechos, procesos.map(balances_por_fecha, hechos.values(), repeat(fechas))))
    return pd.concat(partes, names=["ticker", "fecha"]).swaplevel().sort_index()
