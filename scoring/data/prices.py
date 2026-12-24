"""Precios diarios de Yahoo Finance, con cache en disco."""
import pandas as pd
import yfinance as yf

from scoring.config import CACHE

CAMPOS = ["Adj Close", "Close", "High", "Low", "Volume", "Stock Splits"]
SALTO_SOSPECHOSO = 0.6
REINTENTOS = 3


def _descargar(tickers, inicio):
    return yf.download(list(tickers), start=inicio, auto_adjust=False, actions=True,
                       progress=False, threads=4)[CAMPOS]


def _sin_precios(precios, tickers):
    return [t for t in tickers if precios["Close"][t].notna().sum() == 0]


def descargar_precios(tickers, inicio, actualizar=False, cache=CACHE):
    """Devuelve un DataFrame con columnas (campo, ticker) y dias de mercado como indice."""
    archivo = cache / "precios.pkl"
    if archivo.exists() and not actualizar:
        precios = pd.read_pickle(archivo)
        if set(tickers) <= set(precios["Close"].columns) and precios.attrs.get("inicio") == inicio:
            return precios
    precios = _descargar(tickers, inicio)
    vacios = _sin_precios(precios, tickers)
    for _ in range(REINTENTOS):  # Yahoo a veces falla con tickers sueltos
        if not vacios:
            break
        precios = precios.drop(columns=vacios, level=1).join(_descargar(vacios, inicio), how="outer")
        vacios = _sin_precios(precios, tickers)
    if vacios:
        raise RuntimeError(f"Yahoo no devolvio precios para: {vacios}")
    # Los dias de mercado son los de SPY; otros indices cotizan algunos feriados
    precios = precios[precios["Close"]["SPY"].notna()]
    precios.attrs["inicio"] = inicio
    cache.mkdir(parents=True, exist_ok=True)
    precios.to_pickle(archivo)
    return precios


def controlar_precios(precios, tickers):
    """Resumen de calidad por accion: historia, huecos, saltos y ultimo dato."""
    filas = []
    for ticker in tickers:
        serie = precios["Adj Close"][ticker]
        primero, ultimo = serie.first_valid_index(), serie.last_valid_index()
        tramo = serie.loc[primero:ultimo]
        retorno = tramo.pct_change(fill_method=None)
        filas.append({
            "ticker": ticker,
            "desde": primero.date(),
            "hasta": ultimo.date(),
            "huecos": int(tramo.isna().sum()),
            "saltos": int((retorno.abs() > SALTO_SOSPECHOSO).sum()),
            "no_positivos": int((tramo <= 0).sum()),
            "dias_atraso": int((precios.index > ultimo).sum()),
        })
    return pd.DataFrame(filas).set_index("ticker")
