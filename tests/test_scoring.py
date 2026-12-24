"""Controles contra fuga de datos en etiquetas, cortes y balances."""
import numpy as np
import pandas as pd
import pytest

from scoring.config import cargar_config
from scoring.data.fundamentals import _corregir_escala, _unir_hechos, balances_por_fecha
from scoring.data.universe import cargar_universo
from scoring.evaluate import auc_por_fecha, intervalo_por_bloques, ventaja_mejores
from scoring.target import crear_etiquetas, fechas_mensuales, retorno_futuro
from scoring.validation import prueba_final, separar_early_stopping, walk_forward


@pytest.fixture(scope="module")
def config():
    return cargar_config()


@pytest.fixture(scope="module")
def precios():
    dias = pd.bdate_range("2008-01-01", "2026-06-30")
    azar = np.random.default_rng(0)
    retornos = azar.normal(0.0004, 0.02, size=(len(dias), 40))
    columnas = [f"A{i:02d}" for i in range(40)]
    return pd.DataFrame(100 * np.exp(retornos.cumsum(axis=0)), index=dias, columns=columnas)


@pytest.fixture(scope="module")
def etiquetas(precios, config):
    return crear_etiquetas(precios, config)


def test_universo_sin_repetidos_ni_ticker_reciclado():
    universo = cargar_universo()
    assert universo["ticker"].is_unique
    assert "ACH" not in set(universo["ticker"])
    assert (universo["sector"] != "").all()


def test_retorno_futuro_entra_despues_de_la_fecha():
    precios = pd.DataFrame({"X": [10.0, 20.0, 30.0, 60.0]})
    # Fecha 0: compra en el dia 1 a 20 y vende en el dia 3 a 60
    assert retorno_futuro(precios, horizonte=2, rezago=1)["X"].iloc[0] == pytest.approx(2.0)


def test_etiqueta_es_relativa_a_la_fecha(etiquetas):
    assert (etiquetas.groupby("fecha")["supera_mediana"].mean() == 0.5).all()


def test_etiqueta_solo_con_resultado_conocido(precios, etiquetas, config):
    ultima = etiquetas.index.get_level_values("fecha").max()
    alcance = config["horizonte"] + config["rezago_entrada"]
    assert precios.index.get_loc(ultima) + alcance < len(precios)


def test_accion_nueva_espera_historia_minima(precios, config):
    nuevos = precios.copy()
    nuevos.loc[:"2015-01-01", "A00"] = np.nan
    fechas = crear_etiquetas(nuevos, config).xs("A00", level="ticker").index
    historia = nuevos["A00"].notna().cumsum()
    assert historia[fechas.min()] >= config["historia_minima"]


def test_mes_en_curso_no_entra():
    dias = pd.bdate_range("2020-01-01", "2020-03-10")
    assert list(fechas_mensuales(dias).month) == [1, 2]


@pytest.mark.parametrize("tramo", ["anios_tuneo", "anios_seleccion"])
def test_entrenamiento_termina_antes_de_la_evaluacion(precios, etiquetas, config, tramo):
    alcance = config["horizonte"] + config["rezago_entrada"]
    limite = precios.index.searchsorted(pd.Timestamp(config["inicio_prueba_final"]))
    fechas = etiquetas.index.unique("fecha")
    for corte in walk_forward(fechas, precios.index, config[tramo], config):
        fin_etiqueta = precios.index.get_loc(corte.entrenamiento[-1]) + alcance
        assert fin_etiqueta < precios.index.get_loc(corte.evaluacion[0])
        # Y nada del desarrollo toca la prueba final
        assert precios.index.get_loc(corte.evaluacion[-1]) + alcance < limite


def test_early_stopping_y_prueba_final_tambien_separados(precios, etiquetas, config):
    alcance = config["horizonte"] + config["rezago_entrada"]
    fechas = etiquetas.index.unique("fecha")
    final = prueba_final(fechas, precios.index, config)
    ajuste, parada = separar_early_stopping(final.entrenamiento, precios.index, config)
    for antes, despues in ((ajuste, parada), (final.entrenamiento, final.evaluacion)):
        assert precios.index.get_loc(antes[-1]) + alcance < precios.index.get_loc(despues[0])


def test_cambiar_el_futuro_no_cambia_lo_que_entrena(precios, etiquetas, config):
    fechas = etiquetas.index.unique("fecha")
    corte = walk_forward(fechas, precios.index, [2018, 2018], config)[0]
    alterados = precios.copy()
    futuro = alterados.index >= corte.evaluacion[0]
    alterados.loc[futuro] *= np.random.default_rng(1).uniform(0.2, 5, size=(futuro.sum(), 40))
    nuevas = crear_etiquetas(alterados, config)
    pd.testing.assert_frame_equal(etiquetas.loc[corte.entrenamiento], nuevas.loc[corte.entrenamiento])


def test_metricas_reconocen_senial_y_azar(etiquetas):
    tabla = etiquetas.copy()
    tabla["perfecto"] = tabla["retorno"]
    tabla["azar"] = np.random.default_rng(2).random(len(tabla))
    assert auc_por_fecha(tabla, "perfecto").eq(1).all()
    media, bajo, alto = intervalo_por_bloques(auc_por_fecha(tabla, "azar"))
    assert bajo < 0.5 < alto and abs(media - 0.5) < 0.03
    sin_costo = ventaja_mejores(tabla, "perfecto")
    assert (sin_costo > 0).all()
    np.testing.assert_allclose(sin_costo - ventaja_mejores(tabla, "perfecto", costo=0.01), 0.01)


def _dato(inicio, fin, valor, presentado, form="10-Q"):
    dato = {"end": fin, "val": valor, "filed": presentado, "form": form}
    return dato | ({"start": inicio} if inicio else {})


@pytest.fixture
def hechos():
    ventas = [
        _dato("2019-01-01", "2019-03-31", 20, "2019-05-01"),
        _dato("2019-01-01", "2019-12-31", 100, "2020-02-15", "10-K"),
        _dato("2020-01-01", "2020-03-31", 30, "2020-05-01"),
        _dato("2019-01-01", "2019-12-31", 90, "2020-06-10", "10-K/A"),
    ]
    activos = [_dato(None, "2019-12-31", 500, "2020-02-15", "10-K"),
               _dato(None, "2020-03-31", 550, "2020-05-01")]
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": ventas}},
                                  "Assets": {"units": {"USD": activos}}}}}


def test_balance_entra_despues_de_presentado(hechos):
    fechas = ["2020-02-14", "2020-02-15", "2020-02-16", "2020-05-01", "2020-05-02"]
    tabla = balances_por_fecha(hechos, pd.to_datetime(fechas))
    np.testing.assert_array_equal(tabla["activos"], [np.nan, np.nan, 500, 500, 550])
    # 12 meses: 100 del anio, y luego 100 + 30 - 20 con el primer trimestre
    np.testing.assert_array_equal(tabla["ventas"], [np.nan, np.nan, 100, 100, 110])
    assert tabla["dias_desde_balance"].iloc[-1] == 1


def test_correccion_posterior_no_cambia_el_pasado(hechos):
    tabla = balances_por_fecha(hechos, pd.to_datetime(["2020-06-10", "2020-06-11"]))
    np.testing.assert_array_equal(tabla["ventas"], [110, 100])


def test_balance_vencido_es_faltante(hechos):
    tabla = balances_por_fecha(hechos, pd.to_datetime(["2021-06-01"]))
    assert tabla["activos"].isna().all()


def test_empresa_sucesora_conserva_la_historia(hechos):
    nueva = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [
        _dato(None, "2020-06-30", 600, "2020-08-01")]}}}}}
    tabla = balances_por_fecha(_unir_hechos([nueva, hechos]), pd.to_datetime(["2020-05-02", "2020-08-02"]))
    np.testing.assert_array_equal(tabla["activos"], [550, 600])


def test_acciones_en_escala_equivocada():
    assert _corregir_escala(4306) == 4.306e9
    assert _corregir_escala(230_194) == 230_194_000
    assert _corregir_escala(1.35e14) == 1.35e8
    assert _corregir_escala(4.299e9) == 4.299e9


def test_ventas_usa_el_total_y_no_una_parte(hechos):
    parcial = [_dato("2019-01-01", "2019-12-31", 25, "2020-02-15", "10-K")]
    etiqueta = "RevenueFromContractWithCustomerExcludingAssessedTax"
    hechos["facts"]["us-gaap"][etiqueta] = {"units": {"USD": parcial}}
    assert balances_por_fecha(hechos, pd.to_datetime(["2020-02-20"]))["ventas"].iloc[0] == 100
