"""Pruebas de `core/serie.py`, compartido por los modelos 01 y 10 (las pruebas de cada modelo lo ejercitan además con su modelo real)."""
import numpy as np
import pandas as pd
import pytest

from core.serie import CARACTERISTICAS, VENTANA_MINIMA, caracteristicas, recursiva, ultima_fila


def cierres(n=60):
    return 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, n)))


def test_ultima_fila_coincide_con_la_ultima_fila_de_caracteristicas():
    c = cierres()
    esperada = caracteristicas(c).iloc[-1]
    obtenida = ultima_fila(c)
    assert list(obtenida) == CARACTERISTICAS
    for nombre in CARACTERISTICAS:
        assert obtenida[nombre] == pytest.approx(esperada[nombre])


def test_solo_las_primeras_filas_sin_historial_suficiente_son_nan():
    tabla = caracteristicas(cierres())
    assert tabla.iloc[: VENTANA_MINIMA - 1].isna().any(axis=1).all()
    assert not tabla.iloc[VENTANA_MINIMA - 1:].isna().any().any()


def test_ultima_fila_exige_la_ventana_minima():
    with pytest.raises(ValueError, match=str(VENTANA_MINIMA)):
        ultima_fila(cierres(VENTANA_MINIMA - 1))


class Constante:
    """Pipeline de juguete: predice siempre el mismo retorno logarítmico."""
    def __init__(self, retorno):
        self.retorno = retorno

    def predict(self, X):
        assert isinstance(X, pd.DataFrame) and list(X.columns) == CARACTERISTICAS
        return np.full(len(X), self.retorno)


def test_recursiva_encadena_los_retornos_y_acepta_varios_historiales():
    a, b = cierres(), cierres() * 2
    salida = recursiva(Constante(0.01), [a, b], 3)
    assert salida.shape == (2, 3)
    for fila, historial in zip(salida, (a, b)):
        assert fila == pytest.approx(historial[-1] * np.exp(0.01 * np.arange(1, 4)))


def test_recursiva_realimenta_la_prediccion_en_las_caracteristicas():
    """El segundo paso debe ver el cierre predicho: con un retorno que depende de `ret_1`, el resultado cambia entre pasos."""
    class DependeDelUltimo:
        def predict(self, X):
            return X["ret_1"].to_numpy() + 0.02
    salida = recursiva(DependeDelUltimo(), [cierres()], 3)[0]
    c = cierres()
    r1 = np.log(c[-1] / c[-2])
    paso1 = c[-1] * np.exp(r1 + 0.02)
    paso2 = paso1 * np.exp(np.log(paso1 / c[-1]) + 0.02)
    assert salida[0] == pytest.approx(paso1) and salida[1] == pytest.approx(paso2)
