"""Pruebas de la corrección contra los comandos y del acierto de intención (tarea A-04, SPEC.md "Corrección")."""
import json
import random
from itertools import combinations
from pathlib import Path

import pytest

from core.modelos import REGISTRO
from features.asistente_voz.comandos import (UMBRAL_SIMILITUD, comando_aproximado, distancia_edicion, interpretar,
                                             normalizar, similitud)
from features.asistente_voz.intencion import acierto_de_intencion, simular_errores

EXPERIMENTO = Path(__file__).with_name("experimento_intencion.json")


@pytest.mark.parametrize(("primera", "segunda", "distancia"), [
    ("bitcon", "bitcoin", 1),  # falta una letra
    ("presio", "precio", 1),  # una cambiada
    ("kitten", "sitting", 3),  # ejemplo clásico
    ("", "abc", 3),
    ("igual", "igual", 0),
])
def test_distancia_edicion(primera, segunda, distancia):
    assert distancia_edicion(primera, segunda) == distancia
    assert distancia_edicion(segunda, primera) == distancia


def test_similitud():
    assert similitud("bitcoin", "bitcoin") == 1.0
    assert similitud("", "") == 1.0
    assert similitud("abc", "xyz") == 0.0
    assert similitud("bitcon", "bitcoin") == pytest.approx(1 - 1 / 7)


@pytest.mark.parametrize(("texto", "modelo", "parametros"), [
    ("jarvis presio del bitcon mañana", "bitcoin", {"dias_adelante": 1}),  # ejemplos del backlog
    ("precio del aguacte organico en boston", "aguacate", {"region": "Boston", "tipo": "organic"}),
    ("bit coin manana", "bitcoin", {"dias_adelante": 1}),  # el reconocedor separó una palabra
    ("precio delbitcoin", "bitcoin", {}),  # y aquí juntó dos
    ("riesgo de derame", "acv", {}),
    ("cuanto bale mi caro", "autos", {}),
    ("diagnostico de epatitis", "hepatitis", {}),
    ("estadio de la sirrosis", "cirrosis", {}),
    ("porsentaje de grasa", "grasa_corporal", {}),
    ("presio de la accion de apple", "sp500", {"simbolo": "AAPL"}),
])
def test_comando_con_errores_de_transcripcion(texto, modelo, parametros):
    respuesta = interpretar(texto)
    assert respuesta["reconocido"] is True
    assert (respuesta["modelo"], respuesta["parametros"]) == (modelo, parametros)


@pytest.mark.parametrize("texto", [
    "embolsado",  # contiene "bolsa", pero no como palabra: antes de A-04 se asociaba al S&P 500
    "abre la camara", "precio de la gasolina", "que hora es", "calidad del aire", "cliente nuevo",
    "la bola de futbol", "dame un chur",  # a 1 letra de "bolsa" y "churn": con 0.85 los comandos cortos van exactos
])
def test_frases_que_no_son_comandos(texto):
    assert interpretar(texto)["reconocido"] is False


def test_con_dos_comandos_exactos_gana_el_mas_largo():
    # "bolsa" (S&P 500) y "precio del bitcoin" aparecen tal cual: gana el más largo, que es el más específico
    assert interpretar("precio del bitcoin en la bolsa")["modelo"] == "bitcoin"


def test_con_empate_aproximado_gana_el_comando_mas_largo(monkeypatch):
    from features.asistente_voz import comandos

    monkeypatch.setattr(comandos, "_comandos_normalizados", lambda: [("corto", "abcd"), ("largo", "abcdx")])
    # "abcdy" está a 1 letra de los dos y ambos dan 1 − 1/5 = 0.8: el empate lo gana el más largo
    assert comandos.comando_aproximado("abcdy", umbral=0.5) == ("largo", "abcdx", pytest.approx(0.8))


def test_similitud_igual_al_umbral_se_acepta():
    parecido = similitud("presio del bitcon", "precio del bitcoin")
    assert comando_aproximado("presio del bitcon", umbral=parecido)[1] == "precio del bitcoin"


def test_la_coincidencia_exacta_gana_a_la_aproximada():
    # "precio del aguacate" aparece tal cual; "estado del igado" sería la aproximada de hepatitis
    assert interpretar("precio del aguacate y estado del igado")["modelo"] == "aguacate"


def test_ningun_comando_se_parece_a_uno_de_otro_modelo():
    """Si dos comandos de modelos distintos se parecieran tanto como el umbral, un error pequeño los cambiaría."""
    comandos = [(slug, normalizar(comando)) for slug, modelo in ((m.info["slug"], m) for m in REGISTRO.values())
                for comando in modelo.info["comandos"]]
    for (slug_uno, uno), (slug_otro, otro) in combinations(comandos, 2):
        if slug_uno != slug_otro:
            assert similitud(uno, otro) < UMBRAL_SIMILITUD, (uno, otro)


def test_el_umbral_es_el_que_eligio_el_experimento():
    informe = json.loads(EXPERIMENTO.read_text(encoding="utf-8"))
    assert informe["umbral_elegido"] == UMBRAL_SIMILITUD
    assert informe["resultados"]["validacion"]  # se reporta en validación, no solo en entrenamiento


def test_umbral_por_defecto_en_su_borde():
    # "precio del bitcoin" tiene 18 caracteres: 2 errores dan 0.889 (se acepta) y 3 dan 0.833 (no llega a 0.85)
    assert comando_aproximado("presio del bitcon")[1:] == ("precio del bitcoin", pytest.approx(1 - 2 / 18))
    assert comando_aproximado("presio del bitcn") is None
    assert interpretar("presio del bitcn")["reconocido"] is False


def test_umbral_cambia_la_decision():
    # "bitcon manana" frente a "bitcoin manana": similitud 13/14 ≈ 0.93
    assert comando_aproximado("bitcon manana", umbral=0.92)[1] == "bitcoin manana"
    assert comando_aproximado("bitcon manana", umbral=0.93) is None
    assert interpretar("bitcon manana", umbral=0.93)["reconocido"] is False


def test_simular_errores():
    assert simular_errores("¿Precio del Bitcoin?", 0.0, random.Random(1)) == "precio del bitcoin"
    assert simular_errores("precio del bitcoin", 0.3, random.Random(1)) == simular_errores("precio del bitcoin", 0.3, random.Random(1))
    assert simular_errores("precio del bitcoin", 0.3, random.Random(1)) != "precio del bitcoin"
    for semilla in range(50):  # al borrar letras no quedan espacios dobles ni en los extremos
        con_errores = simular_errores("precio de la accion de apple", 0.5, random.Random(semilla))
        assert con_errores == " ".join(con_errores.split())


def test_acierto_de_intencion():
    pares = [
        ("precio del bitcoin mañana", "presio del bitcon mañana"),  # mismo modelo y parámetros
        ("precio del bitcoin mañana", "presio del bitcon"),  # mismo modelo, perdió "mañana"
        ("precio del bitcoin", "abre la camara"),  # no lo reconoce
        ("abre la camara", "abre la camara"),  # no es comando y no lo inventa: acierto
    ]
    assert acierto_de_intencion(pares) == {"n": 4, "modelo": 0.75, "modelo_y_parametros": 0.5}
    assert acierto_de_intencion([]) == {"n": 0, "modelo": 0.0, "modelo_y_parametros": 0.0}
