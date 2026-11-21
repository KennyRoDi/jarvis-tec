"""Pruebas de visión facial (specs/api_rest_spec.md §5 y SPEC.md de esta carpeta)."""
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors
from PIL import Image

from features.vision_facial import azure_face, gemini
from features.vision_facial.emociones import EMOCIONES, dominante, normalizar

MUESTRAS = Path(__file__).parent / "muestras"
HAY_GEMINI = bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODELO"))
HAY_AZURE = azure_face.configurado(os.getenv("AZURE_FACE_ENDPOINT", "")) and azure_face.configurado(os.getenv("AZURE_FACE_KEY", ""))
# Rostro de muestras/rostro.jpg (512×600), medido a mano para las pruebas que no pasan por Azure
ROSTRO_MUESTRA = {"x": 140, "y": 120, "ancho": 230, "alto": 260}


def jpeg(ancho=640, alto=480) -> bytes:
    salida = io.BytesIO()
    Image.new("RGB", (ancho, alto), (90, 120, 150)).save(salida, format="JPEG")
    return salida.getvalue()


def enviar(cliente, contenido=None, tipo="image/jpeg"):
    return cliente.post("/api/vision/emocion", files={"imagen": ("frame.jpg", contenido or jpeg(), tipo)})


# ---------------------------------------------------------------- contrato

def test_emocion_rechaza_formato(cliente, assert_error):
    respuesta = cliente.post("/api/vision/emocion", files={"imagen": ("a.gif", b"GIF89a", "image/gif")})
    assert_error(respuesta, 415, "TIPO_NO_SOPORTADO")


def test_emocion_rechaza_imagen_vacia(cliente, assert_error):
    respuesta = cliente.post("/api/vision/emocion", files={"imagen": ("a.jpg", b"", "image/jpeg")})
    assert_error(respuesta, 400, "SOLICITUD_INVALIDA")


@pytest.mark.parametrize("variable", ["AZURE_FACE_ENDPOINT", "AZURE_FACE_KEY", "GEMINI_API_KEY", "GEMINI_MODELO"])
def test_sin_credenciales_responde_501(cliente, assert_error, monkeypatch, variable):
    for nombre, valor in [("AZURE_FACE_ENDPOINT", "https://x.cognitiveservices.azure.com/"), ("AZURE_FACE_KEY", "k"),
                          ("GEMINI_API_KEY", "k"), ("GEMINI_MODELO", "gemini-prueba")]:
        monkeypatch.setenv(nombre, valor)
    monkeypatch.delenv(variable)
    assert_error(enviar(cliente), 501, "NO_IMPLEMENTADO")


def test_endpoint_con_marcador_cuenta_como_no_configurado(cliente, assert_error, monkeypatch):
    monkeypatch.setenv("AZURE_FACE_ENDPOINT", "https://<recurso>.cognitiveservices.azure.com/")
    monkeypatch.setenv("AZURE_FACE_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODELO", "gemini-prueba")
    assert_error(enviar(cliente), 501, "NO_IMPLEMENTADO")


# ---------------------------------------------------------------- normalización y recorte

def test_normalizar_recorta_completa_y_neutraliza():
    assert normalizar({"felicidad": 1.7, "tristeza": -0.2, "enojo": "x"}) == {
        "felicidad": 1.0, "tristeza": 0.0, "enojo": 0.0, "sorpresa": 0.0,
        "miedo": 0.0, "desprecio": 0.0, "disgusto": 0.0, "neutral": 0.0,
    }
    for vacio in ({}, None, [], {"felicidad": 0, "neutral": 0}, {"felicidad": float("nan")}):
        assert normalizar(vacio) == {emocion: (1.0 if emocion == "neutral" else 0.0) for emocion in EMOCIONES}


def test_dominante_es_el_maximo():
    puntajes = normalizar({"felicidad": 0.2, "sorpresa": 0.6, "neutral": 0.3})
    assert dominante(puntajes) == "sorpresa"


def test_recorte_con_margen_y_dentro_de_la_imagen():
    imagen = Image.new("RGB", (200, 100))
    centro = Image.open(io.BytesIO(gemini.recortar(imagen, {"x": 50, "y": 20, "ancho": 40, "alto": 40})))
    assert centro.size == (52, 52)  # 40 + 15 % de cada lado
    borde = Image.open(io.BytesIO(gemini.recortar(imagen, {"x": 0, "y": 0, "ancho": 40, "alto": 40})))
    assert borde.size == (46, 46)  # sin salirse por la izquierda ni por arriba


# ---------------------------------------------------------------- Azure y Gemini simulados

class GeminiSimulado:
    """Sustituye al Client de google-genai: registra las solicitudes y devuelve `respuesta` (o la lanza)."""

    def __init__(self):
        self.respuesta = []
        self.solicitudes = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.solicitudes.append({"model": model, "contents": contents, "config": config})
        if isinstance(self.respuesta, Exception):
            raise self.respuesta
        return SimpleNamespace(text=self.respuesta if isinstance(self.respuesta, str) else json.dumps(self.respuesta))


@pytest.fixture
def servicios(monkeypatch):
    monkeypatch.setenv("AZURE_FACE_ENDPOINT", "https://prueba.cognitiveservices.azure.com/")
    monkeypatch.setenv("AZURE_FACE_KEY", "clave-face")
    monkeypatch.setenv("GEMINI_API_KEY", "clave-gemini")
    monkeypatch.setenv("GEMINI_MODELO", "gemini-prueba")
    estado = SimpleNamespace(rostros=[], gemini=GeminiSimulado())
    monkeypatch.setattr(azure_face, "detectar_rostros", lambda contenido: estado.rostros)
    monkeypatch.setattr(gemini, "cliente_gemini", lambda clave: estado.gemini)
    return estado


def test_un_rostro(cliente, servicios):
    servicios.rostros = [{"x": 100, "y": 80, "ancho": 160, "alto": 160}]
    servicios.gemini.respuesta = [{"felicidad": 0.91, "tristeza": 0.01, "enojo": 0, "sorpresa": 0.05,
                                   "miedo": 0, "desprecio": 0, "disgusto": 0, "neutral": 0.03}]
    cuerpo = enviar(cliente).json()
    assert cuerpo["cantidad"] == 1
    rostro = cuerpo["rostros"][0]
    assert rostro["rectangulo"] == {"x": 100, "y": 80, "ancho": 160, "alto": 160}
    assert rostro["emocion_dominante"] == "felicidad"
    assert list(rostro["puntajes"]) == list(EMOCIONES)
    assert rostro["puntajes"]["felicidad"] == 0.91

    solicitud = servicios.gemini.solicitudes[0]
    assert solicitud["model"] == "gemini-prueba"
    assert solicitud["config"].temperature == 0
    assert solicitud["config"].response_mime_type == "application/json"
    assert set(solicitud["config"].response_schema.items.required) == set(EMOCIONES)
    recortes = solicitud["contents"][1:]
    assert len(recortes) == 1
    # Solo el recorte del rostro (160 + 15 % por lado = 208 px), no el frame de 640×480
    assert Image.open(io.BytesIO(recortes[0].inline_data.data)).size == (208, 208)


def test_cero_rostros_no_llama_a_gemini(cliente, servicios):
    servicios.rostros = []
    cuerpo = enviar(cliente).json()
    assert (cuerpo["cantidad"], cuerpo["rostros"], cuerpo["proveedor"]) == (0, [], "azure_gemini")
    assert servicios.gemini.solicitudes == []


def test_cuatro_rostros_una_sola_solicitud_de_tres(cliente, servicios):
    servicios.rostros = [{"x": izquierda, "y": 50, "ancho": 60, "alto": 60} for izquierda in (10, 150, 300, 450)]
    servicios.gemini.respuesta = [{"tristeza": 0.8}, {"enojo": 0.7}, {"sorpresa": 0.9}]
    cuerpo = enviar(cliente).json()
    assert cuerpo["cantidad"] == 4
    assert [rostro["emocion_dominante"] for rostro in cuerpo["rostros"]] == ["tristeza", "enojo", "sorpresa", "neutral"]
    assert cuerpo["rostros"][3]["puntajes"]["neutral"] == 1.0
    assert len(servicios.gemini.solicitudes) == 1
    assert len(servicios.gemini.solicitudes[0]["contents"]) == 1 + 3


def test_respuesta_incompleta_o_fuera_de_rango(cliente, servicios):
    servicios.rostros = [{"x": izquierda, "y": 50, "ancho": 60, "alto": 60} for izquierda in (10, 200)]
    servicios.gemini.respuesta = [{"felicidad": 3, "miedo": -1}]  # falta el segundo rostro y faltan claves
    rostros = enviar(cliente).json()["rostros"]
    assert rostros[0]["puntajes"]["felicidad"] == 1.0
    assert rostros[0]["puntajes"]["miedo"] == 0.0
    assert rostros[0]["puntajes"]["neutral"] == 0.0
    assert rostros[1]["emocion_dominante"] == "neutral"
    assert rostros[1]["puntajes"]["neutral"] == 1.0
    # El primero sí lo clasificó Gemini; el segundo no (falta en la respuesta): no debe tomarse como observado
    assert [rostro["clasificado"] for rostro in rostros] == [True, False]


def test_del_cuarto_rostro_en_adelante_no_se_clasifica(cliente, servicios):
    servicios.rostros = [{"x": izquierda, "y": 50, "ancho": 60, "alto": 60} for izquierda in (10, 100, 200, 300)]
    servicios.gemini.respuesta = [{"tristeza": 0.9}] * 3
    rostros = enviar(cliente).json()["rostros"]
    assert [rostro["clasificado"] for rostro in rostros] == [True, True, True, False]
    assert [rostro["emocion_dominante"] for rostro in rostros] == ["tristeza"] * 3 + ["neutral"]


def test_respuesta_ilegible_es_502(cliente, servicios, assert_error):
    servicios.rostros = [ROSTRO_MUESTRA]
    servicios.gemini.respuesta = "no es json"
    assert_error(enviar(cliente), 502, "SERVICIO_EXTERNO")


def test_429_de_gemini_es_502_cuota(cliente, servicios, assert_error):
    servicios.rostros = [{"x": 100, "y": 80, "ancho": 160, "alto": 160}]
    servicios.gemini.respuesta = errors.ClientError(429, {"error": {"code": 429, "message": "Quota", "status": "RESOURCE_EXHAUSTED"}})
    respuesta = enviar(cliente)
    assert_error(respuesta, 502, "SERVICIO_EXTERNO")
    error = respuesta.json()["error"]
    assert error["mensaje"] == "Límite gratuito de Gemini alcanzado"
    assert error["detalle"]["motivo"] == "cuota"


def test_otro_error_de_gemini_es_502_sin_motivo_cuota(cliente, servicios, assert_error):
    servicios.rostros = [{"x": 100, "y": 80, "ancho": 160, "alto": 160}]
    servicios.gemini.respuesta = errors.ServerError(503, {"error": {"code": 503, "message": "Sobrecargado", "status": "UNAVAILABLE"}})
    respuesta = enviar(cliente)
    assert_error(respuesta, 502, "SERVICIO_EXTERNO")
    assert "motivo" not in respuesta.json()["error"]["detalle"]


def test_error_de_azure_es_502(cliente, assert_error, monkeypatch):
    class Falla(Exception):
        response = SimpleNamespace(status_code=401)

    monkeypatch.setenv("AZURE_FACE_ENDPOINT", "https://prueba.cognitiveservices.azure.com/")
    monkeypatch.setenv("AZURE_FACE_KEY", "clave-face")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODELO", "gemini-prueba")

    def detectar(*args, **kwargs):
        raise Falla("401")

    cliente_face = SimpleNamespace(face=SimpleNamespace(detect_with_stream=detectar))
    monkeypatch.setattr(azure_face, "_cliente_face", lambda: cliente_face)
    respuesta = enviar(cliente)
    assert_error(respuesta, 502, "SERVICIO_EXTERNO")
    assert respuesta.json()["error"]["detalle"] == {"proveedor": "azure_face", "status": 401}


def test_azure_ordena_de_izquierda_a_derecha_y_sin_atributos(monkeypatch):
    llamada = {}

    def cara(izquierda):
        return SimpleNamespace(face_rectangle=SimpleNamespace(left=izquierda, top=5, width=30, height=40))

    def detectar(imagen, **opciones):
        llamada.update(opciones)
        return [cara(300), cara(20), cara(150)]

    monkeypatch.setattr(azure_face, "_cliente_face", lambda: SimpleNamespace(face=SimpleNamespace(detect_with_stream=detectar)))
    assert [rostro["x"] for rostro in azure_face.detectar_rostros(b"jpg")] == [20, 150, 300]
    assert llamada["return_face_id"] is False
    assert llamada["return_face_attributes"] is None
    assert llamada["detection_model"] == "detection_03"


# ---------------------------------------------------------------- integración real

@pytest.mark.skipif(not HAY_GEMINI, reason="Sin GEMINI_API_KEY/GEMINI_MODELO en backend/.env")
def test_gemini_real_con_recorte_de_muestra():
    contenido = (MUESTRAS / "rostro.jpg").read_bytes()
    puntajes = gemini.puntajes_de_rostros(contenido, [ROSTRO_MUESTRA])[0]
    assert list(puntajes) == list(EMOCIONES)
    assert all(0 <= puntaje <= 1 for puntaje in puntajes.values())
    assert any(puntajes.values())


@pytest.mark.skipif(not (HAY_GEMINI and HAY_AZURE), reason="Sin credenciales de Azure Face y Gemini en backend/.env")
def test_emocion_real_con_rostro(cliente):
    cuerpo = enviar(cliente, (MUESTRAS / "rostro.jpg").read_bytes()).json()
    assert cuerpo["cantidad"] >= 1
    rostro = cuerpo["rostros"][0]
    assert list(rostro["puntajes"]) == list(EMOCIONES)
    assert rostro["emocion_dominante"] in EMOCIONES


@pytest.mark.skipif(not (HAY_GEMINI and HAY_AZURE), reason="Sin credenciales de Azure Face y Gemini en backend/.env")
def test_emocion_real_sin_rostro(cliente):
    assert enviar(cliente, (MUESTRAS / "sin_rostro.jpg").read_bytes()).json() == {"cantidad": 0, "rostros": []}
