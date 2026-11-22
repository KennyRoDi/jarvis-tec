"""Pruebas del asistente de voz (specs/api_rest_spec.md §4 y SPEC.md de esta carpeta)."""
import io
import os
import subprocess
import wave
from datetime import date
from pathlib import Path

import httpx
import imageio_ffmpeg
import pytest

from features.asistente_voz import speech
from features.asistente_voz.comandos import APERTURAS, dias_en_texto, fecha_en_texto, normalizar

MUESTRA = Path(__file__).parent / "muestras" / "comando_bitcoin.wav"
HAY_CLAVES = bool(os.getenv("AZURE_SPEECH_KEY") and os.getenv("AZURE_SPEECH_REGION"))


def wav_16k(segundos: float = 0.5, frecuencia: int = 16000, canales: int = 1) -> bytes:
    """WAV PCM de 16 bits en silencio."""
    salida = io.BytesIO()
    with wave.open(salida, "wb") as archivo_wav:
        archivo_wav.setnchannels(canales)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(frecuencia)
        archivo_wav.writeframes(b"\x00\x00" * canales * int(frecuencia * segundos))
    return salida.getvalue()


@pytest.mark.parametrize("texto, esperado", [
    ("JarvisTEC precio del bitcoin para mañana", "bitcoin"),
    ("Jarvis, ¿cuánto vale mi carro?", "autos"),
    ("cuál es la calidad del vino", "vino"),
])
def test_comando_reconocido(cliente, texto, esperado):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": texto}).json()
    assert cuerpo["reconocido"] is True
    assert cuerpo["modelo"] == esperado


def test_comando_bitcoin_manana_con_parametros(cliente):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": "JarvisTEC precio del bitcoin para mañana"}).json()
    assert cuerpo["modelo"] == "bitcoin"
    assert cuerpo["parametros"] == {"dias_adelante": 1}


@pytest.mark.parametrize("texto, dias", [
    ("precio del bitcoin para mañana", 1),
    ("precio del bitcoin pasado mañana", 2),
    ("precio del bitcoin en 5 días", 5),
    ("precio del bitcoin en tres días", 3),
    ("precio del bitcoin dentro de un día", 1),
])
def test_comando_dias_adelante(cliente, texto, dias):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": texto}).json()
    assert cuerpo["parametros"] == {"dias_adelante": dias}


def test_dias_en_texto_sin_fecha():
    assert dias_en_texto(normalizar("precio del bitcoin")) is None
    # "pasado mañana" no debe leerse como "mañana"
    assert dias_en_texto(normalizar("pasado mañana")) == 2


@pytest.mark.parametrize("texto, parametros", [
    ("precio de la acción de Microsoft en 2 días", {"dias_adelante": 2, "simbolo": "MSFT"}),
    ("cómo va la bolsa para Amazon mañana", {"dias_adelante": 1, "simbolo": "AMZN"}),
    ("sp500 googl", {"simbolo": "GOOGL"}),
    ("precio de la acción de apple", {"simbolo": "AAPL"}),
])
def test_comando_sp500_simbolo(cliente, texto, parametros):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": texto}).json()
    assert cuerpo["modelo"] == "sp500"
    assert cuerpo["parametros"] == parametros


def test_comando_sin_parametros_en_modelos_de_formulario(cliente):
    # El vino no tiene `dias_adelante` ni alias: "mañana" no se convierte en un parámetro inventado.
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": "calidad del vino para mañana"}).json()
    assert cuerpo["modelo"] == "vino"
    assert cuerpo["parametros"] == {}


def test_comando_no_toma_la_conjuncion_y_como_valor(cliente):
    # Cirrosis tiene campos Y/N: la "y" del texto no debe llenar ninguno.
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": "etapa de cirrosis y ascitis"}).json()
    assert cuerpo["modelo"] == "cirrosis"
    assert cuerpo["parametros"] == {}


@pytest.mark.parametrize("texto, parametros", [
    ("JarvisTEC, precio del aguacate en Boston", {"region": "Boston"}),
    ("precio del aguacate orgánico en Nueva York el 15 de marzo de 2018",
     {"region": "NewYork", "tipo": "organic", "fecha": "2018-03-15"}),
    ("cuánto cuesta el aguacate convencional en Los Ángeles en junio del 2017",
     {"region": "LosAngeles", "tipo": "conventional", "fecha": "2017-06-15"}),
    ("precio del aguacate en todo el país", {"region": "TotalUS"}),
    ("precio del aguacate en Dallas", {"region": "DallasFtWorth"}),
    # El alias más largo gana: "oeste de texas" y no "oeste" (West).
    ("precio del aguacate en el oeste de Texas", {"region": "WestTexNewMexico"}),
    ("precio del aguacate en el oeste", {"region": "West"}),
])
def test_comando_aguacate_region_tipo_y_fecha(cliente, texto, parametros):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": texto}).json()
    assert cuerpo["modelo"] == "aguacate"
    assert cuerpo["parametros"] == parametros
    # Lo que se extrae es una entrada válida del modelo.
    assert cliente.post("/api/modelos/aguacate/predecir", json=cuerpo["parametros"]).status_code == 200


@pytest.mark.parametrize("texto, esperada", [
    ("el 15 de marzo de 2018", date(2018, 3, 15)),
    ("el primero de setiembre del 2016", date(2016, 9, 1)),
    ("el 3 de mayo", date(2026, 5, 3)),
    ("en febrero de 2017", date(2017, 2, 15)),
    ("en diciembre", date(2026, 12, 15)),
    ("hoy", date(2026, 10, 15)),
    ("manana", date(2026, 10, 16)),
    ("pasado manana", date(2026, 10, 17)),
    ("en 10 dias", date(2026, 10, 25)),
    ("el 31 de febrero", None),
    ("sin fecha", None),
])
def test_fecha_en_texto(texto, esperada):
    assert fecha_en_texto(normalizar(texto), date(2026, 10, 15)) == esperada


def test_comando_vino_tinto_o_blanco(cliente):
    for texto, tipo in (("calidad del vino tinto", "red"), ("clasificar vino blanco", "white")):
        assert cliente.post("/api/asistente/comando", json={"texto": texto}).json()["parametros"] == {"tipo": tipo}


def test_los_alias_de_voz_apuntan_a_valores_del_enum():
    # valor_enum descarta en silencio un alias cuyo valor no está en el enum: un error de tipeo no debe pasar inadvertido.
    from features.modelo_03_vino import router as vino
    from features.modelo_09_aguacate import router as aguacate
    assert set(aguacate.ALIAS_REGIONES.values()) <= set(aguacate.REGIONES)
    assert set(aguacate.ALIAS_TIPOS.values()) == {"conventional", "organic"}
    assert set(vino.ALIAS_TIPOS.values()) == {"red", "white"}


def test_comando_no_reconocido(cliente):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": "Jarvis cuéntame un chiste"}).json()
    assert cuerpo["reconocido"] is False
    assert cuerpo["modelo"] is None
    assert cuerpo["parametros"] == {}


def test_comando_devuelve_la_emocion_recibida(cliente):
    cuerpo = cliente.post("/api/asistente/comando", json={"texto": "precio del bitcoin", "emocion": "tristeza"}).json()
    assert cuerpo["emocion"] == "tristeza"


def test_tono_cambia_con_la_emocion(cliente):
    def respuesta(emocion):
        cuerpo = {"texto": "JarvisTEC precio del bitcoin para mañana", "emocion": emocion}
        return cliente.post("/api/asistente/comando", json=cuerpo).json()["respuesta_texto"]

    triste, feliz, neutral = respuesta("tristeza"), respuesta("felicidad"), respuesta(None)
    assert len({triste, feliz, neutral}) == 3
    assert triste.startswith(APERTURAS["tristeza"])
    assert feliz.startswith(APERTURAS["felicidad"])
    assert neutral == "Consultando el modelo: Predicción del precio del Bitcoin."
    # Determinista: la misma emoción da siempre la misma respuesta
    assert respuesta("tristeza") == triste


def test_tono_tabla_completa():
    emociones = ("felicidad", "tristeza", "enojo", "sorpresa", "miedo", "desprecio", "disgusto", "neutral")
    assert set(APERTURAS) == set(emociones)
    assert APERTURAS["neutral"] == ""
    assert len({APERTURAS[emocion] for emocion in emociones}) == len(emociones)


def test_comando_rechaza_emocion_desconocida(cliente, assert_error):
    respuesta = cliente.post("/api/asistente/comando", json={"texto": "precio del bitcoin", "emocion": "aburrido"})
    assert_error(respuesta, 422, "VALIDACION")


def test_transcribir_rechaza_formato(cliente, assert_error):
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.txt", b"hola", "text/plain")})
    assert_error(respuesta, 415, "TIPO_NO_SOPORTADO")


def test_transcribir_rechaza_audio_vacio(cliente, assert_error):
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.webm", b"", "audio/webm")})
    assert_error(respuesta, 400, "SOLICITUD_INVALIDA")


def test_transcribir_sin_credenciales_responde_501(cliente, assert_error, monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", wav_16k(), "audio/wav")})
    assert_error(respuesta, 501, "NO_IMPLEMENTADO")


@pytest.mark.skipif(not HAY_CLAVES, reason="Sin AZURE_SPEECH_KEY/AZURE_SPEECH_REGION en backend/.env")
def test_transcribir_audio_real(cliente):
    """Integración con Azure: audio de muestra en español (voz sintética es-CR)."""
    with MUESTRA.open("rb") as audio:
        respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("comando.wav", audio, "audio/wav")})
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert "bitcoin" in normalizar(cuerpo["texto"])
    assert "manana" in normalizar(cuerpo["texto"])
    assert 0 < cuerpo["confianza"] <= 1
    assert cuerpo["idioma"] == "es-CR"


@pytest.fixture
def azure(monkeypatch):
    """Sustituye la red por un transporte simulado; devuelve la lista de solicitudes y permite fijar la respuesta."""
    monkeypatch.setenv("AZURE_SPEECH_KEY", "clave-de-prueba")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralus")
    estado = {"respuesta": httpx.Response(200, json={}), "solicitudes": []}

    def manejar(solicitud):
        estado["solicitudes"].append(solicitud)
        respuesta = estado["respuesta"]
        if isinstance(respuesta, Exception):
            raise respuesta
        return respuesta

    monkeypatch.setattr(speech, "cliente_http", lambda: httpx.Client(transport=httpx.MockTransport(manejar)))
    return estado


def test_transcribir_simulado_exito(cliente, azure):
    azure["respuesta"] = httpx.Response(200, json={
        "RecognitionStatus": "Success", "DisplayText": "Precio del bitcoin.",
        "NBest": [{"Confidence": 0.9312, "Display": "Precio del bitcoin."}],
    })
    audio = wav_16k()
    cuerpo = cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", audio, "audio/wav")}, data={"idioma": "es-MX"}).json()
    latencia_ms = cuerpo.pop("latencia_ms")
    assert isinstance(latencia_ms, float) and latencia_ms >= 0
    assert cuerpo == {"texto": "Precio del bitcoin.", "confianza": 0.9312, "idioma": "es-MX",
                      "proveedor": "azure", "duracion_s": 0.5}

    solicitud = azure["solicitudes"][0]
    assert solicitud.url.host == "centralus.stt.speech.microsoft.com"
    assert solicitud.url.params["language"] == "es-MX"
    assert solicitud.url.params["format"] == "detailed"
    assert solicitud.headers["Ocp-Apim-Subscription-Key"] == "clave-de-prueba"
    assert solicitud.headers["Content-Type"] == speech.TIPO_WAV
    assert solicitud.content == audio  # el WAV de 16 kHz mono se envía sin convertir


def test_transcribir_simulado_nomatch(cliente, azure):
    azure["respuesta"] = httpx.Response(200, json={"RecognitionStatus": "NoMatch"})
    cuerpo = cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", wav_16k(), "audio/wav")}).json()
    assert {clave: cuerpo[clave] for clave in ("texto", "confianza", "idioma", "proveedor")} == {
        "texto": "", "confianza": 0.0, "idioma": "es-CR", "proveedor": "azure"}


def test_transcribir_simulado_401_es_502(cliente, azure, assert_error):
    azure["respuesta"] = httpx.Response(401, json={"error": "clave inválida"})
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", wav_16k(), "audio/wav")})
    assert_error(respuesta, 502, "SERVICIO_EXTERNO")
    assert respuesta.json()["error"]["detalle"]["status"] == 401


def test_transcribir_simulado_timeout_es_502(cliente, azure, assert_error):
    azure["respuesta"] = httpx.ReadTimeout("sin respuesta")
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", wav_16k(), "audio/wav")})
    assert_error(respuesta, 502, "SERVICIO_EXTERNO")


def test_transcribir_simulado_convierte_webm(cliente, azure):
    azure["respuesta"] = httpx.Response(200, json={"RecognitionStatus": "NoMatch"})
    webm = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"],
        input=wav_16k(frecuencia=48000), capture_output=True, check=True,
    ).stdout
    assert cliente.post("/api/voz/transcribir", files={"audio": ("a.webm", webm, "audio/webm")}).status_code == 200

    enviado = azure["solicitudes"][0]
    assert enviado.headers["Content-Type"] == speech.TIPO_WAV
    assert speech.es_wav_16k_mono(enviado.content)


def test_transcribir_simulado_convierte_wav_de_otra_frecuencia(cliente, azure):
    azure["respuesta"] = httpx.Response(200, json={"RecognitionStatus": "NoMatch"})
    estereo_44k = wav_16k(frecuencia=44100, canales=2)
    cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", estereo_44k, "audio/wav")})
    enviado = azure["solicitudes"][0].content
    assert enviado != estereo_44k
    assert speech.es_wav_16k_mono(enviado)


def test_transcribir_audio_ilegible_es_400(cliente, azure, assert_error):
    respuesta = cliente.post("/api/voz/transcribir", files={"audio": ("a.webm", b"no es audio", "audio/webm")})
    assert_error(respuesta, 400, "SOLICITUD_INVALIDA")
    assert azure["solicitudes"] == []
