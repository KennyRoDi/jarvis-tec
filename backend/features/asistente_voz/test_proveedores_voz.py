"""Proveedores de voz (spec §1.4 y §4, Etapa 2): mock, propio, selección por entorno, límites y /api/voz/info."""
import io
import json
import wave

import pytest

from core import latencia
from features.asistente_voz import proveedores, router


def wav(segundos: float, frecuencia: int = 16000) -> bytes:
    salida = io.BytesIO()
    with wave.open(salida, "wb") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(frecuencia)
        archivo_wav.writeframes(b"\x00\x00" * int(frecuencia * segundos))
    return salida.getvalue()


def enviar(cliente, contenido, tipo="audio/wav"):
    return cliente.post("/api/voz/transcribir", files={"audio": ("a.wav", contenido, tipo)})


@pytest.fixture
def modelo_vacio(monkeypatch, tmp_path):
    monkeypatch.setattr(proveedores, "DIR_MODELO", tmp_path / "ctc")
    return tmp_path / "ctc"


def test_mock_responde_el_ejemplo_y_registra_latencia(cliente, monkeypatch):
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    latencia.reiniciar()
    cuerpo = enviar(cliente, wav(1.25)).json()
    assert cuerpo["texto"] == proveedores.TEXTO_MOCK
    assert cuerpo["confianza"] == proveedores.CONFIANZA_MOCK
    assert (cuerpo["proveedor"], cuerpo["duracion_s"], cuerpo["idioma"]) == ("mock", 1.25, "es-CR")
    assert cuerpo["latencia_ms"] >= 0
    assert [(fila["operacion"], fila["proveedor"], fila["n"]) for fila in latencia.resumen()] == [("voz.transcribir", "mock", 1)]


def test_el_mock_recibe_wav_16k_aunque_llegue_a_otra_frecuencia(cliente, monkeypatch):
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    recibidos = []
    monkeypatch.setattr(proveedores.TranscriptorMock, "transcribir",
                        lambda self, wav_16k, idioma: recibidos.append(wav_16k) or ("", 0.0))
    cuerpo = enviar(cliente, wav(2.0, frecuencia=44100)).json()
    assert cuerpo["duracion_s"] == 2.0
    with wave.open(io.BytesIO(recibidos[0])) as archivo_wav:
        assert (archivo_wav.getframerate(), archivo_wav.getnchannels(), archivo_wav.getsampwidth()) == (16000, 1, 2)
        assert archivo_wav.getnframes() == 32000


def test_duracion_maxima_exacta_pasa_y_mas_es_413(cliente, monkeypatch, assert_error):
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    assert router.MAX_DURACION_S == 15
    assert enviar(cliente, wav(15.0)).status_code == 200
    assert_error(enviar(cliente, wav(15.1)), 413, "ARCHIVO_DEMASIADO_GRANDE")


def test_mas_de_5_mb_es_413(cliente, monkeypatch, assert_error):
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    grande = b"RIFF\x00\x00\x00\x00WAVE" + b"\x00" * (5 * 1024 * 1024)
    assert_error(enviar(cliente, grande), 413, "ARCHIVO_DEMASIADO_GRANDE")


def test_contenido_que_no_es_wav_es_400(cliente, monkeypatch, assert_error):
    monkeypatch.setenv("PROVEEDOR_VOZ", "mock")
    assert_error(enviar(cliente, b"\x1a\x45\xdf\xa3" + b"\x00" * 40, "audio/wav"), 400, "SOLICITUD_INVALIDA")


def test_propio_sin_modelo_es_503(cliente, monkeypatch, assert_error, modelo_vacio):
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    respuesta = enviar(cliente, wav(0.5))
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "no está descargado" in respuesta.json()["error"]["mensaje"]


def test_propio_con_modelo_y_sin_inferencia_es_503_pendiente(cliente, monkeypatch, assert_error, modelo_vacio):
    modelo_vacio.mkdir()
    (modelo_vacio / "modelo.onnx").write_bytes(b"onnx")
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    respuesta = enviar(cliente, wav(0.5))
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "A-05" in respuesta.json()["error"]["mensaje"]


def test_proveedor_invalido_es_500(cliente, monkeypatch, assert_error):
    monkeypatch.setenv("PROVEEDOR_VOZ", "google")
    assert_error(enviar(cliente, wav(0.5)), 500, "ERROR_INTERNO")


@pytest.mark.parametrize("valor, esperado", [(None, "azure"), ("", "azure"), (" MOCK ", "mock"), ("propio", "propio")])
def test_proveedor_activo(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv("PROVEEDOR_VOZ", raising=False)
    else:
        monkeypatch.setenv("PROVEEDOR_VOZ", valor)
    assert proveedores.proveedor_activo() == esperado
    assert proveedores.obtener().nombre == esperado


def test_info_sin_modelo(cliente, monkeypatch, modelo_vacio):
    monkeypatch.delenv("PROVEEDOR_VOZ", raising=False)
    assert cliente.get("/api/voz/info").json() == {
        "proveedor": "azure", "proveedores": ["azure", "propio", "mock"],
        "modelo": {"nombre": None, "disponible": False, "wer_val": None, "cer_val": None},
        "max_duracion_s": 15,
    }


def test_info_lee_las_metricas_del_modelo(cliente, monkeypatch, modelo_vacio):
    modelo_vacio.mkdir()
    (modelo_vacio / "metricas.json").write_text(json.dumps({"nombre": "xlsr_ctc", "wer_val": 0.31, "cer_val": 0.12}))
    (modelo_vacio / "modelo.onnx").write_bytes(b"onnx")
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    cuerpo = cliente.get("/api/voz/info").json()
    assert cuerpo["proveedor"] == "propio"
    assert cuerpo["modelo"] == {"nombre": "xlsr_ctc", "disponible": True, "wer_val": 0.31, "cer_val": 0.12}
