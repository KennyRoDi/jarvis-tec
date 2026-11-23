"""Proveedores de voz (spec §1.4 y §4, Etapa 2): mock, propio, selección por entorno, límites y /api/voz/info."""
import io
import json
import wave

import numpy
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


VOCABULARIO = ["_", " ", *"abcdefghijklmnopqrstuvwxyz"]


def log_probs_de(indices: list[int], seguridad: float = 0.9) -> numpy.ndarray:
    """Salida del modelo en la que cada cuadro elige `indices[i]` con probabilidad `seguridad`."""
    resto = (1 - seguridad) / (len(VOCABULARIO) - 1)
    probabilidades = numpy.full((len(indices), len(VOCABULARIO)), resto)
    probabilidades[numpy.arange(len(indices)), indices] = seguridad
    return numpy.log(probabilidades).astype(numpy.float32)


def wav_con_onda(onda: numpy.ndarray) -> bytes:
    salida = io.BytesIO()
    with wave.open(salida, "wb") as archivo_wav:
        archivo_wav.setnchannels(1)
        archivo_wav.setsampwidth(2)
        archivo_wav.setframerate(16000)
        archivo_wav.writeframes((onda * 32768).astype(numpy.int16).tobytes())
    return salida.getvalue()


class SesionFalsa:
    """Sustituye a `onnxruntime.InferenceSession`: guarda lo que recibe y devuelve una salida fija."""

    def __init__(self, ruta, providers):
        self.ruta, self.providers, self.recibido = ruta, providers, []

    def run(self, salidas, entradas):
        self.recibido.append(entradas["onda"])
        indices = [0, 11, 11, 0, 1, 1, 2, 0]  # "j" (11), espacio, "a" → "j a"
        return [log_probs_de(indices)[None, :, :]]


@pytest.fixture
def modelo_falso(monkeypatch, modelo_vacio):
    import onnxruntime

    modelo_vacio.mkdir()
    (modelo_vacio / "modelo.onnx").write_bytes(b"onnx")
    (modelo_vacio / "vocabulario.json").write_text(json.dumps(VOCABULARIO))
    (modelo_vacio / "featurizador.json").write_text(json.dumps({"tipo": "onda", "frecuencia": 16000}))
    monkeypatch.setattr(onnxruntime, "InferenceSession", SesionFalsa)
    monkeypatch.setattr(proveedores, "_MODELOS", {})
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    return modelo_vacio


def test_decodificar_junta_repetidas_quita_blanks_y_promedia_solo_los_simbolos():
    # "jj_ a_aa" con un cuadro de "a" menos seguro: "j aa" (el blank separa las dos "a") y la confianza no cuenta los blanks.
    indices = [11, 11, 0, 1, 2, 0, 2, 2]
    log_probs = log_probs_de(indices, seguridad=0.9)
    log_probs[4] = log_probs_de([2], seguridad=0.6)[0]
    texto, confianza = proveedores.decodificar(log_probs, VOCABULARIO)
    assert texto == "j aa"
    assert confianza == pytest.approx((0.9 * 5 + 0.6) / 6, abs=1e-4)


def test_decodificar_quita_espacios_de_los_bordes_y_dobles():
    assert proveedores.decodificar(log_probs_de([1, 11, 1, 0, 1, 2, 1]), VOCABULARIO)[0] == "j a"


@pytest.mark.parametrize("indices", [[0, 0, 0], [0, 1, 1, 0]])
def test_decodificar_sin_letras_es_no_entendido(indices):
    assert proveedores.decodificar(log_probs_de(indices), VOCABULARIO) == ("", 0.0)


def test_leer_onda_y_normalizar_como_al_entrenar():
    onda = numpy.array([0.0, 0.5, -0.25, 0.25], dtype=numpy.float32)
    leida = proveedores.leer_onda(wav_con_onda(onda))
    assert leida.dtype == numpy.float32
    assert leida.tolist() == [0.0, 0.5, -0.25, 0.25]
    normalizada = proveedores.normalizar_onda(leida)
    assert normalizada.dtype == numpy.float32
    assert normalizada.mean() == pytest.approx(0, abs=1e-6)
    assert normalizada.std() == pytest.approx(1, abs=1e-5)


def test_propio_transcribe_con_el_onnx(cliente, modelo_falso):
    generador = numpy.random.default_rng(0)
    cuerpo = enviar(cliente, wav_con_onda(0.1 * generador.standard_normal(8000).astype(numpy.float32))).json()
    assert (cuerpo["texto"], cuerpo["proveedor"], cuerpo["duracion_s"]) == ("j a", "propio", 0.5)
    assert cuerpo["confianza"] == pytest.approx(0.9, abs=1e-4)
    sesion = proveedores._MODELOS[modelo_falso].sesion
    assert (sesion.ruta, sesion.providers) == (str(modelo_falso / "modelo.onnx"), ["CPUExecutionProvider"])
    (entrada,) = sesion.recibido
    assert entrada.shape == (1, 8000) and entrada.dtype == numpy.float32
    assert entrada.mean() == pytest.approx(0, abs=1e-5) and entrada.std() == pytest.approx(1, abs=1e-3)


def test_propio_carga_el_modelo_una_sola_vez(cliente, modelo_falso):
    enviar(cliente, wav(0.5))
    primero = proveedores._MODELOS[modelo_falso]
    enviar(cliente, wav(0.5))
    assert proveedores._MODELOS[modelo_falso] is primero
    assert len(primero.sesion.recibido) == 2


def test_propio_con_audio_mas_corto_que_la_primera_convolucion_no_llama_al_modelo(cliente, modelo_falso):
    assert proveedores.MIN_MUESTRAS == 400
    cuerpo = enviar(cliente, wav(399 / 16000)).json()
    assert (cuerpo["texto"], cuerpo["confianza"]) == ("", 0)
    assert proveedores._MODELOS[modelo_falso].sesion.recibido == []
    assert enviar(cliente, wav(400 / 16000)).json()["texto"] == "j a"


def test_propio_con_modelo_danado_es_503(cliente, monkeypatch, assert_error, modelo_vacio):
    modelo_vacio.mkdir()
    (modelo_vacio / "modelo.onnx").write_bytes(b"no es un onnx")
    (modelo_vacio / "vocabulario.json").write_text(json.dumps(VOCABULARIO))
    (modelo_vacio / "featurizador.json").write_text(json.dumps({"tipo": "onda", "frecuencia": 16000}))
    monkeypatch.setattr(proveedores, "_MODELOS", {})
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    respuesta = enviar(cliente, wav(0.5))
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "dañado" in respuesta.json()["error"]["mensaje"]


def test_propio_sin_vocabulario_es_503(cliente, assert_error, modelo_falso):
    (modelo_falso / "vocabulario.json").unlink()
    assert_error(enviar(cliente, wav(0.5)), 503, "MODELO_NO_ENTRENADO")


def test_propio_con_featurizador_mel_es_503(cliente, assert_error, modelo_falso):
    (modelo_falso / "featurizador.json").write_text(json.dumps({"tipo": "mel", "frecuencia": 16000}))
    respuesta = enviar(cliente, wav(0.5))
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "featurizador" in respuesta.json()["error"]["mensaje"]


@pytest.mark.skipif(not proveedores.modelo_disponible(), reason="sin el modelo de voz propio descargado")
def test_modelo_real_transcribe_la_muestra(cliente, monkeypatch):
    """Con el modelo de A-03 descargado transcribe de verdad. La muestra es una voz sintética, distinta de la única con
    que se entrenó: sale "sar bte deseprecio del bitcoin paramanana" y A-04 no la reconoce como comando (lo que se dijo
    fue "jarvis tec precio del bitcoin para mañana"). Es la limitación de un solo hablante, documentada en el SPEC."""
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    contenido = (proveedores.Path(router.__file__).parent / "muestras" / "comando_bitcoin.wav").read_bytes()
    cuerpo = enviar(cliente, contenido).json()
    assert cuerpo["proveedor"] == "propio"
    assert "precio del bitcoin" in cuerpo["texto"]
    assert 0 < cuerpo["confianza"] <= 1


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


@pytest.mark.parametrize("proveedor", ["azure", "mock", "google"])
def test_precargar_no_hace_nada_si_el_proveedor_no_es_propio(monkeypatch, modelo_falso, proveedor):
    monkeypatch.setenv("PROVEEDOR_VOZ", proveedor)
    assert proveedores.precargar() is None
    assert proveedores._MODELOS == {}


def test_precargar_no_hace_nada_sin_modelo(monkeypatch, modelo_vacio):
    monkeypatch.setenv("PROVEEDOR_VOZ", "propio")
    assert proveedores.precargar() is None


def test_precargar_carga_el_modelo_en_un_hilo(modelo_falso):
    hilo = proveedores.precargar()
    hilo.join(5)
    assert hilo.daemon and not hilo.is_alive()
    assert modelo_falso in proveedores._MODELOS


def test_precargar_con_modelo_danado_no_rompe_y_la_peticion_da_503(cliente, assert_error, modelo_falso):
    (modelo_falso / "vocabulario.json").unlink()
    proveedores.precargar().join(5)
    assert proveedores._MODELOS == {}
    assert_error(enviar(cliente, wav(0.5)), 503, "MODELO_NO_ENTRENADO")


def test_al_arrancar_el_servidor_se_precarga(monkeypatch, modelo_falso):
    from fastapi.testclient import TestClient

    import main

    hilos = []
    original = proveedores.precargar
    monkeypatch.setattr(proveedores, "precargar", lambda: hilos.append(original()) or hilos[-1])
    with TestClient(main.app):
        hilos[0].join(5)
    assert modelo_falso in proveedores._MODELOS
