"""Pruebas de core/subidas.py (spec §1.3) y core/latencia.py (spec §2)."""
import io

import pytest
from fastapi import UploadFile
from starlette.datastructures import Headers

from core import latencia
from core.errores import ApiError
from core.subidas import FIRMAS, TIPOS_AUDIO, TIPOS_IMAGEN, TIPOS_VIDEO, leer_subida, tipo_declarado

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 20
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 20
OGG = b"OggS" + b"\x00" * 20
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20


def subida(contenido: bytes, tipo: str) -> UploadFile:
    return UploadFile(file=io.BytesIO(contenido), headers=Headers({"content-type": tipo}))


def codigo(error: pytest.ExceptionInfo) -> tuple[int, str]:
    return error.value.status, error.value.codigo


@pytest.mark.parametrize("contenido, tipo, tipos", [
    (JPEG, "image/jpeg", TIPOS_IMAGEN), (PNG, "image/png", TIPOS_IMAGEN),
    (WAV, "audio/wav", TIPOS_AUDIO), (WAV, "audio/x-wav", TIPOS_AUDIO), (WAV, "audio/wave", TIPOS_AUDIO),
    (WEBM, "audio/webm;codecs=opus", TIPOS_AUDIO), (OGG, "audio/ogg", TIPOS_AUDIO),
    (WEBM, "video/webm", TIPOS_VIDEO), (MP4, "video/mp4", TIPOS_VIDEO),
])
def test_acepta_cada_tipo_con_su_firma(contenido, tipo, tipos):
    leido, declarado = leer_subida(subida(contenido, tipo), tipos, 1000, "archivo")
    assert leido == contenido
    assert declarado == tipo.split(";")[0]


def test_cada_tipo_aceptado_tiene_firma():
    assert set(TIPOS_IMAGEN + TIPOS_AUDIO + TIPOS_VIDEO) == set(FIRMAS)


def test_tipo_no_aceptado_es_415():
    with pytest.raises(ApiError) as error:
        leer_subida(subida(JPEG, "image/gif"), TIPOS_IMAGEN, 1000, "imagen")
    assert codigo(error) == (415, "TIPO_NO_SOPORTADO")


def test_vacio_es_400():
    with pytest.raises(ApiError) as error:
        leer_subida(subida(b"", "image/jpeg"), TIPOS_IMAGEN, 1000, "imagen")
    assert codigo(error) == (400, "SOLICITUD_INVALIDA")


def test_limite_exacto_pasa_y_un_byte_mas_es_413():
    assert leer_subida(subida(JPEG, "image/jpeg"), TIPOS_IMAGEN, len(JPEG), "imagen")[0] == JPEG
    with pytest.raises(ApiError) as error:
        leer_subida(subida(JPEG + b"\x00", "image/jpeg"), TIPOS_IMAGEN, len(JPEG), "imagen")
    assert codigo(error) == (413, "ARCHIVO_DEMASIADO_GRANDE")
    assert error.value.detalle == {"limite_bytes": len(JPEG)}


@pytest.mark.parametrize("contenido, tipo, tipos", [
    (PNG, "image/jpeg", TIPOS_IMAGEN), (b"texto plano", "image/png", TIPOS_IMAGEN),
    (WEBM, "audio/wav", TIPOS_AUDIO), (WAV, "audio/ogg", TIPOS_AUDIO), (MP4, "video/webm", TIPOS_VIDEO),
    (b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 20, "audio/wav", TIPOS_AUDIO),
])
def test_contenido_que_no_corresponde_al_tipo_es_400(contenido, tipo, tipos):
    with pytest.raises(ApiError) as error:
        leer_subida(subida(contenido, tipo), tipos, 1000, "archivo")
    assert codigo(error) == (400, "SOLICITUD_INVALIDA")


def test_tipo_declarado_sin_parametros_y_en_minusculas():
    assert tipo_declarado(subida(b"", "Audio/WebM; codecs=opus")) == "audio/webm"
    assert tipo_declarado(UploadFile(file=io.BytesIO(b""))) == ""


# ---------------------------------------------------------------- latencia

@pytest.fixture
def registro():
    latencia.reiniciar()
    yield
    latencia.reiniciar()


def test_resumen_vacio(registro):
    assert latencia.resumen() == []


def test_resumen_por_operacion_y_proveedor(registro):
    for valor in (10, 20, 30, 40, 100):
        latencia.registrar("voz.transcribir", "propio", valor)
    latencia.registrar("voz.transcribir", "azure", 500)
    resumen = latencia.resumen()
    assert [(fila["operacion"], fila["proveedor"]) for fila in resumen] == [
        ("voz.transcribir", "azure"), ("voz.transcribir", "propio")]
    propio = resumen[1]
    assert propio == {"operacion": "voz.transcribir", "proveedor": "propio", "n": 5, "media_ms": 40.0,
                      "mediana_ms": 30.0, "p95_ms": 88.0, "ultima_ms": 100.0}
    assert resumen[0]["p95_ms"] == 500.0  # una sola medición


def test_ventana_conserva_las_ultimas(registro):
    for valor in range(latencia.VENTANA + 50):
        latencia.registrar("vision.clasificar", "mock", valor)
    fila = latencia.resumen()[0]
    assert fila["n"] == latencia.VENTANA
    assert fila["ultima_ms"] == latencia.VENTANA + 49
    assert fila["media_ms"] == round(sum(range(50, latencia.VENTANA + 50)) / latencia.VENTANA, 1)


def test_medir_registra_solo_si_no_hay_error(registro):
    with latencia.medir("vision.emocion", "mock") as medicion:
        pass
    assert medicion["ms"] >= 0
    with pytest.raises(RuntimeError), latencia.medir("vision.emocion", "mock"):
        raise RuntimeError("falla del proveedor")
    assert latencia.resumen()[0]["n"] == 1


def test_operacion_desconocida(registro):
    with pytest.raises(ValueError):
        latencia.registrar("vision.otra", "mock", 1)
