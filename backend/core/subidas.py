"""Validación de subidas de archivos (specs/api_rest_spec.md §1.3): tipo declarado, tamaño y primeros bytes."""
from collections.abc import Callable

from fastapi import UploadFile

from core.errores import ApiError

MB = 1024 * 1024
LIMITE_IMAGEN = 10 * MB
LIMITE_AUDIO = 5 * MB
LIMITE_VIDEO = 100 * MB


def _es_wav(contenido: bytes) -> bool:
    return contenido[:4] == b"RIFF" and contenido[8:12] == b"WAVE"


def _es_matroska(contenido: bytes) -> bool:  # webm
    return contenido[:4] == b"\x1a\x45\xdf\xa3"


FIRMAS: dict[str, Callable[[bytes], bool]] = {
    "image/jpeg": lambda contenido: contenido[:3] == b"\xff\xd8\xff",
    "image/png": lambda contenido: contenido[:8] == b"\x89PNG\r\n\x1a\n",
    "audio/wav": _es_wav,
    "audio/x-wav": _es_wav,
    "audio/wave": _es_wav,
    "audio/webm": _es_matroska,
    "audio/ogg": lambda contenido: contenido[:4] == b"OggS",
    "video/webm": _es_matroska,
    "video/mp4": lambda contenido: contenido[4:8] == b"ftyp",
}

TIPOS_IMAGEN = ("image/jpeg", "image/png")
TIPOS_AUDIO = ("audio/webm", "audio/wav", "audio/x-wav", "audio/wave", "audio/ogg")
TIPOS_VIDEO = ("video/mp4", "video/webm")


def tipo_declarado(archivo: UploadFile) -> str:
    """Content-Type sin parámetros (`audio/webm;codecs=opus` → `audio/webm`)."""
    return (archivo.content_type or "").split(";")[0].strip().lower()


def leer_subida(archivo: UploadFile, tipos: tuple[str, ...], limite_bytes: int, descripcion: str) -> tuple[bytes, str]:
    """Lee la subida y devuelve `(contenido, tipo)`. 415 si el tipo no se acepta, 400 si está vacía o sus primeros
    bytes no corresponden al tipo declarado, 413 si pasa del límite. Síncrona: se usa desde endpoints `def`."""
    tipo = tipo_declarado(archivo)
    if tipo not in tipos:
        raise ApiError(415, "TIPO_NO_SOPORTADO", f"Formato de {descripcion} no soportado: '{tipo}'.")
    contenido = archivo.file.read(limite_bytes + 1)
    if not contenido:
        raise ApiError(400, "SOLICITUD_INVALIDA", f"El archivo de {descripcion} está vacío.")
    if len(contenido) > limite_bytes:
        raise ApiError(413, "ARCHIVO_DEMASIADO_GRANDE", f"El archivo de {descripcion} supera el límite de "
                       f"{limite_bytes // MB} MB.", {"limite_bytes": limite_bytes})
    if not FIRMAS[tipo](contenido):
        raise ApiError(400, "SOLICITUD_INVALIDA", f"El contenido del archivo de {descripcion} no corresponde a '{tipo}'.")
    return contenido, tipo
