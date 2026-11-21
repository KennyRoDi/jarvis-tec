"""Proveedores de voz a texto (specs/api_rest_spec.md §1.4 y §4). Se elige con PROVEEDOR_VOZ.

Todos reciben WAV PCM 16 kHz mono (ya convertido por el router) y devuelven `(texto, confianza)`.
- `azure`: Azure AI Speech (Etapa 1, `speech.transcribir_wav`).
- `propio`: modelo CTC del equipo (Etapa 2). Carga `modelos/ctc/modelo.onnx`; la inferencia es la tarea A-05.
- `mock`: texto fijo del contrato, sin credenciales ni modelo.
"""
import json
import os
from pathlib import Path
from typing import Protocol

from core.errores import ApiError
from features.asistente_voz import speech

PROVEEDORES = ("azure", "propio", "mock")
POR_DEFECTO = "azure"
DIR_MODELO = Path(__file__).parent / "modelos" / "ctc"
TEXTO_MOCK = "jarvis precio del bitcoin para mañana"
CONFIANZA_MOCK = 0.93


class Transcriptor(Protocol):
    nombre: str

    def transcribir(self, wav_16k: bytes, idioma: str) -> tuple[str, float]: ...


class TranscriptorAzure:
    nombre = "azure"

    def transcribir(self, wav_16k: bytes, idioma: str) -> tuple[str, float]:
        return speech.transcribir_wav(wav_16k, idioma)


class TranscriptorMock:
    nombre = "mock"

    def transcribir(self, wav_16k: bytes, idioma: str) -> tuple[str, float]:
        return TEXTO_MOCK, CONFIANZA_MOCK


class TranscriptorPropio:
    """Modelo CTC propio. Hasta la tarea A-05 solo comprueba que el artefacto exista."""

    nombre = "propio"

    def transcribir(self, wav_16k: bytes, idioma: str) -> tuple[str, float]:
        if not modelo_disponible():
            raise ApiError(503, "MODELO_NO_ENTRENADO", "El modelo de voz propio no está descargado "
                           f"({DIR_MODELO / 'modelo.onnx'}).", {"proveedor": "propio"})
        raise ApiError(503, "MODELO_NO_ENTRENADO", "La inferencia del modelo de voz propio aún no está implementada "
                       "(tarea A-05).", {"proveedor": "propio"})


_IMPLEMENTACIONES = {"azure": TranscriptorAzure, "propio": TranscriptorPropio, "mock": TranscriptorMock}


def proveedor_activo() -> str:
    nombre = os.getenv("PROVEEDOR_VOZ", POR_DEFECTO).strip().lower() or POR_DEFECTO
    if nombre not in PROVEEDORES:
        raise ApiError(500, "ERROR_INTERNO", f"PROVEEDOR_VOZ inválido: '{nombre}' (use {', '.join(PROVEEDORES)}).")
    return nombre


def obtener() -> Transcriptor:
    return _IMPLEMENTACIONES[proveedor_activo()]()


def modelo_disponible() -> bool:
    return (DIR_MODELO / "modelo.onnx").is_file()


def info_modelo() -> dict:
    """Descripción del modelo propio para `GET /api/voz/info` (lee su metricas.json si existe)."""
    metricas = {}
    if (DIR_MODELO / "metricas.json").is_file():
        metricas = json.loads((DIR_MODELO / "metricas.json").read_text(encoding="utf-8"))
    return {
        "nombre": metricas.get("nombre"),
        "disponible": modelo_disponible(),
        "wer_val": metricas.get("wer_val"),
        "cer_val": metricas.get("cer_val"),
    }
