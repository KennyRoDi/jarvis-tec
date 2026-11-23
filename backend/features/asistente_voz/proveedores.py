"""Proveedores de voz a texto (specs/api_rest_spec.md §1.4 y §4). Se elige con PROVEEDOR_VOZ.

Todos reciben WAV PCM 16 kHz mono (ya convertido por el router) y devuelven `(texto, confianza)`.
- `azure`: Azure AI Speech (Etapa 1, `speech.transcribir_wav`).
- `propio`: modelo CTC del equipo (Etapa 2, A-05): `modelos/ctc/modelo.onnx` con ONNX Runtime y decodificación voraz.
  El idioma se ignora: el modelo solo conoce el español con que se entrenó.
- `mock`: texto fijo del contrato, sin credenciales ni modelo.
"""
import io
import json
import logging
import os
import threading
import wave
from pathlib import Path
from typing import Protocol

import numpy

from core.errores import ApiError
from features.asistente_voz import speech

PROVEEDORES = ("azure", "propio", "mock")
POR_DEFECTO = "azure"
DIR_MODELO = Path(__file__).parent / "modelos" / "ctc"
FRECUENCIA = 16_000
MIN_MUESTRAS = 400  # 25 ms: menos que la ventana de la primera convolución de XLS-R; se responde "no se entendió"
logger = logging.getLogger("jarvis")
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


class ModeloCtc:
    """El modelo CTC exportado por `entrenamiento_voz/exportar.py`: ONNX + vocabulario + featurizador."""

    def __init__(self, carpeta: Path):
        try:
            import onnxruntime

            self.vocabulario = json.loads((carpeta / "vocabulario.json").read_text(encoding="utf-8"))
            featurizador = json.loads((carpeta / "featurizador.json").read_text(encoding="utf-8"))
            self.sesion = onnxruntime.InferenceSession(str(carpeta / "modelo.onnx"), providers=["CPUExecutionProvider"])
        except Exception as error:  # falta un archivo, está dañado o no está onnxruntime: hay que volver a instalarlo
            raise ApiError(503, "MODELO_NO_ENTRENADO", f"El modelo de voz propio en {carpeta} está incompleto o dañado; "
                           "vuelva a descargarlo.", {"proveedor": "propio", "causa": f"{type(error).__name__}: {error}"})
        if featurizador.get("tipo") != "onda" or featurizador.get("frecuencia") != FRECUENCIA:
            raise ApiError(503, "MODELO_NO_ENTRENADO", "La app solo sabe preparar la onda a 16 kHz para el modelo de voz "
                           f"propio; el featurizador es {featurizador}.", {"proveedor": "propio"})

    def transcribir(self, onda: numpy.ndarray) -> tuple[str, float]:
        if len(onda) < MIN_MUESTRAS:
            return "", 0.0
        log_probs = self.sesion.run(None, {"onda": normalizar_onda(onda)[None, :]})[0][0]
        return decodificar(log_probs, self.vocabulario)


def leer_onda(wav_16k: bytes) -> numpy.ndarray:
    """WAV PCM 16 bits mono → muestras en [-1, 1) (como `entrenamiento_voz/ctc.leer_onda`)."""
    with wave.open(io.BytesIO(wav_16k)) as archivo_wav:
        return numpy.frombuffer(archivo_wav.readframes(archivo_wav.getnframes()), dtype=numpy.int16).astype(numpy.float32) / 32_768


def normalizar_onda(onda: numpy.ndarray) -> numpy.ndarray:
    """Media cero y varianza uno, igual que al entrenar (`entrenamiento_voz/modelo_xlsr.normalizar_onda`)."""
    return ((onda - onda.mean()) / numpy.sqrt(onda.var() + 1e-7)).astype(numpy.float32)


def decodificar(log_probs: numpy.ndarray, vocabulario: list[str]) -> tuple[str, float]:
    """Decodificación voraz de CTC (índice 0 = blank) → `(texto, confianza)`.

    La confianza es el promedio de la probabilidad del símbolo elegido en los cuadros que emiten una letra o un espacio;
    los cuadros de blank, que son la mayoría y casi siempre seguros, la inflarían. Sin ningún símbolo: `("", 0.0)`."""
    indices = log_probs.argmax(axis=-1)
    letras, anterior = [], 0
    for indice in indices:
        if indice != anterior and indice != 0:
            letras.append(vocabulario[indice])
        anterior = indice
    texto = " ".join("".join(letras).split())
    emitidos = indices != 0
    if not texto:
        return "", 0.0
    probabilidades = numpy.exp(log_probs.max(axis=-1)[emitidos])
    return texto, round(float(probabilidades.mean()), 4)


_MODELOS: dict[Path, ModeloCtc] = {}
_CARGANDO = threading.Lock()


def cargar_modelo(carpeta: Path) -> ModeloCtc:
    """Carga el modelo una sola vez (1.2 GB: unos segundos la primera vez) y lo reutiliza en las siguientes peticiones."""
    with _CARGANDO:
        if carpeta not in _MODELOS:
            _MODELOS[carpeta] = ModeloCtc(carpeta)
        return _MODELOS[carpeta]


def precargar() -> threading.Thread | None:
    """Con `PROVEEDOR_VOZ=propio` y el modelo descargado, lo carga en un hilo aparte al arrancar el servidor, para que
    la primera transcripción no espere esa carga. Un fallo no detiene la app: la petición dará el 503 con su causa."""
    try:
        if proveedor_activo() != "propio" or not modelo_disponible():
            return None
    except ApiError:
        return None

    def cargar():
        try:
            cargar_modelo(DIR_MODELO)
            logger.info("Modelo de voz propio cargado (%s).", DIR_MODELO)
        except ApiError as error:
            logger.warning("No se pudo precargar el modelo de voz propio: %s", error.mensaje)

    hilo = threading.Thread(target=cargar, name="precarga-voz", daemon=True)
    hilo.start()
    return hilo


class TranscriptorPropio:
    """Modelo CTC propio (XLS-R ajustado en `entrenamiento_voz/`, A-03) con ONNX Runtime en la CPU."""

    nombre = "propio"

    def transcribir(self, wav_16k: bytes, idioma: str) -> tuple[str, float]:
        if not modelo_disponible():
            raise ApiError(503, "MODELO_NO_ENTRENADO", "El modelo de voz propio no está descargado "
                           f"({DIR_MODELO / 'modelo.onnx'}).", {"proveedor": "propio"})
        return cargar_modelo(DIR_MODELO).transcribir(leer_onda(wav_16k))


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
