"""Feature: asistente de voz (Dev 2 en la Etapa 2). Contrato: specs/api_rest_spec.md §4."""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, FastAPI, File, Form, UploadFile
from pydantic import BaseModel, Field

from core import latencia
from core.errores import ApiError
from core.subidas import LIMITE_AUDIO, TIPOS_AUDIO, leer_subida
from features.asistente_voz import proveedores, speech
from features.asistente_voz.comandos import interpretar

@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Al arrancar el servidor (uvicorn o la ventana), precarga el modelo de voz propio si es el proveedor activo."""
    proveedores.precargar()
    yield


router = APIRouter(tags=["Asistente de voz"], lifespan=ciclo_de_vida)

MAX_DURACION_S = 15


Emocion = Literal["felicidad", "tristeza", "enojo", "sorpresa", "miedo", "desprecio", "disgusto", "neutral"]


class Comando(BaseModel):
    texto: str = Field(min_length=1, examples=["JarvisTEC precio del bitcoin para mañana"])
    emocion: Emocion | None = Field(None, description="Última emoción dominante detectada (§5)")


# `def` y no `async def`: la conversión (ffmpeg) y los proveedores son síncronos; FastAPI corre estos endpoints en
# un pool de hilos y así no bloquean al resto de la API (p. ej. el video o la cámara mientras se transcribe).
@router.post("/api/voz/transcribir")
def transcribir(audio: UploadFile = File(...), idioma: str = Form("es-CR")):
    contenido, tipo = leer_subida(audio, TIPOS_AUDIO, LIMITE_AUDIO, "audio")
    transcriptor = proveedores.obtener()
    wav = speech.a_wav_16k_mono(contenido, tipo)
    duracion = speech.duracion_wav(wav)
    if duracion > MAX_DURACION_S:
        raise ApiError(413, "ARCHIVO_DEMASIADO_GRANDE", f"El audio dura {duracion:.1f} s; el máximo es {MAX_DURACION_S} s.",
                       {"max_duracion_s": MAX_DURACION_S})
    with latencia.medir("voz.transcribir", transcriptor.nombre) as medicion:
        texto, confianza = transcriptor.transcribir(wav, idioma)
    return {
        "texto": texto, "confianza": confianza, "idioma": idioma, "proveedor": transcriptor.nombre,
        "duracion_s": round(duracion, 2), "latencia_ms": medicion["ms"],
    }


@router.get("/api/voz/info")
def info_voz():
    return {
        "proveedor": proveedores.proveedor_activo(),
        "proveedores": list(proveedores.PROVEEDORES),
        "modelo": proveedores.info_modelo(),
        "max_duracion_s": MAX_DURACION_S,
    }


@router.post("/api/asistente/comando")
def comando(cuerpo: Comando):
    return interpretar(cuerpo.texto, cuerpo.emocion)
