"""Feature: visión facial (Dev 1 en la Etapa 2). Contrato: specs/api_rest_spec.md §5."""
from fastapi import APIRouter, File, Form, UploadFile

from core import latencia
from core.subidas import LIMITE_IMAGEN, LIMITE_VIDEO, TIPOS_IMAGEN, TIPOS_VIDEO, leer_subida
from features.vision_facial import proveedores

router = APIRouter(prefix="/api/vision", tags=["Visión facial"])


# Endpoints `def` (no `async def`): los proveedores son síncronos y FastAPI los corre en un pool de hilos, así una
# inferencia lenta no bloquea al resto de la API.
@router.post("/emocion")
def emocion(imagen: UploadFile = File(...)):
    contenido, _ = leer_subida(imagen, TIPOS_IMAGEN, LIMITE_IMAGEN, "imagen")
    analizador = proveedores.analizador()
    with latencia.medir("vision.emocion", analizador.nombre) as medicion:
        rostros = analizador.analizar(contenido)
    return {"cantidad": len(rostros), "proveedor": analizador.nombre, "latencia_ms": medicion["ms"], "rostros": rostros}


@router.post("/clasificar")
def clasificar(imagen: UploadFile = File(...), modelo: str | None = Form(None), recortar_rostro: bool = Form(True)):
    contenido, _ = leer_subida(imagen, TIPOS_IMAGEN, LIMITE_IMAGEN, "imagen")
    activo = proveedores.proveedor_clasificacion()
    clasificador = proveedores.clasificador(activo, modelo)
    with latencia.medir("vision.clasificar", activo) as medicion:
        resultado = clasificador.clasificar(contenido, recortar_rostro)
    return {**resultado, "proveedor": activo, "latencia_ms": medicion["ms"]}


@router.post("/video")
def video(video: UploadFile = File(...), modelo: str | None = Form(None), cada_n: int = Form(1, ge=1)):
    contenido, _ = leer_subida(video, TIPOS_VIDEO, LIMITE_VIDEO, "video")
    activo = proveedores.proveedor_clasificacion()
    clasificador = proveedores.clasificador(activo, modelo)
    with latencia.medir("vision.video", activo):
        resultado = clasificador.clasificar_video(contenido, cada_n)
    return {**resultado, "proveedor": activo}


@router.get("/modelos")
def modelos():
    return proveedores.catalogo()
