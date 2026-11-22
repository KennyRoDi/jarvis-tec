"""Emoción de cada rostro con la API de Gemini sobre su recorte (Dev B). Ver SPEC.md, "Proveedor".

Requisitos: GEMINI_API_KEY y GEMINI_MODELO en backend/.env. SDK: google-genai.
Solo se envía el recorte de cada rostro (con 15 % de margen), nunca el frame completo; los recortes de un frame
van en una sola solicitud, de izquierda a derecha, y la respuesta es JSON con un objeto de 8 puntajes por recorte.
"""
import io
import json
import os

from PIL import Image

import core.config  # noqa: F401  (carga backend/.env)
from core.errores import ApiError
from features.vision_facial.emociones import EMOCIONES, normalizar

MAXIMO_ROSTROS = 3
MARGEN = 0.15
LIMITE_MS = 10_000
CALIDAD_JPEG = 90

INSTRUCCION = (
    "Cada imagen es el recorte de un rostro humano, en el orden en que se envían. Para cada una, estima la "
    "intensidad de estas 8 emociones según la expresión facial, con un número entre 0 y 1: "
    + ", ".join(EMOCIONES)
    + ". Responde una lista JSON con un objeto por imagen, en el mismo orden."
)


def verificar_credenciales() -> tuple[str, str]:
    clave, modelo = os.getenv("GEMINI_API_KEY", ""), os.getenv("GEMINI_MODELO", "")
    if not clave or not modelo or "<" in clave:
        raise ApiError(501, "NO_IMPLEMENTADO", "La emoción no está configurada (faltan GEMINI_API_KEY o GEMINI_MODELO).")
    return clave, modelo


def cliente_gemini(clave: str):
    """Punto único de creación del cliente (las pruebas lo sustituyen por uno simulado)."""
    from google import genai
    from google.genai import types

    # Sin reintentos del SDK: un 429 debe llegar enseguida a la interfaz y el límite total sigue siendo 10 s.
    opciones = types.HttpOptions(timeout=LIMITE_MS, retry_options=types.HttpRetryOptions(attempts=1))
    return genai.Client(api_key=clave, http_options=opciones)


def recortar(imagen: Image.Image, rectangulo: dict, margen: float = MARGEN) -> bytes:
    """JPEG del rostro con `margen` de cada lado (proporcional al tamaño del rostro), sin salirse de la imagen."""
    margen_x, margen_y = rectangulo["ancho"] * margen, rectangulo["alto"] * margen
    caja = (
        max(0, round(rectangulo["x"] - margen_x)),
        max(0, round(rectangulo["y"] - margen_y)),
        min(imagen.width, round(rectangulo["x"] + rectangulo["ancho"] + margen_x)),
        min(imagen.height, round(rectangulo["y"] + rectangulo["alto"] + margen_y)),
    )
    salida = io.BytesIO()
    imagen.crop(caja).convert("RGB").save(salida, format="JPEG", quality=CALIDAD_JPEG)
    return salida.getvalue()


def _esquema():
    from google.genai import types

    puntajes = types.Schema(
        type=types.Type.OBJECT,
        properties={emocion: types.Schema(type=types.Type.NUMBER, minimum=0, maximum=1) for emocion in EMOCIONES},
        required=list(EMOCIONES),
    )
    return types.Schema(type=types.Type.ARRAY, items=puntajes)


def _error_gemini(error: Exception) -> ApiError:
    codigo = getattr(error, "code", None)
    if codigo == 429:
        return ApiError(502, "SERVICIO_EXTERNO", "Límite gratuito de Gemini alcanzado", {"motivo": "cuota", "proveedor": "gemini"})
    return ApiError(502, "SERVICIO_EXTERNO", "Gemini no pudo clasificar la emoción.", {"proveedor": "gemini", "status": codigo})


def puntajes_de_rostros(contenido: bytes, rectangulos: list[dict]) -> list[dict[str, float] | None]:
    """Los 8 puntajes normalizados de cada rectángulo (como mucho MAXIMO_ROSTROS), en el mismo orden.
    `None` para un rostro que Gemini no clasificó (respuesta más corta que la lista de recortes)."""
    from google.genai import types

    clave, modelo = verificar_credenciales()
    rectangulos = rectangulos[:MAXIMO_ROSTROS]
    try:
        imagen = Image.open(io.BytesIO(contenido))
        imagen.load()
    except Exception as error:
        raise ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer la imagen recibida.") from error
    recortes = [types.Part.from_bytes(data=recortar(imagen, rectangulo), mime_type="image/jpeg")
                for rectangulo in rectangulos]

    cliente = cliente_gemini(clave)  # referencia viva: si el Client se libera, cierra su conexión
    try:
        respuesta = cliente.models.generate_content(
            model=modelo,
            contents=[INSTRUCCION, *recortes],
            config=types.GenerateContentConfig(
                temperature=0, response_mime_type="application/json", response_schema=_esquema(),
            ),
        )
        datos = json.loads(respuesta.text or "[]")
    except json.JSONDecodeError as error:
        raise ApiError(502, "SERVICIO_EXTERNO", "Gemini devolvió una respuesta ilegible.", {"proveedor": "gemini"}) from error
    except Exception as error:  # errors.APIError (4xx/5xx), tiempo agotado o red
        raise _error_gemini(error) from error

    lista = datos if isinstance(datos, list) else []
    return [normalizar(lista[indice]) if indice < len(lista) else None for indice in range(len(rectangulos))]
