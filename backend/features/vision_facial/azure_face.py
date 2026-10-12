"""Detección de rostros con Azure Face + emoción con Gemini (Dev B). Ver SPEC.md, "Proveedor".

Requisitos: AZURE_FACE_ENDPOINT y AZURE_FACE_KEY en backend/.env. SDK: azure-cognitiveservices-vision-face.
Azure aporta el `rectangulo` (detección sin atributos: Microsoft retiró `emotion` en 2022);
`gemini.puntajes_de_rostros` aporta los puntajes. El contrato §5 no depende del proveedor.
"""
import io
import os

import core.config  # noqa: F401  (carga backend/.env)
from core.errores import ApiError
from features.vision_facial import gemini
from features.vision_facial.emociones import EMOCIONES, dominante, neutral

LIMITE_SEGUNDOS = 10


def configurado(valor: str) -> bool:
    """Una variable vacía o con el marcador de .env.example (`<recurso>`) cuenta como no configurada."""
    return bool(valor) and "<" not in valor


def _cliente_face():
    endpoint, clave = os.getenv("AZURE_FACE_ENDPOINT", ""), os.getenv("AZURE_FACE_KEY", "")
    if not configurado(endpoint) or not configurado(clave):
        raise ApiError(501, "NO_IMPLEMENTADO", "La detección de rostros no está configurada (faltan AZURE_FACE_ENDPOINT o AZURE_FACE_KEY).")
    from azure.cognitiveservices.vision.face import FaceClient
    from msrest.authentication import CognitiveServicesCredentials

    cliente = FaceClient(endpoint, CognitiveServicesCredentials(clave))
    cliente.config.connection.timeout = LIMITE_SEGUNDOS
    return cliente


def detectar_rostros(contenido: bytes) -> list[dict]:
    """Rectángulos de los rostros que detecta Azure, de izquierda a derecha: [{"x", "y", "ancho", "alto"}]."""
    cliente = _cliente_face()
    try:
        caras = cliente.face.detect_with_stream(
            io.BytesIO(contenido), return_face_id=False, return_face_landmarks=False,
            return_face_attributes=None, detection_model="detection_03",
        )
    except Exception as error:  # APIErrorException, errores de red o de tiempo del SDK
        status = getattr(getattr(error, "response", None), "status_code", None)
        raise ApiError(502, "SERVICIO_EXTERNO", "Azure Face no pudo procesar la imagen.",
                       {"proveedor": "azure_face", "status": status}) from error
    rectangulos = [
        {"x": c.face_rectangle.left, "y": c.face_rectangle.top, "ancho": c.face_rectangle.width, "alto": c.face_rectangle.height}
        for c in caras
    ]
    return sorted(rectangulos, key=lambda r: r["x"])


def detectar_emociones(contenido: bytes) -> list[dict]:
    """Devuelve la lista `rostros` de specs/api_rest_spec.md §5 (puntajes con las 8 claves de EMOCIONES)."""
    gemini.verificar_credenciales()  # 501 antes de gastar una llamada a Azure si Gemini no está configurado
    rectangulos = detectar_rostros(contenido)
    if not rectangulos:
        return []  # sin rostros no se llama a Gemini
    clasificados = gemini.puntajes_de_rostros(contenido, rectangulos[: gemini.MAXIMO_ROSTROS])
    puntajes = clasificados + [neutral()] * (len(rectangulos) - len(clasificados))
    return [
        {"rectangulo": r, "emocion_dominante": dominante(p), "puntajes": {e: p[e] for e in EMOCIONES}}
        for r, p in zip(rectangulos, puntajes)
    ]
