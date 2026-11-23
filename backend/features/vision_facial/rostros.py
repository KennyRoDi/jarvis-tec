"""Rostros para los modelos propios (V-05): detección con YuNet, recorte y preprocesamiento.

- Detección: YuNet (`cv2.FaceDetectorYN`, `yunet/face_detection_yunet_2023mar.onnx`, licencia MIT, de opencv_zoo).
  Es preprocesamiento: reemplaza la detección de Azure, no es el clasificador que se evalúa.
- Recorte: el mismo de `gemini.recortar` (margen proporcional al ancho y al alto del rostro, sin salirse de la imagen).
- Preprocesamiento: igual que la transformación de evaluación de `entrenamiento_vision/train.py`
  (`Image.convert("RGB")`, `T.Resize((alto, ancho))` bilineal de Pillow, `T.ToTensor()` y `T.Normalize`), con los
  valores de `preproceso.json`. Si el entrenamiento cambia, esto debe cambiar con él.
"""
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.errores import ApiError

from features.vision_facial.recorte import (  # noqa: F401  (reexportados: la app y las pruebas los usan desde rostros)
    RUTA_YUNET, UMBRAL_DETECCION, UMBRAL_NMS, _rectangulo, detectar, mas_grande, recortar)

INTERPOLACIONES = {"bilineal": Image.Resampling.BILINEAR}
MAXIMO_PIXELES = 25_000_000  # ~ 6000 × 4000 (una foto de móvil); más es una bomba de descompresión (A3 de la auditoría)


def abrir(contenido: bytes) -> Image.Image:
    """Imagen RGB (como `entrenamiento_vision/datos.abrir`); 400 si no se puede leer y 413 si tiene más de
    `MAXIMO_PIXELES`. `Image.open` solo lee la cabecera: el tamaño se comprueba **antes** de decodificar, así un PNG
    pequeño de cientos de megapíxeles no llega a ocupar la memoria."""
    try:
        with Image.open(io.BytesIO(contenido)) as imagen:
            if imagen.width * imagen.height > MAXIMO_PIXELES:
                raise _demasiados_pixeles(imagen.width, imagen.height)
            return imagen.convert("RGB")
    except Image.DecompressionBombError as error:  # hereda de Exception, no de OSError
        raise _demasiados_pixeles() from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer la imagen recibida.") from error


def _demasiados_pixeles(ancho: int | None = None, alto: int | None = None) -> ApiError:
    tamano = f" ({ancho} × {alto})" if ancho else ""
    return ApiError(413, "ARCHIVO_DEMASIADO_GRANDE",
                    f"La imagen{tamano} supera el máximo de {MAXIMO_PIXELES // 1_000_000} megapíxeles.")


# Versiones de cada imagen que se clasifican y promedian (TTA, `tta` de preproceso.json): sobre el lote ya preprocesado
# `[N, 3, alto, ancho]`, "espejo" invierte el ancho, igual que `torch.flip(dims=[3])` en `train.probabilidades`.
VISTAS = {"original": lambda lote: lote, "espejo": lambda lote: lote[..., ::-1]}


def validar_preproceso(config: dict) -> None:
    """Solo lo que la app sabe reproducir; otra cosa es un error del modelo exportado, no del usuario."""
    if config.get("canales") != "RGB" or config.get("interpolacion") not in INTERPOLACIONES:
        raise ApiError(500, "ERROR_INTERNO", "preproceso.json pide canales o interpolación no soportados.",
                       {"canales": config.get("canales"), "interpolacion": config.get("interpolacion")})
    tta = config.get("tta", ["original"])
    if not isinstance(tta, list) or not tta or len(set(tta)) != len(tta) or not set(tta) <= set(VISTAS):
        raise ApiError(500, "ERROR_INTERNO", "preproceso.json pide vistas (tta) no soportadas.", {"tta": tta})


def vistas(lote: np.ndarray, config: dict) -> np.ndarray:
    """Las vistas de `tta` (por defecto solo la original) concatenadas: `[V·N, 3, alto, ancho]`, vista por vista."""
    return np.ascontiguousarray(np.concatenate([VISTAS[vista](lote) for vista in config.get("tta", ["original"])]))


def preprocesar(imagenes: list[Image.Image], config: dict) -> np.ndarray:
    """Lote `float32[N, 3, alto, ancho]` normalizado, la entrada de `modelo.onnx`."""
    validar_preproceso(config)
    alto, ancho = config["tamano"]
    media = np.asarray(config["media"], dtype=np.float32).reshape(3, 1, 1)
    desviacion = np.asarray(config["desviacion"], dtype=np.float32).reshape(3, 1, 1)
    lote = []
    for imagen in imagenes:
        redimensionada = imagen.convert("RGB").resize((ancho, alto), INTERPOLACIONES[config["interpolacion"]])
        pixeles = np.asarray(redimensionada, dtype=np.float32).transpose(2, 0, 1) * np.float32(config["escala"])
        lote.append((pixeles - media) / desviacion)
    return np.stack(lote).astype(np.float32)
