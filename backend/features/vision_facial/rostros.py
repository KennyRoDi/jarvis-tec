"""Rostros para los modelos propios (V-05): detección con YuNet, recorte y preprocesamiento.

- Detección: YuNet (`cv2.FaceDetectorYN`, `yunet/face_detection_yunet_2023mar.onnx`, licencia MIT, de opencv_zoo).
  Es preprocesamiento: reemplaza la detección de Azure, no es el clasificador que se evalúa.
- Recorte: el mismo de `gemini.recortar` (margen proporcional al ancho y al alto del rostro, sin salirse de la imagen).
- Preprocesamiento: igual que la transformación de evaluación de `entrenamiento_vision/train.py`
  (`Image.convert("RGB")`, `T.Resize((alto, ancho))` bilineal de Pillow, `T.ToTensor()` y `T.Normalize`), con los
  valores de `preproceso.json`. Si el entrenamiento cambia, esto debe cambiar con él.
"""
import io
import threading
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.errores import ApiError

RUTA_YUNET = Path(__file__).parent / "yunet" / "face_detection_yunet_2023mar.onnx"
UMBRAL_DETECCION = 0.9   # puntaje mínimo de YuNet (el valor de su demo en opencv_zoo)
UMBRAL_NMS = 0.3
INTERPOLACIONES = {"bilineal": Image.Resampling.BILINEAR}

_detector = None
_candado = threading.Lock()  # FaceDetectorYN guarda estado (setInputSize): un solo hilo a la vez


def abrir(contenido: bytes) -> Image.Image:
    """Imagen RGB (como `entrenamiento_vision/datos.abrir`); 400 si no se puede leer."""
    try:
        with Image.open(io.BytesIO(contenido)) as imagen:
            return imagen.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer la imagen recibida.") from error


def _yunet():
    global _detector
    if _detector is None:
        import cv2
        _detector = cv2.FaceDetectorYN.create(str(RUTA_YUNET), "", (320, 320), UMBRAL_DETECCION, UMBRAL_NMS, 5000)
    return _detector


def _rectangulo(fila, ancho_imagen: int, alto_imagen: int) -> dict | None:
    """Recuadro de YuNet (x, y, ancho, alto en float) en enteros y dentro de la imagen; `None` si queda vacío."""
    x0, y0 = max(0, round(float(fila[0]))), max(0, round(float(fila[1])))
    x1 = min(ancho_imagen, round(float(fila[0] + fila[2])))
    y1 = min(alto_imagen, round(float(fila[1] + fila[3])))
    if x1 <= x0 or y1 <= y0:
        return None
    return {"x": x0, "y": y0, "ancho": x1 - x0, "alto": y1 - y0}


def detectar(imagen: Image.Image) -> list[dict]:
    """Rectángulos de los rostros, de izquierda a derecha (contrato §5)."""
    bgr = np.ascontiguousarray(np.asarray(imagen.convert("RGB"))[:, :, ::-1])
    with _candado:
        detector = _yunet()
        detector.setInputSize((imagen.width, imagen.height))
        _, filas = detector.detect(bgr)
    if filas is None:
        return []
    rostros = [_rectangulo(fila, imagen.width, imagen.height) for fila in filas]
    return sorted((rostro for rostro in rostros if rostro), key=lambda rostro: (rostro["x"], rostro["y"]))


def mas_grande(rostros: list[dict]) -> dict:
    """El de mayor área; en un empate, el primero (el de más a la izquierda)."""
    return max(rostros, key=lambda rostro: rostro["ancho"] * rostro["alto"])


def recortar(imagen: Image.Image, rectangulo: dict, margen: float) -> Image.Image:
    """El rostro con `margen` de cada lado (fracción de su ancho y de su alto), sin salirse de la imagen."""
    margen_x, margen_y = rectangulo["ancho"] * margen, rectangulo["alto"] * margen
    return imagen.crop((
        max(0, round(rectangulo["x"] - margen_x)),
        max(0, round(rectangulo["y"] - margen_y)),
        min(imagen.width, round(rectangulo["x"] + rectangulo["ancho"] + margen_x)),
        min(imagen.height, round(rectangulo["y"] + rectangulo["alto"] + margen_y)),
    ))


def validar_preproceso(config: dict) -> None:
    """Solo lo que la app sabe reproducir; otra cosa es un error del modelo exportado, no del usuario."""
    if config.get("canales") != "RGB" or config.get("interpolacion") not in INTERPOLACIONES:
        raise ApiError(500, "ERROR_INTERNO", "preproceso.json pide canales o interpolación no soportados.",
                       {"canales": config.get("canales"), "interpolacion": config.get("interpolacion")})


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
