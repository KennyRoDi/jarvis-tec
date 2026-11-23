"""Decodificación de videos subidos (V-06) con OpenCV (FFmpeg incluido en la rueda de `opencv-python-headless`).

`cv2.VideoCapture` necesita una ruta, así que el contenido se escribe en un archivo temporal que se borra al terminar
(se cierra antes de abrirlo con OpenCV: en Windows un archivo abierto no se puede abrir dos veces).
Los webm de `MediaRecorder` suelen declarar FPS o número de cuadros falsos: los cuadros se cuentan leyendo y el tiempo
de cada uno sale de su marca (`CAP_PROP_POS_MSEC`).
"""
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from PIL import Image

from core.errores import ApiError

FPS_CREIBLE = (1.0, 240.0)
# Topes del trabajo de un pedido (A6 de la auditoría): sin ellos, un video largo o de mucha resolución ocupa la CPU
# durante minutos (la petición no se cancela si el cliente se desconecta). 3000 cuadros = 100 s a 30 FPS.
MAXIMO_CUADROS = 3000
MAXIMO_PIXELES_CUADRO = 1920 * 1080


@dataclass
class Lectura:
    """Lo que se sabe del video al terminar de leerlo."""
    fps_declarado: float = 0.0
    total: int = 0
    marcas: list[float] = field(default_factory=list)  # segundos de cada cuadro leído

    @property
    def fps_origen(self) -> float:
        """El declarado si es creíble; si no, el que se deduce de las marcas de tiempo."""
        if FPS_CREIBLE[0] <= self.fps_declarado <= FPS_CREIBLE[1]:
            return round(self.fps_declarado, 3)
        if len(self.marcas) >= 2 and self.marcas[-1] > self.marcas[0]:
            return round((len(self.marcas) - 1) / (self.marcas[-1] - self.marcas[0]), 3)
        return 0.0

    def t_seg(self, indice: int) -> float:
        return round(self.marcas[indice], 3)


@contextmanager
def _archivo_temporal(contenido: bytes) -> Iterator[str]:
    descriptor, ruta = tempfile.mkstemp(suffix=".video")
    try:
        with os.fdopen(descriptor, "wb") as archivo:
            archivo.write(contenido)
        yield ruta
    finally:
        os.remove(ruta)


def _ilegible() -> ApiError:
    return ApiError(400, "SOLICITUD_INVALIDA", "No se pudo leer el video recibido.")


def cuadros(contenido: bytes, cada_n: int, lectura: Lectura) -> Iterator[tuple[int, Image.Image]]:
    """`(indice, imagen RGB)` de uno de cada `cada_n` cuadros. Llena `lectura` mientras avanza; 400 si no hay cuadros."""
    import cv2
    with _archivo_temporal(contenido) as ruta:
        captura = cv2.VideoCapture(ruta)
        try:
            if not captura.isOpened():
                raise _ilegible()
            lectura.fps_declarado = float(captura.get(cv2.CAP_PROP_FPS) or 0.0)
            while True:
                leido, cuadro = captura.read()
                if not leido:
                    break
                if lectura.total == 0 and cuadro.shape[0] * cuadro.shape[1] > MAXIMO_PIXELES_CUADRO:
                    raise ApiError(413, "ARCHIVO_DEMASIADO_GRANDE", f"El video ({cuadro.shape[1]} × {cuadro.shape[0]}) "
                                   "supera la resolución máxima de 1920 × 1080.")
                if lectura.total >= MAXIMO_CUADROS:
                    raise ApiError(413, "ARCHIVO_DEMASIADO_GRANDE",
                                   f"El video supera el máximo de {MAXIMO_CUADROS} cuadros (100 s a 30 FPS).")
                indice = lectura.total
                lectura.marcas.append(max(0.0, captura.get(cv2.CAP_PROP_POS_MSEC) / 1000))
                lectura.total += 1
                if indice % cada_n == 0:
                    yield indice, Image.fromarray(cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB))
        finally:
            captura.release()
    if lectura.total == 0:
        raise _ilegible()
