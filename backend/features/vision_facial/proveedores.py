"""Proveedores de visión (specs/api_rest_spec.md §1.4 y §5). Se elige con PROVEEDOR_VISION.

- `azure_gemini`: Azure Face + Gemini (Etapa 1) para `/emocion`. No clasifica imágenes ni video.
- `propio`: detector YuNet + clasificadores ONNX del equipo (Etapa 2) en `modelos/<nombre>/`
  (`modelo.onnx`, `clases.json`, `preproceso.json`, `metricas.json`). La inferencia es la tarea V-05.
- `mock`: respuestas fijas del contrato, sin credenciales ni modelos.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

from core.errores import ApiError
from features.vision_facial import azure_face
from features.vision_facial.emociones import EMOCIONES

PROVEEDORES = ("azure_gemini", "propio", "mock")
POR_DEFECTO = "azure_gemini"
DIR_MODELOS = Path(__file__).parent / "modelos"
CLASES_PROPIAS = ("felicidad", "tristeza", "sorpresa", "neutral")

RECTANGULO_MOCK = {"x": 120, "y": 80, "ancho": 160, "alto": 160}
PUNTAJES_MOCK = {"felicidad": 0.91, "tristeza": 0.01, "enojo": 0.0, "sorpresa": 0.05,
                 "miedo": 0.0, "desprecio": 0.0, "disgusto": 0.0, "neutral": 0.03}
MODELOS_MOCK = [
    {"nombre": "mobilenet_v3", "arquitectura": "MobileNetV3-Large", "disponible": True, "clases": list(CLASES_PROPIAS),
     "metricas": {"accuracy": 0.86, "f1_macro": 0.85, "ms_por_imagen": 18.4}},
    {"nombre": "efficientnet_b0", "arquitectura": "EfficientNet-B0", "disponible": True, "clases": list(CLASES_PROPIAS),
     "metricas": {"accuracy": 0.88, "f1_macro": 0.87, "ms_por_imagen": 41.0}},
]


# ------------------------------------------------------------------ interfaces

class AnalizadorEmocion(Protocol):
    """Detecta rostros y devuelve la lista `rostros` de `/emocion` (8 claves, `clasificado`)."""
    nombre: str

    def analizar(self, contenido: bytes) -> list[dict]: ...


class ClasificadorImagen(Protocol):
    """Clasifica una imagen (o el rostro más grande) con un modelo propio. Respuesta de `/clasificar` sin
    `proveedor` ni `latencia_ms` (los agrega el router)."""
    nombre: str
    clases: list[str]

    def clasificar(self, contenido: bytes, recortar_rostro: bool) -> dict: ...

    def clasificar_video(self, contenido: bytes, cada_n: int) -> dict: ...


def proveedor_activo() -> str:
    nombre = os.getenv("PROVEEDOR_VISION", POR_DEFECTO).strip().lower() or POR_DEFECTO
    if nombre not in PROVEEDORES:
        raise ApiError(500, "ERROR_INTERNO", f"PROVEEDOR_VISION inválido: '{nombre}' (use {', '.join(PROVEEDORES)}).")
    return nombre


# ------------------------------------------------------------------ emoción (/emocion)

class AnalizadorAzureGemini:
    nombre = "azure_gemini"

    def analizar(self, contenido: bytes) -> list[dict]:
        return azure_face.detectar_emociones(contenido)


class AnalizadorMock:
    nombre = "mock"

    def analizar(self, contenido: bytes) -> list[dict]:
        return [{"rectangulo": dict(RECTANGULO_MOCK), "emocion_dominante": "felicidad", "clasificado": True,
                 "puntajes": {emocion: PUNTAJES_MOCK[emocion] for emocion in EMOCIONES}}]


class AnalizadorPropio:
    """YuNet + el clasificador predeterminado; las 4 clases propias se copian a las 8 claves (el resto en 0)."""
    nombre = "propio"

    def analizar(self, contenido: bytes) -> list[dict]:
        clasificador("propio", None)  # 503 si no hay modelos descargados
        raise _pendiente("V-05")


def analizador() -> AnalizadorEmocion:
    return {"azure_gemini": AnalizadorAzureGemini, "propio": AnalizadorPropio, "mock": AnalizadorMock}[proveedor_activo()]()


# ------------------------------------------------------------------ catálogo de modelos propios

def _leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def modelos_en_disco() -> list[dict]:
    """Modelos de `modelos/<nombre>/` con su `metricas.json`; `disponible` si además existe `modelo.onnx`."""
    if not DIR_MODELOS.is_dir():
        return []
    modelos = []
    for carpeta in sorted(ruta for ruta in DIR_MODELOS.iterdir() if (ruta / "metricas.json").is_file()):
        metricas = _leer_json(carpeta / "metricas.json")
        clases = _leer_json(carpeta / "clases.json") if (carpeta / "clases.json").is_file() else []
        modelos.append({
            "nombre": carpeta.name,
            "arquitectura": metricas.get("arquitectura"),
            "disponible": (carpeta / "modelo.onnx").is_file(),
            "clases": clases,
            "metricas": {clave: metricas.get(clave) for clave in ("accuracy", "f1_macro", "ms_por_imagen")},
        })
    return modelos


def predeterminado(modelos: list[dict]) -> str | None:
    """El disponible con mayor F1 macro de prueba."""
    disponibles = [modelo for modelo in modelos if modelo["disponible"]]
    if not disponibles:
        return None
    return max(disponibles, key=lambda modelo: modelo["metricas"].get("f1_macro") or 0.0)["nombre"]


def catalogo() -> dict:
    """Cuerpo de `GET /api/vision/modelos`."""
    activo = proveedor_activo()
    modelos = [dict(modelo) for modelo in MODELOS_MOCK] if activo == "mock" else modelos_en_disco()
    return {"proveedor": activo, "predeterminado": predeterminado(modelos), "modelos": modelos}


# ------------------------------------------------------------------ clasificación (/clasificar y /video)

def _pendiente(tarea: str) -> ApiError:
    return ApiError(503, "MODELO_NO_ENTRENADO", f"La inferencia con el modelo de visión propio aún no está implementada "
                    f"(tarea {tarea}).", {"proveedor": "propio"})


def _puntajes_mock(clases: list[str], semilla: bytes) -> tuple[str, dict[str, float]]:
    """Clase determinista según el contenido, con 0.91 de confianza y el resto repartido."""
    elegida = clases[hashlib.sha256(semilla).digest()[0] % len(clases)]
    resto = round(0.09 / (len(clases) - 1), 4)
    return elegida, {clase: (0.91 if clase == elegida else resto) for clase in clases}


class ClasificadorMock:
    def __init__(self, info: dict):
        self.nombre, self.clases = info["nombre"], info["clases"]

    def clasificar(self, contenido: bytes, recortar_rostro: bool) -> dict:
        clase, puntajes = _puntajes_mock(self.clases, contenido)
        return {"modelo": self.nombre, "rostro": dict(RECTANGULO_MOCK) if recortar_rostro else None,
                "clase": clase, "confianza": puntajes[clase], "puntajes": puntajes}

    def clasificar_video(self, contenido: bytes, cada_n: int) -> dict:
        """Video simulado de 3 s a 30 FPS: neutral, luego felicidad, y el último cuadro de cada segundo sin rostro."""
        fps, total = 30.0, 90
        cuadros, resumen = [], {}
        for indice in range(0, total, cada_n):
            posicion = indice % 30
            sin_rostro = posicion == 29
            clase = None if sin_rostro else ("neutral" if posicion < 20 else "felicidad")
            cuadros.append({"indice": indice, "t_seg": round(indice / fps, 3),
                            "rostro": None if sin_rostro else dict(RECTANGULO_MOCK),
                            "clase": clase, "confianza": None if sin_rostro else 0.82})
            resumen[clase or "sin_rostro"] = resumen.get(clase or "sin_rostro", 0) + 1
        return {"modelo": self.nombre, "fps_origen": fps, "frames_total": total, "frames_procesados": len(cuadros),
                "fps_inferencia": 27.4, "latencia_ms_media": 36.5, "cuadros": cuadros, "resumen": resumen}


class ClasificadorPropio:
    def __init__(self, info: dict):
        self.nombre, self.clases = info["nombre"], info["clases"]
        self.carpeta = DIR_MODELOS / info["nombre"]

    def clasificar(self, contenido: bytes, recortar_rostro: bool) -> dict:
        raise _pendiente("V-05")

    def clasificar_video(self, contenido: bytes, cada_n: int) -> dict:
        raise _pendiente("V-06")


def clasificador(activo: str, nombre: str | None) -> ClasificadorImagen:
    """Clasificador `nombre` (o el predeterminado). 404 si no existe; 503 si no hay modelos propios disponibles."""
    if activo == "mock":
        modelos, implementacion = MODELOS_MOCK, ClasificadorMock
    else:
        modelos, implementacion = modelos_en_disco(), ClasificadorPropio
    nombre = nombre or predeterminado(modelos)
    if nombre is None:
        raise ApiError(503, "MODELO_NO_ENTRENADO", "No hay modelos de visión propios descargados en "
                       f"{DIR_MODELOS} (o use PROVEEDOR_VISION=mock).", {"proveedor": activo})
    info = next((modelo for modelo in modelos if modelo["nombre"] == nombre), None)
    if info is None:
        raise ApiError(404, "NO_ENCONTRADO", f"No existe el modelo de visión '{nombre}'.")
    if not info["disponible"]:
        raise ApiError(503, "MODELO_NO_ENTRENADO", f"El modelo de visión '{nombre}' no está descargado.", {"proveedor": activo})
    return implementacion(info)
