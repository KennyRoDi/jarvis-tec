"""Proveedores de visión (specs/api_rest_spec.md §1.4 y §5). Se elige con PROVEEDOR_VISION.

- `azure_gemini`: Azure Face + Gemini (Etapa 1) para `/emocion`. No clasifica imágenes ni video: `/clasificar`, `/video`
  y `/modelos` usan siempre los modelos propios y lo declaran (`proveedor: "propio"`, ver `proveedor_clasificacion`).
- `propio`: detector YuNet + clasificadores ONNX del equipo (Etapa 2) en `modelos/<nombre>/`
  (`modelo.onnx`, `clases.json`, `preproceso.json`, `metricas.json`), con ONNX Runtime en CPU (V-05) y video con OpenCV (V-06).
- `mock`: respuestas fijas del contrato, sin credenciales ni modelos.
"""
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from core.errores import ApiError
from features.vision_facial import azure_face, rostros, video
from features.vision_facial.emociones import EMOCIONES, dominante, neutral, normalizar

PROVEEDORES = ("azure_gemini", "propio", "mock")
POR_DEFECTO = "azure_gemini"
DIR_MODELOS = Path(__file__).parent / "modelos"
CLASES_PROPIAS = ("felicidad", "tristeza", "sorpresa", "neutral")
MAXIMO_ROSTROS = 3  # como en azure_gemini: del 4.º en adelante, neutral y clasificado = False

RECTANGULO_MOCK = {"x": 120, "y": 80, "ancho": 160, "alto": 160}
PUNTAJES_MOCK = {"felicidad": 0.91, "tristeza": 0.01, "enojo": 0.0, "sorpresa": 0.05,
                 "miedo": 0.0, "desprecio": 0.0, "disgusto": 0.0, "neutral": 0.03}
MODELOS_MOCK = [
    {"nombre": "mobilenet_v3", "arquitectura": "MobileNetV3-Large", "disponible": True, "clases": list(CLASES_PROPIAS),
     "metricas": {"accuracy": 0.86, "f1_macro": 0.85, "f1_macro_validacion": 0.84, "ms_por_imagen": 18.4},
     "advertencia": None, "motivo": None},
    {"nombre": "efficientnet_b0", "arquitectura": "EfficientNet-B0", "disponible": True, "clases": list(CLASES_PROPIAS),
     "metricas": {"accuracy": 0.88, "f1_macro": 0.87, "f1_macro_validacion": 0.86, "ms_por_imagen": 41.0},
     "advertencia": None, "motivo": None},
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


def proveedor_clasificacion(activo: str | None = None) -> str:
    """Proveedor **efectivo** de `/clasificar`, `/video` y `/modelos`: `mock` o `propio`. Con `azure_gemini` la
    clasificación también la hacen los modelos propios (Azure y Gemini no clasifican), así que la respuesta y la latencia
    se registran como `propio` y no contaminan la tabla de latencias de `azure_gemini` (A2 de la auditoría)."""
    activo = proveedor_activo() if activo is None else activo
    return "mock" if activo == "mock" else "propio"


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
        modelo = clasificador("propio", None)  # 503 si no hay modelos descargados
        imagen = rostros.abrir(contenido)
        rectangulos = rostros.detectar(imagen)
        if not rectangulos:
            return []
        margen = modelo.preproceso["recorte_margen"]
        clasificados = modelo.puntajes([rostros.recortar(imagen, rectangulo, margen)
                                        for rectangulo in rectangulos[:MAXIMO_ROSTROS]])
        resultado = []
        for indice, rectangulo in enumerate(rectangulos):
            clasificado = indice < len(clasificados)
            puntajes = normalizar(clasificados[indice]) if clasificado else neutral()
            resultado.append({"rectangulo": rectangulo, "emocion_dominante": dominante(puntajes),
                              "clasificado": clasificado, "puntajes": puntajes})
        return resultado


def analizador() -> AnalizadorEmocion:
    return {"azure_gemini": AnalizadorAzureGemini, "propio": AnalizadorPropio, "mock": AnalizadorMock}[proveedor_activo()]()


# ------------------------------------------------------------------ catálogo de modelos propios

def _leer_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


AVISO_DESARROLLO = "Modelo de DESARROLLO (carpeta *_desarrollo): no usar sus cifras como resultados."


def puede_ser_predeterminado(modelo: dict) -> bool:
    """Disponible, sin `advertencia` y con F1 macro de validación: sin esa cifra no hay base para elegirlo."""
    return (modelo["disponible"] and not modelo.get("advertencia")
            and modelo["metricas"].get("f1_macro_validacion") is not None)


ARCHIVOS_MODELO = ("modelo.onnx", "clases.json", "preproceso.json", "metricas.json")
CLAVES_PREPROCESO = ("tamano", "media", "desviacion", "escala", "recorte_margen", "canales", "interpolacion")


def _motivo_no_disponible(carpeta: Path) -> str | None:
    """Por qué el modelo de `carpeta` no se puede usar (`None` si se puede): falta un archivo del contrato, un JSON no
    se puede leer o `preproceso.json` está incompleto o pide algo que la app no sabe hacer (M8 de la auditoría)."""
    faltan = [archivo for archivo in ARCHIVOS_MODELO if not (carpeta / archivo).is_file()]
    if faltan:
        return f"falta {', '.join(faltan)}"
    try:
        clases = _leer_json(carpeta / "clases.json")
        preproceso = _leer_json(carpeta / "preproceso.json")
    except (OSError, ValueError) as error:
        return f"JSON ilegible: {error}"
    if not isinstance(clases, list) or not clases:
        return "clases.json no es una lista de clases"
    if not isinstance(preproceso, dict) or (incompletas := [clave for clave in CLAVES_PREPROCESO if clave not in preproceso]):
        return f"a preproceso.json le falta {', '.join(incompletas) if isinstance(preproceso, dict) else 'todo'}"
    try:
        rostros.validar_preproceso(preproceso)
    except ApiError as error:
        return error.mensaje
    return None


def _modelo_en_disco(carpeta: Path) -> dict:
    try:
        metricas = _leer_json(carpeta / "metricas.json")
        if not isinstance(metricas, dict):
            raise ValueError("no es un objeto")
    except (OSError, ValueError) as error:
        metricas, motivo = {}, f"metricas.json ilegible: {error}"
    else:
        motivo = _motivo_no_disponible(carpeta)
    try:
        clases = _leer_json(carpeta / "clases.json")
    except (OSError, ValueError):
        clases = []
    return {
        "nombre": carpeta.name,
        "arquitectura": metricas.get("arquitectura"),
        "disponible": motivo is None,
        "motivo": motivo,
        "clases": clases if isinstance(clases, list) else [],
        "metricas": {"accuracy": metricas.get("accuracy"), "f1_macro": metricas.get("f1_macro"),
                     "f1_macro_validacion": (metricas.get("validacion") or {}).get("f1_macro"),
                     "ms_por_imagen": metricas.get("ms_por_imagen")},
        "advertencia": metricas.get("advertencia") or (AVISO_DESARROLLO if carpeta.name.endswith("_desarrollo") else None),
    }


def modelos_en_disco() -> list[dict]:
    """Modelos de `modelos/<nombre>/` con su `metricas.json`; `disponible` si están los 4 archivos del contrato y se
    pueden leer (si no, `motivo` dice por qué: una carpeta dañada no rompe el catálogo ni a los demás modelos, M8).
    `advertencia` es la de `metricas.json` (p. ej. los provisionales de FER-2013) o `None`. Una carpeta `*_desarrollo` siempre
    lleva advertencia, aunque su `metricas.json` no la traiga (editado a mano o exportado antes de A1), igual que en `paper.py`."""
    if not DIR_MODELOS.is_dir():
        return []
    return [_modelo_en_disco(carpeta)
            for carpeta in sorted(ruta for ruta in DIR_MODELOS.iterdir() if (ruta / "metricas.json").is_file())]


def predeterminado(modelos: list[dict]) -> str | None:
    """El disponible y sin `advertencia` con mayor F1 macro de **validación** (A1 de la auditoría del 2026-11-21).

    Elegir por la prueba la usaría para seleccionar, y un modelo de desarrollo (FER-2013) nunca debe quedar elegido sin
    pedirlo: si solo hay modelos con advertencia, no hay predeterminado y hay que nombrar el modelo (o responde 503). Un modelo
    sin F1 de validación tampoco lo es: tratarlo como 0.0 lo dejaría elegido sin base cuando es el único."""
    candidatos = [modelo for modelo in modelos if puede_ser_predeterminado(modelo)]
    if not candidatos:
        return None
    return max(candidatos, key=lambda modelo: modelo["metricas"]["f1_macro_validacion"])["nombre"]


def catalogo() -> dict:
    """Cuerpo de `GET /api/vision/modelos`."""
    activo = proveedor_clasificacion()
    modelos = [dict(modelo) for modelo in MODELOS_MOCK] if activo == "mock" else modelos_en_disco()
    return {"proveedor": activo, "predeterminado": predeterminado(modelos), "modelos": modelos}


# ------------------------------------------------------------------ clasificación (/clasificar y /video)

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


_SESIONES: dict[tuple[str, int], object] = {}  # (ruta, mtime) → InferenceSession: se carga una vez por archivo


def _sesion(ruta: Path):
    clave = (str(ruta), ruta.stat().st_mtime_ns)
    if clave not in _SESIONES:
        import onnxruntime as ort
        try:
            _SESIONES[clave] = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        except Exception as error:  # archivo dañado o incompleto
            raise ApiError(500, "ERROR_INTERNO", f"No se pudo cargar el modelo de visión '{ruta.parent.name}'.") from error
    return _SESIONES[clave]


def softmax(logits: np.ndarray) -> np.ndarray:
    exponentes = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponentes / exponentes.sum(axis=1, keepdims=True)


class ClasificadorPropio:
    def __init__(self, info: dict):
        self.nombre, self.clases = info["nombre"], info["clases"]
        self.carpeta = DIR_MODELOS / info["nombre"]
        self.preproceso = _leer_json(self.carpeta / "preproceso.json")
        rostros.validar_preproceso(self.preproceso)

    def puntajes(self, imagenes: list) -> list[dict[str, float]]:
        """Probabilidades de cada imagen (ya recortada) en el orden de `clases.json`. Con `tta` en preproceso.json, el
        promedio de las probabilidades de sus vistas (la imagen y su espejo), en una sola llamada al modelo."""
        sesion = _sesion(self.carpeta / "modelo.onnx")
        entrada = rostros.vistas(rostros.preprocesar(imagenes, self.preproceso), self.preproceso)
        logits = sesion.run(None, {sesion.get_inputs()[0].name: entrada})[0]
        if logits.shape != (len(entrada), len(self.clases)):
            raise ApiError(500, "ERROR_INTERNO", f"El modelo '{self.nombre}' devolvió {logits.shape[1:]} salidas "
                           f"y clases.json tiene {len(self.clases)} clases.")
        probabilidades = softmax(logits.astype(np.float64)).reshape(-1, len(imagenes), len(self.clases)).mean(axis=0)
        return [{clase: float(fila[indice]) for indice, clase in enumerate(self.clases)} for fila in probabilidades]

    def _clasificar_imagen(self, imagen, recortar_rostro: bool) -> dict:
        """`rostro`, `clase`, `confianza` y `puntajes` de una imagen PIL (todo `None` / `{}` si no hay rostro)."""
        rostro = None
        if recortar_rostro:
            detectados = rostros.detectar(imagen)
            if not detectados:
                return {"rostro": None, "clase": None, "confianza": None, "puntajes": {}}
            rostro = rostros.mas_grande(detectados)
            imagen = rostros.recortar(imagen, rostro, self.preproceso["recorte_margen"])
        puntajes = self.puntajes([imagen])[0]
        clase = max(self.clases, key=lambda nombre: puntajes[nombre])
        return {"rostro": rostro, "clase": clase, "confianza": puntajes[clase], "puntajes": puntajes}

    def clasificar(self, contenido: bytes, recortar_rostro: bool) -> dict:
        return {"modelo": self.nombre, **self._clasificar_imagen(rostros.abrir(contenido), recortar_rostro)}

    def clasificar_video(self, contenido: bytes, cada_n: int) -> dict:
        """El rostro más grande de uno de cada `cada_n` cuadros. Los tiempos cuentan detección + clasificación, no la
        decodificación del video (contrato §5)."""
        lectura = video.Lectura()
        cuadros, tiempos, resumen = [], [], {}
        for indice, imagen in video.cuadros(contenido, cada_n, lectura):
            inicio = time.perf_counter()
            resultado = self._clasificar_imagen(imagen, recortar_rostro=True)
            tiempos.append(time.perf_counter() - inicio)
            cuadros.append({"indice": indice, "t_seg": lectura.t_seg(indice), "rostro": resultado["rostro"],
                            "clase": resultado["clase"], "confianza": resultado["confianza"]})
            clave = resultado["clase"] or "sin_rostro"
            resumen[clave] = resumen.get(clave, 0) + 1
        segundos = sum(tiempos)
        return {"modelo": self.nombre, "fps_origen": lectura.fps_origen, "frames_total": lectura.total,
                "frames_procesados": len(cuadros),
                "fps_inferencia": round(len(cuadros) / segundos, 1) if segundos > 0 else 0.0,
                "latencia_ms_media": round(statistics.fmean(tiempos) * 1000, 1),
                "cuadros": cuadros, "resumen": resumen}


def clasificador(activo: str, nombre: str | None) -> ClasificadorImagen:
    """Clasificador `nombre` (o el predeterminado). 404 si no existe; 503 si no hay modelos propios disponibles."""
    if activo == "mock":
        modelos, implementacion = MODELOS_MOCK, ClasificadorMock
    else:
        modelos, implementacion = modelos_en_disco(), ClasificadorPropio
    nombre = nombre or predeterminado(modelos)
    if nombre is None:
        excluidos = [modelo["nombre"] for modelo in modelos if modelo["disponible"]]
        if excluidos:
            raise ApiError(503, "MODELO_NO_ENTRENADO", "Ningún modelo de visión puede ser el predeterminado (de desarrollo "
                           f"o sin F1 de validación: {', '.join(excluidos)}); nómbrelo para usarlo.", {"proveedor": activo})
        raise ApiError(503, "MODELO_NO_ENTRENADO", "No hay modelos de visión propios descargados en "
                       f"{DIR_MODELOS} (o use PROVEEDOR_VISION=mock).", {"proveedor": activo})
    info = next((modelo for modelo in modelos if modelo["nombre"] == nombre), None)
    if info is None:
        raise ApiError(404, "NO_ENCONTRADO", f"No existe el modelo de visión '{nombre}'.")
    if not info["disponible"]:
        raise ApiError(503, "MODELO_NO_ENTRENADO", f"El modelo de visión '{nombre}' no se puede usar "
                       f"({info.get('motivo') or 'no está descargado'}).", {"proveedor": activo, "motivo": info.get("motivo")})
    return implementacion(info)
