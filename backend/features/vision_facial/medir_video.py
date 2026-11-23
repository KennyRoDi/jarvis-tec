"""Mide el rendimiento de los modelos propios en el equipo de la demo y escribe `latencia.json` (V-06).

Para cada modelo descargado en `modelos/`:
- **Video**: `clasificar_video` sobre todos los cuadros del video, `repeticiones` veces (FPS de inferencia, contrato §5).
- **Cámara en vivo**: cada cuadro del video como JPEG por `POST /api/vision/clasificar` (lo que hace la interfaz con la
  cámara), con la latencia del servidor; `fps_camara` = 1000 / media. No incluye la red ni la captura del navegador.
- **Clasificación**: el primer cuadro por `/clasificar` con `recortar_rostro=false`, `REPETICIONES_CLASIFICACION`
  veces: preproceso + ONNX sin YuNet. Es la columna "ms/img" del paper, medida aquí y no donde se exportó (M1).

    cd backend && python -m features.vision_facial.medir_video ruta/al/video.mp4
    cd backend && python -m features.vision_facial.medir_video video.mp4 --salida ../entrenamiento_vision/latencia.json
"""
import argparse
import hashlib
import io
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

FPS_MINIMO = 5.0  # el enunciado
REPETICIONES_CLASIFICACION = 50
SALIDA = Path(__file__).resolve().parents[3] / "entrenamiento_vision" / "latencia.json"


def _p95(valores: list[float]) -> float:
    return valores[0] if len(valores) == 1 else statistics.quantiles(valores, n=100, method="inclusive")[94]


def equipo() -> dict:
    import cv2
    import onnxruntime
    return {"sistema": platform.platform(), "procesador": platform.processor() or platform.machine(),
            "nucleos": os.cpu_count(), "python": platform.python_version(),
            "onnxruntime": onnxruntime.__version__, "opencv": cv2.__version__}


def jpegs(contenido: bytes, cada_n: int) -> list[bytes]:
    from features.vision_facial import video
    salida = []
    for _, imagen in video.cuadros(contenido, cada_n, video.Lectura()):
        buffer = io.BytesIO()
        imagen.save(buffer, format="JPEG", quality=90)
        salida.append(buffer.getvalue())
    return salida


def subir_video(cliente, contenido: bytes, nombre: str) -> dict:
    tipo = "video/webm" if contenido.startswith(b"\x1a\x45\xdf\xa3") else "video/mp4"
    respuesta = cliente.post("/api/vision/video", files={"video": ("v", contenido, tipo)}, data={"modelo": nombre})
    respuesta.raise_for_status()
    return respuesta.json()


def clasificacion_ms(cliente, nombre: str, jpeg: bytes) -> dict:
    """Latencia del servidor de solo preproceso + ONNX (sin detectar el rostro), en este equipo."""
    latencias = []
    for _ in range(REPETICIONES_CLASIFICACION):
        respuesta = cliente.post("/api/vision/clasificar", files={"imagen": ("c.jpg", jpeg, "image/jpeg")},
                                 data={"modelo": nombre, "recortar_rostro": "false"})
        respuesta.raise_for_status()
        latencias.append(respuesta.json()["latencia_ms"])
    return {"n": len(latencias), "mediana_ms": round(statistics.median(latencias), 2), "p95_ms": round(_p95(latencias), 2)}


def medir_modelo(cliente, nombre: str, contenido: bytes, repeticiones: int, cada_n_camara: int) -> dict:
    corridas = [subir_video(cliente, contenido, nombre) for _ in range(repeticiones)]
    latencias = []
    cuadros_camara = jpegs(contenido, cada_n_camara)
    for jpeg in cuadros_camara:
        respuesta = cliente.post("/api/vision/clasificar", files={"imagen": ("c.jpg", jpeg, "image/jpeg")},
                                 data={"modelo": nombre})
        respuesta.raise_for_status()
        latencias.append(respuesta.json()["latencia_ms"])
    fps = [corrida["fps_inferencia"] for corrida in corridas]
    ultima = corridas[-1]
    media_camara = statistics.fmean(latencias)
    return {
        "fps_inferencia": {"mediana": statistics.median(fps), "minimo": min(fps), "maximo": max(fps), "corridas": fps},
        "latencia_ms_media_video": statistics.median(corrida["latencia_ms_media"] for corrida in corridas),
        "frames_procesados": ultima["frames_procesados"], "resumen": ultima["resumen"],
        "camara": {"n": len(latencias), "media_ms": round(media_camara, 1),
                   "mediana_ms": round(statistics.median(latencias), 1), "p95_ms": round(_p95(latencias), 1),
                   "fps_camara": round(1000 / media_camara, 1)},
        "clasificacion": clasificacion_ms(cliente, nombre, cuadros_camara[0]),
        "cumple_5_fps": min(fps) >= FPS_MINIMO and 1000 / media_camara >= FPS_MINIMO,
    }


def medir(ruta_video: Path, repeticiones: int = 3, cada_n_camara: int = 1) -> dict:
    """Mide todos los modelos disponibles con `PROVEEDOR_VISION=propio` (lo restaura al terminar); no escribe en disco."""
    anterior = os.environ.get("PROVEEDOR_VISION")
    os.environ["PROVEEDOR_VISION"] = "propio"
    try:
        return _medir(ruta_video, repeticiones, cada_n_camara)
    finally:
        if anterior is None:
            os.environ.pop("PROVEEDOR_VISION", None)
        else:
            os.environ["PROVEEDOR_VISION"] = anterior


def _medir(ruta_video: Path, repeticiones: int, cada_n_camara: int) -> dict:
    from fastapi.testclient import TestClient

    from features.vision_facial import proveedores
    from main import app
    contenido = ruta_video.read_bytes()
    cliente = TestClient(app)
    disponibles = [modelo["nombre"] for modelo in proveedores.modelos_en_disco() if modelo["disponible"]]
    if not disponibles:
        raise SystemExit(f"No hay modelos propios descargados en {proveedores.DIR_MODELOS}.")
    origen = subir_video(cliente, contenido, disponibles[0])  # además calienta YuNet y la primera sesión
    return {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "equipo": equipo(),
        "video": {"archivo": ruta_video.name, "sha256": hashlib.sha256(contenido).hexdigest(),
                  "fps_origen": origen["fps_origen"], "frames_total": origen["frames_total"],
                  "duracion_seg": round(origen["frames_total"] / origen["fps_origen"], 2) if origen["fps_origen"] else None},
        "repeticiones": repeticiones, "fps_minimo": FPS_MINIMO,
        "modelos": {nombre: medir_modelo(cliente, nombre, contenido, repeticiones, cada_n_camara) for nombre in disponibles},
    }


def main(argumentos: list[str] | None = None) -> int:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("video", type=Path)
    lector.add_argument("--salida", type=Path, default=SALIDA)
    lector.add_argument("--repeticiones", type=int, default=3)
    lector.add_argument("--cada-n-camara", type=int, default=1, help="un cuadro de cada n para la medición de la cámara")
    opciones = lector.parse_args(argumentos)
    resultado = medir(opciones.video, opciones.repeticiones, opciones.cada_n_camara)
    opciones.salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for nombre, modelo in resultado["modelos"].items():
        print(f"{nombre}: video {modelo['fps_inferencia']['mediana']} FPS, cámara {modelo['camara']['fps_camara']} FPS, "
              f"cumple: {modelo['cumple_5_fps']}")
    print(f"Escrito {opciones.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
