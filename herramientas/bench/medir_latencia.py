"""Mide la latencia de inferencia en este equipo y la guarda en `herramientas/bench/latencia.json` (A-07).

    python herramientas/bench/medir_latencia.py --voz propio --vision propio
    python herramientas/bench/medir_latencia.py --voz propio --vision mock --video mi_video.mp4

Llama a los endpoints reales dentro del mismo proceso (TestClient, sin servidor ni red) con las muestras del repositorio:
- `voz.transcribir`: la muestra de voz repetida hasta 5 s y hasta 15 s (el máximo). Objetivo del enunciado: < 5 s para 5 s.
- `vision.clasificar` y `vision.emocion`: `vision_facial/muestras/rostro.jpg` (ms por imagen).
- `vision.video`: solo con `--video`, porque el repositorio no trae un video. Objetivo: ≥ 5 FPS (`fps_inferencia`).

La cifra es `latencia_ms` de la respuesta (solo la inferencia, como `GET /api/metricas/latencia`); además se guarda la de
ida y vuelta medida aquí. Se descartan las primeras `--calentamiento` llamadas (cargar el modelo, cachés). Un proveedor
que responde error (p. ej. `propio` sin modelo descargado, 503) queda en `omitidas` con su motivo.
Con `--vision azure_gemini` cada llamada gasta cuota gratuita de Azure y Gemini: usar pocas repeticiones.
"""
import argparse
import io
import json
import os
import platform
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy

RAIZ = Path(__file__).resolve().parents[2]
BACKEND = RAIZ / "backend"
SALIDA = Path(__file__).parent / "latencia.json"
MUESTRA_VOZ = BACKEND / "features" / "asistente_voz" / "muestras" / "comando_bitcoin.wav"
MUESTRA_ROSTRO = BACKEND / "features" / "vision_facial" / "muestras" / "rostro.jpg"
OBJETIVO_AUDIO_MS = 5000
OBJETIVO_FPS = 5.0


def wav_de_duracion(ruta: Path, segundos: float) -> bytes:
    """La muestra repetida (o recortada) hasta durar exactamente `segundos`."""
    with wave.open(str(ruta)) as entrada:
        parametros = entrada.getparams()
        muestras = numpy.frombuffer(entrada.readframes(entrada.getnframes()), dtype=numpy.int16)
    total = int(round(segundos * parametros.framerate))
    repetida = numpy.resize(muestras, total)
    salida = io.BytesIO()
    with wave.open(salida, "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(parametros.framerate)
        archivo.writeframes(repetida.tobytes())
    return salida.getvalue()


def resumir(valores: list[float]) -> dict:
    return {"n": len(valores), "mediana_ms": round(float(numpy.median(valores)), 1),
            "p95_ms": round(float(numpy.percentile(valores, 95)), 1),
            "min_ms": round(min(valores), 1), "max_ms": round(max(valores), 1)}


def medir(cliente, operacion: str, entrada: str, peticion, repeticiones: int, calentamiento: int) -> dict:
    """Ejecuta `peticion()` calentamiento + repeticiones veces. Devuelve la medición o, si falla, `{"omitida": motivo}`."""
    servidor, ida_y_vuelta, ultima = [], [], None
    for vuelta in range(calentamiento + repeticiones):
        inicio = time.perf_counter()
        respuesta = peticion()
        transcurrido = (time.perf_counter() - inicio) * 1000
        if respuesta.status_code != 200:
            error = respuesta.json().get("error", {})
            mensaje = str(error.get("mensaje")).replace(str(RAIZ) + os.sep, "")  # sin la ruta de este equipo
            return {"operacion": operacion, "entrada": entrada, "omitida": f"{respuesta.status_code} {error.get('codigo')}: {mensaje}"}
        ultima = respuesta.json()
        if vuelta >= calentamiento:
            ida_y_vuelta.append(transcurrido)
            if ultima.get("latencia_ms") is not None:
                servidor.append(ultima["latencia_ms"])
    medicion = {"operacion": operacion, "proveedor": ultima.get("proveedor"), "entrada": entrada,
                **resumir(servidor or ida_y_vuelta), "ida_y_vuelta": resumir(ida_y_vuelta)}
    if not servidor:
        medicion["nota"] = "la respuesta no trae latencia_ms: la cifra principal es la de ida y vuelta"
    return medicion


def equipo() -> dict:
    datos = {"sistema": f"{platform.system()} {platform.release()} ({platform.version()})",
             "procesador": platform.processor() or platform.machine(), "hilos_logicos": os.cpu_count(),
             "python": platform.python_version()}
    try:
        import onnxruntime
        datos["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass
    return datos


def correr(voz: str, vision: str, repeticiones: int, calentamiento: int, video: Path | None) -> dict:
    os.environ["PROVEEDOR_VOZ"], os.environ["PROVEEDOR_VISION"] = voz, vision
    sys.path.insert(0, str(BACKEND))
    from fastapi.testclient import TestClient

    import main

    cliente = TestClient(main.app)
    rostro = MUESTRA_ROSTRO.read_bytes()
    pruebas = []
    for segundos in (5, 15):
        audio = wav_de_duracion(MUESTRA_VOZ, segundos)
        pruebas.append(("voz.transcribir", f"audio de {segundos} s", lambda audio=audio: cliente.post(
            "/api/voz/transcribir", files={"audio": ("audio.wav", audio, "audio/wav")})))
    pruebas.append(("vision.clasificar", "rostro.jpg", lambda: cliente.post(
        "/api/vision/clasificar", files={"imagen": ("rostro.jpg", rostro, "image/jpeg")})))
    pruebas.append(("vision.emocion", "rostro.jpg", lambda: cliente.post(
        "/api/vision/emocion", files={"imagen": ("rostro.jpg", rostro, "image/jpeg")})))

    mediciones, omitidas = [], []
    for operacion, entrada, peticion in pruebas:
        resultado = medir(cliente, operacion, entrada, peticion, repeticiones, calentamiento)
        (omitidas if "omitida" in resultado else mediciones).append(resultado)
        print(json.dumps(resultado, ensure_ascii=False), flush=True)

    if video is None:
        omitidas.append({"operacion": "vision.video", "omitida": "sin --video (el repositorio no trae un video de muestra)"})
    else:
        contenido, tipo = video.read_bytes(), "video/mp4" if video.suffix.lower() == ".mp4" else "video/webm"
        fps = []

        def peticion_video():
            respuesta = cliente.post("/api/vision/video", files={"video": (video.name, contenido, tipo)})
            if respuesta.status_code == 200:
                fps.append(respuesta.json()["fps_inferencia"])
            return respuesta

        resultado = medir(cliente, "vision.video", video.name, peticion_video, max(1, repeticiones // 4), 1)
        if "omitida" in resultado:
            omitidas.append(resultado)
        else:
            medidos = fps[1:]  # sin el calentamiento
            resultado["fps_inferencia"] = {"mediana": round(float(numpy.median(medidos)), 1), "min": round(min(medidos), 1)}
            resultado["cumple_5_fps"] = resultado["fps_inferencia"]["min"] >= OBJETIVO_FPS
            mediciones.append(resultado)
        print(json.dumps(resultado, ensure_ascii=False), flush=True)

    for medicion in mediciones:
        if medicion["operacion"] == "voz.transcribir" and medicion["entrada"] == "audio de 5 s":
            medicion["cumple_menos_de_5_s"] = medicion["p95_ms"] < OBJETIVO_AUDIO_MS
    return {"fecha": datetime.now().isoformat(timespec="seconds"), "equipo": equipo(),
            "proveedores": {"voz": voz, "vision": vision}, "repeticiones": repeticiones, "calentamiento": calentamiento,
            "mediciones": mediciones, "omitidas": omitidas}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--voz", choices=["azure", "propio", "mock"], default="propio")
    argumentos.add_argument("--vision", choices=["azure_gemini", "propio", "mock"], default="propio")
    argumentos.add_argument("--repeticiones", type=int, default=20)
    argumentos.add_argument("--calentamiento", type=int, default=2)
    argumentos.add_argument("--video", type=Path, default=None)
    argumentos.add_argument("--salida", type=Path, default=SALIDA)
    opciones = argumentos.parse_args()

    resultado = correr(opciones.voz, opciones.vision, opciones.repeticiones, opciones.calentamiento, opciones.video)
    opciones.salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Escrito en {opciones.salida}")


if __name__ == "__main__":
    main()
