"""Latencia de los modelos de voz candidatos, **sin entrenar**, en el equipo de la demo (semana 1 del backlog).

La velocidad de una red depende de su arquitectura y tamaño, no de lo que aprendió: se puede medir con los pesos
preentrenados y una capa CTC al azar antes de invertir una semana en entrenar. El enunciado (§3.4) exige transcribir
un audio corto en menos de 5 s; aquí se mide con 3, 5 y 10 s de audio real del conjunto (validación), con PyTorch
(como se entrena) y con ONNX Runtime (como lo usará la app, A-05).

    python entrenamiento_voz/medir_latencia.py                        # XLS-R 300M y wav2vec2-base
    python entrenamiento_voz/medir_latencia.py --modelos facebook/wav2vec2-base --repeticiones 5

Necesita `torch`, `transformers`, `onnx`, `onnxscript` y `onnxruntime` (ver `requirements.txt`) y los WAV de
`datos/crudos/`. Los modelos se descargan de Hugging Face la primera vez; los ONNX quedan en `salidas/` (no versionado).
Escribe `latencia_sin_entrenar.json`.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
import wave
from datetime import date
from pathlib import Path

import numpy

CARPETA = Path(__file__).resolve().parent
CARPETA_AUDIOS = CARPETA / "datos" / "crudos"
ARCHIVO_TRANSCRIPCIONES = CARPETA / "datos" / "transcripciones.csv"
CARPETA_SALIDAS = CARPETA / "salidas" / "latencia"
SALIDA = CARPETA / "latencia_sin_entrenar.json"

FRECUENCIA = 16_000
MODELOS = ("facebook/wav2vec2-xls-r-300m", "facebook/wav2vec2-base")
DURACIONES_S = (3.0, 5.0, 10.0)
LIMITE_S = 5.0  # enunciado §3.4: audio corto en menos de 5 s
TAMANO_VOCABULARIO = 30  # blank + espacio + 26 letras + margen: la capa CTC al azar tiene el tamaño real
CALENTAMIENTO = 2


def audio_de_prueba(segundos: float) -> numpy.ndarray:
    """Audios de validación seguidos hasta `segundos` (voz real, no ruido), como float32 en [-1, 1]."""
    with ARCHIVO_TRANSCRIPCIONES.open(encoding="utf-8", newline="") as archivo:
        nombres = sorted(fila["archivo"] for fila in csv.DictReader(archivo) if fila["particion"] == "validacion")
    necesarias = int(segundos * FRECUENCIA)
    partes, total = [], 0
    while total < necesarias:
        for nombre in nombres:
            with wave.open(str(CARPETA_AUDIOS / nombre)) as audio:
                muestras = numpy.frombuffer(audio.readframes(audio.getnframes()), dtype=numpy.int16)
            partes.append(muestras.astype(numpy.float32) / 32_768)
            total += len(muestras)
            if total >= necesarias:
                break
    return numpy.concatenate(partes)[:necesarias]


def normalizar_onda(onda: numpy.ndarray) -> numpy.ndarray:
    """Media cero y varianza uno, como el extractor de características de wav2vec2 (se cuenta en la latencia)."""
    return ((onda - onda.mean()) / numpy.sqrt(onda.var() + 1e-7)).astype(numpy.float32)


def resumen(tiempos_s: list[float]) -> dict:
    ordenados = sorted(tiempos_s)
    percentil_95 = ordenados[min(len(ordenados) - 1, round(0.95 * (len(ordenados) - 1)))]
    return {"mediana_s": round(statistics.median(ordenados), 4), "p95_s": round(percentil_95, 4),
            "minimo_s": round(ordenados[0], 4), "maximo_s": round(ordenados[-1], 4), "n": len(ordenados)}


def cronometrar(funcion, repeticiones: int) -> list[float]:
    for _ in range(CALENTAMIENTO):
        funcion()
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - inicio)
    return tiempos


def cargar_modelo(nombre: str):
    import torch
    from transformers import Wav2Vec2ForCTC

    torch.manual_seed(0)
    modelo = Wav2Vec2ForCTC.from_pretrained(nombre, vocab_size=TAMANO_VOCABULARIO, ignore_mismatched_sizes=True)
    return modelo.eval()


def exportar_onnx(modelo, nombre: str) -> Path:
    """ONNX con el eje del tiempo dinámico (un archivo por modelo; se reutiliza si ya existe)."""
    import torch

    ruta = CARPETA_SALIDAS / (nombre.replace("/", "__") + ".onnx")
    if ruta.exists():
        return ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ejemplo = torch.zeros(1, FRECUENCIA * 2)
    torch.onnx.export(modelo, (ejemplo,), str(ruta), input_names=["onda"], output_names=["logits"],
                      dynamic_axes={"onda": {1: "muestras"}, "logits": {1: "cuadros"}}, opset_version=17, dynamo=False)
    return ruta


def medir_modelo(nombre: str, repeticiones: int) -> dict:
    import onnxruntime
    import torch

    print(f"\n== {nombre}", flush=True)
    modelo = cargar_modelo(nombre)
    parametros = sum(parametro.numel() for parametro in modelo.parameters())
    ruta_onnx = exportar_onnx(modelo, nombre)
    sesion = onnxruntime.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
    resultado = {"parametros_millones": round(parametros / 1e6, 1),
                 "onnx_mb": round(sum(archivo.stat().st_size for archivo in ruta_onnx.parent.glob(ruta_onnx.stem + "*")) / 2**20, 1),
                 "por_duracion": {}}
    for segundos in DURACIONES_S:
        onda = audio_de_prueba(segundos)

        def con_pytorch():
            with torch.inference_mode():
                modelo(torch.from_numpy(normalizar_onda(onda))[None]).logits.argmax(-1)

        def con_onnx():
            sesion.run(None, {"onda": normalizar_onda(onda)[None]})[0].argmax(-1)

        medidas = {"pytorch": resumen(cronometrar(con_pytorch, repeticiones)),
                   "onnxruntime": resumen(cronometrar(con_onnx, repeticiones))}
        for motor, valores in medidas.items():
            valores["cumple_5_s"] = valores["p95_s"] < LIMITE_S
            valores["factor_tiempo_real"] = round(valores["mediana_s"] / segundos, 3)
        resultado["por_duracion"][f"{segundos:g}"] = medidas
        print(f"  {segundos:>4g} s de audio: PyTorch {medidas['pytorch']['mediana_s']:.3f} s "
              f"(p95 {medidas['pytorch']['p95_s']:.3f}) · ONNX {medidas['onnxruntime']['mediana_s']:.3f} s "
              f"(p95 {medidas['onnxruntime']['p95_s']:.3f})", flush=True)
    return resultado


def equipo() -> dict:
    import onnxruntime
    import torch
    import transformers

    return {"sistema": f"{platform.system()} {platform.release()}", "procesador": platform.processor(),
            "nucleos_logicos": os.cpu_count(), "hilos_torch": torch.get_num_threads(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__, "onnxruntime": onnxruntime.__version__}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--modelos", nargs="+", default=list(MODELOS))
    argumentos.add_argument("--repeticiones", type=int, default=10)
    opciones = argumentos.parse_args()

    informe = {
        "descripcion": "Latencia de inferencia en CPU sin entrenar (pesos preentrenados + capa CTC al azar). Incluye "
                       "normalizar la onda y la decodificación voraz (argmax); no incluye convertir el audio a WAV.",
        "fecha": date.today().isoformat(),
        "equipo": equipo(),
        "audio": "audios de validación seguidos hasta la duración indicada",
        "repeticiones": opciones.repeticiones,
        "calentamiento": CALENTAMIENTO,
        "limite_s": LIMITE_S,
        "modelos": {nombre: medir_modelo(nombre, opciones.repeticiones) for nombre in opciones.modelos},
    }
    SALIDA.write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nGuardado en {SALIDA.name}")


if __name__ == "__main__":
    main()
