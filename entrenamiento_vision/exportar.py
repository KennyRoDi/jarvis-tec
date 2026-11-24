"""Exporta un modelo entrenado por `train.py` al contrato de archivos de la app (V-03).

Lee `salidas/<fuente>/<arquitectura>/` (`modelo.pt` + `metricas.json`) y escribe en
`backend/features/vision_facial/modelos/<nombre>/`:

- `modelo.onnx`      entrada `float32[N, 3, H, W]` ya normalizada (N dinámico), salida logits `[N, C]`
- `clases.json`      clases en el orden de la salida
- `preproceso.json`  tamaño, media, desviación, interpolación y margen de recorte del rostro
- `metricas.json`    métricas de prueba en el primer nivel (las lee `GET /api/vision/modelos`), `ms_por_imagen`
                     con ONNX Runtime en CPU en esta máquina y la huella del manifiesto

Antes de escribir comprueba que PyTorch y ONNX Runtime dan los mismos logits (tolerancia `TOLERANCIA`); si no, falla.

    python entrenamiento_vision/exportar.py --fuente propio --arquitectura mobilenet_v3
    python entrenamiento_vision/exportar.py --fuente fer2013 --arquitectura mobilenet_v3   # provisional, de desarrollo
"""
import argparse
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import datos
import modelos
import recortar
import train

CARPETA = Path(__file__).resolve().parent
SALIDAS = CARPETA / "salidas"
DESTINO = CARPETA.parent / "backend" / "features" / "vision_facial" / "modelos"
TOLERANCIA = 1e-4
RECORTE_MARGEN = recortar.MARGEN   # el mismo margen con que recortar.py preparó las fotos de entrenamiento (C1)
OPSET = 18


def cargar(carpeta: Path) -> tuple[torch.nn.Module, dict]:
    """Modelo en modo evaluación y su `metricas.json` de `train.py`."""
    resumen = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
    modelo = modelos.construir(resumen["config"]["arquitectura"], len(datos.CLASES), preentrenado=False)
    modelo.load_state_dict(torch.load(carpeta / "modelo.pt", map_location="cpu", weights_only=True))
    return modelo.eval(), resumen


def a_onnx(modelo: torch.nn.Module, tamano: int, ruta: Path) -> None:
    """Exportación con lote dinámico; un solo archivo (sin `.onnx.data` aparte)."""
    entrada = torch.randn(2, 3, tamano, tamano)
    lote = torch.export.Dim("lote", min=1, max=256)
    programa = torch.onnx.export(modelo, (entrada,), dynamic_shapes={"x": {0: lote}}, input_names=["entrada"],
                                 output_names=["logits"], opset_version=OPSET, dynamo=True)
    programa.save(str(ruta), external_data=False)


def sesion(ruta: Path):
    import onnxruntime as ort
    opciones = ort.SessionOptions()
    opciones.log_severity_level = 3
    return ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])


def diferencia_maxima(modelo: torch.nn.Module, ruta: Path, tamano: int, lotes=(1, 5), semilla: int = 0) -> float:
    """Mayor |logit PyTorch − logit ONNX| sobre entradas aleatorias de varios tamaños de lote."""
    generador = torch.Generator().manual_seed(semilla)
    onnx = sesion(ruta)
    peor = 0.0
    with torch.no_grad():
        for lote in lotes:
            entrada = torch.randn(lote, 3, tamano, tamano, generator=generador)
            esperado = modelo(entrada).numpy()
            obtenido = onnx.run(None, {"entrada": entrada.numpy()})[0]
            if obtenido.shape != esperado.shape:
                raise ValueError(f"Forma ONNX {obtenido.shape} distinta de PyTorch {esperado.shape}.")
            peor = max(peor, float(np.abs(obtenido - esperado).max()))
    return peor


def latencia_onnx(ruta: Path, tamano: int, repeticiones: int = 50, vistas: int = 1) -> float:
    """Mediana de ms por imagen con ONNX Runtime en CPU, tras 5 de calentamiento. El lote es de `vistas` (2 con TTA: la
    imagen y su espejo en una sola llamada, como `ClasificadorPropio.puntajes`)."""
    onnx = sesion(ruta)
    entrada = np.random.default_rng(0).standard_normal((vistas, 3, tamano, tamano)).astype(np.float32)
    tiempos = []
    for repeticion in range(repeticiones + 5):
        inicio = time.perf_counter()
        onnx.run(None, {"entrada": entrada})
        if repeticion >= 5:
            tiempos.append((time.perf_counter() - inicio) * 1000)
    return round(statistics.median(tiempos), 2)


def vistas(config: dict) -> list[str]:
    """Las versiones de cada imagen que promedia la app (`rostros.VISTAS`): las del entrenamiento (`Config.tta`). Un
    `metricas.json` anterior a la TTA no trae `tta` y se predijo sin ella."""
    return ["original", "espejo"] if config.get("tta") else ["original"]


def preproceso(tamano: int, tta: list[str] | None = None) -> dict:
    """Lo mismo que `train.transformaciones(entrenamiento=False)`: RGB, redimensión bilineal a `tamano`, [0, 1], normalizar."""
    return {"tamano": [tamano, tamano], "media": list(modelos.MEDIA), "desviacion": list(modelos.DESVIACION),
            "interpolacion": "bilineal", "canales": "RGB", "escala": 1 / 255, "recorte_margen": RECORTE_MARGEN,
            "tta": list(tta or ["original"])}


def huella_entrenamiento(resumen: dict) -> str | None:
    """La huella de los datos **con que se entrenó** (la guarda `train.py`), no la del manifiesto actual (M5). Si el
    manifiesto o los recortes cambiaron desde entonces, el modelo ya no describe esos datos: no se exporta."""
    if resumen["fuente"] != "propio":
        return None
    entrenada = resumen.get("manifiesto_sha256")
    if entrenada is None:
        raise ValueError("metricas.json no tiene `manifiesto_sha256`: volver a entrenar con este train.py.")
    actual = train.huella_datos()
    if actual is not None and actual != entrenada:
        raise ValueError(f"Los datos cambiaron desde el entrenamiento (huella {entrenada} contra {actual} ahora): "
                         "volver a entrenar antes de exportar.")
    return entrenada


def metricas_app(resumen: dict, ms_por_imagen: float, diferencia: float, manifiesto: str | None) -> dict:
    prueba = resumen["prueba"]
    salida = {
        "arquitectura": resumen["arquitectura"],
        "fuente": resumen["fuente"],
        "accuracy": prueba["accuracy"],
        "f1_macro": prueba["f1_macro"],
        "ms_por_imagen": ms_por_imagen,
        "ms_por_imagen_equipo": f"ONNX Runtime CPU, {platform.processor() or platform.machine()}, {platform.system()}",
        "por_clase": prueba["por_clase"],
        "matriz_confusion": prueba["matriz_confusion"],
        "orden_clases": prueba["orden_clases"],
        "validacion": resumen["validacion"],
        "semilla": resumen["config"]["semilla"],
        "config": resumen["config"],
        "imagenes": resumen["imagenes"],
        "manifiesto_sha256": manifiesto,
        "onnx": {"opset": OPSET, "diferencia_maxima_torch": diferencia, "tolerancia": TOLERANCIA},
    }
    for clave in ("validacion_por_persona", "advertencia", "origen_datos", "robustez"):
        if clave in resumen:
            salida[clave] = resumen[clave]
    return salida


def exportar(origen: Path, destino: Path) -> dict:
    """Escribe el contrato en `destino` solo si la paridad PyTorch–ONNX se cumple. Devuelve el `metricas.json` escrito."""
    modelo, resumen = cargar(origen)
    if resumen["prueba"]["orden_clases"] != list(datos.CLASES):
        raise ValueError(f"Orden de clases del entrenamiento {resumen['prueba']['orden_clases']} distinto de {datos.CLASES}.")
    tamano = resumen["config"]["tamano"]
    with tempfile.TemporaryDirectory() as temporal:
        ruta = Path(temporal) / "modelo.onnx"
        a_onnx(modelo, tamano, ruta)
        diferencia = diferencia_maxima(modelo, ruta, tamano)
        if not diferencia <= TOLERANCIA:
            raise ValueError(f"ONNX difiere de PyTorch en {diferencia:.2e} (> {TOLERANCIA:.0e}); no se exporta.")
        tta = vistas(resumen["config"])
        salida = metricas_app(resumen, latencia_onnx(ruta, tamano, vistas=len(tta)), round(diferencia, 8),
                              huella_entrenamiento(resumen))
        destino.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ruta, destino / "modelo.onnx")
    escribir = {"clases.json": list(datos.CLASES), "preproceso.json": preproceso(tamano, tta), "metricas.json": salida}
    for nombre, contenido in escribir.items():
        (destino / nombre).write_text(json.dumps(contenido, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return salida


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fuente", choices=("propio", "fer2013"), required=True)
    parser.add_argument("--arquitectura", choices=tuple(modelos.ARQUITECTURAS), required=True)
    parser.add_argument("--origen", type=Path, default=None, help="por defecto salidas/<fuente>/<arquitectura>/")
    parser.add_argument("--nombre", default=None,
                        help="carpeta en modelos/; por defecto <arquitectura> (propio) o <arquitectura>_fer2013_desarrollo")
    parser.add_argument("--destino", type=Path, default=DESTINO)
    args = parser.parse_args(argumentos)

    origen = args.origen or SALIDAS / args.fuente / args.arquitectura
    nombre = args.nombre or (args.arquitectura if args.fuente == "propio" else f"{args.arquitectura}_fer2013_desarrollo")
    salida = exportar(origen, args.destino / nombre)
    print(f"{nombre}: accuracy {salida['accuracy']}, F1 macro {salida['f1_macro']}, {salida['ms_por_imagen']} ms/imagen "
          f"(ONNX CPU), diferencia con PyTorch {salida['onnx']['diferencia_maxima_torch']:.1e} → {args.destino / nombre}")
    if "advertencia" in salida:
        print(f"AVISO: {salida['advertencia']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
