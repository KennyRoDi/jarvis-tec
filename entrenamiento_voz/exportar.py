"""Exporta el modelo de voz entrenado al contrato de archivos de la app (A-05, `SPEC.md`).

    python entrenamiento_voz/exportar.py            # modelo B (xlsr), el elegido en A-03

Escribe en `backend/features/asistente_voz/modelos/ctc/`:
- `modelo.onnx`: onda normalizada float32[1, muestras] → log-probabilidades float32[1, cuadros, 28] (no versionado).
- `vocabulario.json`, `featurizador.json` y `metricas.json` (las de `resultados/<modelo>/` más la huella del ONNX).

Antes de dar por buena la exportación, transcribe las 20 frases de validación con ONNX Runtime y exige las mismas
transcripciones, el mismo CER y el mismo WER que dio PyTorch al entrenar (`metricas.json`).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy
import torch
from torch import nn

import ctc
import modelo_xlsr

CARPETA = Path(__file__).parent
CARPETA_RESULTADOS = CARPETA / "resultados"
CARPETA_PESOS = CARPETA / "salidas" / "modelos"
DESTINO = CARPETA.parent / "backend" / "features" / "asistente_voz" / "modelos" / "ctc"


class ConLogSoftmax(nn.Module):
    """El ONNX devuelve log-probabilidades (lo que pide el contrato), no logits."""

    def __init__(self, modelo: nn.Module):
        super().__init__()
        self.modelo = modelo

    def forward(self, onda: torch.Tensor) -> torch.Tensor:
        return self.modelo(onda).logits.float().log_softmax(dim=-1)


def cargar_xlsr(ruta_pesos: Path) -> nn.Module:
    modelo = modelo_xlsr.crear().cpu()
    modelo.load_state_dict(torch.load(ruta_pesos, map_location="cpu", weights_only=True))
    return modelo.eval()


def exportar_onnx(modelo: nn.Module, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ejemplo = torch.zeros(1, modelo_xlsr.FEATURIZADOR["frecuencia"] * 2)
    with torch.no_grad():
        torch.onnx.export(ConLogSoftmax(modelo), (ejemplo,), str(ruta), input_names=["onda"], output_names=["log_probs"],
                          dynamic_axes={"onda": {1: "muestras"}, "log_probs": {1: "cuadros"}}, opset_version=17, dynamo=False)


def huella(ruta: Path) -> str:
    sha = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(2**20), b""):
            sha.update(bloque)
    return sha.hexdigest()


def transcribir_onnx(sesion, onda: numpy.ndarray) -> str:
    entrada = modelo_xlsr.normalizar_onda(onda)[None, :]
    log_probs = sesion.run(None, {"onda": entrada})[0][0]
    return ctc.decodificar_voraz(log_probs.argmax(axis=-1))


def verificar(sesion, metricas: dict) -> dict:
    """Transcribe la validación con ONNX Runtime y la compara con lo que dio PyTorch al entrenar."""
    validacion = [ejemplo for ejemplo in ctc.cargar_ejemplos() if ejemplo.particion == "validacion"]
    esperadas = {fila["archivo"]: fila["transcripcion"] for fila in metricas["ejemplos_val"]}
    obtenidas = {ejemplo.archivo: transcribir_onnx(sesion, ejemplo.onda) for ejemplo in validacion}
    distintas = {archivo: (esperadas[archivo], texto) for archivo, texto in obtenidas.items() if texto != esperadas[archivo]}
    referencias = [ejemplo.texto for ejemplo in validacion]
    hipotesis = [obtenidas[ejemplo.archivo] for ejemplo in validacion]
    return {"frases": len(validacion), "transcripciones_distintas": distintas,
            "cer_val": round(ctc.tasa_de_error(referencias, hipotesis, False), 4),
            "wer_val": round(ctc.tasa_de_error(referencias, hipotesis, True), 4)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--modelo", choices=["xlsr"], default="xlsr")
    argumentos.add_argument("--destino", type=Path, default=DESTINO)
    opciones = argumentos.parse_args()

    import onnxruntime

    metricas = json.loads((CARPETA_RESULTADOS / opciones.modelo / "metricas.json").read_text(encoding="utf-8"))
    modelo = cargar_xlsr(CARPETA_PESOS / f"{opciones.modelo}.pt")
    ruta_onnx = opciones.destino / "modelo.onnx"
    exportar_onnx(modelo, ruta_onnx)
    print(f"ONNX escrito en {ruta_onnx} ({ruta_onnx.stat().st_size / 2**30:.2f} GB)", flush=True)

    sesion = onnxruntime.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
    verificacion = verificar(sesion, metricas)
    print(json.dumps(verificacion, ensure_ascii=False), flush=True)
    if verificacion["transcripciones_distintas"] or (verificacion["cer_val"], verificacion["wer_val"]) != (
            metricas["cer_val"], metricas["wer_val"]):
        sys.exit("El ONNX no reproduce las transcripciones de PyTorch: no se escriben los demás archivos.")

    vocabulario = list(metricas["vocabulario"])
    (opciones.destino / "vocabulario.json").write_text(json.dumps(vocabulario, ensure_ascii=False) + "\n", encoding="utf-8")
    (opciones.destino / "featurizador.json").write_text(
        json.dumps(metricas["featurizador"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metricas["exportacion"] = {"onnx_sha256": huella(ruta_onnx), "onnx_bytes": ruta_onnx.stat().st_size,
                               "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
                               "verificacion": {clave: valor for clave, valor in verificacion.items()
                                                if clave != "transcripciones_distintas"}}
    (opciones.destino / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Listo: {sorted(archivo.name for archivo in opciones.destino.iterdir())}")


if __name__ == "__main__":
    main()
