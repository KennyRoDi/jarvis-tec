"""Pipeline de transfer learning para clasificar expresiones (V-02, SPEC.md).

Etapas, como en la Etapa 1: datos (partición fija de `datos.py`) → modelo preentrenado (`modelos.py`) → entrenamiento en
dos fases con selección **solo con validación** → evaluación en prueba **una vez** → latencia → (opcional) validación
dejando fuera una persona. `experimento()` es pura (no escribe en disco); `guardar()` escribe los resultados.

    # desarrollo con FER-2013 (CPU, minutos):
    venv-vision/bin/python entrenamiento_vision/train.py --fuente fer2013 --arquitectura mobilenet_v3 --por-clase 300
    # conjunto propio en Colab (GPU):
    python entrenamiento_vision/train.py --fuente propio --arquitectura efficientnet_b0 --dispositivo cuda --por-persona
"""
import argparse
import copy
import hashlib
import json
import os
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import datos
import modelos
import particionar
import recortar

CARPETA = Path(__file__).resolve().parent
SALIDAS = CARPETA / "salidas"
ADVERTENCIA_FER = ("FER-2013: datos de DESARROLLO (sin identificador de persona, partición al azar, licencia dudosa). "
                   "Ninguna cifra de este archivo va al paper.")


@dataclass
class Config:
    arquitectura: str = "mobilenet_v3"
    tamano: int = 224
    lote: int = 32
    epocas_cabeza: int = 3
    epocas_ajuste: int = 6
    lr_cabeza: float = 1e-3
    lr_ajuste: float = 1e-4
    bloques_ajuste: int = 3
    paciencia: int = 3          # épocas de ajuste sin mejorar el F1 macro de validación antes de parar
    semilla: int = 42
    preentrenado: bool = True   # False solo en las pruebas (sin descargar pesos)
    dispositivo: str = "cpu"
    trabajadores: int = 0       # 0 = determinista; en Colab se puede subir a 2


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # En GPU algunas operaciones no son deterministas aunque cudnn lo sea (M7 de la auditoría): se piden las
    # deterministas y, si una no tiene versión determinista, se avisa en lugar de fallar. CUBLAS lo exige en CUDA ≥ 10.2.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def transformaciones(tamano: int, entrenamiento: bool) -> T.Compose:
    """Aumento solo en entrenamiento: recorte y escala leves, espejo horizontal (una expresión no cambia al reflejarla),
    rotación de ±10° y brillo/contraste (iluminación variable de la webcam)."""
    if entrenamiento:
        pasos = [T.RandomResizedCrop(tamano, scale=(0.8, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
                 T.RandomRotation(10), T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)]
    else:
        pasos = [T.Resize((tamano, tamano))]
    return T.Compose([*pasos, T.ToTensor(), T.Normalize(modelos.MEDIA, modelos.DESVIACION)])


class Conjunto(Dataset):
    def __init__(self, muestras: list[datos.Muestra], transformacion: T.Compose):
        self.muestras, self.transformacion = muestras, transformacion

    def __len__(self) -> int:
        return len(self.muestras)

    def __getitem__(self, indice: int):
        muestra = self.muestras[indice]
        return self.transformacion(datos.abrir(muestra.ruta)), muestra.etiqueta


def cargador(muestras, config: Config, entrenamiento: bool) -> DataLoader:
    generador = torch.Generator().manual_seed(config.semilla)
    return DataLoader(Conjunto(muestras, transformaciones(config.tamano, entrenamiento)), batch_size=config.lote,
                      shuffle=entrenamiento, generator=generador, num_workers=config.trabajadores)


# ---------------------------------------------------------------- evaluación

def _inferir(modelo: nn.Module, muestras, config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Etiquetas reales, predichas y probabilidad (softmax) de la predicha, en el orden de `muestras` (sin aumento)."""
    modelo.eval()
    reales, predichas, confianzas = [], [], []
    with torch.no_grad():
        for imagenes, etiquetas in cargador(muestras, config, entrenamiento=False):
            probabilidades = modelo(imagenes.to(config.dispositivo)).softmax(1).cpu()
            confianza, predicha = probabilidades.max(1)
            predichas.append(predicha.numpy())
            confianzas.append(confianza.numpy())
            reales.append(etiquetas.numpy())
    return np.concatenate(reales), np.concatenate(predichas), np.concatenate(confianzas)


def predecir(modelo: nn.Module, muestras, config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Etiquetas reales y predichas (sin aumento)."""
    reales, predichas, _ = _inferir(modelo, muestras, config)
    return reales, predichas


def huella_datos(manifiesto: Path = particionar.MANIFIESTO, registro: Path = recortar.REGISTRO) -> str | None:
    """Huella de `manifiesto.csv` y `recortes.csv` (sin ellos, `None`): identifica los datos de un entrenamiento."""
    if not manifiesto.is_file():
        return None
    resumen = hashlib.sha256(manifiesto.read_bytes())
    if registro.is_file():
        resumen.update(registro.read_bytes())
    return resumen.hexdigest()[:12]


def ruta_relativa(ruta: Path) -> str:
    """Relativa a `entrenamiento_vision/` (así `comparar.py` encuentra la imagen en otra máquina). Fuera de esa carpeta
    (p. ej. `/content/...` en Colab) se guarda desde su carpeta `recortes/` como `datos/recortes/...`, donde la deja
    `recortar.py`; solo si tampoco está bajo un `recortes/` queda la absoluta (M3 de la auditoría)."""
    try:
        return Path(ruta).resolve().relative_to(CARPETA).as_posix()
    except ValueError:
        partes = Path(ruta).as_posix().rsplit("/recortes/", 1)
        return f"datos/recortes/{partes[1]}" if len(partes) == 2 else Path(ruta).as_posix()


def evaluar_prueba(modelo: nn.Module, muestras, config: Config) -> dict:
    """`metricas()` de la prueba más la predicción de cada imagen (para el análisis de errores y la prueba pareada
    de V-04). Se llama una sola vez, después de elegir el modelo."""
    reales, predichas, confianzas = _inferir(modelo, muestras, config)
    resultado = metricas(reales, predichas)
    resultado["predicciones"] = [
        {"ruta": ruta_relativa(muestra.ruta), "persona": muestra.persona, "real": datos.CLASES[int(real)],
         "predicha": datos.CLASES[int(predicha)], "confianza": round(float(confianza), 4)}
        for muestra, real, predicha, confianza in zip(muestras, reales, predichas, confianzas, strict=True)]
    return resultado


def metricas(reales: np.ndarray, predichas: np.ndarray) -> dict:
    """Accuracy, F1 macro, P/R/F1 por clase y matriz de confusión con las clases en el orden de `datos.CLASES`."""
    etiquetas = list(range(len(datos.CLASES)))
    precision, recall, f1, soporte = precision_recall_fscore_support(reales, predichas, labels=etiquetas, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(reales, predichas)), 4),
        "f1_macro": round(float(f1_score(reales, predichas, labels=etiquetas, average="macro", zero_division=0)), 4),
        "por_clase": {clase: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                              "f1": round(float(f1[i]), 4), "soporte": int(soporte[i])}
                      for i, clase in enumerate(datos.CLASES)},
        "matriz_confusion": confusion_matrix(reales, predichas, labels=etiquetas).tolist(),
        "orden_clases": list(datos.CLASES),
    }


def medir_latencia(modelo: nn.Module, config: Config, repeticiones: int = 30) -> float:
    """Mediana de ms por imagen (lote de 1) en el dispositivo de la corrida. La cifra del paper se mide con ONNX Runtime
    en el equipo de la demo (V-03/V-05); esta sirve para comparar arquitecturas en la misma máquina."""
    modelo.eval()
    entrada = torch.randn(1, 3, config.tamano, config.tamano, device=config.dispositivo)
    tiempos = []
    with torch.no_grad():
        for repeticion in range(repeticiones + 5):
            inicio = time.perf_counter()
            modelo(entrada)
            if repeticion >= 5:  # 5 de calentamiento
                tiempos.append((time.perf_counter() - inicio) * 1000)
    return round(statistics.median(tiempos), 2)


# ---------------------------------------------------------------- entrenamiento

def _epoca(modelo, cargador_entrenamiento, optimizador, perdida, dispositivo) -> float:
    modelos.modo_entrenamiento(modelo)  # train(), con las BatchNorm congeladas en evaluación
    total, cantidad = 0.0, 0
    for imagenes, etiquetas in cargador_entrenamiento:
        imagenes, etiquetas = imagenes.to(dispositivo), etiquetas.to(dispositivo)
        optimizador.zero_grad()
        valor = perdida(modelo(imagenes), etiquetas)
        valor.backward()
        optimizador.step()
        total += valor.item() * len(etiquetas)
        cantidad += len(etiquetas)
    return total / cantidad


def entrenar(entrenamiento, validacion, config: Config, epocas_cabeza: int | None = None,
             epocas_ajuste: int | None = None) -> dict:
    """Dos fases (ver modelos.py). Con `validacion`, guarda los pesos de la época con mayor F1 macro de validación y la
    fase de ajuste para tras `paciencia` épocas sin mejorar. Sin `validacion` (validación por persona) entrena exactamente
    las épocas indicadas y devuelve los pesos finales. Nunca recibe la partición de prueba."""
    fijar_semillas(config.semilla)
    epocas_cabeza = config.epocas_cabeza if epocas_cabeza is None else epocas_cabeza
    epocas_ajuste = config.epocas_ajuste if epocas_ajuste is None else epocas_ajuste
    modelo = modelos.construir(config.arquitectura, len(datos.CLASES), config.preentrenado).to(config.dispositivo)
    perdida = nn.CrossEntropyLoss()
    cargador_entrenamiento = cargador(entrenamiento, config, entrenamiento=True)
    historial, mejor, mejores_pesos, sin_mejora = [], None, None, 0

    fases = [("cabeza", epocas_cabeza, config.lr_cabeza, 0), ("ajuste", epocas_ajuste, config.lr_ajuste, config.bloques_ajuste)]
    for fase, epocas, tasa, bloques in fases:
        if fase == "cabeza":
            modelos.congelar_base(modelo)
        else:
            modelos.descongelar_ultimos(modelo, bloques)
        optimizador = torch.optim.AdamW(modelos.entrenables(modelo), lr=tasa)
        sin_mejora = 0
        for epoca in range(1, epocas + 1):
            registro = {"fase": fase, "epoca": epoca,
                        "perdida": round(_epoca(modelo, cargador_entrenamiento, optimizador, perdida, config.dispositivo), 4)}
            if validacion:
                resultado = metricas(*predecir(modelo, validacion, config))
                registro |= {"val_accuracy": resultado["accuracy"], "val_f1_macro": resultado["f1_macro"]}
                if mejor is None or resultado["f1_macro"] > mejor["val_f1_macro"]:
                    mejor, mejores_pesos, sin_mejora = dict(registro), copy.deepcopy(modelo.state_dict()), 0
                else:
                    sin_mejora += 1
            historial.append(registro)
            if validacion and fase == "ajuste" and sin_mejora >= config.paciencia:
                break
    if mejores_pesos is not None:
        modelo.load_state_dict(mejores_pesos)
    return {"modelo": modelo, "historial": historial, "mejor": mejor}


def epocas_elegidas(mejor: dict, config: Config) -> tuple[int, int]:
    """Épocas (cabeza, ajuste) hasta la mejor época: se reusan, fijas, en la validación por persona."""
    if mejor["fase"] == "cabeza":
        return mejor["epoca"], 0
    return config.epocas_cabeza, mejor["epoca"]


def validacion_por_persona(muestras, config: Config, epocas_cabeza: int, epocas_ajuste: int) -> dict:
    """Deja fuera una persona cada vez (entre las de entrenamiento y validación; la prueba no se toca), entrena con las
    demás con las épocas ya elegidas y evalúa en la persona fuera. Con pocas personas, la cifra de una sola partición es
    poco fiable: se reportan mínimo, mediana y máximo."""
    disponibles = [muestra for muestra in muestras if muestra.particion != "prueba"]
    if any(muestra.persona is None for muestra in disponibles):
        raise ValueError("La validación por persona necesita el identificador de persona (no aplica a FER-2013).")
    por_persona = {}
    for persona in sorted({muestra.persona for muestra in disponibles}):
        entrenamiento = [muestra for muestra in disponibles if muestra.persona != persona]
        fuera = [muestra for muestra in disponibles if muestra.persona == persona]
        modelo = entrenar(entrenamiento, None, config, epocas_cabeza, epocas_ajuste)["modelo"]
        resultado = metricas(*predecir(modelo, fuera, config))
        por_persona[persona] = {"accuracy": resultado["accuracy"], "f1_macro": resultado["f1_macro"], "imagenes": len(fuera)}
    valores = [resultado["f1_macro"] for resultado in por_persona.values()]
    return {"por_persona": por_persona, "f1_macro": {"minimo": min(valores), "mediana": round(statistics.median(valores), 4),
                                                       "maximo": max(valores)}}


def experimento(muestras, config: Config, fuente: str, por_persona: bool = False) -> dict:
    """Corrida completa sin escribir en disco: entrenamiento con selección en validación, prueba una vez, latencia."""
    grupos = datos.por_particion(muestras)
    for particion, lista in grupos.items():
        if not lista:
            raise ValueError(f"La partición '{particion}' está vacía.")
    resultado = entrenar(grupos["entrenamiento"], grupos["validacion"], config)
    modelo = resultado["modelo"]
    nombre, _, _ = modelos.ARQUITECTURAS[config.arquitectura]
    salida = {
        "fuente": fuente,
        "arquitectura": nombre,
        "config": asdict(config),
        "imagenes": {particion: len(lista) for particion, lista in grupos.items()},
        "historial": resultado["historial"],
        "mejor_epoca": resultado["mejor"],
        "validacion": metricas(*predecir(modelo, grupos["validacion"], config)),
        "prueba": evaluar_prueba(modelo, grupos["prueba"], config),  # una sola vez, después de elegir
        "ms_por_imagen_torch": medir_latencia(modelo, config),
        "dispositivo": config.dispositivo,
    }
    if fuente == "fer2013":
        salida["advertencia"] = ADVERTENCIA_FER
    if por_persona:
        salida["validacion_por_persona"] = validacion_por_persona(muestras, config, *epocas_elegidas(resultado["mejor"], config))
    return {"modelo": modelo, "metricas": salida}


# ---------------------------------------------------------------- escritura

def guardar(resultado: dict, carpeta: Path) -> None:
    """`modelo.pt` (state_dict), `metricas.json`, `curvas.png` y `matriz_confusion.png` (de la prueba)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta.mkdir(parents=True, exist_ok=True)
    torch.save(resultado["modelo"].state_dict(), carpeta / "modelo.pt")
    resumen = resultado["metricas"]
    (carpeta / "metricas.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    historial = resumen["historial"]
    figura, (eje_perdida, eje_f1) = plt.subplots(1, 2, figsize=(10, 3.5))
    eje_perdida.plot([registro["perdida"] for registro in historial], marker="o")
    eje_perdida.set(title="Pérdida de entrenamiento", xlabel="época (cabeza, luego ajuste)")
    eje_f1.plot([registro.get("val_f1_macro") for registro in historial], marker="o", color="tab:orange")
    eje_f1.set(title="F1 macro de validación", xlabel="época (cabeza, luego ajuste)")
    for eje in (eje_perdida, eje_f1):
        eje.axvline(resumen["config"]["epocas_cabeza"] - 0.5, color="gray", linestyle="--", linewidth=0.8)
    figura.tight_layout()
    figura.savefig(carpeta / "curvas.png", dpi=150)
    plt.close(figura)

    matriz = np.array(resumen["prueba"]["matriz_confusion"])
    figura, eje = plt.subplots(figsize=(4.5, 4))
    eje.imshow(matriz, cmap="Blues")
    eje.set(xticks=range(len(datos.CLASES)), yticks=range(len(datos.CLASES)), xlabel="predicha", ylabel="real",
            title=f"{resumen['arquitectura']} — prueba")
    eje.set_xticklabels(datos.CLASES, rotation=45, ha="right")
    eje.set_yticklabels(datos.CLASES)
    for fila in range(len(matriz)):
        for columna in range(len(matriz)):
            eje.text(columna, fila, matriz[fila, columna], ha="center", va="center", fontsize=8)
    figura.tight_layout()
    figura.savefig(carpeta / "matriz_confusion.png", dpi=150)
    plt.close(figura)


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fuente", choices=("propio", "fer2013"), required=True)
    parser.add_argument("--arquitectura", choices=tuple(modelos.ARQUITECTURAS), required=True)
    parser.add_argument("--por-clase", type=int, default=500, help="solo FER-2013: imágenes de entrenamiento por clase")
    parser.add_argument("--por-persona", action="store_true", help="validación dejando fuera una persona (solo propio)")
    parser.add_argument("--epocas-cabeza", type=int, default=Config.epocas_cabeza)
    parser.add_argument("--epocas-ajuste", type=int, default=Config.epocas_ajuste)
    parser.add_argument("--lote", type=int, default=Config.lote)
    parser.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--semilla", type=int, default=Config.semilla)
    parser.add_argument("--salida", type=Path, default=None, help="por defecto salidas/<fuente>/<arquitectura>/")
    opciones = parser.parse_args(argumentos)

    config = Config(arquitectura=opciones.arquitectura, epocas_cabeza=opciones.epocas_cabeza,
                    epocas_ajuste=opciones.epocas_ajuste, lote=opciones.lote, dispositivo=opciones.dispositivo,
                    semilla=opciones.semilla)
    muestras = (datos.desde_fer2013(por_clase=opciones.por_clase) if opciones.fuente == "fer2013"
                else datos.desde_manifiesto())
    resultado = experimento(muestras, config, opciones.fuente, opciones.por_persona)
    if opciones.fuente == "propio":  # los datos con que se entrenó, no los que haya al exportar (M5)
        resultado["metricas"]["manifiesto_sha256"] = huella_datos()
    carpeta = opciones.salida or SALIDAS / opciones.fuente / opciones.arquitectura
    guardar(resultado, carpeta)
    resumen = resultado["metricas"]
    print(f"{resumen['arquitectura']}: mejor época {resumen['mejor_epoca']}")
    print(f"validación F1 macro {resumen['validacion']['f1_macro']} · prueba accuracy {resumen['prueba']['accuracy']} "
          f"F1 macro {resumen['prueba']['f1_macro']} · {resumen['ms_por_imagen_torch']} ms/imagen ({config.dispositivo})")
    print(f"Resultados en {carpeta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
