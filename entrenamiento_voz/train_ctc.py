"""Entrenamiento del reconocedor con pérdida CTC (tareas A-02 y A-03).

Modelo A (`--modelo desde_cero`): CNN + BiGRU sin preentrenamiento (`modelo_desde_cero.py`).

Procedimiento, sin usar la validación para ninguna decisión (igual que en la Etapa 1, donde la prueba se usó una vez):
1. Se separan 16 de las 80 frases de entrenamiento como **ajuste** y se entrena con las otras 64 hasta `EPOCAS_MAXIMAS`,
   midiendo el CER del ajuste cada `EVALUAR_CADA` épocas. Se elige la época con menor CER de ajuste.
2. Se reentrena con las 80 frases durante ese número de épocas, con la misma semilla.
3. Se evalúa **una vez** en las 20 frases de validación: CER, WER, acierto de intención y ejemplos.
Los hiperparámetros (red, tasa de aprendizaje, aumento) se fijaron de antemano y no se ajustaron con estos datos.

    python entrenamiento_voz/train_ctc.py --modelo desde_cero            # escribe resultados/desde_cero/
    python entrenamiento_voz/train_ctc.py --modelo desde_cero --semillas 0 1 2 3 4   # estabilidad: solo escribe
                                                                                     # experimento_semillas.json

`entrenar()` no escribe en disco; `escribir()` guarda `metricas.json`, figuras y los pesos (en `salidas/`, no versionado).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy
import torch
from torch import nn

import ctc
from modelo_desde_cero import ModeloDesdeCero, cuadros_de_salida

CARPETA = Path(__file__).resolve().parent
CARPETA_RESULTADOS = CARPETA / "resultados"
CARPETA_PESOS = CARPETA / "salidas" / "modelos"

LOTE = 8
TASA_APRENDIZAJE = 1e-3
DECAIMIENTO = 1e-2
RECORTE_GRADIENTE = 5.0
EPOCAS_MAXIMAS = 150
EVALUAR_CADA = 5
FRASES_DE_AJUSTE = 16
# Aumento de datos (solo entrenamiento): velocidad 0.9/1.0/1.1, ruido blanco a 15–30 dB la mitad de las veces y SpecAugment
FACTORES_DE_VELOCIDAD = (0.9, 1.0, 1.1)
PROBABILIDAD_RUIDO = 0.5
RUIDO_DB = (15.0, 30.0)
UMBRAL_SOLO_EXACTA = 1.01  # ninguna similitud llega: el intérprete solo acepta comandos exactos (como en la Etapa 1)


def fijar_semilla(semilla: int) -> numpy.random.Generator:
    torch.manual_seed(semilla)
    torch.use_deterministic_algorithms(True)
    return numpy.random.default_rng(semilla)


def separar_ajuste(entrenamiento: list[ctc.Ejemplo], semilla: int) -> tuple[list, list]:
    """Parte el entrenamiento por frase (no por audio) en (resto, ajuste)."""
    frases = sorted({ejemplo.frase_id for ejemplo in entrenamiento})
    ajuste = set(numpy.random.default_rng(semilla).choice(frases, size=FRASES_DE_AJUSTE, replace=False).tolist())
    return ([ejemplo for ejemplo in entrenamiento if ejemplo.frase_id not in ajuste],
            [ejemplo for ejemplo in entrenamiento if ejemplo.frase_id in ajuste])


def caracteristicas(ejemplo: ctc.Ejemplo, generador: numpy.random.Generator | None) -> numpy.ndarray:
    """Espectrograma del ejemplo; con `generador`, aumentado (velocidad, ruido y máscaras)."""
    if generador is None:
        return ctc.espectrograma(ejemplo.onda)
    onda = ctc.cambiar_velocidad(ejemplo.onda, float(generador.choice(FACTORES_DE_VELOCIDAD)))
    if generador.random() < PROBABILIDAD_RUIDO:
        onda = ctc.agregar_ruido(onda, float(generador.uniform(*RUIDO_DB)), generador)
    return ctc.enmascarar(ctc.espectrograma(onda), generador)


def armar_lote(ejemplos: list[ctc.Ejemplo], generador: numpy.random.Generator | None):
    """Espectrogramas rellenados con ceros, sus largos, y las transcripciones concatenadas con sus largos (formato de
    `nn.CTCLoss`)."""
    espectros = [caracteristicas(ejemplo, generador) for ejemplo in ejemplos]
    cuadros = torch.tensor([len(espectro) for espectro in espectros])
    rellenos = torch.zeros(len(espectros), int(cuadros.max()), espectros[0].shape[1])
    for posicion, espectro in enumerate(espectros):
        rellenos[posicion, :len(espectro)] = torch.from_numpy(espectro)
    objetivos = [ctc.codificar(ejemplo.texto) for ejemplo in ejemplos]
    return (rellenos, cuadros, torch.tensor([indice for objetivo in objetivos for indice in objetivo]),
            torch.tensor([len(objetivo) for objetivo in objetivos]))


def perdida_ctc(modelo: nn.Module, lote) -> torch.Tensor:
    rellenos, cuadros, objetivos, largos_objetivo = lote
    log_probabilidades = modelo(rellenos, cuadros)  # (lote, tiempo, símbolos)
    return nn.functional.ctc_loss(log_probabilidades.transpose(0, 1), objetivos, cuadros_de_salida(cuadros),
                                  largos_objetivo, blank=0, zero_infinity=True)


def transcribir(modelo: nn.Module, ejemplos: list[ctc.Ejemplo]) -> list[str]:
    """Decodificación voraz, sin aumento."""
    modelo.eval()
    textos = []
    with torch.no_grad():
        for inicio in range(0, len(ejemplos), LOTE):
            rellenos, cuadros, _, _ = armar_lote(ejemplos[inicio:inicio + LOTE], None)
            mejores = modelo(rellenos, cuadros).argmax(dim=-1)
            for fila, largo in zip(mejores, cuadros_de_salida(cuadros)):
                textos.append(ctc.decodificar_voraz(fila[:int(largo)].tolist()))
    return textos


def perdida_promedio(modelo: nn.Module, ejemplos: list[ctc.Ejemplo]) -> float:
    modelo.eval()
    with torch.no_grad():
        perdidas = [float(perdida_ctc(modelo, armar_lote(ejemplos[inicio:inicio + LOTE], None))) * len(ejemplos[inicio:inicio + LOTE])
                    for inicio in range(0, len(ejemplos), LOTE)]
    return sum(perdidas) / len(ejemplos)


def entrenar_red(ejemplos: list[ctc.Ejemplo], epocas: int, semilla: int, seguimiento: dict[str, list] | None = None,
                 mostrar: str = "") -> tuple[nn.Module, list[dict]]:
    """Entrena una red nueva durante `epocas`. Cada `EVALUAR_CADA` épocas mide pérdida y CER en los conjuntos de
    `seguimiento` (solo para informar o, en el paso 1, para elegir la época)."""
    generador = fijar_semilla(semilla)
    modelo = ModeloDesdeCero()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=TASA_APRENDIZAJE, weight_decay=DECAIMIENTO)
    historial = []
    for epoca in range(1, epocas + 1):
        modelo.train()
        orden = generador.permutation(len(ejemplos))
        perdidas = []
        for inicio in range(0, len(orden), LOTE):
            lote = armar_lote([ejemplos[indice] for indice in orden[inicio:inicio + LOTE]], generador)
            perdida = perdida_ctc(modelo, lote)
            optimizador.zero_grad()
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), RECORTE_GRADIENTE)
            optimizador.step()
            perdidas.append(perdida.item())
        registro = {"epoca": epoca, "perdida_entrenamiento_aumentado": round(float(numpy.mean(perdidas)), 4)}
        if seguimiento and (epoca % EVALUAR_CADA == 0 or epoca == epocas):
            for nombre, conjunto in seguimiento.items():
                registro[f"perdida_{nombre}"] = round(perdida_promedio(modelo, conjunto), 4)
                registro[f"cer_{nombre}"] = round(ctc.tasa_de_error([e.texto for e in conjunto], transcribir(modelo, conjunto), False), 4)
            if mostrar:
                print(f"  [{mostrar}] época {epoca:>3}: " + ", ".join(f"{clave} {valor}" for clave, valor in registro.items()
                                                                     if clave != "epoca"), flush=True)
        historial.append(registro)
    return modelo, historial


def intencion(referencias: list[str], hipotesis: list[str]) -> dict:
    """Acierto de intención de A-04 (con la corrección y solo con coincidencia exacta). Usa el intérprete del backend."""
    carpeta_backend = str(CARPETA.parent / "backend")
    if carpeta_backend not in sys.path:
        sys.path.insert(0, carpeta_backend)
    import main  # noqa: F401  (registra los 10 modelos)
    from features.asistente_voz.intencion import acierto_de_intencion

    pares = list(zip(referencias, hipotesis))
    return {"con_correccion": acierto_de_intencion(pares), "solo_exacta": acierto_de_intencion(pares, umbral=UMBRAL_SOLO_EXACTA)}


def evaluar(modelo: nn.Module, conjunto: list[ctc.Ejemplo]) -> dict:
    referencias = [ejemplo.texto for ejemplo in conjunto]
    hipotesis = transcribir(modelo, conjunto)
    return {
        "cer": round(ctc.tasa_de_error(referencias, hipotesis, False), 4),
        "wer": round(ctc.tasa_de_error(referencias, hipotesis, True), 4),
        "ejemplos": [{"archivo": ejemplo.archivo, "referencia": referencia, "transcripcion": transcripcion,
                      "cer": round(ctc.tasa_de_error([referencia], [transcripcion], False), 4)}
                     for ejemplo, referencia, transcripcion in zip(conjunto, referencias, hipotesis)],
        "_hipotesis": hipotesis,
    }


def entrenar(ejemplos: list[ctc.Ejemplo], semilla: int = 0, epocas_maximas: int = EPOCAS_MAXIMAS, mostrar: bool = True) -> dict:
    """Todo el procedimiento, sin escribir en disco. Devuelve las métricas y el modelo final."""
    entrenamiento = [ejemplo for ejemplo in ejemplos if ejemplo.particion == "entrenamiento"]
    validacion = [ejemplo for ejemplo in ejemplos if ejemplo.particion == "validacion"]
    inicio = time.perf_counter()

    # 1. Elegir el número de épocas con el ajuste (parte del entrenamiento)
    resto, ajuste = separar_ajuste(entrenamiento, semilla)
    _, historial_ajuste = entrenar_red(resto, epocas_maximas, semilla, {"ajuste": ajuste}, "ajuste" if mostrar else "")
    medidas = [registro for registro in historial_ajuste if "cer_ajuste" in registro]
    epocas = min(medidas, key=lambda registro: (registro["cer_ajuste"], registro["epoca"]))["epoca"]

    # 2. Reentrenar con las 80 frases; la validación solo se registra para la curva (no decide nada)
    modelo, historial = entrenar_red(entrenamiento, epocas, semilla, {"validacion": validacion}, "final" if mostrar else "")

    # 3. Evaluar una vez
    en_validacion = evaluar(modelo, validacion)
    en_entrenamiento = evaluar(modelo, entrenamiento)
    metricas = {
        "nombre": "desde_cero",
        "descripcion": "CNN + BiGRU desde cero con CTC (estilo DeepSpeech2), decodificación voraz",
        "semilla": semilla,
        "parametros": sum(parametro.numel() for parametro in modelo.parameters()),
        "vocabulario": list(ctc.VOCABULARIO),
        "featurizador": ctc.FEATURIZADOR,
        "hiperparametros": {"lote": LOTE, "tasa_aprendizaje": TASA_APRENDIZAJE, "decaimiento": DECAIMIENTO,
                            "recorte_gradiente": RECORTE_GRADIENTE, "epocas_maximas": epocas_maximas,
                            "evaluar_cada": EVALUAR_CADA, "frases_de_ajuste": FRASES_DE_AJUSTE,
                            "velocidad": list(FACTORES_DE_VELOCIDAD), "probabilidad_ruido": PROBABILIDAD_RUIDO,
                            "ruido_db": list(RUIDO_DB), "specaugment": "2 bandas de hasta 12 y 2 tramos de hasta 8 %"},
        "audios": {"entrenamiento": len(entrenamiento), "validacion": len(validacion), "ajuste": len(ajuste)},
        "epocas_elegidas": epocas,
        "cer_val": en_validacion["cer"],
        "wer_val": en_validacion["wer"],
        "cer_entrenamiento": en_entrenamiento["cer"],
        "wer_entrenamiento": en_entrenamiento["wer"],
        "intencion_val": intencion([e.texto for e in validacion], en_validacion["_hipotesis"]),
        "ejemplos_val": en_validacion["ejemplos"],
        "curva_ajuste": historial_ajuste,
        "curva_final": historial,
        "segundos_de_entrenamiento": round(time.perf_counter() - inicio, 1),
    }
    return {"metricas": metricas, "modelo": modelo}


def figura_curvas(metricas: dict, ruta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figura, (panel_ajuste, panel_final) = plt.subplots(1, 2, figsize=(11, 4))
    for panel, curva, nombre in ((panel_ajuste, metricas["curva_ajuste"], "ajuste"), (panel_final, metricas["curva_final"], "validacion")):
        panel.plot([r["epoca"] for r in curva], [r["perdida_entrenamiento_aumentado"] for r in curva], label="entrenamiento (aumentado)")
        medidas = [r for r in curva if f"perdida_{nombre}" in r]
        panel.plot([r["epoca"] for r in medidas], [r[f"perdida_{nombre}"] for r in medidas], "o-", label=nombre)
        panel.set_xlabel("época")
        panel.set_ylabel("pérdida CTC")
        panel.grid(alpha=0.3)
        eje_cer = panel.twinx()
        eje_cer.plot([r["epoca"] for r in medidas], [r[f"cer_{nombre}"] for r in medidas], "s--", color="tab:red", label=f"CER {nombre}")
        eje_cer.set_ylabel("CER")
        lineas = panel.get_legend_handles_labels()
        lineas_cer = eje_cer.get_legend_handles_labels()
        panel.legend(lineas[0] + lineas_cer[0], lineas[1] + lineas_cer[1], fontsize=8)
    panel_ajuste.axvline(metricas["epocas_elegidas"], color="gray", linestyle=":")
    panel_ajuste.set_title(f"1. Elección de épocas (64 frases, ajuste 16): {metricas['epocas_elegidas']}")
    panel_final.set_title("2. Modelo final (80 frases); validación solo informada")
    figura.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=120)
    plt.close(figura)


def escribir(resultado: dict) -> Path:
    metricas = resultado["metricas"]
    carpeta = CARPETA_RESULTADOS / metricas["nombre"]
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    figura_curvas(metricas, carpeta / "figuras" / "curvas.png")
    CARPETA_PESOS.mkdir(parents=True, exist_ok=True)
    torch.save(resultado["modelo"].state_dict(), CARPETA_PESOS / f"{metricas['nombre']}.pt")
    return carpeta


CLAVES_DE_SEMILLA = ("epocas_elegidas", "cer_val", "wer_val", "intencion_val")


def resumir_semillas(por_semilla: list[dict]) -> dict:
    """Mínimo, mediana y máximo de cada cifra entre semillas (una cifra favorable no es la típica)."""
    resumen = {}
    for clave in CLAVES_DE_SEMILLA:
        valores = [fila[clave] for fila in por_semilla]
        resumen[clave] = {"minimo": min(valores), "mediana": float(numpy.median(valores)), "maximo": max(valores)}
    return {"semillas": [fila["semilla"] for fila in por_semilla], "por_semilla": por_semilla, "resumen": resumen}


def fila_de_semilla(metricas: dict) -> dict:
    return {"semilla": metricas["semilla"], "epocas_elegidas": metricas["epocas_elegidas"], "cer_val": metricas["cer_val"],
            "wer_val": metricas["wer_val"], "intencion_val": metricas["intencion_val"]["con_correccion"]["modelo"]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--modelo", choices=["desde_cero"], default="desde_cero")
    argumentos.add_argument("--semillas", type=int, nargs="+", default=[0])
    argumentos.add_argument("--epocas-maximas", type=int, default=EPOCAS_MAXIMAS)
    opciones = argumentos.parse_args()

    ejemplos = ctc.cargar_ejemplos()
    resultados = []
    for semilla in opciones.semillas:
        resultado = entrenar(ejemplos, semilla, opciones.epocas_maximas)
        metricas = resultado["metricas"]
        resultados.append(metricas)
        print(f"semilla {semilla}: {metricas['epocas_elegidas']} épocas · CER val {metricas['cer_val']} · WER val "
              f"{metricas['wer_val']} · intención {metricas['intencion_val']['con_correccion']['modelo']} · "
              f"CER entrenamiento {metricas['cer_entrenamiento']} · {metricas['segundos_de_entrenamiento']} s", flush=True)
        if len(opciones.semillas) == 1:
            print(f"Escrito en {escribir(resultado)}")
    if len(opciones.semillas) > 1:
        experimento = resumir_semillas([fila_de_semilla(metricas) for metricas in resultados])
        ruta = CARPETA_RESULTADOS / opciones.modelo / "experimento_semillas.json"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(experimento, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(experimento["resumen"], ensure_ascii=False))
        print(f"Escrito en {ruta}")


if __name__ == "__main__":
    main()
