"""Experimento de la tarea A-04: ¿qué umbral de similitud usar en la corrección contra los comandos?

Se toman las frases de `entrenamiento_voz/frases.txt` (85 con comando y 15 generales) más frases que no son comandos
(`DISTRACTORES`), se les meten errores de transcripción simulados con varias tasas y se mide el acierto de intención
con cada umbral y con la coincidencia solo exacta (la de la Etapa 1). El umbral se elige **solo con la partición de
entrenamiento** y se reporta en la de validación, igual que en los modelos de la Etapa 1.

    cd backend && python -m features.asistente_voz.experimento_intencion

Escribe `experimento_intencion.json` junto a este archivo. Tarda unos minutos (la distancia de edición es Python puro).
"""
import json
import random
import statistics
from pathlib import Path

import main  # noqa: F401  (registra los modelos en REGISTRO)
from features.asistente_voz.comandos import comando_aproximado, comando_exacto, extraer_parametros, limpiar
from features.asistente_voz.intencion import simular_errores

ARCHIVO_FRASES = Path(__file__).resolve().parents[3] / "entrenamiento_voz" / "frases.txt"
SALIDA = Path(__file__).with_name("experimento_intencion.json")

UMBRALES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
TASAS_DE_ERROR = (0.05, 0.10, 0.20)  # fracción de caracteres con error
REPETICIONES = 10
SEMILLA = 2026

# Frases que no son comandos: la corrección no debe convertirlas en uno. Incluye palabras cortas parecidas a
# comandos cortos ("bola", "bolso" frente a "bolsa"; "chur" frente a "churn"). Pares a entrenamiento, impares a validación.
DISTRACTORES = (
    "abre la camara", "que hora es", "pon musica", "cual es el clima manana", "precio de la gasolina",
    "la bola de futbol", "compra un bolso", "dame un chur", "cuanto cuesta el pan", "apaga la luz",
    "estado del tiempo", "tipo de musica", "precio del cafe", "cuanto vale el dolar", "masa de pizza",
    "calidad del aire", "riesgo de lluvia", "cliente nuevo", "porcentaje de bateria", "abre el navegador",
    "pasame la sal", "como te llamas", "cuentame un chiste", "baja el volumen", "la casa esta sola",
    "busca una receta de arroz", "manda un mensaje", "que dia es hoy", "sube el brillo", "estoy cansado",
)


def leer_frases() -> list[tuple[str, str]]:
    """(texto, partición) de `frases.txt` (`particion | texto`)."""
    frases = []
    for linea in ARCHIVO_FRASES.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#"):
            particion, _, texto = (parte.strip() for parte in linea.partition("|"))
            frases.append((texto, particion))
    return frases


def conjunto_de_frases() -> dict[str, list[str]]:
    frases = leer_frases()
    return {
        "entrenamiento": [texto for texto, particion in frases if particion == "entrenamiento"] + list(DISTRACTORES[::2]),
        "validacion": [texto for texto, particion in frases if particion == "validacion"] + list(DISTRACTORES[1::2]),
    }


class Interpretacion:
    """Lo que el intérprete decide con cada umbral, calculando la parte cara (la distancia de edición) una sola vez."""

    def __init__(self, texto: str):
        self.limpio = limpiar(texto)
        self.exacto = comando_exacto(self.limpio)
        self.aproximado = None if self.exacto else comando_aproximado(self.limpio, min(UMBRALES))
        self._parametros = {}

    def modelo(self, umbral: float | None):
        """Modelo elegido con ese umbral (None = solo coincidencia exacta)."""
        if self.exacto:
            return self.exacto[0]
        if umbral is not None and self.aproximado and self.aproximado[2] >= umbral:
            return self.aproximado[0]
        return None

    def parametros(self, modelo) -> dict:
        if modelo is None:
            return {}
        if modelo.id not in self._parametros:
            self._parametros[modelo.id] = extraer_parametros(modelo, self.limpio)
        return self._parametros[modelo.id]


def evaluar(textos: list[str], tasa: float, generador: random.Random) -> dict:
    """Para cada umbral: acierto de modelo, de modelo y parámetros, falsos positivos y confusiones."""
    referencias = [Interpretacion(texto) for texto in textos]
    hipotesis = [Interpretacion(simular_errores(texto, tasa, generador)) for texto in textos]
    resultados = {}
    for umbral in (None, *UMBRALES):
        aciertos = completos = falsos_positivos = confusiones = 0
        for referencia, transcrita in zip(referencias, hipotesis):
            esperado, obtenido = referencia.modelo(None), transcrita.modelo(umbral)
            if obtenido is esperado:
                aciertos += 1
                completos += transcrita.parametros(obtenido) == referencia.parametros(esperado)
            elif esperado is None:
                falsos_positivos += 1
            elif obtenido is not None:
                confusiones += 1
        distractores = sum(referencia.modelo(None) is None for referencia in referencias)
        resultados["exacta" if umbral is None else f"{umbral:.2f}"] = {
            "modelo": aciertos / len(textos),
            "modelo_y_parametros": completos / len(textos),
            "falsos_positivos": falsos_positivos / distractores,
            "confusiones": confusiones / (len(textos) - distractores),
        }
    return resultados


def promediar(repeticiones: list[dict]) -> dict:
    return {umbral: {metrica: round(statistics.mean(repeticion[umbral][metrica] for repeticion in repeticiones), 4)
                     for metrica in repeticiones[0][umbral]}
            for umbral in repeticiones[0]}


def ejecutar() -> dict:
    generador = random.Random(SEMILLA)
    frases = conjunto_de_frases()
    resultados = {particion: {} for particion in frases}
    for tasa in TASAS_DE_ERROR:
        for particion, textos in frases.items():
            repeticiones = [evaluar(textos, tasa, generador) for _ in range(REPETICIONES)]
            resultados[particion][f"{tasa:.2f}"] = promediar(repeticiones)

    # Elección solo con entrenamiento. Un falso positivo ejecuta un modelo que nadie pidió, mientras que un comando
    # perdido solo obliga a repetirlo: se descartan los umbrales con algún falso positivo y, entre los demás, gana el
    # de mayor acierto de modelo promedio entre tasas (con empate, el más alto). La primera versión usaba solo el
    # acierto y elegía 0.70, con 3–12 % de falsos positivos en entrenamiento y 9–18 % en validación.
    entrenamiento = resultados["entrenamiento"]

    def acierto_medio(umbral: str) -> float:
        return statistics.mean(entrenamiento[f"{tasa:.2f}"][umbral]["modelo"] for tasa in TASAS_DE_ERROR)

    sin_falsos_positivos = [f"{umbral:.2f}" for umbral in UMBRALES
                            if all(entrenamiento[f"{tasa:.2f}"][f"{umbral:.2f}"]["falsos_positivos"] == 0 for tasa in TASAS_DE_ERROR)]
    elegido = max(sin_falsos_positivos, key=lambda umbral: (round(acierto_medio(umbral), 4), umbral))
    return {
        "descripcion": "Acierto de intención con errores de transcripción simulados (A-04). Ver SPEC.md, 'Corrección'.",
        "semilla": SEMILLA,
        "repeticiones": REPETICIONES,
        "tasas_de_error": list(TASAS_DE_ERROR),
        "umbrales": list(UMBRALES),
        "frases": {particion: len(textos) for particion, textos in frases.items()},
        "distractores": {"entrenamiento": len(DISTRACTORES[::2]), "validacion": len(DISTRACTORES[1::2])},
        "umbral_elegido": float(elegido),
        "criterio": ("en entrenamiento, entre los umbrales sin falsos positivos en ninguna tasa, el de mayor acierto de "
                     "modelo promedio; con empate, el más alto. Solo con el acierto se elegía 0.70, con 3–12 % de falsos "
                     "positivos en entrenamiento y 9–18 % en validación"),
        "resultados": resultados,
    }


if __name__ == "__main__":
    informe = ejecutar()
    SALIDA.write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Umbral elegido: {informe['umbral_elegido']}")
    for particion in ("entrenamiento", "validacion"):
        print(f"\n{particion} (acierto de modelo / falsos positivos):")
        for tasa, por_umbral in informe["resultados"][particion].items():
            celdas = "  ".join(f"{umbral}: {valores['modelo']:.3f}/{valores['falsos_positivos']:.2f}"
                               for umbral, valores in por_umbral.items())
            print(f"  tasa {tasa}  {celdas}")
