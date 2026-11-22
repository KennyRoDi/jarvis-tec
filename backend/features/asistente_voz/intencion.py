"""Acierto de intención y errores de transcripción simulados (tarea A-04).

El acierto de intención mide lo que le importa a la aplicación: si lo transcrito lleva al mismo modelo (y a los
mismos parámetros) que lo que la persona dijo de verdad. Con 100 audios el WER va a ser alto; esta métrica dice si,
aun así, el asistente funciona. Se usa con errores simulados (`experimento_intencion.py`) y, en A-02/A-03, con las
transcripciones reales del modelo CTC sobre la validación.
"""
import random

from features.asistente_voz.comandos import UMBRAL_SIMILITUD, interpretar, normalizar

LETRAS = "abcdefghijklmnopqrstuvwxyz"
# Confusiones típicas al escribir lo que suena igual en español (el reconocedor escribe por sonido)
CONFUSIONES = {"c": "s", "s": "c", "z": "s", "b": "v", "v": "b", "y": "i", "i": "y", "k": "c", "q": "c", "g": "j",
               "j": "g", "n": "m", "m": "n", "h": ""}


def simular_errores(texto: str, tasa: float, generador: random.Random) -> str:
    """Texto normalizado con errores al azar: cada carácter, con probabilidad `tasa`, se cambia (la mitad de las
    veces por una confusión fonética), se borra o recibe una letra extra antes. Borrar un espacio junta dos palabras."""
    resultado = []
    for caracter in normalizar(texto):
        if generador.random() >= tasa:
            resultado.append(caracter)
            continue
        error = generador.choice(("cambio", "borrado", "insercion"))
        if error == "cambio":
            if caracter in CONFUSIONES and generador.random() < 0.5:
                resultado.append(CONFUSIONES[caracter])
            else:
                resultado.append(generador.choice(LETRAS))
        elif error == "insercion":
            resultado.append(generador.choice(LETRAS) + caracter)
    return " ".join("".join(resultado).split())


def acierto_de_intencion(pares: list[tuple[str, str]], umbral: float = UMBRAL_SIMILITUD) -> dict:
    """Para pares (lo que se dijo, lo que se transcribió): fracción con el mismo modelo, y con el mismo modelo y los
    mismos parámetros. Lo que se dijo se interpreta con el mismo intérprete (sin errores, da el comando exacto)."""
    mismo_modelo = mismos_parametros = 0
    for referencia, hipotesis in pares:
        esperado = interpretar(referencia, umbral=umbral)
        obtenido = interpretar(hipotesis, umbral=umbral)
        if obtenido["modelo"] == esperado["modelo"]:
            mismo_modelo += 1
            mismos_parametros += obtenido["parametros"] == esperado["parametros"]
    total = len(pares)
    return {"n": total,
            "modelo": mismo_modelo / total if total else 0.0,
            "modelo_y_parametros": mismos_parametros / total if total else 0.0}
