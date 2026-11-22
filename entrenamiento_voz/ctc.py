"""Piezas del reconocedor CTC que no dependen de la red: vocabulario, espectrograma mel, aumento de datos y métricas.

Se escriben con numpy (no con torch) para que la aplicación (A-05) calcule exactamente el mismo espectrograma con los
parámetros de `featurizador.json`, sin instalar torch.
"""
import csv
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy
from scipy.signal import resample_poly

CARPETA = Path(__file__).resolve().parent
CARPETA_AUDIOS = CARPETA / "datos" / "crudos"
ARCHIVO_TRANSCRIPCIONES = CARPETA / "datos" / "transcripciones.csv"

# --- Vocabulario -----------------------------------------------------------------------------------------------------
# Índice 0 = blank de CTC ("nada en este instante"); luego el espacio y las letras. El texto normalizado no tiene tildes,
# ñ, mayúsculas ni signos (misma regla que la app), así que estos 28 símbolos bastan.
BLANK = "_"
VOCABULARIO = (BLANK, " ", *"abcdefghijklmnopqrstuvwxyz")
INDICE = {simbolo: posicion for posicion, simbolo in enumerate(VOCABULARIO)}


def codificar(texto: str) -> list[int]:
    """Texto normalizado → índices del vocabulario (sin blanks)."""
    desconocidos = sorted(set(texto) - set(VOCABULARIO[1:]))
    if desconocidos:
        raise ValueError(f"símbolos fuera del vocabulario: {desconocidos} en «{texto}»")
    return [INDICE[simbolo] for simbolo in texto]


def decodificar_voraz(indices) -> str:
    """Decodificación voraz de CTC: la salida más probable de cada cuadro, se juntan las repetidas y se quitan los
    blanks: "jj_aa_rr_vv_ii_ss" → "jarvis". Un blank entre dos letras iguales las mantiene separadas ("l_l" → "ll")."""
    letras, anterior = [], None
    for indice in indices:
        indice = int(indice)
        if indice != anterior and indice != 0:
            letras.append(VOCABULARIO[indice])
        anterior = indice
    return " ".join("".join(letras).split())


# --- Métricas --------------------------------------------------------------------------------------------------------
def distancia_edicion(referencia, hipotesis) -> int:
    """Levenshtein entre dos secuencias (letras o palabras)."""
    fila_anterior = list(range(len(hipotesis) + 1))
    for posicion, elemento in enumerate(referencia, start=1):
        fila_actual = [posicion]
        for columna, otro in enumerate(hipotesis, start=1):
            fila_actual.append(min(fila_anterior[columna] + 1, fila_actual[columna - 1] + 1,
                                   fila_anterior[columna - 1] + (elemento != otro)))
        fila_anterior = fila_actual
    return fila_anterior[-1]


def tasa_de_error(referencias: list[str], hipotesis: list[str], por_palabras: bool) -> float:
    """WER (por palabras) o CER (por caracteres) del corpus: errores totales / largo total de las referencias.
    Puede pasar de 1 si el modelo inventa más de lo que hay."""
    def unidades(texto: str):
        return texto.split() if por_palabras else list(texto)

    errores = sum(distancia_edicion(unidades(ref), unidades(hip)) for ref, hip in zip(referencias, hipotesis))
    return errores / sum(len(unidades(ref)) for ref in referencias)


# --- Espectrograma mel -----------------------------------------------------------------------------------------------
FEATURIZADOR = {
    "tipo": "mel",
    "frecuencia": 16_000,
    "ventana": 400,  # 25 ms
    "salto": 160,  # 10 ms: un cuadro cada 10 ms
    "bandas_mel": 80,
    "frecuencia_minima": 20,
    "frecuencia_maxima": 8_000,
    "normalizacion": "media cero y varianza uno por banda en cada audio",
}


def _hz_a_mel(hz):
    return 2595 * numpy.log10(1 + numpy.asarray(hz) / 700)


def _mel_a_hz(mel):
    return 700 * (10 ** (numpy.asarray(mel) / 2595) - 1)


def banco_mel(parametros: dict = FEATURIZADOR) -> numpy.ndarray:
    """Filtros triangulares en escala mel (fórmula HTK): (bandas_mel, ventana // 2 + 1)."""
    contenedores = parametros["ventana"] // 2 + 1
    frecuencias = numpy.linspace(0, parametros["frecuencia"] / 2, contenedores)
    bordes = _mel_a_hz(numpy.linspace(_hz_a_mel(parametros["frecuencia_minima"]), _hz_a_mel(parametros["frecuencia_maxima"]),
                                      parametros["bandas_mel"] + 2))
    filtros = numpy.zeros((parametros["bandas_mel"], contenedores))
    for banda in range(parametros["bandas_mel"]):
        izquierda, centro, derecha = bordes[banda:banda + 3]
        subida = (frecuencias - izquierda) / (centro - izquierda)
        bajada = (derecha - frecuencias) / (derecha - centro)
        filtros[banda] = numpy.maximum(0, numpy.minimum(subida, bajada))
    return filtros


_BANCO = banco_mel()
_HANN = numpy.hanning(FEATURIZADOR["ventana"] + 1)[:-1]


def espectrograma(onda: numpy.ndarray, parametros: dict = FEATURIZADOR) -> numpy.ndarray:
    """Onda float32 de 16 kHz → log-mel normalizado, (cuadros, bandas_mel), float32."""
    ventana, salto = parametros["ventana"], parametros["salto"]
    if len(onda) < ventana:
        onda = numpy.pad(onda, (0, ventana - len(onda)))
    cuadros = 1 + (len(onda) - ventana) // salto
    indices = numpy.arange(ventana)[None, :] + salto * numpy.arange(cuadros)[:, None]
    potencia = numpy.abs(numpy.fft.rfft(onda[indices] * _HANN, axis=1)) ** 2
    log_mel = numpy.log(potencia @ _BANCO.T + 1e-6)
    return ((log_mel - log_mel.mean(axis=0)) / (log_mel.std(axis=0) + 1e-5)).astype(numpy.float32)


# --- Aumento de datos (solo entrenamiento) ---------------------------------------------------------------------------
def cambiar_velocidad(onda: numpy.ndarray, factor: float) -> numpy.ndarray:
    """Habla más rápida (factor > 1) o más lenta: remuestrear cambia duración y tono, como la perturbación de
    velocidad de Ko et al. (2015). Factores 0.9 y 1.1 → razones 10/9 y 10/11."""
    if factor == 1.0:
        return onda
    return resample_poly(onda, 10, round(10 * factor)).astype(numpy.float32)


def agregar_ruido(onda: numpy.ndarray, snr_db: float, generador: numpy.random.Generator) -> numpy.ndarray:
    """Ruido blanco con la relación señal/ruido indicada (en dB)."""
    potencia_senal = float(numpy.mean(onda ** 2)) or 1e-10
    ruido = generador.normal(0, numpy.sqrt(potencia_senal / 10 ** (snr_db / 10)), len(onda))
    return (onda + ruido).astype(numpy.float32)


def enmascarar(caracteristicas: numpy.ndarray, generador: numpy.random.Generator, bandas: int = 2, ancho_banda: int = 12,
               tramos: int = 2, fraccion_tramo: float = 0.08) -> numpy.ndarray:
    """SpecAugment (Park et al., 2019) sin deformación temporal: tapa `bandas` franjas de frecuencia y `tramos` franjas
    de tiempo con ceros (el valor medio tras normalizar), para que la red no dependa de una sola zona."""
    resultado = caracteristicas.copy()
    cuadros, total_bandas = resultado.shape
    for _ in range(bandas):
        ancho = generador.integers(0, ancho_banda + 1)
        inicio = generador.integers(0, max(1, total_bandas - ancho))
        resultado[:, inicio:inicio + ancho] = 0
    for _ in range(tramos):
        ancho = generador.integers(0, max(1, int(fraccion_tramo * cuadros)) + 1)
        inicio = generador.integers(0, max(1, cuadros - ancho))
        resultado[inicio:inicio + ancho, :] = 0
    return resultado


# --- Datos -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ejemplo:
    archivo: str
    frase_id: int
    texto: str  # normalizado
    particion: str
    onda: numpy.ndarray


def leer_onda(ruta: Path) -> numpy.ndarray:
    with wave.open(str(ruta)) as audio:
        return numpy.frombuffer(audio.readframes(audio.getnframes()), dtype=numpy.int16).astype(numpy.float32) / 32_768


def cargar_ejemplos(ruta_transcripciones: Path = ARCHIVO_TRANSCRIPCIONES, carpeta_audios: Path = CARPETA_AUDIOS) -> list[Ejemplo]:
    with ruta_transcripciones.open(encoding="utf-8", newline="") as archivo:
        filas = sorted(csv.DictReader(archivo), key=lambda fila: fila["archivo"])
    return [Ejemplo(fila["archivo"], int(fila["frase_id"]), fila["texto_normalizado"], fila["particion"],
                    leer_onda(carpeta_audios / fila["archivo"])) for fila in filas]
