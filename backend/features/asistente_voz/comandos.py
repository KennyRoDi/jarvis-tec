"""Asociación de un texto libre ("JarvisTEC precio del bitcoin para mañana") con un modelo de ML.

Cada modelo declara sus frases en MODELO_INFO["comandos"]. Se elige la frase más larga contenida en el texto como
palabras completas; si ninguna aparece tal cual, la más parecida a un tramo del texto (corrección contra los comandos,
tarea A-04: el reconocedor propio puede escribir "presio del bitcon"). Los parámetros se deducen del texto solo para
los campos que el `Entrada` del modelo declara (SPEC.md, tarea 2), y el tono de `respuesta_texto` depende de la emoción
(SPEC.md, "Tono según la emoción").
"""
import importlib
import re
import unicodedata
from datetime import date, timedelta

from core.modelos import REGISTRO

PALABRAS_ACTIVACION = ("jarvistec", "jarvis tec", "jarvis")

# Similitud mínima (1 − distancia de edición / largo) para aceptar un comando que no aparece tal cual. Elegida con
# `experimento_intencion.py` sobre las frases de entrenamiento y errores simulados (ver SPEC.md, "Corrección"): es la
# de mayor acierto sin falsos positivos. Con 0.85, un comando de 6 letras o menos ("bolsa", "churn") solo se acepta exacto.
UMBRAL_SIMILITUD = 0.85

NUMEROS = {
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
    "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "veinte": 20, "treinta": 30,
}
# "en 3 dias", "en tres dias", "dentro de 5 dias"
_EN_N_DIAS = re.compile(r"\b(?:en|dentro de) (\d+|" + "|".join(NUMEROS) + r") dias?\b")

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
         "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
_MES = "(" + "|".join(MESES) + ")"
# "15 de marzo", "primero de marzo de 2018", "1 de marzo del 2018"
_DIA_MES = re.compile(r"\b(\d{1,2}|primero) de " + _MES + r"(?: del? (\d{4}))?\b")
# "marzo de 2018", "marzo del 2018" o solo "marzo"
_MES_ANIO = re.compile(r"\b" + _MES + r"(?: del? (\d{4}))?\b")
DIA_DEL_MES = 15  # sin día ("en marzo") se toma la mitad del mes

# Apertura según la emoción (determinista). Sin emoción o neutral: sin apertura.
APERTURAS = {
    "felicidad": "¡Qué buena energía! Con gusto.",
    "tristeza": "Te noto algo decaído; vamos a ver si te traigo una buena noticia.",
    "enojo": "Entendido.",
    "sorpresa": "¡Veamos qué dicen los datos!",
    "miedo": "Tranquilo, vamos paso a paso.",
    "desprecio": "Muy bien, a lo concreto.",
    "disgusto": "De acuerdo, vamos directo al dato.",
    "neutral": "",
}
# Atributo del router del modelo con alias hablados de un campo con `enum` (nombre sin tilde → valor)
ALIAS_POR_CAMPO = {"simbolo": "ALIAS_SIMBOLOS", "region": "ALIAS_REGIONES", "tipo": "ALIAS_TIPOS"}


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos y con espacios simples: "¿Cuánto  vale?" -> "cuanto vale"."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", sin_tildes.lower()).split())


def dias_en_texto(limpio: str) -> int | None:
    """"pasado manana" → 2, "manana" → 1, "en N dias" → N (cifras o palabras); None si no lo dice."""
    if coincidencia := _EN_N_DIAS.search(limpio):
        valor = coincidencia.group(1)
        return int(valor) if valor.isdigit() else NUMEROS[valor]
    if re.search(r"\bpasado manana\b", limpio):
        return 2
    if re.search(r"\bmanana\b", limpio):
        return 1
    return None


def fecha_en_texto(limpio: str, hoy: date) -> date | None:
    """"15 de marzo de 2018" → 2018-03-15; sin año, el de `hoy`; sin día, el 15. "hoy", "manana" y "en N dias" cuentan
    desde `hoy`. None si no dice una fecha válida."""
    try:
        if coincidencia := _DIA_MES.search(limpio):
            dia, mes, anio = coincidencia.groups()
            return date(int(anio or hoy.year), MESES[mes], 1 if dia == "primero" else int(dia))
        if coincidencia := _MES_ANIO.search(limpio):
            mes, anio = coincidencia.groups()
            return date(int(anio or hoy.year), MESES[mes], DIA_DEL_MES)
    except ValueError:  # "31 de febrero"
        return None
    if (dias := dias_en_texto(limpio)) is not None:
        return hoy + timedelta(days=dias)
    if re.search(r"\bhoy\b", limpio):
        return hoy
    return None


def _alias(modelo, campo: str) -> dict:
    atributo = ALIAS_POR_CAMPO.get(campo)
    if not atributo:
        return {}
    modulo = importlib.import_module(f"features.{modelo.id}.router")
    return getattr(modulo, atributo, {})


def valor_enum(modelo, campo: str, opciones: list, limpio: str):
    """Valor del `enum` dicho en el texto, por su nombre ("msft") o por un alias del modelo ("microsoft"). Si se
    dicen varios, gana el más largo: "oeste de texas" antes que "oeste"."""
    candidatos = {normalizar(opcion): opcion for opcion in opciones if isinstance(opcion, str)}
    candidatos |= {normalizar(alias): valor for alias, valor in _alias(modelo, campo).items() if valor in opciones}
    dichos = [nombre for nombre in candidatos if nombre and re.search(rf"\b{re.escape(nombre)}\b", limpio)]
    return candidatos[max(dichos, key=len)] if dichos else None


def extraer_parametros(modelo, limpio: str, hoy: date | None = None) -> dict:
    """Parámetros deducibles del texto, solo con los nombres de campo del `Entrada` del modelo."""
    if modelo.entrada is None:
        return {}
    propiedades = modelo.entrada.model_json_schema().get("properties", {})
    parametros = {}
    if "dias_adelante" in propiedades and (dias := dias_en_texto(limpio)) is not None:
        parametros["dias_adelante"] = dias
    for campo, esquema in propiedades.items():
        if esquema.get("format") == "date" and (fecha := fecha_en_texto(limpio, hoy or date.today())) is not None:
            parametros[campo] = fecha.isoformat()
    # Solo campos con alias declarados: un enum de una letra (Y/N, F/M) chocaría con palabras como "y".
    for campo in ALIAS_POR_CAMPO:
        esquema = propiedades.get(campo, {})
        if "enum" in esquema and (valor := valor_enum(modelo, campo, esquema["enum"], limpio)) is not None:
            parametros[campo] = valor
    return parametros


def con_tono(texto: str, emocion: str | None) -> str:
    apertura = APERTURAS.get(emocion or "neutral", "")
    return f"{apertura} {texto}" if apertura else texto


def distancia_edicion(primera: str, segunda: str) -> int:
    """Levenshtein: cuántas letras hay que insertar, borrar o cambiar para pasar de una cadena a la otra."""
    if len(primera) < len(segunda):
        primera, segunda = segunda, primera
    fila_anterior = list(range(len(segunda) + 1))
    for posicion, letra in enumerate(primera, start=1):
        fila_actual = [posicion]
        for columna, otra_letra in enumerate(segunda, start=1):
            fila_actual.append(min(fila_anterior[columna] + 1,  # borrar
                                   fila_actual[columna - 1] + 1,  # insertar
                                   fila_anterior[columna - 1] + (letra != otra_letra)))  # cambiar (o igual)
        fila_anterior = fila_actual
    return fila_anterior[-1]


def similitud(primera: str, segunda: str) -> float:
    """1 si son iguales y 0 si no comparten nada: 1 − distancia de edición / largo de la más larga."""
    largo = max(len(primera), len(segunda))
    return 1 - distancia_edicion(primera, segunda) / largo if largo else 1.0


def _comandos_normalizados() -> list[tuple]:
    return [(modelo, frase) for modelo in REGISTRO.values()
            for frase in (normalizar(comando) for comando in modelo.info.get("comandos", [])) if frase]


def comando_exacto(limpio: str):
    """(modelo, frase) de la frase más larga que aparece en el texto como palabras completas: "bolsa" no está en
    "embolsado". None si ninguna aparece."""
    dichas = [(modelo, frase) for modelo, frase in _comandos_normalizados()
              if re.search(rf"\b{re.escape(frase)}\b", limpio)]
    return max(dichas, key=lambda par: len(par[1])) if dichas else None


def comando_aproximado(limpio: str, umbral: float = UMBRAL_SIMILITUD):
    """(modelo, frase, similitud) del comando más parecido a un tramo de palabras seguidas del texto, si llega al
    umbral. El tramo tiene una palabra más o menos que el comando, porque el reconocedor puede juntar o separar
    palabras ("bit coin"). Con empate gana el comando más largo. None si ninguno llega."""
    palabras = limpio.split()
    mejor = None
    for modelo, frase in _comandos_normalizados():
        largo_frase = len(frase.split())
        for largo_tramo in {max(1, largo_frase - 1), largo_frase, largo_frase + 1}:
            for inicio in range(len(palabras) - largo_tramo + 1):
                tramo = " ".join(palabras[inicio:inicio + largo_tramo])
                if 1 - abs(len(tramo) - len(frase)) / max(len(tramo), len(frase)) < umbral:
                    continue  # la diferencia de largo ya basta para no llegar al umbral
                parecido = similitud(tramo, frase)
                if parecido >= umbral and (mejor is None or (parecido, len(frase)) > (mejor[2], len(mejor[1]))):
                    mejor = (modelo, frase, parecido)
    return mejor


def asociar_modelo(limpio: str, umbral: float = UMBRAL_SIMILITUD):
    """Modelo del comando dicho: primero la coincidencia exacta y, si no hay, la aproximada. None si no hay ninguna."""
    if encontrado := comando_exacto(limpio):
        return encontrado[0]
    if encontrado := comando_aproximado(limpio, umbral):
        return encontrado[0]
    return None


def limpiar(texto: str) -> str:
    """Texto normalizado y sin la palabra de activación del inicio ("JarvisTEC, ..." → "...")."""
    limpio = normalizar(texto)
    for palabra in PALABRAS_ACTIVACION:
        if limpio.startswith(palabra + " "):
            return limpio[len(palabra) + 1:]
    return limpio


def interpretar(texto: str, emocion: str | None = None, umbral: float = UMBRAL_SIMILITUD) -> dict:
    limpio = limpiar(texto)
    mejor = asociar_modelo(limpio, umbral)
    if mejor is None:
        return {
            "reconocido": False,
            "modelo": None,
            "parametros": {},
            "emocion": emocion,
            "respuesta_texto": con_tono("No entendí el comando. Puede pedirme, por ejemplo, el precio del bitcoin.", emocion),
        }
    return {
        "reconocido": True,
        "modelo": mejor.info["slug"],
        "parametros": extraer_parametros(mejor, limpio),
        "emocion": emocion,
        "respuesta_texto": con_tono(f"Consultando el modelo: {mejor.info['nombre']}.", emocion),
    }
