"""Asociación de un texto libre ("JarvisTEC precio del bitcoin para mañana") con un modelo de ML.

Cada modelo declara sus frases en MODELO_INFO["comandos"]; se elige la frase más larga contenida en el texto.
Los parámetros se deducen del texto solo para los campos que el `Entrada` del modelo declara (SPEC.md, tarea 2),
y el tono de `respuesta_texto` depende de la emoción (SPEC.md, "Tono según la emoción").
"""
import importlib
import re
import unicodedata
from datetime import date, timedelta

from core.modelos import REGISTRO

PALABRAS_ACTIVACION = ("jarvistec", "jarvis tec", "jarvis")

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


def interpretar(texto: str, emocion: str | None = None) -> dict:
    limpio = normalizar(texto)
    for palabra in PALABRAS_ACTIVACION:
        if limpio.startswith(palabra + " "):
            limpio = limpio[len(palabra) + 1:]
            break

    mejor, largo = None, 0
    for modelo in REGISTRO.values():
        for comando in modelo.info.get("comandos", []):
            frase = normalizar(comando)
            if frase and frase in limpio and len(frase) > largo:
                mejor, largo = modelo, len(frase)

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
