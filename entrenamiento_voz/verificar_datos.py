"""Verifica el conjunto de audios antes de entrenar (tarea A-01, criterio de aceptación del backlog).

Comprueba que `datos/transcripciones.csv`, `frases.txt` y los WAV de `datos/crudos/` cumplen el enunciado (§3.1):
formato uniforme (WAV PCM 16 bits, mono, 16 kHz), duración de 0.5 a 15 s, transcripciones normalizadas, al menos
100 audios y ninguna frase de validación en el entrenamiento (si no, el WER mediría memoria y no reconocimiento).

Uso (desde la raíz del repositorio):
    python entrenamiento_voz/verificar_datos.py               todo, con los audios (se descargan del Release)
    python entrenamiento_voz/verificar_datos.py --sin-audios  solo frases y transcripciones (sin los WAV)

Termina con código 1 si encuentra algún problema, para poder usarlo en la CI.
"""
import argparse
import csv
import hashlib
import re
import sys
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
ARCHIVO_FRASES = CARPETA / "frases.txt"
ARCHIVO_TRANSCRIPCIONES = CARPETA / "datos" / "transcripciones.csv"
CARPETA_AUDIOS = CARPETA / "datos" / "crudos"

MINIMO_AUDIOS = 100  # enunciado §3.1
FRECUENCIA = 16_000
DURACION_MINIMA_S = 0.5
DURACION_MAXIMA_S = 15.0  # límite de `/api/voz/transcribir`
TOLERANCIA_DURACION_S = 0.01  # la duración del CSV está redondeada a centésimas
PARTICIONES = ("entrenamiento", "validacion")
COLUMNAS = ("archivo", "hablante", "frase_id", "texto", "texto_normalizado", "particion", "duracion_s")
PATRON_HABLANTE = re.compile(r"^h\d{2}$")  # identificadores anónimos: h01, h02…
PATRON_ARCHIVO = re.compile(r"^(\d{3})_(h\d{2})\.wav$")  # número de frase y hablante: 012_h01.wav


@dataclass(frozen=True)
class Frase:
    frase_id: int
    texto: str
    particion: str


@dataclass
class Informe:
    """Problemas encontrados y cifras para `DATASET.md`."""
    problemas: list[str] = field(default_factory=list)
    audios_por_particion: dict[str, int] = field(default_factory=dict)
    frases_por_particion: dict[str, int] = field(default_factory=dict)
    segundos_por_particion: dict[str, float] = field(default_factory=dict)
    hablantes: set[str] = field(default_factory=set)


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos y con espacios simples: la misma regla que
    `backend/features/asistente_voz/comandos.normalizar` (una prueba lo comprueba)."""
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", sin_tildes.lower()).split())


def leer_frases(ruta: Path, informe: Informe) -> dict[int, Frase]:
    """Frases de `frases.txt` (`particion | texto`), numeradas desde 1 sin contar comentarios ni líneas vacías."""
    frases = {}
    for numero_linea, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), start=1):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        particion, separador, texto = (parte.strip() for parte in linea.partition("|"))
        if not separador or particion not in PARTICIONES or not texto:
            informe.problemas.append(f"{ruta.name}, línea {numero_linea}: se esperaba 'particion | texto'")
            continue
        frase_id = len(frases) + 1
        frases[frase_id] = Frase(frase_id, texto, particion)
    return frases


def revisar_fuga_de_frases(frases: dict[int, Frase], informe: Informe) -> None:
    """Una misma frase (ya normalizada) no puede aparecer dos veces, y menos en las dos particiones."""
    particiones_por_texto: dict[str, list[str]] = {}
    for frase in frases.values():
        particiones_por_texto.setdefault(normalizar(frase.texto), []).append(frase.particion)
    for texto, particiones in particiones_por_texto.items():
        if len(set(particiones)) > 1:
            informe.problemas.append(f"fuga: la frase «{texto}» está en entrenamiento y en validación")
        elif len(particiones) > 1:
            informe.problemas.append(f"frase repetida en {particiones[0]}: «{texto}»")


def leer_transcripciones(ruta: Path, informe: Informe) -> list[dict]:
    with ruta.open(encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        if tuple(lector.fieldnames or ()) != COLUMNAS:
            informe.problemas.append(f"{ruta.name}: columnas {lector.fieldnames}, se esperaban {list(COLUMNAS)}")
            return []
        return list(lector)


def revisar_fila(fila: dict, frases: dict[int, Frase], informe: Informe) -> None:
    """Que la fila coincida con su frase de `frases.txt`, con su nombre de archivo y con la normalización."""
    archivo = fila["archivo"]
    nombre = PATRON_ARCHIVO.match(archivo)
    if not nombre:
        informe.problemas.append(f"{archivo}: el nombre debe ser NNN_hXX.wav")
    if not PATRON_HABLANTE.match(fila["hablante"]):
        informe.problemas.append(f"{archivo}: hablante «{fila['hablante']}» no es un identificador anónimo (h01, h02…)")
    if not fila["frase_id"].isdigit() or int(fila["frase_id"]) not in frases:
        informe.problemas.append(f"{archivo}: frase_id «{fila['frase_id']}» no existe en frases.txt")
        return
    frase = frases[int(fila["frase_id"])]
    if nombre and (int(nombre.group(1)), nombre.group(2)) != (frase.frase_id, fila["hablante"]):
        informe.problemas.append(f"{archivo}: el nombre no coincide con frase_id {frase.frase_id} y hablante {fila['hablante']}")
    if fila["texto"] != frase.texto:
        informe.problemas.append(f"{archivo}: el texto no coincide con la frase {frase.frase_id} de frases.txt")
    if fila["particion"] != frase.particion:
        informe.problemas.append(f"{archivo}: partición «{fila['particion']}», en frases.txt es «{frase.particion}»")
    if fila["texto_normalizado"] != normalizar(fila["texto"]):
        informe.problemas.append(f"{archivo}: texto_normalizado no está normalizado («{fila['texto_normalizado']}»)")


def revisar_audio(ruta: Path, duracion_anotada: str, informe: Informe) -> tuple[float, str] | None:
    """Formato y duración de un WAV. Devuelve su duración y el SHA-256 de las muestras, o None si no se pudo leer."""
    if not ruta.exists():
        informe.problemas.append(f"{ruta.name}: falta el archivo de audio")
        return None
    try:
        with wave.open(str(ruta)) as audio:
            formato = (audio.getnchannels(), audio.getframerate(), audio.getsampwidth())
            muestras = audio.readframes(audio.getnframes())
            duracion_s = audio.getnframes() / audio.getframerate()
    except (wave.Error, EOFError) as error:
        informe.problemas.append(f"{ruta.name}: no es un WAV PCM válido ({error})")
        return None
    if formato != (1, FRECUENCIA, 2):
        informe.problemas.append(f"{ruta.name}: {formato[0]} canal(es), {formato[1]} Hz, {8 * formato[2]} bits; "
                                 f"se espera mono, {FRECUENCIA} Hz, 16 bits")
    if not DURACION_MINIMA_S <= duracion_s <= DURACION_MAXIMA_S:
        informe.problemas.append(f"{ruta.name}: dura {duracion_s:.2f} s (permitido: {DURACION_MINIMA_S} a {DURACION_MAXIMA_S} s)")
    try:
        if abs(float(duracion_anotada) - duracion_s) > TOLERANCIA_DURACION_S:
            informe.problemas.append(f"{ruta.name}: duracion_s dice {duracion_anotada} y el audio dura {duracion_s:.2f} s")
    except ValueError:
        informe.problemas.append(f"{ruta.name}: duracion_s «{duracion_anotada}» no es un número")
    return duracion_s, hashlib.sha256(muestras).hexdigest()


def verificar(ruta_frases: Path = ARCHIVO_FRASES, ruta_transcripciones: Path = ARCHIVO_TRANSCRIPCIONES,
              carpeta_audios: Path | None = CARPETA_AUDIOS) -> Informe:
    """Revisa todo el conjunto. Con `carpeta_audios=None` no abre los WAV (para la CI, que no los tiene)."""
    informe = Informe()
    frases = leer_frases(ruta_frases, informe)
    revisar_fuga_de_frases(frases, informe)
    filas = leer_transcripciones(ruta_transcripciones, informe)

    archivos_vistos = set()
    audio_por_huella: dict[str, str] = {}
    for fila in filas:
        archivo = fila["archivo"]
        if archivo in archivos_vistos:
            informe.problemas.append(f"{archivo}: aparece más de una vez en transcripciones.csv")
            continue
        archivos_vistos.add(archivo)
        revisar_fila(fila, frases, informe)
        informe.hablantes.add(fila["hablante"])
        particion = fila["particion"]
        informe.audios_por_particion[particion] = informe.audios_por_particion.get(particion, 0) + 1
        segundos = float(fila["duracion_s"]) if fila["duracion_s"].replace(".", "", 1).isdigit() else 0.0
        if carpeta_audios is not None and (resultado := revisar_audio(carpeta_audios / archivo, fila["duracion_s"], informe)):
            segundos, huella = resultado
            if huella in audio_por_huella:
                informe.problemas.append(f"{archivo}: es el mismo audio que {audio_por_huella[huella]}")
            audio_por_huella.setdefault(huella, archivo)
        informe.segundos_por_particion[particion] = informe.segundos_por_particion.get(particion, 0.0) + segundos

    for particion in PARTICIONES:
        frases_grabadas = {fila["frase_id"] for fila in filas if fila["particion"] == particion}
        informe.frases_por_particion[particion] = len(frases_grabadas)
        if not frases_grabadas:
            informe.problemas.append(f"no hay audios de {particion}")
    if len(archivos_vistos) < MINIMO_AUDIOS:
        informe.problemas.append(f"hay {len(archivos_vistos)} audios; el enunciado pide al menos {MINIMO_AUDIOS}")
    if carpeta_audios is not None and carpeta_audios.exists():
        for sobrante in sorted({ruta.name for ruta in carpeta_audios.glob("*.wav")} - archivos_vistos):
            informe.problemas.append(f"{sobrante}: está en {carpeta_audios.name}/ pero no en transcripciones.csv")
    return informe


def imprimir(informe: Informe) -> None:
    print(f"Hablantes: {len(informe.hablantes)} ({', '.join(sorted(informe.hablantes))})")
    for particion in PARTICIONES:
        segundos = informe.segundos_por_particion.get(particion, 0.0)
        print(f"{particion:>13}: {informe.audios_por_particion.get(particion, 0)} audios, "
              f"{informe.frases_por_particion.get(particion, 0)} frases distintas, {segundos:.1f} s ({segundos / 60:.1f} min)")
    if informe.problemas:
        print(f"\n{len(informe.problemas)} problema(s):")
        for problema in informe.problemas:
            print(f"  - {problema}")
    else:
        print("\nTodo en orden: formato, duración, transcripciones y partición sin fuga.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consolas de Windows con otra página de códigos
    argumentos = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumentos.add_argument("--sin-audios", action="store_true", help="no abrir los WAV (solo frases y transcripciones)")
    opciones = argumentos.parse_args()
    if not opciones.sin_audios and not CARPETA_AUDIOS.exists():
        print(f"No existe {CARPETA_AUDIOS}: descargue los audios del Release o use --sin-audios.")
        return 1
    informe = verificar(carpeta_audios=None if opciones.sin_audios else CARPETA_AUDIOS)
    imprimir(informe)
    return 1 if informe.problemas else 0


if __name__ == "__main__":
    sys.exit(main())
