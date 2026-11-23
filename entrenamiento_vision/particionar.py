"""Manifiesto y partición del conjunto de imágenes (tarea V-01, SPEC.md).

Recorre `datos/crudos/<persona>/<clase>/*.jpg|png`, calcula el SHA-256 de cada imagen, descarta duplicados exactos y
asigna **cada persona entera** a una partición (entrenamiento / validacion / prueba). Escribe `datos/manifiesto.csv`,
que se versiona y fija la partición para los dos modelos.

Solo usa la biblioteca estándar: corre en la CI y en Colab sin instalar nada.

    python entrenamiento_vision/particionar.py              # escribe el manifiesto e imprime el resumen
    python entrenamiento_vision/particionar.py --verificar  # solo valida el manifiesto existente
"""
import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
CRUDOS = CARPETA / "datos" / "crudos"
MANIFIESTO = CARPETA / "datos" / "manifiesto.csv"
PARTICION_MANUAL = CARPETA / "datos" / "particion_personas.csv"
PERSONAS = CARPETA / "datos" / "personas.csv"  # el mismo registro que capturar.py

CLASES = ("felicidad", "tristeza", "sorpresa", "neutral")
PARTICIONES = ("entrenamiento", "validacion", "prueba")
PROPORCIONES = (0.70, 0.15, 0.15)
EXTENSIONES = {".jpg", ".jpeg", ".png"}
SEMILLA = 42
MINIMO_IMAGENES = 200  # enunciado §3.1
COLUMNAS = ("ruta", "sha256", "persona", "clase", "particion")


class ErrorDatos(Exception):
    """El conjunto no cumple una regla del SPEC (fuga, clase desconocida, mínimo de imágenes…)."""


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def recorrer(crudos: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """Filas `{ruta, sha256, persona, clase}` ordenadas por ruta y duplicados exactos `(ruta_descartada, ruta_conservada)`.
    Ante un duplicado se conserva la primera ruta en orden alfabético (resultado independiente del sistema de archivos)."""
    filas, vistos, duplicados = [], {}, []
    for ruta in sorted(crudos.glob("*/*/*")):
        if ruta.suffix.lower() not in EXTENSIONES or not ruta.is_file():
            continue
        persona, clase = ruta.parent.parent.name, ruta.parent.name
        if clase not in CLASES:
            raise ErrorDatos(f"Clase desconocida '{clase}' en {ruta} (use {', '.join(CLASES)}).")
        huella = sha256(ruta)
        relativa = ruta.relative_to(crudos).as_posix()
        if huella in vistos:
            duplicados.append((relativa, vistos[huella]))
            continue
        vistos[huella] = relativa
        filas.append({"ruta": relativa, "sha256": huella, "persona": persona, "clase": clase})
    return filas, duplicados


def leer_particion_manual(ruta: Path) -> dict[str, str]:
    """`persona,particion` fijadas a mano (opcional): prevalecen sobre la asignación automática."""
    if not ruta.is_file():
        return {}
    with ruta.open(newline="", encoding="utf-8") as archivo:
        manual = {fila["persona"]: fila["particion"] for fila in csv.DictReader(archivo)}
    invalidas = {particion for particion in manual.values() if particion not in PARTICIONES}
    if invalidas:
        raise ErrorDatos(f"Partición desconocida en {ruta.name}: {sorted(invalidas)}.")
    return manual


def asignar_personas(imagenes_por_persona: dict[str, int], manual: dict[str, str] | None = None,
                     semilla: int = SEMILLA) -> dict[str, str]:
    """Persona → partición. Las personas se barajan con la semilla y se reparten de forma voraz: cada una va a la
    partición que más lejos está de su proporción objetivo (en imágenes). Con ≥ 3 personas, ninguna partición queda vacía."""
    manual = dict(manual or {})
    asignacion = {persona: particion for persona, particion in manual.items() if persona in imagenes_por_persona}
    total = sum(imagenes_por_persona.values())
    acumulado = Counter({particion: 0 for particion in PARTICIONES})
    for persona, particion in asignacion.items():
        acumulado[particion] += imagenes_por_persona[persona]

    pendientes = sorted(persona for persona in imagenes_por_persona if persona not in asignacion)
    random.Random(semilla).shuffle(pendientes)
    for persona in pendientes:
        vacias = [particion for particion in PARTICIONES if acumulado[particion] == 0]
        if vacias and len(pendientes) - pendientes.index(persona) <= len(vacias):
            destino = vacias[0]  # quedan tantas personas como particiones vacías: no dejar ninguna sin datos
        else:
            destino = max(PARTICIONES, key=lambda particion: PROPORCIONES[PARTICIONES.index(particion)] * total
                          - acumulado[particion])
        asignacion[persona] = destino
        acumulado[destino] += imagenes_por_persona[persona]
    return asignacion


def construir(crudos: Path | None = None, manual_ruta: Path | None = None, semilla: int = SEMILLA):
    """Devuelve `(filas del manifiesto, duplicados descartados)`. Rutas por defecto: CRUDOS y PARTICION_MANUAL."""
    crudos, manual_ruta = crudos or CRUDOS, manual_ruta or PARTICION_MANUAL
    filas, duplicados = recorrer(crudos)
    por_persona = Counter(fila["persona"] for fila in filas)
    asignacion = asignar_personas(dict(por_persona), leer_particion_manual(manual_ruta), semilla)
    for fila in filas:
        fila["particion"] = asignacion[fila["persona"]]
    return filas, duplicados


def escribir(filas: list[dict], ruta: Path | None = None) -> None:
    ruta = ruta or MANIFIESTO
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def leer(ruta: Path | None = None) -> list[dict]:
    with (ruta or MANIFIESTO).open(newline="", encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def verificar(filas: list[dict], minimo: int = MINIMO_IMAGENES) -> list[str]:
    """Errores del manifiesto (lista vacía si cumple el SPEC). No hay fuga si ninguna persona ni hash está en dos
    particiones; además: clases y particiones válidas, mínimo de imágenes y todas las clases en cada partición."""
    errores = []
    particiones_por_persona, particiones_por_hash = defaultdict(set), defaultdict(set)
    for fila in filas:
        particiones_por_persona[fila["persona"]].add(fila["particion"])
        particiones_por_hash[fila["sha256"]].add(fila["particion"])
        if fila["clase"] not in CLASES:
            errores.append(f"Clase desconocida '{fila['clase']}' en {fila['ruta']}.")
        if fila["particion"] not in PARTICIONES:
            errores.append(f"Partición desconocida '{fila['particion']}' en {fila['ruta']}.")
    errores += [f"Fuga: la persona '{persona}' está en {sorted(partes)}."
                for persona, partes in sorted(particiones_por_persona.items()) if len(partes) > 1]
    errores += [f"Fuga: la imagen {huella[:12]}… está en {sorted(partes)}."
                for huella, partes in sorted(particiones_por_hash.items()) if len(partes) > 1]
    repetidos = [huella for huella, cantidad in Counter(fila["sha256"] for fila in filas).items() if cantidad > 1]
    errores += [f"Duplicado exacto en el manifiesto: {huella[:12]}…" for huella in sorted(repetidos)]
    if len(filas) < minimo:
        errores.append(f"Hay {len(filas)} imágenes; el mínimo es {minimo}.")
    presentes = {(fila["particion"], fila["clase"]) for fila in filas}
    errores += [f"La partición '{particion}' no tiene imágenes de '{clase}'."
                for particion in PARTICIONES for clase in CLASES if filas and (particion, clase) not in presentes]
    return errores


def verificar_registro(filas: list[dict], ruta: Path) -> list[str]:
    """Errores del registro de personas (B11 de la auditoría): un identificador repetido en `personas.csv`, o una
    persona del manifiesto sin registro con fecha de consentimiento. La fuga por persona solo se detecta si cada persona
    tiene **un solo** identificador: si alguien vuelve otro día, se reutiliza su `pNN` (no se crea uno nuevo)."""
    if not ruta.is_file():
        return [f"No existe {ruta.name}: registrar a cada persona antes de capturar."]
    with ruta.open(newline="", encoding="utf-8") as archivo:
        registradas = [fila for fila in csv.DictReader(archivo)]
    conteo = Counter(fila["persona"].strip() for fila in registradas)
    errores = [f"La persona '{persona}' está {cantidad} veces en {ruta.name}." for persona, cantidad in sorted(conteo.items())
               if cantidad > 1]
    con_fecha = {fila["persona"].strip() for fila in registradas if (fila.get("fecha_consentimiento") or "").strip()}
    errores += [f"La persona '{persona}' del manifiesto no tiene consentimiento registrado en {ruta.name}."
                for persona in sorted({fila["persona"] for fila in filas} - con_fecha)]
    return errores


def resumen(filas: list[dict]) -> str:
    """Tabla Markdown clase × partición (para DATASET.md) más las personas de cada partición."""
    conteo = Counter((fila["clase"], fila["particion"]) for fila in filas)
    lineas = ["| Clase | " + " | ".join(PARTICIONES) + " | Total |", "|---|" + "---|" * (len(PARTICIONES) + 1)]
    for clase in CLASES:
        valores = [conteo[(clase, particion)] for particion in PARTICIONES]
        lineas.append(f"| {clase} | " + " | ".join(map(str, valores)) + f" | {sum(valores)} |")
    totales = [sum(conteo[(clase, particion)] for clase in CLASES) for particion in PARTICIONES]
    lineas.append("| **Total** | " + " | ".join(map(str, totales)) + f" | {sum(totales)} |")
    personas = defaultdict(set)
    for fila in filas:
        personas[fila["particion"]].add(fila["persona"])
    lineas.append("")
    lineas += [f"- {particion}: {', '.join(sorted(personas[particion])) or '(ninguna)'}" for particion in PARTICIONES]
    return "\n".join(lineas)


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verificar", action="store_true", help="solo valida datos/manifiesto.csv")
    parser.add_argument("--semilla", type=int, default=SEMILLA)
    opciones = parser.parse_args(argumentos)
    try:
        if opciones.verificar:
            filas = leer()
        else:
            filas, duplicados = construir(semilla=opciones.semilla)
            for descartada, conservada in duplicados:
                print(f"Duplicado exacto descartado: {descartada} (igual a {conservada})")
            escribir(filas)
            print(f"Manifiesto: {MANIFIESTO} ({len(filas)} imágenes)")
    except ErrorDatos as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(resumen(filas))
    errores = verificar(filas) + verificar_registro(filas, PERSONAS)
    for error in errores:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
