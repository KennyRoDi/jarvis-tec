"""Importa KDEF (Karolinska Directed Emotional Faces) a `datos/crudos/` para entrenar sin fotos propias.

KDEF tiene 70 actores (35 mujeres y 35 hombres), cada uno fotografiado en dos sesiones (A y B) con 7 expresiones y 5
ángulos. Cada archivo se llama `<sesión><sexo><número><expresión><ángulo>.JPG`, p. ej. `AF01HAS.JPG` (sesión A, mujer 01,
felicidad, de frente). Se usan las 4 clases de la app (HA, SA, SU y NE) y se descartan AF (miedo), AN (enojo) y DI (asco).

**Una persona = un actor, con sus dos sesiones juntas** (`kdef_f01` reúne `AF01` y `BF01`): si cada sesión fuera una
persona, el mismo rostro quedaría en entrenamiento y en prueba (fuga). Después se corre la cadena de siempre:
`particionar.py` (partición por persona), `recortar.py`, `train.py --fuente propio`.

La licencia de KDEF permite el uso académico no comercial y **no** la redistribución: las fotos no se versionan
(`datos/crudos/` está en `.gitignore`) y los actores se registran en `personas.csv` sin permiso de publicar, de video ni de
figuras (las figuras de errores salen sin imagen).

    python entrenamiento_vision/importar_kdef.py --origen ruta/a/KDEF                # de frente y medio perfil
    python entrenamiento_vision/importar_kdef.py --origen ruta/a/KDEF --angulos S    # solo de frente
"""
import argparse
import csv
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import particionar

CARPETA = Path(__file__).resolve().parent
ORIGEN = CARPETA / "datos" / "terceros" / "KDEF"
EXPRESIONES = {"HA": "felicidad", "SA": "tristeza", "SU": "sorpresa", "NE": "neutral"}
DESCARTADAS = {"AF", "AN", "DI"}
# FL/FR (perfil completo) se excluyen por defecto: YuNet casi no detecta rostros de perfil y la webcam los ve de frente.
ANGULOS = {"S": "de frente", "HL": "medio perfil izquierdo", "HR": "medio perfil derecho", "FL": "perfil izquierdo",
           "FR": "perfil derecho"}
ANGULOS_DEFECTO = ("S", "HL", "HR")
PATRON = re.compile(r"^(?P<sesion>[AB])(?P<sexo>[FM])(?P<numero>\d{2})(?P<expresion>[A-Z]{2})(?P<angulo>S|HL|HR|FL|FR)$")
PREFIJO = "kdef_"
REGISTRO_LICENCIA = "licencia_kdef"  # en fecha_consentimiento: el consentimiento lo dieron los actores a KDEF
COLUMNAS_PERSONAS = ("persona", "fecha_consentimiento", "publicar", "video", "figuras")


def interpretar(ruta: Path) -> dict | None:
    """`{persona, clase, angulo}` de un archivo de KDEF, o `None` si el nombre no sigue el patrón o la expresión no se
    usa. El sexo va en la persona porque el número se repite (F01 y M01 son actores distintos)."""
    if ruta.suffix.lower() not in particionar.EXTENSIONES:
        return None
    coincidencia = PATRON.match(ruta.stem.upper())
    if not coincidencia or coincidencia["expresion"] not in EXPRESIONES:
        return None
    return {"persona": f"{PREFIJO}{coincidencia['sexo'].lower()}{coincidencia['numero']}",
            "clase": EXPRESIONES[coincidencia["expresion"]], "angulo": coincidencia["angulo"]}


def recorrer(origen: Path, angulos: tuple[str, ...] = ANGULOS_DEFECTO) -> tuple[list[tuple[Path, dict]], Counter]:
    """Archivos elegidos (ordenados) y conteo de los descartados por motivo."""
    elegidos, descartados = [], Counter()
    for ruta in sorted(origen.rglob("*")):
        if not ruta.is_file():
            continue
        coincidencia = PATRON.match(ruta.stem.upper())
        if ruta.suffix.lower() not in particionar.EXTENSIONES or not coincidencia:
            descartados["nombre fuera del patrón"] += 1
        elif coincidencia["expresion"] in DESCARTADAS:
            descartados["expresión no usada"] += 1
        elif coincidencia["expresion"] not in EXPRESIONES:
            descartados["expresión desconocida"] += 1
        elif coincidencia["angulo"] not in angulos:
            descartados["ángulo no elegido"] += 1
        else:
            elegidos.append((ruta, interpretar(ruta)))
    return elegidos, descartados


def copiar(elegidos: list[tuple[Path, dict]], crudos: Path) -> int:
    """Copia a `crudos/<persona>/<clase>/<archivo>` (nombre en mayúsculas: KDEF mezcla `.JPG` y `.jpg`)."""
    for ruta, datos in elegidos:
        destino = crudos / datos["persona"] / datos["clase"] / f"{ruta.stem.upper()}{ruta.suffix.lower()}"
        destino.parent.mkdir(parents=True, exist_ok=True)
        if not destino.exists():
            shutil.copy2(ruta, destino)
    return len(elegidos)


def registrar(personas: set[str], ruta: Path) -> int:
    """Agrega a `personas.csv` los actores que falten, sin permisos de publicar, video ni figuras. Devuelve cuántos."""
    filas = []
    if ruta.is_file():
        with ruta.open(newline="", encoding="utf-8") as archivo:
            filas = list(csv.DictReader(archivo))
    existentes = {fila["persona"].strip() for fila in filas}
    nuevas = [{"persona": persona, "fecha_consentimiento": REGISTRO_LICENCIA, "publicar": "no", "video": "no",
               "figuras": "no"} for persona in sorted(personas - existentes)]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_PERSONAS, lineterminator="\n", extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas + nuevas)
    return len(nuevas)


def resumen(elegidos: list[tuple[Path, dict]]) -> str:
    personas = {datos["persona"] for _, datos in elegidos}
    por_clase = Counter(datos["clase"] for _, datos in elegidos)
    por_angulo = Counter(datos["angulo"] for _, datos in elegidos)
    return (f"{len(elegidos)} imágenes de {len(personas)} actores; por clase: "
            + ", ".join(f"{clase} {por_clase[clase]}" for clase in particionar.CLASES)
            + "; por ángulo: " + ", ".join(f"{angulo} {cantidad}" for angulo, cantidad in sorted(por_angulo.items())))


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--origen", type=Path, default=ORIGEN, help="carpeta de KDEF descomprimida (con AF01/, AM01/…)")
    parser.add_argument("--angulos", nargs="+", choices=tuple(ANGULOS), default=list(ANGULOS_DEFECTO))
    parser.add_argument("--crudos", type=Path, default=particionar.CRUDOS)
    parser.add_argument("--personas", type=Path, default=particionar.PERSONAS)
    opciones = parser.parse_args(argumentos)
    if not opciones.origen.is_dir():
        print(f"ERROR: no está KDEF en {opciones.origen} (pedirlo en kdef.se y descomprimirlo ahí).", file=sys.stderr)
        return 1
    elegidos, descartados = recorrer(opciones.origen, tuple(opciones.angulos))
    if not elegidos:
        print(f"ERROR: ningún archivo de KDEF reconocido en {opciones.origen}.", file=sys.stderr)
        return 1
    copiar(elegidos, opciones.crudos)
    nuevas = registrar({datos["persona"] for _, datos in elegidos}, opciones.personas)
    print(resumen(elegidos))
    for motivo, cantidad in sorted(descartados.items()):
        print(f"Descartados ({motivo}): {cantidad}")
    print(f"{nuevas} actores nuevos en {opciones.personas.name}. Siguiente: particionar.py y recortar.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
