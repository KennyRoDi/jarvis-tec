"""Recorte de los rostros antes de entrenar (C1 de la auditoría del 2026-11-21).

La app no clasifica la foto entera: detecta con YuNet, toma el rostro más grande y lo recorta con `MARGEN`
(`backend/features/vision_facial/proveedores.py`). El entrenamiento debe ver lo mismo; si no, las cifras de prueba no
describen lo que corre en la demo. Este guion aplica **el mismo código** de la app (`vision_facial/recorte.py`, cargado
por su ruta para no depender de FastAPI) a cada imagen del manifiesto y escribe:

- `datos/recortes/<ruta>.png` (`a.jpg` → `a.jpg.png`, para que `a.jpg` y `a.png` no compartan recorte): el recorte, sin pérdida (PNG), de modo que la transformación de evaluación de `train.py`
  sobre él da el mismo tensor que la app sobre la foto original;
- `datos/recortes.csv`: `ruta, sha256, recorte, x, y, ancho, alto, huella, sha256_recorte` (vacíos si no hay rostro;
  `sha256_recorte` es el del PNG, que `datos.desde_manifiesto` comprueba antes de entrenar). El `sha256` es el de
  la foto original: si el manifiesto cambia, `datos.desde_manifiesto` detecta que los recortes están desactualizados. La
  `huella` resume cómo se recortó (código de `recorte.py`, que fija los umbrales de YuNet, el modelo YuNet y el margen):
  si cualquiera cambia, los recortes viejos ya no son los de la app y también se rechazan.

Las fotos sin rostro se **descartan** (la app tampoco las clasifica) y se informan por persona y clase. Termina con
error si, tras descartarlas, el conjunto deja de cumplir el SPEC (mínimo de imágenes, todas las clases en cada partición).

    python entrenamiento_vision/recortar.py
"""
import argparse
import csv
import hashlib
import importlib.util
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from PIL import Image

import particionar

CARPETA = Path(__file__).resolve().parent
RECORTES = CARPETA / "datos" / "recortes"
REGISTRO = CARPETA / "datos" / "recortes.csv"
RECORTE_APP = CARPETA.parent / "backend" / "features" / "vision_facial" / "recorte.py"
MARGEN = 0.15   # fracción del ancho y del alto del rostro; `exportar.py` lo escribe en preproceso.json (recorte_margen)
COLUMNAS = ("ruta", "sha256", "recorte", "x", "y", "ancho", "alto", "huella", "sha256_recorte")


def recorte_app():
    """El módulo `vision_facial/recorte.py` de la app (detección y recorte), sin importar el paquete del backend."""
    especificacion = importlib.util.spec_from_file_location("recorte_app", RECORTE_APP)
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)
    return modulo


def huella(margen: float = MARGEN, recorte: Path = RECORTE_APP) -> str:
    """Resumen de todo lo que decide el recorte: `recorte.py` (detector y umbrales), el ONNX de YuNet y el margen."""
    resumen = hashlib.sha256()
    resumen.update(recorte.read_bytes())
    resumen.update((recorte.parent / "yunet" / "face_detection_yunet_2023mar.onnx").read_bytes())
    resumen.update(repr(float(margen)).encode())
    return resumen.hexdigest()[:16]


def sha256_archivo(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def abrir(ruta: Path) -> Image.Image:
    """Como `rostros.abrir` de la app: RGB, sin rotar por EXIF."""
    with Image.open(ruta) as imagen:
        return imagen.convert("RGB")


def recortar_imagen(imagen: Image.Image, modulo, margen: float = MARGEN) -> tuple[dict | None, Image.Image | None]:
    """`(rectángulo, recorte)` del rostro más grande, o `(None, None)` si YuNet no encuentra ninguno."""
    rostros = modulo.detectar(imagen)
    if not rostros:
        return None, None
    rostro = modulo.mas_grande(rostros)
    return rostro, modulo.recortar(imagen, rostro, margen)


def ruta_recorte(ruta: str) -> str:
    """Conserva la extensión original: `a.jpg` → `a.jpg.png`, así dos fotos con el mismo nombre no se pisan."""
    return Path(ruta).as_posix() + ".png"


def recortar_todo(filas: list[dict], crudos: Path, destino: Path, modulo, margen: float = MARGEN,
                  progreso: Callable[[int, int], None] | None = None) -> list[dict]:
    """Recorta cada fila del manifiesto en `destino` y devuelve las filas del registro (en el orden del manifiesto)."""
    registro, firma = [], huella(margen)
    for indice, fila in enumerate(filas, start=1):
        rostro, recorte = recortar_imagen(abrir(crudos / fila["ruta"]), modulo, margen)
        entrada = {"ruta": fila["ruta"], "sha256": fila["sha256"], "recorte": "", "x": "", "y": "", "ancho": "", "alto": "",
                   "huella": firma, "sha256_recorte": ""}
        if rostro is not None:
            relativa = ruta_recorte(fila["ruta"])
            (destino / relativa).parent.mkdir(parents=True, exist_ok=True)
            recorte.save(destino / relativa, format="PNG")
            entrada.update(recorte=relativa, sha256_recorte=sha256_archivo(destino / relativa),
                           **{clave: rostro[clave] for clave in ("x", "y", "ancho", "alto")})
        registro.append(entrada)
        if progreso:
            progreso(indice, len(filas))
    return registro


def escribir_registro(registro: list[dict], ruta: Path = REGISTRO) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(registro)


def leer_registro(ruta: Path = REGISTRO) -> dict[str, dict]:
    """`{ruta original: fila}` de `recortes.csv`; error claro si aún no se recortó."""
    if not ruta.is_file():
        raise particionar.ErrorDatos(f"No existe {ruta}: correr `python entrenamiento_vision/recortar.py` antes de entrenar.")
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return {fila["ruta"]: fila for fila in csv.DictReader(archivo)}


def conservadas(filas: list[dict], registro: dict[str, dict], esperada: str | None = None) -> list[dict]:
    """Las filas del manifiesto con rostro. Falla si a alguna le falta su recorte, si el recorte es de otra foto o si se
    hizo con otro recorte (`huella` distinta de `esperada`, por omisión la del código y el margen actuales)."""
    esperada = huella() if esperada is None else esperada
    faltan = [fila["ruta"] for fila in filas if fila["ruta"] not in registro]
    presentes = [fila["ruta"] for fila in filas if fila["ruta"] in registro]
    originales = {fila["ruta"]: fila["sha256"] for fila in filas}
    distintas = [ruta for ruta in presentes if registro[ruta]["sha256"] != originales[ruta]]
    viejas = [ruta for ruta in presentes if ruta not in distintas and registro[ruta].get("huella") != esperada]
    if faltan or distintas or viejas:
        ejemplos = ", ".join((faltan + distintas + viejas)[:3])
        raise particionar.ErrorDatos(f"Recortes desactualizados ({len(faltan)} sin recorte, {len(distintas)} de otra foto, "
                                     f"{len(viejas)} con otro recorte o margen; p. ej. {ejemplos}): volver a correr `recortar.py`.")
    return [fila for fila in filas if registro[fila["ruta"]]["recorte"]]


def descartes(filas: list[dict], registro: dict[str, dict]) -> Counter:
    """Fotos sin rostro por `(persona, clase)`."""
    return Counter((fila["persona"], fila["clase"]) for fila in filas if not registro[fila["ruta"]]["recorte"])


def main(argumentos: list[str] | None = None) -> int:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--manifiesto", type=Path, default=particionar.MANIFIESTO)
    lector.add_argument("--crudos", type=Path, default=particionar.CRUDOS)
    lector.add_argument("--destino", type=Path, default=RECORTES)
    lector.add_argument("--registro", type=Path, default=REGISTRO)
    opciones = lector.parse_args(argumentos)
    filas = particionar.leer(opciones.manifiesto)
    errores = particionar.verificar(filas)
    if errores:
        print("El manifiesto no cumple el SPEC:\n- " + "\n- ".join(errores), file=sys.stderr)
        return 1
    registro = recortar_todo(filas, opciones.crudos, opciones.destino, recorte_app(),
                             progreso=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
    print()
    escribir_registro(registro, opciones.registro)
    por_ruta = {fila["ruta"]: fila for fila in registro}
    sin_rostro = descartes(filas, por_ruta)
    print(f"{len(filas) - sum(sin_rostro.values())} de {len(filas)} fotos con rostro; descartadas por persona y clase:")
    for (persona, clase), cantidad in sorted(sin_rostro.items()):
        print(f"  {persona} {clase}: {cantidad}")
    quedan = conservadas(filas, por_ruta)
    print(particionar.resumen(quedan))
    errores = particionar.verificar(quedan)
    if errores:
        print("Tras descartar las fotos sin rostro, el conjunto no cumple el SPEC:\n- " + "\n- ".join(errores), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
