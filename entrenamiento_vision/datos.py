"""Fuentes de imágenes para el entrenamiento (V-02): el conjunto propio (manifiesto de V-01) y FER-2013 (solo desarrollo).

Cada fuente devuelve una lista de `Muestra` con su partición ya fijada; `train.py` no decide particiones.
"""
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

import importar_kdef
import particionar
import recortar

CLASES = particionar.CLASES
PARTICIONES = particionar.PARTICIONES
CARPETA = Path(__file__).resolve().parent
FER2013 = CARPETA / "datos" / "desarrollo" / "fer2013"
# FER-2013 (Kaggle msambare/fer2013) → clases propias; angry, disgust y fear no se usan.
MAPEO_FER = {"happy": "felicidad", "sad": "tristeza", "surprise": "sorpresa", "neutral": "neutral"}


@dataclass(frozen=True)
class Muestra:
    ruta: Path
    clase: str
    particion: str
    persona: str | None = None  # None en FER-2013: no se sabe quién aparece en cada imagen

    @property
    def etiqueta(self) -> int:
        return CLASES.index(self.clase)


def desde_manifiesto(filas: list[dict] | None = None, recortes: Path | None = None,
                     registro: dict[str, dict] | None = None) -> list[Muestra]:
    """Conjunto propio: la partición por persona del manifiesto (V-01), verificado antes de usarlo, con **los recortes del
    rostro** de `recortar.py` (lo mismo que clasifica la app). Las fotos sin rostro se descartan; falla si los recortes
    están desactualizados o si, sin esas fotos, el conjunto deja de cumplir el SPEC."""
    filas = particionar.leer() if filas is None else filas
    errores = particionar.verificar(filas)
    if errores:
        raise particionar.ErrorDatos("El manifiesto no cumple el SPEC: " + "; ".join(errores))
    registro = recortar.leer_registro() if registro is None else registro
    quedan = recortar.conservadas(filas, registro)
    errores = particionar.verificar(quedan)
    if errores:
        raise particionar.ErrorDatos("Sin las fotos sin rostro, el conjunto no cumple el SPEC: " + "; ".join(errores))
    recortes = recortes or recortar.RECORTES
    verificar_recortes(quedan, registro, recortes)
    return [Muestra(recortes / registro[fila["ruta"]]["recorte"], fila["clase"], fila["particion"], fila["persona"])
            for fila in quedan]


def verificar_recortes(filas: list[dict], registro: dict[str, dict], recortes: Path) -> None:
    """Cada recorte existe y es el que escribió `recortar.py` (su SHA-256): un zip del Release o una copia a Colab
    incompletos o de otra corrida fallan aquí, no en silencio a mitad del entrenamiento (M4 de la auditoría)."""
    faltan, distintos = [], []
    for fila in filas:
        entrada = registro[fila["ruta"]]
        ruta = recortes / entrada["recorte"]
        if not ruta.is_file():
            faltan.append(entrada["recorte"])
        elif recortar.sha256_archivo(ruta) != entrada.get("sha256_recorte"):
            distintos.append(entrada["recorte"])
    if faltan or distintos:
        raise particionar.ErrorDatos(f"Recortes en {recortes} que no coinciden con recortes.csv ({len(faltan)} faltan, "
                                     f"{len(distintos)} distintos; p. ej. {', '.join((faltan + distintos)[:3])}): "
                                     "copiar de nuevo la carpeta o volver a correr `recortar.py`.")


def _imagenes(carpeta: Path) -> list[Path]:
    return sorted(ruta for ruta in carpeta.glob("*") if ruta.suffix.lower() in {".jpg", ".jpeg", ".png"})


def desde_fer2013(raiz: Path = FER2013, por_clase: int | None = 500, por_clase_prueba: int | None = 200,
                  proporcion_validacion: float = 0.15, semilla: int = particionar.SEMILLA) -> list[Muestra]:
    """FER-2013 para **desarrollo**: `train/` se divide en entrenamiento y validación estratificados al azar (no hay
    personas, así que no puede partirse por persona) y `test/` es la prueba. `por_clase` limita las imágenes por clase
    para que una corrida en CPU sea corta (`None` = todas)."""
    if not (raiz / "train").is_dir():
        raise FileNotFoundError(f"No está FER-2013 en {raiz} (ver SPEC.md, 'Datos de desarrollo').")
    azar = random.Random(semilla)
    muestras = []
    for carpeta_fer, clase in MAPEO_FER.items():
        entrenamiento = _imagenes(raiz / "train" / carpeta_fer)
        azar.shuffle(entrenamiento)
        entrenamiento = entrenamiento[:por_clase] if por_clase else entrenamiento
        corte = round(len(entrenamiento) * proporcion_validacion)
        muestras += [Muestra(ruta, clase, "validacion") for ruta in entrenamiento[:corte]]
        muestras += [Muestra(ruta, clase, "entrenamiento") for ruta in entrenamiento[corte:]]
        prueba = _imagenes(raiz / "test" / carpeta_fer)
        azar.shuffle(prueba)
        muestras += [Muestra(ruta, clase, "prueba") for ruta in (prueba[:por_clase_prueba] if por_clase_prueba else prueba)]
    return muestras


def origen(muestras: list[Muestra]) -> str:
    """De dónde salen las imágenes del manifiesto: `kdef` (actores importados con `importar_kdef.py`), `capturas propias`
    o `kdef + capturas propias`. Va a `metricas.json` para que el paper no presente a KDEF como datos propios."""
    partes = {"kdef" if (muestra.persona or "").startswith(importar_kdef.PREFIJO) else "capturas propias"
              for muestra in muestras}
    return " + ".join(sorted(partes))


def por_particion(muestras: list[Muestra]) -> dict[str, list[Muestra]]:
    grupos = defaultdict(list)
    for muestra in muestras:
        grupos[muestra.particion].append(muestra)
    return {particion: grupos[particion] for particion in PARTICIONES}


def abrir(ruta: Path) -> Image.Image:
    """RGB siempre (FER-2013 es gris de 48×48; las capturas propias son JPEG a color)."""
    with Image.open(ruta) as imagen:
        return imagen.convert("RGB")
