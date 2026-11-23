"""Captura de imágenes con la webcam para el conjunto de expresiones (tarea V-01, SPEC.md).

Solo captura a personas registradas en `datos/personas.csv` (identificador anónimo y fecha del consentimiento
firmado; los formularios se guardan fuera del repositorio, ver CONSENTIMIENTO.md). Para cada clase muestra la
instrucción, espera ESPACIO, cuenta 3 s y toma una ráfaga espaciada. Guarda en `datos/crudos/<persona>/<clase>/`.

    pip install -r entrenamiento_vision/requirements.txt
    python entrenamiento_vision/capturar.py --persona p01                 # las 4 clases, 20 imágenes cada una
    python entrenamiento_vision/capturar.py --persona p01 --clases tristeza --por-clase 10

Teclas: ESPACIO inicia la ráfaga · s salta la clase · q termina.
Consejo: varias sesiones cortas (otra luz, otra ropa, otro fondo) valen más que una ráfaga larga: las imágenes
de una misma ráfaga se parecen mucho y aportan poca variedad.
"""
import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
CRUDOS = CARPETA / "datos" / "crudos"
PERSONAS = CARPETA / "datos" / "personas.csv"
CLASES = ("felicidad", "tristeza", "sorpresa", "neutral")
INSTRUCCIONES = {
    "felicidad": "Sonria de forma natural",
    "tristeza": "Ponga cara triste (comisuras hacia abajo)",
    "sorpresa": "Ponga cara de sorpresa (cejas arriba, boca abierta)",
    "neutral": "Rostro relajado, sin expresion",
}
PATRON_PERSONA = re.compile(r"^p\d{2,3}$")
CUENTA_ATRAS_S = 3


def personas_con_consentimiento(ruta: Path = PERSONAS) -> set[str]:
    """Identificadores con fecha de consentimiento registrada."""
    if not ruta.is_file():
        return set()
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return {fila["persona"].strip() for fila in csv.DictReader(archivo) if fila.get("fecha_consentimiento", "").strip()}


PERMISOS = ("publicar", "video", "figuras")  # columnas sí/no de datos/personas.csv, una por casilla de CONSENTIMIENTO.md


def permisos(ruta: Path = PERSONAS) -> dict[str, set[str]]:
    """`{persona: permisos aceptados}` de las personas con consentimiento. Una columna ausente o distinta de `si` cuenta
    como **no** (A7 de la auditoría): nada se publica ni aparece en una figura sin la casilla marcada."""
    if not ruta.is_file():
        return {}
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return {fila["persona"].strip(): {permiso for permiso in PERMISOS
                                          if (fila.get(permiso) or "").strip().lower() in ("si", "sí")}
                for fila in csv.DictReader(archivo) if (fila.get("fecha_consentimiento") or "").strip()}


def validar_persona(persona: str, registradas: set[str]) -> None:
    if not PATRON_PERSONA.match(persona):
        raise ValueError(f"Identificador '{persona}' inválido: use p01, p02… (nunca el nombre de la persona).")
    if persona not in registradas:
        raise ValueError(f"'{persona}' no tiene consentimiento registrado en {PERSONAS.name}.")


def nombre_archivo(persona: str, clase: str, instante: datetime, indice: int) -> str:
    return f"{persona}_{clase}_{instante:%Y%m%d%H%M%S}_{indice:03d}.jpg"


def capturar(persona: str, clases: list[str], por_clase: int, intervalo: float, camara: int) -> int:
    import cv2  # solo aquí: el resto del módulo se prueba sin OpenCV

    video = cv2.VideoCapture(camara)
    video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not video.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {camara}.")
    guardadas = 0

    def mostrar(cuadro, *lineas):
        vista = cuadro.copy()
        for numero, linea in enumerate(lineas):
            cv2.putText(vista, linea, (12, 30 + 28 * numero), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Captura JarvisTEC", vista)
        return cv2.waitKey(1) & 0xFF

    try:
        for clase in clases:
            destino = CRUDOS / persona / clase
            destino.mkdir(parents=True, exist_ok=True)
            while True:  # espera ESPACIO
                ok, cuadro = video.read()
                if not ok:
                    raise RuntimeError("La cámara dejó de entregar imágenes.")
                tecla = mostrar(cuadro, f"{persona} - {clase.upper()}", INSTRUCCIONES[clase],
                                "ESPACIO: capturar  s: saltar  q: salir")
                if tecla == ord("q"):
                    return guardadas
                if tecla in (ord(" "), ord("s")):
                    break
            if tecla == ord("s"):
                continue
            fin_cuenta = time.monotonic() + CUENTA_ATRAS_S
            while (restante := fin_cuenta - time.monotonic()) > 0:
                ok, cuadro = video.read()
                mostrar(cuadro, f"{clase.upper()} en {restante:.0f}...", INSTRUCCIONES[clase])
            instante = datetime.now()
            for indice in range(por_clase):
                ok, cuadro = video.read()
                if not ok:
                    raise RuntimeError("La cámara dejó de entregar imágenes.")
                cv2.imwrite(str(destino / nombre_archivo(persona, clase, instante, indice)), cuadro,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                guardadas += 1
                fin = time.monotonic() + intervalo
                while time.monotonic() < fin:  # mantiene la vista viva entre capturas
                    ok, cuadro = video.read()
                    if mostrar(cuadro, f"{clase.upper()} {indice + 1}/{por_clase}", "Mueva un poco la cabeza") == ord("q"):
                        return guardadas
    finally:
        video.release()
        cv2.destroyAllWindows()
    return guardadas


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persona", required=True, help="identificador anónimo registrado en datos/personas.csv")
    parser.add_argument("--clases", nargs="+", choices=CLASES, default=list(CLASES))
    parser.add_argument("--por-clase", type=int, default=20)
    parser.add_argument("--intervalo", type=float, default=0.6, help="segundos entre capturas de una ráfaga")
    parser.add_argument("--camara", type=int, default=0)
    opciones = parser.parse_args(argumentos)
    try:
        validar_persona(opciones.persona, personas_con_consentimiento())
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    guardadas = capturar(opciones.persona, opciones.clases, opciones.por_clase, opciones.intervalo, opciones.camara)
    print(f"{guardadas} imágenes guardadas en {CRUDOS / opciones.persona}. Luego: python entrenamiento_vision/particionar.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
