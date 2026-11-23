"""Tablas y cifras de voz para el paper (A-09), generadas desde los resultados guardados (nunca a mano).

Lee:
- `datos/transcripciones.csv` (A-01): audios, frases y duración por partición;
- `resultados/<modelo>/metricas.json` y `experimento_semillas.json` (A-02, A-03): semilla publicada y rango de 5 semillas;
- `../herramientas/bench/latencia.json` (A-07): latencia en el equipo de la demo.

Escribe en `docs_paper/generado/` `voz_cifras.tex` (macros para el texto), `voz_tabla_datos.tex`, `voz_tabla_modelos.tex`,
`voz_tabla_ejemplos.tex` y `voz_tabla_latencia.tex`, y copia las curvas a `docs_paper/figuras/`. Lo que falta sale como
`\\pendiente{}` (mismo criterio que `entrenamiento_vision/paper.py`).

    python entrenamiento_voz/paper.py
"""
import argparse
import csv
import json
import shutil
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

CARPETA = Path(__file__).resolve().parent
DESTINO = CARPETA.parent / "docs_paper" / "generado"
FIGURAS = CARPETA.parent / "docs_paper" / "figuras"
LATENCIA = CARPETA.parent / "herramientas" / "bench" / "latencia.json"
MODELOS = ("desde_cero", "xlsr")
NOMBRES = {"desde_cero": "A: CNN+BiGRU", "xlsr": "B: XLS-R 300M"}
PARTICIONES = ("entrenamiento", "validacion")
ENCABEZADO = "% Generado por entrenamiento_voz/paper.py: no editar a mano.\n"
PENDIENTE = r"\pendiente{}"
# Ejemplos de validación del modelo B para la tabla de aciertos y fallos (archivos fijos para que no cambien de una
# generación a otra; se eligieron por mostrar cada patrón: exacta, espacios, fonética y nombre propio).
EJEMPLOS = ("024_h01.wav", "009_h01.wav", "048_h01.wav", "085_h01.wav")


def leer_json(ruta: Path) -> dict | None:
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else None


def num(valor, decimales: int = 3) -> str:
    """Redondeo a la mitad hacia arriba sobre el decimal escrito (0.2105 → 0.211, como en los SPEC), no sobre el binario."""
    if valor is None:
        return PENDIENTE
    return str(Decimal(str(valor)).quantize(Decimal(1).scaleb(-decimales), rounding=ROUND_HALF_UP))


def escapar(texto: str) -> str:
    return texto.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def conteos(ruta: Path) -> dict | None:
    if not ruta.is_file():
        return None
    with ruta.open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    resultado = {}
    for particion in PARTICIONES:
        propias = [fila for fila in filas if fila["particion"] == particion]
        resultado[particion] = {"audios": len(propias), "frases": len({fila["frase_id"] for fila in propias}),
                                "hablantes": len({fila["hablante"] for fila in propias}),
                                "minutos": sum(float(fila["duracion_s"]) for fila in propias) / 60}
    duraciones = [float(fila["duracion_s"]) for fila in filas]
    resultado["total"] = {"audios": len(filas), "hablantes": len({fila["hablante"] for fila in filas}),
                          "minutos": sum(duraciones) / 60, "mediana_s": statistics.median(duraciones),
                          "min_s": min(duraciones), "max_s": max(duraciones)}
    return resultado


def tabla_datos(datos: dict | None) -> str:
    filas = [r"\begin{tabular}{lrrr}", r"\toprule", r"Partición & Audios & Frases & Minutos \\", r"\midrule"]
    for particion, etiqueta in (("entrenamiento", "Entrenamiento"), ("validacion", "Validación")):
        medida = datos[particion] if datos else None
        filas.append(f"{etiqueta} & " + (f"{medida['audios']} & {medida['frases']} & {medida['minutos']:.1f}" if medida
                                          else " & ".join([PENDIENTE] * 3)) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas) + "\n"


def rango(experimento: dict | None, clave: str) -> str:
    if not experimento:
        return PENDIENTE
    medida = experimento["resumen"][clave]
    return f"{num(medida['mediana'])} ({num(medida['minimo'])}--{num(medida['maximo'])})"


def tabla_modelos(resultados: dict) -> str:
    filas = [r"\begin{tabular}{lcc}", r"\toprule",
             " & ".join(["", *(NOMBRES[modelo] for modelo in MODELOS)]) + r" \\", r"\midrule"]
    for clave, etiqueta in (("cer_val", "CER"), ("wer_val", "WER"), ("intencion_val", "Intención")):
        filas.append(f"{etiqueta} (5 semillas) & " + " & ".join(rango(resultados[modelo]["experimento"], clave)
                                                                 for modelo in MODELOS) + r" \\")
    filas.append(r"\midrule")
    for clave, etiqueta in (("cer_val", "CER semilla 0"), ("wer_val", "WER semilla 0")):
        filas.append(f"{etiqueta} & " + " & ".join(num((resultados[modelo]["metricas"] or {}).get(clave))
                                                   for modelo in MODELOS) + r" \\")
    filas.append("Parámetros (M) & " + " & ".join(
        num(resultados[modelo]["metricas"]["parametros"] / 1e6, 1) if resultados[modelo]["metricas"] else PENDIENTE
        for modelo in MODELOS) + r" \\")
    filas.append("Épocas elegidas & " + " & ".join(
        rango_entero(resultados[modelo]["experimento"], "epocas_elegidas") for modelo in MODELOS) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas) + "\n"


def rango_entero(experimento: dict | None, clave: str) -> str:
    if not experimento:
        return PENDIENTE
    medida = experimento["resumen"][clave]
    return f"{medida['mediana']:.0f} ({medida['minimo']}--{medida['maximo']})"


def tabla_ejemplos(metricas: dict | None) -> str:
    filas = [r"\begin{tabular}{p{0.45\columnwidth}p{0.45\columnwidth}}", r"\toprule", r"Referencia & Transcripción \\",
             r"\midrule"]
    ejemplos = {fila["archivo"]: fila for fila in (metricas or {}).get("ejemplos_val", [])}
    for archivo in EJEMPLOS:
        fila = ejemplos.get(archivo)
        filas.append(f"{escapar(fila['referencia'])} & \\textit{{{escapar(fila['transcripcion'])}}}" if fila
                     else f"{PENDIENTE} & {PENDIENTE}")
        filas[-1] += r" \\"
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas) + "\n"


def medicion_voz(latencia: dict | None, entrada: str) -> dict | None:
    for medicion in (latencia or {}).get("mediciones", []):
        if medicion["operacion"] == "voz.transcribir" and medicion["entrada"] == entrada:
            return medicion
    return None


def tabla_latencia(latencia: dict | None) -> str:
    filas = [r"\begin{tabular}{lrrr}", r"\toprule", r"Audio & Mediana (s) & p95 (s) & $<5$\,s \\", r"\midrule"]
    for segundos in (5, 15):
        medicion = medicion_voz(latencia, f"audio de {segundos} s")
        if medicion:
            cumple = r"s\'i" if medicion["p95_ms"] < 5000 else "no"
            filas.append(f"{segundos} s & {medicion['mediana_ms'] / 1000:.2f} & {medicion['p95_ms'] / 1000:.2f} & {cumple}" + r" \\")
        else:
            filas.append(f"{segundos} s & {PENDIENTE} & {PENDIENTE} & {PENDIENTE}" + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas) + "\n"


def cifras(datos: dict | None, resultados: dict, latencia: dict | None) -> str:
    b, a = resultados["xlsr"], resultados["desde_cero"]
    intencion_b = (b["metricas"] or {}).get("intencion_val", {})
    intencion_a = (a["metricas"] or {}).get("intencion_val", {})
    cinco = medicion_voz(latencia, "audio de 5 s")
    valores = {
        "VozAudios": datos and datos["total"]["audios"],
        "VozHablantes": datos and datos["total"]["hablantes"],
        "VozMinutos": datos and f"{datos['total']['minutos']:.1f}",
        "VozMedianaSeg": datos and f"{datos['total']['mediana_s']:.1f}",
        "VozAudiosEntrenamiento": datos and datos["entrenamiento"]["audios"],
        "VozAudiosValidacion": datos and datos["validacion"]["audios"],
        "VozFrasesAjuste": (b["metricas"] or {}).get("audios", {}).get("ajuste"),
        "VozCerB": b["experimento"] and num(b['experimento']['resumen']['cer_val']['mediana']),
        "VozWerB": b["experimento"] and num(b['experimento']['resumen']['wer_val']['mediana']),
        "VozIntencionB": b["experimento"] and f"{b['experimento']['resumen']['intencion_val']['mediana']:.2f}",
        "VozCerA": a["experimento"] and num(a['experimento']['resumen']['cer_val']['mediana']),
        "VozWerA": a["experimento"] and num(a['experimento']['resumen']['wer_val']['mediana']),
        "VozIntencionA": a["experimento"] and f"{a['experimento']['resumen']['intencion_val']['mediana']:.2f}",
        "VozCerBPublicada": b["metricas"] and num(b['metricas']['cer_val']),
        "VozIntencionBPublicada": intencion_b and f"{intencion_b['con_correccion']['modelo']:.2f}",
        "VozIntencionBExacta": intencion_b and f"{intencion_b['solo_exacta']['modelo']:.2f}",
        "VozIntencionAPublicada": intencion_a and f"{intencion_a['con_correccion']['modelo']:.2f}",
        "VozIntencionAExacta": intencion_a and f"{intencion_a['solo_exacta']['modelo']:.2f}",
        "VozCerEntrenamientoB": b["metricas"] and f"{b['metricas']['cer_entrenamiento']:.3f}",
        "VozMinutosSemillaB": b["metricas"] and f"{b['metricas']['segundos_de_entrenamiento'] / 60:.0f}",
        "VozEquipoGPU": b["metricas"] and escapar(b["metricas"].get("equipo", "")),
        "VozLatenciaCincoMediana": cinco and f"{cinco['mediana_ms'] / 1000:.2f}",
        "VozLatenciaCincoPNoventaCinco": cinco and f"{cinco['p95_ms'] / 1000:.2f}",
        "VozHilos": latencia and latencia["equipo"].get("hilos_logicos"),
    }
    lineas = [ENCABEZADO.rstrip(), r"\providecommand{\pendiente}[1]{\textbf{[pendiente]}\,\textit{#1}}"]
    lineas += [rf"\newcommand{{\{nombre}}}{{{valor if valor not in (None, '', {}) else PENDIENTE}}}"
               for nombre, valor in valores.items()]
    return "\n".join(lineas) + "\n"


def leer_todo(carpeta: Path = CARPETA, latencia: Path = LATENCIA) -> tuple:
    resultados = {modelo: {"metricas": leer_json(carpeta / "resultados" / modelo / "metricas.json"),
                           "experimento": leer_json(carpeta / "resultados" / modelo / "experimento_semillas.json")}
                  for modelo in MODELOS}
    return conteos(carpeta / "datos" / "transcripciones.csv"), resultados, leer_json(latencia)


def generar(datos, resultados, latencia) -> dict[str, str]:
    return {
        "voz_cifras.tex": cifras(datos, resultados, latencia),
        "voz_tabla_datos.tex": ENCABEZADO + tabla_datos(datos),
        "voz_tabla_modelos.tex": ENCABEZADO + tabla_modelos(resultados),
        "voz_tabla_ejemplos.tex": ENCABEZADO + tabla_ejemplos(resultados["xlsr"]["metricas"]),
        "voz_tabla_latencia.tex": ENCABEZADO + tabla_latencia(latencia),
    }


def figuras(carpeta: Path = CARPETA, destino: Path = FIGURAS) -> list[Path]:
    copiadas = []
    for modelo in MODELOS:
        origen = carpeta / "resultados" / modelo / "figuras" / "curvas.png"
        if origen.is_file():
            destino.mkdir(parents=True, exist_ok=True)
            copiadas.append(Path(shutil.copy2(origen, destino / f"voz_curvas_{modelo}.png")))
    return copiadas


def main(argumentos: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destino", type=Path, default=DESTINO)
    opciones = parser.parse_args(argumentos)
    archivos = generar(*leer_todo())
    opciones.destino.mkdir(parents=True, exist_ok=True)
    for nombre, contenido in archivos.items():
        (opciones.destino / nombre).write_text(contenido, encoding="utf-8", newline="\n")
    copiadas = figuras()
    pendientes = sum(contenido.count(PENDIENTE) for contenido in archivos.values())
    print(f"{len(archivos)} archivos en {opciones.destino} ({pendientes} huecos pendientes, {len(copiadas)} figuras)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
