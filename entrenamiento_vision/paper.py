"""Tablas y cifras de visión para el paper y las diapositivas (V-09), generadas desde los resultados guardados.

Lee, de los datos **propios** (nunca de FER-2013):
- `datos/manifiesto.csv` (V-01): imágenes por clase y partición, y número de personas;
- `salidas/propio/comparacion/comparacion.json` (V-04) y `salidas/propio/<arquitectura>/metricas.json` (V-02);
- `latencia.json` (V-06, medido en el equipo de la demo).

Escribe en `docs_paper/generado/` un `.tex` por tabla (y copia a `docs_paper/figuras/` las curvas, matrices y errores que
existan) y `vision_cifras.tex` con macros para el texto. Lo que aún no
existe sale marcado con `\\pendiente{...}`, para que el paper compile y nadie confunda un hueco con una cifra. Un
resultado con `advertencia` (datos de desarrollo) o un modelo cuyo nombre diga `desarrollo` se rechaza.

    python entrenamiento_vision/paper.py
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import recortar

CARPETA = Path(__file__).resolve().parent
DESTINO = CARPETA.parent / "docs_paper" / "generado"
FIGURAS = CARPETA.parent / "docs_paper" / "figuras"
ARQUITECTURAS = ("mobilenet_v3", "efficientnet_b0")
NOMBRES = {"mobilenet_v3": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0"}
CLASES = ("felicidad", "tristeza", "sorpresa", "neutral")
PARTICIONES = ("entrenamiento", "validacion", "prueba")
ENCABEZADO = "% Generado por entrenamiento_vision/paper.py: no editar a mano.\n"


class DatosDeDesarrollo(ValueError):
    """Un resultado viene de FER-2013 u otro conjunto de desarrollo: no puede ir al paper."""


def leer_json(ruta: Path) -> dict | None:
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else None


def rechazar_desarrollo(resultado: dict | None, origen: str) -> None:
    if resultado and resultado.get("advertencia"):
        raise DatosDeDesarrollo(f"{origen} es de desarrollo ({resultado['advertencia'][:60]}...): no va al paper")


def escapar(texto: str) -> str:
    """Escapa los caracteres especiales de LaTeX (el procesador puede traer `_`, `#` o `%`)."""
    especiales = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                  "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(especiales.get(caracter, caracter) for caracter in texto)


def num(valor, decimales: int = 3) -> str:
    return r"\pendiente{}" if valor is None else f"{valor:.{decimales}f}"


def conteos(manifiesto: list[dict] | None) -> dict | None:
    if not manifiesto:
        return None
    tabla = {clase: dict.fromkeys(PARTICIONES, 0) for clase in CLASES}
    for fila in manifiesto:
        tabla[fila["clase"]][fila["particion"]] += 1
    personas = {p: len({f["persona"] for f in manifiesto if f["particion"] == p}) for p in PARTICIONES}
    return {"tabla": tabla, "personas": personas, "total": len(manifiesto),
            "personas_total": len({f["persona"] for f in manifiesto})}


def tabla_datos(datos: dict | None) -> str:
    filas = []
    for clase in CLASES:
        valores = [datos["tabla"][clase][p] for p in PARTICIONES] if datos else [None] * 3
        total = sum(valores) if datos else None
        filas.append(" & ".join([clase, *(r"\pendiente{}" if v is None else str(v) for v in valores),
                                 r"\pendiente{}" if total is None else str(total)]) + r" \\")
    if datos:
        totales = [sum(datos["tabla"][c][p] for c in CLASES) for p in PARTICIONES]
        personas = [datos["personas"][p] for p in PARTICIONES]
        filas.append(r"\midrule")
        filas.append(" & ".join(["Total", *map(str, totales), str(datos["total"])]) + r" \\")
        filas.append(" & ".join(["Personas", *map(str, personas), str(datos["personas_total"])]) + r" \\")
    return ENCABEZADO + "\n".join([
        r"\begin{tabular}{lrrrr}", r"\toprule", r"Clase & Entr. & Val. & Prueba & Total \\", r"\midrule",
        *filas, r"\bottomrule", r"\end{tabular}", ""])


def tabla_clases(comparacion: dict | None) -> str:
    medidas = {fila["medida"]: fila for fila in comparacion["tabla"]} if comparacion else {}

    def celda(medida: str, lado: str) -> str:
        return num(medidas[medida][lado]) if medida in medidas else r"\pendiente{}"

    filas = []
    for clase in CLASES:
        valores = [celda(f"{m} {clase}", lado) for lado in ("a", "b") for m in ("Precision", "Recall", "F1")]
        filas.append(" & ".join([clase, *valores]) + r" \\")
    filas.append(r"\midrule")
    for etiqueta, medida in (("Accuracy", "Accuracy (prueba)"), ("F1 macro", "F1 macro (prueba)")):
        filas.append(rf"{etiqueta} & \multicolumn{{3}}{{c}}{{{celda(medida, 'a')}}} & "
                     rf"\multicolumn{{3}}{{c}}{{{celda(medida, 'b')}}} \\")
    return ENCABEZADO + "\n".join([
        r"\begin{tabular}{l*{6}{r}}", r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{{NOMBRES['mobilenet_v3']}}} & \multicolumn{{3}}{{c}}{{{NOMBRES['efficientnet_b0']}}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Clase & P & R & F1 & P & R & F1 \\", r"\midrule",
        *filas, r"\bottomrule", r"\end{tabular}", ""])


def tabla_confusion(metricas: dict | None, arquitectura: str) -> str:
    prueba = metricas["prueba"] if metricas else None
    if prueba and tuple(prueba["orden_clases"]) != CLASES:
        raise ValueError(f"{arquitectura}: orden de clases inesperado {prueba['orden_clases']}")
    filas = []
    for i, clase in enumerate(CLASES):
        valores = [str(v) for v in prueba["matriz_confusion"][i]] if prueba else [r"\pendiente{}"] * len(CLASES)
        filas.append(" & ".join([clase, *valores]) + r" \\")
    abreviadas = " & ".join(clase[:4] + "." for clase in CLASES)
    return ENCABEZADO + "\n".join([
        r"\begin{tabular}{lrrrr}", r"\toprule", rf"Real / Pred. & {abreviadas} \\", r"\midrule",
        *filas, r"\bottomrule", r"\end{tabular}", ""])


def arquitectura_de(nombre: str) -> str | None:
    if "desarrollo" in nombre:
        raise DatosDeDesarrollo(f"latencia.json mide el modelo {nombre}: es de desarrollo, no va al paper")
    return next((arq for arq in ARQUITECTURAS if nombre.startswith(arq)), None)


def latencias(latencia: dict | None) -> dict:
    if not latencia:
        return {}
    return {arq: medida for nombre, medida in latencia["modelos"].items() if (arq := arquitectura_de(nombre))}


def tabla_latencia(comparacion: dict | None, latencia: dict | None) -> str:
    medidas = {fila["medida"]: fila for fila in comparacion["tabla"]} if comparacion else {}
    por_modelo = latencias(latencia)
    filas = []
    for arq, lado in zip(ARQUITECTURAS, ("a", "b"), strict=True):
        tamano = medidas.get("Tamaño del ONNX (MB)", {}).get(lado)
        medida = por_modelo.get(arq)
        # ms/img del equipo de la demo (latencia.json), no el de exportar.py, que corre donde se exporte (M1).
        onnx = (medida.get("clasificacion") or {}).get("mediana_ms") if medida else None
        fps = medida["fps_inferencia"] if medida else {}
        camara = medida["camara"] if medida else {}
        cumple = (r"s\'i" if medida["cumple_5_fps"] else "no") if medida else r"\pendiente{}"
        filas.append(" & ".join([NOMBRES[arq], num(tamano, 1), num(onnx, 1), num(fps.get("mediana"), 1),
                                 num(fps.get("minimo"), 1), num(camara.get("mediana_ms"), 1),
                                 num(camara.get("p95_ms"), 1), cumple]) + r" \\")
    return ENCABEZADO + "\n".join([
        r"\begin{tabular}{lrrrrrrc}", r"\toprule",
        r" & MB & ms/img & \multicolumn{2}{c}{FPS video} & \multicolumn{2}{c}{ms c\'amara} & $\geq 5$ \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Modelo & ONNX & ONNX & med. & m\'in. & med. & p95 & FPS \\",
        r"\midrule", *filas, r"\bottomrule", r"\end{tabular}", ""])


def cifras(datos: dict | None, comparacion: dict | None, latencia: dict | None, sin_rostro: int | None = None) -> str:
    medidas = {fila["medida"]: fila for fila in comparacion["tabla"]} if comparacion else {}
    mcnemar = comparacion["mcnemar"] if comparacion else {}

    def medida(nombre: str, lado: str, decimales: int = 3) -> str:
        return num(medidas.get(nombre, {}).get(lado), decimales)

    macros = {
        "VisionImagenes": str(datos["total"]) if datos else None,
        "VisionPersonas": str(datos["personas_total"]) if datos else None,
        "VisionSinRostro": str(sin_rostro) if sin_rostro is not None else None,
        "VisionImagenesPrueba": str(comparacion["imagenes_prueba"]) if comparacion else None,
        "VisionMcNemarP": num(mcnemar.get("p_valor"), 4) if mcnemar else None,
        "VisionMcNemarSoloA": str(mcnemar["solo_a"]) if mcnemar else None,
        "VisionMcNemarSoloB": str(mcnemar["solo_b"]) if mcnemar else None,
        "VisionEquipo": escapar(latencia["equipo"].get("procesador", "")) if latencia and isinstance(latencia.get("equipo"), dict) else None,
        "VisionVideoSeg": num(latencia["video"]["duracion_seg"], 1) if latencia else None,
        "VisionVideoFPSOrigen": num(latencia["video"]["fps_origen"], 1) if latencia else None,
    }
    for arq, lado, sufijo in (("mobilenet_v3", "a", "A"), ("efficientnet_b0", "b", "B")):
        macros[f"VisionFUnoMacro{sufijo}"] = medida("F1 macro (prueba)", lado)
        macros[f"VisionAccuracy{sufijo}"] = medida("Accuracy (prueba)", lado)
        macros[f"VisionFUnoValidacion{sufijo}"] = medida("F1 macro (validación)", lado)
        for nivel, nombre in (("minimo", "Min"), ("mediana", "Med"), ("maximo", "Max")):
            macros[f"VisionPersona{nombre}{sufijo}"] = medida(f"F1 macro por persona, {nivel}", lado)
        macros[f"VisionMsOnnx{sufijo}"] = medida("ms por imagen (ONNX Runtime, CPU)", lado, 1)
        medida_video = latencias(latencia).get(arq)
        macros[f"VisionFPS{sufijo}"] = num(medida_video["fps_inferencia"]["mediana"], 1) if medida_video else None
    lineas = [ENCABEZADO.rstrip(), r"\providecommand{\pendiente}[1]{\textbf{[pendiente]}\,\textit{#1}}"]
    lineas += [rf"\newcommand{{\{nombre}}}{{{valor if valor is not None else r'\pendiente{}'}}}"
               for nombre, valor in macros.items()]
    return "\n".join(lineas) + "\n"


def generar(manifiesto: list[dict] | None, comparacion: dict | None, metricas: dict[str, dict | None],
            latencia: dict | None, sin_rostro: int | None = None) -> dict[str, str]:
    """Función pura: devuelve {archivo: contenido}. Falla si algún resultado es de desarrollo. `manifiesto` son las
    imágenes con las que se entrenó (con rostro) y `sin_rostro`, cuántas descartó `recortar.py`."""
    rechazar_desarrollo(comparacion, "comparacion.json")
    for arq, resultado in metricas.items():
        rechazar_desarrollo(resultado, f"{arq}/metricas.json")
    if comparacion and comparacion.get("fuente") != "propio":
        raise DatosDeDesarrollo(f"comparacion.json es de la fuente {comparacion.get('fuente')!r}, no de 'propio'")
    datos = conteos(manifiesto)
    salida = {"vision_cifras.tex": cifras(datos, comparacion, latencia, sin_rostro),
              "vision_tabla_datos.tex": tabla_datos(datos),
              "vision_tabla_clases.tex": tabla_clases(comparacion),
              "vision_tabla_latencia.tex": tabla_latencia(comparacion, latencia)}
    for arq in ARQUITECTURAS:
        salida[f"vision_confusion_{arq}.tex"] = tabla_confusion(metricas.get(arq), arq)
    return salida


def leer_todo(carpeta: Path = CARPETA) -> tuple:
    ruta_manifiesto = carpeta / "datos" / "manifiesto.csv"
    manifiesto = None
    if ruta_manifiesto.is_file():
        with ruta_manifiesto.open(encoding="utf-8", newline="") as archivo:
            manifiesto = list(csv.DictReader(archivo))
    sin_rostro = None
    if manifiesto:
        # Sin recortes.csv se contarían fotos con las que nunca se entrenó (C1): leer_registro falla con ErrorDatos.
        registro = recortar.leer_registro(carpeta / "datos" / "recortes.csv")
        conservadas = recortar.conservadas(manifiesto, registro)  # falla si los recortes están desactualizados
        sin_rostro, manifiesto = len(manifiesto) - len(conservadas), conservadas
    salidas = carpeta / "salidas" / "propio"
    comparacion = leer_json(salidas / "comparacion" / "comparacion.json")
    metricas = {arq: leer_json(salidas / arq / "metricas.json") for arq in ARQUITECTURAS}
    return manifiesto, comparacion, metricas, leer_json(carpeta / "latencia.json"), sin_rostro


def figuras(carpeta: Path = CARPETA) -> dict[str, Path]:
    """{nombre en docs_paper/figuras: origen} de las figuras de los datos propios que existen."""
    salidas = carpeta / "salidas" / "propio"
    candidatas = {"vision_errores.png": salidas / "comparacion" / "errores.png"}
    for arq in ARQUITECTURAS:
        candidatas[f"vision_curvas_{arq}.png"] = salidas / arq / "curvas.png"
        candidatas[f"vision_confusion_{arq}.png"] = salidas / arq / "matriz_confusion.png"
    return {nombre: origen for nombre, origen in candidatas.items() if origen.is_file()}


def main(argumentos: list[str] | None = None) -> int:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--destino", type=Path, default=DESTINO)
    lector.add_argument("--figuras", type=Path, default=FIGURAS)
    opciones = lector.parse_args(argumentos)
    try:
        archivos = generar(*leer_todo())
    except DatosDeDesarrollo as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    opciones.destino.mkdir(parents=True, exist_ok=True)
    for nombre, contenido in archivos.items():
        (opciones.destino / nombre).write_text(contenido, encoding="utf-8")
    copiadas = figuras()
    if copiadas:
        opciones.figuras.mkdir(parents=True, exist_ok=True)
    for nombre, origen in copiadas.items():
        shutil.copyfile(origen, opciones.figuras / nombre)
    pendientes = sum(contenido.count(r"\pendiente{}") for contenido in archivos.values())
    print(f"{len(archivos)} archivos en {opciones.destino} ({pendientes} huecos marcados como pendientes, {len(copiadas)} figuras)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
