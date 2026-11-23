"""Comparación justa de los dos modelos de visión (V-04): tabla, prueba pareada de McNemar y análisis de errores.

Lee `salidas/<fuente>/<arquitectura>/metricas.json` de `train.py` (con las predicciones por imagen de la prueba) y,
si existen, los `metricas.json` exportados por `exportar.py` (ms por imagen con ONNX Runtime). Escribe en
`salidas/<fuente>/comparacion/`: `comparacion.json`, `comparacion.md`, `errores.md` y `errores.png`.

Antes de comparar exige que ambos modelos usen la misma partición (las mismas imágenes de prueba en el mismo orden),
la misma semilla y los mismos hiperparámetros; si no, falla.

    venv-vision/bin/python entrenamiento_vision/comparar.py --fuente propio
"""
import argparse
import json
import math
import sys
from pathlib import Path

import capturar

CARPETA = Path(__file__).resolve().parent
SALIDAS = CARPETA / "salidas"
EXPORTADOS = CARPETA.parent / "backend" / "features" / "vision_facial" / "modelos"
# Diferencias de configuración que no cambian la comparación (dónde corrió, cuántos procesos leen las imágenes).
SIN_EFECTO = {"arquitectura", "dispositivo", "trabajadores"}
MINIMO_ERRORES = 5
ALFA = 0.05


def leer(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- justicia

def verificar_justicia(a: dict, b: dict) -> list[str]:
    """Motivos por los que la comparación no sería justa (lista vacía si lo es)."""
    errores = []
    if a["fuente"] != b["fuente"]:
        errores.append(f"fuentes distintas ({a['fuente']} / {b['fuente']})")
    for clave in sorted((set(a["config"]) | set(b["config"])) - SIN_EFECTO):
        if a["config"].get(clave) != b["config"].get(clave):
            errores.append(f"config.{clave} distinto ({a['config'].get(clave)} / {b['config'].get(clave)})")
    if a["imagenes"] != b["imagenes"]:
        errores.append(f"número de imágenes distinto ({a['imagenes']} / {b['imagenes']})")
    if "predicciones" not in a["prueba"] or "predicciones" not in b["prueba"]:
        errores.append("falta prueba.predicciones (reentrenar con la versión actual de train.py)")
    elif [(f["ruta"], f["real"]) for f in a["prueba"]["predicciones"]] != [(f["ruta"], f["real"]) for f in b["prueba"]["predicciones"]]:
        errores.append("las imágenes de prueba no son las mismas (o no están en el mismo orden)")
    personas_a = set(a.get("validacion_por_persona", {}).get("por_persona", {}))
    personas_b = set(b.get("validacion_por_persona", {}).get("por_persona", {}))
    if personas_a != personas_b:
        errores.append(f"validación por persona con personas distintas ({sorted(personas_a)} / {sorted(personas_b)})")
    return errores


# ---------------------------------------------------------------- prueba pareada

def mcnemar(aciertos_a: list[bool], aciertos_b: list[bool]) -> dict:
    """McNemar exacto (binomial, bilateral) sobre las imágenes donde los modelos discrepan. `solo_a`: acierta A y falla B."""
    solo_a = sum(1 for x, y in zip(aciertos_a, aciertos_b, strict=True) if x and not y)
    solo_b = sum(1 for x, y in zip(aciertos_a, aciertos_b, strict=True) if y and not x)
    discrepan = solo_a + solo_b
    if discrepan == 0:
        return {"solo_a": 0, "solo_b": 0, "p_valor": 1.0}
    cola = sum(math.comb(discrepan, k) for k in range(min(solo_a, solo_b) + 1)) / 2 ** discrepan
    return {"solo_a": solo_a, "solo_b": solo_b, "p_valor": round(min(1.0, 2 * cola), 4)}


def signo_por_persona(a: dict, b: dict) -> dict | None:
    """Prueba de signo exacta por **persona** (M12 de la auditoría): las fotos de una misma persona no son independientes,
    así que la unidad es la persona. `a_mejor` / `b_mejor`: personas de la prueba en que ese modelo acierta más
    imágenes (los empates no cuentan). `None` sin identificador de persona (FER-2013)."""
    aciertos: dict[str, list[int]] = {}
    for fila_a, fila_b in zip(a["prueba"]["predicciones"], b["prueba"]["predicciones"], strict=True):
        if not fila_a.get("persona"):
            return None
        cuenta = aciertos.setdefault(fila_a["persona"], [0, 0])
        cuenta[0] += fila_a["predicha"] == fila_a["real"]
        cuenta[1] += fila_b["predicha"] == fila_b["real"]
    a_mejor = sum(1 for x, y in aciertos.values() if x > y)
    b_mejor = sum(1 for x, y in aciertos.values() if y > x)
    prueba = mcnemar([True] * a_mejor + [False] * b_mejor, [False] * a_mejor + [True] * b_mejor)
    return {"personas": len(aciertos), "a_mejor": a_mejor, "b_mejor": b_mejor, "p_valor": prueba["p_valor"]}


def conclusion(prueba: dict, nombre_a: str, nombre_b: str, por_persona: dict | None = None) -> str:
    if prueba["p_valor"] >= ALFA:
        texto = (f"Sin diferencia significativa en la prueba (McNemar exacto, p = {prueba['p_valor']}; "
                 f"discrepan {prueba['solo_a'] + prueba['solo_b']} imágenes).")
    else:
        mejor = nombre_a if prueba["solo_a"] > prueba["solo_b"] else nombre_b
        texto = f"{mejor} acierta significativamente más en la prueba (McNemar exacto, p = {prueba['p_valor']})."
    if por_persona:
        texto += (f" McNemar trata cada imagen como independiente, pero vienen de {por_persona['personas']} personas: es "
                  f"solo indicativo. Por persona (prueba de signo), {nombre_a} es mejor en {por_persona['a_mejor']} y "
                  f"{nombre_b} en {por_persona['b_mejor']} (p = {por_persona['p_valor']}).")
    return texto


# ---------------------------------------------------------------- tabla

def por_persona(resumen: dict) -> dict | None:
    """Mínimo, mediana y máximo del F1 macro dejando fuera una persona; None si no se corrió (FER-2013)."""
    validacion = resumen.get("validacion_por_persona")
    return validacion["f1_macro"] if validacion else None


def tabla(a: dict, b: dict, onnx_a: dict | None, onnx_b: dict | None) -> list[tuple[str, object, object]]:
    filas = [("Accuracy (prueba)", a["prueba"]["accuracy"], b["prueba"]["accuracy"]),
             ("F1 macro (prueba)", a["prueba"]["f1_macro"], b["prueba"]["f1_macro"]),
             ("F1 macro (validación)", a["validacion"]["f1_macro"], b["validacion"]["f1_macro"])]
    for clase in a["prueba"]["orden_clases"]:
        for medida in ("precision", "recall", "f1"):
            filas.append((f"{medida.capitalize()} {clase}", a["prueba"]["por_clase"][clase][medida],
                          b["prueba"]["por_clase"][clase][medida]))
    persona_a, persona_b = por_persona(a), por_persona(b)
    for nivel in ("minimo", "mediana", "maximo"):
        filas.append((f"F1 macro por persona, {nivel}", persona_a[nivel] if persona_a else None,
                      persona_b[nivel] if persona_b else None))
    filas += [("ms por imagen (ONNX Runtime, CPU)", onnx_a and onnx_a.get("ms_por_imagen"), onnx_b and onnx_b.get("ms_por_imagen")),
              ("Tamaño del ONNX (MB)", onnx_a and onnx_a.get("tamano_mb"), onnx_b and onnx_b.get("tamano_mb")),
              (f"ms por imagen (PyTorch, {a['dispositivo']})", a["ms_por_imagen_torch"], b["ms_por_imagen_torch"])]
    return filas


def leer_exportado(carpeta: Path) -> dict | None:
    if not (carpeta / "metricas.json").is_file():
        return None
    metricas = leer(carpeta / "metricas.json")
    onnx = carpeta / "modelo.onnx"
    return {"ms_por_imagen": metricas.get("ms_por_imagen"),
            "tamano_mb": round(onnx.stat().st_size / 2 ** 20, 1) if onnx.is_file() else None}


# ---------------------------------------------------------------- errores

def seleccionar_errores(a: dict, b: dict, cantidad: int = 8) -> list[dict]:
    """Imágenes de prueba que falla al menos un modelo. Primero las que fallan ambos y con más confianza en el error;
    luego se reparte entre pares (real, predicha) distintos para no mostrar ocho veces la misma confusión."""
    candidatos = []
    for fila_a, fila_b in zip(a["prueba"]["predicciones"], b["prueba"]["predicciones"], strict=True):
        falla_a, falla_b = fila_a["predicha"] != fila_a["real"], fila_b["predicha"] != fila_b["real"]
        if not (falla_a or falla_b):
            continue
        confianza = max(fila["confianza"] for fila, falla in ((fila_a, falla_a), (fila_b, falla_b)) if falla)
        candidatos.append({
            "ruta": fila_a["ruta"], "persona": fila_a["persona"], "real": fila_a["real"],
            "a": {"predicha": fila_a["predicha"], "confianza": fila_a["confianza"]},
            "b": {"predicha": fila_b["predicha"], "confianza": fila_b["confianza"]},
            "fallan": "ambos" if falla_a and falla_b else ("A" if falla_a else "B"),
            "_orden": (not (falla_a and falla_b), -confianza),
            "_par": (fila_a["real"], (fila_a if falla_a else fila_b)["predicha"]),
        })
    candidatos.sort(key=lambda candidato: candidato["_orden"])
    elegidos, pares = [], set()
    for repaso in (True, False):  # primero un ejemplo por par; después, el resto por orden
        for candidato in candidatos:
            if len(elegidos) == cantidad:
                break
            if candidato in elegidos or (repaso and candidato["_par"] in pares):
                continue
            elegidos.append(candidato)
            pares.add(candidato["_par"])
    return [{clave: valor for clave, valor in candidato.items() if not clave.startswith("_")} for candidato in elegidos]


def figura_errores(errores: list[dict], nombre_a: str, nombre_b: str, ruta: Path,
                   con_permiso: set[str] | None = None) -> None:
    """Una celda por error, con la imagen solo si la persona aceptó aparecer en figuras (`con_permiso`, de
    `capturar.permisos`; A7). Las demás quedan en blanco con el aviso, para que la numeración siga a `errores.md`.
    Con `persona` vacía (FER-2013, conjunto público de desarrollo) se muestra la imagen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    columnas = 4
    filas = max(1, math.ceil(len(errores) / columnas))
    figura, ejes = plt.subplots(filas, columnas, figsize=(3.2 * columnas, 4 * filas), squeeze=False)
    for eje in ejes.flat:
        eje.axis("off")
    for indice, (error, eje) in enumerate(zip(errores, ejes.flat)):
        ruta_imagen = Path(error["ruta"]) if Path(error["ruta"]).is_absolute() else CARPETA / error["ruta"]
        if error.get("persona") and error["persona"] not in (con_permiso or set()):
            eje.text(0.5, 0.5, f"{error['persona']}: sin permiso\npara figuras", ha="center", va="center", fontsize=9)
        else:
            with Image.open(ruta_imagen) as imagen:
                eje.imshow(imagen.convert("RGB"))
        marca = {True: "ok", False: "ERROR"}
        eje.set_title(f"#{indice + 1} real: {error['real']}\n"
                      f"{nombre_a}: {error['a']['predicha']} ({error['a']['confianza']:.2f}) "
                      f"{marca[error['a']['predicha'] == error['real']]}\n"
                      f"{nombre_b}: {error['b']['predicha']} ({error['b']['confianza']:.2f}) "
                      f"{marca[error['b']['predicha'] == error['real']]}", fontsize=8)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


# ---------------------------------------------------------------- informe

def _celda(valor) -> str:
    return "no aplica" if valor is None else str(valor)


def comparar(a: dict, b: dict, onnx_a: dict | None = None, onnx_b: dict | None = None) -> dict:
    """Comparación completa sin escribir en disco. Lanza `ValueError` si no es justa."""
    motivos = verificar_justicia(a, b)
    if motivos:
        raise ValueError("Comparación no justa: " + "; ".join(motivos))
    aciertos = [[fila["predicha"] == fila["real"] for fila in resumen["prueba"]["predicciones"]] for resumen in (a, b)]
    prueba = mcnemar(*aciertos)
    signo = signo_por_persona(a, b)
    errores = seleccionar_errores(a, b)
    salida = {
        "fuente": a["fuente"], "a": a["arquitectura"], "b": b["arquitectura"],
        "imagenes_prueba": len(aciertos[0]),
        "tabla": [{"medida": medida, "a": valor_a, "b": valor_b} for medida, valor_a, valor_b in tabla(a, b, onnx_a, onnx_b)],
        "mcnemar": prueba, "signo_por_persona": signo,
        "conclusion": conclusion(prueba, a["arquitectura"], b["arquitectura"], signo),
        "errores": errores,
    }
    if len(errores) < MINIMO_ERRORES:
        salida["aviso_errores"] = f"Solo {len(errores)} imágenes mal clasificadas; el SPEC pide analizar al menos {MINIMO_ERRORES}."
    if "advertencia" in a:
        salida["advertencia"] = a["advertencia"]
    return salida


def markdown(salida: dict) -> tuple[str, str]:
    """(`comparacion.md`, `errores.md`)."""
    nombre_a, nombre_b = salida["a"], salida["b"]
    lineas = [f"# Comparación {nombre_a} contra {nombre_b} ({salida['fuente']})", ""]
    if "advertencia" in salida:
        lineas += [f"> {salida['advertencia']}", ""]
    lineas += [f"Prueba: {salida['imagenes_prueba']} imágenes, las mismas para ambos modelos.", "",
               f"| Medida | {nombre_a} | {nombre_b} |", "|---|---|---|"]
    lineas += [f"| {fila['medida']} | {_celda(fila['a'])} | {_celda(fila['b'])} |" for fila in salida["tabla"]]
    prueba = salida["mcnemar"]
    lineas += ["", f"Discrepancias: solo {nombre_a} acierta en {prueba['solo_a']}, solo {nombre_b} en {prueba['solo_b']}.",
               "", salida["conclusion"], ""]
    errores = [f"# Análisis de errores ({salida['fuente']})", "", "Imágenes en `errores.png` (mismo número).", ""]
    if "aviso_errores" in salida:
        errores += [f"> {salida['aviso_errores']}", ""]
    errores += [f"| # | Imagen | Persona | Real | {nombre_a} | {nombre_b} | Fallan | Posible causa |", "|---|---|---|---|---|---|---|---|"]
    for indice, error in enumerate(salida["errores"], start=1):
        errores.append(f"| {indice} | `{error['ruta']}` | {_celda(error['persona'])} | {error['real']} | "
                       f"{error['a']['predicha']} ({error['a']['confianza']:.2f}) | "
                       f"{error['b']['predicha']} ({error['b']['confianza']:.2f}) | {error['fallan']} | (pendiente) |")
    return "\n".join(lineas), "\n".join(errores) + "\n"


def nombre_exportado(fuente: str, arquitectura: str) -> str:
    """El nombre por defecto de `exportar.py`."""
    return arquitectura if fuente == "propio" else f"{arquitectura}_fer2013_desarrollo"


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fuente", choices=("propio", "fer2013"), required=True)
    parser.add_argument("--a", default="mobilenet_v3")
    parser.add_argument("--b", default="efficientnet_b0")
    parser.add_argument("--salidas", type=Path, default=SALIDAS)
    parser.add_argument("--exportados", type=Path, default=EXPORTADOS)
    args = parser.parse_args(argumentos)

    raiz = args.salidas / args.fuente
    a, b = leer(raiz / args.a / "metricas.json"), leer(raiz / args.b / "metricas.json")
    salida = comparar(a, b, leer_exportado(args.exportados / nombre_exportado(args.fuente, args.a)),
                      leer_exportado(args.exportados / nombre_exportado(args.fuente, args.b)))
    destino = raiz / "comparacion"
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "comparacion.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tabla_md, errores_md = markdown(salida)
    (destino / "comparacion.md").write_text(tabla_md, encoding="utf-8")
    (destino / "errores.md").write_text(errores_md, encoding="utf-8")
    if salida["errores"]:
        con_permiso = {persona for persona, aceptados in capturar.permisos().items() if "figuras" in aceptados}
        figura_errores(salida["errores"], salida["a"], salida["b"], destino / "errores.png", con_permiso)
    print(tabla_md)
    for clave in ("aviso_errores", "advertencia"):
        if clave in salida:
            print(f"AVISO: {salida[clave]}")
    print(f"Resultados en {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
