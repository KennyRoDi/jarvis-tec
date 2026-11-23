"""Tablas del paper (V-09): cifras copiadas tal cual de los JSON, huecos marcados y datos de desarrollo rechazados."""
import json

import pytest

import paper
import particionar
import recortar

CLASES = list(paper.CLASES)


def metricas(desplazamiento: int = 0, advertencia: str | None = None) -> dict:
    matriz = [[10 + desplazamiento if i == j else i + j for j in range(4)] for i in range(4)]
    resultado = {"prueba": {"orden_clases": CLASES, "matriz_confusion": matriz}}
    if advertencia:
        resultado["advertencia"] = advertencia
    return resultado


def comparacion(**cambios) -> dict:
    tabla = [{"medida": "Accuracy (prueba)", "a": 0.8125, "b": 0.7750},
             {"medida": "F1 macro (prueba)", "a": 0.8031, "b": 0.7702},
             {"medida": "F1 macro (validación)", "a": 0.7911, "b": 0.7811},
             {"medida": "F1 macro por persona, minimo", "a": 0.61, "b": 0.58},
             {"medida": "F1 macro por persona, mediana", "a": 0.75, "b": 0.72},
             {"medida": "F1 macro por persona, maximo", "a": 0.9, "b": 0.88},
             {"medida": "ms por imagen (ONNX Runtime, CPU)", "a": 3.28, "b": 11.28},
             {"medida": "Tamaño del ONNX (MB)", "a": 16.4, "b": 15.9}]
    for i, clase in enumerate(CLASES):
        for medida in ("Precision", "Recall", "F1"):
            tabla.append({"medida": f"{medida} {clase}", "a": 0.5 + i / 10, "b": 0.4 + i / 10})
    resultado = {"fuente": "propio", "imagenes_prueba": 48, "tabla": tabla,
                 "mcnemar": {"solo_a": 7, "solo_b": 3, "p_valor": 0.34375}}
    resultado.update(cambios)
    return resultado


def latencia(nombre_a: str = "mobilenet_v3", nombre_b: str = "efficientnet_b0") -> dict:
    def medida(fps: float) -> dict:
        return {"fps_inferencia": {"mediana": fps, "minimo": fps - 1}, "cumple_5_fps": fps - 1 >= 5,
                "camara": {"mediana_ms": 40.0, "p95_ms": 55.5}, "clasificacion": {"mediana_ms": fps / 4, "p95_ms": fps}}
    return {"equipo": {"procesador": "Intel_Core #5"}, "video": {"duracion_seg": 20.04, "fps_origen": 30.0},
            "modelos": {nombre_a: medida(14.2), nombre_b: medida(5.5)}}


def manifiesto() -> list[dict]:
    filas = []
    for persona, particion in (("p01", "entrenamiento"), ("p02", "entrenamiento"), ("p03", "validacion"), ("p04", "prueba")):
        for clase in CLASES:
            filas += [{"persona": persona, "clase": clase, "particion": particion}] * 3
    return filas


def completo() -> dict[str, str]:
    return paper.generar(manifiesto(), comparacion(), {"mobilenet_v3": metricas(), "efficientnet_b0": metricas(5)},
                         latencia(), sin_rostro=3)


def test_sin_resultados_todo_queda_pendiente_y_compila_la_estructura():
    archivos = paper.generar(None, None, {"mobilenet_v3": None, "efficientnet_b0": None}, None)
    assert set(archivos) == {"vision_cifras.tex", "vision_tabla_datos.tex", "vision_tabla_clases.tex",
                             "vision_tabla_latencia.tex", "vision_confusion_mobilenet_v3.tex",
                             "vision_confusion_efficientnet_b0.tex"}
    for nombre, contenido in archivos.items():
        assert r"\pendiente{}" in contenido, nombre
        assert contenido.count("{tabular}") in (0, 2), nombre
    assert r"\providecommand{\pendiente}" in archivos["vision_cifras.tex"]


def test_con_resultados_no_queda_ningun_hueco():
    for nombre, contenido in completo().items():
        assert r"\pendiente{}" not in contenido, nombre


def test_las_cifras_se_copian_sin_redondeos_inventados():
    archivos = completo()
    cifras = archivos["vision_cifras.tex"]
    assert r"\newcommand{\VisionFUnoMacroA}{0.803}" in cifras
    assert r"\newcommand{\VisionFUnoMacroB}{0.770}" in cifras
    assert r"\newcommand{\VisionMcNemarP}{0.3438}" in cifras
    assert r"\newcommand{\VisionMcNemarSoloA}{7}" in cifras
    assert r"\newcommand{\VisionPersonaMinA}{0.610}" in cifras
    assert r"\newcommand{\VisionPersonaMaxB}{0.880}" in cifras
    assert r"\newcommand{\VisionFPSA}{14.2}" in cifras
    assert r"\newcommand{\VisionImagenes}{48}" in cifras
    assert r"\newcommand{\VisionPersonas}{4}" in cifras
    assert r"\newcommand{\VisionEquipo}{Intel\_Core \#5}" in cifras
    # Fila de la tabla por clase: P, R y F1 de A y luego de B, en ese orden.
    assert "tristeza & 0.600 & 0.600 & 0.600 & 0.500 & 0.500 & 0.500" in archivos["vision_tabla_clases.tex"]
    assert r"Accuracy & \multicolumn{3}{c}{0.812} & \multicolumn{3}{c}{0.775}" in archivos["vision_tabla_clases.tex"]


def test_tabla_de_datos_cuenta_por_clase_particion_y_personas():
    tabla = completo()["vision_tabla_datos.tex"]
    assert r"felicidad & 6 & 3 & 3 & 12 \\" in tabla
    assert r"Total & 24 & 12 & 12 & 48 \\" in tabla
    assert r"Personas & 2 & 1 & 1 & 4 \\" in tabla


def test_matriz_de_confusion_por_modelo_y_en_orden():
    archivos = completo()
    assert r"felicidad & 10 & 1 & 2 & 3 \\" in archivos["vision_confusion_mobilenet_v3.tex"]
    assert r"felicidad & 15 & 1 & 2 & 3 \\" in archivos["vision_confusion_efficientnet_b0.tex"]
    otro_orden = metricas()
    otro_orden["prueba"]["orden_clases"] = CLASES[::-1]
    with pytest.raises(ValueError, match="orden de clases"):
        paper.generar(None, None, {"mobilenet_v3": otro_orden}, None)


def test_latencia_y_umbral_de_5_fps():
    tabla = completo()["vision_tabla_latencia.tex"]
    # ms/img sale de latencia.json (3.55 = 14.2 / 4), no de la comparación (3.28), que se mide donde se exporta (M1).
    assert r"MobileNetV3-L & 16.4 & 3.5 & 14.2 & 13.2 & 40.0 & 55.5 & s\'i \\" in tabla
    assert r"EfficientNet-B0 & 15.9 & 1.4 & 5.5 & 4.5 & 40.0 & 55.5 & no \\" in tabla


def test_ms_por_imagen_sin_latencia_json_queda_pendiente():
    tabla = paper.generar(None, comparacion(), {}, None)["vision_tabla_latencia.tex"]
    assert "3.3" not in tabla and r"\pendiente{}" in tabla


def test_nombres_exportados_con_sufijo_se_asocian_a_su_arquitectura():
    archivos = paper.generar(None, None, {}, latencia("mobilenet_v3_propio", "efficientnet_b0_propio"))
    assert r"\newcommand{\VisionFPSB}{5.5}" in archivos["vision_cifras.tex"]


@pytest.mark.parametrize("caso", ["advertencia_comparacion", "advertencia_metricas", "fuente_fer", "modelo_desarrollo"])
def test_rechaza_datos_de_desarrollo(caso):
    argumentos = {"manifiesto": None, "comparacion": None, "metricas": {}, "latencia": None}
    if caso == "advertencia_comparacion":
        argumentos["comparacion"] = comparacion(advertencia="FER-2013: datos de DESARROLLO")
    elif caso == "advertencia_metricas":
        argumentos["metricas"] = {"mobilenet_v3": metricas(advertencia="FER-2013: datos de DESARROLLO")}
    elif caso == "fuente_fer":
        argumentos["comparacion"] = comparacion(fuente="fer2013")
    else:
        argumentos["latencia"] = latencia("mobilenet_v3_fer2013_desarrollo")
    with pytest.raises(paper.DatosDeDesarrollo):
        paper.generar(**argumentos)


def test_figuras_solo_de_la_fuente_propia(tmp_path):
    for fuente in ("propio", "fer2013"):
        (tmp_path / "salidas" / fuente / "mobilenet_v3").mkdir(parents=True)
        (tmp_path / "salidas" / fuente / "mobilenet_v3" / "curvas.png").write_bytes(fuente.encode())
    encontradas = paper.figuras(tmp_path)
    assert list(encontradas) == ["vision_curvas_mobilenet_v3.png"]
    assert encontradas["vision_curvas_mobilenet_v3.png"].read_bytes() == b"propio"


def test_main_escribe_y_falla_con_desarrollo(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paper, "leer_todo", lambda: (None, None, {}, None))
    monkeypatch.setattr(paper, "figuras", lambda: {})
    assert paper.main(["--destino", str(tmp_path)]) == 0
    assert (tmp_path / "vision_cifras.tex").is_file()
    monkeypatch.setattr(paper, "leer_todo", lambda: (None, comparacion(advertencia="dev"), {}, None))
    assert paper.main(["--destino", str(tmp_path / "otro")]) == 1
    assert "desarrollo" in capsys.readouterr().err
    assert not (tmp_path / "otro").exists()


def test_leer_todo_lee_solo_la_fuente_propia(tmp_path):
    (tmp_path / "datos").mkdir()
    (tmp_path / "datos" / "manifiesto.csv").write_text("ruta,sha256,persona,clase,particion\na,h,p01,felicidad,prueba\n",
                                                        encoding="utf-8")
    (tmp_path / "datos" / "recortes.csv").write_text(
        f"ruta,sha256,recorte,x,y,ancho,alto,huella\na,h,a.png,1,1,5,5,{recortar.huella()}\n", encoding="utf-8")
    for fuente in ("propio", "fer2013"):
        (tmp_path / "salidas" / fuente / "comparacion").mkdir(parents=True)
        (tmp_path / "salidas" / fuente / "comparacion" / "comparacion.json").write_text(
            json.dumps(comparacion(fuente=fuente)), encoding="utf-8")
    manifiesto_leido, comparacion_leida, metricas_leidas, latencia_leida, sin_rostro = paper.leer_todo(tmp_path)
    assert manifiesto_leido[0]["persona"] == "p01" and sin_rostro == 0
    assert comparacion_leida["fuente"] == "propio"
    assert metricas_leidas == {"mobilenet_v3": None, "efficientnet_b0": None}
    assert latencia_leida is None


def test_el_repositorio_tiene_las_tablas_al_dia():
    """Las tablas versionadas en docs_paper/generado/ son las que produce el generador. `salidas/` no se versiona: en la
    CI (sin salidas) solo se comprueba mientras todo esté pendiente; en la máquina que entrenó, siempre."""
    if not (paper.CARPETA / "salidas" / "propio").is_dir() and "pendiente" not in (
            paper.DESTINO / "vision_tabla_clases.tex").read_text(encoding="utf-8"):
        pytest.skip("las tablas tienen resultados y esta máquina no tiene salidas/propio")
    archivos = paper.generar(*paper.leer_todo())
    for nombre, contenido in archivos.items():
        assert (paper.DESTINO / nombre).read_text(encoding="utf-8") == contenido, f"regenerar {nombre}"


def test_cuenta_solo_las_imagenes_con_rostro(tmp_path):
    """La tabla de datos describe con qué se entrenó: sin las fotos que recortar.py descartó (C1)."""
    (tmp_path / "datos").mkdir()
    (tmp_path / "datos" / "manifiesto.csv").write_text(
        "ruta,sha256,persona,clase,particion\na.jpg,h1,p01,felicidad,prueba\nb.jpg,h2,p01,neutral,prueba\n", encoding="utf-8")
    (tmp_path / "datos" / "recortes.csv").write_text(
        f"ruta,sha256,recorte,x,y,ancho,alto,huella\na.jpg,h1,a.png,1,1,5,5,{recortar.huella()}\n"
        f"b.jpg,h2,,,,,,{recortar.huella()}\n", encoding="utf-8")
    manifiesto_leido, *_, sin_rostro = paper.leer_todo(tmp_path)
    assert [fila["ruta"] for fila in manifiesto_leido] == ["a.jpg"] and sin_rostro == 1
    cifras = paper.generar(manifiesto_leido, None, {}, None, sin_rostro)["vision_cifras.tex"]
    assert r"\newcommand{\VisionSinRostro}{1}" in cifras and r"\newcommand{\VisionImagenes}{1}" in cifras


def test_manifiesto_sin_recortes_es_un_error(tmp_path):
    """Con manifiesto y sin recortes.csv, la tabla contaría fotos con las que nunca se entrenó (C1)."""
    (tmp_path / "datos").mkdir()
    (tmp_path / "datos" / "manifiesto.csv").write_text("ruta,sha256,persona,clase,particion\na,h,p01,felicidad,prueba\n",
                                                        encoding="utf-8")
    with pytest.raises(particionar.ErrorDatos, match="recortar.py"):
        paper.leer_todo(tmp_path)


def test_recortes_de_otro_margen_son_un_error(tmp_path):
    (tmp_path / "datos").mkdir()
    (tmp_path / "datos" / "manifiesto.csv").write_text("ruta,sha256,persona,clase,particion\na,h,p01,felicidad,prueba\n",
                                                        encoding="utf-8")
    (tmp_path / "datos" / "recortes.csv").write_text(
        f"ruta,sha256,recorte,x,y,ancho,alto,huella\na,h,a.png,1,1,5,5,{recortar.huella(0.25)}\n", encoding="utf-8")
    with pytest.raises(particionar.ErrorDatos, match="otro recorte o margen"):
        paper.leer_todo(tmp_path)
