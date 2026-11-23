"""Pruebas de V-04 (comparar.py) con resúmenes sintéticos de `train.py`. No necesitan torch (corren en la CI de la app);
la figura de errores se omite si falta matplotlib."""
import copy
import json
from pathlib import Path

import pytest

import comparar

CLASES = ["felicidad", "tristeza", "sorpresa", "neutral"]


def resumen(arquitectura: str, predichas: list[str], reales: list[str], confianzas: list[float] | None = None,
            fuente: str = "propio", personas: dict | None = None) -> dict:
    confianzas = confianzas or [0.9] * len(reales)
    filas = [{"ruta": f"datos/crudos/p09/{real}/{indice}.jpg", "persona": "p09", "real": real, "predicha": predicha,
              "confianza": confianza}
             for indice, (real, predicha, confianza) in enumerate(zip(reales, predichas, confianzas, strict=True))]
    aciertos = sum(fila["real"] == fila["predicha"] for fila in filas)
    salida = {
        "fuente": fuente, "arquitectura": arquitectura, "dispositivo": "cpu", "ms_por_imagen_torch": 10.0,
        "config": {"arquitectura": arquitectura.lower(), "tamano": 224, "semilla": 42, "lote": 32, "dispositivo": "cpu"},
        "imagenes": {"entrenamiento": 100, "validacion": 20, "prueba": len(filas)},
        "validacion": {"f1_macro": 0.5},
        "prueba": {"accuracy": round(aciertos / len(filas), 4), "f1_macro": 0.5, "orden_clases": CLASES,
                   "por_clase": {clase: {"precision": 0.5, "recall": 0.5, "f1": 0.5, "soporte": 1} for clase in CLASES},
                   "predicciones": filas},
    }
    if personas:
        salida["validacion_por_persona"] = {"por_persona": {p: {"f1_macro": v} for p, v in personas.items()},
                                            "f1_macro": {"minimo": min(personas.values()), "mediana": 0.6,
                                                         "maximo": max(personas.values())}}
    return salida


REALES = ["felicidad", "tristeza", "sorpresa", "neutral"] * 3


@pytest.fixture
def par():
    """A falla las 3 tristezas como neutral; B falla 2 sorpresas como felicidad y la última neutral como tristeza."""
    predichas_a = ["neutral" if real == "tristeza" else real for real in REALES]
    predichas_b = list(REALES)
    predichas_b[2], predichas_b[6], predichas_b[11] = "felicidad", "felicidad", "tristeza"
    confianzas_a = [0.6, 0.95, 0.9, 0.9, 0.9, 0.7, 0.9, 0.9, 0.9, 0.8, 0.9, 0.9]
    return resumen("MobileNetV3-Large", predichas_a, REALES, confianzas_a), resumen("EfficientNet-B0", predichas_b, REALES)


# ---------------------------------------------------------------- justicia

def test_par_justo_no_tiene_motivos(par):
    assert comparar.verificar_justicia(*par) == []


@pytest.mark.parametrize("cambio, motivo", [
    (lambda r: r["config"].update(semilla=7), "config.semilla"),
    (lambda r: r["config"].update(tamano=192), "config.tamano"),
    (lambda r: r.update(fuente="fer2013"), "fuentes distintas"),
    (lambda r: r["imagenes"].update(entrenamiento=99), "número de imágenes"),
    (lambda r: r["prueba"]["predicciones"].reverse(), "imágenes de prueba no son las mismas"),
    (lambda r: r["prueba"]["predicciones"][0].update(ruta="otra.jpg"), "imágenes de prueba no son las mismas"),
    (lambda r: r["prueba"].pop("predicciones"), "falta prueba.predicciones"),
    (lambda r: r.update(validacion_por_persona={"por_persona": {"p01": {}}}), "validación por persona"),
])
def test_comparacion_no_justa(par, cambio, motivo):
    a, b = par
    b = copy.deepcopy(b)
    cambio(b)
    assert any(motivo in texto for texto in comparar.verificar_justicia(a, b))
    with pytest.raises(ValueError, match="no justa"):
        comparar.comparar(a, b)


def test_dispositivo_y_trabajadores_no_cuentan(par):
    a, b = par
    b["config"].update(dispositivo="cuda", trabajadores=2)
    assert comparar.verificar_justicia(a, b) == []


# ---------------------------------------------------------------- McNemar

def test_mcnemar_valores_conocidos():
    # 8 discrepancias, todas a favor de A: p = 2 · 0.5^8 = 0.0078
    assert comparar.mcnemar([True] * 8 + [True] * 4, [False] * 8 + [True] * 4) == {"solo_a": 8, "solo_b": 0, "p_valor": 0.0078}
    # 3 contra 1: p = 2 · (1 + 4) / 16 = 0.625
    assert comparar.mcnemar([True, True, True, False], [False, False, False, True])["p_valor"] == 0.625
    # empate exacto: p = 1 (no 1.25)
    assert comparar.mcnemar([True, False], [False, True])["p_valor"] == 1.0
    assert comparar.mcnemar([True, False], [True, False]) == {"solo_a": 0, "solo_b": 0, "p_valor": 1.0}


def test_conclusion_segun_alfa():
    significativa = {"solo_a": 1, "solo_b": 9, "p_valor": 0.0215}
    assert comparar.conclusion(significativa, "A", "B").startswith("B acierta significativamente")
    limite = {"solo_a": 9, "solo_b": 1, "p_valor": 0.05}
    assert comparar.conclusion(limite, "A", "B").startswith("Sin diferencia significativa")


# ---------------------------------------------------------------- tabla

def test_tabla_por_persona_y_onnx(par):
    a, b = par
    a = resumen("MobileNetV3-Large", REALES, REALES, personas={"p01": 0.4, "p02": 0.8})
    b = resumen("EfficientNet-B0", REALES, REALES, personas={"p01": 0.3, "p02": 0.9})
    filas = {fila[0]: fila[1:] for fila in comparar.tabla(a, b, {"ms_por_imagen": 3.2, "tamano_mb": 16.3}, None)}
    assert filas["F1 macro por persona, minimo"] == (0.4, 0.3)
    assert filas["F1 macro por persona, maximo"] == (0.8, 0.9)
    assert filas["ms por imagen (ONNX Runtime, CPU)"] == (3.2, None)
    assert filas["Accuracy (prueba)"] == (1.0, 1.0)
    assert "F1 neutral" in filas and "Recall tristeza" in filas


def test_sin_validacion_por_persona_dice_no_aplica(par):
    salida = comparar.comparar(*par)
    tabla_md, _ = comparar.markdown(salida)
    assert "| F1 macro por persona, mediana | no aplica | no aplica |" in tabla_md


def test_leer_exportado(tmp_path):
    assert comparar.leer_exportado(tmp_path) is None
    (tmp_path / "metricas.json").write_text(json.dumps({"ms_por_imagen": 3.2}))
    (tmp_path / "modelo.onnx").write_bytes(b"0" * 2 ** 20)
    assert comparar.leer_exportado(tmp_path) == {"ms_por_imagen": 3.2, "tamano_mb": 1.0}


# ---------------------------------------------------------------- errores

def test_errores_primero_ambos_luego_diversidad(par):
    a, b = par
    a["prueba"]["predicciones"][11]["predicha"] = "tristeza"   # la última neutral la fallan ambos
    errores = comparar.seleccionar_errores(a, b, cantidad=8)
    assert errores[0]["ruta"].endswith("/11.jpg") and errores[0]["fallan"] == "ambos"
    # los primeros cubren los tres pares distintos antes de repetir uno
    pares = [(error["real"], (error["a"] if error["fallan"] != "B" else error["b"])["predicha"]) for error in errores[:3]]
    assert len(set(pares)) == 3
    # entre las tristezas que solo falla A, primero la de más confianza (0.95)
    tristezas = [error for error in errores if error["real"] == "tristeza"]
    assert tristezas[0]["ruta"].endswith("/1.jpg")
    assert len(errores) == 6 and len({error["ruta"] for error in errores}) == 6


def test_cantidad_maxima_y_aviso(par):
    a, b = par
    assert len(comparar.seleccionar_errores(a, b, cantidad=4)) == 4
    perfecto = resumen("EfficientNet-B0", REALES, REALES)
    casi = resumen("MobileNetV3-Large", ["neutral"] + REALES[1:], REALES)
    salida = comparar.comparar(casi, perfecto)
    assert len(salida["errores"]) == 1 and "al menos 5" in salida["aviso_errores"]
    assert "aviso_errores" not in comparar.comparar(*par)


def test_errores_md_una_fila_por_error(par):
    salida = comparar.comparar(*par)
    _, errores_md = comparar.markdown(salida)
    assert errores_md.count("(pendiente)") == len(salida["errores"]) == 6


def test_advertencia_fer_se_conserva(par):
    a, b = (copy.deepcopy(r) for r in par)
    for r in (a, b):
        r.update(fuente="fer2013", advertencia="DESARROLLO")
    salida = comparar.comparar(a, b)
    assert salida["advertencia"] == "DESARROLLO" and "> DESARROLLO" in comparar.markdown(salida)[0]


def test_nombre_exportado():
    assert comparar.nombre_exportado("propio", "mobilenet_v3") == "mobilenet_v3"
    assert comparar.nombre_exportado("fer2013", "mobilenet_v3") == "mobilenet_v3_fer2013_desarrollo"


def test_main_escribe_el_informe(par, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    from PIL import Image
    a, b = par
    for resumen_modelo, carpeta in ((a, "mobilenet_v3"), (b, "efficientnet_b0")):
        for fila in resumen_modelo["prueba"]["predicciones"]:
            fila["ruta"] = str(tmp_path / "img" / fila["ruta"])
        (tmp_path / "salidas" / "propio" / carpeta).mkdir(parents=True)
        (tmp_path / "salidas" / "propio" / carpeta / "metricas.json").write_text(json.dumps(resumen_modelo))
    for fila in a["prueba"]["predicciones"]:
        ruta = tmp_path / "img" / fila["ruta"]
        ruta.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (120, 120, 120)).save(ruta)
    assert comparar.main(["--fuente", "propio", "--salidas", str(tmp_path / "salidas"),
                          "--exportados", str(tmp_path / "nada")]) == 0
    destino = tmp_path / "salidas" / "propio" / "comparacion"
    assert {ruta.name for ruta in destino.iterdir()} == {"comparacion.json", "comparacion.md", "errores.md", "errores.png"}
    assert json.loads((destino / "comparacion.json").read_text())["mcnemar"] == {"solo_a": 3, "solo_b": 3, "p_valor": 1.0}
    assert "Sin diferencia significativa" in capsys.readouterr().out


def test_diversidad_antes_que_confianza():
    """Tres tristezas falladas con confianza muy alta y una sorpresa con poca: con 2 cupos entra la sorpresa."""
    reales = ["tristeza", "tristeza", "tristeza", "sorpresa"]
    a = resumen("MobileNetV3-Large", ["neutral", "neutral", "neutral", "sorpresa"], reales, [0.99, 0.98, 0.97, 0.9])
    b = resumen("EfficientNet-B0", ["tristeza", "tristeza", "tristeza", "felicidad"], reales, [0.9, 0.9, 0.9, 0.5])
    errores = comparar.seleccionar_errores(a, b, cantidad=2)
    assert [error["ruta"][-5:] for error in errores] == ["0.jpg", "3.jpg"]


def test_figura_de_errores_solo_muestra_a_quien_acepto(tmp_path, monkeypatch):
    """A7: sin `figuras=si` la imagen ni se abre (la celda dice por qué); con permiso o sin persona (FER) sí."""
    pytest.importorskip("matplotlib")
    from PIL import Image
    abiertas = []
    original = Image.open
    monkeypatch.setattr(Image, "open", lambda ruta, *a, **k: abiertas.append(Path(ruta).name) or original(ruta, *a, **k))
    for nombre in ("p01.png", "p02.png", "fer.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / nombre)
    errores = [{"ruta": str(tmp_path / f"{persona or 'fer'}.png"), "persona": persona, "real": "neutral",
                "a": {"predicha": "felicidad", "confianza": 0.9}, "b": {"predicha": "neutral", "confianza": 0.8}}
               for persona in ("p01", "p02", None)]
    comparar.figura_errores(errores, "A", "B", tmp_path / "errores.png", con_permiso={"p02"})
    assert abiertas == ["p02.png", "fer.png"] and (tmp_path / "errores.png").is_file()


def test_signo_por_persona_usa_la_persona_como_unidad(par):
    """M12: con muchas imágenes de pocas personas McNemar es optimista; la prueba de signo cuenta personas."""
    a, b = copy.deepcopy(par)
    for indice, (fila_a, fila_b) in enumerate(zip(a["prueba"]["predicciones"], b["prueba"]["predicciones"])):
        persona = f"p{indice % 3:02d}"
        fila_a["persona"] = fila_b["persona"] = persona
    signo = comparar.signo_por_persona(a, b)
    assert signo["personas"] == 3 and signo["a_mejor"] + signo["b_mejor"] <= 3
    assert 0 < signo["p_valor"] <= 1
    salida = comparar.comparar(a, b)
    assert salida["signo_por_persona"] == signo and "solo indicativo" in salida["conclusion"]
    sin_persona = copy.deepcopy(par)
    for resumen in sin_persona:
        for fila in resumen["prueba"]["predicciones"]:
            fila["persona"] = None
    assert comparar.signo_por_persona(*sin_persona) is None


def test_signo_por_persona_valores_conocidos():
    """5 personas, A mejor en las 5: p bilateral exacto = 2 / 2**5 = 0.0625 (no significativo con tan pocas personas)."""
    def resumen(aciertos):
        return {"prueba": {"predicciones": [{"persona": f"p{i}", "real": "neutral", "predicha": "neutral" if ok else "felicidad"}
                                            for i, ok in enumerate(aciertos)]}}
    assert comparar.signo_por_persona(resumen([True] * 5), resumen([False] * 5)) == \
        {"personas": 5, "a_mejor": 5, "b_mejor": 0, "p_valor": 0.0625}
