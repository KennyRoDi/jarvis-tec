"""C1: el entrenamiento ve el mismo recorte del rostro que la app. Sin torch (corre en la CI de la app)."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import datos
import particionar
import recortar

BACKEND = Path(__file__).resolve().parents[1] / "backend"
MUESTRAS = BACKEND / "features" / "vision_facial" / "muestras"
PREPROCESO = {"tamano": [224, 224], "media": [0.485, 0.456, 0.406], "desviacion": [0.229, 0.224, 0.225],
              "interpolacion": "bilineal", "canales": "RGB", "escala": 1 / 255, "recorte_margen": recortar.MARGEN}


class DetectorFalso:
    """Imita `recorte.py`: un rostro fijo en las imágenes cuyo color rojo es impar, ninguno en las demás."""

    @staticmethod
    def detectar(imagen):
        if imagen.getpixel((0, 0))[0] % 2 == 0:
            return []
        return [{"x": 2, "y": 2, "ancho": 4, "alto": 4}, {"x": 10, "y": 4, "ancho": 8, "alto": 10}]

    @staticmethod
    def mas_grande(rostros):
        return max(rostros, key=lambda rostro: rostro["ancho"] * rostro["alto"])

    @staticmethod
    def recortar(imagen, rostro, margen):
        return imagen.crop((rostro["x"], rostro["y"], rostro["x"] + rostro["ancho"], rostro["y"] + rostro["alto"]))


def manifiesto(crudos: Path, sin_rostro: set[tuple[str, str]] = frozenset()) -> list[dict]:
    """Seis personas (4 + 1 + 1), 4 clases, 9 fotos por persona y clase (216 ≥ 200); `sin_rostro` = (persona, clase)."""
    filas = []
    for persona, particion in [("p01", "entrenamiento"), ("p02", "entrenamiento"), ("p03", "entrenamiento"),
                               ("p04", "entrenamiento"), ("p05", "validacion"), ("p06", "prueba")]:
        for clase in particionar.CLASES:
            for indice in range(9):
                ruta = f"{persona}/{clase}/{indice}.jpg"
                rojo = 2 if (persona, clase) in sin_rostro else 1
                (crudos / ruta).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (24, 24), (rojo, len(filas), 7)).save(crudos / ruta, format="PNG")  # sin pérdida: conserva el rojo
                filas.append({"ruta": ruta, "sha256": particionar.sha256(crudos / ruta), "persona": persona,
                              "clase": clase, "particion": particion})
    return filas


def test_usa_el_modulo_de_la_app_sin_fastapi():
    modulo = recortar.recorte_app()
    assert Path(modulo.__file__) == recortar.RECORTE_APP
    assert {"detectar", "mas_grande", "recortar"} <= set(dir(modulo))
    assert "fastapi" not in recortar.RECORTE_APP.read_text(encoding="utf-8")
    assert "core." not in recortar.RECORTE_APP.read_text(encoding="utf-8")


def test_margen_es_el_de_la_app():
    """El margen de entrenamiento es el que exportar.py escribe en preproceso.json (lo lee la app)."""
    assert recortar.MARGEN == 0.15
    assert "RECORTE_MARGEN = recortar.MARGEN" in (Path(recortar.__file__).parent / "exportar.py").read_text(encoding="utf-8")


def test_recorta_el_mas_grande_y_descarta_sin_rostro(tmp_path):
    filas = manifiesto(tmp_path / "crudos", sin_rostro={("p01", "tristeza")})
    registro = recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", DetectorFalso)
    assert [fila["ruta"] for fila in registro] == [fila["ruta"] for fila in filas]
    con_rostro = next(fila for fila in registro if fila["ruta"] == "p01/felicidad/0.jpg")
    assert con_rostro["recorte"] == "p01/felicidad/0.jpg.png"
    assert (con_rostro["x"], con_rostro["ancho"], con_rostro["alto"]) == (10, 8, 10)
    assert Image.open(tmp_path / "recortes" / "p01/felicidad/0.jpg.png").size == (8, 10)
    sin_rostro = next(fila for fila in registro if fila["ruta"] == "p01/tristeza/0.jpg")
    assert sin_rostro["recorte"] == "" and not (tmp_path / "recortes" / "p01/tristeza/0.jpg.png").exists()
    por_ruta = {fila["ruta"]: fila for fila in registro}
    assert recortar.descartes(filas, por_ruta) == {("p01", "tristeza"): 9}


def test_la_huella_cambia_con_el_margen_y_con_recorte_py(tmp_path):
    """Cambiar el margen, los umbrales de YuNet (viven en recorte.py) o el detector invalida los recortes viejos."""
    assert recortar.huella() == recortar.huella(recortar.MARGEN) != recortar.huella(0.2)
    copia = tmp_path / "recorte.py"
    (tmp_path / "yunet").mkdir()
    shutil.copy(recortar.RECORTE_APP.parent / "yunet" / "face_detection_yunet_2023mar.onnx", tmp_path / "yunet")
    copia.write_text(recortar.RECORTE_APP.read_text(encoding="utf-8"), encoding="utf-8")
    assert recortar.huella(recorte=copia) == recortar.huella()
    copia.write_text(recortar.RECORTE_APP.read_text(encoding="utf-8").replace("UMBRAL_DETECCION = 0.9", "UMBRAL_DETECCION = 0.8"),
                     encoding="utf-8")
    assert recortar.huella(recorte=copia) != recortar.huella()


def test_misma_base_con_otra_extension_no_se_pisa(tmp_path):
    """`a.jpg` y `a.png` (hashes distintos) tienen recortes distintos: antes ambos iban a `a.png`."""
    assert recortar.ruta_recorte("p01/felicidad/a.jpg") != recortar.ruta_recorte("p01/felicidad/a.png")


def test_registro_ida_y_vuelta(tmp_path):
    filas = manifiesto(tmp_path / "crudos")
    registro = recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", DetectorFalso)
    recortar.escribir_registro(registro, tmp_path / "recortes.csv")
    leido = recortar.leer_registro(tmp_path / "recortes.csv")
    assert leido["p02/sorpresa/3.jpg"]["recorte"] == "p02/sorpresa/3.jpg.png"
    assert leido["p02/sorpresa/3.jpg"]["sha256"] == next(f["sha256"] for f in filas if f["ruta"] == "p02/sorpresa/3.jpg")
    with pytest.raises(particionar.ErrorDatos, match="recortar.py"):
        recortar.leer_registro(tmp_path / "no_existe.csv")


def test_desde_manifiesto_entrena_con_los_recortes(tmp_path):
    filas = manifiesto(tmp_path / "crudos", sin_rostro={("p01", "tristeza")})
    registro = {f["ruta"]: f for f in recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", DetectorFalso)}
    muestras = datos.desde_manifiesto(filas, tmp_path / "recortes", registro)
    assert len(muestras) == len(filas) - 9
    assert all(muestra.ruta.suffix == ".png" and muestra.ruta.is_relative_to(tmp_path / "recortes") for muestra in muestras)
    assert all(muestra.ruta.is_file() for muestra in muestras)
    assert not any(muestra.persona == "p01" and muestra.clase == "tristeza" for muestra in muestras)
    assert {muestra.particion for muestra in muestras if muestra.persona == "p05"} == {"validacion"}


@pytest.mark.parametrize("cambio", ["falta", "otra_foto", "otro_margen", "sin_huella"])
def test_recortes_desactualizados_no_se_entrenan(tmp_path, cambio):
    filas = manifiesto(tmp_path / "crudos")
    margen = 0.25 if cambio == "otro_margen" else recortar.MARGEN
    registro = {f["ruta"]: f for f in recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes",
                                                              DetectorFalso, margen)}
    if cambio == "falta":
        del registro[filas[5]["ruta"]]
    elif cambio == "otra_foto":
        registro[filas[5]["ruta"]] = {**registro[filas[5]["ruta"]], "sha256": "0" * 64}
    elif cambio == "sin_huella":  # un recortes.csv de antes de la huella
        registro[filas[5]["ruta"]] = {clave: valor for clave, valor in registro[filas[5]["ruta"]].items() if clave != "huella"}
    with pytest.raises(particionar.ErrorDatos, match="desactualizados"):
        datos.desde_manifiesto(filas, tmp_path / "recortes", registro)


def test_si_sin_rostro_falta_una_clase_en_una_particion_no_se_entrena(tmp_path):
    filas = manifiesto(tmp_path / "crudos", sin_rostro={("p06", "neutral")})  # p06 es toda la prueba
    registro = {f["ruta"]: f for f in recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", DetectorFalso)}
    with pytest.raises(particionar.ErrorDatos, match="prueba.*neutral"):
        datos.desde_manifiesto(filas, tmp_path / "recortes", registro)


def test_main_escribe_registro_e_informa(tmp_path, monkeypatch, capsys):
    filas = manifiesto(tmp_path / "crudos", sin_rostro={("p02", "sorpresa")})
    particionar.escribir(filas, tmp_path / "manifiesto.csv")
    monkeypatch.setattr(recortar, "recorte_app", lambda: DetectorFalso)
    argumentos = ["--manifiesto", str(tmp_path / "manifiesto.csv"), "--crudos", str(tmp_path / "crudos"),
                  "--destino", str(tmp_path / "recortes"), "--registro", str(tmp_path / "recortes.csv")]
    assert recortar.main(argumentos) == 0
    salida = capsys.readouterr().out
    assert "207 de 216 fotos con rostro" in salida and "p02 sorpresa: 9" in salida
    assert len(recortar.leer_registro(tmp_path / "recortes.csv")) == 216
    # Sin rostro en toda una clase de la prueba: falla y lo dice.
    filas = manifiesto(tmp_path / "crudos2", sin_rostro={("p06", "felicidad")})
    particionar.escribir(filas, tmp_path / "manifiesto.csv")
    argumentos[3] = str(tmp_path / "crudos2")
    assert recortar.main(argumentos) == 1
    assert "no tiene imágenes de 'felicidad'" in capsys.readouterr().err


def test_yunet_real_y_misma_entrada_que_la_app(tmp_path):
    """Cadena completa con la foto de muestra: el recorte guardado por recortar.py, preprocesado, es exactamente lo
    que la app (rostros.py + proveedores.py) le da al ONNX a partir de la foto original."""
    pytest.importorskip("cv2")
    pytest.importorskip("fastapi")
    sys.path.insert(0, str(BACKEND))
    try:
        from features.vision_facial import rostros
    finally:
        sys.path.remove(str(BACKEND))
    original = (MUESTRAS / "rostro.jpg").read_bytes()
    imagen = rostros.abrir(original)
    rostro = rostros.mas_grande(rostros.detectar(imagen))
    de_la_app = rostros.preprocesar([rostros.recortar(imagen, rostro, PREPROCESO["recorte_margen"])], PREPROCESO)

    (tmp_path / "crudos" / "p01" / "felicidad").mkdir(parents=True)
    (tmp_path / "crudos" / "p01" / "felicidad" / "0.jpg").write_bytes(original)
    (tmp_path / "crudos" / "p01" / "felicidad" / "1.jpg").write_bytes((MUESTRAS / "sin_rostro.jpg").read_bytes())
    filas = [{"ruta": f"p01/felicidad/{i}.jpg", "sha256": str(i)} for i in range(2)]
    registro = recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", recortar.recorte_app())
    assert registro[1]["recorte"] == ""
    with Image.open(tmp_path / "recortes" / registro[0]["recorte"]) as guardado:
        del_entrenamiento = rostros.preprocesar([guardado.convert("RGB")], PREPROCESO)
    assert np.array_equal(de_la_app, del_entrenamiento)


@pytest.mark.parametrize("cambio", ["falta", "distinto"])
def test_un_recorte_que_no_es_el_de_recortes_csv_no_se_entrena(tmp_path, cambio):
    """M4: un zip o una copia a Colab incompletos o de otra corrida fallan antes de entrenar."""
    filas = manifiesto(tmp_path / "crudos")
    registro = {f["ruta"]: f for f in recortar.recortar_todo(filas, tmp_path / "crudos", tmp_path / "recortes", DetectorFalso)}
    assert len(datos.desde_manifiesto(filas, tmp_path / "recortes", registro)) == len(filas)
    archivo = tmp_path / "recortes" / registro[filas[3]["ruta"]]["recorte"]
    if cambio == "falta":
        archivo.unlink()
    else:
        Image.new("RGB", (8, 10), (1, 2, 3)).save(archivo, format="PNG")
    with pytest.raises(particionar.ErrorDatos, match="1 faltan" if cambio == "falta" else "1 distintos"):
        datos.desde_manifiesto(filas, tmp_path / "recortes", registro)
