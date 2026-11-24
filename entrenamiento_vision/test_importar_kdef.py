"""Pruebas de importar_kdef.py: nombres de KDEF, una persona por actor (sin fuga entre sesiones) y registro sin permisos.

    python -m pytest -q entrenamiento_vision/test_importar_kdef.py
"""
import csv
from pathlib import Path

import pytest

import importar_kdef as k
import particionar


def crear_kdef(origen: Path, actores: int = 10, expresiones=("HA", "SA", "SU", "NE", "AN"),
               angulos=("S", "HL", "HR", "FL")) -> None:
    """Estructura de KDEF: una carpeta por sesión y actor (`AF01/`, `BF01/`…), un archivo por expresión y ángulo."""
    for sesion in "AB":
        for sexo in "FM":
            for numero in range(1, actores // 2 + 1):
                carpeta = origen / f"{sesion}{sexo}{numero:02d}"
                carpeta.mkdir(parents=True, exist_ok=True)
                for expresion in expresiones:
                    for angulo in angulos:
                        nombre = f"{sesion}{sexo}{numero:02d}{expresion}{angulo}.JPG"
                        (carpeta / nombre).write_bytes(nombre.encode())


@pytest.mark.parametrize("nombre, esperado", [
    ("AF01HAS.JPG", {"persona": "kdef_f01", "clase": "felicidad", "angulo": "S"}),
    ("BM35SAHL.jpg", {"persona": "kdef_m35", "clase": "tristeza", "angulo": "HL"}),
    ("am10suhr.JPG", {"persona": "kdef_m10", "clase": "sorpresa", "angulo": "HR"}),
    ("AF20NEFL.JPG", {"persona": "kdef_f20", "clase": "neutral", "angulo": "FL"}),
])
def test_interpretar_nombres_validos(nombre, esperado):
    assert k.interpretar(Path(nombre)) == esperado


@pytest.mark.parametrize("nombre", ["AF01ANS.JPG", "AF01DIS.JPG", "AF01AFS.JPG", "CF01HAS.JPG", "AF1HAS.JPG",
                                    "AF01HAX.JPG", "AF01HAS.txt", "Thumbs.db"])
def test_interpretar_descarta_lo_que_no_se_usa(nombre):
    assert k.interpretar(Path(nombre)) is None


def test_mujer_y_hombre_con_el_mismo_numero_son_personas_distintas():
    assert k.interpretar(Path("AF01HAS.JPG"))["persona"] != k.interpretar(Path("AM01HAS.JPG"))["persona"]


def test_las_dos_sesiones_son_la_misma_persona():
    assert k.interpretar(Path("AF01HAS.JPG"))["persona"] == k.interpretar(Path("BF01HAS.JPG"))["persona"]


def test_recorrer_filtra_angulos_y_expresiones(tmp_path):
    crear_kdef(tmp_path)
    elegidos, descartados = k.recorrer(tmp_path)
    # 10 actores × 2 sesiones × 4 expresiones × 3 ángulos (S, HL, HR)
    assert len(elegidos) == 240
    assert {datos["angulo"] for _, datos in elegidos} == {"S", "HL", "HR"}
    assert descartados["expresión no usada"] == 10 * 2 * 4  # AN en los 4 ángulos
    assert descartados["ángulo no elegido"] == 10 * 2 * 4   # FL de las 4 expresiones usadas
    solo_frente, _ = k.recorrer(tmp_path, ("S",))
    assert len(solo_frente) == 80


def test_cadena_completa_sin_fuga(tmp_path):
    """Importar y particionar: cada actor (con sus dos sesiones) cae en una sola partición y el manifiesto cumple el SPEC."""
    origen, crudos, personas = tmp_path / "KDEF", tmp_path / "crudos", tmp_path / "personas.csv"
    crear_kdef(origen)
    assert k.main(["--origen", str(origen), "--crudos", str(crudos), "--personas", str(personas)]) == 0
    filas, duplicados = particionar.construir(crudos, tmp_path / "no_existe.csv")
    assert not duplicados and len(filas) == 240
    assert particionar.verificar(filas) == []
    assert particionar.verificar_registro(filas, personas) == []
    sesiones_por_persona = {}
    for fila in filas:
        sesiones_por_persona.setdefault(fila["persona"], set()).add(Path(fila["ruta"]).name[0])
    assert all(sesiones == {"A", "B"} for sesiones in sesiones_por_persona.values())
    assert len(sesiones_por_persona) == 10


def test_registro_sin_permisos_y_sin_duplicar(tmp_path):
    personas = tmp_path / "personas.csv"
    personas.write_text("persona,fecha_consentimiento,publicar,video,figuras\np01,2026-11-20,si,si,si\n", encoding="utf-8")
    assert k.registrar({"kdef_f01", "kdef_m02"}, personas) == 2
    assert k.registrar({"kdef_f01"}, personas) == 0
    with personas.open(newline="", encoding="utf-8") as archivo:
        filas = {fila["persona"]: fila for fila in csv.DictReader(archivo)}
    assert set(filas) == {"p01", "kdef_f01", "kdef_m02"}
    assert filas["p01"]["publicar"] == "si"  # no toca a las personas propias
    for persona in ("kdef_f01", "kdef_m02"):
        assert (filas[persona]["publicar"], filas[persona]["video"], filas[persona]["figuras"]) == ("no", "no", "no")
        assert filas[persona]["fecha_consentimiento"] == k.REGISTRO_LICENCIA


def test_main_sin_origen_falla(tmp_path, capsys):
    assert k.main(["--origen", str(tmp_path / "no_existe")]) == 1
    assert "kdef.se" in capsys.readouterr().err


def test_origen_distingue_kdef_de_las_capturas_propias():
    import datos
    kdef = datos.Muestra(Path("a.jpg"), "felicidad", "entrenamiento", "kdef_f01")
    propia = datos.Muestra(Path("b.jpg"), "felicidad", "entrenamiento", "p01")
    assert datos.origen([kdef, kdef]) == "kdef"
    assert datos.origen([propia]) == "capturas propias"
    assert datos.origen([propia, kdef]) == "capturas propias + kdef"
