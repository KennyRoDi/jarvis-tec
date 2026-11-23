"""Pruebas de V-01: manifiesto sin fuga (particionar.py) y reglas de captura (capturar.py). Sin OpenCV.

    python -m pytest -q entrenamiento_vision
"""
from datetime import datetime
from pathlib import Path

import pytest

import capturar
import particionar as p


def crear(crudos: Path, persona: str, clase: str, cantidad: int, prefijo: str = "") -> None:
    carpeta = crudos / persona / clase
    carpeta.mkdir(parents=True, exist_ok=True)
    for indice in range(cantidad):
        (carpeta / f"{indice:03d}.jpg").write_bytes(f"{prefijo}{persona}-{clase}-{indice}".encode())


@pytest.fixture
def conjunto(tmp_path):
    """8 personas × 4 clases × 8 imágenes = 256 imágenes, todas distintas."""
    crudos = tmp_path / "crudos"
    for numero in range(1, 9):
        for clase in p.CLASES:
            crear(crudos, f"p{numero:02d}", clase, 8)
    return crudos


# ---------------------------------------------------------------- recorrer

def test_recorrer_descarta_duplicados_exactos_conservando_la_primera_ruta(tmp_path):
    crudos = tmp_path / "crudos"
    crear(crudos, "p01", "felicidad", 2)
    (crudos / "p02" / "neutral").mkdir(parents=True)
    (crudos / "p02" / "neutral" / "copia.jpg").write_bytes((crudos / "p01" / "felicidad" / "000.jpg").read_bytes())
    (crudos / "p01" / "felicidad" / "notas.txt").write_text("no es imagen")
    filas, duplicados = p.recorrer(crudos)
    assert [fila["ruta"] for fila in filas] == ["p01/felicidad/000.jpg", "p01/felicidad/001.jpg"]
    assert duplicados == [("p02/neutral/copia.jpg", "p01/felicidad/000.jpg")]
    assert filas[0]["sha256"] == p.sha256(crudos / "p01" / "felicidad" / "000.jpg")


def test_clase_desconocida_es_error(tmp_path):
    crear(tmp_path, "p01", "enojo", 1)
    with pytest.raises(p.ErrorDatos, match="enojo"):
        p.recorrer(tmp_path)


def test_extension_en_mayusculas_y_png(tmp_path):
    (tmp_path / "p01" / "neutral").mkdir(parents=True)
    (tmp_path / "p01" / "neutral" / "a.JPG").write_bytes(b"a")
    (tmp_path / "p01" / "neutral" / "b.png").write_bytes(b"b")
    assert len(p.recorrer(tmp_path)[0]) == 2


# ---------------------------------------------------------------- asignación por persona

def test_cada_persona_entera_en_una_sola_particion_y_ninguna_vacia(conjunto, tmp_path):
    filas, _ = p.construir(conjunto, tmp_path / "sin_manual.csv")
    particiones = {}
    for fila in filas:
        particiones.setdefault(fila["persona"], set()).add(fila["particion"])
    assert all(len(partes) == 1 for partes in particiones.values())
    assert {fila["particion"] for fila in filas} == set(p.PARTICIONES)
    assert p.verificar(filas) == []


def test_proporciones_cercanas_a_70_15_15_con_muchas_personas():
    asignacion = p.asignar_personas({f"p{numero:02d}": 10 for numero in range(1, 21)})
    conteo = {particion: list(asignacion.values()).count(particion) for particion in p.PARTICIONES}
    assert conteo == {"entrenamiento": 14, "validacion": 3, "prueba": 3}


def test_con_tres_personas_cada_particion_recibe_una():
    asignacion = p.asignar_personas({"p01": 100, "p02": 100, "p03": 100})
    assert sorted(asignacion.values()) == sorted(p.PARTICIONES)


def test_asignacion_determinista_y_dependiente_de_la_semilla():
    personas = {f"p{numero:02d}": 10 + numero for numero in range(1, 11)}
    assert p.asignar_personas(personas, semilla=1) == p.asignar_personas(personas, semilla=1)
    distintas = {tuple(sorted(p.asignar_personas(personas, semilla=semilla).items())) for semilla in range(10)}
    assert len(distintas) > 1


def test_la_particion_manual_prevalece(tmp_path, conjunto):
    manual = tmp_path / "manual.csv"
    manual.write_text("persona,particion\np01,prueba\np02,prueba\n")
    filas, _ = p.construir(conjunto, manual)
    assert {fila["particion"] for fila in filas if fila["persona"] in ("p01", "p02")} == {"prueba"}


def test_particion_manual_invalida(tmp_path):
    manual = tmp_path / "manual.csv"
    manual.write_text("persona,particion\np01,test\n")
    with pytest.raises(p.ErrorDatos, match="test"):
        p.leer_particion_manual(manual)


# ---------------------------------------------------------------- verificar

def fila(ruta, huella, persona, clase="neutral", particion="entrenamiento"):
    return {"ruta": ruta, "sha256": huella, "persona": persona, "clase": clase, "particion": particion}


def completo() -> list[dict]:
    """Manifiesto válido mínimo: 3 personas (una por partición), las 4 clases en cada una, 204 imágenes."""
    filas = []
    for persona, particion in (("p01", "entrenamiento"), ("p02", "validacion"), ("p03", "prueba")):
        for clase in p.CLASES:
            filas += [fila(f"{persona}/{clase}/{indice}.jpg", f"{persona}{clase}{indice}", persona, clase, particion)
                      for indice in range(17)]
    return filas


def test_manifiesto_valido():
    assert len(completo()) == 204
    assert p.verificar(completo()) == []


def test_detecta_persona_en_dos_particiones():
    filas = completo()
    filas[0]["particion"] = "prueba"  # una imagen de p01 (entrenamiento) pasa a prueba
    assert any("persona 'p01'" in error for error in p.verificar(filas))


def test_detecta_la_misma_imagen_en_dos_particiones():
    filas = completo()
    filas.append(fila("p03/neutral/copia.jpg", filas[0]["sha256"], "p03", "neutral", "prueba"))
    errores = p.verificar(filas)
    assert any(error.startswith("Fuga: la imagen") for error in errores)
    assert any(error.startswith("Duplicado exacto") for error in errores)


def test_minimo_de_imagenes_en_el_borde():
    filas = completo()
    assert p.verificar(filas, minimo=204) == []
    assert any("mínimo es 205" in error for error in p.verificar(filas, minimo=205))
    assert p.MINIMO_IMAGENES == 200


def test_detecta_clase_faltante_en_una_particion():
    filas = [fila_ for fila_ in completo() if not (fila_["particion"] == "prueba" and fila_["clase"] == "sorpresa")]
    assert p.verificar(filas, minimo=1) == ["La partición 'prueba' no tiene imágenes de 'sorpresa'."]


def test_detecta_clase_y_particion_desconocidas():
    filas = completo()
    filas[0]["clase"], filas[1]["particion"] = "enojo", "test"
    errores = p.verificar(filas)
    assert any("Clase desconocida 'enojo'" in error for error in errores)
    assert any("Partición desconocida 'test'" in error for error in errores)


# ---------------------------------------------------------------- escritura, resumen y CLI

def test_escribir_y_leer(tmp_path):
    ruta = tmp_path / "manifiesto.csv"
    p.escribir(completo(), ruta)
    assert p.leer(ruta) == completo()
    assert ruta.read_text().splitlines()[0] == ",".join(p.COLUMNAS)


def test_resumen():
    texto = p.resumen(completo())
    assert "| felicidad | 17 | 17 | 17 | 51 |" in texto
    assert "| **Total** | 68 | 68 | 68 | 204 |" in texto
    assert "- prueba: p03" in texto


@pytest.fixture
def rutas(monkeypatch, tmp_path):
    monkeypatch.setattr(p, "MANIFIESTO", tmp_path / "datos" / "manifiesto.csv")
    monkeypatch.setattr(p, "PARTICION_MANUAL", tmp_path / "no_existe.csv")
    personas = tmp_path / "personas.csv"  # todas las personas de los conjuntos de prueba, con consentimiento (B11)
    personas.write_text("persona,fecha_consentimiento\n" + "".join(f"p{n:02d},2026-11-24\n" for n in range(1, 31)))
    monkeypatch.setattr(p, "PERSONAS", personas)
    return tmp_path


def test_cli_escribe_y_verifica(monkeypatch, rutas, conjunto, capsys):
    monkeypatch.setattr(p, "CRUDOS", conjunto)
    assert p.main([]) == 0
    assert p.main(["--verificar"]) == 0
    salida = capsys.readouterr().out
    assert "(256 imágenes)" in salida
    assert "| **Total** |" in salida


def test_cli_falla_con_un_manifiesto_con_fuga(rutas, capsys):
    filas = completo()
    filas[0]["particion"] = "prueba"
    p.escribir(filas)
    assert p.main(["--verificar"]) == 1
    assert "Fuga: la persona 'p01'" in capsys.readouterr().err


def test_cli_falla_con_una_clase_desconocida(monkeypatch, rutas, tmp_path, capsys):
    crear(tmp_path / "crudos", "p01", "enojo", 1)
    monkeypatch.setattr(p, "CRUDOS", tmp_path / "crudos")
    assert p.main([]) == 1
    assert "enojo" in capsys.readouterr().err


# ---------------------------------------------------------------- manifiesto real (cuando exista)

@pytest.mark.skipif(not p.MANIFIESTO.is_file(), reason="Aún no hay datos/manifiesto.csv (V-01 en curso)")
def test_manifiesto_versionado_cumple_el_spec():
    assert p.verificar(p.leer()) == []


# ---------------------------------------------------------------- capturar

def test_capturar_y_particionar_usan_las_mismas_clases():
    assert capturar.CLASES == p.CLASES
    assert set(capturar.INSTRUCCIONES) == set(capturar.CLASES)


@pytest.mark.parametrize("persona", ["p01", "p123"])
def test_persona_valida(persona):
    capturar.validar_persona(persona, {persona})


@pytest.mark.parametrize("persona", ["Kenny", "p1", "p0001", "P01", "p01 "])
def test_identificador_que_no_es_anonimo_se_rechaza(persona):
    with pytest.raises(ValueError, match="inválido"):
        capturar.validar_persona(persona, {persona})


def test_persona_sin_consentimiento_se_rechaza(tmp_path):
    registro = tmp_path / "personas.csv"
    registro.write_text("persona,fecha_consentimiento\np01,2026-11-24\np02,\n")
    registradas = capturar.personas_con_consentimiento(registro)
    assert registradas == {"p01"}
    with pytest.raises(ValueError, match="consentimiento"):
        capturar.validar_persona("p02", registradas)
    assert capturar.personas_con_consentimiento(tmp_path / "no_existe.csv") == set()


def test_nombre_archivo():
    assert capturar.nombre_archivo("p01", "sorpresa", datetime(2026, 11, 24, 9, 5, 7), 3) == "p01_sorpresa_20261124090507_003.jpg"


def test_permisos_solo_con_la_casilla_marcada(tmp_path):
    """A7: una casilla en blanco, ausente o distinta de `si` cuenta como no; sin fecha no hay permisos."""
    registro = tmp_path / "personas.csv"
    registro.write_text("persona,fecha_consentimiento,publicar,video,figuras\n"
                        "p01,2026-11-24,si,no,Sí\np02,2026-11-24,,si,\np03,,si,si,si\n")
    assert capturar.permisos(registro) == {"p01": {"publicar", "figuras"}, "p02": {"video"}}
    antiguo = tmp_path / "antiguo.csv"
    antiguo.write_text("persona,fecha_consentimiento\np01,2026-11-24\n")
    assert capturar.permisos(antiguo) == {"p01": set()}
    assert capturar.permisos(tmp_path / "no_existe.csv") == {}


def test_el_registro_versionado_tiene_las_columnas_de_permisos():
    encabezado = capturar.PERSONAS.read_text(encoding="utf-8").splitlines()[0]
    assert encabezado.split(",") == ["persona", "fecha_consentimiento", *capturar.PERMISOS]


def test_registro_de_personas_sin_repetidos_y_con_consentimiento(tmp_path):
    """B11: un id repetido o una persona del manifiesto sin consentimiento registrado son errores."""
    registro = tmp_path / "personas.csv"
    registro.write_text("persona,fecha_consentimiento,publicar,video,figuras\np01,2026-11-24,si,si,si\np02,,,,\np01,2026-11-25,,,\n")
    filas = [{"persona": "p01"}, {"persona": "p02"}, {"persona": "p03"}]
    errores = p.verificar_registro(filas, registro)
    assert errores == ["La persona 'p01' está 2 veces en personas.csv.",
                       "La persona 'p02' del manifiesto no tiene consentimiento registrado en personas.csv.",
                       "La persona 'p03' del manifiesto no tiene consentimiento registrado en personas.csv."]
    registro.write_text("persona,fecha_consentimiento\np01,2026-11-24\n")
    assert p.verificar_registro([{"persona": "p01"}], registro) == []
    assert "No existe" in p.verificar_registro([], tmp_path / "no.csv")[0]
