"""paper.py (A-09): las tablas versionadas coinciden con los resultados, el redondeo y los huecos pendientes."""
import paper


def test_lo_versionado_coincide_con_lo_generado():
    """Si cambia un resultado y no se regenera el paper, falla (las cifras nunca se escriben a mano)."""
    for nombre, contenido in paper.generar(*paper.leer_todo()).items():
        assert (paper.DESTINO / nombre).read_text(encoding="utf-8") == contenido, f"regenerar: python entrenamiento_voz/paper.py ({nombre})"


def test_redondeo_a_la_mitad_hacia_arriba():
    assert [paper.num(0.2105), paper.num(0.0315), paper.num(0.94, 2), paper.num(315.4674, 1)] == ["0.211", "0.032", "0.94", "315.5"]
    assert paper.num(None) == paper.PENDIENTE


def test_sin_resultados_todo_sale_pendiente(tmp_path):
    datos, resultados, latencia = paper.leer_todo(tmp_path, tmp_path / "no_existe.json")
    assert (datos, latencia) == (None, None)
    archivos = paper.generar(datos, resultados, latencia)
    for contenido in archivos.values():
        assert paper.PENDIENTE in contenido
    assert "0." not in archivos["voz_cifras.tex"]


def test_cifras_principales():
    cifras = paper.generar(*paper.leer_todo())["voz_cifras.tex"]
    for macro, valor in (("VozAudios", "100"), ("VozAudiosValidacion", "20"), ("VozCerA", "0.141"), ("VozCerB", "0.045"),
                         ("VozWerB", "0.211"), ("VozIntencionB", "0.95"), ("VozCerBPublicada", "0.094")):
        assert f"\\newcommand{{\\{macro}}}{{{valor}}}" in cifras
    assert paper.PENDIENTE not in cifras


def test_la_latencia_dice_si_cumple_el_limite():
    medicion = {"mediciones": [{"operacion": "voz.transcribir", "entrada": "audio de 5 s", "mediana_ms": 4000.0, "p95_ms": 5000.0},
                               {"operacion": "voz.transcribir", "entrada": "audio de 15 s", "mediana_ms": 100.0, "p95_ms": 4999.9}]}
    tabla = paper.tabla_latencia(medicion)
    assert "5 s & 4.00 & 5.00 & no" in tabla
    assert "15 s & 0.10 & 5.00 & s\\'i" in tabla
