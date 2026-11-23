"""El notebook de Colab de V-02 (notebook.ipynb) es válido, autocontenido, está ejecutado y usa los mismos
hiperparámetros que train.py. No necesita torch: lee train.py y modelos.py con ast."""
import ast
import re
from pathlib import Path

import nbformat
import pytest

import datos
import particionar

CARPETA = Path(__file__).resolve().parent
NOTEBOOK = CARPETA / "notebook.ipynb"
SECCIONES = ("Análisis del Problema", "### Librerías", "Entendimiento de los Datos", "Exploración", "Ajuste del Modelo",
             "Conclusiones")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐⬆✅❌️]")
DEL_REPOSITORIO = {"datos", "modelos", "train", "particionar", "capturar", "core", "features", "main"}

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="Falta generar notebook.ipynb (herramientas/notebooks/vision_v02.py)")


@pytest.fixture(scope="module")
def nb():
    return nbformat.read(NOTEBOOK, as_version=4)


@pytest.fixture(scope="module")
def codigo(nb) -> str:
    return "\n".join(celda.source for celda in nb.cells if celda.cell_type == "code")


def sin_magias(fuente: str) -> str:
    return "\n".join(linea[:len(linea) - len(linea.lstrip())] + "pass" if linea.lstrip().startswith(("%", "!")) else linea
                     for linea in fuente.splitlines())


def asignaciones(fuente: str) -> dict:
    """Valores literales asignados en el código (`A = 1`, `A, B = 1, 2`), incluidos los de una clase."""
    valores = {}
    for nodo in ast.walk(ast.parse(fuente)):
        objetivos = nodo.targets if isinstance(nodo, ast.Assign) else [nodo.target] if isinstance(nodo, ast.AnnAssign) else []
        if not objetivos or nodo.value is None:
            continue
        for objetivo in objetivos:
            try:
                valor = ast.literal_eval(nodo.value)
            except ValueError:
                continue
            if isinstance(objetivo, ast.Name):
                valores[objetivo.id] = valor
            elif isinstance(objetivo, ast.Tuple) and isinstance(valor, tuple) and len(objetivo.elts) == len(valor):
                valores |= {elemento.id: v for elemento, v in zip(objetivo.elts, valor) if isinstance(elemento, ast.Name)}
    return valores


def test_valido_con_las_secciones_de_la_plantilla(nb):
    nbformat.validate(nb)
    texto = "\n".join(celda.source for celda in nb.cells if celda.cell_type == "markdown")
    for seccion in SECCIONES:
        assert seccion in texto, f"falta la sección '{seccion}'"
    assert "IC-6200" in texto and "Efren Jimenez Delgado" in texto


def test_sin_emojis(nb):
    assert not any(EMOJI.search(celda.source) for celda in nb.cells)


def test_autocontenido_y_compila(nb):
    for celda in nb.cells:
        if celda.cell_type != "code":
            continue
        for nodo in ast.walk(ast.parse(sin_magias(celda.source))):
            modulos = ([alias.name for alias in nodo.names] if isinstance(nodo, ast.Import)
                       else [nodo.module] if isinstance(nodo, ast.ImportFrom) else [])
            assert not any(m and m.split(".")[0] in DEL_REPOSITORIO for m in modulos), f"importa del repositorio: {modulos}"


def test_guardado_ejecutado_y_sin_errores(nb):
    celdas = [celda for celda in nb.cells if celda.cell_type == "code"]
    assert all(celda.get("execution_count") for celda in celdas), "ejecutar herramientas/notebooks/vision_v02.py"
    assert not [salida for celda in celdas for salida in celda.outputs if salida.output_type == "error"]


def test_mismos_hiperparametros_que_train(codigo):
    config = asignaciones((CARPETA / "train.py").read_text(encoding="utf-8"))
    cuaderno = asignaciones(sin_magias(codigo))
    pares = {"TAMANO": "tamano", "LOTE": "lote", "LR_CABEZA": "lr_cabeza", "LR_AJUSTE": "lr_ajuste",
             "BLOQUES_AJUSTE": "bloques_ajuste", "PACIENCIA": "paciencia", "SEMILLA": "semilla"}
    for nombre_nb, nombre_train in pares.items():
        assert cuaderno[nombre_nb] == config[nombre_train], nombre_nb
    # Épocas completas (rama con GPU) = las de Config
    assert re.search(rf"EPOCAS_CABEZA, EPOCAS_AJUSTE = \({config['epocas_cabeza']}, {config['epocas_ajuste']}\) if EN_GPU", codigo)


def test_mismas_clases_normalizacion_y_mapeo(codigo):
    cuaderno = asignaciones(sin_magias(codigo))
    modelos_py = asignaciones((CARPETA / "modelos.py").read_text(encoding="utf-8"))
    assert tuple(cuaderno["CLASES"]) == particionar.CLASES
    assert cuaderno["MEDIA"] == modelos_py["MEDIA"] and cuaderno["DESVIACION"] == modelos_py["DESVIACION"]
    assert cuaderno["MAPEO_FER"] == datos.MAPEO_FER


def test_congela_las_batchnorm_y_verifica_la_fuga_por_persona(codigo):
    assert "_BatchNorm" in codigo and "modo_entrenamiento(modelo)" in codigo
    assert 'for clave in ("persona", "sha256")' in codigo and "Fuga: {clave}" in codigo
    # Tras descartar las fotos sin rostro se vuelve a exigir el SPEC (mínimo y todas las clases en cada partición).
    assert "errores = verificar(quedan)" in codigo and "minimo=200" in codigo


def test_datos_en_sample_data_kaggle_o_subida(codigo):
    assert "sample_data/fer2013" in codigo and 'kagglehub.dataset_download("msambare/fer2013")' in codigo
    assert "files.upload()" in codigo and "vision_propio.zip" in codigo


def test_fija_pillow_y_remite_a_train_py_para_el_paper(nb, codigo):
    """M2: Pillow de la app (el redimensionado cambia entre versiones) y la ruta para entrenar con datos propios."""
    assert 'PIL.__version__ != "13.0.0"' in codigo and "pillow==13.0.0" in codigo
    textos = "\n".join(celda.source for celda in nb.cells)
    assert "train.py --fuente propio" in textos and "exportar.py" in textos


def test_mismo_aumento_y_tta_que_train(codigo):
    """El aumento del notebook es el de `train.transformaciones` (mismas llamadas con los mismos argumentos, salvo el
    tamaño) y la predicción promedia la imagen y su espejo como `train.probabilidades`."""
    def llamadas(fuente: str, funcion: str) -> list[str]:
        arbol = next(nodo for nodo in ast.walk(ast.parse(fuente)) if isinstance(nodo, ast.FunctionDef) and nodo.name == funcion)
        rama = next(nodo for nodo in ast.walk(arbol) if isinstance(nodo, ast.If))
        return [ast.unparse(nodo).replace("tamano", "TAMANO") for nodo in ast.walk(ast.Module(body=rama.body, type_ignores=[]))
                if isinstance(nodo, ast.Call) and ast.unparse(nodo.func).startswith("T.")]
    assert llamadas(sin_magias(codigo), "transformaciones") == llamadas(
        (CARPETA / "train.py").read_text(encoding="utf-8"), "transformaciones")
    assert "torch.flip(imagenes, dims=[3])" in codigo
