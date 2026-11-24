"""Proveedor `propio` (V-05): YuNet, recorte, preprocesamiento e inferencia ONNX en /clasificar y /emocion.

La CI usa `pruebas/modelo_prueba.onnx` (logits = promedio de cada canal normalizado × PESOS + SESGO: rojo →
felicidad, verde → tristeza, azul → sorpresa, gris → neutral). Las pruebas con los modelos reales se saltan si no están.
"""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from features.vision_facial import proveedores, recorte, rostros
from features.vision_facial.emociones import EMOCIONES
from features.vision_facial.pruebas.generar_modelo_prueba import PESOS, SESGO
from features.vision_facial.test_proveedores_vision import PREPROCESO_PRUEBA, disco  # noqa: F401

MUESTRAS = Path(__file__).parent / "muestras"
ROJO, VERDE, AZUL, GRIS = (230, 20, 20), (20, 230, 20), (20, 20, 230), (128, 128, 128)


def png(imagen: Image.Image) -> bytes:
    salida = io.BytesIO()
    imagen.save(salida, format="PNG")
    return salida.getvalue()


def lienzo(fondo=GRIS, cuadros=(), tamano=(200, 100)) -> Image.Image:
    """Imagen de `fondo` con rectángulos `(x, y, ancho, alto, color)`."""
    imagen = Image.new("RGB", tamano, fondo)
    for x, y, ancho, alto, color in cuadros:
        imagen.paste(color, (x, y, x + ancho, y + alto))
    return imagen


def esperado(color) -> dict[str, float]:
    """Las probabilidades del modelo de prueba para una imagen de un solo color, calculadas a mano."""
    canales = (np.asarray(color, dtype=np.float64) / 255 - 0.5) / 0.5
    logits = canales @ PESOS.astype(np.float64) + SESGO
    exponentes = np.exp(logits - logits.max())
    return dict(zip(proveedores.CLASES_PROPIAS, exponentes / exponentes.sum()))


@pytest.fixture
def propio(monkeypatch, disco):  # noqa: F811
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    return disco("mobilenet_v3", 0.85)


@pytest.fixture
def detectados(monkeypatch):
    """Reemplaza a YuNet (que no ve rostros en lienzos de colores) por una lista fija de rectángulos."""
    def fijar(rectangulos):
        monkeypatch.setattr(rostros, "detectar", lambda imagen: [dict(rectangulo) for rectangulo in rectangulos])
    return fijar


def _archivo(contenido: bytes) -> tuple:
    tipo = "image/png" if contenido.startswith(b"\x89PNG") else "image/jpeg"
    return ("imagen", contenido, tipo)


def clasificar(cliente, contenido, **datos):
    return cliente.post("/api/vision/clasificar", files={"imagen": _archivo(contenido)}, data=datos)


def emocion(cliente, contenido):
    return cliente.post("/api/vision/emocion", files={"imagen": _archivo(contenido)})


# ---------------------------------------------------------------- rostros.py

def test_recortar_con_margen_y_sin_salirse():
    imagen = Image.new("RGB", (100, 80))
    assert rostros.recortar(imagen, {"x": 40, "y": 20, "ancho": 20, "alto": 40}, 0.15).size == (26, 52)  # 3 y 6 por lado
    assert rostros.recortar(imagen, {"x": 2, "y": 70, "ancho": 20, "alto": 10}, 0.5).size == (32, 15)
    assert rostros.recortar(imagen, {"x": 10, "y": 10, "ancho": 30, "alto": 30}, 0.0).size == (30, 30)
    assert rostros.recortar(imagen, {"x": 88, "y": 60, "ancho": 10, "alto": 16}, 0.5).size == (17, 28)  # borde derecho e inferior


def test_recortar_toma_la_region_del_rostro():
    imagen = lienzo(cuadros=[(150, 30, 20, 20, ROJO)])
    recorte = rostros.recortar(imagen, {"x": 150, "y": 30, "ancho": 20, "alto": 20}, 0.0)
    assert recorte.getcolors() == [(400, ROJO)]


def test_rectangulo_de_yunet_se_recorta_a_la_imagen():
    assert rostros._rectangulo([-5.4, 10.6, 30.0, 20.0], 100, 100) == {"x": 0, "y": 11, "ancho": 25, "alto": 20}
    assert rostros._rectangulo([90.0, 95.0, 30.0, 30.0], 100, 100) == {"x": 90, "y": 95, "ancho": 10, "alto": 5}
    assert rostros._rectangulo([120.0, 10.0, 30.0, 30.0], 100, 100) is None


def test_detectar_ordena_de_izquierda_a_derecha_y_descarta_vacios(monkeypatch):
    class Falso:
        def setInputSize(self, tamano):
            self.tamano = tamano

        def detect(self, imagen):
            assert imagen.shape == (60, 200, 3) and self.tamano == (200, 60)
            filas = np.array([[150, 1, 20, 20], [10, 30, 30, 30], [300, 5, 10, 10], [60, 5, 25, 25]], dtype=np.float32)
            return 1, np.hstack([filas, np.zeros((4, 11), dtype=np.float32)])

    monkeypatch.setattr(recorte, "_yunet", Falso)
    assert [rostro["x"] for rostro in rostros.detectar(Image.new("RGB", (200, 60)))] == [10, 60, 150]


def test_detectar_envia_bgr_a_yunet(monkeypatch):
    class Falso:
        def setInputSize(self, tamano):
            pass

        def detect(self, imagen):
            assert tuple(imagen[0, 0]) == (3, 2, 1)
            return 1, None

    monkeypatch.setattr(recorte, "_yunet", Falso)
    assert rostros.detectar(Image.new("RGB", (4, 4), (1, 2, 3))) == []


def test_mas_grande_por_area_y_el_primero_en_un_empate():
    rectangulos = [{"x": 0, "y": 0, "ancho": 35, "alto": 10}, {"x": 50, "y": 0, "ancho": 30, "alto": 30},
                   {"x": 90, "y": 0, "ancho": 30, "alto": 30}]
    assert rostros.mas_grande(rectangulos)["x"] == 50


def test_preprocesar_normaliza_en_rgb_y_tamano_alto_ancho():
    config = {**PREPROCESO_PRUEBA, "tamano": [4, 6], "media": [0.1, 0.2, 0.3], "desviacion": [0.5, 0.25, 0.125]}
    lote = rostros.preprocesar([Image.new("RGB", (30, 10), (255, 51, 0)), Image.new("RGB", (5, 5), (0, 0, 0))], config)
    assert lote.dtype == np.float32 and lote.shape == (2, 3, 4, 6)
    np.testing.assert_allclose(lote[0, :, 0, 0], [(1 - 0.1) / 0.5, (0.2 - 0.2) / 0.25, (0 - 0.3) / 0.125], atol=1e-6)
    np.testing.assert_allclose(lote[1, :, 0, 0], [-0.2, -0.8, -2.4], atol=1e-6)


def test_preprocesar_redimensiona_con_bilineal_de_pillow():
    """Como `T.Resize` de torchvision sobre una imagen PIL (la transformación de evaluación del entrenamiento)."""
    degradado = Image.fromarray(np.tile(np.arange(0, 250, 5, dtype=np.uint8), (40, 1))).convert("RGB")
    lote = rostros.preprocesar([degradado], {**PREPROCESO_PRUEBA, "tamano": [7, 9]})
    referencia = np.asarray(degradado.resize((9, 7), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    np.testing.assert_allclose(lote[0], (referencia.transpose(2, 0, 1) - 0.5) / 0.5, atol=1e-6)


def test_softmax_estable_con_logits_grandes():
    np.testing.assert_allclose(proveedores.softmax(np.array([[1000.0, 0.0], [0.0, 0.0]])), [[1.0, 0.0], [0.5, 0.5]])


def test_preproceso_no_soportado_falla_aunque_no_haya_rostro(cliente, monkeypatch, disco, assert_error):  # noqa: F811
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.85, preproceso={**PREPROCESO_PRUEBA, "canales": "BGR"})
    # M8: el modelo queda no disponible en el catálogo (no hay predeterminado) y pedido por nombre responde 503
    assert_error(clasificar(cliente, (MUESTRAS / "sin_rostro.jpg").read_bytes()), 503, "MODELO_NO_ENTRENADO")
    respuesta = clasificar(cliente, (MUESTRAS / "sin_rostro.jpg").read_bytes(), modelo="mobilenet_v3")
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "no soportados" in respuesta.json()["error"]["detalle"]["motivo"]


def test_preprocesar_convierte_a_rgb():
    lote = rostros.preprocesar([Image.new("L", (8, 8), 255)], PREPROCESO_PRUEBA)
    assert lote.shape == (1, 3, 8, 8) and np.allclose(lote, 1.0)


@pytest.mark.parametrize("cambio", [{"canales": "BGR"}, {"interpolacion": "bicubica"}])
def test_preproceso_no_soportado_no_esta_disponible(cliente, monkeypatch, disco, assert_error, cambio):  # noqa: F811
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.85, preproceso={**PREPROCESO_PRUEBA, **cambio})
    respuesta = clasificar(cliente, png(lienzo()), recortar_rostro="false", modelo="mobilenet_v3")
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "no soportados" in respuesta.json()["error"]["detalle"]["motivo"]


def test_clasificador_valida_el_preproceso_aunque_no_pase_por_el_catalogo(monkeypatch, disco):  # noqa: F811
    """Defensa en profundidad: crear el clasificador directamente también rechaza un preproceso no soportado."""
    from core.errores import ApiError
    disco("mobilenet_v3", 0.85, preproceso={**PREPROCESO_PRUEBA, "canales": "BGR"})
    with pytest.raises(ApiError):
        proveedores.ClasificadorPropio({"nombre": "mobilenet_v3", "clases": list(proveedores.CLASES_PROPIAS)})



# ---------------------------------------------------------------- vistas (TTA)

def test_vistas_por_defecto_solo_la_original():
    lote = np.arange(2 * 3 * 2 * 3, dtype=np.float32).reshape(2, 3, 2, 3)
    np.testing.assert_array_equal(rostros.vistas(lote, PREPROCESO_PRUEBA), lote)


def test_vistas_con_espejo_concatena_la_original_y_la_reflejada_en_el_ancho():
    lote = np.arange(2 * 3 * 2 * 3, dtype=np.float32).reshape(2, 3, 2, 3)
    salida = rostros.vistas(lote, {**PREPROCESO_PRUEBA, "tta": ["original", "espejo"]})
    assert salida.shape == (4, 3, 2, 3) and salida.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(salida[:2], lote)
    np.testing.assert_array_equal(salida[2:], lote[:, :, :, ::-1])  # el ancho, no el alto ni los canales


@pytest.mark.parametrize("tta", [[], ["rotada"], ["original", "original"], "espejo", None])
def test_tta_no_soportada_es_error(tta):
    from core.errores import ApiError
    with pytest.raises(ApiError):
        rostros.validar_preproceso({**PREPROCESO_PRUEBA, "tta": tta})


def test_puntajes_promedian_las_probabilidades_de_la_imagen_y_su_espejo(monkeypatch, disco):  # noqa: F811
    """Un modelo falso cuyos logits dependen del píxel izquierdo: la vista espejo cambia la predicción y el resultado es
    el promedio de las dos probabilidades (no de los logits), una fila por imagen."""
    disco("mobilenet_v3", 0.85, preproceso={**PREPROCESO_PRUEBA, "tamano": [2, 2], "tta": ["original", "espejo"]})

    class Sesion:
        def get_inputs(self):
            return [type("Entrada", (), {"name": "entrada"})()]

        def run(self, _salidas, entradas):
            izquierda = entradas["entrada"][:, 0, 0, 0]
            return [np.stack([izquierda * 4, -izquierda * 4, np.zeros_like(izquierda), np.zeros_like(izquierda)], 1)]

    monkeypatch.setattr(proveedores, "_sesion", lambda ruta: Sesion())
    clasificador = proveedores.ClasificadorPropio({"nombre": "mobilenet_v3", "clases": list(proveedores.CLASES_PROPIAS)})
    imagen = Image.new("RGB", (2, 2), (0, 0, 0))
    imagen.putpixel((0, 0), (255, 0, 0))
    imagen.putpixel((0, 1), (255, 0, 0))
    puntajes = clasificador.puntajes([imagen, Image.new("RGB", (2, 2), (255, 0, 0))])
    vista = proveedores.softmax(np.array([[4.0, -4.0, 0.0, 0.0], [-4.0, 4.0, 0.0, 0.0]]))
    assert list(puntajes[0].values()) == pytest.approx(vista.mean(axis=0).tolist(), abs=1e-6)
    assert list(puntajes[1].values()) == pytest.approx(vista[0].tolist(), abs=1e-6)  # roja entera: el espejo no cambia


def test_yunet_real_encuentra_el_rostro_de_la_muestra():
    imagen = rostros.abrir((MUESTRAS / "rostro.jpg").read_bytes())
    [rostro] = rostros.detectar(imagen)
    centro = (rostro["x"] + rostro["ancho"] / 2, rostro["y"] + rostro["alto"] / 2)
    assert 230 < centro[0] < 300 and 190 < centro[1] < 260 and 140 < rostro["ancho"] < 220
    assert rostros.detectar(rostros.abrir((MUESTRAS / "sin_rostro.jpg").read_bytes())) == []


# ---------------------------------------------------------------- /clasificar con el proveedor propio

@pytest.mark.parametrize("color, clase", [(ROJO, "felicidad"), (VERDE, "tristeza"), (AZUL, "sorpresa"),
                                          (GRIS, "neutral"), ((200, 100, 50), "felicidad")])
def test_clasificar_sin_recortar_da_las_probabilidades_del_modelo(cliente, propio, color, clase):
    cuerpo = clasificar(cliente, png(lienzo(color)), recortar_rostro="false").json()
    assert (cuerpo["proveedor"], cuerpo["modelo"], cuerpo["rostro"], cuerpo["clase"]) == ("propio", "mobilenet_v3", None, clase)
    assert list(cuerpo["puntajes"]) == list(proveedores.CLASES_PROPIAS)
    assert cuerpo["puntajes"] == pytest.approx(esperado(color), abs=1e-5)
    assert sum(cuerpo["puntajes"].values()) == pytest.approx(1.0, abs=1e-9)
    assert cuerpo["confianza"] == cuerpo["puntajes"][clase] and cuerpo["latencia_ms"] >= 0


def test_clasificar_recorta_el_rostro_mas_grande(cliente, propio, detectados):
    imagen = lienzo(cuadros=[(10, 10, 20, 20, ROJO), (120, 10, 60, 60, AZUL)])
    detectados([{"x": 10, "y": 10, "ancho": 20, "alto": 20}, {"x": 120, "y": 10, "ancho": 60, "alto": 60}])
    cuerpo = clasificar(cliente, png(imagen)).json()
    assert cuerpo["rostro"] == {"x": 120, "y": 10, "ancho": 60, "alto": 60}
    assert cuerpo["puntajes"] == pytest.approx(esperado(AZUL), abs=1e-5)
    sin_recorte = clasificar(cliente, png(imagen), recortar_rostro="false").json()  # casi todo gris
    assert sin_recorte["rostro"] is None and sin_recorte["puntajes"]["sorpresa"] < cuerpo["puntajes"]["sorpresa"] - 0.5


def test_clasificar_usa_el_margen_de_preproceso(cliente, monkeypatch, disco, detectados):  # noqa: F811
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.85, preproceso={**PREPROCESO_PRUEBA, "recorte_margen": 0.5})
    detectados([{"x": 60, "y": 30, "ancho": 40, "alto": 40}])
    cuerpo = clasificar(cliente, png(lienzo(VERDE, [(60, 30, 40, 40, ROJO)]))).json()
    # con margen 0.5 entra un anillo verde de 20 px: 1600 px rojos y 4800 verdes
    color = tuple((1600 * np.asarray(ROJO) + 4800 * np.asarray(VERDE)) / 6400)
    assert cuerpo["puntajes"] == pytest.approx(esperado(color), abs=2e-3)


def test_clasificar_sin_rostro_devuelve_nulos(cliente, propio):
    cuerpo = clasificar(cliente, (MUESTRAS / "sin_rostro.jpg").read_bytes()).json()
    assert {clave: cuerpo[clave] for clave in ("rostro", "clase", "confianza", "puntajes")} == \
        {"rostro": None, "clase": None, "confianza": None, "puntajes": {}}


def test_clasificar_con_yunet_real(cliente, propio):
    cuerpo = clasificar(cliente, (MUESTRAS / "rostro.jpg").read_bytes()).json()
    assert cuerpo["rostro"] is not None and cuerpo["clase"] in proveedores.CLASES_PROPIAS


def test_imagen_ilegible_con_cabecera_valida_es_400(cliente, propio, assert_error):
    assert_error(clasificar(cliente, b"\xff\xd8\xff" + b"\x00" * 64), 400, "SOLICITUD_INVALIDA")


def test_onnx_danado_es_500(cliente, propio, assert_error):
    (propio / "modelo.onnx").write_bytes(b"no es onnx")
    assert_error(clasificar(cliente, png(lienzo()), recortar_rostro="false"), 500, "ERROR_INTERNO")


def test_clases_que_no_coinciden_con_la_salida_es_500(cliente, propio, assert_error):
    (propio / "clases.json").write_text(json.dumps(["felicidad", "tristeza", "neutral"]))
    assert_error(clasificar(cliente, png(lienzo()), recortar_rostro="false"), 500, "ERROR_INTERNO")


def test_la_sesion_se_carga_una_vez_y_se_recarga_si_cambia_el_archivo(cliente, propio, monkeypatch):
    import onnxruntime
    cargas = []
    original = onnxruntime.InferenceSession
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **k: cargas.append(a) or original(*a, **k))
    for _ in range(3):
        clasificar(cliente, png(lienzo()), recortar_rostro="false")
    assert len(cargas) == 1
    ruta = propio / "modelo.onnx"
    ruta.touch()
    import os
    os.utime(ruta, ns=(ruta.stat().st_atime_ns, ruta.stat().st_mtime_ns + 10**9))
    clasificar(cliente, png(lienzo()), recortar_rostro="false")
    assert len(cargas) == 2


# ---------------------------------------------------------------- /emocion con el proveedor propio

def test_emocion_propio_clasifica_tres_rostros_de_izquierda_a_derecha(cliente, propio, detectados):
    colores = [ROJO, VERDE, AZUL, ROJO]
    rectangulos = [{"x": 5 + 48 * indice, "y": 30, "ancho": 40, "alto": 40} for indice in range(4)]
    detectados(rectangulos)
    imagen = lienzo(cuadros=[(r["x"], r["y"], r["ancho"], r["alto"], color) for r, color in zip(rectangulos, colores)])
    cuerpo = emocion(cliente, png(imagen)).json()
    assert (cuerpo["cantidad"], cuerpo["proveedor"]) == (4, "propio")
    assert [rostro["rectangulo"] for rostro in cuerpo["rostros"]] == rectangulos
    assert [rostro["emocion_dominante"] for rostro in cuerpo["rostros"]] == ["felicidad", "tristeza", "sorpresa", "neutral"]
    assert [rostro["clasificado"] for rostro in cuerpo["rostros"]] == [True, True, True, False]
    for rostro, color in zip(cuerpo["rostros"][:3], colores):
        assert list(rostro["puntajes"]) == list(EMOCIONES)
        assert {clave: rostro["puntajes"][clave] for clave in ("enojo", "miedo", "desprecio", "disgusto")} == \
            dict.fromkeys(("enojo", "miedo", "desprecio", "disgusto"), 0.0)
        assert {clave: rostro["puntajes"][clave] for clave in proveedores.CLASES_PROPIAS} == \
            pytest.approx(esperado(color), abs=1e-4)
    assert cuerpo["rostros"][3]["puntajes"] == {emocion: float(emocion == "neutral") for emocion in EMOCIONES}


def test_emocion_propio_sin_rostros(cliente, propio):
    cuerpo = emocion(cliente, (MUESTRAS / "sin_rostro.jpg").read_bytes()).json()
    assert (cuerpo["cantidad"], cuerpo["rostros"]) == (0, [])


def test_emocion_propio_con_yunet_real(cliente, propio):
    cuerpo = emocion(cliente, (MUESTRAS / "rostro.jpg").read_bytes()).json()
    assert cuerpo["cantidad"] == 1 and cuerpo["rostros"][0]["clasificado"] is True


# ---------------------------------------------------------------- modelos reales (si están descargados)

REALES = sorted(carpeta.name for carpeta in proveedores.DIR_MODELOS.glob("*") if (carpeta / "modelo.onnx").is_file()) \
    if proveedores.DIR_MODELOS.is_dir() else []


@pytest.mark.skipif(not REALES, reason="sin modelos propios descargados en modelos/")
@pytest.mark.parametrize("nombre", REALES)
def test_modelo_real_responde_con_el_contrato(cliente, monkeypatch, nombre):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    cuerpo = clasificar(cliente, (MUESTRAS / "rostro.jpg").read_bytes(), modelo=nombre).json()
    clases = json.loads((proveedores.DIR_MODELOS / nombre / "clases.json").read_text())
    assert cuerpo["modelo"] == nombre and list(cuerpo["puntajes"]) == clases
    assert sum(cuerpo["puntajes"].values()) == pytest.approx(1.0, abs=1e-6)
