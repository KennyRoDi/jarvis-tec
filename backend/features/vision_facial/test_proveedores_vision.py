"""Proveedores de visión (spec §1.4 y §5, Etapa 2): /emocion, /clasificar, /video y /modelos."""
import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from core import latencia
from core.errores import ApiError
from features.vision_facial import proveedores
from features.vision_facial.emociones import EMOCIONES

WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 64
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
MODELO_PRUEBA = Path(__file__).parent / "pruebas" / "modelo_prueba.onnx"  # ver pruebas/generar_modelo_prueba.py
PREPROCESO_PRUEBA = {"tamano": [8, 8], "media": [0.5, 0.5, 0.5], "desviacion": [0.5, 0.5, 0.5],
                     "interpolacion": "bilineal", "canales": "RGB", "escala": 1 / 255, "recorte_margen": 0.0}


def jpeg(color=(90, 120, 150)) -> bytes:
    salida = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(salida, format="JPEG")
    return salida.getvalue()


def clasificar(cliente, contenido=None, **datos):
    return cliente.post("/api/vision/clasificar", files={"imagen": ("a.jpg", contenido or jpeg(), "image/jpeg")}, data=datos)


def video(cliente, contenido=WEBM, tipo="video/webm", **datos):
    return cliente.post("/api/vision/video", files={"video": ("v", contenido, tipo)}, data=datos)


@pytest.fixture
def mock(monkeypatch):
    monkeypatch.setenv("PROVEEDOR_VISION", "mock")


@pytest.fixture
def disco(monkeypatch, tmp_path):
    """DIR_MODELOS vacío; `agregar(nombre, f1, onnx)` crea un modelo con el contrato de archivos (y el ONNX diminuto
    de `pruebas/`); devuelve su carpeta."""
    monkeypatch.setattr(proveedores, "DIR_MODELOS", tmp_path)

    def agregar(nombre, f1, onnx=True, preproceso=None, f1_validacion=None, advertencia=None):
        carpeta = tmp_path / nombre
        carpeta.mkdir()
        metricas = {"arquitectura": nombre.upper(), "accuracy": 0.8, "f1_macro": f1, "ms_por_imagen": 20.0, "otra": 1,
                    "validacion": {"f1_macro": f1 if f1_validacion is None else f1_validacion}}
        if advertencia:
            metricas["advertencia"] = advertencia
        (carpeta / "metricas.json").write_text(json.dumps(metricas))
        (carpeta / "clases.json").write_text(json.dumps(list(proveedores.CLASES_PROPIAS)))
        (carpeta / "preproceso.json").write_text(json.dumps(preproceso or PREPROCESO_PRUEBA))
        if onnx:
            shutil.copy(MODELO_PRUEBA, carpeta / "modelo.onnx")
        return carpeta
    return agregar


# ---------------------------------------------------------------- /emocion

def test_emocion_mock_es_el_ejemplo_del_contrato(cliente, mock):
    cuerpo = cliente.post("/api/vision/emocion", files={"imagen": ("a.jpg", jpeg(), "image/jpeg")}).json()
    assert (cuerpo["cantidad"], cuerpo["proveedor"]) == (1, "mock")
    rostro = cuerpo["rostros"][0]
    assert rostro["rectangulo"] == {"x": 120, "y": 80, "ancho": 160, "alto": 160}
    assert (rostro["emocion_dominante"], rostro["clasificado"]) == ("felicidad", True)
    assert list(rostro["puntajes"]) == list(EMOCIONES)


def test_emocion_propio_sin_modelos_es_503(cliente, monkeypatch, disco, assert_error):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    assert_error(cliente.post("/api/vision/emocion", files={"imagen": ("a.jpg", jpeg(), "image/jpeg")}),
                 503, "MODELO_NO_ENTRENADO")


def test_emocion_imagen_de_mas_de_10_mb_es_413(cliente, mock, assert_error):
    grande = b"\xff\xd8\xff" + b"\x00" * (10 * 1024 * 1024)
    assert_error(cliente.post("/api/vision/emocion", files={"imagen": ("a.jpg", grande, "image/jpeg")}),
                 413, "ARCHIVO_DEMASIADO_GRANDE")


def test_emocion_png_renombrado_a_jpeg_es_400(cliente, mock, assert_error):
    salida = io.BytesIO()
    Image.new("RGB", (8, 8)).save(salida, format="PNG")
    assert_error(cliente.post("/api/vision/emocion", files={"imagen": ("a.jpg", salida.getvalue(), "image/jpeg")}),
                 400, "SOLICITUD_INVALIDA")


# ---------------------------------------------------------------- /clasificar

def test_clasificar_mock(cliente, mock):
    latencia.reiniciar()
    cuerpo = clasificar(cliente).json()
    assert (cuerpo["modelo"], cuerpo["proveedor"]) == ("efficientnet_b0", "mock")  # mayor F1 de MODELOS_MOCK
    assert cuerpo["rostro"] == {"x": 120, "y": 80, "ancho": 160, "alto": 160}
    assert list(cuerpo["puntajes"]) == list(proveedores.CLASES_PROPIAS)
    assert sum(cuerpo["puntajes"].values()) == pytest.approx(1.0, abs=1e-3)
    assert cuerpo["confianza"] == cuerpo["puntajes"][cuerpo["clase"]] == max(cuerpo["puntajes"].values())
    assert latencia.resumen()[0]["operacion"] == "vision.clasificar"


def test_clasificar_mock_es_determinista_y_depende_de_la_imagen(cliente, mock):
    clases = {clasificar(cliente, jpeg((color, 0, 0))).json()["clase"] for color in range(0, 250, 10)}
    assert len(clases) > 1
    assert clasificar(cliente, jpeg((7, 7, 7))).json() | {"latencia_ms": 0} == \
        clasificar(cliente, jpeg((7, 7, 7))).json() | {"latencia_ms": 0}


def test_clasificar_sin_recortar_no_devuelve_rostro(cliente, mock):
    cuerpo = clasificar(cliente, modelo="mobilenet_v3", recortar_rostro="false").json()
    assert (cuerpo["modelo"], cuerpo["rostro"]) == ("mobilenet_v3", None)


def test_clasificar_modelo_inexistente_es_404(cliente, mock, assert_error):
    assert_error(clasificar(cliente, modelo="resnet"), 404, "NO_ENCONTRADO")


def test_clasificar_con_el_proveedor_de_la_etapa_1_sin_modelos_es_503(cliente, monkeypatch, disco, assert_error):
    monkeypatch.delenv("PROVEEDOR_VISION", raising=False)
    assert_error(clasificar(cliente), 503, "MODELO_NO_ENTRENADO")


def test_modelo_sin_onnx_no_esta_disponible(cliente, monkeypatch, disco, assert_error):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.9, onnx=False)
    assert_error(clasificar(cliente), 503, "MODELO_NO_ENTRENADO")
    assert_error(clasificar(cliente, modelo="mobilenet_v3"), 503, "MODELO_NO_ENTRENADO")


def test_propio_con_modelos_elige_el_de_mayor_f1(cliente, monkeypatch, disco):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("efficientnet_b0", 0.80)
    disco("mobilenet_v3", 0.85)
    disco("resnet18", 0.99, onnx=False)  # el mejor F1 pero sin descargar: no es el predeterminado
    catalogo = cliente.get("/api/vision/modelos").json()
    assert catalogo["predeterminado"] == "mobilenet_v3"
    assert [modelo["nombre"] for modelo in catalogo["modelos"]] == ["efficientnet_b0", "mobilenet_v3", "resnet18"]
    assert catalogo["modelos"][0] == {
        "nombre": "efficientnet_b0", "arquitectura": "EFFICIENTNET_B0", "disponible": True,
        "clases": list(proveedores.CLASES_PROPIAS),
        "metricas": {"accuracy": 0.8, "f1_macro": 0.80, "f1_macro_validacion": 0.80, "ms_por_imagen": 20.0},
        "advertencia": None, "motivo": None,
    }
    assert catalogo["modelos"][2]["motivo"] == "falta modelo.onnx"
    cuerpo = clasificar(cliente, recortar_rostro="false").json()
    assert (cuerpo["modelo"], cuerpo["proveedor"]) == ("mobilenet_v3", "propio")


def test_predeterminado_por_validacion_no_por_prueba(cliente, monkeypatch, disco):
    """Elegir por la prueba la usaría para seleccionar (A1): gana el mejor en validación aunque pierda en prueba."""
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("efficientnet_b0", 0.90, f1_validacion=0.70)
    disco("mobilenet_v3", 0.80, f1_validacion=0.75)
    assert cliente.get("/api/vision/modelos").json()["predeterminado"] == "mobilenet_v3"


def test_un_modelo_de_desarrollo_nunca_es_el_predeterminado(cliente, monkeypatch, disco, assert_error):
    """Un provisional de FER-2013 con mejores cifras no reemplaza en silencio al modelo propio (A1)."""
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3_fer2013_desarrollo", 0.95, advertencia="FER-2013: datos de DESARROLLO")
    disco("mobilenet_v3", 0.60)
    catalogo = cliente.get("/api/vision/modelos").json()
    assert catalogo["predeterminado"] == "mobilenet_v3"
    assert catalogo["modelos"][1]["advertencia"] == "FER-2013: datos de DESARROLLO"
    assert clasificar(cliente, recortar_rostro="false").json()["modelo"] == "mobilenet_v3"
    pedido = clasificar(cliente, recortar_rostro="false", modelo="mobilenet_v3_fer2013_desarrollo")
    assert pedido.status_code == 200 and pedido.json()["modelo"] == "mobilenet_v3_fer2013_desarrollo"


def test_solo_modelos_de_desarrollo_no_hay_predeterminado(cliente, monkeypatch, disco, assert_error):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("efficientnet_b0_fer2013_desarrollo", 0.95, advertencia="FER-2013: datos de DESARROLLO")
    assert cliente.get("/api/vision/modelos").json()["predeterminado"] is None
    respuesta = clasificar(cliente, recortar_rostro="false")
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "desarrollo" in respuesta.json()["error"]["mensaje"]
    assert clasificar(cliente, recortar_rostro="false", modelo="efficientnet_b0_fer2013_desarrollo").status_code == 200


def test_carpeta_de_desarrollo_sin_advertencia_tampoco_es_el_predeterminado(cliente, monkeypatch, disco):
    """El nombre `*_desarrollo` basta (como en `paper.py`): un `metricas.json` sin `advertencia` no lo vuelve propio."""
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3_fer2013_desarrollo", 0.95)
    disco("mobilenet_v3", 0.60)
    catalogo = cliente.get("/api/vision/modelos").json()
    assert catalogo["predeterminado"] == "mobilenet_v3"
    assert catalogo["modelos"][1]["advertencia"] == proveedores.AVISO_DESARROLLO
    assert catalogo["modelos"][0]["advertencia"] is None


def test_modelo_sin_f1_de_validacion_no_es_el_predeterminado(cliente, monkeypatch, disco, assert_error):
    """Sin `validacion.f1_macro` no hay base para elegirlo, aunque sea el único (antes contaba como 0.0)."""
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    carpeta = disco("mobilenet_v3", 0.90)
    metricas = json.loads((carpeta / "metricas.json").read_text())
    metricas["validacion"] = None
    (carpeta / "metricas.json").write_text(json.dumps(metricas))
    assert cliente.get("/api/vision/modelos").json()["predeterminado"] is None
    respuesta = clasificar(cliente, recortar_rostro="false")
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert "mobilenet_v3" in respuesta.json()["error"]["mensaje"]
    disco("efficientnet_b0", 0.50, f1_validacion=0.40)
    assert cliente.get("/api/vision/modelos").json()["predeterminado"] == "efficientnet_b0"


# ---------------------------------------------------------------- /video

def test_video_mock_cada_n(cliente, mock):
    cuerpo = video(cliente, cada_n="3").json()
    assert (cuerpo["proveedor"], cuerpo["frames_total"], cuerpo["frames_procesados"]) == ("mock", 90, 30)
    assert [cuadro["indice"] for cuadro in cuerpo["cuadros"]] == list(range(0, 90, 3))
    assert sum(cuerpo["resumen"].values()) == cuerpo["frames_procesados"]
    assert cuerpo["fps_inferencia"] >= 5


def test_video_mock_todos_los_cuadros_con_y_sin_rostro(cliente, mock):
    cuerpo = video(cliente, MP4, "video/mp4").json()
    assert cuerpo["frames_procesados"] == 90
    sin_rostro = [cuadro for cuadro in cuerpo["cuadros"] if cuadro["rostro"] is None]
    assert sin_rostro and all(cuadro["clase"] is None and cuadro["confianza"] is None for cuadro in sin_rostro)
    assert cuerpo["resumen"]["sin_rostro"] == len(sin_rostro) == 3
    assert cuerpo["cuadros"][1]["t_seg"] == pytest.approx(1 / 30, abs=1e-3)


def test_video_cada_n_menor_que_1_es_422(cliente, mock, assert_error):
    assert_error(video(cliente, cada_n="0"), 422, "VALIDACION")


def test_video_tipo_no_soportado_es_415(cliente, mock, assert_error):
    assert_error(video(cliente, b"\x00" * 64, "video/avi"), 415, "TIPO_NO_SOPORTADO")


def test_video_propio_ilegible_con_cabecera_valida_es_400(cliente, monkeypatch, disco, assert_error):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.85)
    assert_error(video(cliente), 400, "SOLICITUD_INVALIDA")
    assert_error(video(cliente, MP4, "video/mp4"), 400, "SOLICITUD_INVALIDA")


# ---------------------------------------------------------------- /modelos y selección

def test_modelos_mock_es_el_ejemplo_del_contrato(cliente, mock):
    cuerpo = cliente.get("/api/vision/modelos").json()
    assert (cuerpo["proveedor"], cuerpo["predeterminado"]) == ("mock", "efficientnet_b0")
    assert [modelo["nombre"] for modelo in cuerpo["modelos"]] == ["mobilenet_v3", "efficientnet_b0"]


def test_con_azure_gemini_clasifica_y_se_declara_propio(cliente, monkeypatch, disco):
    """Azure y Gemini no clasifican: con `azure_gemini` (el valor por defecto) clasifican los ONNX propios, y la respuesta
    y la latencia lo dicen, para no mezclarlas con las de Azure + Gemini en la tabla del paper (A2)."""
    monkeypatch.delenv("PROVEEDOR_VISION", raising=False)
    disco("mobilenet_v3", 0.8)
    latencia.reiniciar()
    assert clasificar(cliente, recortar_rostro="false").json()["proveedor"] == "propio"
    assert cliente.get("/api/vision/modelos").json()["proveedor"] == "propio"
    assert [(fila["operacion"], fila["proveedor"]) for fila in latencia.resumen()] == [("vision.clasificar", "propio")]


def test_modelos_sin_carpeta(cliente, monkeypatch, tmp_path):
    monkeypatch.delenv("PROVEEDOR_VISION", raising=False)
    monkeypatch.setattr(proveedores, "DIR_MODELOS", tmp_path / "no_existe")
    assert cliente.get("/api/vision/modelos").json() == {"proveedor": "propio", "predeterminado": None, "modelos": []}


def test_proveedor_invalido_es_500(cliente, monkeypatch, assert_error):
    monkeypatch.setenv("PROVEEDOR_VISION", "azure")
    assert_error(cliente.get("/api/vision/modelos"), 500, "ERROR_INTERNO")


def test_imagen_de_demasiados_pixeles_es_413_sin_decodificarla(cliente, monkeypatch, disco, assert_error):
    """A3: el tamaño se mira en la cabecera; una imagen en el máximo exacto pasa y con un píxel más no."""
    from features.vision_facial import rostros
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("mobilenet_v3", 0.8)
    monkeypatch.setattr(rostros, "MAXIMO_PIXELES", 64 * 64)  # jpeg() es de 64 × 64
    assert clasificar(cliente, jpeg(), recortar_rostro="false").status_code == 200
    monkeypatch.setattr(rostros, "MAXIMO_PIXELES", 64 * 64 - 1)
    assert_error(clasificar(cliente, jpeg(), recortar_rostro="false"), 413, "ARCHIVO_DEMASIADO_GRANDE")
    monkeypatch.setattr(Image.Image, "convert", lambda *a, **k: pytest.fail("decodificó la imagen"))
    with pytest.raises(ApiError) as error:
        rostros.abrir(jpeg())
    assert error.value.status == 413


def test_bomba_de_descompresion_es_413(monkeypatch):
    """Pillow lanza DecompressionBombError (no OSError) por encima de 2 × MAX_IMAGE_PIXELS: antes salía 500."""
    from features.vision_facial import rostros
    monkeypatch.setattr(rostros, "MAXIMO_PIXELES", 10**9)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ApiError) as error:
        rostros.abrir(jpeg())
    assert error.value.status == 413


@pytest.mark.parametrize("dano, motivo", [
    ("metricas_truncado", "metricas.json ilegible"),
    ("sin_preproceso", "falta preproceso.json"),
    ("preproceso_incompleto", "le falta media"),
    ("preproceso_no_soportado", "no soportados"),
    ("clases_truncado", "JSON ilegible"),
])
def test_una_carpeta_danada_no_rompe_el_catalogo(cliente, monkeypatch, disco, assert_error, dano, motivo):
    """M8: antes daba 500 en /modelos, /clasificar, /video y /emocion aunque hubiera otro modelo sano."""
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    disco("efficientnet_b0", 0.9)
    carpeta = disco("mobilenet_v3", 0.8)
    if dano == "metricas_truncado":
        (carpeta / "metricas.json").write_text('{"accuracy": 0.8,')
    elif dano == "sin_preproceso":
        (carpeta / "preproceso.json").unlink()
    elif dano == "preproceso_incompleto":
        preproceso = json.loads((carpeta / "preproceso.json").read_text())
        del preproceso["media"]
        (carpeta / "preproceso.json").write_text(json.dumps(preproceso))
    elif dano == "preproceso_no_soportado":
        preproceso = json.loads((carpeta / "preproceso.json").read_text())
        (carpeta / "preproceso.json").write_text(json.dumps({**preproceso, "canales": "BGR"}))
    else:
        (carpeta / "clases.json").write_text("[")
    catalogo = cliente.get("/api/vision/modelos")
    assert catalogo.status_code == 200
    danado = next(modelo for modelo in catalogo.json()["modelos"] if modelo["nombre"] == "mobilenet_v3")
    assert danado["disponible"] is False and motivo in danado["motivo"]
    assert catalogo.json()["predeterminado"] == "efficientnet_b0"
    assert clasificar(cliente, recortar_rostro="false").json()["modelo"] == "efficientnet_b0"
    respuesta = clasificar(cliente, recortar_rostro="false", modelo="mobilenet_v3")
    assert_error(respuesta, 503, "MODELO_NO_ENTRENADO")
    assert motivo in respuesta.json()["error"]["detalle"]["motivo"]
