"""Video con el proveedor propio (V-06): decodificación con OpenCV, cuadros, tiempos y FPS.

Los videos se generan con `cv2.VideoWriter` en `tmp_path`. Salvo en las pruebas con YuNet real, el detector se
reemplaza: un cuadro negro no tiene rostro y uno de color es un rostro que ocupa todo el cuadro.
"""
import os
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from features.vision_facial import proveedores, rostros, video
from features.vision_facial.test_propio import AZUL, MUESTRAS, REALES, ROJO, VERDE, propio  # noqa: F401
from features.vision_facial.test_proveedores_vision import disco  # noqa: F401

NEGRO = (0, 0, 0)
TIPOS = {".mp4": ("mp4v", "video/mp4"), ".webm": ("VP80", "video/webm")}


def grabar(ruta, cuadros, fps=30.0) -> bytes:
    """Video con los cuadros dados (colores RGB o imágenes PIL de 320 × 240)."""
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*TIPOS[ruta.suffix][0]), fps, (320, 240))
    for cuadro in cuadros:
        imagen = cuadro if isinstance(cuadro, Image.Image) else Image.new("RGB", (320, 240), cuadro)
        escritor.write(cv2.cvtColor(np.asarray(imagen), cv2.COLOR_RGB2BGR))
    escritor.release()
    return ruta.read_bytes()


def subir(cliente, contenido, extension=".mp4", **datos):
    return cliente.post("/api/vision/video", files={"video": ("v" + extension, contenido, TIPOS[extension][1])}, data=datos)


@pytest.fixture
def detector_por_color(monkeypatch):
    def detectar(imagen):
        if max(imagen.getpixel((160, 120))) < 60:
            return []
        return [{"x": 0, "y": 0, "ancho": imagen.width, "alto": imagen.height}]
    monkeypatch.setattr(rostros, "detectar", detectar)


SECUENCIA = [ROJO] * 10 + [NEGRO] * 5 + [AZUL] * 15


@pytest.mark.parametrize("extension", [".mp4", ".webm"])
def test_video_todos_los_cuadros(cliente, propio, detector_por_color, tmp_path, extension):
    cuerpo = subir(cliente, grabar(tmp_path / ("v" + extension), SECUENCIA), extension).json()
    assert (cuerpo["proveedor"], cuerpo["modelo"]) == ("propio", "mobilenet_v3")
    assert (cuerpo["frames_total"], cuerpo["frames_procesados"], cuerpo["fps_origen"]) == (30, 30, 30.0)
    assert [cuadro["indice"] for cuadro in cuerpo["cuadros"]] == list(range(30))
    assert [cuadro["t_seg"] for cuadro in cuerpo["cuadros"]] == pytest.approx([i / 30 for i in range(30)], abs=2e-3)
    assert [cuadro["clase"] for cuadro in cuerpo["cuadros"]] == ["felicidad"] * 10 + [None] * 5 + ["sorpresa"] * 15
    assert cuerpo["resumen"] == {"felicidad": 10, "sin_rostro": 5, "sorpresa": 15}
    sin_rostro = cuerpo["cuadros"][12]
    assert (sin_rostro["rostro"], sin_rostro["confianza"]) == (None, None)
    con_rostro = cuerpo["cuadros"][0]
    assert con_rostro["rostro"] == {"x": 0, "y": 0, "ancho": 320, "alto": 240} and con_rostro["confianza"] > 0.9
    assert cuerpo["fps_inferencia"] > 0 and cuerpo["latencia_ms_media"] > 0


def test_video_cada_n(cliente, propio, detector_por_color, tmp_path):
    cuerpo = subir(cliente, grabar(tmp_path / "v.mp4", SECUENCIA, fps=10.0), cada_n="4").json()
    assert (cuerpo["frames_total"], cuerpo["frames_procesados"], cuerpo["fps_origen"]) == (30, 8, 10.0)
    assert [cuadro["indice"] for cuadro in cuerpo["cuadros"]] == list(range(0, 30, 4))
    assert [cuadro["t_seg"] for cuadro in cuerpo["cuadros"]] == pytest.approx([i / 10 for i in range(0, 30, 4)], abs=2e-3)
    assert cuerpo["resumen"] == {"felicidad": 3, "sin_rostro": 1, "sorpresa": 4}


def test_video_un_solo_cuadro(cliente, propio, detector_por_color, tmp_path):
    cuerpo = subir(cliente, grabar(tmp_path / "v.mp4", [VERDE]), cada_n="5").json()
    assert (cuerpo["frames_total"], cuerpo["frames_procesados"], cuerpo["resumen"]) == (1, 1, {"tristeza": 1})


def test_fps_inferencia_no_cuenta_la_decodificacion(cliente, propio, monkeypatch, tmp_path):
    original = video.cuadros

    def lento(*argumentos):
        for par in original(*argumentos):
            time.sleep(0.03)  # decodificación lenta: no debe bajar fps_inferencia
            yield par

    def clasificar(self, imagen, recortar_rostro):
        time.sleep(0.005)
        return {"rostro": None, "clase": None, "confianza": None, "puntajes": {}}

    monkeypatch.setattr(video, "cuadros", lento)
    monkeypatch.setattr(proveedores.ClasificadorPropio, "_clasificar_imagen", clasificar)
    cuerpo = subir(cliente, grabar(tmp_path / "v.mp4", [NEGRO] * 12), cada_n="2").json()
    assert cuerpo["frames_procesados"] == 6 and 100 < cuerpo["fps_inferencia"] < 200  # ≈ 1 / 0.005 s; con la decodificación sería < 30
    assert 5 <= cuerpo["latencia_ms_media"] < 10
    assert cuerpo["fps_inferencia"] == pytest.approx(1000 / cuerpo["latencia_ms_media"], rel=0.02)


def test_video_con_yunet_real(cliente, propio, tmp_path):
    rostro = Image.open(MUESTRAS / "rostro.jpg").convert("RGB").resize((204, 240))
    con_rostro = Image.new("RGB", (320, 240), (128, 128, 128))
    con_rostro.paste(rostro, (58, 0))
    cuerpo = subir(cliente, grabar(tmp_path / "v.mp4", [con_rostro] * 3 + [(128, 128, 128)] * 3)).json()
    assert [cuadro["rostro"] is not None for cuadro in cuerpo["cuadros"]] == [True] * 3 + [False] * 3
    assert cuerpo["resumen"]["sin_rostro"] == 3


@pytest.mark.skipif(not REALES, reason="sin modelos propios descargados en modelos/")
@pytest.mark.parametrize("nombre", REALES)
def test_modelo_real_supera_5_fps_en_video(cliente, monkeypatch, tmp_path, nombre):
    monkeypatch.setenv("PROVEEDOR_VISION", "propio")
    rostro = Image.open(MUESTRAS / "rostro.jpg").convert("RGB").resize((204, 240))
    cuadro = Image.new("RGB", (320, 240))
    cuadro.paste(rostro, (58, 0))
    cuerpo = subir(cliente, grabar(tmp_path / "v.mp4", [cuadro] * 15), modelo=nombre).json()
    assert cuerpo["frames_procesados"] == 15 and cuerpo["fps_inferencia"] >= 5


# ---------------------------------------------------------------- video.py

def test_fps_origen_declarado_o_de_las_marcas():
    assert video.Lectura(fps_declarado=25.0, marcas=[0.0, 1.0]).fps_origen == 25.0
    assert video.Lectura(fps_declarado=1000.0, marcas=[0.0, 0.5, 1.0]).fps_origen == 2.0
    assert video.Lectura(fps_declarado=0.0, marcas=[0.2, 0.3, 0.4, 0.5]).fps_origen == 10.0
    assert video.Lectura(fps_declarado=0.5, marcas=[0.0]).fps_origen == 0.0
    assert video.Lectura(fps_declarado=240.0).fps_origen == 240.0 and video.Lectura(fps_declarado=1.0).fps_origen == 1.0


def test_el_archivo_temporal_se_borra_aunque_falle(monkeypatch, tmp_path):
    import tempfile
    rutas = []
    original = tempfile.mkstemp

    def mkstemp(**opciones):  # registra la ruta; cierra el descriptor original (en Windows, abierto impide borrarlo)
        descriptor, ruta = original(**opciones)
        os.close(descriptor)
        rutas.append(ruta)
        return os.open(ruta, os.O_RDWR), ruta
    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    lista = list(video.cuadros(grabar(tmp_path / "v.mp4", [ROJO] * 2), 1, video.Lectura()))
    assert len(lista) == 2 and not os.path.exists(rutas[-1])
    with pytest.raises(Exception):
        list(video.cuadros(b"\x00" * 64, 1, video.Lectura()))
    assert len(rutas) == 2 and not os.path.exists(rutas[-1])


def test_video_que_abre_sin_cuadros_es_400(cliente, propio, monkeypatch, assert_error, tmp_path):
    class SinCuadros:  # contenedor válido sin cuadros: OpenCV lo abre pero read() no devuelve nada
        def __init__(self, ruta):
            pass

        def isOpened(self):
            return True

        def get(self, propiedad):
            return 30.0

        def read(self):
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", SinCuadros)
    assert_error(subir(cliente, grabar(tmp_path / "v.mp4", [ROJO])), 400, "SOLICITUD_INVALIDA")


def test_cuadros_en_rgb(tmp_path):
    [(indice, imagen)] = list(video.cuadros(grabar(tmp_path / "v.mp4", [(220, 30, 30)]), 1, video.Lectura()))
    rojo, verde, azul = imagen.getpixel((160, 120))
    assert indice == 0 and rojo > 180 and verde < 70 and azul < 70


# ---------------------------------------------------------------- medir_video.py (latencia.json)

@pytest.mark.parametrize("extension", [".mp4", ".webm"])
def test_medir_video_escribe_latencia_json(monkeypatch, disco, detector_por_color, tmp_path, capsys, extension):  # noqa: F811
    import json

    from features.vision_facial import medir_video
    monkeypatch.setenv("PROVEEDOR_VISION", "mock")
    disco("mobilenet_v3", 0.85)
    disco("efficientnet_b0", 0.80)
    ruta = tmp_path / ("demo" + extension)
    grabar(ruta, SECUENCIA, fps=15.0)
    salida = tmp_path / "latencia.json"
    assert medir_video.main([str(ruta), "--salida", str(salida), "--repeticiones", "2", "--cada-n-camara", "3"]) == 0
    assert os.environ["PROVEEDOR_VISION"] == "mock"  # se restaura
    resultado = json.loads(salida.read_text())
    assert resultado["video"]["archivo"] == ruta.name and resultado["video"]["frames_total"] == 30
    assert resultado["video"]["fps_origen"] == 15.0 and resultado["video"]["duracion_seg"] == 2.0
    assert set(resultado["equipo"]) >= {"sistema", "procesador", "nucleos", "onnxruntime", "opencv"}
    assert sorted(resultado["modelos"]) == ["efficientnet_b0", "mobilenet_v3"]
    for modelo in resultado["modelos"].values():
        assert len(modelo["fps_inferencia"]["corridas"]) == 2 and modelo["frames_procesados"] == 30
        assert modelo["camara"]["n"] == 10 and modelo["cumple_5_fps"] is True
        assert modelo["clasificacion"]["n"] == medir_video.REPETICIONES_CLASIFICACION
        assert 0 <= modelo["clasificacion"]["mediana_ms"] <= modelo["clasificacion"]["p95_ms"]
        assert modelo["resumen"] == {"felicidad": 10, "sin_rostro": 5, "sorpresa": 15}
    assert "cumple: True" in capsys.readouterr().out


def test_medir_video_sin_modelos(monkeypatch, disco, tmp_path):  # noqa: F811
    from features.vision_facial import medir_video
    monkeypatch.delenv("PROVEEDOR_VISION", raising=False)
    with pytest.raises(SystemExit, match="No hay modelos"):
        medir_video.medir(tmp_path / "v.mp4" if grabar(tmp_path / "v.mp4", [ROJO]) else None)
    assert "PROVEEDOR_VISION" not in os.environ


@pytest.mark.parametrize("fps_video, ms_camara, cumple", [([5.0, 9.0], 200.0, True), ([4.9, 30.0], 50.0, False),
                                                         ([30.0, 30.0], 201.0, False)])
def test_cumple_5_fps_exige_la_peor_corrida_y_la_camara(monkeypatch, fps_video, ms_camara, cumple):
    from features.vision_facial import medir_video
    corridas = iter([{"fps_inferencia": fps, "latencia_ms_media": 10.0, "frames_procesados": 1, "resumen": {}}
                     for fps in fps_video])
    monkeypatch.setattr(medir_video, "subir_video", lambda *a: next(corridas))
    monkeypatch.setattr(medir_video, "jpegs", lambda *a: [b"a", b"b"])

    class Cliente:
        def post(self, *a, **k):
            class Respuesta:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"latencia_ms": ms_camara}
            return Respuesta()

    resultado = medir_video.medir_modelo(Cliente(), "m", b"", len(fps_video), 1)
    assert resultado["cumple_5_fps"] is cumple and resultado["fps_inferencia"]["minimo"] == min(fps_video)
    assert resultado["camara"]["fps_camara"] == round(1000 / ms_camara, 1)


def test_video_de_mas_cuadros_que_el_maximo_es_413(cliente, propio, detector_por_color, monkeypatch, assert_error, tmp_path):
    """A6: el trabajo de un pedido tiene tope; con el máximo exacto pasa y con uno más no."""
    monkeypatch.setattr(video, "MAXIMO_CUADROS", 4)
    contenido = grabar(tmp_path / "v.mp4", [ROJO] * 4)
    assert subir(cliente, contenido).status_code == 200
    assert_error(subir(cliente, grabar(tmp_path / "w.mp4", [ROJO] * 5)), 413, "ARCHIVO_DEMASIADO_GRANDE")


def test_video_de_mas_resolucion_que_el_maximo_es_413(cliente, propio, detector_por_color, monkeypatch, assert_error, tmp_path):
    monkeypatch.setattr(video, "MAXIMO_PIXELES_CUADRO", 320 * 240)
    assert subir(cliente, grabar(tmp_path / "u.mp4", [ROJO] * 2)).status_code == 200
    monkeypatch.setattr(video, "MAXIMO_PIXELES_CUADRO", 320 * 240 - 1)
    respuesta = subir(cliente, grabar(tmp_path / "v.mp4", [ROJO] * 2))
    assert_error(respuesta, 413, "ARCHIVO_DEMASIADO_GRANDE")
    assert "resolución" in respuesta.json()["error"]["mensaje"]
