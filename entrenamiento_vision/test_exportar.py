"""Pruebas de V-03 (exportar.py) con un MobileNetV3 sin preentrenar. Necesitan torch y onnxruntime: se omiten en la CI
de la app (`venv-vision/bin/python -m pytest -q entrenamiento_vision`)."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import datos  # noqa: E402
import exportar  # noqa: E402
import modelos  # noqa: E402
import train  # noqa: E402

TAMANO = 64  # pequeño para que la exportación sea rápida; el contrato no depende del tamaño


def resumen_falso(fuente: str = "propio") -> dict:
    """Lo mínimo de `metricas.json` de `train.py` que lee `exportar`."""
    prueba = {"accuracy": 0.75, "f1_macro": 0.7, "matriz_confusion": [[1, 0, 0, 0]] * 4, "orden_clases": list(datos.CLASES),
              "por_clase": {clase: {"precision": 0.7, "recall": 0.7, "f1": 0.7, "soporte": 1} for clase in datos.CLASES}}
    resumen = {"fuente": fuente, "arquitectura": "MobileNetV3-Large", "prueba": prueba, "validacion": {"f1_macro": 0.6},
               "imagenes": {"entrenamiento": 8, "validacion": 4, "prueba": 4},
               "config": {"arquitectura": "mobilenet_v3", "tamano": TAMANO, "semilla": 42}}
    if fuente == "fer2013":
        resumen["advertencia"] = train.ADVERTENCIA_FER
    else:
        # la huella de los datos de esta máquina si los hay (si no, `exportar` rechazaría el modelo por datos cambiados)
        resumen["manifiesto_sha256"] = train.huella_datos() or "abc123abc123"
    return resumen


def origen(carpeta: Path, resumen: dict) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.save(modelos.construir("mobilenet_v3", len(datos.CLASES), preentrenado=False).state_dict(), carpeta / "modelo.pt")
    (carpeta / "metricas.json").write_text(json.dumps(resumen), encoding="utf-8")
    return carpeta


@pytest.fixture(scope="module")
def exportado(tmp_path_factory) -> Path:
    raiz = tmp_path_factory.mktemp("exportar")
    destino = raiz / "modelos" / "mobilenet_v3"
    exportar.exportar(origen(raiz / "origen", resumen_falso()), destino)
    return destino


def leer(carpeta: Path, nombre: str):
    return json.loads((carpeta / nombre).read_text(encoding="utf-8"))


def test_contrato_de_archivos(exportado):
    assert {ruta.name for ruta in exportado.iterdir()} == {"modelo.onnx", "clases.json", "preproceso.json", "metricas.json"}
    assert leer(exportado, "clases.json") == ["felicidad", "tristeza", "sorpresa", "neutral"]


def test_onnx_igual_a_pytorch_con_lote_dinamico(exportado):
    modelo, _ = exportar.cargar(exportado.parent.parent / "origen")
    entrada = torch.randn(3, 3, TAMANO, TAMANO, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        esperado = modelo(entrada).numpy()
    obtenido = exportar.sesion(exportado / "modelo.onnx").run(None, {"entrada": entrada.numpy()})[0]
    assert obtenido.shape == (3, 4)
    np.testing.assert_allclose(obtenido, esperado, atol=1e-4, rtol=0)


def test_preproceso_reproduce_la_transformacion_de_evaluacion(exportado, tmp_path):
    """Aplicar `preproceso.json` a mano (como hará V-05) da el mismo tensor que `train.transformaciones`."""
    config = leer(exportado, "preproceso.json")
    assert config["tamano"] == [TAMANO, TAMANO]
    assert config["media"] == [0.485, 0.456, 0.406] and config["desviacion"] == [0.229, 0.224, 0.225]
    assert config["canales"] == "RGB" and config["interpolacion"] == "bilineal" and config["recorte_margen"] == 0.15
    assert config["tta"] == ["original"]  # resumen sin `tta`: entrenado antes de la TTA, se predice sin ella
    pixeles = np.random.default_rng(1).integers(0, 256, (90, 70, 3)).astype("uint8")
    imagen = Image.fromarray(pixeles)
    esperado = train.transformaciones(TAMANO, entrenamiento=False)(imagen).numpy()
    redimensionada = np.asarray(imagen.resize(tuple(config["tamano"]), Image.BILINEAR), dtype=np.float32) * config["escala"]
    manual = ((redimensionada - config["media"]) / config["desviacion"]).transpose(2, 0, 1)
    np.testing.assert_allclose(manual, esperado, atol=1e-5)


def test_entrenamiento_y_app_dan_el_mismo_tensor_del_recorte(tmp_path, monkeypatch):
    """Cadena completa (C1): la transformación de evaluación de `train.py` sobre el PNG que guarda `recortar.py` es lo
    mismo que `rostros.preprocesar` de la app, con el `preproceso.json` de `exportar.py`, sobre el recorte de la foto.
    venv-vision no tiene FastAPI: `core.errores` (solo define el error que lanza la app) se sustituye si falta."""
    import importlib.util
    import sys
    import types

    pytest.importorskip("cv2")
    import recortar
    backend = Path(__file__).resolve().parents[1] / "backend"
    if importlib.util.find_spec("fastapi") is None:
        errores = types.ModuleType("core.errores")
        errores.ApiError = type("ApiError", (Exception,), {})
        monkeypatch.setitem(sys.modules, "core", types.ModuleType("core"))
        monkeypatch.setitem(sys.modules, "core.errores", errores)
    monkeypatch.syspath_prepend(str(backend))
    from features.vision_facial import rostros
    original = (backend / "features" / "vision_facial" / "muestras" / "rostro.jpg").read_bytes()
    imagen = rostros.abrir(original)
    config = exportar.preproceso(224)
    de_la_app = rostros.preprocesar([rostros.recortar(imagen, rostros.mas_grande(rostros.detectar(imagen)),
                                                      config["recorte_margen"])], config)[0]
    (tmp_path / "crudos" / "p01" / "felicidad").mkdir(parents=True)
    (tmp_path / "crudos" / "p01" / "felicidad" / "0.jpg").write_bytes(original)
    registro = recortar.recortar_todo([{"ruta": "p01/felicidad/0.jpg", "sha256": "0"}], tmp_path / "crudos",
                                      tmp_path / "recortes", recortar.recorte_app())
    del_entrenamiento = train.transformaciones(224, entrenamiento=False)(
        datos.abrir(tmp_path / "recortes" / registro[0]["recorte"])).numpy()
    assert de_la_app.shape == del_entrenamiento.shape == (3, 224, 224)
    np.testing.assert_allclose(del_entrenamiento, de_la_app, atol=1e-5, rtol=0)


def test_con_tta_la_app_promedia_la_imagen_y_su_espejo_como_el_entrenamiento(tmp_path):
    """`preproceso.json` pide las dos vistas y ONNX sobre `[lote, lote reflejado]` (lo que arma `rostros.vistas`),
    promediando las probabilidades, da lo mismo que `train.probabilidades` con `tta`."""
    resumen = resumen_falso()
    resumen["config"]["tta"] = True
    resumen["robustez"] = {"consistencia_todas": 0.9}
    destino = tmp_path / "modelos" / "mobilenet_v3"
    salida = exportar.exportar(origen(tmp_path / "origen", resumen), destino)
    assert leer(destino, "preproceso.json")["tta"] == ["original", "espejo"]
    assert salida["robustez"] == {"consistencia_todas": 0.9}
    modelo, _ = exportar.cargar(tmp_path / "origen")
    entrada = torch.randn(3, 3, TAMANO, TAMANO, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        esperado = train.probabilidades(modelo, entrada, tta=True).numpy()
    lote = entrada.numpy()
    logits = exportar.sesion(destino / "modelo.onnx").run(None, {"entrada": np.ascontiguousarray(
        np.concatenate([lote, lote[..., ::-1]]))})[0]
    exponentes = np.exp(logits - logits.max(axis=1, keepdims=True))
    obtenido = (exponentes / exponentes.sum(axis=1, keepdims=True)).reshape(2, 3, -1).mean(axis=0)
    np.testing.assert_allclose(obtenido, esperado, atol=1e-5, rtol=0)


def test_metricas_para_la_app(exportado):
    metricas = leer(exportado, "metricas.json")
    assert (metricas["accuracy"], metricas["f1_macro"]) == (0.75, 0.7)  # de la prueba, no de la validación (0.6)
    assert metricas["ms_por_imagen"] > 0 and "ONNX Runtime CPU" in metricas["ms_por_imagen_equipo"]
    assert metricas["onnx"]["diferencia_maxima_torch"] <= 1e-4 and metricas["onnx"]["tolerancia"] == 1e-4
    assert metricas["orden_clases"] == list(datos.CLASES) and len(metricas["matriz_confusion"]) == 4
    assert "advertencia" not in metricas


def test_sin_paridad_no_escribe_nada(tmp_path, monkeypatch):
    monkeypatch.setattr(exportar, "TOLERANCIA", 0.0)
    monkeypatch.setattr(exportar, "diferencia_maxima", lambda *args, **kwargs: 1e-6)
    destino = tmp_path / "modelos" / "x"
    with pytest.raises(ValueError, match="difiere"):
        exportar.exportar(origen(tmp_path / "origen", resumen_falso()), destino)
    assert not destino.exists()


def test_orden_de_clases_distinto_falla(tmp_path):
    resumen = resumen_falso()
    resumen["prueba"]["orden_clases"] = list(reversed(datos.CLASES))
    with pytest.raises(ValueError, match="Orden de clases"):
        exportar.exportar(origen(tmp_path / "origen", resumen), tmp_path / "destino")


def test_fer2013_provisional_conserva_advertencia_y_nombre(tmp_path, capsys):
    carpeta = origen(tmp_path / "origen", resumen_falso("fer2013"))
    assert exportar.main(["--fuente", "fer2013", "--arquitectura", "mobilenet_v3", "--origen", str(carpeta),
                          "--destino", str(tmp_path / "modelos")]) == 0
    metricas = leer(tmp_path / "modelos" / "mobilenet_v3_fer2013_desarrollo", "metricas.json")
    assert metricas["advertencia"] == train.ADVERTENCIA_FER
    assert metricas["manifiesto_sha256"] is None
    assert "AVISO" in capsys.readouterr().out


def test_huella_de_los_datos(tmp_path):
    manifiesto, registro = tmp_path / "manifiesto.csv", tmp_path / "recortes.csv"
    assert train.huella_datos(manifiesto, registro) is None
    manifiesto.write_text("persona,clase\n", encoding="utf-8")
    sin_registro = train.huella_datos(manifiesto, registro)
    registro.write_text("ruta,sha256\n", encoding="utf-8")
    assert len(sin_registro) == 12 and train.huella_datos(manifiesto, registro) != sin_registro


def test_exporta_la_huella_del_entrenamiento_y_rechaza_datos_cambiados(monkeypatch):
    """M5: la huella es la que guardó train.py; si los datos cambiaron desde entonces no se exporta."""
    resumen = {**resumen_falso("propio"), "manifiesto_sha256": "abc123abc123"}
    monkeypatch.setattr(train, "huella_datos", lambda: None)  # sin manifiesto en esta máquina (Colab ya no está)
    assert exportar.huella_entrenamiento(resumen) == "abc123abc123"
    monkeypatch.setattr(train, "huella_datos", lambda: "abc123abc123")
    assert exportar.huella_entrenamiento(resumen) == "abc123abc123"
    monkeypatch.setattr(train, "huella_datos", lambda: "000000000000")
    with pytest.raises(ValueError, match="cambiaron"):
        exportar.huella_entrenamiento(resumen)
    del resumen["manifiesto_sha256"]
    with pytest.raises(ValueError, match="volver a entrenar"):
        exportar.huella_entrenamiento(resumen)
    assert exportar.huella_entrenamiento(resumen_falso("fer2013")) is None
