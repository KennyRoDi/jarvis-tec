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
    pixeles = np.random.default_rng(1).integers(0, 256, (90, 70, 3)).astype("uint8")
    imagen = Image.fromarray(pixeles)
    esperado = train.transformaciones(TAMANO, entrenamiento=False)(imagen).numpy()
    redimensionada = np.asarray(imagen.resize(tuple(config["tamano"]), Image.BILINEAR), dtype=np.float32) * config["escala"]
    manual = ((redimensionada - config["media"]) / config["desviacion"]).transpose(2, 0, 1)
    np.testing.assert_allclose(manual, esperado, atol=1e-5)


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


def test_huella_del_manifiesto(tmp_path):
    ruta = tmp_path / "manifiesto.csv"
    assert exportar.huella_manifiesto(ruta) is None
    ruta.write_text("persona,clase\n", encoding="utf-8")
    assert len(exportar.huella_manifiesto(ruta)) == 12
