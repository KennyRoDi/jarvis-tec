"""Pruebas de V-02 (datos.py, modelos.py, train.py) con imágenes sintéticas y modelos sin preentrenar (sin descargas).
Necesitan torch: se omiten en la CI de la app (`venv-vision/bin/python -m pytest -q entrenamiento_vision`)."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import datos  # noqa: E402
import modelos  # noqa: E402
import particionar  # noqa: E402
import train  # noqa: E402

COLORES = {"felicidad": (230, 60, 60), "tristeza": (60, 60, 230), "sorpresa": (60, 200, 60), "neutral": (128, 128, 128)}


def imagen(ruta: Path, color, semilla: int) -> None:
    ruido = np.random.default_rng(semilla).integers(-20, 20, (40, 40, 3))
    pixeles = np.clip(np.array(color) + ruido, 0, 255).astype("uint8")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixeles).save(ruta)


@pytest.fixture
def propio(tmp_path) -> list[datos.Muestra]:
    """4 personas (p01 y p02 entrenamiento, p03 validación, p04 prueba) × 4 clases × 4 imágenes de color por clase."""
    muestras, semilla = [], 0
    for persona, particion in (("p01", "entrenamiento"), ("p02", "entrenamiento"), ("p03", "validacion"), ("p04", "prueba")):
        for clase, color in COLORES.items():
            for indice in range(4):
                ruta = tmp_path / persona / clase / f"{indice}.png"
                imagen(ruta, color, semilla := semilla + 1)
                muestras.append(datos.Muestra(ruta, clase, particion, persona))
    return muestras


@pytest.fixture
def config() -> train.Config:
    return train.Config(arquitectura="mobilenet_v3", tamano=32, lote=8, epocas_cabeza=1, epocas_ajuste=2,
                        preentrenado=False, paciencia=5)


# ---------------------------------------------------------------- modelos

@pytest.mark.parametrize("arquitectura", ["mobilenet_v3", "efficientnet_b0"])
def test_construir_cambia_la_ultima_capa(arquitectura):
    modelo = modelos.construir(arquitectura, 4, preentrenado=False)
    assert modelo(torch.randn(2, 3, 32, 32)).shape == (2, 4)


def test_arquitectura_desconocida():
    with pytest.raises(ValueError, match="resnet"):
        modelos.construir("resnet", 4, preentrenado=False)


@pytest.mark.parametrize("arquitectura", ["mobilenet_v3", "efficientnet_b0"])
def test_congelar_y_descongelar(arquitectura):
    modelo = modelos.construir(arquitectura, 4, preentrenado=False)
    bloques = list(modelo.features.children())
    modelos.congelar_base(modelo)
    assert not any(parametro.requires_grad for parametro in modelo.features.parameters())
    assert all(parametro.requires_grad for parametro in modelo.classifier.parameters())
    modelos.descongelar_ultimos(modelo, 2)
    assert all(parametro.requires_grad for bloque in bloques[-2:] for parametro in bloque.parameters())
    assert not any(parametro.requires_grad for bloque in bloques[:-2] for parametro in bloque.parameters())
    modelos.descongelar_ultimos(modelo, 0)
    assert not any(parametro.requires_grad for parametro in modelo.features.parameters())


@pytest.mark.parametrize("arquitectura", ["mobilenet_v3", "efficientnet_b0"])
def test_las_batchnorm_congeladas_no_actualizan_sus_estadisticas(arquitectura):
    modelo = modelos.construir(arquitectura, 4, preentrenado=False)
    normalizaciones = lambda bloques: [m for b in bloques for m in b.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    bloques = list(modelo.features.children())
    modelos.congelar_base(modelo)
    modelos.modo_entrenamiento(modelo)
    assert normalizaciones(bloques) and not any(m.training for m in normalizaciones(bloques))
    assert modelo.classifier.training
    antes = [m.running_mean.clone() for m in normalizaciones(bloques)]
    modelo(torch.randn(4, 3, 32, 32) * 5 + 3)
    assert all(torch.equal(a, m.running_mean) for a, m in zip(antes, normalizaciones(bloques)))
    modelos.descongelar_ultimos(modelo, 2)
    modelos.modo_entrenamiento(modelo)
    assert all(m.training for m in normalizaciones(bloques[-2:]))
    assert not any(m.training for m in normalizaciones(bloques[:-2]))


# ---------------------------------------------------------------- métricas

def test_metricas_en_el_orden_de_las_clases():
    reales = np.array([0, 0, 1, 2, 3, 3])
    predichas = np.array([0, 1, 1, 2, 3, 0])
    resultado = train.metricas(reales, predichas)
    assert resultado["orden_clases"] == list(datos.CLASES)
    assert resultado["matriz_confusion"] == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]]
    assert resultado["accuracy"] == round(4 / 6, 4)
    assert resultado["por_clase"]["felicidad"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "soporte": 2}


def test_metricas_con_una_clase_ausente_no_fallan():
    resultado = train.metricas(np.array([0, 0]), np.array([0, 0]))
    assert resultado["por_clase"]["sorpresa"]["soporte"] == 0
    assert resultado["matriz_confusion"][0] == [2, 0, 0, 0]


# ---------------------------------------------------------------- entrenamiento

def test_entrenar_es_reproducible(propio, config):
    grupos = datos.por_particion(propio)
    primera = train.entrenar(grupos["entrenamiento"], grupos["validacion"], config)
    segunda = train.entrenar(grupos["entrenamiento"], grupos["validacion"], config)
    assert primera["historial"] == segunda["historial"]
    for nombre, tensor in primera["modelo"].state_dict().items():
        assert torch.equal(tensor, segunda["modelo"].state_dict()[nombre]), nombre


def test_historial_y_mejor_epoca(propio, config):
    grupos = datos.por_particion(propio)
    resultado = train.entrenar(grupos["entrenamiento"], grupos["validacion"], config)
    assert [(registro["fase"], registro["epoca"]) for registro in resultado["historial"]] == [
        ("cabeza", 1), ("ajuste", 1), ("ajuste", 2)]
    assert resultado["mejor"]["val_f1_macro"] == max(registro["val_f1_macro"] for registro in resultado["historial"])


def test_paciencia_corta_el_ajuste(propio, config):
    config.paciencia, config.epocas_ajuste = 0, 4
    grupos = datos.por_particion(propio)
    historial = train.entrenar(grupos["entrenamiento"], grupos["validacion"], config)["historial"]
    assert [registro["fase"] for registro in historial] == ["cabeza", "ajuste"]


def test_la_prueba_no_influye_en_la_seleccion(propio, config, tmp_path):
    """Cambiar las imágenes de prueba (no sus etiquetas: la partición no cambia) no altera el entrenamiento."""
    antes = train.experimento(propio, config, "propio")["metricas"]
    for muestra in propio:
        if muestra.particion == "prueba":
            imagen(muestra.ruta, (0, 0, 0), 999)
    despues = train.experimento(propio, config, "propio")["metricas"]
    assert antes["historial"] == despues["historial"]
    assert antes["mejor_epoca"] == despues["mejor_epoca"]
    assert antes["validacion"] == despues["validacion"]


def test_epocas_elegidas(config):
    assert train.epocas_elegidas({"fase": "cabeza", "epoca": 1}, config) == (1, 0)
    assert train.epocas_elegidas({"fase": "ajuste", "epoca": 2}, config) == (config.epocas_cabeza, 2)


def test_experimento_y_guardar(propio, config, tmp_path):
    resultado = train.experimento(propio, config, "propio")
    resumen = resultado["metricas"]
    assert resumen["imagenes"] == {"entrenamiento": 32, "validacion": 16, "prueba": 16}
    assert resumen["arquitectura"] == "MobileNetV3-Large"
    assert resumen["ms_por_imagen_torch"] > 0
    assert "advertencia" not in resumen
    robustez = resumen["robustez"]
    assert set(robustez["variantes"]) == set(train.VARIANTES)
    original = robustez["variantes"]["original"]
    assert (original["accuracy"], original["f1_macro"], original["consistencia"]) == (
        resumen["prueba"]["accuracy"], resumen["prueba"]["f1_macro"], 1.0)
    assert 0 <= robustez["consistencia_todas"] <= min(valor["consistencia"] for valor in robustez["variantes"].values())
    assert robustez["f1_macro_peor"] == min(valor["f1_macro"] for valor in robustez["variantes"].values())
    train.guardar(resultado, tmp_path / "salida")
    assert {ruta.name for ruta in (tmp_path / "salida").iterdir()} == {
        "modelo.pt", "metricas.json", "curvas.png", "matriz_confusion.png"}
    assert json.loads((tmp_path / "salida" / "metricas.json").read_text())["prueba"] == resumen["prueba"]


def test_predicciones_por_imagen_de_la_prueba(propio, config):
    """Una fila por imagen de prueba, en su orden, coherente con la matriz de confusión (V-04 las usa)."""
    prueba = train.experimento(propio, config, "propio")["metricas"]["prueba"]
    filas = prueba["predicciones"]
    esperadas = [muestra for muestra in propio if muestra.particion == "prueba"]
    assert [fila["ruta"] for fila in filas] == [train.ruta_relativa(muestra.ruta) for muestra in esperadas]
    assert [fila["real"] for fila in filas] == [muestra.clase for muestra in esperadas]
    assert {fila["persona"] for fila in filas} == {"p04"}
    assert all(1 / len(datos.CLASES) <= fila["confianza"] <= 1 for fila in filas)
    matriz = np.zeros((4, 4), dtype=int)
    for fila in filas:
        matriz[datos.CLASES.index(fila["real"]), datos.CLASES.index(fila["predicha"])] += 1
    assert matriz.tolist() == prueba["matriz_confusion"]
    assert prueba["accuracy"] == round(float(np.trace(matriz) / len(filas)), 4)


def test_ruta_relativa():
    assert train.ruta_relativa(train.CARPETA / "datos" / "a.png") == "datos/a.png"
    assert train.ruta_relativa(Path("/otra/b.png")) == "/otra/b.png"


def test_particion_vacia_es_error(propio, config):
    with pytest.raises(ValueError, match="prueba"):
        train.experimento([muestra for muestra in propio if muestra.particion != "prueba"], config, "propio")


def test_validacion_por_persona_deja_fuera_cada_persona_y_no_toca_la_prueba(propio, config):
    config.epocas_ajuste = 0
    resultado = train.validacion_por_persona(propio, config, 1, 0)
    assert sorted(resultado["por_persona"]) == ["p01", "p02", "p03"]  # p04 es de prueba
    assert all(fila["imagenes"] == 16 for fila in resultado["por_persona"].values())
    valores = [fila["f1_macro"] for fila in resultado["por_persona"].values()]
    assert resultado["f1_macro"]["minimo"] == min(valores) and resultado["f1_macro"]["maximo"] == max(valores)


def test_validacion_por_persona_rechaza_fer(config, tmp_path):
    sin_persona = [datos.Muestra(tmp_path / "a.png", "neutral", "entrenamiento")]
    with pytest.raises(ValueError, match="persona"):
        train.validacion_por_persona(sin_persona, config, 1, 0)


def test_transformacion_de_evaluacion_es_determinista(propio):
    transformacion = train.transformaciones(32, entrenamiento=False)
    original = datos.abrir(propio[0].ruta)
    assert torch.equal(transformacion(original), transformacion(original))
    assert transformacion(original).shape == (3, 32, 32)


# ---------------------------------------------------------------- fuentes de datos

@pytest.fixture
def fer(tmp_path) -> Path:
    raiz = tmp_path / "fer2013"
    for division, cantidad in (("train", 20), ("test", 6)):
        for carpeta in ("happy", "sad", "surprise", "neutral", "angry"):
            for indice in range(cantidad):
                imagen(raiz / division / carpeta / f"{indice:03d}.jpg", (100, 100, 100), indice)
    return raiz


def test_fer2013_estratificado_determinista_y_sin_angry(fer):
    muestras = datos.desde_fer2013(fer, por_clase=10, por_clase_prueba=4, proporcion_validacion=0.2)
    assert {muestra.clase for muestra in muestras} == set(datos.CLASES)
    for clase in datos.CLASES:
        conteo = {particion: sum(1 for muestra in muestras if muestra.clase == clase and muestra.particion == particion)
                  for particion in datos.PARTICIONES}
        assert conteo == {"entrenamiento": 8, "validacion": 2, "prueba": 4}
    assert all(("test" in muestra.ruta.parts) == (muestra.particion == "prueba") for muestra in muestras)
    assert all(muestra.persona is None for muestra in muestras)
    assert muestras == datos.desde_fer2013(fer, por_clase=10, por_clase_prueba=4, proporcion_validacion=0.2)


def test_fer2013_ausente(tmp_path):
    with pytest.raises(FileNotFoundError, match="FER-2013"):
        datos.desde_fer2013(tmp_path / "no_existe")


def test_experimento_con_fer_lleva_advertencia(fer, config):
    muestras = datos.desde_fer2013(fer, por_clase=8, por_clase_prueba=2, proporcion_validacion=0.25)
    config.epocas_ajuste = 0
    resumen = train.experimento(muestras, config, "fer2013")["metricas"]
    assert "paper" in resumen["advertencia"]


def test_manifiesto_con_fuga_no_se_entrena(tmp_path):
    filas = [{"ruta": f"p01/neutral/{i}.jpg", "sha256": str(i), "persona": "p01", "clase": "neutral",
              "particion": "entrenamiento" if i else "prueba"} for i in range(3)]
    with pytest.raises(particionar.ErrorDatos, match="Fuga"):
        datos.desde_manifiesto(filas, tmp_path)


def test_ruta_relativa_dentro_y_fuera_de_la_carpeta():
    """M3: `comparar.py` busca las imágenes bajo entrenamiento_vision/; en Colab quedan en /content/.../recortes/."""
    assert train.ruta_relativa(train.CARPETA / "datos" / "recortes" / "p01" / "a.jpg.png") == "datos/recortes/p01/a.jpg.png"
    assert train.ruta_relativa(Path("/content/jarvis/datos/recortes/p01/a.jpg.png")) == "datos/recortes/p01/a.jpg.png"
    assert train.ruta_relativa(Path("/content/otra/a.png")) == "/content/otra/a.png"


def test_semillas_piden_algoritmos_deterministas(monkeypatch):
    """M7: en GPU cudnn determinista no basta."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    train.fijar_semillas(1)
    assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
    assert train.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    torch.use_deterministic_algorithms(False)


# ---------------------------------------------------------------- robustez (aumento, TTA y variantes)

def test_aumento_del_entrenamiento_es_variado_y_la_evaluacion_no_aumenta():
    from torchvision import transforms as T
    del_entrenamiento = {type(paso) for paso in train.transformaciones(32, entrenamiento=True).transforms}
    assert {T.RandomResizedCrop, T.RandomHorizontalFlip, T.RandomAffine, T.RandomPerspective, T.ColorJitter,
            T.RandomGrayscale, T.RandomApply, T.RandomErasing} <= del_entrenamiento
    de_evaluacion = {type(paso) for paso in train.transformaciones(32, entrenamiento=False).transforms}
    assert de_evaluacion == {T.Resize, T.ToTensor, T.Normalize}


def test_tta_promedia_la_imagen_y_su_espejo_y_es_invariante_al_espejo():
    torch.manual_seed(0)  # lineal: la MobileNet sin preentrenar da casi la misma salida con o sin espejo
    modelo = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, len(datos.CLASES))).eval()
    entrada = torch.randn(3, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    espejo = torch.flip(entrada, dims=[3])
    with torch.no_grad():
        con, sin = train.probabilidades(modelo, entrada, True), train.probabilidades(modelo, entrada, False)
        esperado = (sin + train.probabilidades(modelo, espejo, False)) / 2
        torch.testing.assert_close(con, esperado)
        assert not torch.allclose(con, sin)
        torch.testing.assert_close(train.probabilidades(modelo, espejo, True), con, atol=1e-6, rtol=0)


def test_cada_variante_altera_la_imagen_salvo_la_original():
    pixeles = np.random.default_rng(3).integers(0, 256, (30, 40, 3)).astype("uint8")
    base = Image.fromarray(pixeles)
    for nombre, variante in train.VARIANTES.items():
        resultado = variante(base)
        assert resultado.mode == "RGB", nombre
        if nombre == "original":
            assert resultado is base
        else:
            assert resultado.size != base.size or not np.array_equal(np.asarray(resultado), pixeles), nombre


def test_la_variante_se_aplica_antes_del_preprocesamiento(propio, config):
    prueba = [muestra for muestra in propio if muestra.particion == "prueba"][:2]
    original = next(iter(train.cargador(prueba, config, entrenamiento=False)))[0]
    espejo = next(iter(train.cargador(prueba, config, entrenamiento=False, variante="espejo")))[0]
    torch.testing.assert_close(espejo, torch.flip(original, dims=[3]), atol=1e-5, rtol=0)
