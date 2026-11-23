"""Pruebas del reconocedor CTC desde cero (A-02): piezas de `ctc.py`, la red y el procedimiento de `train_ctc.py`."""
import json
from dataclasses import replace

import numpy
import pytest
import torch

import ctc
import train_ctc
from modelo_desde_cero import ModeloDesdeCero, cuadros_de_salida


@pytest.fixture(scope="module")
def ejemplos():
    return ctc.cargar_ejemplos()


# --- Vocabulario y decodificación ------------------------------------------------------------------------------------
def test_vocabulario():
    assert ctc.VOCABULARIO[0] == ctc.BLANK  # CTC espera el blank en el índice 0
    assert len(ctc.VOCABULARIO) == 28 and len(set(ctc.VOCABULARIO)) == 28
    assert ctc.codificar("ab c") == [2, 3, 1, 4]
    with pytest.raises(ValueError, match="fuera del vocabulario"):
        ctc.codificar("mañana")  # el texto debe llegar normalizado


def test_todas_las_transcripciones_se_pueden_codificar(ejemplos):
    for ejemplo in ejemplos:
        assert ctc.codificar(ejemplo.texto)


@pytest.mark.parametrize(("indices", "texto"), [
    ([0, 11, 11, 0, 2, 2, 19, 0, 0], "jar"),  # repetidas se juntan, blanks se quitan
    ([13, 0, 13], "ll"),  # un blank entre dos iguales las separa
    ([13, 13], "l"),
    ([1, 2, 1, 1, 0, 1, 3, 1], "a b"),  # espacios repetidos o en los extremos se limpian
    ([0, 0, 0], ""),
])
def test_decodificar_voraz(indices, texto):
    assert ctc.decodificar_voraz(indices) == texto


# --- Métricas --------------------------------------------------------------------------------------------------------
def test_wer_y_cer():
    referencias = ["precio del bitcoin", "hola jarvis"]
    hipotesis = ["presio del bitcon", "hola jarvis"]
    assert ctc.tasa_de_error(referencias, hipotesis, por_palabras=True) == pytest.approx(2 / 5)
    assert ctc.tasa_de_error(referencias, hipotesis, por_palabras=False) == pytest.approx(2 / 29)
    assert ctc.tasa_de_error(["hola"], [""], por_palabras=True) == 1.0
    assert ctc.tasa_de_error(["si"], ["si no tal vez"], por_palabras=True) == 3.0  # inventar palabras puede pasar de 1


@pytest.mark.parametrize(("referencia", "hipotesis", "distancia"), [
    ("bitcoin", "bitcon", 1), (["a", "b"], ["a", "c", "b"], 1), ("", "abc", 3), ("abc", "abc", 0),
])
def test_distancia_edicion(referencia, hipotesis, distancia):
    assert ctc.distancia_edicion(referencia, hipotesis) == distancia


# --- Espectrograma y aumento -----------------------------------------------------------------------------------------
def test_espectrograma_forma_y_normalizacion():
    onda = numpy.random.default_rng(0).normal(0, 0.1, 16_000).astype(numpy.float32)
    espectro = ctc.espectrograma(onda)
    assert espectro.shape == (1 + (16_000 - 400) // 160, 80)
    assert espectro.dtype == numpy.float32
    assert numpy.allclose(espectro.mean(axis=0), 0, atol=1e-4)
    assert numpy.allclose(espectro.std(axis=0), 1, atol=1e-2)
    assert ctc.espectrograma(numpy.zeros(100, dtype=numpy.float32)).shape == (1, 80)  # audio más corto que la ventana


def test_espectrograma_distingue_graves_de_agudos():
    tiempo = numpy.arange(16_000) / 16_000
    grave = numpy.sin(2 * numpy.pi * 200 * tiempo).astype(numpy.float32)
    agudo = numpy.sin(2 * numpy.pi * 4_000 * tiempo).astype(numpy.float32)
    banda_grave = int(numpy.argmax((numpy.abs(numpy.fft.rfft(grave[:400] * ctc._HANN)) ** 2) @ ctc._BANCO.T))
    banda_aguda = int(numpy.argmax((numpy.abs(numpy.fft.rfft(agudo[:400] * ctc._HANN)) ** 2) @ ctc._BANCO.T))
    assert banda_grave < 20 < banda_aguda


def test_banco_mel():
    banco = ctc.banco_mel()
    assert banco.shape == (80, 201)
    assert (banco.sum(axis=1) > 0).all()  # ninguna banda vacía
    assert banco.max() <= 1.0


def test_cambiar_velocidad():
    onda = numpy.ones(9_900, dtype=numpy.float32)
    assert len(ctc.cambiar_velocidad(onda, 0.9)) == 11_000  # más lenta = más larga
    assert len(ctc.cambiar_velocidad(onda, 1.1)) == 9_000
    assert ctc.cambiar_velocidad(onda, 1.0) is onda


def test_agregar_ruido_respeta_la_relacion_senal_ruido():
    onda = numpy.sin(numpy.arange(160_000) / 5).astype(numpy.float32)
    ruidosa = ctc.agregar_ruido(onda, 20.0, numpy.random.default_rng(0))
    snr = 10 * numpy.log10(numpy.mean(onda ** 2) / numpy.mean((ruidosa - onda) ** 2))
    assert snr == pytest.approx(20.0, abs=0.2)


def test_enmascarar_no_modifica_el_original():
    espectro = numpy.ones((200, 80), dtype=numpy.float32)
    tapado = ctc.enmascarar(espectro, numpy.random.default_rng(3), ancho_banda=12, fraccion_tramo=0.08)
    assert espectro.min() == 1.0
    assert tapado.shape == espectro.shape and (tapado == 0).any()
    assert (tapado == 0).mean() < 0.5


# --- Red -------------------------------------------------------------------------------------------------------------
def test_cuadros_de_salida():
    assert [cuadros_de_salida(cuadros) for cuadros in (1, 2, 4, 5, 287)] == [1, 1, 1, 2, 72]
    assert cuadros_de_salida(torch.tensor([287, 4])).tolist() == [72, 1]


def test_la_red_devuelve_log_probabilidades_por_cuadro():
    torch.manual_seed(0)
    modelo = ModeloDesdeCero().eval()
    salida = modelo(torch.randn(2, 287, 80), torch.tensor([287, 150]))
    assert salida.shape == (2, 72, 28)
    assert torch.allclose(salida.exp().sum(dim=-1), torch.ones(2, 72), atol=1e-5)


def test_el_relleno_no_cambia_la_salida():
    """Con los largos reales, un audio corto da lo mismo solo que en un lote con uno más largo (relleno con ceros)."""
    torch.manual_seed(0)
    modelo = ModeloDesdeCero().eval()
    corto = torch.randn(1, 150, 80)
    solo = modelo(corto)
    lote = torch.zeros(2, 287, 80)
    lote[0], lote[1, :150] = torch.randn(287, 80), corto[0]
    en_lote = modelo(lote, torch.tensor([287, 150]))
    assert torch.allclose(en_lote[1, :cuadros_de_salida(150)], solo[0], atol=1e-5)


# --- Procedimiento ---------------------------------------------------------------------------------------------------
def test_ajuste_es_parte_del_entrenamiento_y_separa_por_frase(ejemplos):
    entrenamiento = [ejemplo for ejemplo in ejemplos if ejemplo.particion == "entrenamiento"]
    resto, ajuste = train_ctc.separar_ajuste(entrenamiento, semilla=0)
    assert len({ejemplo.frase_id for ejemplo in ajuste}) == train_ctc.FRASES_DE_AJUSTE
    assert not {ejemplo.frase_id for ejemplo in resto} & {ejemplo.frase_id for ejemplo in ajuste}
    assert len(resto) + len(ajuste) == len(entrenamiento)
    assert all(ejemplo.particion == "entrenamiento" for ejemplo in ajuste)


def test_armar_lote(ejemplos):
    rellenos, cuadros, objetivos, largos = train_ctc.armar_lote(ejemplos[:3], None)
    assert rellenos.shape == (3, int(cuadros.max()), 80)
    assert largos.tolist() == [len(ejemplo.texto) for ejemplo in ejemplos[:3]]
    assert len(objetivos) == int(largos.sum())
    aumentado = train_ctc.armar_lote(ejemplos[:3], numpy.random.default_rng(0))[0]
    assert not torch.equal(aumentado[0, :50], rellenos[0, :50])  # el aumento cambia la entrada


def test_la_validacion_no_influye_en_el_entrenamiento(ejemplos):
    """Con los audios de validación cambiados por ruido, se eligen las mismas épocas y se obtienen los mismos pesos."""
    ruido = numpy.random.default_rng(1)
    alterados = [replace(ejemplo, onda=ruido.normal(0, 0.1, len(ejemplo.onda)).astype(numpy.float32))
                 if ejemplo.particion == "validacion" else ejemplo for ejemplo in ejemplos]
    original = train_ctc.entrenar(ejemplos, semilla=0, epocas_maximas=2, mostrar=False)
    con_ruido = train_ctc.entrenar(alterados, semilla=0, epocas_maximas=2, mostrar=False)
    assert original["metricas"]["epocas_elegidas"] == con_ruido["metricas"]["epocas_elegidas"]
    for peso, otro in zip(original["modelo"].state_dict().values(), con_ruido["modelo"].state_dict().values()):
        assert torch.equal(peso, otro)
    assert original["metricas"]["curva_final"][-1]["perdida_validacion"] != con_ruido["metricas"]["curva_final"][-1]["perdida_validacion"]


@pytest.mark.reproduce
@pytest.mark.parametrize("nombre", ["desde_cero", "xlsr"])
def test_reproduce_las_metricas_guardadas(ejemplos, nombre):
    """Reentrena en memoria y exige las mismas cifras que `resultados/<modelo>/metricas.json` (A: ≈ 15 min en CPU;
    B: ≈ 17 min, solo con la misma GPU, porque en CPU tardaría horas y las cuentas en coma flotante difieren)."""
    guardadas = json.loads((train_ctc.CARPETA_RESULTADOS / nombre / "metricas.json").read_text(encoding="utf-8"))
    if nombre == "xlsr" and (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != guardadas["equipo"]):
        pytest.skip(f"necesita la GPU con que se entrenó: {guardadas['equipo']}")
    nuevas = train_ctc.entrenar(ejemplos, semilla=guardadas["semilla"], mostrar=False,
                                receta=train_ctc.RECETAS[nombre])["metricas"]
    for clave in ("epocas_elegidas", "cer_val", "wer_val", "cer_entrenamiento", "wer_entrenamiento", "intencion_val",
                  "ejemplos_val", "curva_ajuste", "curva_final", "parametros"):
        assert nuevas[clave] == guardadas[clave], clave


def test_resumir_semillas():
    filas = [{"semilla": s, "epocas_elegidas": e, "cer_val": c, "wer_val": c * 3, "intencion_val": i}
             for s, e, c, i in [(0, 130, 0.14, 0.6), (1, 70, 0.21, 0.45), (2, 150, 0.13, 0.75)]]
    experimento = train_ctc.resumir_semillas(filas)
    assert experimento["semillas"] == [0, 1, 2]
    assert experimento["resumen"]["cer_val"] == {"minimo": 0.13, "mediana": 0.14, "maximo": 0.21}
    assert experimento["resumen"]["epocas_elegidas"] == {"minimo": 70, "mediana": 130.0, "maximo": 150}


@pytest.mark.parametrize("nombre", ["desde_cero", "xlsr"])
def test_el_experimento_guardado_incluye_la_semilla_publicada(nombre):
    carpeta = train_ctc.CARPETA_RESULTADOS / nombre
    publicada = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
    experimento = json.loads((carpeta / "experimento_semillas.json").read_text(encoding="utf-8"))
    assert len(experimento["semillas"]) >= 5
    assert train_ctc.fila_de_semilla(publicada) in experimento["por_semilla"]
    assert experimento == train_ctc.resumir_semillas(experimento["por_semilla"])


# --- Modelo B (XLS-R): piezas que no necesitan los pesos reales ------------------------------------------------------
@pytest.fixture(scope="module")
def xlsr_diminuto():
    """Misma arquitectura que XLS-R (normalización de capa estable, máscara de atención) con 2 capas pequeñas al azar."""
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
    torch.manual_seed(0)
    configuracion = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                                   conv_dim=(16,) * 7, feat_extract_norm="layer", do_stable_layer_norm=True,
                                   num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, vocab_size=28,
                                   pad_token_id=0, mask_time_prob=0.0)
    modelo = Wav2Vec2ForCTC(configuracion).eval()
    modelo.freeze_feature_encoder()
    return modelo


def test_armar_lote_onda(ejemplos):
    import modelo_xlsr
    ondas, muestras, objetivos, largos = train_ctc.armar_lote_onda(ejemplos[:3], None)
    assert muestras.tolist() == [len(ejemplo.onda) for ejemplo in ejemplos[:3]]
    assert ondas.shape == (3, int(muestras.max()))
    for fila, largo in zip(ondas, muestras):
        assert float(fila[:largo].mean()) == pytest.approx(0, abs=1e-4)
        assert float(fila[:largo].std()) == pytest.approx(1, abs=1e-3)
        assert not fila[largo:].any()  # relleno con ceros
    assert largos.tolist() == [len(ejemplo.texto) for ejemplo in ejemplos[:3]] and len(objetivos) == int(largos.sum())
    assert numpy.array_equal(ondas[0, :muestras[0]].numpy(), modelo_xlsr.normalizar_onda(ejemplos[0].onda))
    aumentado = train_ctc.armar_lote_onda(ejemplos[:3], numpy.random.default_rng(0))[0]
    assert not torch.equal(aumentado[0, :8_000], ondas[0, :8_000])


def test_salida_xlsr_no_cambia_con_el_relleno(xlsr_diminuto):
    import modelo_xlsr
    corta = torch.randn(1, 16_000)
    sola, cuadros_sola = modelo_xlsr.salida(xlsr_diminuto, (corta, torch.tensor([16_000])))
    lote = torch.zeros(2, 40_000)
    lote[0], lote[1, :16_000] = torch.randn(40_000), corta[0]
    en_lote, cuadros = modelo_xlsr.salida(xlsr_diminuto, (lote, torch.tensor([40_000, 16_000])))
    assert cuadros.tolist() == [124, 49] and cuadros_sola.tolist() == [49]  # un cuadro cada 20 ms
    assert torch.allclose(en_lote[1, :49], sola[0], atol=1e-4)
    assert torch.allclose(en_lote.exp().sum(dim=-1), torch.ones(2, en_lote.shape[1]), atol=1e-5)


def test_congelar_transformer_deja_solo_la_capa_nueva(xlsr_diminuto):
    import modelo_xlsr

    def entrenables():
        return {nombre.split(".")[0] if nombre.startswith("lm_head") else nombre.split(".")[1]
                for nombre, parametro in xlsr_diminuto.named_parameters() if parametro.requires_grad}

    modelo_xlsr.congelar_transformer(xlsr_diminuto, True)
    assert entrenables() == {"lm_head"}
    modelo_xlsr.congelar_transformer(xlsr_diminuto, False)
    assert entrenables() == {"lm_head", "feature_projection", "encoder"}  # sin máscaras (mask_time_prob = 0)
    assert not any(parametro.requires_grad for parametro in xlsr_diminuto.wav2vec2.feature_extractor.parameters())


def test_receta_xlsr():
    receta = train_ctc.RECETA_XLSR
    assert receta.featurizador["tipo"] == "onda"
    assert receta.tasa_aprendizaje == 1e-4 and receta.epocas_solo_cabeza == 5 and receta.calentamiento == 50
    assert receta.epocas_maximas == 100
    assert receta.hiperparametros["revision"] == "1a640f32ac3e39899438a2931f9924c02f080a54"
    assert set(train_ctc.RECETAS) == {"desde_cero", "xlsr"}
