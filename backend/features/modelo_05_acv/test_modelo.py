"""Pruebas del modelo 05 · ACV (specs/api_rest_spec.md §3). Usan el modelo entrenado real."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score

from core.entrenamiento import umbral_optimo_f1
from core.modelos import REGISTRO, cargar_artefacto, leer_metricas, predecir_con_pipeline
from features.modelo_05_acv.router import CARPETA, Entrada
from features.modelo_05_acv.train import (CATEGORICAS, NUMERICAS, OBJETIVO, POSITIVO, VARIABLES, candidatos, cargar_datos,
                                          dividir, entrenar, estadisticas_al_umbral, REJILLA_F1, robustez_a_la_particion)

URL = "/api/modelos/acv/predecir"
ENTRADA = {"age": 67.0, "hypertension": "Yes", "heart_disease": "No", "avg_glucose_level": 105.0}
JOVEN = {"age": 25.0, "hypertension": "No", "heart_disease": "No", "avg_glucose_level": 85.0}
entrenado = pytest.mark.skipif(not REGISTRO["acv"].entrenado, reason="ejecutar features.modelo_05_acv.train")


@pytest.fixture(scope="module")
def reentrenado():
    """Todo el entrenamiento (selección, umbrales, evaluación, bootstrap, experimento) en memoria, sin escribir nada."""
    return entrenar(cargar_datos(), figuras=None, imprimir=False)


def p_acv(fila: dict) -> float:
    return predecir_con_pipeline(CARPETA, "acv", fila)[1]["Yes"]


def p_lote(filas: list[dict]) -> np.ndarray:
    """Probabilidad de ACV de muchas filas a la vez (una sola llamada al pipeline)."""
    pipeline = cargar_artefacto(CARPETA, "acv")["pipeline"]
    return pipeline.predict_proba(pd.DataFrame(filas))[:, list(pipeline.classes_).index(POSITIVO)]


def filas_reales(n=600, semilla=0):
    return cargar_datos().sample(n, random_state=semilla)[VARIABLES].to_dict("records")


# --- Preparación de datos (no requiere el modelo entrenado) ---

def test_los_datos_cargados():
    df = cargar_datos()
    assert len(df) == 5110 and df[OBJETIVO].value_counts().to_dict() == {"No": 4861, "Yes": 249}
    assert df.bmi.isna().sum() == 201 and set(df.hypertension) == {"Yes", "No"}


def test_las_variables_son_las_4_clinicas_sin_bmi_ni_datos_sensibles_ni_proxies():
    """El bmi se excluye: su único aporte medible era un artefacto (el bmi faltante imputado con la mediana)."""
    assert VARIABLES == ["age", "avg_glucose_level", "hypertension", "heart_disease"]
    for excluida in ("bmi", "gender", "ever_married", "work_type", "residence_type", "smoking_status", "bmi_faltante", OBJETIVO, "id"):
        assert excluida not in VARIABLES


def test_la_particion_es_estratificada_y_conserva_los_pocos_positivos():
    df = cargar_datos()
    train, test, y_train, y_test = dividir(df)
    assert (len(train), len(test)) == (4088, 1022) and not set(train.index) & set(test.index)
    assert ((y_train == POSITIVO).sum(), (y_test == POSITIVO).sum()) == (199, 50)


def test_los_candidatos_imputan_con_la_mediana_y_no_ponderan_las_clases():
    for nombre, pipeline in candidatos().items():
        transformadores = {n: (t, c) for n, t, c in pipeline.named_steps["pre"].transformers}
        assert transformadores["num"][0].named_steps["imputar"].strategy == "median", nombre
        assert transformadores["num"][1] == NUMERICAS and transformadores["cat"][1] == CATEGORICAS, nombre
        assert getattr(pipeline.named_steps["modelo"], "class_weight", None) is None, nombre
    assert isinstance(candidatos()["tasa base (línea base)"].named_steps["modelo"], DummyClassifier)


def test_estadisticas_al_umbral_incluye_el_borde_y_orienta_la_matriz():
    y = ["Yes", "Yes", "Yes", "No", "No", "No", "No"]
    p = [0.35, 0.34, 0.90, 0.35, 0.10, 0.20, 0.05]
    e = estadisticas_al_umbral(y, p, 0.35)
    assert e["matriz_confusion"] == [[3, 1], [1, 2]]
    assert (e["recall_yes"], e["precision_yes"], e["accuracy"]) == (0.6667, 0.6667, 0.7143)


def test_la_rejilla_del_umbral_f1_llega_por_debajo_de_0_05_porque_la_clase_es_rara():
    """Si los positivos tienen probabilidades muy bajas pero separables, el umbral perfecto es 0.01: la rejilla por
    defecto (desde 0.05) no lo alcanzaría y dejaría pasar F1 = 0."""
    y = np.array([1] * 50 + [0] * 950)
    p = np.concatenate([np.full(50, 0.03), np.full(950, 0.005)])
    assert umbral_optimo_f1(y, p, rejilla=REJILLA_F1) == 0.01
    assert umbral_optimo_f1(y, p) == 0.05, "la rejilla por defecto queda corta (por eso este modelo usa la suya)"


# --- Validación de la entrada (no requiere el modelo entrenado) ---

def test_la_entrada_acepta_a_todos_los_pacientes_reales():
    for fila in filas_reales(n=4000):
        Entrada(**fila)


def test_los_limites_de_entrada_son_razonables_frente_a_los_datos():
    df = cargar_datos()
    propiedades = Entrada.model_json_schema()["properties"]
    for campo in NUMERICAS:
        minimo, maximo = df[campo].min(), df[campo].max()
        inferior = 0 if minimo < 1 else 0.4 * minimo  # la edad llega a 0.08 años: solo ahí se admite 0
        assert inferior <= propiedades[campo]["minimum"] <= minimo, campo
        assert maximo <= propiedades[campo]["maximum"] <= 1.8 * maximo, campo


# Límites del contrato (literales, no leídos de `Entrada`: si cambian, hay que cambiarlos aquí a propósito).
LIMITES = {"age": (0, 120), "avg_glucose_level": (40, 400)}


@pytest.mark.parametrize("campo", list(LIMITES))
def test_el_limite_de_cada_campo_numerico_es_inclusivo_y_rechaza_lo_que_lo_excede(cliente, assert_error, campo):
    minimo, maximo = LIMITES[campo]
    for dentro in (minimo, maximo):
        assert cliente.post(URL, json={**ENTRADA, campo: float(dentro)}).status_code == 200
    for fuera in (minimo - 0.01, maximo + 0.01):
        assert_error(cliente.post(URL, json={**ENTRADA, campo: fuera}), 422, "VALIDACION")


@pytest.mark.parametrize("cambio", [
    {"age": -1}, {"age": 150}, {"bmi": 25.0}, {"avg_glucose_level": 1000}, {"hypertension": "Quizá"}, {"age": "67"}, {"age": True},
    {"hypertension": 1}, {"heart_disease": "Quizá"}, {"heart_disease": "yes"}, {"heart_disease": 0}, {"heart_disease": None}, {"gender": "Female"}, {"smoking_status": "never smoked"},   # variables que el modelo no usa (bmi incluido)
])
def test_entradas_invalidas_dan_422(cliente, assert_error, cambio):
    assert_error(cliente.post(URL, json={**ENTRADA, **cambio}), 422, "VALIDACION")


def test_faltan_campos_da_422_y_todos_son_obligatorios(cliente, assert_error):
    assert_error(cliente.post(URL, json={k: v for k, v in ENTRADA.items() if k != "age"}), 422, "VALIDACION")
    esquema = Entrada.model_json_schema()
    assert set(esquema["required"]) == set(ENTRADA) and esquema.get("additionalProperties") is False


def test_los_metadatos_del_modelo_registrado():
    info = REGISTRO["acv"].info
    assert info["tipo"] == "clasificacion" and info["unidad"] is None and info["slug"] == "acv"


# --- Modelo entrenado y API ---

@entrenado
def test_el_modelo_guardado_reproduce_las_metricas_publicadas():
    _, test, _, y_test = dividir(cargar_datos())
    pipeline = joblib.load(CARPETA / "modelo.joblib")["pipeline"]
    auc = roc_auc_score(y_test == POSITIVO, pipeline.predict_proba(test[VARIABLES])[:, list(pipeline.classes_).index(POSITIVO)])
    m = leer_metricas(CARPETA)["metricas"]
    assert auc == pytest.approx(m["roc_auc"], abs=1e-3) and auc > m["baseline"]["roc_auc"] + 0.3


@entrenado
def test_las_probabilidades_estan_calibradas():
    m = leer_metricas(CARPETA)["metricas"]
    assert m["brier"] < m["brier_tasa_base"]
    tramos = m["calibracion"]
    for tramo in tramos:
        assert abs(tramo["prob_media"] - tramo["tasa_real"]) < 0.03, tramo   # con p <= 0.17 por tramo, 0.03 ya es "muy mal"
    media_predicha = np.mean([t["prob_media"] for t in tramos])
    media_real = np.mean([t["tasa_real"] for t in tramos])
    assert media_predicha == pytest.approx(media_real, rel=0.25), "calibración global (O/E)"


@entrenado
def test_los_umbrales_y_el_tamizaje():
    """El umbral de sensibilidad detecta más casos que el de F1; con 0.5 el modelo no detectaría a nadie."""
    m = leer_metricas(CARPETA)["metricas"]
    assert 0 < m["umbral_sensibilidad"] < m["umbral"] < 0.5
    assert m["al_umbral_de_sensibilidad"]["recall_yes"] >= m["recall_objetivo"] > m["recall_yes"] > m["en_umbral_0_5"]["recall_yes"] == 0
    assert m["en_umbral_0_5"]["accuracy"] == pytest.approx(m["baseline"]["accuracy"], abs=0.001), "con 0.5 solo se predice 'No'"
    assert np.array(m["matriz_confusion"]).sum() == m["n_prueba"] == 1022


@entrenado
def test_los_intervalos_de_confianza_contienen_las_estimaciones():
    m = leer_metricas(CARPETA)["metricas"]
    for clave, valor in [("roc_auc", m["roc_auc"]), ("pr_auc", m["pr_auc"]), ("recall_yes", m["recall_yes"])]:
        bajo, alto = m["ic95"][clave]
        assert bajo < valor < alto, clave
    assert m["ic95"]["roc_auc"][1] - m["ic95"]["roc_auc"][0] > 0.05, "con ~50 positivos el intervalo debe ser ancho"


@entrenado
def test_predecir(cliente):
    cuerpo = cliente.post(URL, json=ENTRADA).json()
    assert cuerpo["modelo"] == "acv" and cuerpo["prediccion"] in ("Yes", "No")
    assert set(cuerpo["probabilidades"]) == {"Yes", "No"} and sum(cuerpo["probabilidades"].values()) == pytest.approx(1, abs=0.01)
    assert f"{round(cuerpo['probabilidades']['Yes'] * 100, 1)} por ciento" in cuerpo["texto"]
    assert "no reemplaza la valoración de un profesional de la salud" in cuerpo["texto"]


@entrenado
def test_los_tres_niveles_de_riesgo_cambian_exactamente_en_los_umbrales_guardados(cliente):
    """Se prueban las filas reales más cercanas a cada borde: bajo | umbral de sensibilidad | moderado | umbral F1 | alto."""
    a = cargar_artefacto(CARPETA, "acv")
    filas = filas_reales(4000)
    p = np.round(p_lote(filas), 4)  # la API compara con la probabilidad redondeada a 4 decimales (la que muestra)
    s, u = a["umbral_sensibilidad"], a["umbral"]
    borde = {  # fila real con la probabilidad más cercana al borde, por cada lado
        ("bajo", "No"): int(np.argmax(np.where(p < s, p, -1))),
        ("moderado", "No"): int(np.argmin(np.where(p >= s, p, 9))),
        ("moderado ", "No"): int(np.argmax(np.where(p < u, p, -1))),
        ("alto", "Yes"): int(np.argmin(np.where(p >= u, p, 9))),
    }
    for (nivel, clase), indice in borde.items():
        cuerpo = cliente.post(URL, json=filas[indice]).json()
        assert cuerpo["prediccion"] == clase and f"riesgo {nivel.strip()}" in cuerpo["texto"], (nivel, p[indice])
        assert sum(f"riesgo {n}" in cuerpo["texto"] for n in ("bajo", "moderado", "alto")) == 1, "un único nivel por texto"
    assert p[borde[("bajo", "No")]] < s <= p[borde[("moderado", "No")]] < p[borde[("moderado ", "No")]] < u <= p[borde[("alto", "Yes")]]


@entrenado
def test_el_perfil_de_riesgo_tiene_sentido():
    """La edad domina (mediana de 71 años con ACV contra 43): más edad, hipertensión y enfermedad cardíaca elevan el riesgo."""
    assert p_acv(ENTRADA) > 5 * p_acv(JOVEN)
    filas = filas_reales(300, 1)
    mejora_edad = np.mean(p_lote([{**f, "age": 75.0} for f in filas]) > p_lote([{**f, "age": 35.0} for f in filas]))
    mejora_hta = np.mean(p_lote([{**f, "hypertension": "Yes"} for f in filas]) >= p_lote([{**f, "hypertension": "No"} for f in filas]))
    assert mejora_edad >= 0.98 and mejora_hta >= 0.9


@entrenado
def test_medidas_fuera_de_rango_avisan_que_el_resultado_es_poco_confiable(cliente):
    assert "poco confiable" not in cliente.post(URL, json=ENTRADA).json()["texto"]
    assert "poco confiable" in cliente.post(URL, json={**ENTRADA, "age": 110.0}).json()["texto"]
    assert "poco confiable" in cliente.post(URL, json={**ENTRADA, "avg_glucose_level": 395.0}).json()["texto"]
    rango = cargar_artefacto(CARPETA, "acv")["rango"]
    train, _, _, _ = dividir(cargar_datos())
    assert set(rango) == set(NUMERICAS)
    for campo, (minimo, maximo) in rango.items():
        assert (minimo, maximo) == (train[campo].min(), train[campo].max()), campo


@entrenado
def test_las_clases_y_niveles_cambian_exactamente_en_el_valor_del_umbral(cliente, monkeypatch):
    """Una probabilidad IGUAL al umbral cuenta como del nivel superior (`>=`); un poco por debajo, no."""
    import features.modelo_05_acv.router as router
    a = cargar_artefacto(CARPETA, "acv")

    def con_p(p):
        monkeypatch.setattr(router, "predecir_con_pipeline", lambda *args, **kw: ("x", {"Yes": p, "No": round(1 - p, 4)}))
        return cliente.post(URL, json=ENTRADA).json()

    for p, clase, nivel in [(a["umbral"], "Yes", "alto"), (round(a["umbral"] - 0.0001, 4), "No", "moderado"),
                            (a["umbral_sensibilidad"], "No", "moderado"), (round(a["umbral_sensibilidad"] - 0.0001, 4), "No", "bajo")]:
        cuerpo = con_p(p)
        assert cuerpo["prediccion"] == clase and f"riesgo {nivel}" in cuerpo["texto"], (p, nivel)


@entrenado
def test_el_bmi_no_entra_al_modelo_y_su_aporte_era_un_artefacto():
    """Con la mediana como imputación el Random Forest aislaba el pico del bmi imputado (el bmi faltante predice el ACV)."""
    pipeline = cargar_artefacto(CARPETA, "acv")["pipeline"]
    assert list(pipeline.feature_names_in_) == VARIABLES and "bmi" not in pipeline.feature_names_in_
    e = leer_metricas(CARPETA)["metricas"]["experimento_bmi_random_forest"]
    assert e["random forest con bmi imputado por la mediana"]["cv_roc_auc"] - e["random forest sin bmi (elegido)"]["cv_roc_auc"] > 0.005


@pytest.mark.reproduce
@entrenado
def test_reentrenar_reproduce_exactamente_lo_publicado(reentrenado):
    """Cubre todo `entrenar()`: selección, umbrales, evaluación, bootstrap y experimento de variables."""
    publicado = leer_metricas(CARPETA)
    artefacto = cargar_artefacto(CARPETA, "acv")
    assert reentrenado["metricas"] == publicado["metricas"]
    assert reentrenado["entrada_ejemplo"] == publicado["entrada_ejemplo"]
    assert reentrenado["umbral"] == artefacto["umbral"] == publicado["metricas"]["umbral"]
    assert reentrenado["umbral_sensibilidad"] == artefacto["umbral_sensibilidad"] == publicado["metricas"]["umbral_sensibilidad"]
    assert reentrenado["rango"] == artefacto["rango"]
    _, test, _, _ = dividir(cargar_datos())
    assert reentrenado["pipeline"].predict_proba(test[VARIABLES]) == pytest.approx(artefacto["pipeline"].predict_proba(test[VARIABLES]), abs=1e-9)


@entrenado
def test_info_incluye_metricas_esquema_y_ejemplo_valido(cliente):
    cuerpo = cliente.get("/api/modelos/acv/info").json()
    assert {"roc_auc", "pr_auc", "brier", "umbral", "umbral_sensibilidad", "ic95", "recall_yes"} <= set(cuerpo["metricas"])
    assert set(ENTRADA) == set(cuerpo["esquema_entrada"]["properties"]) == set(cuerpo["entrada_ejemplo"])
    assert isinstance(cuerpo["entrada_ejemplo"]["age"], float) and cliente.post(URL, json=cuerpo["entrada_ejemplo"]).status_code == 200


@entrenado
def test_el_artefacto_no_es_excesivo():
    assert (CARPETA / "modelo.joblib").stat().st_size < 5_000_000


# --- Robustez a la partición ---

def test_la_robustez_a_la_particion_repite_el_procedimiento_y_es_reproducible():
    df = cargar_datos()
    e = robustez_a_la_particion(df, "regresión logística", recall_publicado=0.64, recall_sensibilidad_publicado=0.82, particiones=3)
    assert e["particiones"] == 3 and set(e) >= {"umbral_f1", "recall_con_umbral_f1", "umbral_sensibilidad", "recall_con_umbral_de_sensibilidad"}
    for clave in ("umbral_f1", "recall_con_umbral_f1", "umbral_sensibilidad", "recall_con_umbral_de_sensibilidad"):
        assert e[clave]["minimo"] <= e[clave]["mediana"] <= e[clave]["maximo"], clave
    assert 0 <= e["particiones_con_recall_f1_igual_o_mayor_que_el_publicado"] <= 3
    assert robustez_a_la_particion(df, "regresión logística", 0.64, 0.82, particiones=3) == e


@entrenado
def test_el_recall_de_la_particion_publicada_es_favorable_y_no_el_tipico():
    """El 0.64 de la partición 42 está por encima de la mediana de 30 particiones; el de sensibilidad (0.82) sí es típico."""
    m = leer_metricas(CARPETA)["metricas"]
    e = m["experimento_particiones"]
    assert e["particiones"] == 30 and m["recall_yes"] == 0.64
    assert e["recall_con_umbral_f1"]["mediana"] < 0.55 and e["recall_con_umbral_f1"]["minimo"] < 0.35 < 0.6 < e["recall_con_umbral_f1"]["maximo"]
    assert e["particiones_con_recall_f1_igual_o_mayor_que_el_publicado"] <= 6, "con el umbral F1 el 0.64 es de los mejores casos"
    assert abs(e["recall_con_umbral_de_sensibilidad"]["mediana"] - m["al_umbral_de_sensibilidad"]["recall_yes"]) < 0.05
    assert e["particiones_con_recall_de_sensibilidad_de_al_menos_0_8"] >= 20 and e["umbral_f1"]["maximo"] - e["umbral_f1"]["minimo"] >= 0.05
