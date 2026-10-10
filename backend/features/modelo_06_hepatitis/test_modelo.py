"""Pruebas del modelo 06 · hepatitis C (specs/api_rest_spec.md §3). Usan el modelo entrenado real."""
import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from core.modelos import REGISTRO, cargar_artefacto, leer_metricas, predecir_con_pipeline
from features.modelo_06_hepatitis.router import CARPETA, ORDEN, Entrada
from features.modelo_06_hepatitis.train import (CATEGORICAS, ENFERMEDAD, LABORATORIO, NUMERICAS, OBJETIVO, VARIABLES, candidatos,
                                                cargar_datos, dividir, entrenar, f1_macro_de, por_clase, robustez_a_la_particion, sensibilidad_y_especificidad)

URL = "/api/modelos/hepatitis/predecir"
ENTRADA = {"age": 47, "alb": 42.0, "alp": 66.0, "alt": 23.0, "ast": 25.0, "bil": 7.3, "che": 8.3, "chol": 5.3,
           "crea": 77.0, "ggt": 23.0, "prot": 72.0}
entrenado = pytest.mark.skipif(not REGISTRO["hepatitis"].entrenado, reason="ejecutar features.modelo_06_hepatitis.train")


@pytest.fixture(scope="module")
def reentrenado():
    """Todo el entrenamiento (selección, evaluación, bootstrap, experimentos) en memoria, sin escribir nada."""
    return entrenar(cargar_datos(), figuras=None, imprimir=False)


def filas_completas(n=300, semilla=0):
    return cargar_datos().dropna(subset=VARIABLES).sample(n, random_state=semilla)[VARIABLES].to_dict("records")


def puntajes_lote(filas: list[dict]) -> pd.DataFrame:
    pipeline = cargar_artefacto(CARPETA, "hepatitis")["pipeline"]
    return pd.DataFrame(pipeline.predict_proba(pd.DataFrame(filas)), columns=pipeline.classes_)


# --- Preparación de datos (no requiere el modelo entrenado) ---

def test_los_datos_cargados():
    df = cargar_datos()
    assert len(df) == 608 and df[OBJETIVO].value_counts().to_dict() == {"donante": 533, "cirrosis": 30, "hepatitis": 24, "fibrosis": 21}
    assert "unnamed: 0" not in df.columns and set(df[OBJETIVO]) == set(ORDEN)


def test_la_clase_ambigua_de_donante_sospechoso_se_descarta():
    assert len(pd.read_csv(CARPETA / "dataset.csv")) == 615 and len(cargar_datos()) == 615 - 7


def test_las_variables_son_edad_y_10_analisis_sin_sexo_ni_el_indicador_de_faltante():
    """El ALP entra (su aporte es señal, no artefacto); el sexo no aporta nada medible y es un dato sensible."""
    assert VARIABLES == ["age", "alb", "alp", "alt", "ast", "bil", "che", "chol", "crea", "ggt", "prot"]
    for excluida in ("sex", "alp_faltante", OBJETIVO, "category", "unnamed: 0"):
        assert excluida not in VARIABLES


def test_los_vacios_de_alp_estan_todos_en_pacientes_pero_se_imputan_en_el_pipeline():
    """Dato de la fuente (por eso se diagnosticó el posible artefacto): ninguna de las 18 filas con ALP vacía es de un donante."""
    df = cargar_datos()
    assert df.alp.isna().sum() == 18 and not df[df.alp.isna()][OBJETIVO].eq("donante").any()


def test_la_particion_es_estratificada_y_conserva_las_clases_raras():
    train, test, y_train, y_test = dividir(cargar_datos())
    assert (len(train), len(test)) == (486, 122) and not set(train.index) & set(test.index)
    assert y_train.value_counts().to_dict() == {"donante": 426, "cirrosis": 24, "hepatitis": 19, "fibrosis": 17}
    assert y_test.value_counts().to_dict() == {"donante": 107, "cirrosis": 6, "hepatitis": 5, "fibrosis": 4}


def test_los_candidatos_imputan_con_la_mediana_y_ponderan_las_clases_raras():
    for nombre, pipeline in candidatos().items():
        transformadores = {n: (t, c) for n, t, c in pipeline.named_steps["pre"].transformers}
        assert transformadores["num"][0].named_steps["imputar"].strategy == "median", nombre
        assert transformadores["num"][1] == NUMERICAS and transformadores["cat"][1] == CATEGORICAS, nombre
    c = {n: p.named_steps["modelo"] for n, p in candidatos().items()}
    assert isinstance(c["clase mayoritaria (línea base)"], DummyClassifier)
    assert isinstance(c["regresión logística"], LogisticRegression) and c["regresión logística"].class_weight == "balanced"
    assert isinstance(c["random forest"], RandomForestClassifier) and c["random forest"].class_weight == "balanced_subsample"
    assert "svm rbf" not in c, "SVC(probability=True) está deprecado en scikit-learn 1.9"


def test_sensibilidad_y_especificidad_de_la_vista_binaria():
    """Caso asimétrico: distingue la sensibilidad de la precisión y de la especificidad, y detecta que se intercambien."""
    y = ["donante"] * 4 + ["hepatitis", "fibrosis", "cirrosis", "cirrosis"]
    pred = ["donante", "donante", "donante", "hepatitis", "hepatitis", "fibrosis", "donante", "donante"]
    # enfermos: 4 reales, 2 detectados -> sensibilidad 0.5; donantes: 4 reales, 3 bien -> especificidad 0.75;
    # (la precisión de "enfermedad" sería 2/3 = 0.6667, distinta de ambas)
    assert sensibilidad_y_especificidad(y, pred) == {"sensibilidad": 0.5, "especificidad": 0.75}
    assert ENFERMEDAD == ["hepatitis", "fibrosis", "cirrosis"]


def test_las_metricas_por_clase_y_el_f1_macro_usan_el_orden_y_las_cuatro_clases():
    y = ["donante"] * 4 + ["hepatitis", "cirrosis"]
    pred = ["donante"] * 4 + ["donante", "cirrosis"]
    assert por_clase(y, pred)["hepatitis"]["recall"] == 0.0 and por_clase(y, pred)["cirrosis"]["recall"] == 1.0
    assert list(por_clase(y, pred)) == list(ORDEN)
    # una clase ausente (fibrosis) cuenta como 0 en el promedio macro: (F1 donante + 0 + 0 + 1) / 4
    assert f1_macro_de(y, pred) == pytest.approx((0.8889 + 0 + 0 + 1.0) / 4, abs=1e-3)


# --- Validación de la entrada (no requiere el modelo entrenado) ---

def test_la_entrada_acepta_a_todas_las_personas_reales_con_valores_completos():
    filas = cargar_datos().dropna(subset=VARIABLES)[VARIABLES].to_dict("records")  # todas, no una muestra
    assert len(filas) == 582
    for fila in filas:
        Entrada(**fila)


def test_los_limites_de_entrada_son_razonables_frente_a_los_datos():
    df = cargar_datos()
    propiedades = Entrada.model_json_schema()["properties"]
    for campo in NUMERICAS:
        minimo, maximo = df[campo].min(), df[campo].max()
        inferior = 0 if minimo < 1 else 0.5 * minimo
        assert inferior <= propiedades[campo]["minimum"] <= minimo, campo
        assert maximo <= propiedades[campo]["maximum"] <= 1.5 * maximo, campo


@pytest.mark.parametrize("campo", NUMERICAS)
def test_el_limite_de_cada_campo_es_inclusivo_y_rechaza_lo_que_lo_excede(campo):
    """Un test por campo: ensanchar un solo límite (p. ej. bilirrubina hasta 450) no pasa inadvertido."""
    propiedades = Entrada.model_json_schema()["properties"][campo]
    holgura = 1 if campo == "age" else 0.001
    Entrada(**{**ENTRADA, campo: propiedades["minimum"]})
    Entrada(**{**ENTRADA, campo: propiedades["maximum"]})
    for fuera in (propiedades["minimum"] - holgura, propiedades["maximum"] + holgura):
        with pytest.raises(ValidationError):
            Entrada(**{**ENTRADA, campo: fuera})


@pytest.mark.parametrize("campo", NUMERICAS)
def test_cada_campo_rechaza_cadenas_y_booleanos_por_ser_estricto(cliente, assert_error, campo):
    assert_error(cliente.post(URL, json={**ENTRADA, campo: "10"}), 422, "VALIDACION")
    assert_error(cliente.post(URL, json={**ENTRADA, campo: True}), 422, "VALIDACION")


@pytest.mark.parametrize("cambio", [
    {"age": 17}, {"age": 101}, {"age": 47.5}, {"age": "47"}, {"alb": 5}, {"alt": 5000}, {"ast": "alto"}, {"alp": 600}, {"alp": 3},
    {"sex": "m"}, {"category": "donante"}, {"alp_faltante": 0}, {"crea": True},   # variables que el modelo no usa se rechazan
])
def test_entradas_invalidas_dan_422(cliente, assert_error, cambio):
    assert_error(cliente.post(URL, json={**ENTRADA, **cambio}), 422, "VALIDACION")


def test_faltan_campos_da_422_y_todos_son_obligatorios(cliente, assert_error):
    assert_error(cliente.post(URL, json={k: v for k, v in ENTRADA.items() if k != "ggt"}), 422, "VALIDACION")
    esquema = Entrada.model_json_schema()
    assert set(esquema["required"]) == set(ENTRADA) and esquema.get("additionalProperties") is False


def test_los_campos_son_solo_edad_y_analisis_y_el_sexo_no_se_acepta():
    assert set(Entrada.model_json_schema()["properties"]) == set(ENTRADA) == set(VARIABLES)


def test_los_metadatos_del_modelo_registrado():
    info = REGISTRO["hepatitis"].info
    assert info["tipo"] == "clasificacion" and info["unidad"] is None and info["slug"] == "hepatitis"


# --- Modelo entrenado y API ---

@entrenado
def test_el_modelo_guardado_reproduce_las_metricas_publicadas():
    _, test, _, y_test = dividir(cargar_datos())
    pipeline = joblib.load(CARPETA / "modelo.joblib")["pipeline"]
    m = leer_metricas(CARPETA)["metricas"]
    assert f1_macro_de(y_test, pipeline.predict(test[VARIABLES])) == pytest.approx(m["f1_macro"], abs=1e-3)
    assert m["f1_macro"] > m["baseline"]["f1_macro"] + 0.25


@entrenado
def test_las_metricas_publicadas_son_coherentes_y_con_intervalos_amplios():
    m = leer_metricas(CARPETA)["metricas"]
    matriz = np.array(m["matriz_confusion"])
    assert m["orden_clases"] == list(ORDEN) and matriz.shape == (4, 4) and matriz.sum() == m["n_prueba"] == 122
    assert matriz.sum(axis=1).tolist() == [m["casos_por_clase_prueba"][c] for c in ORDEN] == [107, 5, 4, 6]
    bajo, alto = m["ic95"]["f1_macro"]
    assert bajo < m["f1_macro"] < alto and alto - bajo > 0.25, "con 4-6 casos por clase el intervalo debe ser muy ancho"
    assert 0 <= m["enfermedad_vs_donante"]["sensibilidad"] <= 1 and m["oof_entrenamiento"]["por_clase"]["donante"]["support"] == 426


@entrenado
def test_el_aporte_del_alp_es_senal_y_no_un_artefacto_de_sus_vacios():
    """Diagnóstico: si fuera un artefacto, rellenar los vacíos al azar lo haría desaparecer y el indicador solo lo reproduciría."""
    assert "alp_faltante" not in cargar_artefacto(CARPETA, "hepatitis")["pipeline"].feature_names_in_
    e = leer_metricas(CARPETA)["metricas"]["experimento_alp_random_forest"]
    con, sin = e["random forest con ALP (elegido)"]["cv_f1_macro"], e["random forest sin ALP"]["cv_f1_macro"]
    azar = e["random forest con los vacíos de ALP rellenados al azar con valores observados"]["cv_f1_macro"]
    indicador = e["random forest solo con el indicador de ALP faltante (sin ALP)"]["cv_f1_macro"]
    assert con - sin > 0.03 and azar - sin > 0.03, "la mejora sobrevive al relleno aleatorio: no depende de los vacíos"
    assert indicador - sin < (con - sin) / 2, "el indicador de faltante solo no la reproduce"
    assert e["random forest solo en las filas con ALP observada, con ALP"]["cv_f1_macro"] - e["random forest solo en las filas con ALP observada, sin ALP"]["cv_f1_macro"] > 0.05


@entrenado
def test_predecir(cliente):
    cuerpo = cliente.post(URL, json=ENTRADA).json()
    assert cuerpo["modelo"] == "hepatitis" and cuerpo["prediccion"] in ORDEN
    assert set(cuerpo["probabilidades"]) == set(ORDEN) and sum(cuerpo["probabilidades"].values()) == pytest.approx(1, abs=0.01)
    assert cuerpo["prediccion"] == max(cuerpo["probabilidades"], key=cuerpo["probabilidades"].get)
    assert f"como {cuerpo['prediccion']}" in cuerpo["texto"]
    for c in ORDEN:
        assert f"{c} {round(cuerpo['probabilidades'][c] * 100)} %" in cuerpo["texto"]


@entrenado
def test_el_texto_avisa_que_no_es_un_diagnostico_ni_probabilidades_calibradas(cliente):
    texto = cliente.post(URL, json=ENTRADA).json()["texto"]
    assert "no es un diagnóstico" in texto and "no reemplaza la valoración de un profesional de la salud" in texto
    assert "no son probabilidades calibradas" in texto


def perfil_mediano(clase: str) -> dict:
    mediana = cargar_datos()[lambda d: d[OBJETIVO] == clase][NUMERICAS].median().round(1).to_dict()
    return {**mediana, "age": int(mediana["age"])}


@entrenado
def test_la_leyenda_tranquilizadora_solo_aparece_para_donantes_seguros_y_no_afirma_ausencia_de_enfermedad(cliente):
    """Se lee en voz alta: un solo valor muy alterado casi no cambia la clasificación, y la leyenda no debe aparecer en ninguna otra clase."""
    donante = cliente.post(URL, json=perfil_mediano("donante")).json()
    assert donante["prediccion"] == "donante" and donante["probabilidades"]["donante"] >= 0.5
    assert "no encuentra un patrón de enfermedad hepática" in donante["texto"] and "casi no cambia la clasificación" in donante["texto"]
    assert "sin signos" not in donante["texto"] and "poco concluyente" not in donante["texto"]
    for clase in ("hepatitis", "fibrosis", "cirrosis"):
        cuerpo = cliente.post(URL, json=perfil_mediano(clase)).json()
        assert cuerpo["prediccion"] == clase, clase
        assert "no encuentra un patrón" not in cuerpo["texto"] and "poco concluyente" not in cuerpo["texto"] and "casi no cambia" not in cuerpo["texto"], clase


@entrenado
def test_un_perfil_muy_alterado_clasificado_como_donante_con_poca_seguridad_no_recibe_la_leyenda(cliente):
    """Todo muy alto (AST 400, ALT 350, GGT 800, bilirrubina 300, ALP 500, creatinina 1200): el modelo dice donante con menos de 50 %."""
    perfil = {**perfil_mediano("donante"), "ast": 400.0, "alt": 350.0, "ggt": 800.0, "bil": 300.0, "alp": 500.0, "crea": 1200.0}
    cuerpo = cliente.post(URL, json=perfil).json()
    assert cuerpo["prediccion"] == "donante" and cuerpo["probabilidades"]["donante"] < 0.5, "el caso ya no ejercita la rama: elegir otro perfil"
    assert "no encuentra un patrón" not in cuerpo["texto"]
    assert "clasificación poco concluyente: no equivale a ausencia de enfermedad hepática" in cuerpo["texto"]


@entrenado
def test_un_donante_seguro_pero_con_un_valor_fuera_de_rango_tampoco_recibe_la_leyenda(cliente):
    cuerpo = cliente.post(URL, json={**perfil_mediano("donante"), "age": 100}).json()
    assert cuerpo["prediccion"] == "donante" and cuerpo["probabilidades"]["donante"] >= 0.5, "el caso ya no ejercita la rama: elegir otro perfil"
    assert "poco confiable" in cuerpo["texto"] and "no encuentra un patrón" not in cuerpo["texto"] and "poco concluyente" in cuerpo["texto"]


@entrenado
@pytest.mark.parametrize("minimo, maximo, con_leyenda", [(0.30, 0.50, False), (0.50, 0.60, True), (0.70, 0.90, True)])
def test_la_leyenda_depende_del_puntaje_de_donante_en_personas_reales_dentro_del_rango(cliente, minimo, maximo, con_leyenda):
    """Personas reales clasificadas como donante con un puntaje en cada tramo y sin valores fuera de rango: la leyenda aparece desde el 50 %."""
    df = cargar_datos().dropna(subset=VARIABLES)
    puntajes = pd.DataFrame(cargar_artefacto(CARPETA, "hepatitis")["pipeline"].predict_proba(df[VARIABLES]), index=df.index,
                            columns=cargar_artefacto(CARPETA, "hepatitis")["pipeline"].classes_)
    candidatos_ = [i for i in df.index if puntajes.loc[i].idxmax() == "donante" and minimo <= puntajes.loc[i].max() < maximo][:6]
    assert len(candidatos_) >= 2, "no hay personas reales en este tramo: ajustar los tramos"
    comprobadas = 0
    for i in candidatos_:
        fila = df.loc[i, VARIABLES].to_dict()
        fila["age"] = int(fila["age"])
        cuerpo = cliente.post(URL, json=fila).json()
        if "poco confiable" in cuerpo["texto"]:
            continue  # fuera de rango: la leyenda no se dice por otra razón
        comprobadas += 1
        assert ("no encuentra un patrón de enfermedad hepática" in cuerpo["texto"]) is con_leyenda
        assert ("clasificación poco concluyente" in cuerpo["texto"]) is (not con_leyenda)
    assert comprobadas >= 2


@entrenado
def test_el_texto_nunca_trae_a_la_vez_las_dos_conclusiones(cliente):
    for perfil in (perfil_mediano("donante"), {**perfil_mediano("donante"), "age": 100}, {**perfil_mediano("donante"), "ast": 400.0, "ggt": 800.0, "bil": 300.0}):
        texto = cliente.post(URL, json=perfil).json()["texto"]
        assert not ("no encuentra un patrón" in texto and "poco concluyente" in texto)


@entrenado
def test_los_puntajes_del_texto_van_en_el_orden_de_gravedad(cliente):
    cuerpo = cliente.post(URL, json=ENTRADA).json()
    posiciones = [cuerpo["texto"].index(f"{c} {round(cuerpo['probabilidades'][c] * 100)} %") for c in ORDEN]
    assert posiciones == sorted(posiciones), "donante, hepatitis, fibrosis, cirrosis (no alfabético)"


@entrenado
def test_la_api_no_altera_la_entrada_y_devuelve_lo_mismo_que_el_pipeline(cliente):
    """Compara contra el pipeline directo: detecta que el router modifique los datos (edad, mayúsculas) o el redondeo."""
    pipeline = cargar_artefacto(CARPETA, "hepatitis")["pipeline"]
    filas = filas_completas(40, semilla=5)
    esperado = puntajes_lote(filas)
    for i, fila in enumerate(filas):
        cuerpo = cliente.post(URL, json=fila).json()
        for clase in ORDEN:
            assert cuerpo["probabilidades"][clase] == pytest.approx(float(esperado.iloc[i][clase]), abs=5e-5), (fila, clase)
        assert cuerpo["prediccion"] == pipeline.predict(pd.DataFrame([fila]))[0], fila


@entrenado
def test_un_perfil_tipico_de_cada_extremo_se_clasifica_bien(cliente):
    """Medianas reales de la clase como entrada: el donante típico es 'donante' y el cirrótico típico no lo es."""
    df = cargar_datos()
    for clase, esperado in [("donante", "donante"), ("cirrosis", "cirrosis")]:
        mediana = df[df[OBJETIVO] == clase][NUMERICAS].median().round(1).to_dict()
        fila = {**mediana, "age": int(mediana["age"])}
        assert cliente.post(URL, json=fila).json()["prediccion"] == esperado, clase


@entrenado
def test_el_perfil_de_laboratorio_tiene_sentido_clinico():
    """Más AST, GGT y bilirrubina y menos albúmina empujan al modelo lejos de 'donante' (sobre donantes reales)."""
    df = cargar_datos()
    donantes = df[df[OBJETIVO] == "donante"].dropna(subset=VARIABLES).sample(150, random_state=1)[VARIABLES].to_dict("records")
    sano = puntajes_lote(donantes)["donante"].to_numpy()
    danado = puntajes_lote([{**f, "ast": min(f["ast"] * 3, 380), "ggt": min(f["ggt"] * 4, 780), "bil": min(f["bil"] * 4, 290), "alb": f["alb"] - 8} for f in donantes])["donante"].to_numpy()
    assert np.mean(danado < sano) >= 0.9


@entrenado
def test_valores_fuera_de_rango_avisan_que_el_resultado_es_poco_confiable(cliente):
    assert "poco confiable" not in cliente.post(URL, json=ENTRADA).json()["texto"]
    assert "poco confiable" in cliente.post(URL, json={**ENTRADA, "ast": 399.0}).json()["texto"]
    assert "poco confiable" in cliente.post(URL, json={**ENTRADA, "age": 95}).json()["texto"]
    rango = cargar_artefacto(CARPETA, "hepatitis")["rango"]
    train, _, _, _ = dividir(cargar_datos())
    assert set(rango) == set(NUMERICAS)
    for campo, (minimo, maximo) in rango.items():
        assert (minimo, maximo) == (train[campo].min(), train[campo].max()), campo


@pytest.mark.reproduce
@entrenado
def test_reentrenar_reproduce_exactamente_lo_publicado(reentrenado):
    """Cubre todo `entrenar()`: selección, evaluación, bootstrap, predicciones fuera de muestra y experimentos."""
    publicado = leer_metricas(CARPETA)
    artefacto = cargar_artefacto(CARPETA, "hepatitis")
    assert reentrenado["metricas"] == publicado["metricas"]
    assert reentrenado["entrada_ejemplo"] == publicado["entrada_ejemplo"]
    assert reentrenado["rango"] == artefacto["rango"]
    _, test, _, _ = dividir(cargar_datos())
    esperado = artefacto["pipeline"].predict_proba(test[VARIABLES])
    assert reentrenado["pipeline"].predict_proba(test[VARIABLES]) == pytest.approx(esperado, abs=1e-9)


@entrenado
def test_info_incluye_metricas_esquema_y_ejemplo_valido(cliente):
    cuerpo = cliente.get("/api/modelos/hepatitis/info").json()
    assert {"f1_macro", "accuracy", "ic95", "por_clase", "enfermedad_vs_donante", "oof_entrenamiento", "oof_regresion_logistica"} <= set(cuerpo["metricas"])
    assert set(ENTRADA) == set(cuerpo["esquema_entrada"]["properties"]) == set(cuerpo["entrada_ejemplo"])
    assert isinstance(cuerpo["entrada_ejemplo"]["age"], int) and cliente.post(URL, json=cuerpo["entrada_ejemplo"]).status_code == 200


@entrenado
def test_el_artefacto_no_es_excesivo():
    assert (CARPETA / "modelo.joblib").stat().st_size < 5_000_000


# --- Robustez a la partición y edad ---

def test_la_edad_de_la_entrada_de_ejemplo_es_un_entero(reentrenado):
    """La `Entrada` estricta rechazaría `32.0`: con `iloc[0]` pandas convertiría toda la fila a float."""
    assert isinstance(reentrenado["entrada_ejemplo"]["age"], (int, np.integer)) and Entrada(**reentrenado["entrada_ejemplo"])


def test_la_robustez_a_la_particion_repite_el_procedimiento_y_es_reproducible():
    df = cargar_datos()
    e = robustez_a_la_particion(df, "random forest", f1_publicado=0.58, particiones=3)
    assert e["particiones"] == 3 and set(e["recall_por_clase"]) == set(ENFERMEDAD)
    assert e["f1_macro"]["minimo"] <= e["f1_macro"]["mediana"] <= e["f1_macro"]["maximo"] and 0 <= e["particiones_con_f1_menor_que_el_publicado"] <= 3
    assert robustez_a_la_particion(df, "random forest", 0.58, particiones=3) == e


@entrenado
def test_la_particion_publicada_no_es_la_mas_desfavorable_ni_la_cirrosis_siempre_se_reconoce():
    m = leer_metricas(CARPETA)["metricas"]
    e = m["experimento_particiones"]
    assert e["particiones"] == 30 and m["f1_macro"] == 0.5798
    assert e["particiones_con_f1_menor_que_el_publicado"] >= 3, "hay particiones aún peores: el 0.58 no es el peor caso"
    assert e["f1_macro"]["minimo"] < 0.55 and e["f1_macro"]["maximo"] > 0.75 and 0.62 < e["f1_macro"]["mediana"] < 0.7
    assert e["recall_por_clase"]["cirrosis"]["minimo"] < 0.5 and e["recall_por_clase"]["cirrosis"]["maximo"] == 1.0
    assert e["recall_por_clase"]["hepatitis"]["maximo"] <= 0.6 and e["recall_por_clase"]["fibrosis"]["minimo"] == 0.0


@entrenado
def test_el_beneficio_de_la_edad_desaparece_al_restringir_a_personas_de_32_anos_o_mas():
    """Los donantes tienen 32 años o más; los pocos pacientes más jóvenes son un atajo que la edad le da al modelo."""
    e = leer_metricas(CARPETA)["metricas"]["experimento_edad_restringida"]
    todos, mayores = e["entrenamiento completo"], e["solo 32 años o más"]
    assert todos["personas"] == 486 and mayores["personas"] == 481
    assert todos["con edad"]["cv_f1_macro"] - todos["solo laboratorio"]["cv_f1_macro"] > 0.03
    assert abs(mayores["con edad"]["cv_f1_macro"] - mayores["solo laboratorio"]["cv_f1_macro"]) < 0.01
