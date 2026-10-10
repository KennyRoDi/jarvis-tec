"""Modelo 06 · Clasificación del estado hepático por hepatitis C (donante, hepatitis, fibrosis o cirrosis).

Contrato: specs/api_rest_spec.md §3 · Entrada y criterios: SPEC.md de esta carpeta.
NO es un diagnóstico. Las clases raras se ponderaron al entrenar: los puntajes no son probabilidades calibradas.
"""
from pathlib import Path
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from core.modelos import RespuestaPrediccion, fuera_de_rango, predecir_con_pipeline

CARPETA = Path(__file__).parent

MODELO_INFO = {
    "slug": "hepatitis",
    "nombre": "Clasificación del estado hepático por hepatitis C",
    "tipo": "clasificacion",
    "unidad": None,
    "comandos": ["tipo de hepatitis", "diagnostico de hepatitis", "estado del higado"],
}

router = APIRouter(prefix="/api/modelos/hepatitis", tags=["Modelo 06 · Hepatitis"])

ORDEN = ("donante", "hepatitis", "fibrosis", "cirrosis")
UMBRAL_SEGURO = 0.5  # puntaje mínimo de "donante" para decir que no hay un patrón de enfermedad
AVISO = ("Es un ejercicio educativo con un conjunto de datos pequeño; no es un diagnóstico y no reemplaza la valoración "
         "de un profesional de la salud.")


class Entrada(BaseModel):
    # Estricta: rechaza campos desconocidos (p. ej. `sex`, que el modelo no usa) y tipos laxos ("45", true).
    model_config = ConfigDict(extra="forbid", strict=True)

    age: int = Field(ge=18, le=100, description="Edad en años", examples=[47])
    alb: float = Field(ge=10, le=90, description="Albúmina (g/L)", examples=[42.0])
    alp: float = Field(ge=6, le=500, description="Fosfatasa alcalina, ALP (U/L)", examples=[66.0])
    alt: float = Field(ge=0.5, le=350, description="Alanina aminotransferasa, ALT (U/L)", examples=[23.0])
    ast: float = Field(ge=6, le=400, description="Aspartato aminotransferasa, AST (U/L)", examples=[25.0])
    bil: float = Field(ge=1, le=300, description="Bilirrubina (µmol/L)", examples=[7.3])
    che: float = Field(ge=1, le=20, description="Colinesterasa (kU/L)", examples=[8.3])
    chol: float = Field(ge=1, le=12, description="Colesterol (mmol/L)", examples=[5.3])
    crea: float = Field(ge=5, le=1200, description="Creatinina (µmol/L)", examples=[77.0])
    ggt: float = Field(ge=2.5, le=800, description="Gamma-glutamil transferasa, GGT (U/L)", examples=[23.0])
    prot: float = Field(ge=40, le=100, description="Proteínas totales (g/L)", examples=[72.0])


@router.post("/predecir", response_model=RespuestaPrediccion)
def predecir(entrada: Entrada) -> RespuestaPrediccion:
    datos = entrada.model_dump()
    clase, puntajes = predecir_con_pipeline(CARPETA, MODELO_INFO["slug"], datos)
    detalle = ", ".join(f"{c} {round(puntajes[c] * 100)} %" for c in ORDEN)
    extrapola = bool(fuera_de_rango(CARPETA, MODELO_INFO["slug"], datos))
    matiz = ""
    if clase == "donante":
        # La frase tranquilizadora solo se dice si el modelo está seguro (puntaje >= 50 %) y los datos están dentro de lo visto: con un puntaje
        # bajo o valores fuera de rango, "donante" no equivale a ausencia de enfermedad.
        if puntajes[clase] >= UMBRAL_SEGURO and not extrapola:
            matiz = " (el modelo no encuentra un patrón de enfermedad hepática; un solo valor muy alterado casi no cambia la clasificación)"
        else:
            matiz = " (clasificación poco concluyente: no equivale a ausencia de enfermedad hepática)"
    texto = (f"Según los valores de laboratorio ingresados, el modelo clasifica este perfil como {clase}{matiz}. "
             f"Puntajes: {detalle}. Los puntajes no son probabilidades calibradas. {AVISO}")
    if extrapola:
        texto += " Atención: algún valor está fuera del rango de las personas con que se entrenó el modelo y el resultado es poco confiable."
    return RespuestaPrediccion(modelo=MODELO_INFO["slug"], prediccion=clase, probabilidades=puntajes, texto=texto)
