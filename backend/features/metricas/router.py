"""Feature: métricas de latencia (Dev 2, Etapa 2). Contrato: specs/api_rest_spec.md §2."""
from fastapi import APIRouter

from core import latencia

router = APIRouter(tags=["Métricas"])


@router.get("/api/metricas/latencia")
def metricas_latencia():
    return {"operaciones": latencia.resumen()}
