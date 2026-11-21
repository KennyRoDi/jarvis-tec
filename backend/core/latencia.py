"""Registro en memoria de latencias de inferencia (specs/api_rest_spec.md §2, `GET /api/metricas/latencia`).

Las features registran cada inferencia con `medir(operacion, proveedor)`; `resumen()` agrega las últimas
`VENTANA` mediciones por operación y proveedor. Seguro entre hilos (los endpoints `def` corren en un pool).
"""
import statistics
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

VENTANA = 200
OPERACIONES = ("vision.emocion", "vision.clasificar", "vision.video", "voz.transcribir")

_mediciones: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=VENTANA))
_cerrojo = threading.Lock()


def registrar(operacion: str, proveedor: str, milisegundos: float) -> None:
    if operacion not in OPERACIONES:
        raise ValueError(f"Operación desconocida: {operacion!r}")
    with _cerrojo:
        _mediciones[(operacion, proveedor)].append(float(milisegundos))


@contextmanager
def medir(operacion: str, proveedor: str):
    """Mide el bloque y lo registra solo si termina sin error. `medicion["ms"]` queda disponible al salir."""
    medicion = {"ms": None}
    inicio = time.perf_counter()
    yield medicion
    medicion["ms"] = round((time.perf_counter() - inicio) * 1000, 1)
    registrar(operacion, proveedor, medicion["ms"])


def _p95(valores: list[float]) -> float:
    if len(valores) == 1:
        return valores[0]
    return statistics.quantiles(valores, n=100, method="inclusive")[94]


def resumen() -> list[dict]:
    with _cerrojo:
        copia = {clave: list(valores) for clave, valores in _mediciones.items() if valores}
    return [
        {
            "operacion": operacion, "proveedor": proveedor, "n": len(valores),
            "media_ms": round(statistics.fmean(valores), 1), "mediana_ms": round(statistics.median(valores), 1),
            "p95_ms": round(_p95(valores), 1), "ultima_ms": valores[-1],
        }
        for (operacion, proveedor), valores in sorted(copia.items())
    ]


def reiniciar() -> None:
    """Solo para pruebas."""
    with _cerrojo:
        _mediciones.clear()
