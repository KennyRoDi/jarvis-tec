"""Las 8 emociones del contrato (specs/api_rest_spec.md §5) y su normalización."""

EMOCIONES = ("felicidad", "tristeza", "enojo", "sorpresa", "miedo", "desprecio", "disgusto", "neutral")


def neutral() -> dict[str, float]:
    return {emocion: (1.0 if emocion == "neutral" else 0.0) for emocion in EMOCIONES}


def normalizar(crudos) -> dict[str, float]:
    """Las 8 claves en [0, 1]: faltantes o inválidas → 0; si todas quedan en 0 → neutral 1."""
    crudos = crudos if isinstance(crudos, dict) else {}
    puntajes = {}
    for emocion in EMOCIONES:
        try:
            valor = float(crudos.get(emocion, 0.0))
        except (TypeError, ValueError):
            valor = 0.0
        puntajes[emocion] = round(min(max(valor, 0.0), 1.0), 4) if valor == valor else 0.0  # NaN → 0
    return puntajes if any(puntajes.values()) else neutral()


def dominante(puntajes: dict[str, float]) -> str:
    """La emoción con mayor puntaje; en un empate gana la primera en el orden de EMOCIONES."""
    return max(EMOCIONES, key=lambda emocion: puntajes[emocion])
