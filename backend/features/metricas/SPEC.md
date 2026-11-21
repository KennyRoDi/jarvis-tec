# SPEC — Métricas de latencia (Etapa 2)

> **Responsable:** Dev 2. Contrato: `specs/api_rest_spec.md` §2 (`GET /api/metricas/latencia`).

## Objetivo

Medir y reportar la latencia de inferencia que exige el enunciado (§3.4: video ≥ 5 FPS, audio corto < 5 s y
ms por imagen en el equipo de la demostración). Las cifras del paper salen de aquí o de `herramientas/bench/`.

## Diseño

- `core/latencia.py` guarda en memoria las últimas 200 mediciones por operación y proveedor; las features de voz y
  visión registran cada inferencia con `latencia.medir(...)`. Solo se registra la inferencia que termina sin error.
- Este router solo expone el resumen (n, media, mediana, p95, última).

## Criterios de aceptación

- [x] `GET /api/metricas/latencia` con lista vacía al arrancar y con las operaciones medidas después (prueba).
- [x] Las 4 operaciones del contrato se registran desde sus endpoints (pruebas en `test_metricas.py`).
- [ ] `PanelMetricas.jsx` muestra el resumen en vivo (A-07).
- [ ] `herramientas/bench/` escribe `latencia.json` en el equipo de la demo (A-07).
