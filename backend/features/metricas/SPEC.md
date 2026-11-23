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
- [x] `PanelMetricas.jsx` muestra el resumen en vivo (A-07, 2026-11-23).
- [x] `herramientas/bench/` escribe `latencia.json` en el equipo de la demo (A-07, 2026-11-23; falta visión: V-05, V-06).

## Panel y medición (A-07)

- **`frontend/src/paneles/PanelMetricas.jsx`:**
  - lee `GET /api/metricas/latencia` cada 3 s (se puede pausar) y muestra, por operación y proveedor, N, mediana, p95 y
    última;
  - muestra el objetivo del enunciado cuando se puede leer de la latencia:
    - audio corto: < 5 s;
    - imagen: < 200 ms, que equivale a 5 FPS con la cámara en vivo;
    - el video se juzga por su `fps_inferencia`, no por esta latencia;
  - la lógica está en `PanelMetricas.logica.js`, con sus pruebas.
- **`herramientas/bench/medir_latencia.py`:**
  - mide con las muestras del repositorio, a través de los endpoints reales, y escribe `latencia.json` (versionado);
  - es la fuente de las cifras del paper.
- **Medición del 2026-11-23** (Windows 11, AMD de 16 hilos, solo CPU, `PROVEEDOR_VOZ=propio`; 20 repeticiones tras 2 de
  calentamiento):

  | Operación | Entrada | Mediana | p95 |
  |---|---|---|---|
  | `voz.transcribir` (propio) | audio de 5 s | 0.71 s | 0.85 s |
  | `voz.transcribir` (propio) | audio de 15 s | 2.27 s | 2.53 s |
  | `vision.*` (propio) | `rostro.jpg` | omitida: modelos de visión aún no descargados (V-05) | |

- **Variación entre sesiones:** el día anterior, la misma medida de 5 s dio 0.49 s (mediana). La diferencia se repite
  con audio real y sintético, así que es el estado del equipo y no el audio. Por eso se mide justo antes de la demo, con
  otras aplicaciones cerradas. Las dos cifras quedan unas 7 a 10 veces por debajo del límite de 5 s.
- **La primera transcripción ya no incluye la carga del modelo** (1.2 GB, entre 1.3 y 4 s). Desde A-08, el servidor lo
  precarga al arrancar, y la primera tardó 0.74 s. Antes, esa carga inflaba el p95 del panel en vivo. El bench descarta
  igual sus primeras llamadas como calentamiento.
