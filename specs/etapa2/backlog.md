# Backlog Etapa 2

Requisitos y decisiones: [alcance_etapa2_spec.md](alcance_etapa2_spec.md). Contrato: [api_rest_spec.md](../api_rest_spec.md) v0.2.

## Reparto y fronteras

| | Dev 1 — visión | Dev 2 — voz e integración |
|---|---|---|
| Backend | `backend/features/vision_facial/` | `backend/features/asistente_voz/`, `backend/features/metricas/` |
| Entrenamiento | `entrenamiento_vision/` | `entrenamiento_voz/` |
| Frontend | `frontend/src/paneles/PanelImagen*`, `PanelVideo*` | `frontend/src/paneles/PanelAudio*`, `PanelMetricas*`, `App.jsx`, `paneles/modos.js` |
| Documentos | secciones de visión del paper, diapositivas | ensamblado del paper, README, guion de la demo |
| Compartido | `specs/`, `backend/core/`, `frontend/src/api/` | se acuerdan entre ambos (como en Etapa 1) |

Cada tarea va en su rama (`feature/…`) con PR contra `main`; si depende de otra abierta, se apila sobre ella.
La base funcional (contratos, proveedores, mocks, modos, CI) ya está en `feature/etapa2-base`: ambos
desarrolladores empiezan desde ahí y trabajan contra los mocks desde el primer día.

## Dev 1 — visión

| ID | Tarea | Entregable | Dep. | Aceptación |
|---|---|---|---|---|
| V-01 | Captura y dataset de imágenes | Herramienta de captura con consentimiento; ~300 imágenes en 4 clases; `DATASET.md`; `manifiesto.csv` con hash, persona y partición | ninguna | ≥ 200 imágenes; una prueba automática verifica que ninguna persona ni hash aparece en dos particiones; fuente, licencia y conteo por clase documentados |
| V-02 | Pipeline de transfer learning | `entrenamiento_vision/train.py --arquitectura …` sobre los recortes de `recortar.py` (YuNet, el mismo código de la app), semillas fijas, aumento, evaluación por clase, validación dejando fuera una persona cada vez | V-01 (se puede escribir con datos de prueba) | Reproducible con un comando; misma partición para ambos modelos |
| V-03 | Modelo A (MobileNetV3) | `modelo.onnx`, `clases.json`, `preproceso.json`, `metricas.json`, figuras | V-02 | Accuracy, matriz de confusión, P/R/F1 por clase, ms por imagen; estrategia de fine-tuning justificada |
| V-04 | Modelo B (EfficientNet-B0) y comparación | Mismo contrato de archivos; tabla comparativa con mínimo, mediana y máximo por persona; análisis de errores | V-02 | Comparación justa; ≥ 5 errores analizados con imagen |
| V-05 | Clasificador propio en la app | `ClasificadorPropio` y `AnalizadorPropio` (YuNet + ONNX) en `vision_facial/proveedores.py` | V-03 | Con `PROVEEDOR_VISION=propio`, `/api/vision/emocion` y `/api/vision/clasificar` pasan las pruebas de contrato con un modelo real |
| V-06 | Video | Video propio fuera del entrenamiento; `/api/vision/video` real con OpenCV; cámara en vivo a ≥ 5 FPS | V-05 | `fps_inferencia` ≥ 5 en el equipo de la demo, reportado en `latencia.json` |
| V-07 | Paneles de Imagen y Video | `PanelImagen.jsx`, `PanelVideo.jsx` (carga o captura, reproducción con la etiqueta por cuadro, selector de modelo) | ninguna (mocks) | Funcionan con mocks y con el backend real; muestran clase, confianza, latencia y proveedor |
| V-08 | *Opcional:* gestos | Dataset pequeño y modelo de gestos (confirmar, cancelar, escuchar) con el mismo pipeline | V-05 | Solo si V-01 a V-06 están listos al final de la semana 3 |
| V-09 | Paper (visión) y diapositivas | Secciones de datos, modelos y resultados de visión; diapositivas | V-04, V-06 | Tablas por clase, FPS, latencia; referencias verificadas por búsqueda web |

## Dev 2 — voz e integración

| ID | Tarea | Entregable | Dep. | Aceptación |
|---|---|---|---|---|
| P-01 | Plataforma (pendientes de la base) | Elegir `LICENSE`; etiqueta `etapa-1` sobre la entrega de la Etapa 1; publicar el Release donde vivirán los modelos | ninguna | Licencia acordada por el equipo; etiqueta y Release creados |
| A-01 | Dataset de audio | ≥ 100 WAV 16 kHz mono; `transcripciones.csv` normalizado; partición por frase (y hablante si se puede); `DATASET.md` | ninguna | Un script verifica formato, duración ≤ 15 s y que ninguna frase de validación está en el entrenamiento |
| A-02 | CTC desde cero (modelo A) | Featurizador mel, vocabulario de caracteres, CNN + BiGRU, decodificación voraz, WER/CER | A-01 (se puede escribir con audio sintético) | Curvas de pérdida; ejemplos de aciertos y fallos; cifras en `metricas.json` |
| A-03 | CTC con preentrenamiento (modelo B) | wav2vec2 / XLS-R autosupervisado ajustado con CTC + aumento (ruido, velocidad, SpecAugment) | A-02 | Tabla A contra B; preentrenamiento justificado en el análisis |
| A-04 | Corrección contra los comandos | Coincidencia aproximada con límites de palabra en `comandos.py`; métrica de acierto de intención | ninguna | Prueba con errores de transcripción simulados ("bitcon", "aguacte"); las pruebas de Etapa 1 siguen pasando |
| A-05 | Transcriptor propio en la app | `TranscriptorPropio` (ONNX) en `asistente_voz/proveedores.py` | A-03 (o A-02) | Con `PROVEEDOR_VOZ=propio`: < 5 s para 5 s de audio en el equipo de la demo; `/api/voz/info` con WER y CER |
| A-06 | Panel de Audio | `PanelAudio.jsx`: grabar o cargar, texto, latencia, proveedor, enviar como comando. *Opcional:* palabra de activación "Jarvis" | ninguna (mocks) | Voz → comando → modelo funciona con mocks y con el modelo real |
| A-07 | Panel de Métricas y medición | `PanelMetricas.jsx`; `herramientas/bench/` (imagen, video, audio) que escribe `latencia.json` | ninguna | Mediana y p95 por operación y proveedor, en el equipo de la demo |
| A-08 | README e instalación | Instalación en Windows; `herramientas/descargar_modelos.py` con SHA-256; proveedores en `.env` | V-05, A-05 | Instalación limpia en Windows sin credenciales de nube; la app arranca con `propio` |
| A-09 | Paper (ensamblado) y demo | `docs_paper/` IEEE de 6–8 páginas; declaración de IA generativa; guion de la demo con plan B (`mock` / `azure`) | A-03, A-07, V-09 | Todos los apartados del §5 del enunciado; ensayo cronometrado |

## Calendario

| Semana | Hito del enunciado | Dev 1 | Dev 2 |
|---|---|---|---|
| 1 | Propuesta | V-01; medir latencia de MobileNetV3 y EfficientNet-B0 **sin entrenar** en el equipo de la demo | P-01, A-01, A-04; medir latencia de XLS-R sin entrenar (la latencia no depende de los pesos) |
| 2 | Datos | V-01, V-02 | A-01, A-02 |
| 3 | Visión | V-03, V-04 | A-02, A-03 |
| 4 | Audio | V-05, V-06, V-07 | A-03, A-05, A-06 |
| 5 | Integración y entrega | V-08 (opcional), V-09 | A-07, A-08, A-09 |

## Riesgos

| Riesgo | Mitigación |
|---|---|
| Pocas personas: la prueba por persona tiene mucha varianza | Validación dejando fuera una persona cada vez; reportar mínimo, mediana y máximo |
| Expresiones posadas en el entrenamiento, espontáneas en la demo | Sin video propio no se midió la diferencia (faltó implementar la detección y el conteo de objetos en video); se reporta como limitación |
| WER alto con 100 audios | El criterio de éxito de la app es el acierto de intención (A-04); el WER se reporta y se analiza |
| XLS-R en CPU > 5 s | Medir en la semana 1; plan B: wav2vec2-base o el modelo A |
| Archivos de modelo grandes (wav2vec2-base ≈ 360 MB) | No van en git: Release + `descargar_modelos.py` |
