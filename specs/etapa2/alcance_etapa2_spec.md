# Alcance Etapa 2 — trazabilidad del enunciado

Enunciado: *Proyecto Final del Curso de Inteligencia Artificial — Aplicación Multimodal con Deep Learning*
(Ing. Efrén Jiménez Delgado, II Semestre 2026, 15 % de la nota, 5 semanas).

La Etapa 2 **no reemplaza** a la Etapa 1: la amplía. Los modelos propios de visión y de voz sustituyen a
Azure Face + Gemini y a Azure Speech dentro del mismo asistente (los 10 modelos de ML, la API y los comandos
siguen igual) y además se usan en tareas nuevas (clasificación de imágenes y video, métricas en vivo).
Las tareas concretas están en [backlog.md](backlog.md). **Antes de entregar, todas las filas deben estar en Listo.**

Leyenda: Listo · En curso · Pendiente · Por definir (requiere decisión del profesor)

## Decisiones tomadas (2026-11-21)

| Decisión | Valor | Por qué |
|---|---|---|
| Qué clasifican las imágenes | Expresión facial, 4 clases: `felicidad`, `tristeza`, `sorpresa`, `neutral` | Reemplaza a Azure + Gemini sin cambiar el contrato §5. Con 8 clases y ~300 imágenes quedarían < 40 por clase; desprecio y disgusto son difíciles de posar |
| Arquitecturas de visión | MobileNetV3 y EfficientNet-B0 (misma partición, mismas semillas) | Distintas en tamaño y costo; ambas viables en CPU a ≥ 5 FPS |
| Detección de rostro | YuNet (`cv2.FaceDetectorYN`, modelo de opencv_zoo con licencia MIT) como **preprocesamiento** | Reemplaza la detección de Azure; no es el clasificador evaluado. Confirmar con el profesor |
| Voz | Modelo A: CNN + BiGRU desde cero (CTC). Modelo B: wav2vec2 / XLS-R **autosupervisado** ajustado con CTC | El PDF admite preentrenamiento si se justifica. No partir de un modelo ya ajustado para ASR en español (el entrenamiento quedaría vacío). Confirmar con el profesor |
| Inferencia en la app | ONNX Runtime en CPU; torch solo para entrenar | Instalación más liviana en Windows y latencia predecible |
| Proveedor por defecto | `azure` / `azure_gemini` hasta que existan los modelos propios; luego `propio` | Mantiene funcionando la Etapa 1 durante el desarrollo |
| Interfaz | La de Etapa 1 (React + PyWebView) con modos: Asistente, Imagen, Video, Audio, Métricas | El PDF pide "una sola aplicación (por ejemplo, Streamlit…)": la actual cumple |
| Paper | `docs_paper/` con IEEEtran a dos columnas (Overleaf), reutilizando `docs_latex/referencias.bib` | §5.4 del enunciado |

## 3.1 Datos

| Requisito | Cómo se cumple | Dónde | Estado |
|---|---|---|---|
| ≥ 200 imágenes etiquetadas, ≥ 2 clases | KDEF (70 actores, ≈ 1680 imágenes en 4 clases; decisión del 2026-11-23: por ahora no se pueden capturar fotos de personas). Las capturas propias se pueden sumar después | `entrenamiento_vision/` ([SPEC](../../entrenamiento_vision/SPEC.md)) | Listo (1676 imágenes de 70 personas, 4 clases) |
| Partición entrenamiento / validación / prueba sin fuga | Partición **por persona** (no por archivo), deduplicación por hash, prueba automática | `entrenamiento_vision/` | Listo |
| ≥ 100 audios con transcripción | ≥ 100 WAV propios de comandos de Jarvis en es-CR | `entrenamiento_voz/` ([SPEC](../../entrenamiento_voz/SPEC.md)) | Listo (100 audios, 80/20) |
| Muestreo y formato uniformes, transcripciones normalizadas, partición | WAV mono 16 kHz; minúsculas sin puntuación; validación con frases (y, si se puede, hablantes) fuera del entrenamiento | `entrenamiento_voz/` | Listo |
| ≥ 1 video de prueba propio | Video grabado aparte, con una persona o escena fuera del entrenamiento | `entrenamiento_vision/` | **Pendiente (obligatorio, §3.1)**: el 2026-11-24 se decidió no grabar a nadie, pero el enunciado lo exige como mínimo; se grabará con consentimiento y entra en un PR aparte |
| Documentar fuente, licencia, etiquetado, ejemplos por clase y preprocesamiento | `DATASET.md` por conjunto | ambas carpetas | Listo (`entrenamiento_vision/DATASET.md`, `entrenamiento_voz/DATASET.md`) |
| Consentimiento de las personas | Formulario firmado, archivado fuera del repositorio | ambas carpetas | Listo en voz; en visión no hay personas propias (KDEF), y el video llevará su consentimiento (`entrenamiento_vision/CONSENTIMIENTO.md`) |

## 3.2 Clasificación visual

| Requisito | Cómo se cumple | Estado |
|---|---|---|
| ≥ 2 modelos preentrenados distintos con la misma partición | MobileNetV3 y EfficientNet-B0 | Listo |
| Accuracy, matriz de confusión, P/R/F1 por clase | `metricas.json` de cada modelo + figuras | Listo |
| Justificar fine-tuning (capas congeladas, tasa de aprendizaje, aumento) | `analisis.md` y paper | Listo (paper, `vision_modelos.tex`) |
| Tiempo de inferencia por imagen (ms) en el equipo de la demo | `herramientas/bench/` + `GET /api/metricas/latencia` | **Pendiente**: el paper da los ms de la CPU donde se exportaron; falta medir en el equipo de la demo (PR aparte) |

## 3.3 Reconocimiento de voz con CTC

| Requisito | Cómo se cumple | Estado |
|---|---|---|
| Modelo con pérdida CTC con ≥ 100 audios | Modelos A y B | Listo |
| WER y CER en validación no vista | `metricas.json` del modelo de voz | Listo |
| Análisis: curvas de pérdida, aciertos y fallos, aumento o preentrenamiento justificado | `analisis.md` y paper; además el acierto de **intención** tras la corrección contra los comandos | Listo |

## 3.4 Aplicación integrada

| Requisito | Cómo se cumple | Estado |
|---|---|---|
| Una sola aplicación: imagen, video cuadro a cuadro, audio a texto | Modos de la interfaz; endpoints §4 y §5 de [api_rest_spec](../api_rest_spec.md) | Listo (probado en Chrome el 2026-11-30 con `propio` en voz y visión) |
| Video ≥ 5 FPS, medido y reportado | `POST /api/vision/video` (`fps_inferencia`) y cámara en vivo | **No cumplido**: el endpoint, `medir_video.py` y la cámara en vivo existen, pero no se grabó ni se midió un video propio porque faltó implementar que el modelo detecte objetos y cuente cuántas veces aparecen en un video; el paper lo declara como limitación |
| Audio corto en < 5 s, medido y reportado | `POST /api/voz/transcribir` (`latencia_ms`) | Listo (0.71 s de mediana para 5 s de audio, Windows) |
| README y archivo de dependencias | `README.md`, `requirements.txt`, descarga de modelos desde el Release | Listo (instalación limpia probada en Windows 11, 2026-11-24) |

## 5. Entregables

| Entregable | Dónde | Estado |
|---|---|---|
| Aplicación funcional con demostración en vivo | `backend/`, `frontend/` | Listo; falta el ensayo en el equipo de la demo |
| Código documentado con README, dependencias e instrucciones | raíz del repo, CI en `.github/workflows/ci.yml` | Listo |
| Conjuntos de datos preprocesados y documentados | `entrenamiento_*/DATASET.md` + Release | Listo (KDEF no se redistribuye: se documenta cómo pedirlo) |
| Paper de 6 a 8 páginas, dos columnas, IEEE | `docs_paper/` | En curso: 6 páginas, compila con Tectonic, apartados del §5 completos (2026-11-30); faltan la latencia de visión y el video |
| Presentación de 10 minutos | `docs_paper/diapositivas/` (Dev 1) y `docs_paper/guion_demo.md` (Dev 2) | En curso: diapositivas con autores y guion con plan B; falta el ensayo cronometrado |

## Integridad académica

| Requisito | Cómo se cumple | Estado |
|---|---|---|
| Citar código, datos y modelos ajenos con su licencia | `DATASET.md`, `referencias.bib`, licencia de los pesos preentrenados | Listo (`DATASET.md`, `referencias.bib`, `LICENSE`) |
| Declarar el uso de IA generativa en el paper | Sección en `docs_paper/` | Listo (Dev 1 y Dev 2) |
