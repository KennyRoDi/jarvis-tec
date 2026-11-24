# SPEC — Visión facial

> **Responsable:** Dev B · **Contrato:** [`specs/api_rest_spec.md`](../../../specs/api_rest_spec.md) §5 ·
> **Trazabilidad:** [`specs/alcance_spec.md`](../../../specs/alcance_spec.md) (A1)

## Objetivo

Agente inteligente que **reconoce el sentimiento de la persona a partir de un frame de la cámara en tiempo
real** (alcance A1). La emoción dominante alimenta la decisión del asistente (`/api/asistente/comando`).

## Proveedor: Azure Face + Gemini (decidido el 2026-10-12)

El enunciado exige Azure para reconocer rostros, pero **Microsoft retiró el atributo `emotion` de Face API**
en 2022. La primera decisión (2026-10-08) fue completar la emoción con Google Cloud Vision, pero Cloud Vision
exige activar la facturación con un prepago que el equipo no puede pagar. Se reemplaza por la **API de Gemini**
(plan gratuito de Google AI Studio). Se tomó la decisión de usar una solución con Gemini: Azure detecta y
Gemini clasifica la emoción.

| Paso | Servicio | Archivo | Aporta |
|------|----------|---------|--------|
| 1 | Azure Face `detect_with_stream` (`detection_03`, `return_face_id=False`, sin atributos) | `azure_face.py` | `rectangulo` de cada rostro ("Debe usar Azure para reconocer rostros") |
| 2 | Recorte de cada rostro con 15 % de margen (Pillow) | `gemini.py` | Hasta 3 recortes JPEG, de izquierda a derecha |
| 3 | Gemini `generate_content` con salida JSON (`response_schema`) | `gemini.py` | Los 8 puntajes de cada recorte, en una sola solicitud |
| 4 | Normalización y combinación | `azure_face.detectar_emociones` | Lista `rostros` del contrato §5 |

Detalles:
- **Una solicitud por frame**: los recortes van juntos en el mismo `generate_content`, en orden de izquierda a
  derecha, y la respuesta es una lista con un objeto por recorte. Modelo = `GEMINI_MODELO`, `temperature` 0,
  límite de 10 s.
- **Normalización**: cada puntaje se recorta a [0, 1]; una clave faltante vale 0; si todo es 0, `neutral` = 1.
  `emocion_dominante` = la clave con mayor puntaje.
- **Más de 3 rostros**: el 4.º en adelante (los de más a la derecha) va con `neutral` = 1 sin consultar a Gemini.
- **Sin rostros** en Azure → `cantidad: 0` **sin llamar a Gemini** (no gasta cuota).
- **Privacidad**: a Gemini solo se envía el recorte de cada rostro, nunca el frame completo.
- **Errores**: sin `AZURE_FACE_ENDPOINT`/`AZURE_FACE_KEY` o sin `GEMINI_API_KEY`/`GEMINI_MODELO` → 501. Error de Azure,
  de Gemini, de red o de tiempo → `ApiError(502, "SERVICIO_EXTERNO", …)`. Un 429 de Gemini (cuota del plan gratuito)
  → 502 con mensaje «Límite gratuito de Gemini alcanzado» y `detalle: {"motivo": "cuota"}`: la interfaz deja de
  enviar frames hasta recargar.
- `muestras/rostro.jpg` es la foto oficial de Grace Hopper (Marina de EE. UU., dominio público; la misma que
  trae matplotlib en `sample_data`). `muestras/sin_rostro.jpg` es un degradado generado.

## Tareas

1. `azure_face.py` (detección) y `gemini.py` (emoción) según la tabla de arriba.
2. Mapear siempre a las 8 claves fijas de `EMOCIONES`; `emocion_dominante` = clave con mayor puntaje.
3. Errores del proveedor → `ApiError(502, "SERVICIO_EXTERNO", …)`. Sin rostros → `cantidad: 0` (no es error).
4. Respetar el plan gratuito: la interfaz envía un frame cada 15 s, más uno al empezar a hablar.

## Diseño del agente (para el documento)

PEAS: **Rendimiento** = emoción correcta y a tiempo · **Entorno** = usuario frente a la webcam, iluminación
variable · **Actuadores** = emoción reportada al asistente y mostrada en pantalla · **Sensores** = cámara.
Tipo: agente reflejo simple (percepción → clasificación), cuyo resultado usa el agente de voz.

## Criterios de aceptación

- [x] Decisión del proveedor tomada y registrada en `specs/alcance_spec.md` y en `CLAUDE.md`
- [x] Decisión tomada: usar una solución con Gemini
- [ ] Evidencia para la justificación guardada: captura del error de Azure al pedir `emotion` en `docs_latex/figuras/` y la referencia al aviso de retiro de Microsoft en `referencias.bib`
- [ ] Una foto real con un rostro devuelve `cantidad ≥ 1` y las 8 claves (prueba de integración con una
      imagen de muestra en `muestras/`, marcada con `skip` si no hay credenciales)
- [x] Una foto sin rostros devuelve `cantidad: 0` (y no se llama a Gemini)
- [x] Formato inválido → 415; imagen vacía → 400 (`test_vision.py`)
- [x] Gemini simulado: 1 rostro, 4 rostros, respuesta incompleta o fuera de rango, 429 → 502 con `motivo: "cuota"`; sin claves → 501

## Etapa 2: clasificador propio (Dev 1)

Contrato v0.2 (`specs/api_rest_spec.md` §1.3, §1.4 y §5). Plan y tareas: `specs/etapa2/backlog.md` (V-01 a V-08).

- **Proveedores** (`proveedores.py`, `PROVEEDOR_VISION`): `azure_gemini` (por defecto mientras no existan los modelos
  propios; solo atiende `/emocion`), `propio` (YuNet + clasificadores ONNX en `modelos/<nombre>/`: `modelo.onnx`,
  `clases.json`, `preproceso.json`, `metricas.json`; los `.onnx` no se versionan) y `mock`.
- Clases propias: `felicidad`, `tristeza`, `sorpresa`, `neutral`; en `/emocion` las otras 4 claves valen 0.
- `clasificado` en cada rostro: `false` si el proveedor no lo clasificó (4.º rostro o respuesta incompleta de Gemini).
- **Inferencia (V-05)** en `rostros.py` y `proveedores.py`:
  - YuNet (`yunet/face_detection_yunet_2023mar.onnx`, MIT, versionado; umbral 0.9) detecta; los rostros van de izquierda a derecha.
  - `/clasificar` toma el de mayor área; `/emocion` clasifica los 3 primeros en un lote y copia las 4 clases a las 8 claves.
  - Recorte con `recorte_margen` de `preproceso.json` (el mismo de `gemini.recortar`). Preprocesamiento idéntico a la
    transformación de evaluación de `train.py` (diferencia ≤ 7e-7) con **la misma versión de Pillow** en los dos entornos.
  - ONNX Runtime en CPU; una sesión por archivo (se recarga si cambia su fecha). Softmax en float64: los puntajes suman 1.
  - **TTA** (`tta` de `preproceso.json`, por defecto `["original"]`): con `["original", "espejo"]` cada imagen se clasifica
    tal cual y reflejada en un solo lote (`rostros.vistas`) y se promedian las probabilidades, igual que
    `train.probabilidades`. Otra vista o una lista vacía o repetida → 500.
  - `preproceso.json` con canales o interpolación desconocidos, ONNX dañado o `clases.json` distinto de la salida → 500.
  - **Video (V-06)** en `video.py`: el contenido va a un archivo temporal (se borra siempre) y `cv2.VideoCapture` lo lee
    en orden; se procesa uno de cada `cada_n`. `t_seg` sale de la marca de cada cuadro; `frames_total` se cuenta leyendo;
    `fps_origen` es el declarado si está entre 1 y 240 y, si no (webm de `MediaRecorder`), el de las marcas.
    `fps_inferencia` y `latencia_ms_media` miden solo detección + clasificación. Ilegible o sin cuadros → 400.
  - `medir_video.py` escribe `latencia.json`: FPS del video (peor de 3 corridas) y latencia de `/clasificar` con cada
    cuadro en JPEG (la cámara en vivo, sin la red); `cumple_5_fps` exige las dos.
  - La CI usa `pruebas/modelo_prueba.onnx` (305 B, regenerable con `pruebas/generar_modelo_prueba.py`).
- Endpoints `def` (no `async def`); límites de 10 MB por imagen y 100 MB por video (413); primeros bytes validados (400).
- Endpoints nuevos: `POST /clasificar`, `POST /video`, `GET /modelos`. El predeterminado es el disponible con mayor F1 macro de **validación** entre los que
  no tienen `advertencia` (una carpeta `*_desarrollo` siempre la tiene) y sí tienen ese F1; si ninguno cumple, no hay
  predeterminado y las llamadas sin `modelo` responden 503 (A1 de la auditoría del 2026-11-21).

### Criterios de aceptación (Etapa 2)

- [x] Proveedores `mock` y `propio` (503 sin modelos) y catálogo desde disco probados en `test_proveedores_vision.py`
- [x] `clasificado` probado con respuesta incompleta de Gemini y con 4 rostros (`test_vision.py`)
- [x] `ClasificadorPropio.clasificar` y `AnalizadorPropio` con YuNet + ONNX (V-05, `test_propio.py`; 39 mutaciones de
      `herramientas/mutaciones_vision_facial.py`, todas detectadas). Falta repetirlo con los modelos de las capturas propias.
- [x] `clasificar_video` con OpenCV (V-06, `test_video.py`; 22 mutaciones más en `mutaciones_vision_facial.py`, todas detectadas)
- [ ] ≥ 5 FPS en el equipo de la demo con el video propio, en `entrenamiento_vision/latencia.json` (`medir_video.py`).
      En el equipo de desarrollo (Linux, 8 núcleos), con un video sintético 640 × 480: 34 FPS (EfficientNet-B0) y 43 FPS (MobileNetV3)
