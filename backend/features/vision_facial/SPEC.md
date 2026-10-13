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
(plan gratuito de Google AI Studio), que también es de Google, así que se mantiene el reparto que aceptó el
profesor: Azure detecta, un servicio de Google clasifica la emoción.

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
- [x] Decisión informada al profesor (aceptada con la condición de justificarla)
- [ ] Avisar al profesor del cambio de Google Vision a Gemini (mismo reparto Azure detecta / Google clasifica)
- [ ] Evidencia para la justificación guardada: captura del error de Azure al pedir `emotion` en `docs_latex/figuras/` y la referencia al aviso de retiro de Microsoft en `referencias.bib`
- [ ] Una foto real con un rostro devuelve `cantidad ≥ 1` y las 8 claves (prueba de integración con una
      imagen de muestra en `muestras/`, marcada con `skip` si no hay credenciales)
- [x] Una foto sin rostros devuelve `cantidad: 0` (y no se llama a Gemini)
- [x] Formato inválido → 415; imagen vacía → 400 (`test_vision.py`)
- [x] Gemini simulado: 1 rostro, 4 rostros, respuesta incompleta o fuera de rango, 429 → 502 con `motivo: "cuota"`; sin claves → 501
