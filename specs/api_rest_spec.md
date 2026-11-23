# Especificación API REST — JarvisTEC

> **Fuente única de verdad (SDD).** El backend DEBE cumplir este contrato y el frontend DEBE consumirlo
> tal como está descrito. Cualquier cambio se acuerda entre ambos desarrolladores y se registra en la
> sección [Historial de cambios](#7-historial-de-cambios) **antes** de tocar código.

- **Base URL:** `http://127.0.0.1:8000` (app de escritorio PyWebView y `uvicorn` en desarrollo).
  En escritorio la interfaz se sirve desde el mismo origen, por lo que el frontend usa rutas relativas (`/api/...`).
- **Prefijo:** todos los endpoints viven bajo `/api`
- **Mocks:** los ejemplos JSON de este documento son los mocks oficiales del frontend
  (`frontend/src/api/mocks.js`). Si cambia un ejemplo aquí, se actualiza el mock en el mismo commit.
- **Formato:** JSON UTF-8 (excepto las subidas de archivos, que usan `multipart/form-data`)
- **Documentación interactiva:** `GET /docs` (Swagger) y `GET /openapi.json`, generadas por FastAPI
- **Idioma de campos:** español, `snake_case`

---

## 1. Convenciones generales

### 1.1 Formato de error

Toda respuesta con código HTTP 4xx/5xx tiene esta forma:

```json
{
  "error": {
    "codigo": "MODELO_NO_ENTRENADO",
    "mensaje": "El modelo 'bitcoin' aún no ha sido entrenado.",
    "detalle": null
  }
}
```

| HTTP | `codigo`               | Cuándo                                                        |
|------|------------------------|---------------------------------------------------------------|
| 400  | `SOLICITUD_INVALIDA`   | Parámetros con valores inválidos (p. ej. archivo vacío, o contenido que no corresponde al tipo declarado) |
| 404  | `NO_ENCONTRADO`        | Ruta o modelo inexistente                                     |
| 413  | `ARCHIVO_DEMASIADO_GRANDE` | Subida mayor que el límite de §1.3, o audio de más de 15 s |
| 415  | `TIPO_NO_SOPORTADO`    | Formato de audio/imagen/video no soportado                    |
| 422  | `VALIDACION`           | El cuerpo no cumple el esquema; `detalle` lista los campos    |
| 500  | `ERROR_INTERNO`        | Error no controlado                                           |
| 501  | `NO_IMPLEMENTADO`      | Endpoint definido en el contrato pero aún sin implementar     |
| 502  | `SERVICIO_EXTERNO`     | Falló Azure / Google Cloud                                    |
| 503  | `MODELO_NO_ENTRENADO`  | No existe el artefacto `modelo.joblib` del modelo, o el modelo propio de visión/voz (Etapa 2) aún no está disponible |

### 1.2 CORS

El backend permite el origen del servidor de desarrollo de Vite (`http://localhost:5173`).

### 1.3 Subidas de archivos (Etapa 2)

Toda subida se valida por tipo declarado **y** por sus primeros bytes (un `.txt` renombrado a `.jpg` es 400).

| Tipo   | Formatos aceptados                                              | Límite |
|--------|-----------------------------------------------------------------|--------|
| Imagen | `image/jpeg`, `image/png`                                       | 10 MB  |
| Audio  | `audio/wav` (y sus alias), `audio/webm`, `audio/ogg`            | 5 MB y 15 s |
| Video  | `video/mp4`, `video/webm`                                       | 100 MB |

### 1.4 Proveedores (Etapa 2)

Voz y visión se atienden con un **proveedor** intercambiable, elegido con una variable de entorno (§6).
El proveedor no cambia la forma de las respuestas; cada respuesta lo declara en el campo `proveedor`.

| Variable           | Valores                              | Por defecto    |
|--------------------|--------------------------------------|----------------|
| `PROVEEDOR_VOZ`    | `azure`, `propio`, `mock`            | `azure`        |
| `PROVEEDOR_VISION` | `azure_gemini`, `propio`, `mock`     | `azure_gemini` |

- `mock` responde datos fijos de este documento (sin modelos ni credenciales): sirve para desarrollar y probar.
- `propio` usa los modelos entrenados del equipo; responde 503 si su artefacto no está descargado.
- Al terminar la Etapa 2 el valor por defecto pasa a `propio` (el enunciado pide reemplazar las APIs externas).

---

## 2. Sistema

### `GET /api/salud`

Verifica que la API está arriba.

**200**
```json
{ "estado": "ok", "version": "0.1.0" }
```

### `GET /api/metricas/latencia` (Etapa 2, `features/metricas`)

Latencias medidas en el servidor desde que arrancó (últimas 200 por operación y proveedor). Es la fuente de las
cifras de latencia del paper (§3.4 del enunciado): medir siempre en el equipo de la demostración.

**200**
```json
{
  "operaciones": [
    { "operacion": "vision.clasificar", "proveedor": "propio", "n": 120, "media_ms": 34.1, "mediana_ms": 31.2, "p95_ms": 48.0, "ultima_ms": 30.9 },
    { "operacion": "voz.transcribir",   "proveedor": "propio", "n": 15,  "media_ms": 910.4, "mediana_ms": 870.0, "p95_ms": 1320.5, "ultima_ms": 840.2 }
  ]
}
```

- `operacion` ∈ `vision.emocion`, `vision.clasificar`, `vision.video`, `voz.transcribir`.
- La latencia mide solo la inferencia del proveedor (sin la subida del archivo).
- Sin mediciones todavía: `operaciones: []`.

### `GET /api/modelos`

Lista los modelos de ML registrados (se descubren automáticamente desde `backend/features/modelo_*`).

**200**
```json
{
  "modelos": [
    {
      "id": "modelo_01_bitcoin",
      "slug": "bitcoin",
      "nombre": "Predicción del precio del Bitcoin",
      "tipo": "regresion",
      "comandos": ["precio del bitcoin", "bitcoin manana", "tipo de cambio del bitcoin"],
      "entrenado": false
    }
  ]
}
```

`tipo` ∈ `"regresion" | "clasificacion" | "recomendacion"`.

---

## 3. Modelos de ML

Cada modelo expone el mismo par de endpoints bajo `/api/modelos/{slug}`. Los `slug` válidos están en
[`modelos_spec.md`](modelos_spec.md).

### `GET /api/modelos/{slug}/info`

Metadatos del modelo más las métricas de evaluación del último entrenamiento.

**200**
```json
{
  "id": "modelo_02_autos",
  "slug": "autos",
  "nombre": "Predicción del precio de un automóvil",
  "tipo": "regresion",
  "comandos": ["precio de un auto", "cuánto vale mi carro"],
  "entrenado": true,
  "metricas": { "r2": 0.95, "mae": 0.61, "rmse": 0.98 },
  "entrada_ejemplo": { "year": 2014, "present_price": 5.59, "...": "..." },
  "esquema_entrada": {
    "type": "object",
    "required": ["year", "present_price", "..."],
    "properties": {
      "year": { "type": "integer", "minimum": 1990, "maximum": 2030 },
      "fuel_type": { "type": "string", "enum": ["Petrol", "Diesel", "CNG"] }
    }
  }
}
```

- `metricas` es `null` si el modelo no está entrenado.
- `entrada_ejemplo` sirve para prellenar el formulario del modelo en la interfaz.
- `esquema_entrada` es el JSON Schema del cuerpo de `/predecir` (generado desde la clase `Entrada` del
  `router.py`). La interfaz construye el formulario de cada modelo a partir de él, sin código propio por modelo.

### `POST /api/modelos/{slug}/predecir`

**Cuerpo:** objeto JSON plano con las características de entrada del modelo. El esquema exacto de cada
modelo se documenta en [`modelos_spec.md`](modelos_spec.md) y en `/docs`.

**200**
```json
{
  "modelo": "autos",
  "prediccion": 3.48,
  "unidad": "lakhs INR",
  "probabilidades": null,
  "texto": "El precio de reventa estimado del vehículo es de 3.48 lakhs de rupias indias, unas 348 000 rupias, alrededor del 62 por ciento de su precio de agencia."
}
```

| Campo            | Tipo                       | Notas                                                         |
|------------------|----------------------------|---------------------------------------------------------------|
| `modelo`         | string                     | `slug` del modelo                                             |
| `prediccion`     | number \| string \| array  | Valor numérico (regresión), clase (clasificación) o lista (recomendación) |
| `unidad`         | string \| null             | Unidad del valor predicho, si aplica                          |
| `probabilidades` | object \| null             | Solo clasificación: `{ "clase": probabilidad }`               |
| `texto`          | string                     | Frase lista para que JARVIS la lea en voz alta                |

**Errores:** 422 (entrada inválida), 503 (modelo no entrenado).

---

## 4. Asistente de voz (`features/asistente_voz`)

### `POST /api/voz/transcribir`

Convierte audio a texto con el proveedor de `PROVEEDOR_VOZ` (§1.4): **Azure AI Speech** (REST de audio corto,
`format=detailed`), el **modelo CTC propio** (Etapa 2) o el mock. El frontend recibe lo mismo con cualquiera.
El backend convierte siempre el audio a WAV PCM 16 kHz mono antes de pasarlo al proveedor.

**Cuerpo:** `multipart/form-data`

| Campo    | Tipo   | Requerido | Notas                                   |
|----------|--------|-----------|-----------------------------------------|
| `audio`  | file   | sí        | `audio/wav` (PCM 16 kHz mono, preferido), `audio/webm` u `audio/ogg` |
| `idioma` | string | no        | BCP-47, por defecto `es-CR`             |

**200**
```json
{
  "texto": "jarvis precio del bitcoin para mañana", "confianza": 0.93, "idioma": "es-CR",
  "proveedor": "azure", "duracion_s": 2.4, "latencia_ms": 812.5
}
```

- Si no se entendió nada (silencio o ruido), `texto` es `""` y `confianza` es `0` (no es error).
- `duracion_s`: duración del audio; `latencia_ms`: tiempo de la transcripción en el servidor (sin la conversión ni la subida).

**Errores:** 400 (audio vacío o ilegible), 413 (más de 5 MB o de 15 s), 415 (formato), 501 (sin credenciales de
Azure Speech), 502 (falla del proveedor), 503 (`propio` sin modelo descargado).

### `GET /api/voz/info` (Etapa 2)

Proveedor activo y métricas del modelo propio (si existe).

**200**
```json
{
  "proveedor": "propio",
  "proveedores": ["azure", "propio", "mock"],
  "modelo": { "nombre": "xlsr_ctc", "disponible": true, "wer_val": 0.31, "cer_val": 0.12 },
  "max_duracion_s": 15
}
```

- `modelo` describe el modelo propio aunque el proveedor activo sea otro; sin modelo entrenado, `disponible` es
  `false` y `wer_val` / `cer_val` son `null`.

### `POST /api/asistente/comando`

Interpreta un texto (transcrito o escrito) y lo asocia a un modelo de ML.

**Cuerpo**
```json
{ "texto": "JarvisTEC precio del bitcoin para mañana", "emocion": "tristeza" }
```

| Campo     | Tipo           | Requerido | Notas                                                                 |
|-----------|----------------|-----------|-----------------------------------------------------------------------|
| `texto`   | string         | sí        | Texto transcrito o escrito                                            |
| `emocion` | string \| null | no        | Última `emocion_dominante` detectada por §5 (una de sus 8 claves)     |

**200**
```json
{
  "reconocido": true,
  "modelo": "bitcoin",
  "parametros": { "dias_adelante": 1 },
  "emocion": "tristeza",
  "respuesta_texto": "Te noto algo decaído; vamos a ver si el bitcoin te da una buena noticia. Consultando el modelo de predicción del precio del Bitcoin."
}
```

- Si `reconocido` es `false`, `modelo` es `null` y `respuesta_texto` explica que no se entendió el comando.
- **Decisión según la emoción** (enunciado: "el sistema interpretará el rostro y la voz del usuario y
  tomará una decisión"): si llega `emocion`, `respuesta_texto` adapta el tono a esa emoción y `emocion`
  la devuelve tal cual. Si no llega, `emocion` es `null` y la respuesta es neutral.
- El frontend usa `modelo` + `parametros` para llamar a `POST /api/modelos/{slug}/predecir`.
  Si `parametros` completa el `esquema_entrada` (o el modelo no requiere entrada, como las series de
  tiempo), la predicción se **ejecuta de inmediato**; si no, se abre el formulario del modelo prellenado.
- La asociación texto → modelo usa la lista `comandos` de cada modelo (ver `GET /api/modelos`).
- `parametros` solo lleva campos del `esquema_entrada` del modelo que el texto menciona: `dias_adelante` (bitcoin, sp500),
  `simbolo` (sp500), `region`, `tipo` y `fecha` (aguacate, p. ej. "precio del aguacate orgánico en Boston el 15 de marzo
  de 2018" → `{"region": "Boston", "tipo": "organic", "fecha": "2018-03-15"}`) y `tipo` (vino, "tinto" → `red`).

---

## 5. Visión facial (`features/vision_facial`)

### `POST /api/vision/emocion`

Detecta rostros en un frame de la cámara y estima la emoción de cada uno. Proveedor según `PROVEEDOR_VISION` (§1.4):
`azure_gemini` (detección con **Azure Face** y emoción con la **API de Gemini** sobre el recorte del rostro), `propio`
(detector YuNet + clasificador de expresión entrenado por el equipo, Etapa 2) o `mock`. El proveedor no cambia la forma
de la respuesta.

**Cuerpo:** `multipart/form-data`

| Campo    | Tipo | Requerido | Notas                    |
|----------|------|-----------|--------------------------|
| `imagen` | file | sí        | `image/jpeg` o `image/png` |

**200**
```json
{
  "cantidad": 1,
  "proveedor": "azure_gemini",
  "latencia_ms": 640.3,
  "rostros": [
    {
      "rectangulo": { "x": 120, "y": 80, "ancho": 160, "alto": 160 },
      "emocion_dominante": "felicidad",
      "clasificado": true,
      "puntajes": {
        "felicidad": 0.91, "tristeza": 0.01, "enojo": 0.0, "sorpresa": 0.05,
        "miedo": 0.0, "desprecio": 0.0, "disgusto": 0.0, "neutral": 0.03
      }
    }
  ]
}
```

- Las claves de `puntajes` son fijas (las 8 de arriba), cada una en [0, 1]; si el proveedor no entrega alguna,
  su valor es `0.0`, y si todas son 0, `neutral` es `1.0`. El modelo propio clasifica 4 de ellas (felicidad,
  tristeza, sorpresa, neutral); las otras 4 valen `0.0`.
- `rostros` va de izquierda a derecha de la imagen. Solo los 3 primeros se clasifican; del 4.º en adelante,
  `neutral` = 1.0 y `clasificado` = `false`. `clasificado` también es `false` si el proveedor no devolvió puntajes
  para ese rostro: el frontend no debe tomar esa emoción como observada.
- Si no hay rostros: `cantidad = 0`, `rostros = []` (no es error).

**Errores:** 400 (imagen vacía o ilegible), 413 (más de 10 MB; con `propio`, también más de 25 megapíxeles), 415 (formato), 501 (sin credenciales de Azure Face
o de Gemini), 502 (falla del proveedor), 503 (`propio` sin modelo descargado). Si se agotó la cuota gratuita de
Gemini, el 502 trae `detalle: {"motivo": "cuota"}`.

### `POST /api/vision/clasificar` (Etapa 2)

Clasifica una imagen con un modelo propio (o el mock). Es la tarea de clasificación de imágenes del enunciado y la que
permite comparar los dos modelos de transfer learning sobre la misma imagen.

**Cuerpo:** `multipart/form-data`

| Campo             | Tipo    | Requerido | Notas                                                                          |
|-------------------|---------|-----------|--------------------------------------------------------------------------------|
| `imagen`          | file    | sí        | `image/jpeg` o `image/png`                                                     |
| `modelo`          | string  | no        | Uno de `GET /api/vision/modelos`; por defecto, su `predeterminado`             |
| `recortar_rostro` | boolean | no        | `true` por defecto: detecta el rostro más grande y clasifica su recorte. `false` si la imagen ya es un recorte |

**200**
```json
{
  "modelo": "mobilenet_v3",
  "proveedor": "propio",
  "rostro": { "x": 120, "y": 80, "ancho": 160, "alto": 160 },
  "clase": "felicidad",
  "confianza": 0.91,
  "puntajes": { "felicidad": 0.91, "tristeza": 0.02, "sorpresa": 0.04, "neutral": 0.03 },
  "latencia_ms": 31.2
}
```

- `puntajes` tiene las clases del modelo (`clases` de `GET /api/vision/modelos`), en ese orden, y suman 1.
- Con `recortar_rostro=true` y sin rostro: `rostro`, `clase` y `confianza` son `null` y `puntajes` es `{}` (no es error).
- Con `recortar_rostro=false`, `rostro` es `null`.

- `proveedor` es el **efectivo**: `mock` con `PROVEEDOR_VISION=mock` y `propio` en los demás casos, también con
  `azure_gemini` (Azure Face y Gemini no clasifican: la clasificación la hacen siempre los modelos propios). Lo mismo
  vale para `/video`, `/modelos` y la latencia de `GET /api/metricas/latencia`.

**Errores:** 400, 413, 415 (como `/emocion`; 413 también si la imagen pasa de 25 megapíxeles), 404 (`modelo` inexistente), 503 (sin modelos propios descargados y
`PROVEEDOR_VISION` distinto de `mock`).

### `POST /api/vision/video` (Etapa 2)

Clasifica un video cuadro a cuadro (rostro más grande de cada cuadro) y mide el rendimiento.

**Cuerpo:** `multipart/form-data`

| Campo    | Tipo    | Requerido | Notas                                                                  |
|----------|---------|-----------|------------------------------------------------------------------------|
| `video`  | file    | sí        | `video/mp4` o `video/webm`                                             |
| `modelo` | string  | no        | Como en `/clasificar`                                                  |
| `cada_n` | integer | no        | Procesa uno de cada `n` cuadros (≥ 1; por defecto 1, todos los cuadros) |

**200**
```json
{
  "modelo": "mobilenet_v3",
  "proveedor": "propio",
  "fps_origen": 30.0,
  "frames_total": 90,
  "frames_procesados": 90,
  "fps_inferencia": 27.4,
  "latencia_ms_media": 36.5,
  "cuadros": [
    { "indice": 0, "t_seg": 0.0, "rostro": { "x": 120, "y": 80, "ancho": 160, "alto": 160 }, "clase": "neutral", "confianza": 0.82 },
    { "indice": 1, "t_seg": 0.033, "rostro": null, "clase": null, "confianza": null }
  ],
  "resumen": { "neutral": 61, "felicidad": 28, "sin_rostro": 1 }
}
```

- `fps_inferencia` = cuadros procesados / segundos de inferencia (detección + clasificación, sin decodificar el video).
  El enunciado exige ≥ 5 en el equipo de la demostración.
- `cuadros` va en orden de `indice`; la interfaz reproduce el video y muestra la etiqueta del cuadro según `t_seg`.

**Errores:** 400 (video vacío o ilegible), 404, 413 (más de 100 MB, más de 3000 cuadros o más de 1920 × 1080), 415, 422 (`cada_n` < 1), 503 (como `/clasificar`).

### `GET /api/vision/modelos` (Etapa 2)

Modelos propios de visión disponibles y sus métricas de prueba (de su `metricas.json`).

**200**
```json
{
  "proveedor": "propio",
  "predeterminado": "efficientnet_b0",
  "modelos": [
    {
      "nombre": "mobilenet_v3", "arquitectura": "MobileNetV3-Large", "disponible": true,
      "clases": ["felicidad", "tristeza", "sorpresa", "neutral"],
      "metricas": { "accuracy": 0.86, "f1_macro": 0.85, "f1_macro_validacion": 0.84, "ms_por_imagen": 18.4 },
      "advertencia": null, "motivo": null
    },
    {
      "nombre": "efficientnet_b0", "arquitectura": "EfficientNet-B0", "disponible": true,
      "clases": ["felicidad", "tristeza", "sorpresa", "neutral"],
      "metricas": { "accuracy": 0.88, "f1_macro": 0.87, "f1_macro_validacion": 0.86, "ms_por_imagen": 41.0 },
      "advertencia": null, "motivo": null
    }
  ]
}
```

- `disponible` es `false` si existe su `metricas.json` pero el modelo no se puede usar; `motivo` dice por qué (falta
  `modelo.onnx` u otro archivo del contrato, un JSON ilegible o un `preproceso.json` incompleto), o es `null`. Una
  carpeta dañada no rompe el catálogo ni a los demás modelos; pedirla por nombre responde 503 con el `motivo`.
- `advertencia`: texto si el modelo es de desarrollo (p. ej. entrenado con FER-2013; sus cifras no son del conjunto
  propio), o `null`. Una carpeta `*_desarrollo` siempre la trae, aunque su `metricas.json` no la tenga. La interfaz debe
  mostrarla, también en la comparación de modelos.
- `predeterminado`: el disponible **sin advertencia** con mayor `f1_macro_validacion` (la prueba no se usa para elegir);
  un modelo con `f1_macro_validacion: null` no puede serlo.
  Es el que usan `/clasificar`, `/video` y `/emocion` (con `propio`) cuando no se indica `modelo`.
- Sin modelos propios, o solo con modelos de desarrollo o sin F1 de validación: `predeterminado: null`; las llamadas sin `modelo` responden 503
  `MODELO_NO_ENTRENADO`, y un modelo de desarrollo solo se usa si se pide por su nombre.

---

## 6. Variables de entorno (`backend/.env`)

| Variable                          | Uso                                         |
|-----------------------------------|---------------------------------------------|
| `AZURE_FACE_ENDPOINT`             | Endpoint del recurso Azure AI Face          |
| `AZURE_FACE_KEY`                  | Clave del recurso Azure AI Face             |
| `AZURE_SPEECH_KEY`                | Clave del recurso Azure AI Speech (voz a texto, §4) |
| `AZURE_SPEECH_REGION`             | Región del recurso Azure AI Speech (p. ej. `centralus`) |
| `GEMINI_API_KEY`                  | Clave de la API de Gemini (Google AI Studio, plan gratuito; emoción, §5) |
| `GEMINI_MODELO`                   | Modelo de Gemini para la emoción (p. ej. `gemini-3.5-flash-lite`) |
| `CORS_ORIGENES`                   | Orígenes permitidos, separados por coma     |
| `PROVEEDOR_VOZ`                   | `azure` (por defecto), `propio` o `mock` (§1.4) |
| `PROVEEDOR_VISION`                | `azure_gemini` (por defecto), `propio` o `mock` (§1.4) |

Ver `backend/.env.example`. El archivo `.env` **nunca** se sube a git.

---

## 7. Historial de cambios

| Fecha      | Autor | Cambio                         |
|------------|-------|--------------------------------|
| 2026-10-03 | —     | Versión inicial del contrato   |
| 2026-10-03 | —     | Modo escritorio (PyWebView, mismo origen) y regla de mocks |
| 2026-10-03 | —     | `esquema_entrada` en `/info`; `emocion` en `/api/asistente/comando` (decisión según la emoción) |
| 2026-10-12 | Dev B | §4: voz a texto con Azure AI Speech (Google exige prepago); `texto: ""` si no se entiende; 501 sin credenciales. §6: `AZURE_SPEECH_*` |
| 2026-10-12 | Dev B | §5: emoción con Gemini sobre el recorte del rostro (Cloud Vision exige prepago); orden y límite de 3 rostros; 501; 502 con `motivo: "cuota"`. §6: `GEMINI_*` en lugar de `GOOGLE_APPLICATION_CREDENTIALS` |
| 2026-11-21 | Dev 1 y Dev 2 | **v0.2 (Etapa 2).** §1.1: 413 `ARCHIVO_DEMASIADO_GRANDE`; 503 también para modelos propios. §1.3 límites y validación de subidas. §1.4 proveedores intercambiables. §2: `GET /api/metricas/latencia`. §4: `proveedor`, `duracion_s`, `latencia_ms` en `/transcribir`; `GET /api/voz/info`. §5: `proveedor`, `latencia_ms` y `clasificado` en `/emocion`; `POST /api/vision/clasificar`, `POST /api/vision/video`, `GET /api/vision/modelos`. §6: `PROVEEDOR_*`. Los campos nuevos son aditivos: un cliente de la v0.1 sigue funcionando |
| 2026-11-21 | Dev 1 | **v0.2.1.** §5 `GET /api/vision/modelos`: `advertencia` y `metricas.f1_macro_validacion` por modelo; el predeterminado se elige por validación y nunca es un modelo de desarrollo (`advertencia` o carpeta `*_desarrollo`) ni uno sin F1 de validación (auditoría A1). Aditivo |
| 2026-11-22 | Dev 1 | **v0.2.2.** §5 `/clasificar`, `/video` y `/modelos`: `proveedor` es el efectivo (`propio` también con `azure_gemini`, que no clasifica); la latencia se registra igual (auditoría A2). Aclaración: el valor por defecto de `modelo` es el `predeterminado` |
| 2026-11-22 | Dev 1 | **v0.2.3.** §5: 413 también para imágenes de más de 25 megapíxeles (`/clasificar`, `/emocion` con `propio`) y videos de más de 3000 cuadros o más de 1920 × 1080 (auditoría A3 y A6) |
| 2026-11-22 | Dev 1 | **v0.2.4.** §5 `GET /api/vision/modelos`: `motivo` por modelo cuando `disponible` es `false`; una carpeta dañada ya no da 500 (auditoría M8). Aditivo |
