# SPEC — Asistente de voz

> **Responsable:** Dev B · **Contrato:** [`specs/api_rest_spec.md`](../../../specs/api_rest_spec.md) §4 ·
> **Trazabilidad:** [`specs/alcance_spec.md`](../../../specs/alcance_spec.md) (A2, A4 y "tomará una decisión")

## Objetivo

Agente inteligente que **recibe audio, lo convierte a texto y ejecuta la instrucción** (alcance A2). Además,
asocia comandos con los 10 modelos (A4) y adapta su respuesta a la emoción detectada por la cámara.

## Endpoints

| Endpoint                         | Archivo                   | Estado |
|----------------------------------|---------------------------|--------|
| `POST /api/voz/transcribir`      | `router.py` → `speech.py` | Azure AI Speech (REST de audio corto); 501 sin credenciales |
| `POST /api/asistente/comando`    | `router.py` → `comandos.py` | Modelo, parámetros (`dias_adelante`, `simbolo`, `region`, `tipo`, `fecha`) y tono según la emoción |

## Proveedor: Azure AI Speech (decidido el 2026-10-12)

Google Cloud Speech-to-Text exige activar la facturación con un prepago que el equipo no puede pagar; Azure AI
Speech tiene un plan gratuito (F0, 5 horas de audio al mes) y el contrato §4 ya admitía "o Azure Speech", así
que el frontend no cambia. Se usa la **REST de audio corto** (hasta 60 s; la interfaz corta a los 15 s):

`POST https://{AZURE_SPEECH_REGION}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1?language={idioma}&format=detailed`

| Audio recibido | Qué se envía a Azure |
|----------------|----------------------|
| `audio/wav` PCM 16 kHz mono 16 bits (lo que graba la interfaz) | Tal cual (`audio/wav; codecs=audio/pcm; samplerate=16000`) |
| Otro WAV, o `audio/webm` (respaldo de `MediaRecorder`) | Convertido a WAV PCM 16 kHz mono con el ffmpeg de `imageio-ffmpeg` |
| `audio/ogg` | Tal cual (`audio/ogg; codecs=opus`) |

- `format=detailed` devuelve `NBest[0].Confidence`, que es la `confianza` del contrato; el texto es `NBest[0].Display`.
- Idioma por defecto `es-CR` (Azure lo soporta en voz a texto: verificado con el audio de `muestras/`).
- `NoMatch` o `InitialSilenceTimeout` (no se entendió nada) → `texto: ""`, `confianza: 0` (no es error).
- Sin `AZURE_SPEECH_KEY` o `AZURE_SPEECH_REGION` → 501. Clave rechazada, error de Azure, de red o más de
  15 s sin respuesta → `ApiError(502, "SERVICIO_EXTERNO", …)`.
- `muestras/comando_bitcoin.wav` es voz sintética generada con Azure (voz `es-CR-JuanNeural`), sin derechos de terceros.

## Tono según la emoción (regla de decisión del agente)

Determinista: la emoción elige una frase de apertura y el resto de la respuesta es igual. Sin emoción → neutral.

| Emoción | Tono | Apertura |
|---------|------|----------|
| `felicidad` | Entusiasta | «¡Qué buena energía! Con gusto.» |
| `tristeza` | Empático | «Te noto algo decaído; vamos a ver si te traigo una buena noticia.» |
| `enojo` | Breve y calmado | «Entendido.» |
| `sorpresa` | Curioso | «¡Veamos qué dicen los datos!» |
| `miedo` | Tranquilizador | «Tranquilo, vamos paso a paso.» |
| `desprecio` | Sobrio | «Muy bien, a lo concreto.» |
| `disgusto` | Directo | «De acuerdo, vamos directo al dato.» |
| `neutral` / sin emoción | Neutral | (ninguna) |

## Tareas

1. **Transcripción (`speech.py`)** con Azure AI Speech (ver "Proveedor" arriba). Credenciales en `backend/.env`.
2. **Extracción de parámetros (`comandos.py`)**: llenar `parametros` con lo que el texto permite deducir,
   usando los nombres de campo del `esquema_entrada` de cada modelo. Mínimo:
   - "mañana" → `dias_adelante: 1`, "pasado mañana" → 2, "en N días" → N, con N en cifras o en palabras ("en tres días").
     Solo si el `esquema_entrada` del modelo tiene `dias_adelante` (bitcoin, sp500).
   - Nombre de empresa o símbolo → `simbolo` (sp500): un valor del `enum` del esquema ("msft") o un alias de
     `ALIAS_SIMBOLOS` del router del modelo ("microsoft" → `MSFT`).
   - Región y tipo (aguacate) y tipo (vino), igual que `simbolo`: un valor del `enum` o un alias de `ALIAS_REGIONES` /
     `ALIAS_TIPOS` del router ("nueva york" → `NewYork`, "orgánico" → `organic`, "tinto" → `red`). Si se dicen varios, gana
     el más largo ("oeste de texas" → `WestTexNewMexico`, no `West`).
   - Fecha (campos con `format: date`, aguacate): "15 de marzo de 2018" → `2018-03-15`; sin año, el actual; sin día
     ("en junio del 2017"), el 15; "hoy", "mañana", "pasado mañana" y "en N días" cuentan desde hoy. Una fecha
     imposible ("31 de febrero") no se envía.
3. **Decisión según la emoción**: si llega `emocion`, adaptar `respuesta_texto` con una tabla
   emoción → tono (p. ej. tristeza → empático, enojo → breve y calmado, felicidad → entusiasta). Debe ser
   determinista y estar probado. En el documento se describe como la regla de decisión del agente.
4. **Catálogo de comandos**: sale de `GET /api/modelos` (`comandos` de cada modelo); no duplicarlo aquí.

## Diseño del agente (para el documento)

Describir con PEAS (Russell & Norvig):
- **Rendimiento:** comandos correctamente interpretados y ejecutados; tiempo de respuesta.
- **Entorno:** usuario hablando frente al computador (ruido, acento costarricense).
- **Actuadores:** respuesta en pantalla y voz sintetizada; ejecución del modelo de ML.
- **Sensores:** micrófono (más la emoción que entrega la cámara).
- **Tipo de agente:** reflejo basado en modelo (reglas comando → acción, con el estado de la emoción).

## Criterios de aceptación

- [x] Un audio real en español se transcribe (prueba de integración con un audio de muestra en `muestras/`,
      marcada con `skip` si no hay credenciales)
- [x] "JarvisTEC precio del bitcoin para mañana" → `modelo: "bitcoin"`, `parametros: {"dias_adelante": 1}`
- [x] La misma orden con `emocion: "tristeza"` y con `"felicidad"` produce respuestas distintas
- [x] Formato inválido → 415; audio vacío → 400; emoción desconocida → 422
- [x] Las 4 pruebas anteriores están en `test_asistente.py`, más Azure simulado (éxito, `NoMatch`, 401 → 502,
      conversión de webm) y sin credenciales → 501

## Etapa 2: modelo CTC propio (Dev 2)

Contrato v0.2 (`specs/api_rest_spec.md` §1.3, §1.4 y §4). Plan y tareas: `specs/etapa2/backlog.md` (A-01 a A-06).

- **Proveedores** (`proveedores.py`, `PROVEEDOR_VOZ`): `azure` (por defecto mientras no exista el modelo propio),
  `propio` (modelo CTC en `modelos/ctc/`: `modelo.onnx`, `vocabulario.json`, `featurizador.json`, `metricas.json`;
  los `.onnx` no se versionan) y `mock`. Todos reciben WAV PCM 16 kHz mono: el router convierte antes (`speech.a_wav_16k_mono`).
- El endpoint es `def` (no `async def`) para no bloquear la API mientras ffmpeg o el proveedor trabajan.
- Límites: 5 MB y 15 s (413); los primeros bytes deben corresponder al tipo declarado (400).
- `GET /api/voz/info` informa el proveedor activo y el WER/CER de validación del modelo propio.
- Otras tareas del modelo propio (opcionales, en el backlog): corrección contra los comandos (A-04) y palabra de activación (A-06).

### Criterios de aceptación (Etapa 2)

- [x] Proveedores intercambiables con `mock` y `propio` (503 sin modelo) probados en `test_proveedores_voz.py`
- [x] `proveedor`, `duracion_s` y `latencia_ms` en la respuesta; límites de 5 MB y 15 s probados en el borde
- [x] `GET /api/voz/info` con y sin `metricas.json`
- [ ] `TranscriptorPropio` transcribe con el modelo ONNX (A-05) en < 5 s en el equipo de la demo
- [ ] Coincidencia aproximada de comandos con métrica de intención (A-04)
