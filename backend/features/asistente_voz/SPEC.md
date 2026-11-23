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
  la carpeta entera no se versiona, va al Release) y `mock`. Todos reciben WAV PCM 16 kHz mono: el router convierte antes
  (`speech.a_wav_16k_mono`).
- El endpoint es `def` (no `async def`) para no bloquear la API mientras ffmpeg o el proveedor trabajan.
- Límites: 5 MB y 15 s (413); los primeros bytes deben corresponder al tipo declarado (400).
- `GET /api/voz/info` informa el proveedor activo y el WER/CER de validación del modelo propio.
- Otras tareas del modelo propio (en el backlog): corrección contra los comandos (A-04, hecha: ver abajo) y palabra de activación (A-06, opcional).

### Transcriptor propio (A-05)

`TranscriptorPropio` usa el modelo B de `entrenamiento_voz/` (XLS-R 300M ajustado con CTC, semilla 0, A-03), exportado con
`python entrenamiento_voz/exportar.py`. Ese script solo escribe los archivos si ONNX Runtime da **las mismas 20
transcripciones de validación** que PyTorch (CER 0.0936, WER 0.4605).

- **Inferencia:** WAV → muestras en [-1, 1) → media cero y varianza uno (igual que al entrenar) → ONNX Runtime en la CPU →
  decodificación voraz de CTC (índice 0 = blank). El parámetro `idioma` se ignora: el modelo solo conoce el español con
  que se entrenó.
- **Confianza:** el promedio de la probabilidad del símbolo elegido en los cuadros que emiten una letra o un espacio. Los
  cuadros de blank, que son la mayoría y casi siempre seguros, la inflarían. **No está calibrada:** una transcripción mala
  también puede dar 0.94, así que no sirve para decidir si se entendió.
- **Carga:** con `PROVEEDOR_VOZ=propio`, el `lifespan` del router (A-08) carga el modelo (1.2 GB, de 1.3 a 4 s) en un hilo
  aparte al arrancar el servidor, y queda en memoria. Sin esa precarga, la primera transcripción esperaba la carga; con
  ella, la primera tardó 0.74 s. Si la precarga falla, la app sigue y la petición responde el 503 con su causa. Si llega
  una petición mientras se carga, espera al mismo cerrojo y no se carga dos veces.
- **Errores:** si falta un archivo, el ONNX está dañado, el featurizador no es la onda a 16 kHz o no está `onnxruntime`,
  responde 503 `MODELO_NO_ENTRENADO`, con la causa en `detalle`. Un audio de menos de 400 muestras (25 ms, menos que la
  primera convolución) da `texto: ""` sin llamar al modelo.
- **Latencia** (equipo de la demo: Windows 11, AMD de 16 hilos, solo CPU; `latencia_ms` del endpoint, 10 medidas después de
  2 de calentamiento, con el modelo ya cargado):

  | Audio | Mediana | p95 |
  |---|---|---|
  | 5 s | 0.49 s | 0.50 s |
  | 15 s (el máximo permitido) | 1.67 s | 1.72 s |

  Cumple el límite de 5 s para 5 s de audio unas 10 veces por debajo. Incluso la primera petición, que también carga el
  modelo, queda en 1.8 s para 4.3 s de audio.
- **Otra voz:** la muestra `muestras/comando_bitcoin.wav` es una voz sintética, distinta de la única voz con que se entrenó.
  Sale "sar bte deseprecio del bitcoin paramanana" y A-04 no la reconoce como comando: "deseprecio del bitcoin" se parece
  0.82 a "precio del bitcoin", por debajo de 0.85. Es la limitación de un solo hablante (`entrenamiento_voz/SPEC.md`), que
  `test_modelo_real_transcribe_la_muestra` deja registrada. Esa prueba solo corre si el modelo está descargado.

### Corrección contra los comandos (A-04)

El modelo propio va a transcribir con errores ("presio del bitcon"). `comandos.py` busca primero la frase de comando más
larga **como palabras completas** (antes bastaba con que apareciera dentro de otra palabra: "embolsado" activaba el S&P 500)
y, si ninguna aparece, la más parecida a un tramo de palabras seguidas del texto:

- **Similitud** = 1 − distancia de edición (Levenshtein: letras a insertar, borrar o cambiar) / largo de la más larga.
- El tramo tiene una palabra más o menos que el comando, porque el reconocedor puede separar o juntar palabras ("bit coin").
- Se acepta si la similitud llega a `UMBRAL_SIMILITUD` = **0.85**; con empate gana el comando más largo. La coincidencia
  exacta siempre gana a la aproximada. Los parámetros se siguen leyendo del texto tal como llegó.
- Dos comandos de modelos distintos se parecen como mucho 0.68 ("precio de un auto" / "precio de la accion"), así que un
  error no puede cambiar un comando por el de otro modelo (lo vigila una prueba).

**Acierto de intención** (`intencion.py`): fracción de transcripciones que llevan al mismo modelo (y a los mismos parámetros)
que lo que se dijo de verdad; una frase que no es comando acierta si no activa ningún modelo. Es la métrica que importa a la
app: con 100 audios el WER va a ser alto, pero el asistente funciona si "bitcon" llega igual al modelo de bitcoin. En A-02 y
A-03 se calcula con las transcripciones reales de la validación.

**Elección del umbral** (`experimento_intencion.py` → `experimento_intencion.json`): las 100 frases de
`entrenamiento_voz/frases.txt` más 30 frases que no son comandos (con trampas como "la bola" o "un chur", a una letra de
"bolsa" y "churn"), con errores simulados (cambios con confusiones fonéticas como c/s y b/v, borrados e inserciones) en 5,
10 y 20 % de los caracteres, 10 repeticiones. El umbral se eligió **solo con entrenamiento**: el de mayor acierto entre los
que no tienen falsos positivos, porque ejecutar un modelo que nadie pidió es peor que pedir que se repita. El primer
criterio (solo el acierto) elegía 0.70, con 3–12 % de falsos positivos en entrenamiento y 9–18 % en validación.

| Validación (35 frases: 20 comandos y 15 que no lo son) | 5 % de errores | 10 % | 20 % |
|---|---|---|---|
| Solo coincidencia exacta (Etapa 1) | 0.637 | 0.523 | 0.440 |
| Umbral 0.85: acierto de modelo | **0.946** | **0.829** | **0.554** |
| Umbral 0.85: modelo y parámetros | 0.851 | 0.746 | 0.517 |
| Umbral 0.85: falsos positivos | 0 | 0 | 0 |

En ningún caso un comando se confundió con el de otro modelo: los fallos son comandos que no se reconocen. Con 0.85, los
comandos de 6 letras o menos ("bolsa", "churn", "sp500") solo se aceptan exactos (1 error ya baja de 0.85), y deletrear una
sigla ("a c v") no se corrige. Los errores simulados son una aproximación: el acierto con las transcripciones reales se
medirá en A-02/A-03.

**Control de mutaciones** (24 cambios a `comandos.py` e `intencion.py`): todos los detecta alguna prueba salvo 3 equivalentes,
que se declaran en vez de forzarse: el atajo que salta tramos cuyo largo ya impide llegar al umbral, la coincidencia exacta
antes de la aproximada (la aproximada encuentra el mismo comando con similitud 1.0) y `>` frente a `>=` al comparar un número
aleatorio con la tasa de error.

### Criterios de aceptación (Etapa 2)

- [x] Proveedores intercambiables con `mock` y `propio` (503 sin modelo) probados en `test_proveedores_voz.py`
- [x] `proveedor`, `duracion_s` y `latencia_ms` en la respuesta; límites de 5 MB y 15 s probados en el borde
- [x] `GET /api/voz/info` con y sin `metricas.json`
- [x] `TranscriptorPropio` transcribe con el modelo ONNX (A-05) en < 5 s en el equipo de la demo (0.49 s para 5 s de audio, 2026-11-23)
- [x] Coincidencia aproximada de comandos con métrica de intención (A-04): `test_correccion_comandos.py` con los errores del
      backlog ("bitcon", "aguacte"), umbral en su borde y frases que no son comandos; las pruebas de la Etapa 1 siguen pasando
