# Auditoría de `main` (2026-11-21, commit `1308a78`)

Alcance: backend (core, servicios de voz y visión, métricas, los 10 modelos), frontend, `entrenamiento_vision/`,
`entrenamiento_voz/`, herramientas, CI, documentación y entrega. Solo lectura: no se cambió código.

**Método.** Se ejecutaron pruebas, lint, build y `npm audit`. Cuatro revisiones independientes cubrieron backend,
modelos de ML, frontend y entrenamiento/CI/documentación. Los hallazgos de prioridad alta y crítica se volvieron a
comprobar contra el código. La columna **Estado** indica:

- **V**: verificado en el código o con un comando.
- **P**: plausible; el razonamiento es sólido, pero no se reprodujo.

## Estado de las verificaciones automáticas

| Verificación | Resultado |
|---|---|
| `cd backend && pytest -q` (suite completa, con `reproduce`) | 971 pasan, 5 omitidas, 15 warnings (8 min 36 s) |
| `pytest entrenamiento_vision` (venv / venv-vision) | 75 pasan, 3 omitidas / 108 pasan, 1 omitida |
| `ruff check backend herramientas entrenamiento_vision entrenamiento_voz` | Sin hallazgos |
| `npm test` (vitest) | 14 archivos, 141 pruebas pasan |
| `npm run lint` (oxlint), `npm run build` | Sin errores; bundle JS de 316 kB (102 kB gzip) |
| `npm audit --omit=dev` | 0 vulnerabilidades |
| LaTeX (`docs_paper/`) | **No compilado**: no hay `pdflatex` en la máquina |

**Lo que está bien.** Ninguna revisión encontró fuga de información, selección con la prueba ni imputación fuera del
`Pipeline` en los 10 modelos. Las cifras de `metricas.json`, los `SPEC.md`, `CLAUDE.md` y los notebooks coinciden.
La partición por persona de visión no tiene fuga y su prueba es correcta. La exportación ONNX tiene paridad ≤ 1e-4.
No hay path traversal en el parámetro `modelo`. Los locks de YuNet y de latencia son correctos. El formato de error
del contrato se cumple en todos los códigos probados. No aparecen secretos en los logs.

---

## Prioridad crítica: comprometen la entrega o la validez de los resultados

| # | Área | Hallazgo | Estado | Acción |
|---|---|---|---|---|
| C1 | Visión | **[Corregido en `main` (PR #45): `recortar.py` + `vision_facial/recorte.py`, con huella del recorte]** **El entrenamiento no recorta el rostro, pero la app sí.** `train.py:63-70` solo redimensiona el cuadro completo (640×480, deformado a 1:1). `proveedores.py:226-228` detecta con YuNet y recorta con margen 0.15 antes de clasificar. Las cifras de prueba no describirían lo que corre en la demo. `exportar.py` escribe `recorte_margen` en `preproceso.json` aunque el entrenamiento no recortó. CLAUDE.md lo lista como pendiente, pero no hay tarea en `backlog.md` y `vision_datos.tex:31-35` afirma que ambos aplican la misma cadena. | V | Agregar un paso que recorte con `rostros.detectar/recortar` antes de entrenar, con una política explícita para fotos sin rostro (descartar y contar). Agregar una prueba que compare ambos preprocesos. Agregar la tarea al backlog. Corregir el texto del paper hasta que sea cierto. |
| C2 | Voz (Dev 2) | **La voz propia no ha empezado en `main`.** `entrenamiento_voz/` solo tiene `SPEC.md` y `DATASET.md`. Los 37 commits de noviembre en `main` son de krd. `PROVEEDOR_VOZ=propio` responde 503. A-01 a A-05 son la ruta crítica: A-05 → A-08 → A-09 (paper y demo). | V (en `main`; puede haber trabajo sin subir) | Confirmar hoy con Dev 2 el estado real. Recortar el alcance (solo el modelo A si hace falta) y fijar el plan B (`azure`/`mock`) para la demo. |
| C3 | Visión | **Datos propios en cero.** `datos/personas.csv` solo tiene el encabezado y no existen `crudos/` ni `manifiesto.csv`. V-02 a V-06 y V-09 están escritos y probados solo con FER-2013. Todo el trabajo con datos reales (captura, recorte, entrenamiento, video y medición en el equipo de la demo) se concentra al final, con la entrega tentativa en la semana 11. | V | Capturar ya: ≥ 6 personas, idealmente ≥ 10 (ver M12), en sesiones separadas. Fijar la fecha del video propio. |

## Prioridad alta: errores reales o riesgos probables antes de la entrega

| # | Área | Hallazgo | Estado | Acción |
|---|---|---|---|---|
| A1 | Visión, API | **[Corregido en `main` (PR #45): predeterminado por validación, sin advertencia y con F1 de validación; `advertencia` en el catálogo]** **Un modelo FER-2013 de desarrollo puede volverse el predeterminado.** `modelos_en_disco()` no filtra la `advertencia` ni `*_desarrollo`, y `predeterminado()` (`proveedores.py:133`) elige el mayor F1 de **prueba**. Con pocas personas, el modelo propio puede salir por debajo de 0.58 y la app usaría FER sin avisar, mostrando sus cifras como reales. | V | Excluir los modelos con `advertencia` salvo con una variable de desarrollo, exponer `advertencia` en `/api/vision/modelos` y elegir el predeterminado por validación. |
| A2 | Visión, API | **[Corregido en `fix/a2-proveedor-efectivo-vision`: `proveedor: "propio"` en `/clasificar`, `/video`, `/modelos` y su latencia]** **`PROVEEDOR_VISION=azure_gemini` (el valor por defecto) clasifica con los ONNX propios, pero etiqueta las respuestas como `azure_gemini`.** El `else` de `clasificador()` (`proveedores.py:260-261`) usa `ClasificadorPropio`, y la latencia se registra bajo `azure_gemini`, lo que contamina la tabla de latencias del paper. El docstring dice lo contrario. | V | Decidirlo en la spec: devolver 501 en `/clasificar` y `/video` con `azure_gemini`, o informar `propio` como proveedor efectivo. |
| A3 | Backend, seguridad | **[Corregido en `fix/a3-a6-limites-imagen-video`: 413 por encima de 25 Mpx, comprobado en la cabecera]** **Bomba de descompresión → 500 y memoria sin tope.** `rostros.abrir` (`rostros.py:33`) no captura `Image.DecompressionBombError`, que hereda de `Exception` y no de `OSError` (comprobado en Pillow 13). Un PNG ≤ 10 MB de más de 178 Mpx da 500. Entre 89 y 178 Mpx decodifica cientos de MB. | V | Capturarla → 400. Bajar `Image.MAX_IMAGE_PIXELS` (~25 M) o validar `imagen.size` antes de `convert`. |
| A4 | Backend, seguridad | **Cualquier página web abierta en el navegador puede hacer POST al backend local.** Solo hay `CORSMiddleware` (`main.py:28`), que impide leer la respuesta pero no enviar. `/api/vision/emocion` y `/api/voz/transcribir` (multipart = "simple request") gastan la cuota de Azure y Gemini. Sin validar `Host`, el DNS rebinding permitiría también leer. Con `JARVIS_HOST=0.0.0.0` queda abierto a la red. | V (código) / P (explotación) | Middleware que responda 403 si `Origin` existe y no es el propio origen ni está en `CORS_ORIGENES`, más `TrustedHostMiddleware` (`127.0.0.1`, `localhost`). |
| A5 | Backend | **El cuerpo completo de una subida se escribe a disco antes de aplicar el límite** (`core/subidas.py:44-46`): python-multipart ya lo volcó a un temporal. Combinado con A4, cualquier sitio puede llenar el disco temporal con un POST de varios GB. | V | Middleware ASGI que rechace con 413 por `Content-Length` > 100 MB y corte el stream si lo supera. |
| A6 | Backend | **[Corregido en `fix/a3-a6-limites-imagen-video`: 413 con más de 3000 cuadros o más de 1920 × 1080; YuNet se bloquea por cuadro, no por video]** **`/api/vision/video` sin tope de cuadros, resolución ni tiempo.** Corre síncrono y, al tomar el `_candado` de YuNet, bloquea también `/clasificar` y `/emocion` durante minutos. Una desconexión del cliente no lo cancela. | V | Máximos de cuadros (p. ej. 5000), resolución y tiempo con 400/413, y reducir el cuadro antes de detectar. |
| A7 | Visión, privacidad | **[Corregido en `fix/a7-privacidad-rostros`: columnas `publicar`, `video` y `figuras`; `errores.png` solo con `figuras=si`; videos ignorados]** **Rostros y video podrían terminar en git o en el paper sin control de consentimiento.** `paper.py` copia `errores.png` (caras reales de la prueba) a `docs_paper/figuras/`, que no está ignorado. `.gitignore` no cubre `*.mp4`, `*.webm` ni `*.mov`. `personas.csv` solo guarda la fecha, mientras `CONSENTIMIENTO.md:25-29` tiene casillas separadas (publicar, video, figuras) que nada hace cumplir. | V | Ignorar `docs_paper/figuras/vision_errores.png` y los videos. Agregar columnas `publicar`, `video` y `figuras` a `personas.csv`, y que `paper.py` y `comparar.py` solo usen imágenes de quienes aceptaron. |
| A8 | Frontend | **La barra Espacio con foco en un botón activa el micrófono y anula el clic** (`BotonMicrofono.jsx:10-11`): `enCampoDeTexto` no excluye `BUTTON`, `A` ni `[role=tab]`. Con teclado no se puede pulsar ningún botón con Espacio, y en el panel de video se graba audio sin querer. | V | Ignorar esos elementos o limitar el atajo al modo asistente. |
| A9 | Frontend, voz | **El corte automático a los 15 s choca con el límite del backend.** `LIMITE_MS = 15000` (`grabadora.js:9`) y el backend rechaza `duracion > 15` (`asistente_voz/router.py:34`). La latencia al detener hace que el WAV pase de 15.0 s → 413 justo en el caso límite. | V (código) / P (que el WAV pase de 15 s) | `LIMITE_MS = 14000` o truncar las muestras a 15 s en `terminar()`. |
| A10 | Frontend | **Carrera en `obtenerStream`** (`flujos/medios.js:48-53`): el stream se guarda después del `await`, así que dos llamadas simultáneas abren dos streams y el primero nunca se detiene (la luz de la cámara queda encendida). | V | Cachear la `Promise` por tipo. |
| A11 | Frontend | **[Corregido en `fix/a11-paneles-cancelar`: `signal` en `solicitar()`, una solicitud a la vez por panel, cancelada al cambiar de archivo o desmontar]** **Una respuesta vieja pisa un estado nuevo** (`PanelVideo.jsx:62-70`, `PanelImagen.jsx:25-35`). CARGAR y GRABAR siguen activos durante un análisis de hasta 180 s, y al terminar los cuadros del video anterior se aplican al nuevo. `clasificarVideo` no se puede cancelar: sigue la subida de hasta 100 MB, el backend sigue gastando CPU y hay `setState` tras desmontar. | V | `AbortController` (o un id de petición) por solicitud; abortar al cambiar de archivo y al desmontar. `solicitar()` debe aceptar un `signal` externo. |
| A12 | Frontend, medición | **El HUD oculto sigue consumiendo CPU y cuota en los modos Imagen y Video.** Siguen corriendo el canvas del núcleo a 60 fps (rAF), la telemetría, el reloj y `useEmocion` (POST a `/api/vision/emocion` cada 15 s). Esto distorsiona el FPS medido para el paper y gasta Gemini. | V (código) / P (coste) | Pasar `activo = modo === 'asistente'` al motor del núcleo y a `useEmocion`. |
| A13 | ML clásico | **Los `.joblib` no guardan las versiones de scikit-learn, numpy ni pandas** (`core/entrenamiento.py:91-94`), y `entrenado` solo comprueba que el archivo exista. Con otra versión instalada, `/api/modelos` dice `entrenado: true` y la primera predicción da 500 o, peor, resultados distintos en silencio. | V | Guardar `versiones=` al entrenar; al cargar, comparar y responder 503 `MODELO_INCOMPATIBLE`. Agregar una prueba que cargue los 10 artefactos. |
| A14 | CI | **[Corregido en `ci/a14-a15-vision-torch-windows`: job `vision-entrenamiento` con torch CPU]** **La CI no prueba el entrenamiento de visión.** No instala torch (`ci.yml:35-37`), así que `test_train.py` y `test_exportar.py` se omiten enteros, y la prueba del manifiesto real se omite porque no existe. Un cambio en `train.py` o `exportar.py` (paridad ONNX, partición) pasa en verde. | V | Agregar un job con torch CPU y `entrenamiento_vision/requirements.txt`, o usar `-rs` y fallar ante omisiones inesperadas. |
| A15 | Plataforma | **[Parcial en `ci/a14-a15-vision-torch-windows`: job `vision-windows`; falta probar en el equipo de la demo]** **Solo se probó en Linux, y la demo será (presumiblemente) en Windows.** La CI corre solo en `ubuntu-latest`. ONNX Runtime, la decodificación de webm con OpenCV y `medir_video` nunca corrieron en Windows, y el FPS que va al paper depende de esa máquina. | V | Agregar `windows-latest` a la CI (al menos `vision_facial`) y probar pronto en el equipo de la demo. |

## Prioridad media: problemas latentes, deuda que puede morder

| # | Área | Hallazgo | Estado | Acción |
|---|---|---|---|---|
| M1 | Paper (V-09) | `vision_resultados.tex` dice que **todas** las mediciones son del equipo de la demo, pero "ms ONNX" sale de `exportar.py`, que corre donde se exporte (quizá Colab). Además, `vision_datos.tex` dice en pasado "firmaron" y "se grabó", cosas que aún no ocurren. | V | Leer esa columna de `latencia.json` o remedir en el equipo de la demo. Redactar en condicional o marcar `\pendiente{}`. |
| M2 | Visión | **El notebook de Colab no produce lo que consume el pipeline**: no guarda `modelo.pt`, `metricas.json` ni `predicciones`. Tampoco fija Pillow 13.0.0 (cambia el redimensionado). | V | Documentar que en Colab se corre `train.py` clonado, y fijar `pillow==13.0.0` en la primera celda. |
| M3 | Visión | Rutas absolutas en `metricas.json` cuando la imagen está fuera de `entrenamiento_vision/` (`train.py:114-120`, p. ej. `/content/...`). `comparar.py` no encuentra las imágenes localmente y no genera `errores.png`. | V | Guardar siempre la ruta relativa a `crudos/`. |
| M4 | Visión | `desde_manifiesto` (`datos.py:34-41`) no comprueba que cada imagen exista ni su SHA-256. El zip del Release puede diferir del manifiesto en silencio. | V | Verificar el hash al cargar (`--verificar-crudos`). |
| M5 | Visión | `exportar.py:96-97,140` guarda el hash del manifiesto al **exportar**, no el del entrenamiento. | V | Guardarlo en `train.py` y propagarlo. |
| M6 | Visión | Versiones distintas entre `requirements.txt` y `entrenamiento_vision/requirements.txt`: numpy 2.5.3/2.5.4, pytest 9.1.1/9.2.0 y `opencv-python-headless`/`opencv-python`, que se pisan el módulo `cv2`. `ruff` sin versión en la CI. | V | Unificar las versiones, usar un solo paquete OpenCV y fijar ruff. |
| M7 | Visión | Determinismo incompleto en GPU: falta `torch.use_deterministic_algorithms` (`train.py:47-51`). "Reproducible con un comando" puede fallar en Colab. | V | Agregarlo con `warn_only=True` o documentar la tolerancia. |
| M8 | Backend | **Una carpeta de modelo dañada rompe todo el catálogo.** Un JSON truncado o un `preproceso.json` ausente o incompleto da 500 en `/modelos`, `/clasificar`, `/video` y `/emocion`, aunque haya otro modelo sano. `disponible` solo mira `modelo.onnx`. | V | `try/except` por carpeta, `disponible=False` con el motivo, y validar los 4 archivos. |
| M9 | Backend | Los errores 502 de Azure, Gemini y Speech no se registran en el log: el handler de `ApiError` no llama a `logger`. En PyWebView, la causa real (clave inválida, región, 401) se pierde. | V | `logger.warning(..., exc_info=exc.__cause__)` cuando `status >= 500`. |
| M10 | Backend, voz | ffmpeg acumula toda la salida en memoria (`speech.py:42-47`), y un WAV con cabecera falsa pasa el límite de 15 s (`duracion_wav` confía en el chunk `data`). Un `ffmpeg` ausente (empaquetado en Windows) da 500 sin mensaje. | V / P | Agregar `-t 16` a ffmpeg, calcular la duración por longitud, capturar `FileNotFoundError` y `OSError`. |
| M11 | Pruebas backend | Las pruebas dependen del `.env` del desarrollador: `conftest.py` no fija `PROVEEDOR_*` ni borra las claves. Con `PROVEEDOR_VOZ=mock`, `test_transcribir_sin_credenciales_responde_501` falla, y con claves reales las pruebas de integración gastan cuota en cada `pytest`. | V | Fixture `autouse` con `monkeypatch.setenv`/`delenv`, e integración opcional (marcador). |
| M12 | Estadística | Con ~6 personas, validación y prueba quedan en 1 persona cada una. McNemar trata como independientes imágenes que vienen de ráfagas de pocas personas (p optimista). SPEC.md pide varias semillas, pero `comparar.py` exige la misma. | V | ≥ 10 personas o validación cruzada por persona también sobre la prueba; presentar McNemar como indicativo; agregar un experimento con semillas. |
| M13 | Mocks | **Los mocks son demasiado optimistas.** No simulan 413/415/400, 503 de modelo no descargado, `modelos: []`, `rostro: null` ni `puntajes: {}`, y el mock de video no decodifica (`test_metricas.py:39` envía bytes basura y recibe 200; con `propio` sería 400). La UI pasa con mocks y puede romperse con el backend real. | V | Agregar variantes de error a los mocks (`?err=503\|413\|vacio`), con una prueba de cada una. |
| M14 | Frontend | Con `modelos: []` (proveedor `azure_gemini`) los paneles quedan deshabilitados sin explicar por qué, e `info.metricas.f1_macro` (`PanelImagenVideo.comun.jsx:17`) rompe el render si `metricas` es `null`. | V / P | Mostrar un aviso y usar `info.metricas?.f1_macro`. |
| M15 | Frontend | Video en vivo: cualquier error transitorio detiene el ciclo, y al cambiar de modelo hay dos peticiones en vuelo. Grabadora: al cambiar de pestaña grabando se pierde la grabación y queda un object URL sin revocar; no hay límite de duración. `PanelImagen`: no revoca la URL en `onerror`. El timeout de `cliente.js:21-24` no cubre la lectura del cuerpo. | V | `AbortController` por ciclo y reintentos; anular `onstop` en el cleanup; límite de grabación; dejar el timer vivo hasta terminar `json()`. |
| M16 | Frontend | El botón GUARDAR (`<a download>`) probablemente no hace nada en PyWebView: `webview.start` se llama sin `ALLOW_DOWNLOADS`. El webm de MediaRecorder no trae duración, así que no se puede saltar en el video. | P | Probar en Windows; habilitar las descargas o quitar el botón. |
| M17 | Frontend | El micrófono nunca se libera en toda la sesión (`liberarStream('audio')` no se llama), así que el indicador de grabación queda encendido. Es una decisión de diseño, pero tiene impacto de privacidad. | V | Detener las pistas tras N s de inactividad. |
| M18 | Herramientas | `cerrar_modelo.py:71-72` está roto: el regex `\| (Modelos ...` ya no encuentra nada en CLAUDE.md → `AttributeError`, y antes de fallar ya modificó 4 archivos (alcance pasaría a 11/10). La fecha 2026-10-09 está fija. | V | Validar todos los regex antes de escribir, o marcar la herramienta como obsoleta. |
| M19 | Herramientas | `mutar.py`: 8 mutaciones salen "sin aplicar" (02: 4, 06: 3, 09: 1) sin hacer fallar la herramienta, y no existe `mutaciones_modelo_04_churn.py`. Cuenta como "detectada" cualquier `returncode != 0`, incluido un error de sintaxis. La ruta `../venv/bin/pytest` no existe en Windows. | V | Usar `sys.executable -m pytest`, distinguir el código 1 y fallar si hay mutaciones sin aplicar. |
| M20 | Documentación | CLAUDE.md dice que `test_notebooks.py` vigila que las cifras del notebook coincidan con `metricas.json`; no lo hace (solo estructura). Los notebooks son una copia de `train.py` y pueden divergir. | V | Agregar esa prueba o corregir la frase. |
| M21 | Pruebas | Si falta un `.joblib`, `skipif(not entrenado)` deja la CI en verde sin probar el modelo, y `test_modelo_no_entrenado_responde_503` se salta siempre. La prueba `reproduce` exige igualdad exacta entre entornos (CI con 3.12, local con 3.13). | V / P | Fallar en la CI si un modelo de `main` no está entrenado; simular el 503 con monkeypatch. |
| M22 | Entrega | No existen `herramientas/bench/` (A-07) ni `descargar_modelos.py` (A-08), ni el Release. En una instalación limpia, `propio` responde 503. | V | Priorizar A-08, con SHA-256 en un manifiesto versionado. |
| M23 | Licencias | Si el repo se hace público: no hay `LICENSE`; `frontend/public/audio/intro.mp3` tiene derechos de autor; los `dataset.csv` de Kaggle tienen licencias sin revisar; los pesos de torchvision no están documentados en `DATASET.md`. YuNet sí está bien (MIT). | V | Elegir una licencia, reemplazar el mp3 y documentar datos y pesos antes de publicar. |
| M24 | Series (01, 10) | La sigma del intervalo se calcula con residuos dentro de la muestra. Hoy es inocuo (Ridge ≈ deriva, cobertura del 96–98 %), pero si ganara un RF el intervalo saldría estrecho. | V | Calcular la sigma con residuos fuera de muestra. |

## Prioridad baja: mejoras y limpieza

| # | Área | Hallazgo | Acción |
|---|---|---|---|
| B1 | Backend | `comandos.py`: `\d+` sin tope (más de 4300 dígitos → `ValueError` → 500); `Comando.texto` sin `max_length`; las frases se buscan como subcadena, así que "vino" coincide dentro de "divino". | `\d{1,3}`, `max_length=500`, buscar por palabra. |
| B2 | Backend | `_SESIONES` de ONNX nunca libera sesiones viejas al reemplazar `modelo.onnx`; `joblib.load` puede leer un archivo a medio escribir. | Expulsar las entradas con la misma ruta y otro `mtime`. |
| B3 | Backend | `/emocion` con `azure_gemini`: Azure acepta ~6 MB y el contrato 10 MB, así que entre 6 y 10 MB responde 502 en vez de 413 (P). La latencia de `vision.video` incluye la decodificación, a diferencia de `fps_inferencia`. Las fotos de móvil no se giran por EXIF (igual que en el entrenamiento: confirmar que es intencional). | Documentar o ajustar. |
| B4 | Backend | `core/escritorio.py:35` concede cámara y micrófono a cualquier origen que cargue el WebView (Linux/GTK). | Comprobar el URI antes de `allow()`. |
| B5 | Backend | `speech.py`: `respuesta.json()` sin `try` (un 200 que no es JSON da 500); `idioma` no se valida. `fuera_de_rango` da `KeyError` si el artefacto tiene un campo que `Entrada` no envía. | Capturar el error, validar con regex BCP-47 y usar `if campo in entrada`. |
| B6 | Backend | `main.py:cargar_features` traga la excepción de una feature rota; ninguna prueba verifica las rutas de visión, voz y métricas. `registrar` sobrescribe en silencio un slug duplicado. `VERSION = "0.1.0"` con el contrato en v0.2. | Agregar una prueba de rutas, avisar del duplicado y subir la versión. |
| B7 | ML | `modelo_02_autos/router.py:35`: `year` con `le=2026` fijo; en 2027 rechaza autos del año. | `date.today().year + 1`. |
| B8 | ML | Los RF se cargan con `n_jobs=-1`: 45–56 ms por predicción contra 3–8 ms de los demás modelos. | `set_params(n_jobs=1)` al cargar. |
| B9 | ML | `TimeSeriesSplit` sin `gap` (01, 10): fuga de 1 día, despreciable. `intervalo_bootstrap` entra en bucle infinito con `y` constante. `metricas_clasificacion` no pasa `labels=orden`. | `gap=1`, límite de intentos, `labels=orden`. |
| B10 | ML | 06 y 07 devuelven en `probabilidades` puntajes no calibrados (el texto lo dice, el campo no). Textos de voz del 04 y 05 que suenan raros cerca del umbral ("34 por ciento… riesgo bajo"). 01, 02, 09 y 10 sirven un modelo reentrenado con todos los datos que ninguna métrica describe (documentado). | Documentarlo en la spec o mencionar el umbral en la frase. |
| B11 | Visión | Si la misma persona se registra con dos ids (p03, p07), la prueba de fuga no lo detecta. | Un id por persona; `personas.csv` lista las sesiones. |
| B12 | Frontend | Accesibilidad: pestañas sin `role=tab`/`aria-pressed`, sin `aria-live` en los resultados y sin navegación con flechas; `PanelVideo` no respeta `prefers-reduced-motion`. | Agregar los atributos ARIA. |
| B13 | Frontend | La telemetría `LAT` mezcla las llamadas de fondo y las fallidas (puede mostrar 180000 ms). No hay mensajes pensados para 413/415/400. Un 5xx sin cuerpo se muestra como "Sin conexión". | Filtrar la telemetría, agregar mensajes propios y distinguir 502/504. |
| B14 | Frontend | Estado global en módulos (`escucha`, `enCurso`, `streams`), código duplicado de captura de cuadros (JPEG 0.8/0.9) y de MediaRecorder en 3 sitios, y acoplamiento de los paneles de visión al stream del HUD. Faltan pruebas de `cliente.js`, `medios.js`, `grabadora.js`, hooks y componentes (`environment: 'node'`). `oxlint` sin la regla de dependencias de hooks y sin `engines` de Node. | Refactorizar cuando haya tiempo; agregar jsdom y Testing Library. |
| B15 | Repo | `.claude/` y los `metricas.json`, `clases.json` y `preproceso.json` de `vision_facial/modelos/` (FER) no se siguen ni se ignoran: un `git add .` los subiría. | Ignorar `.claude/` y `modelos/*_desarrollo/`. |
| B16 | Documentación | CLAUDE.md dice que V-07 y V-09 están en sus ramas, pero ya se fusionaron (#43, #44). `README.md:15` dice "Google Speech" (es Azure) y no menciona la Etapa 2. El backlog no tiene columna de estado. Los SPEC de los 10 modelos tienen sin marcar "usable desde la interfaz". | Actualizar. |
| B17 | Documentación | joblib es pickle: regla explícita de no cargar `.joblib` de fuentes externas. Cada reentrenamiento suma binarios de hasta ~430 KB al historial. | Anotarlo en CLAUDE.md. |

---

## Orden sugerido

1. **Esta semana, bloqueante:** C3 (capturar), C1 (recorte YuNet en el entrenamiento, antes de entrenar con los datos
   reales), C2 (hablar con Dev 2) y A1 (que FER no pueda ser el predeterminado).
2. **Antes de medir para el paper:** A12 (HUD oculto), A2 (etiqueta del proveedor), A15 y M16 (probar en Windows),
   M1 (latencia del equipo de la demo).
3. **Antes de la demo:** A3 a A6 (endurecer subidas y origen), A8 a A11 (bugs del frontend), M8, M13 y M14.
4. **Antes de publicar el repo:** A7 y M23 (privacidad y licencias), B15.
5. Lo demás, según el tiempo disponible.

Reparto según CLAUDE.md: C1, A1, A2, A3, A6, A7, A11, A14, M1 a M8, M12, M14 a M16 y B11 son de Dev 1 (visión).
C2, A9, M10, A12 y A8 (HUD, voz, `App.jsx`) son de Dev 2. A4, A5, A13, M11 y M13 tocan `core/`, `main.py` o
`frontend/src/api/`, que se acuerdan entre ambos.
