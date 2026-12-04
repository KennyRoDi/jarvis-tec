# SPEC — Interfaz JarvisTEC

> **Responsable:** Dev B · **Contrato:** [`specs/api_rest_spec.md`](../specs/api_rest_spec.md) (consumido solo
> a través de `src/api/cliente.js`) · **Trazabilidad:** [`specs/alcance_spec.md`](../specs/alcance_spec.md) (R1, A1, A2, rubro Aplicación)
> · **Diseño aprobado:** `_diseno/` en la raíz (local, ignorado por git; ver §11)

## Objetivo

Plataforma para comunicar al usuario con la máquina, con la estética de la Figura 1 del enunciado (HUD
sci-fi oscuro con acentos cian). Corre dentro de la ventana PyWebView. Cada uno de los 10 modelos debe poder
usarse desde aquí: **vale 1 punto por modelo** (rubro Aplicación, 10 %).

## Entrega por PR

La interfaz se integra a `main` en PR pequeños, uno por rama:

| PR | Rama                    | Contenido                                                      |
|----|-------------------------|----------------------------------------------------------------|
| 1  | `feature/ui-hud`        | Fases 1–3: SPEC, base (tokens, fuentes, vitest) y layout HUD   |
| 2  | `feature/ui-modelos`    | Fase 4: los 10 modelos usables desde su formulario             |
| 3  | `feature/ui-nucleo`     | Fases 5–6: núcleo animado y secuencia de arranque              |
| 4  | `feature/ui-camara-voz` | Fase 7: cámara, micrófono, comandos y estados de error         |

**Regla:** cada rama nueva sale de `main` actualizado después del merge de la anterior; si aún no hay merge,
sale de la rama anterior.

## Zonas de la pantalla

**Layout fluido de escritorio**: la app ocupa el 100 % de la ventana (`100vw × 100vh`), sin franjas, sin
contorno exterior y sin scroll de página; la retícula de fondo cubre toda la ventana. No hay lienzo fijo ni
`transform: scale`. La ventana abre a 1280×800 (`backend/main.py`) y el **mínimo soportado es 960×600**
(`min_size` de PyWebView); se verifica en 960×600, 1280×800, 1366×768, 1600×900 y 1920×1080: nada se
superpone ni se sale y el núcleo crece con el espacio.

- Columnas: izquierda `minmax(300px, 24%)`, centro `1fr`, derecha `minmax(340px, 28%)`.
- Filas: barra superior 30 px, contenido `1fr`, barra de comando 96 px.
- Columna derecha: formulario ≈ 55 % y respuesta ≈ 45 % (`minmax(200px, 55fr) minmax(160px, 45fr)`); cada
  panel desplaza su contenido por dentro.
- El núcleo (canvas) toma el tamaño real de su zona con `ResizeObserver` y se dibuja cuadrado y centrado. El
  despliegue de la intro sale del centro **medido** del núcleo; la carga va bajo él (0.465 × su lado) y, si la
  ventana es angosta, se corre a la derecha lo justo para no tapar el registro de arranque.
- Textos y espacios crecen con `clamp()` (§7): su valor de diseño hasta 1280 px de ancho y +20 % a 1920 px.

### Ningún texto importante cortado

El usuario siempre puede leer el texto completo:

| Texto | Regla |
|-------|-------|
| Nombre del modelo (tarjeta, título del formulario, cabecera de la respuesta) | Completo, en las líneas que necesite; nunca «…» |
| Etiqueta del campo (`description`) | Completa, en las líneas que necesite; el nombre técnico en gris va en 1 línea (con `title`) |
| Texto de la respuesta | Completo, con scroll interno en el panel |
| Historial | El comando en 1 línea con «…» y `title`; el resultado (p. ej. «89.72 USD», «baja · 53 %») nunca se corta |
| Cabecera del panel de respuesta | Solo la hora; el número y el nombre del modelo van debajo del título, completos |
| Lo que dice JARVIS bajo el núcleo | Completo, con scroll interno si pasa de 3 líneas |

```
┌──────────────────────────── Barra superior (30 px) ────────────────────────────┐
│ Cámara (336 px)       │        Núcleo (flexible)         │ Formulario (370 px)  │
│ Panel de modelos      │  canvas + nombre + estado + voz  │ Respuesta + historial│
├──────────────────────────── Barra de comando (96 px) ──────────────────────────┤
```

| Zona                | Contenido                                                                              |
|---------------------|----------------------------------------------------------------------------------------|
| Barra superior      | Marca, indicadores API / CÁM / MIC, versión (de `GET /api/salud`) y reloj |
| Núcleo animado      | El "rostro" de JARVIS (el enunciado dice que no tiene rostro propio). Estados: reposo, escuchando, pensando, hablando |
| Cámara              | Video en vivo, recuadro sobre el rostro y emoción dominante con sus puntajes            |
| Barra de comando    | Botón para hablar y campo de texto como alternativa; última transcripción y su confianza |
| Panel de modelos    | Las 10 tarjetas de `GET /api/modelos`, con estado (entrenado o no) y métricas de `/info` |
| Formulario de modelo | Generado desde `esquema_entrada` y prellenado con `entrada_ejemplo`; ningún formulario escrito a mano |
| Respuesta           | `texto` de la predicción, `probabilidades` (si es clasificación) e historial de la sesión |

---

## Etapa 2: modos de la interfaz unificada

`paneles/modos.js` define los modos (Asistente, Imagen, Video, Audio, Métricas); `SelectorModo` los muestra como
pestañas y el modo vive en el store (`modo`, `setModo`). El modo Asistente es el HUD de la Etapa 1: al cambiar de modo
se **oculta** (no se desmonta), así la cámara y el análisis de emoción siguen activos. Cada modo nuevo tiene su panel en
`paneles/Panel*.jsx`, registrado con una línea en `paneles/index.js`; hasta su tarea del backlog muestra `PanelPendiente`.

- Dueños: Imagen y Video, Dev 1 (V-07); Audio, Dev 2 (A-06); Métricas, Dev 2 (A-07). Ver `specs/etapa2/backlog.md`.
- Endpoints nuevos en `api/cliente.js` (contrato v0.2): `clasificarImagen`, `clasificarVideo`, `listarModelosVision`,
  `infoVoz`, `metricasLatencia`, con sus mocks en `api/mocks.js`. `mocks.test.js` exige que los mocks implementen
  exactamente las funciones de `ENDPOINTS`.
- Cada solicitud tiene tiempo límite (`TIEMPO_LIMITE_MS`, 20 s; el video, `TIEMPO_VIDEO_MS`, 180 s); al vencer se
  rechaza con el código propio `TIEMPO_AGOTADO`.

### Imagen y Video (V-07, Dev 1)

Archivos `paneles/PanelImagen*` y `PanelVideo*`: los componentes compartidos están en `PanelImagenVideo.comun.jsx`, los
hooks en `PanelImagenVideo.hooks.js` y la lógica pura, con pruebas, en `PanelVideo.logica.js`.

- **Imagen:** la imagen se carga, se arrastra o se captura de la cámara, con `recortar_rostro` activable. Muestra el recuadro
  del rostro y, del resultado, la clase, la confianza, la latencia, el proveedor, el modelo y los puntajes.
  **Comparar modelos** clasifica la misma imagen con todos los disponibles.
- **Video, pestaña Archivo:** el video se carga (mp4 o webm) o se graba con la cámara (`MediaRecorder`, webm; **Guardar**
  lo descarga, útil para el video propio de V-06). Se envía con `cada_n` y el modelo elegidos. Al reproducirlo se muestra
  la etiqueta del último cuadro procesado según `t_seg`, con los eventos del video y `requestAnimationFrame` mientras se
  reproduce, junto con el resumen, los FPS de inferencia (en ámbar si son < 5), la latencia media y el proveedor.
- **Video, pestaña En vivo:** la cámara se envía a `/clasificar`, una solicitud a la vez, y muestra los FPS medidos en el
  cliente (ventana de 3 s: captura + envío + respuesta).
- La cámara es el stream de la sesión (`flujos/medios.js`): el panel no lo libera, porque el modo Asistente sigue montado.
- Tipo y tamaño se validan antes de subir (10 MB por imagen, 100 MB por video).

### Modo Audio (A-06, Dev 2)

`PanelAudio.jsx` (vista), `PanelAudio.logica.js` (lógica pura) y `PanelAudio.test.js` (vitest, incluida una pasada por
los mocks del contrato).

- **Entrada:** grabar con el micrófono o cargar un archivo. La grabación se inicia y se detiene con un clic, no
  manteniendo pulsado como en el asistente; reutiliza `audio/grabadora.js` y se corta sola a los 15 s. El archivo
  se valida antes de subirlo: WAV, WebM u OGG, de 5 MB como máximo (§1.3).
- **Qué muestra:**
  - el texto, la confianza, el proveedor y la duración;
  - la latencia del servidor (`latencia_ms`) y la de ida y vuelta medida en el navegador;
  - qué comando entendería el asistente (`/api/asistente/comando`, solo interpretar, sin ejecutar el modelo);
  - un reproductor para escuchar lo enviado;
  - la cabecera, con el proveedor activo y el CER y WER del modelo propio (`/api/voz/info`).
- **Enviar al asistente:** vuelve al modo Asistente y ejecuta el texto como un comando escrito (`enviarTexto`), con la
  última emoción detectada.
- **Historial:** las últimas 5 transcripciones. Se pierde al cambiar de modo, porque el panel se desmonta.
- **Verificación** (2026-11-23, `PROVEEDOR_VOZ=propio`, en el navegador del entorno de desarrollo):
  - un WAV del conjunto de validación se transcribió y, al enviarlo, el asistente ejecutó el modelo de bitcoin;
  - un MP3 se rechazó con su mensaje;
  - la vista se comprobó también a 960×600, el tamaño mínimo;
  - la grabación con el micrófono en la ventana de Windows funcionó (2026-11-24, confirmado por Dev 2): el registro
    del servidor muestra las transcripciones y los comandos enviados desde la ventana.

## 1. Arquitectura y estructura de `src/`

React 19 + Vite, JavaScript (sin TypeScript, como el scaffold). La lógica que no depende del DOM vive en
módulos puros con pruebas (vitest); los componentes solo leen el store y llaman a acciones.

```
src/
  main.jsx               Punto de entrada: importa fuentes y estilos, monta <App/>
  App.jsx                Rejilla fluida a pantalla completa con las 7 zonas y la capa de arranque
  api/                   cliente.js (único punto de acceso a la API), errores.js (ApiError), mocks.js y
                         mocks/modelos.json (respuestas reales de los 10 modelos)
  estilos/               tokens.css (variables CSS de §7) y global.css (reset, fuentes, scrollbars, retícula)
  estado/                maquinaNucleo.js (máquina de estados pura, §2) y store.js (zustand)
  flujos/                Orquestación asíncrona: ejecutarModelo, procesarComando, procesarAudio
  audio/                 contexto.js (AudioContext único), fuenteNivel.js, intro.js, voz.js, grabadora.js
  hooks/                 useCamara, useEmocion, useGrabadora, useModelos, useSalud, useArranque, useReloj
  utilidades/            esquema.js (JSON Schema → campos), formato.js, desarrollo.js (parámetros de URL)
  componentes/
    comunes/             Panel (marco con esquinas cortadas + cabecera), Indicador, Aviso
    barra-superior/      BarraSuperior
    camara/              PanelCamara, RecuadroRostro, PuntajesEmocion
    modelos/             PanelModelos, TarjetaModelo
    formulario/          FormularioModelo, CampoFormulario
    respuesta/           PanelRespuesta, BarrasProbabilidad, Historial
    nucleo/              Nucleo (componente), motorNucleo.js (dibujo en Canvas 2D, sin React)
    comando/             BarraComando, BotonMicrofono
    arranque/            SecuenciaArranque, BotonEncendido, RegistroArranque, CargaNucleo
```

| Carpeta | Responsabilidad | Regla |
|---------|-----------------|-------|
| `api/` | Hablar con el backend o con los mocks | Nadie más usa `fetch`. Rutas relativas `/api/...` |
| `estilos/` | Tokens y estilos globales | Ningún color, fuente o medida del §7 escrito fuera de `tokens.css` |
| `estado/` | Estado global de la sesión | `maquinaNucleo.js` es pura y probada; `store.js` la usa para todo cambio de estado del núcleo |
| `flujos/` | Secuencias de varios pasos (API + voz + estado) | No renderizan; los componentes solo los invocan |
| `audio/` | Todo lo que toca Web Audio, `speechSynthesis` y la grabación (`AudioWorklet`, `MediaRecorder` de respaldo) | Un solo `AudioContext` para toda la app |
| `hooks/` | Recursos del navegador y datos de la API con ciclo de vida | Liberan todo al desmontar (streams, timers, rAF) |
| `utilidades/` | Funciones puras | Sin React ni DOM; con pruebas |
| `componentes/` | Presentación | Pequeños y de una sola responsabilidad; sin lógica de negocio |

**Ajustes a la propuesta original y por qué:**
- `flujos/` (nueva): el comando de voz encadena transcribir → interpretar → predecir → hablar. Ponerlo en un
  componente lo acoplaría a la vista; en el store lo haría difícil de leer. Se separa y se prueba con mocks.
- `estado/maquinaNucleo.js` separado de `store.js`: la máquina es pura y se prueba sola (requisito de pruebas).
- `componentes/` agrupado en subcarpetas por zona, con `comunes/Panel` para el marco con esquinas cortadas que
  repiten las 5 tarjetas del diseño (evita copiar el `clip-path` cinco veces).
- `nucleo/motorNucleo.js`: el port de `jarvis-core.js` es una función `montarNucleo(canvas, leerEstado)`
  sin React (como el original); `Nucleo.jsx` solo la monta y desmonta. Así el bucle de 60 fps no re-renderiza React.
- `useEmocion` separado de `useCamara`: uno maneja el stream y el permiso; el otro el análisis periódico.
- `utilidades/desarrollo.js`: lee los parámetros de URL de solo desarrollo (§10).

### Dependencias nuevas (justificación)

| Paquete | Tipo | Por qué |
|---------|------|---------|
| `zustand` | prod (~1 kB) | El motor del núcleo lee el estado en cada cuadro con `useStore.getState()` sin suscribirse ni re-renderizar; con Context + useReducer habría que puentear refs a mano. Selectores evitan re-renders de paneles ajenos |
| `@fontsource/chakra-petch` (400, 500, 600, 700) | prod | Fuentes **autoalojadas**: la app de escritorio puede correr sin internet. Nada de Google Fonts por CDN |
| `@fontsource/jetbrains-mono` (400, 500, 700) | prod | Igual que la anterior |
| `vitest` | dev | Pruebas de la lógica pura (`esquema.js`, `maquinaNucleo.js`, `formato.js`, flujos con mocks). Usa la misma configuración de Vite |

Sin Three.js: el núcleo es Canvas 2D (el diseño menciona uniforms de shader solo como referencia de parámetros).

---

## 2. Máquina de estados del núcleo

Función pura `transicion(estado, evento) → estado` en `estado/maquinaNucleo.js`. Un evento que no aplica al
estado actual **se ignora** (devuelve el mismo estado). El store es el único que la invoca.

```
                 ENCENDER                 SALUDAR (18 s)           VOZ_TERMINADA
   apagado ─────────────────► arrancando ───────────────► hablando ─────────────► reposo
      │                           │  OMITIR (Esc / botón / 20.2 s)                   ▲
      └──── OMITIR (intro ya vista en la sesión o VITE_SALTAR_INTRO) ────────────────┤
                                                                                     │
   reposo ── PULSAR_MIC ──► escuchando ── SOLTAR_MIC ──► pensando ── RESPONDER ──► hablando
     ▲  │                       │                          ▲   │                     │
     │  └── ENVIAR_TEXTO / EJECUTAR_MODELO ────────────────┘   └── FALLAR ──► hablando (mensaje de error)
     │                          │ CANCELAR_MIC                                       │
     └──────────────────────────┴─────────────── VOZ_TERMINADA / INTERRUMPIR ────────┘
```

| Estado | Visual del núcleo | Evento → siguiente | Quién lo dispara |
|--------|-------------------|--------------------|------------------|
| `apagado` | Pantalla de encendido (botón power) | `ENCENDER` → `arrancando` | Clic en el botón de encendido (desbloquea el `AudioContext`) |
| | | `OMITIR` → `reposo` | Al cargar, si la intro ya se vio en la sesión o `VITE_SALTAR_INTRO=true` |
| `arrancando` | Ignición (`progresoArranque` 0→1) | `SALUDAR` → `hablando` | Línea de tiempo, segundo 18 |
| | | `OMITIR` → `reposo` | Botón «Omitir», tecla Esc |
| `reposo` | Respiración lenta | `PULSAR_MIC` → `escuchando` | `pointerdown` en el micrófono (o Espacio sostenido fuera de un campo) |
| | | `ENVIAR_TEXTO` → `pensando` | Enter en el campo de comando |
| | | `EJECUTAR_MODELO` → `pensando` | Botón «Ejecutar modelo» |
| `escuchando` | Esfera hinchada, barras = nivel del micrófono | `SOLTAR_MIC` → `pensando` | `pointerup`/`pointerleave` con grabación ≥ 400 ms |
| | | `CANCELAR_MIC` → `reposo` | Grabación < 400 ms, error de `MediaRecorder` o permiso denegado |
| `pensando` | Radar, órbitas, anillos rápidos | `RESPONDER` → `hablando` | Llega la respuesta (predicción o `respuesta_texto`) |
| | | `FALLAR` → `hablando` | Cualquier `ApiError`: JARVIS lee el mensaje del §6 |
| `hablando` | Deformación por la envolvente de la voz | `VOZ_TERMINADA` → `reposo` | `speechSynthesis` `onend` (o fin de la estimación si no hay TTS, §4) |
| | | `INTERRUMPIR` → `reposo` | `pointerdown` en el micrófono, Enter en el comando o «Ejecutar modelo»: cancela la voz y **después** se aplica `PULSAR_MIC` / `ENVIAR_TEXTO` / `EJECUTAR_MODELO` |
| `reposo` / `hablando` | | `REINICIAR` → `apagado` | Sin uso en la interfaz desde 2026-10-12 (se quitó «↺ Repetir arranque» de la barra superior); el evento se conserva en la máquina (en `hablando` corta la voz primero) |

**Reglas:**
- **El micrófono no graba mientras JARVIS habla.** En `hablando`, pulsar el micrófono primero cancela la voz
  (`INTERRUMPIR`) y solo entonces empieza a grabar. En `pensando` el botón está deshabilitado.
- En `arrancando` y `apagado` se ignoran micrófono, comandos y formulario; bajo el núcleo se lee
  «Iniciando sistemas…».
- Toda la UI deriva del estado: etiqueta y descripción (`REPOSO · EN ESPERA`, `ESCUCHANDO · CAPTANDO VOZ`,
  `PENSANDO · PROCESANDO`, `HABLANDO · RESPONDIENDO`), indicador MIC, aspecto del botón de micrófono.
- Transición visual entre estados: interpolación exponencial de parámetros, k = 3.5 / s (§5 del motor).

---

## 3. Secuencia de arranque

Tomada de `JarvisTEC.dc.html` (`bootFrame`) y del storyboard. `t` = segundos desde el clic de encendido.
Duración total **20.2 s**. `seg(a, b)` = progreso lineal 0→1 entre `a` y `b`; `eo(x) = 1 − (1 − x)³`.

| t (s) | Qué ocurre |
|-------|------------|
| antes de 0 | Pantalla de encendido sobre `#020406`: botón de 210 px con anillo de 60 marcas menores + 8 mayores, núcleo de 112 px que pulsa (brillo y escala ±3.5 %, periodo 2.4 s). Textos «INICIAR JARVISTEC» y «HAZ CLIC PARA ENCENDER · v{versión}» |
| 0 | Clic: se crea/reanuda el `AudioContext`, empieza el MP3 y se lanzan **en paralelo** las comprobaciones reales del registro |
| 0 – 0.6 | Una línea horizontal brillante cruza la pantalla a la altura del centro (`scaleX` 0→1, ease-out) |
| 0.8 – 1.5 | La línea parpadea (alterna opacidad 0.12/1 cada 0.175 s) |
| 1.2 – 3.0 | La retícula de 40 px se revela con un `clip-path: circle()` que crece desde el centro del núcleo |
| 1.4 – 2.0 | Aparecen las líneas de barrido (scanlines) |
| 1.5 – 2.3 | La línea se desvanece |
| 2.6 – 3.6 | La sombra negra de fondo se desvanece |
| 3.0 + 0.6·i | Línea `i` del registro: se teclea en 0.42 s con cursor parpadeante (2.5 Hz). Al terminar, cursor `> _` |
| 3.0 | Empieza el beat (ver §4); el halo de fondo pulsa con él |
| 3.2 – 4.4 | La retícula baja al 35 % de opacidad |
| 8.0 – 8.4 | Aparece «CARGA DEL NÚCLEO» con porcentaje (64 px) y barra de 220 px |
| 8.0 – 14.0 | Ignición del núcleo, `progresoArranque` 0→1: punto de luz (0–0.3), partículas en espiral desde los bordes (0.08–0.63), malla (0.55–0.8), anillos trazados con cabezal brillante (0.45–0.9), barras (0.72+) |
| 12.0 – 13.0 | Las barras radiales empiezan a seguir el beat |
| 13.4 – 14.4 | El registro se desvanece |
| 14.0 – 14.6 | La carga se desvanece |
| 14.0 + 0.28·i | Despliegue: los 11 elementos salen del centro del núcleo, escalonados 0.28 s, `translate` + `scale` 0.15→1 en 0.8 s (ease-out). Entre 0.7 y 1.15 s de su animación, glitch: desplazamiento X ±5 px, parpadeo de opacidad y `brightness(1.7)` |
| 16.6 – 17.2 | El botón «Omitir» se desvanece |
| 18.0 | `SALUDAR`: el núcleo pasa a **hablando** y JARVIS dice el saludo (§4) |
| 18.0 – 19.6 | El beat se apaga |
| 18.0 – 20.0 | El volumen del MP3 baja a 0 |
| 20.2 | Fin: se quita la capa de arranque. El núcleo sigue en `hablando` hasta que termine el saludo y luego pasa a `reposo` |

Orden del despliegue (como en el prototipo): marco del núcleo, telemetría izquierda, telemetría derecha,
cabecera del núcleo, pie del núcleo, cámara, formulario, modelos, respuesta, barra superior, barra de comando.
El origen es el **centro medido del canvas del núcleo**, no una coordenada fija.

### Registro de arranque con datos reales

Cada línea muestra el resultado real de su comprobación. Si al llegar su turno aún no hay resultado, la línea
espera tecleando `....` (máximo 3 s por comprobación; si vence, cuenta como falla). Lo que falle va en **ámbar**.

| # | Línea | OK (cian) | Falla (ámbar) | Fuente |
|---|-------|-----------|---------------|--------|
| 1 | `> INICIANDO NÚCLEO JARVISTEC v{versión}` | `OK` | — | `version` de `GET /api/salud` (o `—` si no responde) |
| 2 | `> CONECTANDO API REST` | `EN LÍNEA` | `SIN CONEXIÓN` | `GET /api/salud` |
| 3 | `> CARGANDO MODELOS DE ML` | `{e}/{n} ENTRENADOS` | `NO DISPONIBLE` | `GET /api/modelos`, `e` = cuántos tienen `entrenado: true` |
| 4 | `> ADVERTENCIA` (solo si `n − e > 0`) | — | `{n − e} MODELOS PENDIENTES` | ídem |
| 5 | `> SENSOR ÓPTICO (CÁMARA)` | `OK` | `DENEGADO` / `NO ENCONTRADO` | `getUserMedia({video})` |
| 6 | `> SENSOR ACÚSTICO (MICRÓFONO)` | `OK` | `DENEGADO` / `NO ENCONTRADO` | `getUserMedia({audio})` |
| 7 | `> AGENTE DE EMOCIONES` | `LISTO` | `NO DISPONIBLE` | API en línea **y** cámara OK |
| 8 | `> AGENTE DE VOZ` | `LISTO` | `NO DISPONIBLE` | API en línea **y** micrófono OK |

Las líneas 7 y 8 no llaman a Vision ni a Speech (gastaría cuota). Si después responden 501, se muestra
«función en desarrollo» (§6). *Pendiente de acordar con Dev A:* que `GET /api/salud` informe qué servicios
cloud tienen credenciales (p. ej. `servicios: { voz, emocion }`) para que estas dos líneas sean exactas.

Los permisos de cámara y micrófono solo se **comprueban**: el stream se cierra enseguida para no dejar la cámara
encendida (`flujos/medios.js`). La fase de cámara y voz pide su propio stream; el permiso ya concedido no vuelve a
preguntar. Las comprobaciones actualizan también el store (conexión, modelos, permisos), así que la barra superior
muestra lo mismo que el registro. El saludo depende del resultado: «Sistemas en línea. Bienvenido.» si todo está
OK; «Sistemas en línea con advertencias.» si algo falló (con los mocks, el modelo pendiente); «Sin conexión con el
backend.» si falla la API.

**Implementación:** `utilidades/lineaTiempo.js` (tiempos, puros y probados), `utilidades/registroArranque.js`
(líneas y saludo, puros y probados), `componentes/arranque/animacionArranque.js` (aplica la línea de tiempo al
DOM en cada `requestAnimationFrame`, sin re-renders de React) y `SecuenciaArranque.jsx` (fases: encendido,
corriendo, oculto). El motor del núcleo lee el progreso con `estado/arranque.js`. Los 11 elementos del despliegue
llevan `data-despliegue="0…10"` y el canvas `data-centro-nucleo`. Verificado: 6 arranques seguidos (omitidos con
Esc, con el botón durante el saludo y completos) dejan un solo bucle de animación, un solo `AudioContext`, ningún
estilo residual y el heap estable.

### Reglas del arranque
- **Omitir:** botón «OMITIR (Esc)» abajo a la derecha y tecla Esc. Detiene el audio y salta a la pantalla
  final; las comprobaciones siguen y su resultado se refleja en los indicadores de la barra superior. Si se omite
  durante el saludo, el saludo termina y solo se quita la capa.
- **Una vez por sesión:** al terminar u omitir se guarda `sessionStorage['jarvistec.intro'] = 'vista'`
  (lectura/escritura en `try/catch`). Si ya estaba, se arranca en `reposo` sin intro. Para volver a verla: abrir la
  app en una sesión nueva (otra pestaña o reiniciar la ventana de escritorio).
- **`VITE_SALTAR_INTRO=true`:** arranca directamente en `reposo` (para desarrollo).
- Sin intro, el `AudioContext` y los permisos se piden en el primer gesto (pulsar el micrófono) o al montar la
  cámara, respectivamente.
- **Sin MP3:** si `/audio/intro.mp3` no existe o no se puede reproducir, la secuencia corre igual en silencio
  y el beat se simula (§4). Ningún error visible.

---

## 4. Audio

### Fuente de nivel única

`audio/fuenteNivel.js` expone **un solo** valor `nivel` ∈ [0, 1] por cuadro que el motor del núcleo lee en su
`requestAnimationFrame`. El origen activo se cambia con `usarOrigen(origen)`; los tres son intercambiables:

| Origen | Cuándo | Cálculo |
|--------|--------|---------|
| `microfono` | `escuchando` | `AnalyserNode` (fftSize 256) sobre el stream del micrófono → RMS de la forma de onda, normalizado y suavizado (lerp 9 / s). **No** se conecta a la salida (sin eco) |
| `elemento` | Intro (y voz futura con audio real) | `MediaElementSource` → `AnalyserNode` → destino. Para la intro, `nivel` = beat: energía de graves (bins 1–6) frente a su media móvil (`media = 0.95·media + 0.05·lvl`; `beat = max((lvl − media)·5, beat·0.88)`; `nivel = clamp(beat + lvl²·0.4)`) |
| `simulada` | `hablando` con `speechSynthesis` | Envolvente por palabra: en cada `onboundary` un pico senoidal de 160–460 ms con altura 0.5–1.0, pausa de 50–190 ms con 0.06, más ruido; suavizado lerp 18 / s. Si el motor de voz no emite `onboundary` (pasa en algunas voces de WebView2), se generan palabras al azar con la misma envolvente mientras `speaking` sea verdadero |
| *(ninguno)* | `reposo`, `pensando` | 0 (el motor dibuja su propio latido en `pensando`: 0.12 ± 0.06) |

Sin MP3, el beat de la intro se simula: un pulso `exp(−9·((t − 3) mod 0.5))` cada 0.5 s desde t = 3.

El origen `elemento` de la intro lo lee directamente la línea de tiempo (`audio/intro.js`), no se registra con
`usarOrigen`: así el saludo de los 18 s puede activar el origen `simulada` sin desconectar el MP3 que aún suena.

### AudioContext
- Uno solo para toda la app (`audio/contexto.js`), creado o reanudado en el clic de encendido. Si la intro se
  saltó, en el primer `pointerdown` del micrófono.

### Voz de JARVIS
- `audio/voz.js` envuelve `window.speechSynthesis`. `hablar(texto)` devuelve una promesa que se resuelve en
  `onend`/`onerror` y dispara `VOZ_TERMINADA`. `callar()` cancela. Las voces cargan de forma asíncrona
  (`voiceschanged`); si aún no hay lista, se habla con `lang` en español y el motor elige.
- **Voz masculina.** La Web Speech API no expone el género, así que `utilidades/voz.js` (`elegirVoz`, pura y
  probada con listas de Windows y Edge) elige por nombre, en este orden:
  1. la voz cuyo nombre coincide con `VITE_VOZ` (exacto o parcial, sin acentos ni mayúsculas);
  2. un nombre masculino conocido en español — «Jorge Online (Natural)», «Jorge», «Raul», «Pablo», «Alvaro»,
     «Dario», «Gonzalo», «Diego», «Enrique» —, priorizando es-MX/es-US/es-CR y luego es-ES;
  3. cualquier `es-*` que no sea un nombre femenino conocido («Sabina», «Helena», «Laura», «Dalia», «Paulina»,
     «Monica», «Elvira», «Google español»);
  4. cualquier `es-*`; 5. ninguna → el respaldo de abajo.
- **Variables** (en `frontend/.env.local` o en el entorno de `npm run dev` / `npm run build`):

  | Variable | Por defecto | Uso |
  |----------|-------------|-----|
  | `VITE_VOZ` | — | Nombre (o parte) de la voz; manda sobre la elección automática |
  | `VITE_VOZ_TONO` | `0.85` | `pitch` de 0 a 2 (más grave por debajo de 1) |
  | `VITE_VOZ_VELOCIDAD` | `1.0` | `rate` de 0.5 a 2 |

- En desarrollo, al cargar las voces, la consola muestra la elegida y una tabla con nombre, idioma y si es local,
  para fijar `VITE_VOZ`.
- **Voces encontradas (2026-10-10, Windows 11 + Edge, máquina de Dev B):** 326 voces; locales: Microsoft Raul y
  Sabina (es-MX), David, Mark y Zira (en-US); el resto son voces en línea «Natural» de Edge, que requieren internet
  (incluye «Microsoft Juan Online (Natural) - Spanish (Costa Rica)», masculina). Elegida: «Microsoft Jorge Online
  (Natural) - Spanish (Mexico)». Sin internet o en WebView2 (que no suele listar las voces en línea) la elección
  cae en «Microsoft Raul», local y masculina.
- Si no hay `speechSynthesis` o no hay voz en español: el texto se muestra igual, el núcleo queda en
  `hablando` con el origen `simulada` durante `max(2 s, 70 ms × caracteres)` y luego `VOZ_TERMINADA`.
- Verificar dentro de PyWebView (Windows WebView2); anotar aquí el resultado.
- **No se crean endpoints nuevos** para voz sintetizada.

### Grabadora
- `audio/grabadora.js` graba **WAV PCM 16 kHz mono**, el formato que Azure Speech acepta sin convertir: un
  `AudioWorkletNode` (código del procesador en un Blob, sin archivo aparte) recibe las muestras del micrófono en el
  `AudioContext` único; al soltar se remuestrean a 16 kHz (promedio por intervalo, que además filtra) y
  `utilidades/wav.js` escribe el encabezado WAV en JS. Si no hay `AudioWorklet`, `ScriptProcessorNode`; si
  tampoco hay Web Audio, `MediaRecorder` con `audio/webm` u `audio/ogg` (el backend lo convierte). Los nodos de
  grabación van a un `GainNode` en 0: nada suena por los altavoces.
- Mínimo 400 ms (menos → `CANCELAR_MIC` y aviso «Mantén presionado mientras hablas»); corte automático a los 15 s.
- El stream del micrófono se pide una vez (o se reutiliza el del arranque) y queda abierto durante la sesión para
  que la grabación empiece sin demora. Mientras graba, el origen `microfono` de la fuente de nivel mueve el núcleo.
- `transcribir(blob)` envía el tipo real del blob (`audio/wav`, `audio/webm` u `audio/ogg`).

### Micrófono (`BotonMicrofono`)
- Mantener presionado el botón, o la barra **Espacio** sostenida cuando el foco no está en un campo de texto.
- Deshabilitado en `pensando`. Si JARVIS está hablando, `PULSAR_MIC` lo interrumpe y empieza a grabar (§2).
- Denegado → «MICRÓFONO DENEGADO · USA EL TECLADO»; el campo de texto sigue funcionando.

---

## 5. Formularios generados desde `esquema_entrada`

`utilidades/esquema.js` convierte el JSON Schema (generado por pydantic v2) en una lista de campos; el
formulario no conoce ningún modelo. Orden = orden de `properties`.

| Esquema | Control |
|---------|---------|
| `enum` con ≤ 4 opciones cortas | Botones segmentados (como el diseño). Con `opciones × etiqueta más larga` ≤ 24 caracteres caben en una columna (Petrol/Diesel/CNG); hasta 52 ocupan 2 columnas (Month-to-month/One year/Two year) |
| `enum` con > 4 opciones o etiquetas largas | `<select>` con el mismo estilo (54 regiones del aguacate, métodos de pago de churn) |
| `boolean` | Botones «Sí» / «No» |
| `integer` | Numérico, `step=1`, `min`/`max` de `minimum`/`maximum` (o `exclusiveMinimum`/`exclusiveMaximum`) |
| `number` | Numérico, `step="any"`, mismos límites |
| `string` con `format: date` | Selector de fecha |
| `string` | Texto (con `minLength`/`maxLength`/`pattern` si vienen) |
| `anyOf` con `{ type: "null" }` | Se usa la rama no nula; el campo no es obligatorio |

- **Etiqueta** = `description` del campo si existe; si no, el nombre del campo. Debajo, el **nombre técnico en
  gris**. Se ignora el `title` que pydantic genera solo («Fixed Acidity»). Obligatorio (`required`) = marca `*`.
- **Prellenado:** `parametros` de un comando → `entrada_ejemplo` → `default` del esquema → `examples[0]` →
  vacío (enum: primera opción). Los decimales del ejemplo se recortan a 4 (cirrosis trae `age = 32.4928131…`).
  Los valores se guardan por modelo y se conservan al cambiar de tarjeta.
- **Tipos al enviar:** los valores se convierten según el esquema antes de `predecir` (`integer` → entero,
  `number` → número, `boolean` → booleano, fecha → `AAAA-MM-DD`). Varios modelos usan pydantic `strict=True`
  y rechazan `"12"` en lugar de `12`.
- **Validación local** antes de enviar: obligatorios, rango y tipo; el campo inválido se marca en ámbar con el
  motivo. Un 422 del backend también se marca por campo leyendo `detalle` (se aceptan elementos `{loc, msg}`
  de FastAPI o `{campo, mensaje}`). *Pendiente de acordar con Dev A:* fijar en la spec la forma de `detalle` en 422.
- **Disposición:** rejilla de 2 columnas; el área de campos tiene **scroll interno** y el botón
  «EJECUTAR MODELO ▸» queda **fijo** abajo. Funciona de **0 a 15+ campos**; con 0 campos se muestra
  «Este modelo no necesita datos de entrada» y el botón sigue activo (series de tiempo).
- **Modelo no entrenado** (`entrenado: false`): aviso ámbar «MODELO AÚN NO ENTRENADO», campos al 35 % y sin
  interacción, botón «MODELO NO DISPONIBLE».
- Cabecera: «{n} CAMPOS» (sin «ESQUEMA ·» para que quepa entero a 960 px), número y nombre del modelo, tipo.

---

## 6. Estados de error

Todas las fallas llegan como `ApiError` desde `cliente.js`. Rojo = conexión caída; ámbar = recuperable.

| Situación | Cómo se detecta | Qué se muestra |
|-----------|-----------------|----------------|
| **Modelo pendiente** | `entrenado: false` en la lista, o `ApiError.status === 503` (`MODELO_NO_ENTRENADO`) | Tarjeta en ámbar con estado «PENDIENTE», métricas «SIN MÉTRICAS · REQUIERE ENTRENAMIENTO», formulario bloqueado (§5). Si llega por voz, JARVIS dice «El modelo {nombre} aún no está entrenado» |
| **Función en desarrollo** | `status === 501` (`NO_IMPLEMENTADO`) | Aviso ámbar con `ApiError.mensaje`. En voz: JARVIS lo dice. En emoción: el análisis se **pausa** hasta recargar (no se reintenta cada 15 s) con «ANÁLISIS · EN DESARROLLO» |
| **Cuota de Gemini agotada** | `status === 502` con `detalle.motivo === "cuota"` en `detectarEmocion` | El análisis se pausa hasta recargar con «LÍMITE DIARIO ALCANZADO»; aviso ámbar una sola vez |
| **No se entendió el audio** | `transcribir` → `texto === ""` | JARVIS dice «No te escuché bien. ¿Puedes repetirlo?»; transcripción «…» con confianza 0 % |
| **Backend desconectado** | `fetch` lanza (red) **o** respuesta 5xx sin cuerpo `{ error }` (el proxy de Vite responde así cuando FastAPI está caído). `cliente.js` lo convierte en `ApiError(0, { codigo: 'SIN_CONEXION' })` (código solo del frontend) | Indicador API rojo «DESCONECTADA», aviso ámbar sobre el núcleo «SIN CONEXIÓN CON EL BACKEND · reintentando en {n} s» con cuenta regresiva real; `useSalud` reintenta `GET /api/salud` cada 5 s y al volver recarga los modelos. Texto bajo el núcleo: «Los modelos no estarán disponibles hasta recuperar la conexión.» |
| **Sin rostro** | `detectarEmocion` → `cantidad === 0` | Sin recuadro; marco punteado ámbar «SIN ROSTRO DETECTADO»; puntajes en «—»; pie «ROSTROS 0 · BUSCANDO…». La última emoción válida **no** se envía al comando (se manda `null`) |
| **Cámara denegada** | `getUserMedia` → `NotAllowedError` (o `NotFoundError` = «CÁMARA NO ENCONTRADA») | El video se reemplaza por el aviso «PERMISO DE CÁMARA DENEGADO» + «REINTENTAR» (vuelve a pedir el permiso); indicador CÁM ámbar; «ANÁLISIS · EN PAUSA» |
| **Micrófono denegado** | Ídem en `getUserMedia({audio})` | Indicador MIC ámbar «DENEGADO»; el botón de micrófono muestra «MICRÓFONO DENEGADO · USA EL TECLADO»; el campo de texto sigue funcionando |
| **Comando no reconocido** | `interpretarComando` → `reconocido: false` | JARVIS dice `respuesta_texto` en `hablando`; la respuesta va en ámbar con «PRUEBA CON» y 2 sugerencias tomadas de los `comandos` de modelos entrenados (clic = copiarla al campo). Historial: «No reconocido» en ámbar |
| **Entrada inválida** | `status === 422` (`VALIDACION`) | Campos marcados (§5) y aviso con `mensaje` |
| **Servicio externo** | `status === 502` (`SERVICIO_EXTERNO`) | Aviso ámbar «Falló el servicio de {voz \| visión}» (el de visión, una vez hasta que un análisis salga bien). La cámara sigue reintentando en el siguiente ciclo |
| **Otros** (400, 404, 415, 500) | Resto de `ApiError` | Aviso ámbar con `ApiError.mensaje` |

`Aviso` es un componente único (toast en la zona del núcleo) que se cierra solo a los 6 s, salvo el de
desconexión, que dura mientras no haya conexión.

---

## 7. Tokens de diseño

Extraídos de `JarvisTEC.dc.html` y `jarvis-core.js`. Viven en `estilos/tokens.css` como variables CSS; el
motor del núcleo usa sus propias constantes RGB (`70,232,255` y `200,251,255`) porque Canvas no lee variables.

### Colores

| Token | Valor | Uso |
|-------|-------|-----|
| `--color-fondo-ventana` | `#020406` | Pantalla de encendido, fondo de la intro |
| `--color-fondo` | `#05080d` | Fondo de la app (con la retícula) |
| `--color-panel-arriba` / `--color-panel-abajo` | `#09131d` / `#060b12` | Degradado de paneles |
| `--color-comando-arriba` | `#0a1520` | Degradado de la barra de comando |
| `--color-cian` | `#2ee6ff` | Acento principal, bordes activos, valores |
| `--color-cian-claro` | `#c8fbff` | Brillos, hover de enlaces |
| `--color-cian-hover` | `#7ff1ff` | Hover del botón principal |
| `--color-cian-oscuro` | `#1bb7d3` | Fin del degradado del botón principal |
| `--color-nucleo` | `rgb(70 232 255)` | Partículas y anillos del núcleo |
| `--color-tinta` | `#031015` | Texto sobre fondo cian |
| `--color-texto` | `#d4f3ff` | Texto base |
| `--color-texto-fuerte` | `#eafcff` | Títulos, valores destacados |
| `--color-texto-marca` | `#e6faff` | Logotipo de la barra superior |
| `--color-texto-claro` | `#cfe9f5` | Etiquetas del formulario |
| `--color-texto-tarjeta` | `#b4d7e6` | Nombre de tarjeta no seleccionada |
| `--color-texto-historial` | `#a9cfdf` | Comandos del historial |
| `--color-texto-nota` | `#8fb6c7` | Notas, registro de arranque |
| `--color-texto-tenue` | `#6b93a6` | Texto secundario |
| `--color-texto-apagado` | `#4f7587` | Metadatos, nombres técnicos |
| `--color-placeholder` | `#3f6475` | Placeholder |
| `--color-ambar` | `#ffb547` | Advertencias recuperables |
| `--color-ambar-tenue` | `#c99a55` | Texto secundario de avisos |
| `--color-ambar-nombre` / `--color-ambar-nombre-sel` | `#dcbd8e` / `#ffe3b5` | Nombre de tarjeta pendiente |
| `--color-ambar-fondo-aviso` | `rgba(20,12,4,.88)` | Fondo del aviso de desconexión |
| `--color-rojo` | `#ff5a4f` | API desconectada |
| `--color-en-vivo` | `#ff6b5a` | Punto «EN VIVO» |
| `--cian-a03 … --cian-a75` | `rgba(46,230,255, .03 .04 .07 .08 .12 .13 .14 .15 .18 .22 .25 .28 .3 .35 .45 .5 .6 .75)` | Bordes, rellenos y retícula (el sufijo es el alfa) |

### Tipografías

| Token | Valor | Uso |
|-------|-------|-----|
| `--fuente-titulo` | `'Chakra Petch', sans-serif` (500, 600, 700) | Títulos de panel, nombres, botones, cifras grandes |
| `--fuente-base` | `'JetBrains Mono', monospace` (400, 500, 700) | Todo lo demás, campos, registro |

Tamaños de diseño (px a 1280 de ancho): 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 14, 17, 19, 22, 30, 64 →
tokens `--texto-2xs` (8.5) … `--texto-gigante` (64). Espaciado de letras (em): .04, .1, .12, .14, .16, .2, .24, .3, .42.

**Escala fluida.** `--u: clamp(1px, calc(0.6px + 0.03125vw), 1.2px)` vale 1 px hasta 1280 px de ancho y crece
linealmente hasta 1.2 px a 1920 px. Los tokens `--texto-*` y `--espacio-*` son `calc(valor × var(--u))`, así que
a 1920 px todo es un 20 % mayor y por debajo de 1280 px conserva el tamaño de diseño. Las alturas fijas de las
barras (30 y 96 px) y de los controles no escalan.

### Medidas y espaciados

| Token | Valor |
|-------|-------|
| Pantalla | 100vw × 100vh (mínimo 960 × 600); relleno `0 12px 12px`; filas `30px / 1fr / 96px`, separación 10 px |
| Columnas centrales | `minmax(300px, 24%) / 1fr / minmax(340px, 28%)`, separación 12 px |
| Columna derecha | filas `minmax(200px, 55fr) / minmax(160px, 45fr)`, separación 10 px |
| Cabecera de panel | 30 px de alto, marcador cuadrado de 5 px, línea inferior `--cian-a12` |
| Video de cámara | 170 px de alto |
| Retícula de fondo | 40 px; scanlines cada 3 px |
| Campo de formulario | 30 px de alto, borde izquierdo de 2 px cian |
| Botón principal | 40 px de alto |
| Botón de micrófono | 62 px dentro de un anillo punteado de 76 px |
| Escala `--espacio-*` | 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22 px |

### Esquinas (radios)

El diseño casi no usa radios: las esquinas se **cortan** con `clip-path` (borde de 1 px = panel exterior cian
`--cian-a30` + panel interior con el mismo corte 1 px menor).

| Token | Valor | Dónde |
|-------|-------|-------|
| `--corte-panel` | 14 px (interior 13 px) | Paneles: cámara y respuesta (arriba-izq + abajo-der), modelos y formulario (arriba-der + abajo-izq), comando (arriba-izq + arriba-der) |
| `--corte-boton` | 10 px | Botón «Ejecutar modelo» |
| `--corte-tarjeta` | 8 px | Tarjetas de modelo (arriba-der) |
| `--radio-circulo` | 50 % | Indicadores, micrófono, botón de encendido |

### Sombras y brillos

| Token | Valor |
|-------|-------|
| `--brillo-punto` | `0 0 6px currentColor` (indicadores) |
| `--brillo-marca` | `0 0 8px rgba(46,230,255,.7)` |
| `--brillo-titulo` | `0 0 18px rgba(46,230,255,.55)` (texto) |
| `--brillo-boton` | `0 0 20px rgba(46,230,255,.35)` |
| `--brillo-barra` | `0 0 6px #2ee6ff` (barra ganadora) |
| `--sombra-lienzo` | `0 0 0 1px rgba(46,230,255,.18), 0 30px 80px rgba(0,0,0,.6)` |
| `--brillo-mic` / `--brillo-mic-activo` | `0 0 14px rgba(46,230,255,.25), inset 0 0 12px rgba(46,230,255,.2)` / `0 0 34px rgba(46,230,255,.85), 0 0 0 8px rgba(46,230,255,.12)` |

### Tiempos

| Token | Valor |
|-------|-------|
| Interpolación entre estados del núcleo | k = 3.5 / s |
| Análisis de emoción | cada **15 s** (`INTERVALO_EMOCION_MS`), más uno al pulsar el micrófono (ver nota) |
| Reintento de salud | 5 s |
| Aviso | 6 s |
| Arranque | 20.2 s (§3) |

> **Nota sobre el intervalo de emoción:** el diseño cuenta 3 s, pero la emoción la da el plan gratuito de Gemini,
> limitado por minuto y por día, y Azure Face F0 permite 20 llamadas/min. Se usa **15 s** más un análisis extra al
> pulsar el micrófono (esa emoción es la que va al comando). El análisis se salta si la ventana está oculta o hay
> una petición en curso, y se pausa hasta recargar tras un 501 o tras un 502 con `motivo: "cuota"`. La barra
> tiene 5 segmentos (3 s cada uno) que se encienden con la cuenta regresiva.

---

## 8. Flujos

1. **Emoción (A1):** `useCamara` obtiene el stream (640×480 ideal; reutiliza el que abrió la comprobación del
   arranque) y lo libera al desmontar; denegada o no encontrada → aviso con «REINTENTAR» (§6). `useEmocion` cada
   `INTERVALO_EMOCION_MS` dibuja el frame en un canvas oculto → JPEG (`canvas.toBlob`, calidad 0.8) →
   `detectarEmocion` → guarda la
   última `emocion_dominante` (o `null` si `cantidad === 0`). El video se muestra **espejado**; el recuadro se
   escala de píxeles de la imagen al tamaño mostrado (el video llena su caja con `object-fit: cover`, así que
   se aplica la misma escala y el mismo recorte) y se espeja: `x' = anchoImg − (x + ancho)`. Etiqueta del
   recuadro: emoción dominante y su porcentaje. Si hay varios rostros, se usa el de mayor área. FPS y resolución
   salen de `track.getSettings()`.
2. **Voz (A2):** mantener presionado → grabadora WAV (§4) → `transcribir` → `interpretarComando(texto, emocion)`,
   donde `emocion` es la del análisis extra lanzado al pulsar (o la última válida si ese falla)
   → si `reconocido` y `parametros` completa los `required` del `esquema_entrada` (o no hay `required`),
   `predecir` de inmediato; si no, seleccionar el modelo y abrir el formulario prellenado → mostrar el
   resultado y **leerlo en voz alta** (`respuesta_texto` y luego el `texto` de la predicción).
3. **Comando escrito:** Enter → mismo flujo desde `interpretarComando` (confianza mostrada: «—»).
4. **Formulario:** «Ejecutar modelo» → `predecir` → respuesta, barras e historial → JARVIS lee `texto`.
5. **Respuesta hablada:** `voz.hablar` con el núcleo en `hablando` (la "animación de audio" del enunciado).
   Verificar que funcione dentro de PyWebView; si no, mostrar el texto con la animación igualmente.
6. **Errores:** según §6.

**Respuesta:** los `texto` reales llegan a pasar de 400 caracteres (hepatitis, cirrosis). Si el texto cabe como
titular (≤ 90 caracteres) se muestra a 19 px como en el diseño; si no, el titular es el resultado corto
(«donante · 99 %», «2 881.62 USD») y el texto completo va debajo en un bloque con scroll. JARVIS siempre lee el
texto completo. Los números se formatean como en los textos de la API: punto decimal y espacio fino de miles.

**Historial de la sesión:** en memoria (se pierde al cerrar). Cada entrada: hora, comando (texto dicho o
«Ejecutar «{nombre}»»), resultado corto (regresión: `prediccion unidad`; clasificación: `clase · pct %`;
recomendación: primeros elementos) y si fue advertencia (ámbar).

### Sin números quemados

Todo número visible sale de la API, del navegador o de constantes del propio código, nunca de un texto fijo:

| En el diseño | En la app |
|--------------|-----------|
| «8 ENTRENADOS · 2 PENDIENTES», «8/10» | Conteo de `GET /api/modelos` |
| «v0.1.0» | `version` de `GET /api/salud` |
| Métricas `R² 0.962` | `metricas` de `/info`, cuya forma varía por modelo: hasta 3 claves conocidas (`r2`→R², `mae`, `rmse`, `accuracy`→ACC, `f1_macro`→F1, `roc_auc`→AUC…) del primer nivel o, si no hay, del primer bloque anidado que no sea línea base (bitcoin y sp500: `horizontes.1.modelo`). 3 cifras significativas |
| «CAM-01 · 30 FPS», «640×480» | `track.getSettings()` (`frameRate`, `width`×`height`) |
| «ROSTRO 01 · CONF 0.98» | «ROSTROS {cantidad}». *Pendiente de acordar con Dev A:* el contrato no trae confianza de detección |
| «FREC 4.2 kHz · LAT 14 ms» | «NIVEL {nivel}» de la fuente de audio · «LAT {ms}» de la última llamada a la API |
| «PARTÍCULAS 640 · ANILLOS 03» | Constantes exportadas por `motorNucleo.js` |
| «DATOS HASTA 31-JUL-2017» (nota de la tarjeta) | Se omite. *Pendiente de acordar con Dev A:* campo opcional `nota` en `MODELO_INFO` / `/info` |
| Sugerencias de «PRUEBA CON» | `comandos` de modelos entrenados |
| Probabilidades, clases | `probabilidades` de `/predecir` (orden de la API, la mayor resaltada) |

---

## 9. Núcleo (port de `jarvis-core.js`)

Port fiel a Canvas 2D: mismas capas, parámetros y fórmulas; solo cambia la forma (módulo ES, nombres en
español, sin `window.JarvisCore`). Capas de adentro hacia afuera, `R = 0.19 × lado menor`:

1. Esfera de 640 partículas (Fibonacci), inclinación 0.38 rad, 4 niveles de brillo por profundidad
2. Malla: 7 paralelos + 10 meridianos con la misma deformación por ruido 3D
3. Anillo de marcas a 1.42 R (72 marcas, mayor cada 6)
4. Anillo de 4 arcos a 1.60 R (2.5 px)
5. Anillo punteado a 1.80 R con 3 marcadores triangulares
6. Ecualizador radial: 128 barras desde 1.98 R, largo máx. 0.9 R
7. Barrido de radar cónico hasta 2.3 R (solo pensando) y 28 partículas en órbita con estela
8. Escala exterior a 0.47 × lado (180 marcas, rótulos 000/090/180/270)

| Parámetro | reposo | escuchando | pensando | hablando |
|-----------|--------|------------|----------|----------|
| anillos (rad/s) | .10/−.06/.035 | .18/−.12/.06 | 1.5/−2.1/.9 | .25/−.16/.08 |
| giro | .12 | .22 | .80 | .30 |
| brillo · intensidad | .5 · .75 | 1 · 1.2 | .7 · .9 | .85 · 1 |
| respiración (T = 4 s) | 1 | 0 | 0 | 0 |
| barrido · órbita | 0 · 0 | 0 · 0 | 1 · 1 | 0 · 0 |
| deformación · hinchazón | 0 · 0 | .35 · .14 | .08 · .02 | 1 · .08 |
| ganancia de barras | .15 | 1 | .3 | 1 |

Interfaz: `montarNucleo(canvas, leer)` donde `leer()` devuelve `{ estado, nivel, arranque }`
(`arranque` = `{ activo, progreso, beat, barras }` o `null`) y retorna la función de limpieza. Cambio frente al
original: la amplitud de `escuchando` y `hablando` viene de `nivel` (§4) en lugar de la simulación interna.
Respeta `devicePixelRatio` (tope 2), usa `ResizeObserver` y cancela el `requestAnimationFrame` al desmontar.
Con `prefers-reduced-motion`, sin glitch en el despliegue y el giro a la mitad.

---

## 10. Solo en desarrollo (`import.meta.env.DEV`)

**La interfaz no muestra ninguna herramienta del prototipo**, ni siquiera en desarrollo: sin enlaces
«STORYBOARD ↗» / «ESTADOS ↗» (apuntaban a `_diseno/`, que no está en el repo), sin selector visible de estados
del núcleo y sin mencionar atajos en pantalla. Bajo el núcleo va solo la descripción del estado real.

Atajos invisibles que no llegan al build de escritorio:
- Teclas **1–4** (`hooks/useAtajosEstado.js`): fuerzan reposo, escuchando, pensando o hablando. Se ignoran
  mientras el foco está en un campo de texto.
- Parámetros de URL para comparar con el prototipo: `?boot=off`, `?model=N` (selecciona el modelo N),
  `?run=1` (ejecuta el modelo seleccionado) y `?err=api|noface|camdenied|unknown` (los mocks simulan ese error).

---

## 11. Diseño de referencia (`_diseno/`)

Carpeta local en la raíz del repo, **ignorada por git** (en `.git/info/exclude` de cada máquina; no se sube
ni se importa). Contiene `JarvisTEC.dc.html` (pantalla y arranque), los tableros `Nucleo Estados`,
`Arranque Storyboard` y `Estados de Error`, y `jarvis-core.js`. `support.js` es el runtime de la herramienta de
diseño: no se copia ni se usa. El audio de la intro está versionado en
`frontend/public/audio/intro.mp3` (pista sintética propia, CC0, generada con `herramientas/generar_intro.py`).
Sin él, la intro corre en silencio.

## Reglas

- Todas las llamadas pasan por `src/api/cliente.js`; rutas relativas `/api/...`, sin URLs fijas.
- Para trabajar sin backend: `VITE_USAR_MOCKS=true npm run dev`. Si cambia la spec, se actualiza `src/api/mocks.js`.
  Los mocks cubren los 10 modelos con **respuestas reales** del backend de Dev A (`src/api/mocks/modelos.json`:
  `/api/modelos`, `/info` y `/predecir` de la rama `feature/modelo-02-autos-seguimiento`, obtenidas con
  `TestClient` el 2026-10-10). Los ejemplos de la spec prevalecen (`ESPEC_*` en `mocks.js`): bitcoin queda
  **pendiente** y autos responde 3.42 lakhs INR. `/predecir` valida como el backend (required, rangos, enum,
  tipos estrictos y campos extra → 422 con `detalle` de FastAPI; sin entrenar → 503). Para regenerar los datos,
  repetir el volcado con la rama más reciente. `cliente.js` importa los mocks bajo demanda: no llegan al build.
- Para la app de escritorio: `npm run build`. FastAPI sirve `frontend/dist` automáticamente.
- Cámara y micrófono: verificados en Windows (WebView2), único sistema en el que se probó el proyecto.
- Nada de números quemados (§8), ningún formulario escrito a mano por modelo, nombres en español.
- **Nombres descriptivos**: los CSS Modules se importan como `ESTILOS` (`import ESTILOS from './Panel.module.css'`; si un
  componente usa dos, `ESTILOS_REGISTRO`), y ninguna variable, parámetro ni función se llama con una o dos letras ni con
  abreviaturas (`estado` y no `s` en los selectores de zustand, `evento` y no `e`, `indice` y no `i`, `centroX` y no `cx`,
  `contexto` y no `ctx`). Se exceptúan `id` y los nombres de bibliotecas (`it`, `vi`, `ref`).
- Antes de cerrar cada fase: `npm run lint`, `npm run build` y `npm test` sin errores, y revisión a 960×600, 1280×800 y 1920×1080 con
  mocks contra `_diseno/JarvisTEC.dc.html` con los mismos parámetros de URL.

## Pendiente de acordar con Dev A

No bloquean: la interfaz sigue con mocks y se adapta cuando se acuerden.

1. `GET /api/salud` con el estado de los servicios cloud (`servicios: { voz, emocion }`) para el registro de arranque (§3).
2. Forma de `detalle` en los errores 422 para marcar campos (§5).
3. Confianza de detección del rostro en `/api/vision/emocion` (§8).
4. Campo opcional `nota` por modelo (p. ej. rango de fechas de los datos) en `/info` (§8).
5. Resumen plano de las métricas principales en `/info` (p. ej. `metricas_resumen: { r2, mae, rmse }`): hoy cada
   modelo guarda `metricas` con otra forma y la interfaz las busca (§8).

## Criterios de aceptación

Existentes:
- [ ] Estética HUD inspirada en la Figura 1, legible de 960×600 a 1920×1080 (layout fluido, sin textos cortados)
- [ ] La cámara muestra video y la emoción se actualiza sola (verificado contra el backend real con la imagen de muestra; falta la cámara física)
- [x] Un comando de voz completo produce una respuesta mostrada y hablada (2026-10-12, Edge con el audio de muestra como micrófono:
      grabación WAV → Azure Speech → comando → `/predecir` → JARVIS lo lee; comando escrito igual). Falta repetirlo con el micrófono físico
- [x] Los 10 modelos se pueden ejecutar desde su formulario (1 punto cada uno). Verificado el 2026-10-10 contra el
      backend real de la rama `feature/modelo-02-autos-seguimiento`: los 10 `POST /predecir` respondieron 200
- [ ] Funciona con mocks y con el backend real (modelos y voz listos; emoción real pendiente del endpoint de Azure Face)
- [ ] Cámara y micrófono verificados en Windows dentro de PyWebView

Nuevos:
- [x] Sin restos de la plantilla de Vite; fuentes autoalojadas (la app funciona sin internet)
- [ ] Las 7 zonas coinciden con `_diseno/JarvisTEC.dc.html` a 1280×800 (colores, tipografías, medidas del §7)
- [x] El núcleo reproduce los 4 estados de `Nucleo Estados.dc.html`, reacciona al nivel de audio, respeta
      `devicePixelRatio` y libera su `requestAnimationFrame` al desmontar (sin re-renders de React por cuadro:
      3 commits en 3 s animando, los del reloj)
- [x] La máquina de estados cumple §2 (con pruebas), incluido que el micrófono no graba mientras JARVIS habla
- [x] La secuencia de arranque sigue la línea de tiempo del §3 con datos reales en el registro y fallas en ámbar
- [x] Omitir con botón y Esc; intro una vez por sesión; `VITE_SALTAR_INTRO=true` la salta; funciona sin el MP3
- [x] Voz masculina elegida por nombre con `VITE_VOZ`, `VITE_VOZ_TONO` y `VITE_VOZ_VELOCIDAD` (con pruebas)
- [x] Formularios generados del esquema para 0 a 15+ campos, con scroll interno y botón fijo (con pruebas de `esquema.js`)
- [x] Los valores se envían con el tipo del esquema (aceptados por los modelos `strict`)
- [ ] Cada estado de error del §6 se ve como en `Estados de Error.dc.html`
- [ ] Ningún número quemado (§8)
- [ ] Lo exclusivo del prototipo solo aparece en desarrollo (§10)
- [x] V-07: Imagen y Video funcionan con mocks y con el backend real (`PROVEEDOR_VISION=propio`, modelos FER-2013):
      clasificación, comparación, video con la etiqueta por cuadro y `cada_n` (verificado en el navegador el 2026-11-21)
- [ ] V-07: grabación con `MediaRecorder` y la pestaña En vivo con una cámara física (el navegador de prueba bloquea la cámara)
- [x] `npm run lint`, `npm run build` y `npm test` pasan sin errores (120 pruebas)
- [x] Grabadora WAV 16 kHz mono con pruebas del codificador y del remuestreo; recuadro escalado y espejado y rostro
      de mayor área con pruebas; flujos de comando (reconocido, formulario, no reconocido, audio vacío) con pruebas
